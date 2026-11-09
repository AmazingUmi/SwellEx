"""Formula, state and provenance checks; run on haiqin, never local CPU fallback."""
import copy
import unittest

import torch

from scripts.network_training.neural.paper_models.aca import AcaPaperNet, EnergyAGC
from scripts.network_training.neural.paper_models.common import full_scm_channels
from scripts.network_training.neural.paper_models.configs import AcaPaperConfig, LabelDistributionConfig, MtclPaperConfig
from scripts.network_training.neural.paper_models.ld import LabelDistributionCNN
from scripts.network_training.neural.paper_models.mtcl import MtclPaperNet, margin_contrastive_loss, spatial_pair_labels


class PaperCoreTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        if not torch.cuda.is_available():
            raise RuntimeError("Paper-core validation requires haiqin CUDA; no CPU fallback.")
        cls.device = torch.device("cuda")

    def test_agc_is_paper_energy_formula(self):
        x = torch.tensor([[[[2.0, 4.0]]], [[[0.0, 0.0]]]], device=self.device)
        expected = ((1.0 / (x.square().mean((1, 2, 3), keepdim=True) + 1e-6) - 1.0) * 0.2 + 1.0) * x
        torch.testing.assert_close(EnergyAGC()(x), expected)

    def test_hermitian_completion_preserves_packed_pair_sign(self):
        # Column-major pairs (0,0), (0,1), (1,1).
        x = torch.tensor([[[[1.0], [2.0], [3.0]], [[0.0], [4.0], [0.0]]]], device=self.device)
        full = full_scm_channels(x, 2, 1)
        torch.testing.assert_close(full[0, 0], torch.tensor([[1.0, 2.0], [2.0, 3.0]], device=self.device))
        torch.testing.assert_close(full[0, 1], torch.tensor([[0.0, 4.0], [-4.0, 0.0]], device=self.device))

    def test_margin_contrastive_and_spatial_and_rule(self):
        a = torch.tensor([[0.0], [0.0]], device=self.device, requires_grad=True)
        b = torch.tensor([[2.0], [0.25]], device=self.device)
        loss = margin_contrastive_loss(a, b, torch.tensor([1, 0], device=self.device), margin=1.0)
        torch.testing.assert_close(loss, torch.tensor((4.0 + 0.75**2) / 4.0, device=self.device))
        loss.backward()
        self.assertTrue(bool(torch.isfinite(a.grad).all()))
        positive = spatial_pair_labels(torch.tensor([1., 1.]), torch.tensor([1.01, 1.01]), torch.tensor([10., 10.]), torch.tensor([11., 20.]), range_neighborhood_km=.08, depth_neighborhood_m=5.)
        self.assertEqual(positive.tolist(), [True, False])
        with self.assertRaises(ValueError):
            spatial_pair_labels([1], [1], None, None, range_neighborhood_km=.08, depth_neighborhood_m=5)

    def test_aca_native_backward_and_reject_substitute(self):
        model = AcaPaperNet(AcaPaperConfig(21, 3, base_channels=4, dropout=0.0)).to(self.device)
        model.configure_training([1., 2.], 1.5, .5)
        with self.assertRaises(ValueError):
            model(torch.randn(2, 2, 21, 3, device=self.device))
        features = {"log_mel": torch.randn(2, 4, 64, 24, device=self.device), "gcc_phat": torch.randn(2, 6, 129, 24, device=self.device)}
        pred, aux = model.forward_with_aux(features)
        loss = model.compute_loss(aux, torch.tensor([[-1.], [1.]], device=self.device), torch.tensor([[1.], [2.]], device=self.device))
        loss.backward()
        self.assertEqual(tuple(pred.shape), (2, 1))
        self.assertTrue(bool(torch.isfinite(model.branch_mix.grad).all()))

    def _ld(self):
        config = LabelDistributionConfig(21, 3, base_channels=4, hidden_features=16, num_classes=5, dropout=0.)
        model = LabelDistributionCNN(config).to(self.device)
        model.configure_training([1., 1.5, 2.], 1.5, .5, train_indices=[4, 8, 12])
        return model, config

    def test_ld_argmax_targets_epoch_update_and_restore(self):
        model, config = self._ld()
        logits = torch.tensor([[4., 1., 0., 0., 0.], [0., 1., 4., 1., 0.], [0., 0., 0., 1., 4.]], device=self.device, requires_grad=True)
        y = torch.tensor([[1.], [1.5], [2.]], device=self.device)
        before = model._label_state["targets"].clone()
        loss = model.compute_loss({"logits": logits, "sample_id": torch.tensor([4, 8, 12], device=self.device)}, (y-1.5)/.5, y)
        loss.backward()
        update = model.on_epoch_end()
        self.assertEqual(update["updated_targets"], 3)
        expected = .5 * before + .5 * logits.detach().softmax(-1).cpu()
        torch.testing.assert_close(model._label_state["targets"], expected)
        restored = LabelDistributionCNN(config).to(self.device)
        restored.load_state_dict(copy.deepcopy(model.state_dict()))
        torch.testing.assert_close(restored._label_state["targets"], expected)
        model.eval()
        x = torch.randn(2, 2, 21, 3, device=self.device)
        pred, aux = model.forward_with_aux({"features": x, "sample_id": torch.tensor([50, 51], device=self.device)})
        physical = pred * model.target_std_km + model.target_mean_km
        torch.testing.assert_close(physical.reshape(-1), model.range_grid_km[aux["logits"].argmax(-1)])
        # Validation IDs deliberately outside the training set must not change state.
        snapshot = model._label_state["targets"].clone()
        model.compute_loss(aux, torch.zeros(2, 1, device=self.device), torch.full((2, 1), 1.5, device=self.device))
        torch.testing.assert_close(snapshot, model._label_state["targets"])
        self.assertEqual(int(model._label_state["pending_count"].sum()), 0)

    def test_ld_reject_unknown_training_ids_and_untraced_transfer(self):
        model, _ = self._ld()
        with self.assertRaises(ValueError):
            model.compute_loss({"logits": torch.zeros(1, 5, device=self.device), "sample_id": torch.tensor([9], device=self.device)}, torch.zeros(1, 1, device=self.device), torch.ones(1, 1, device=self.device))
        with self.assertRaises(ValueError):
            model.prepare_stage("finetune")

    def test_mtcl_core_backward_and_provenance_guard(self):
        model = MtclPaperNet(MtclPaperConfig(21, 3, task_channels=4, hidden_features=8)).to(self.device)
        model.configure_training([1., 2.], 1.5, .5)
        x = torch.randn(4, 2, 21, 3, device=self.device)
        y = torch.tensor([[1.], [1.02], [1.8], [2.]], device=self.device)
        pred, aux = model.forward_with_aux(x)
        loss = model.compute_loss(aux, (y-1.5)/.5, y)
        loss.backward()
        self.assertEqual(tuple(pred.shape), (4, 1))
        self.assertTrue(bool(torch.isfinite(model.backbone[0].weight.grad).all()))
        with self.assertRaises(ValueError):
            model.prepare_stage("finetune", {"weights_loaded": True})
        with self.assertRaises(ValueError):
            model.prepare_stage("simulation_pretrain", {"standard_dataset_sha256": "same", "perturbed_dataset_sha256": "same", "environment_perturbation_manifest": "x"})


if __name__ == "__main__":
    unittest.main()
