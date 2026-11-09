"""Niu hard-classification contracts; numerical execution is haiqin-only."""
from __future__ import annotations

import io
from types import SimpleNamespace
import unittest

import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.data import DataLoader, TensorDataset

from scripts.network_training.neural.models.niu_fnn import NiuFNNRange
from scripts.network_training.neural.training_utils import run_epoch


def make_model(**overrides) -> NiuFNNRange:
    values = dict(input_pairs=3, input_freq_bins=2, hidden_size=8, num_classes=4, dropout=0.0)
    values.update(overrides)
    model = NiuFNNRange(SimpleNamespace(**values))
    model.configure_training(torch.tensor([[1.0], [2.0], [4.0], [5.0]]), 3.0, 2.0,
                             train_indices=[1, 3, 7, 10])
    return model


class NiuFNNTests(unittest.TestCase):
    def test_sigmoid_architecture_and_unmodified_complex_input(self):
        model = make_model().eval()
        self.assertFalse(model.DATASET_INPUT_NORM)
        self.assertEqual([type(layer) for layer in model.backbone], [nn.Linear, nn.Sigmoid, nn.Dropout])
        self.assertIsInstance(model.classifier, nn.Linear)
        x = torch.arange(24, dtype=torch.float32).reshape(2, 2, 3, 2) - 11
        captured = []
        handle = model.backbone[0].register_forward_pre_hook(lambda _, args: captured.append(args[0].clone()))
        try:
            prediction, aux = model.forward_with_aux(x)
        finally:
            handle.remove()
        self.assertTrue(torch.equal(captured[0], x.flatten(1)))
        self.assertEqual(tuple(prediction.shape), (2, 1))
        self.assertEqual(tuple(aux["logits"].shape), (2, 4))

    def test_paper_hidden_widths_and_dropout_defaults(self):
        for frequencies, hidden in ((1, 128), (2, 1024)):
            with self.subTest(frequencies=frequencies):
                model = NiuFNNRange(SimpleNamespace(input_pairs=3, input_freq_bins=frequencies))
                self.assertEqual(model.backbone[0].out_features, hidden)
                self.assertEqual(model.backbone[2].p, 0.5)

    def test_argmax_readout_is_not_probability_expectation(self):
        model = make_model().eval()
        with torch.no_grad():
            model.classifier.weight.zero_()
            model.classifier.bias.copy_(torch.tensor([0.0, 0.2, 0.1, 0.0]))
        pred, aux = model.forward_with_aux(torch.zeros(2, 2, 3, 2))
        expected = torch.full((2, 1), (2.5 - 3.0) / 2.0)
        self.assertTrue(torch.equal(pred, expected))
        expectation = aux["logits"].softmax(1) @ model.range_centers_km
        self.assertFalse(torch.allclose(pred[:, 0] * 2.0 + 3.0, expectation))

    def test_complete_objective_is_hard_ce_with_ce_gradients(self):
        model = make_model()
        logits = torch.tensor([[0.1, 0.2, 0.3, 0.4], [0.2, 0.4, 0.1, 0.3]], requires_grad=True)
        labels = torch.tensor([[1.1], [4.9]])
        loss = model.compute_loss({"logits": logits}, torch.full((2, 1), 1.0e6), labels)
        expected = F.cross_entropy(logits, torch.tensor([0, 3]))
        self.assertTrue(torch.equal(loss, expected))
        actual_grad = torch.autograd.grad(loss, logits, retain_graph=True)[0]
        self.assertTrue(torch.equal(actual_grad, torch.autograd.grad(expected, logits)[0]))
        pred, aux = model.forward_with_aux(torch.randn(2, 2, 3, 2))
        self.assertFalse(pred.requires_grad)
        model.compute_loss(aux, torch.zeros(2, 1), labels).backward()
        for parameter in model.parameters():
            self.assertIsNotNone(parameter.grad)
            self.assertTrue(bool(torch.isfinite(parameter.grad).all()))

    def test_train_only_grid_and_out_of_support_validation_labels(self):
        model = make_model()
        self.assertTrue(torch.equal(model.range_edges_km, torch.tensor([1., 2., 3., 4., 5.])))
        self.assertTrue(torch.equal(model.range_centers_km, torch.tensor([1.5, 2.5, 3.5, 4.5])))
        state = {key: value.clone() for key, value in model.state_dict().items()}
        labels = torch.tensor([[-100.0], [2.0], [100.0]])
        self.assertTrue(torch.equal(model.target_classes(labels), torch.tensor([0, 0, 3])))
        model.eval()
        model.compute_loss({"logits": torch.zeros(3, 4)}, torch.zeros(3, 1), labels)
        for key, value in state.items():
            self.assertTrue(torch.equal(model.state_dict()[key], value), key)
        with self.assertRaisesRegex(RuntimeError, "training setup"):
            model.configure_training(labels, 0., 1.)
        model.train()
        with self.assertRaisesRegex(RuntimeError, "already initialized"):
            model.configure_training(labels, 0., 1.)

    def test_checkpoint_roundtrip_needs_no_labels_or_reconfiguration(self):
        model = make_model().eval()
        x = torch.randn(3, 2, 3, 2)
        stream = io.BytesIO()
        torch.save(model.state_dict(), stream)
        stream.seek(0)
        restored = NiuFNNRange(SimpleNamespace(input_pairs=3, input_freq_bins=2,
                                              hidden_size=8, num_classes=4, dropout=0.0))
        restored.load_state_dict(torch.load(stream, map_location="cpu", weights_only=True), strict=True)
        restored.eval()
        self.assertTrue(torch.equal(restored(x), model(x)))
        self.assertEqual(int(restored.train_sample_count), 4)
        self.assertTrue(torch.equal(restored.range_edges_km, model.range_edges_km))

    def test_auxiliary_outputs_remain_independent_across_forwards(self):
        model = make_model().eval()
        _, first_aux = model.forward_with_aux(torch.ones(2, 2, 3, 2))
        first_logits = first_aux["logits"].clone()
        labels = torch.tensor([[1.0], [5.0]])
        first_loss = model.compute_loss(first_aux, torch.zeros(2, 1), labels)
        model.forward_with_aux(-torch.ones(3, 2, 3, 2))
        self.assertTrue(torch.equal(first_aux["logits"], first_logits))
        self.assertTrue(torch.equal(first_loss, model.compute_loss(first_aux, torch.zeros(2, 1), labels)))
        self.assertFalse(any(name.startswith("_last") for name in vars(model)))

    def test_runtime_uses_complete_ce_without_invoking_regression_criterion(self):
        class RejectRegression(nn.Module):
            def forward(self, *args):
                raise AssertionError("Niu FNN must use its complete CE, without a regression criterion.")

        model = make_model()
        x, y = torch.randn(4, 2, 3, 2), torch.tensor([[1.], [2.], [4.], [5.]])
        loader = DataLoader(TensorDataset(x, y), batch_size=4)
        before = model.classifier.weight.detach().clone()
        result = run_epoch(model, loader, RejectRegression(), torch.device("cpu"), 3., 2.,
                           optimizer=torch.optim.SGD(model.parameters(), lr=0.01))
        self.assertGreater(result["loss"], 0.)
        self.assertFalse(torch.equal(before, model.classifier.weight))

    def test_rejects_unconfigured_invalid_grid_and_bad_input(self):
        unconfigured = NiuFNNRange(SimpleNamespace(input_pairs=3, input_freq_bins=2, hidden_size=8))
        with self.assertRaisesRegex(RuntimeError, "training labels"):
            unconfigured(torch.zeros(2, 2, 3, 2))
        for labels, mean, std in (([], 0., 1.), ([1., 1.], 1., 1.), ([1., float("nan")], 0., 1.),
                                  ([1., 2.], 0., 0.), ([1., 2.], float("nan"), 1.)):
            with self.subTest(labels=labels), self.assertRaises(ValueError):
                unconfigured.configure_training(labels, mean, std)
        with self.assertRaisesRegex(ValueError, "integer index"):
            unconfigured.configure_training([1., 2.], 0., 1., train_indices=[1])
        model = make_model()
        with self.assertRaisesRegex(ValueError, "shape"):
            model(torch.zeros(2, 2, 2, 3))
        with self.assertRaisesRegex(ValueError, "finite"):
            model.target_classes(torch.tensor([float("nan")]))

    def test_rbd_is_explicitly_an_input_migration(self):
        model = NiuFNNRange(SimpleNamespace(input_elements=3, input_freq_bins=2, hidden_size=8, num_classes=4))
        model.configure_training([1., 5.], 3., 2.)
        self.assertEqual(tuple(model(torch.zeros(2, 2, 3, 2)).shape), (2, 1))
        with self.assertRaisesRegex(ValueError, "exactly one"):
            NiuFNNRange(SimpleNamespace(input_elements=3, input_pairs=6, input_freq_bins=2))


if __name__ == "__main__":
    unittest.main()
