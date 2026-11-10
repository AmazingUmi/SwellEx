"""Contract and numerical invariant tests for Topic 04 small-sample audio neural models."""
from __future__ import annotations

import copy
import unittest

import torch

from scripts.network_training.catalog import TOPIC04_NEURAL_MODELS, resolve_selection
from scripts.network_training.neural.data import RbdRangeH5Dataset, ScmRangeH5Dataset
from scripts.network_training.neural.model import (
    MODEL_REGISTRY,
    build_model,
    build_model_config,
    model_uses_dataset_input_norm,
)
from scripts.network_training.neural.native_data import (
    IndexedRbdDataset,
    IndexedScmDataset,
    dataset_class_for_model,
)


class Topic04AudioModelsContractTests(unittest.TestCase):
    def test_registry_and_dataset_routing(self) -> None:
        self.assertEqual(
            set(TOPIC04_NEURAL_MODELS),
            {
                "audio_FilterMixNet",
                "audio_BCSubSpecNet",
                "audio_SpecMAENet",
                "audio_ProtoKernelNet",
            },
        )
        for method, default_ds in (("RBD", RbdRangeH5Dataset), ("SCM", ScmRangeH5Dataset)):
            for arch in TOPIC04_NEURAL_MODELS:
                sel = resolve_selection(method, arch)
                model_name = sel["model"]
                self.assertIn(model_name, MODEL_REGISTRY)
                self.assertFalse(model_uses_dataset_input_norm(model_name))
                ds_cls = dataset_class_for_model(model_name, default_ds)
                if arch == "audio_ProtoKernelNet":
                    expected_ds = IndexedRbdDataset if method == "RBD" else IndexedScmDataset
                    self.assertIs(ds_cls, expected_ds)
                else:
                    self.assertIs(ds_cls, default_ds)

    def test_stateless_models_forward_backward_across_freq_grids(self) -> None:
        stateless_archs = ("audio_FilterMixNet", "audio_BCSubSpecNet", "audio_SpecMAENet")
        for method, rows in (("RBD", 21), ("SCM", 231)):
            for arch in stateless_archs:
                model_name = resolve_selection(method, arch)["model"]
                for freq_bins in (22, 23, 64):
                    for dropout in (0.0, 0.15):
                        with self.subTest(method=method, arch=arch, freq_bins=freq_bins, dropout=dropout):
                            torch.manual_seed(2026)
                            shape = (2, rows, freq_bins)
                            cfg = build_model_config(model_name, shape, base_channels=8, dropout=dropout)
                            net = build_model(model_name, cfg)
                            net.train()
                            x = torch.randn(4, *shape, requires_grad=True)
                            y_norm = torch.tensor([[-1.1], [-0.2], [0.4], [1.3]])
                            y_km = torch.tensor([[0.8], [1.2], [1.5], [2.0]])
                            if hasattr(net, "forward_with_aux") and hasattr(net, "auxiliary_loss"):
                                pred, aux = net.forward_with_aux(x)
                                self.assertIsInstance(aux, dict)
                                aux_loss = net.auxiliary_loss(aux, y_norm, y_km)
                                self.assertTrue(bool(torch.isfinite(aux_loss).all()))
                                loss = torch.nn.functional.smooth_l1_loss(pred, y_norm, beta=0.5) + aux_loss
                            else:
                                pred = net(x)
                                loss = torch.nn.functional.smooth_l1_loss(pred, y_norm, beta=0.5)
                            self.assertEqual(tuple(pred.shape), (4, 1))
                            self.assertTrue(bool(torch.isfinite(pred).all()))
                            loss.backward()
                            self.assertIsNotNone(x.grad)
                            self.assertTrue(bool(torch.isfinite(x.grad).all()))
                            for pname, param in net.named_parameters():
                                if param.requires_grad:
                                    self.assertIsNotNone(param.grad, f"Missing grad on {pname}")
                                    self.assertTrue(bool(torch.isfinite(param.grad).all()), f"Nonfinite grad on {pname}")
                            self.assertFalse(any(k.startswith("_last") for k in vars(net)))

                            net.eval()
                            with torch.no_grad():
                                eval_pred_full = net(x.detach())
                                eval_pred_parts = torch.cat([net(x[:1].detach()), net(x[1:].detach())], dim=0)
                            self.assertTrue(torch.allclose(eval_pred_full, eval_pred_parts, atol=1e-5, rtol=1e-5))
                            if hasattr(net, "forward_with_aux") and hasattr(net, "auxiliary_loss"):
                                with torch.no_grad():
                                    _, val_aux = net.forward_with_aux(x.detach())
                                    val_aux_loss = net.auxiliary_loss(val_aux, y_norm, y_km)
                                self.assertEqual(float(val_aux_loss), 0.0)

    def test_proto_kernel_net_state_roundtrip_eval_invariance_and_ablations(self) -> None:
        ablation_combos = (
            (True, True, True, True),
            (False, True, True, True),
            (True, False, True, True),
            (True, True, False, True),
            (True, True, True, False),
        )
        for method, rows in (("RBD", 21), ("SCM", 231)):
            model_name = resolve_selection(method, "audio_ProtoKernelNet")["model"]
            shape = (2, rows, 23)
            for bc_flag, fm_flag, rnc_flag, res_flag in ablation_combos:
                with self.subTest(method=method, bc=bc_flag, fm=fm_flag, rnc=rnc_flag, res=res_flag):
                    torch.manual_seed(2026)
                    cfg = build_model_config(
                        model_name,
                        shape,
                        base_channels=8,
                        dropout=0.1,
                        use_bc_backbone=bc_flag,
                        use_filter_mix=fm_flag,
                        use_rnc_loss=rnc_flag,
                        use_local_residual=res_flag,
                    )
                    net = build_model(model_name, cfg)
                    train_y_km = torch.tensor([[0.85], [1.05], [1.35], [1.65], [1.95], [2.25]])
                    train_ids = [2, 5, 9, 14, 18, 25]
                    y_mean = float(train_y_km.mean())
                    y_std = float(train_y_km.std(unbiased=False))
                    net.configure_training(train_y_km, y_mean, y_std, train_indices=train_ids)

                    # Epoch 1 in two mini-batches to exercise partial & full memory bank commits
                    net.train()
                    feats_all = torch.randn(6, *shape)
                    for start, stop in ((0, 4), (2, 6)):
                        sub_f = feats_all[start:stop].clone().detach().requires_grad_(True)
                        sub_ids = torch.tensor(train_ids[start:stop], dtype=torch.long)
                        sub_y_km = train_y_km[start:stop]
                        sub_y_norm = (sub_y_km - y_mean) / y_std
                        pred, aux = net.forward_with_aux({"features": sub_f, "sample_id": sub_ids})
                        self.assertEqual(tuple(pred.shape), (stop - start, 1))
                        loss = net.compute_loss(aux, sub_y_norm, sub_y_km)
                        self.assertTrue(bool(torch.isfinite(loss)))
                        net.zero_grad(set_to_none=True)
                        loss.backward()
                        self.assertIsNotNone(sub_f.grad)
                        self.assertTrue(bool(torch.isfinite(sub_f.grad).all()))
                        for pname, param in net.named_parameters():
                            if param.requires_grad:
                                self.assertIsNotNone(param.grad, f"Missing grad on {pname}")
                                self.assertTrue(bool(torch.isfinite(param.grad).all()), f"Nonfinite grad on {pname}")
                    net.on_epoch_end()
                    self.assertFalse(any(k.startswith("_last") for k in vars(net)))

                    # Epoch 2 exercises out-of-batch committed memory prototypes + live Leave-One-Out
                    net.train()
                    sub_f2 = feats_all[:3].clone().detach().requires_grad_(True)
                    pred2, aux2 = net.forward_with_aux(
                        {"features": sub_f2, "sample_id": torch.tensor(train_ids[:3], dtype=torch.long)}
                    )
                    loss2 = net.compute_loss(aux2, (train_y_km[:3] - y_mean) / y_std, train_y_km[:3])
                    self.assertTrue(bool(torch.isfinite(loss2)))
                    net.zero_grad(set_to_none=True)
                    loss2.backward()
                    net.on_epoch_end()

                    # Eval: batch-size invariance, permutation invariance, and bare-tensor support
                    net.eval()
                    query_feats = torch.randn(5, *shape)
                    with torch.no_grad():
                        pred_dict = net({"features": query_feats, "sample_id": torch.tensor([100, 101, 102, 103, 104])})
                        pred_bare = net(query_feats)
                        pred_split = torch.cat([net(query_feats[:2]), net(query_feats[2:])], dim=0)
                        perm = torch.tensor([3, 0, 4, 1, 2], dtype=torch.long)
                        pred_perm = net(query_feats[perm])
                    self.assertTrue(torch.allclose(pred_dict, pred_bare, atol=1e-6, rtol=1e-5))
                    self.assertTrue(torch.allclose(pred_bare, pred_split, atol=1e-6, rtol=1e-5))
                    self.assertTrue(torch.allclose(pred_bare[perm], pred_perm, atol=1e-6, rtol=1e-5))

                    # Checkpoint state_dict roundtrip without configure_training
                    restored = build_model(model_name, cfg)
                    restored.load_state_dict(copy.deepcopy(net.state_dict()), strict=True)
                    restored.eval()
                    with torch.no_grad():
                        pred_restored = restored(query_feats)
                    self.assertTrue(torch.allclose(pred_bare, pred_restored, atol=1e-6, rtol=1e-5))


if __name__ == "__main__":
    unittest.main()
