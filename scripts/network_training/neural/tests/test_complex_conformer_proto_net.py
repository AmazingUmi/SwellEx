"""Contract, capacity, ablation, and numerical invariant tests for `ComplexConformerProtoNet`."""
from __future__ import annotations

import ast
import copy
import itertools
from pathlib import Path
import unittest

import torch
from torch import nn

from scripts.network_training.catalog import TOPIC05_NEURAL_MODELS, resolve_selection
from scripts.network_training.neural.data import RbdRangeH5Dataset, ScmRangeH5Dataset
from scripts.network_training.neural.model import (
    MODEL_REGISTRY,
    build_model,
    build_model_config,
    model_uses_dataset_input_norm,
)
from scripts.network_training.neural.models.complex_conformer_proto_net import (
    ComplexConformerProtoNet,
)
from scripts.network_training.neural.models.configs import (
    RbdComplexConformerProtoNetConfig,
    ScmComplexConformerProtoNetConfig,
)
from scripts.network_training.neural.native_data import (
    IndexedRbdDataset,
    IndexedScmDataset,
    dataset_class_for_model,
)


MODEL_SOURCE_PATH = (
    Path(__file__).resolve().parents[1] / "models" / "complex_conformer_proto_net.py"
)


class ComplexConformerProtoNetTests(unittest.TestCase):
    def test_registry_dataset_routing_and_source_isolation_contracts(self) -> None:
        self.assertEqual(
            TOPIC05_NEURAL_MODELS,
            {"complex_ConformerProtoNet": "complex_conformer_proto_net_range"},
        )
        for method, default_ds, expected_ds in (
            ("RBD", RbdRangeH5Dataset, IndexedRbdDataset),
            ("SCM", ScmRangeH5Dataset, IndexedScmDataset),
        ):
            sel = resolve_selection(method, "complex_ConformerProtoNet")
            model_name = sel["model"]
            self.assertIn(model_name, MODEL_REGISTRY)
            self.assertFalse(model_uses_dataset_input_norm(model_name))
            _, model_cls = MODEL_REGISTRY[model_name]
            self.assertIs(model_cls, ComplexConformerProtoNet)
            self.assertIs(model_cls.DATASET_INPUT_NORM, False)
            self.assertIs(dataset_class_for_model(model_name, default_ds), expected_ds)

        tree = ast.parse(
            MODEL_SOURCE_PATH.read_text(encoding="utf-8"),
            filename=str(MODEL_SOURCE_PATH),
        )
        allowed_abs_imports = {
            "__future__",
            "collections.abc",
            "math",
            "typing",
            "torch",
            "torch.nn.functional",
        }
        allowed_rel_imports = {"configs", "heads"}
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    self.assertIn(alias.name, allowed_abs_imports)
            elif isinstance(node, ast.ImportFrom):
                if node.level == 0:
                    self.assertIn(node.module, allowed_abs_imports)
                else:
                    self.assertEqual(node.level, 1)
                    self.assertIn(node.module, allowed_rel_imports)

        cproto_cls_nodes = [
            node
            for node in tree.body
            if isinstance(node, ast.ClassDef) and node.name == "ComplexConformerProtoNet"
        ]
        self.assertEqual(len(cproto_cls_nodes), 1)
        cls_node = cproto_cls_nodes[0]

        for item in cls_node.body:
            if isinstance(item, ast.FunctionDef) and item.name != "__init__":
                for sub in ast.walk(item):
                    if isinstance(sub, (ast.If, ast.IfExp)):
                        test_dump = ast.dump(sub.test)
                        self.assertNotIn(
                            "is_rbd",
                            test_dump,
                            f"Forbidden route-asymmetric branch on is_rbd in {item.name}",
                        )

    def test_default_parameter_budget_and_exact_route_delta(self) -> None:
        scm_name = resolve_selection("SCM", "complex_ConformerProtoNet")["model"]
        rbd_name = resolve_selection("RBD", "complex_ConformerProtoNet")["model"]

        scm_cfg = build_model_config(scm_name, (2, 231, 23))
        rbd_cfg = build_model_config(rbd_name, (2, 21, 23))
        scm_net = build_model(scm_name, scm_cfg)
        rbd_net = build_model(rbd_name, rbd_cfg)

        scm_total = sum(p.numel() for p in scm_net.parameters())
        scm_trainable = sum(p.numel() for p in scm_net.parameters() if p.requires_grad)
        rbd_total = sum(p.numel() for p in rbd_net.parameters())
        rbd_trainable = sum(p.numel() for p in rbd_net.parameters() if p.requires_grad)

        self.assertEqual(scm_total, scm_trainable)
        self.assertEqual(rbd_total, rbd_trainable)
        self.assertEqual(scm_total, 174_614)
        self.assertEqual(rbd_total, 174_374)
        self.assertGreaterEqual(scm_total, 172_000)
        self.assertLessEqual(scm_total, 177_000)
        self.assertGreaterEqual(rbd_total, 172_000)
        self.assertLessEqual(rbd_total, 177_000)
        self.assertEqual(scm_total - rbd_total, 240)

        for name, net in (("eta_weight", scm_net), ("eta_bias", scm_net)):
            buf_dict = dict(net.named_buffers())
            param_dict = dict(net.named_parameters())
            self.assertIn(name, buf_dict)
            self.assertNotIn(name, param_dict)

        for b1, b2, b3, b4 in itertools.product((True, False), repeat=4):
            s_cfg = build_model_config(
                scm_name,
                (2, 231, 23),
                use_striation_branch=b1,
                use_contrast_calibration=b2,
                use_memory_rnc=b3,
                use_multiscale_tangent=b4,
            )
            r_cfg = build_model_config(
                rbd_name,
                (2, 21, 23),
                use_striation_branch=b1,
                use_contrast_calibration=b2,
                use_memory_rnc=b3,
                use_multiscale_tangent=b4,
            )
            s_params = sum(p.numel() for p in build_model(scm_name, s_cfg).parameters())
            r_params = sum(p.numel() for p in build_model(rbd_name, r_cfg).parameters())
            self.assertEqual(s_params - r_params, 240)

    def test_all_16_switch_combinations_across_routes_and_freq_grids(self) -> None:
        train_y_km = torch.tensor([[0.85], [1.10], [1.40], [1.75], [2.05], [2.40]])
        train_ids = [1, 4, 8, 12, 17, 23]
        y_mean = float(train_y_km.mean())
        y_std = float(train_y_km.std(unbiased=False))

        for method, rows in (("RBD", 21), ("SCM", 231)):
            model_name = resolve_selection(method, "complex_ConformerProtoNet")["model"]
            for freq_bins in (22, 23, 64):
                shape = (2, rows, freq_bins)
                feats_pool = torch.randn(6, *shape)
                query_feats = torch.randn(3, *shape)
                for b1, b2, b3, b4 in itertools.product((True, False), repeat=4):
                    with self.subTest(
                        method=method,
                        freq_bins=freq_bins,
                        striation=b1,
                        contrast=b2,
                        mem_rnc=b3,
                        ms_tan=b4,
                    ):
                        torch.manual_seed(2026)
                        cfg = build_model_config(
                            model_name,
                            shape,
                            base_channels=8,
                            dropout=0.15,
                            use_striation_branch=b1,
                            use_contrast_calibration=b2,
                            use_memory_rnc=b3,
                            use_multiscale_tangent=b4,
                        )
                        net = build_model(model_name, cfg)
                        if b1:
                            self.assertIsNotNone(net.seq_proj)
                            self.assertIsNotNone(net.conformer)
                            self.assertIsNotNone(net.attn_pool)
                            self.assertIsNotNone(net.str_proj)
                            self.assertIsNotNone(net.aux_proj)
                            self.assertIsNotNone(net.alpha_gate)
                        else:
                            self.assertIsNone(net.seq_proj)
                            self.assertIsNone(net.conformer)
                            self.assertIsNone(net.attn_pool)
                            self.assertIsNone(net.str_proj)
                            self.assertIsNone(net.aux_proj)
                            self.assertIsNone(net.alpha_gate)

                        if b4:
                            self.assertIsNotNone(net.log_scales)
                            self.assertIsNotNone(net.scale_gate)
                            self.assertIsNotNone(net.tangent_net)
                            self.assertIsNone(net.logit_scale)
                            self.assertIsNone(net.fallback_residual_head)
                        else:
                            self.assertIsNone(net.log_scales)
                            self.assertIsNone(net.scale_gate)
                            self.assertIsNone(net.tangent_net)
                            self.assertIsNotNone(net.logit_scale)
                            self.assertIsNotNone(net.fallback_residual_head)

                        net.configure_training(train_y_km, y_mean, y_std, train_indices=train_ids)
                        net.train()

                        for start, stop in ((0, 4), (2, 6)):
                            sub_f = feats_pool[start:stop].clone().detach().requires_grad_(True)
                            sub_ids = torch.tensor(train_ids[start:stop], dtype=torch.long)
                            sub_y_km = train_y_km[start:stop]
                            sub_y_norm = (sub_y_km - y_mean) / y_std

                            pred, aux = net.forward_with_aux(
                                {"features": sub_f, "sample_id": sub_ids}
                            )
                            self.assertEqual(tuple(pred.shape), (stop - start, 1))
                            self.assertTrue(bool(torch.isfinite(pred).all()))
                            self.assertEqual("y_aux_nw" in aux, b1)

                            loss = net.compute_loss(aux, sub_y_norm, sub_y_km)
                            self.assertEqual(loss.ndim, 0)
                            self.assertTrue(bool(torch.isfinite(loss)))

                            net.zero_grad(set_to_none=True)
                            loss.backward()
                            self.assertIsNotNone(sub_f.grad)
                            self.assertTrue(bool(torch.isfinite(sub_f.grad).all()))
                            for pname, param in net.named_parameters():
                                if param.requires_grad:
                                    self.assertIsNotNone(param.grad, f"Missing grad on {pname}")
                                    self.assertTrue(
                                        bool(torch.isfinite(param.grad).all()),
                                        f"Nonfinite grad on {pname}",
                                    )
                            self.assertFalse(any(k.startswith("_last") for k in vars(net)))

                        summary = net.on_epoch_end()
                        self.assertEqual(summary["valid_prototypes"], 6)
                        self.assertEqual(summary["epochs_updated"], 1)

                        net.eval()
                        with torch.no_grad():
                            eval_pred, eval_aux = net.forward_with_aux(query_feats)
                            eval_y_km = torch.tensor([[1.0], [1.5], [2.1]])
                            eval_y_norm = (eval_y_km - y_mean) / y_std
                            eval_loss = net.compute_loss(eval_aux, eval_y_norm, eval_y_km)
                        self.assertEqual(tuple(eval_pred.shape), (3, 1))
                        self.assertTrue(bool(torch.isfinite(eval_pred).all()))
                        self.assertTrue(bool(torch.isfinite(eval_loss)))

        # Also verify degenerate tiny spatial/frequency grids (E=1, F=1 and F=5 < kernel 7).
        tiny_cfg = RbdComplexConformerProtoNetConfig(
            input_elements=1, input_freq_bins=1, base_channels=4, dropout=0.0
        )
        tiny_net = ComplexConformerProtoNet(tiny_cfg)
        tiny_net.configure_training([1.0, 2.0, 3.0], 2.0, 0.8, train_indices=[0, 1, 2])
        tiny_net.train()
        tiny_x = torch.zeros(3, 2, 1, 1, requires_grad=True)
        p_tiny, aux_tiny = tiny_net.forward_with_aux(
            {"features": tiny_x, "sample_id": torch.tensor([0, 1, 2])}
        )
        l_tiny = tiny_net.compute_loss(
            aux_tiny,
            torch.tensor([[-1.25], [0.0], [1.25]]),
            torch.tensor([[1.0], [2.0], [3.0]]),
        )
        l_tiny.backward()
        self.assertTrue(bool(torch.isfinite(p_tiny).all()))
        self.assertTrue(bool(torch.isfinite(l_tiny)))
        self.assertTrue(bool(torch.isfinite(tiny_x.grad).all()))

    def test_intrastep_momentum_refresh_vs_epoch_end_refresh(self) -> None:
        model_name = resolve_selection("SCM", "complex_ConformerProtoNet")["model"]
        shape = (2, 231, 23)
        train_y_km = torch.tensor(
            [[0.80], [1.05], [1.30], [1.55], [1.80], [2.05], [2.30], [2.55]]
        )
        train_ids = [2, 5, 9, 14, 18, 25, 31, 40]
        y_mean = float(train_y_km.mean())
        y_std = float(train_y_km.std(unbiased=False))

        torch.manual_seed(2026)
        feats_all = torch.randn(8, *shape)

        # Case A: use_memory_rnc=True populates state["valid"] immediately inside compute_loss
        torch.manual_seed(2026)
        cfg_mem = build_model_config(model_name, shape, base_channels=8, use_memory_rnc=True)
        net_mem = build_model(model_name, cfg_mem)
        net_mem.configure_training(train_y_km, y_mean, y_std, train_indices=train_ids)
        net_mem.train()
        state_mem = net_mem._support_state
        assert state_mem is not None
        self.assertFalse(bool(state_mem["valid"].any()))

        f1 = feats_all[:4].clone().detach().requires_grad_(True)
        ids1 = torch.tensor(train_ids[:4], dtype=torch.long)
        y1_km = train_y_km[:4]
        _, aux1 = net_mem.forward_with_aux({"features": f1, "sample_id": ids1})
        self.assertFalse(bool(state_mem["valid"].any()))
        loss1 = net_mem.compute_loss(aux1, (y1_km - y_mean) / y_std, y1_km)
        self.assertTrue(bool(torch.isfinite(loss1)))
        self.assertEqual(state_mem["valid"].tolist(), [True, True, True, True, False, False, False, False])
        slot2_step1 = state_mem["embeds"][2].clone()
        self.assertTrue(torch.allclose(state_mem["embeds"][:4].norm(dim=-1), torch.ones(4), atol=1e-5))

        # Step 2 overlaps indices [2, 3] and adds [4, 5], using [0, 1] as out-of-batch memory
        f2 = feats_all[2:6].clone().detach().requires_grad_(True)
        ids2 = torch.tensor(train_ids[2:6], dtype=torch.long)
        y2_km = train_y_km[2:6]
        _, aux2 = net_mem.forward_with_aux({"features": f2, "sample_id": ids2})
        loss2 = net_mem.compute_loss(aux2, (y2_km - y_mean) / y_std, y2_km)
        loss2.backward()
        self.assertTrue(bool(torch.isfinite(loss2)))
        self.assertEqual(state_mem["valid"].tolist(), [True, True, True, True, True, True, False, False])
        expected_blend = torch.nn.functional.normalize(
            0.50 * slot2_step1
            + 0.50
            * torch.nn.functional.normalize(aux2["z"][0].detach().cpu(), p=2.0, dim=-1, eps=1.0e-6),
            p=2.0,
            dim=-1,
            eps=1.0e-6,
        )
        self.assertTrue(torch.allclose(state_mem["embeds"][2], expected_blend, atol=1e-6))
        net_mem.on_epoch_end()
        self.assertEqual(int(state_mem["pending_count"].sum().item()), 0)

        # Case B: use_memory_rnc=False leaves state["valid"] False until on_epoch_end()
        torch.manual_seed(2026)
        cfg_inb = build_model_config(model_name, shape, base_channels=8, use_memory_rnc=False)
        net_inb = build_model(model_name, cfg_inb)
        net_inb.configure_training(train_y_km, y_mean, y_std, train_indices=train_ids)
        net_inb.train()
        state_inb = net_inb._support_state
        assert state_inb is not None

        for start, stop in ((0, 4), (2, 6)):
            fb = feats_all[start:stop].clone().detach().requires_grad_(True)
            ids_b = torch.tensor(train_ids[start:stop], dtype=torch.long)
            yb_km = train_y_km[start:stop]
            _, aux_b = net_inb.forward_with_aux({"features": fb, "sample_id": ids_b})
            loss_b = net_inb.compute_loss(aux_b, (yb_km - y_mean) / y_std, yb_km)
            loss_b.backward()
            self.assertFalse(bool(state_inb["valid"].any()))
            self.assertEqual(float(state_inb["embeds"].abs().max().item()), 0.0)

        self.assertEqual(state_inb["pending_count"].tolist(), [1, 1, 2, 2, 1, 1, 0, 0])
        net_inb.on_epoch_end()
        self.assertEqual(state_inb["valid"].tolist(), [True, True, True, True, True, True, False, False])
        self.assertTrue(torch.allclose(state_inb["embeds"][:6].norm(dim=-1), torch.ones(6), atol=1e-5))

    def test_eval_invariances_contrast_calibration_and_checkpoint_roundtrip(self) -> None:
        for method, rows in (("RBD", 21), ("SCM", 231)):
            with self.subTest(method=method):
                torch.manual_seed(2026)
                model_name = resolve_selection(method, "complex_ConformerProtoNet")["model"]
                shape = (2, rows, 23)
                cfg = build_model_config(model_name, shape, base_channels=16, dropout=0.15)
                net = build_model(model_name, cfg)

                n_train = 20
                train_y_km = torch.linspace(0.8, 3.6, n_train).unsqueeze(1)
                train_ids = [i * 3 + 1 for i in range(n_train)]
                y_mean = float(train_y_km.mean())
                y_std = float(train_y_km.std(unbiased=False))
                net.configure_training(train_y_km, y_mean, y_std, train_indices=train_ids)

                train_feats = torch.randn(n_train, *shape)
                for _ in range(2):
                    net.train()
                    for start in range(0, n_train, 5):
                        stop = start + 5
                        sub_f = train_feats[start:stop].clone().detach().requires_grad_(True)
                        sub_ids = torch.tensor(train_ids[start:stop], dtype=torch.long)
                        sub_y_km = train_y_km[start:stop]
                        _, aux = net.forward_with_aux({"features": sub_f, "sample_id": sub_ids})
                        loss = net.compute_loss(aux, (sub_y_km - y_mean) / y_std, sub_y_km)
                        net.zero_grad(set_to_none=True)
                        loss.backward()
                    net.on_epoch_end()

                self.assertTrue(bool(net.contrast_ready))
                self.assertFalse(any(isinstance(m, nn.LayerNorm) for m in net.modal_proj.modules()))

                net.eval()
                assert net._support_state is not None
                cv_before = net.running_cv.clone()
                embeds_before = net._support_state["embeds"].clone()

                q = torch.randn(5, *shape)
                with torch.no_grad():
                    pred_bare = net(q)
                    pred_mapping = net(
                        {"features": q, "sample_id": torch.tensor([1, 4, 999, 1000, 7])}
                    )
                    pred_split = torch.cat([net(q[:2]), net(q[2:])], dim=0)
                    perm = torch.tensor([4, 1, 3, 0, 2], dtype=torch.long)
                    pred_perm = net(q[perm])

                self.assertTrue(torch.allclose(pred_bare, pred_mapping, atol=1e-6, rtol=1e-6))
                self.assertTrue(torch.allclose(pred_bare, pred_split, atol=1e-6, rtol=1e-6))
                self.assertTrue(torch.allclose(pred_bare[perm], pred_perm, atol=1e-6, rtol=1e-6))
                self.assertTrue(torch.equal(net.running_cv, cv_before))
                self.assertTrue(torch.equal(net._support_state["embeds"], embeds_before))
                self.assertEqual(int(net._support_state["pending_count"].sum().item()), 0)

                # Verify contrast calibration acts in eval() without LayerNorm cancellation,
                # including suppressed gain (0.75 <= g < 1.0 where ReLU never clips).
                saved_cv = float(net.running_cv.item())
                with torch.no_grad():
                    net.running_cv.fill_(0.05)
                    h_low, z_low, _, _ = net._encode_features(q)
                    pred_low = net(q)

                    net.running_cv.fill_(2.50)
                    h_high, z_high, _, _ = net._encode_features(q)
                    pred_high = net(q)

                    net.running_cv.fill_(saved_cv)

                self.assertGreater(float((h_high - h_low).abs().max().item()), 1e-3)
                self.assertGreater(float((z_high - z_low).abs().max().item()), 1e-3)
                self.assertGreater(float((pred_high - pred_low).abs().max().item()), 1e-5)

                # Verify high-coherence damping gate eta decreases monotonically in (0.65, 1.0)
                c_low_coh = torch.tensor([[-0.5, 0.1, 0.1]], dtype=torch.float32)
                c_high_coh = torch.tensor([[0.5, 0.9, 0.9]], dtype=torch.float32)
                eta_low = 1.0 - net.eta_damping * torch.sigmoid(
                    c_low_coh @ net.eta_weight.unsqueeze(-1) + net.eta_bias
                )
                eta_high = 1.0 - net.eta_damping * torch.sigmoid(
                    c_high_coh @ net.eta_weight.unsqueeze(-1) + net.eta_bias
                )
                self.assertGreater(float(eta_low.item()), float(eta_high.item()))
                self.assertGreater(float(eta_high.item()), 0.65)
                self.assertLess(float(eta_low.item()), 1.0)

                # Fresh instance load_state_dict(..., strict=True) roundtrip < 1e-6 without configure_training()
                restored = build_model(model_name, cfg)
                restored.load_state_dict(copy.deepcopy(net.state_dict()), strict=True)
                restored.eval()
                with torch.no_grad():
                    pred_restored = restored(q)
                max_err = float((pred_bare - pred_restored).abs().max().item())
                self.assertLess(max_err, 1.0e-6)

    def test_validation_and_rejection_contracts(self) -> None:
        with self.assertRaises(ValueError):
            ComplexConformerProtoNet(
                RbdComplexConformerProtoNetConfig(input_elements=21, input_freq_bins=23, base_channels=0)
            )
        with self.assertRaises(ValueError):
            ComplexConformerProtoNet(
                ScmComplexConformerProtoNetConfig(input_pairs=231, input_freq_bins=23, dropout=1.0)
            )
        with self.assertRaises(ValueError):
            ComplexConformerProtoNet(
                RbdComplexConformerProtoNetConfig(
                    input_elements=21,
                    input_freq_bins=23,
                    use_memory_rnc=1,  # type: ignore[arg-type]
                )
            )

        net = ComplexConformerProtoNet(
            RbdComplexConformerProtoNetConfig(
                input_elements=21,
                input_freq_bins=23,
                base_channels=8,
                use_memory_rnc=False,
            )
        )
        x = torch.randn(3, 2, 21, 23)
        with self.assertRaisesRegex(ValueError, "unconfigured"):
            net(x)

        net.configure_training([1.0, 2.0, 3.0], 2.0, 0.8, train_indices=[2, 5, 9])
        net.eval()
        with self.assertRaisesRegex(ValueError, "no synchronized support prototypes"):
            net(x)

        net.train()
        with self.assertRaisesRegex(ValueError, "sample_id"):
            net(x)
        with self.assertRaisesRegex(ValueError, "outside the training partition"):
            net({"features": x, "sample_id": torch.tensor([2, 5, 99])})

        _, aux = net.forward_with_aux({"features": x, "sample_id": torch.tensor([2, 5, 9])})
        with self.assertRaisesRegex(ValueError, "do not match training labels"):
            net.compute_loss(
                aux,
                torch.zeros((3, 1)),
                torch.tensor([[9.9], [2.0], [3.0]]),
            )

        with self.assertRaisesRegex(ValueError, "extra-state"):
            net.set_extra_state({"version": 999, "support_state": None})


if __name__ == "__main__":
    unittest.main()
