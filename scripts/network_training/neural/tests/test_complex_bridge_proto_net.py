"""Contract, capacity, constructive bridge equivalence, ablation, and invariant tests for `ComplexBridgeProtoNet`."""
from __future__ import annotations

import ast
import copy
import itertools
from pathlib import Path
import unittest

import torch
from torch import nn

from scripts.network_training.catalog import TOPIC06_NEURAL_MODELS, resolve_selection
from scripts.network_training.neural.data import RbdRangeH5Dataset, ScmRangeH5Dataset
from scripts.network_training.neural.model import (
    MODEL_REGISTRY,
    build_model,
    build_model_config,
    model_uses_dataset_input_norm,
)
from scripts.network_training.neural.models.audio_proto_kernel_net import (
    AudioProtoKernelNet,
)
from scripts.network_training.neural.models.complex_bridge_proto_net import (
    ComplexBridgeProtoNet,
    _RealBatchRenorm2d,
)
from scripts.network_training.neural.models.configs import (
    RbdAudioProtoKernelNetConfig,
    RbdComplexBridgeProtoNetConfig,
    ScmAudioProtoKernelNetConfig,
    ScmComplexBridgeProtoNetConfig,
)
from scripts.network_training.neural.native_data import (
    IndexedRbdDataset,
    IndexedScmDataset,
    dataset_class_for_model,
)


MODEL_SOURCE_PATH = (
    Path(__file__).resolve().parents[1] / "models" / "complex_bridge_proto_net.py"
)


class ComplexBridgeProtoNetTests(unittest.TestCase):
    def test_registry_dataset_routing_and_source_isolation_contracts(self) -> None:
        self.assertEqual(
            TOPIC06_NEURAL_MODELS,
            {"complex_BridgeProtoNet": "complex_bridge_proto_net_range"},
        )
        for method, default_ds, expected_ds in (
            ("RBD", RbdRangeH5Dataset, IndexedRbdDataset),
            ("SCM", ScmRangeH5Dataset, IndexedScmDataset),
        ):
            sel = resolve_selection(method, "complex_BridgeProtoNet")
            model_name = sel["model"]
            self.assertIn(model_name, MODEL_REGISTRY)
            self.assertFalse(model_uses_dataset_input_norm(model_name))
            _, model_cls = MODEL_REGISTRY[model_name]
            self.assertIs(model_cls, ComplexBridgeProtoNet)
            self.assertIs(model_cls.DATASET_INPUT_NORM, False)
            self.assertIs(dataset_class_for_model(model_name, default_ds), expected_ds)

        tree = ast.parse(
            MODEL_SOURCE_PATH.read_text(encoding="utf-8"),
            filename=str(MODEL_SOURCE_PATH),
        )
        allowed_abs_imports = {
            "__future__",
            "collections.abc",
            "contextlib",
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

        bproto_cls_nodes = [
            node
            for node in tree.body
            if isinstance(node, ast.ClassDef) and node.name == "ComplexBridgeProtoNet"
        ]
        self.assertEqual(len(bproto_cls_nodes), 1)
        cls_node = bproto_cls_nodes[0]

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

    def test_default_parameter_budget_constructive_bridge_equivalence_and_rho_sup(self) -> None:
        scm_name = resolve_selection("SCM", "complex_BridgeProtoNet")["model"]
        rbd_name = resolve_selection("RBD", "complex_BridgeProtoNet")["model"]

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
        self.assertEqual(scm_total, 168_084)
        self.assertEqual(rbd_total, 167_844)
        self.assertLessEqual(scm_total, 174_627)
        self.assertLessEqual(rbd_total, 174_387)
        self.assertEqual(scm_total - rbd_total, 240)

        for name in ("eta_weight", "eta_bias", "rho_sup"):
            buf_dict = dict(scm_net.named_buffers())
            param_dict = dict(scm_net.named_parameters())
            self.assertIn(name, buf_dict)
            self.assertNotIn(name, param_dict)

        for b1, b2, b3, b4 in itertools.product((True, False), repeat=4):
            s_cfg = build_model_config(
                scm_name,
                (2, 231, 23),
                use_radial_clean=b1,
                use_striation_product=b2,
                use_hybrid_ld_readout=b3,
                use_batch_renorm=b4,
            )
            r_cfg = build_model_config(
                rbd_name,
                (2, 21, 23),
                use_radial_clean=b1,
                use_striation_product=b2,
                use_hybrid_ld_readout=b3,
                use_batch_renorm=b4,
            )
            s_params = sum(p.numel() for p in build_model(scm_name, s_cfg).parameters())
            r_params = sum(p.numel() for p in build_model(rbd_name, r_cfg).parameters())
            self.assertEqual(s_params - r_params, 240)

        # Constructive Bridge A equivalence at (False, False, False, False)
        scm_ffff_cfg = ScmComplexBridgeProtoNetConfig(
            input_pairs=231,
            input_freq_bins=23,
            base_channels=16,
            dropout=0.15,
            use_radial_clean=False,
            use_striation_product=False,
            use_hybrid_ld_readout=False,
            use_batch_renorm=False,
        )
        rbd_ffff_cfg = RbdComplexBridgeProtoNetConfig(
            input_elements=21,
            input_freq_bins=23,
            base_channels=16,
            dropout=0.15,
            use_radial_clean=False,
            use_striation_product=False,
            use_hybrid_ld_readout=False,
            use_batch_renorm=False,
        )
        torch.manual_seed(2026)
        scm_ffff = ComplexBridgeProtoNet(scm_ffff_cfg)
        torch.manual_seed(2026)
        scm_bridge_a = AudioProtoKernelNet(
            ScmAudioProtoKernelNetConfig(
                input_pairs=231,
                input_freq_bins=23,
                base_channels=16,
                dropout=0.15,
                use_bc_backbone=False,
                use_filter_mix=True,
                use_rnc_loss=True,
                use_local_residual=True,
            )
        )
        torch.manual_seed(2026)
        rbd_ffff = ComplexBridgeProtoNet(rbd_ffff_cfg)
        torch.manual_seed(2026)
        rbd_bridge_a = AudioProtoKernelNet(
            RbdAudioProtoKernelNetConfig(
                input_elements=21,
                input_freq_bins=23,
                base_channels=16,
                dropout=0.15,
                use_bc_backbone=False,
                use_filter_mix=True,
                use_rnc_loss=True,
                use_local_residual=True,
            )
        )
        self.assertEqual(sum(p.numel() for p in scm_ffff.parameters()), 120_834)
        self.assertEqual(sum(p.numel() for p in rbd_ffff.parameters()), 120_594)
        self.assertEqual(
            sum(p.numel() for p in scm_ffff.parameters()),
            sum(p.numel() for p in scm_bridge_a.parameters()),
        )
        self.assertEqual(
            sum(p.numel() for p in rbd_ffff.parameters()),
            sum(p.numel() for p in rbd_bridge_a.parameters()),
        )

        # Verify forward, loss, and on_epoch_end EMA equivalence with Bridge A
        train_y = torch.tensor([[0.9], [1.2], [1.6], [2.1]])
        train_ids = torch.tensor([1, 3, 5, 8], dtype=torch.long)
        y_m, y_s = float(train_y.mean()), float(train_y.std(unbiased=False))
        y_n = (train_y - y_m) / y_s
        x_in = torch.randn(4, 2, 21, 23)
        x_q = torch.randn(3, 2, 21, 23)

        rbd_ffff.configure_training(train_y, y_m, y_s, train_indices=train_ids)
        rbd_bridge_a.configure_training(train_y, y_m, y_s, train_indices=train_ids)
        rbd_ffff.train()
        rbd_bridge_a.train()

        torch.manual_seed(777)
        pred_1, aux_1 = rbd_ffff.forward_with_aux({"features": x_in, "sample_id": train_ids})
        loss_1 = rbd_ffff.compute_loss(aux_1, y_n, train_y)

        torch.manual_seed(777)
        pred_a, aux_a = rbd_bridge_a.forward_with_aux({"features": x_in, "sample_id": train_ids})
        loss_a = rbd_bridge_a.compute_loss(aux_a, y_n, train_y)

        self.assertTrue(torch.allclose(pred_1, pred_a, atol=1e-6))
        self.assertTrue(torch.allclose(loss_1, loss_a, atol=1e-6))

        rbd_ffff.on_epoch_end()
        rbd_bridge_a.on_epoch_end()
        assert rbd_ffff._support_state is not None and rbd_bridge_a._support_state is not None
        self.assertTrue(
            torch.allclose(
                rbd_ffff._support_state["embeds"],
                rbd_bridge_a._support_state["embeds"],
                atol=1e-6,
            )
        )
        rbd_ffff.eval()
        rbd_bridge_a.eval()
        with torch.no_grad():
            self.assertTrue(torch.allclose(rbd_ffff(x_q), rbd_bridge_a(x_q), atol=1e-6))

        # Support density prior rho_sup schedule checks
        for n_full in (480, 560, 640):
            scm_net.configure_training(torch.linspace(0.5, 4.0, n_full), 2.0, 1.0)
            self.assertAlmostEqual(float(scm_net.rho_sup.item()), 1.0, places=6)
        for n_sparse in (2, 4, 61, 71, 81, 85):
            scm_net.configure_training(torch.linspace(0.5, 4.0, n_sparse), 2.0, 1.0)
            self.assertAlmostEqual(float(scm_net.rho_sup.item()), 0.0, places=6)
        prev_rho = 0.0
        for n_mid in (121, 141, 161, 241, 281, 321):
            scm_net.configure_training(torch.linspace(0.5, 4.0, n_mid), 2.0, 1.0)
            cur_rho = float(scm_net.rho_sup.item())
            self.assertGreater(cur_rho, prev_rho)
            self.assertLess(cur_rho, 1.0)
            prev_rho = cur_rho

    def test_all_16_switch_combinations_across_routes_and_freq_grids(self) -> None:
        train_y_km = torch.tensor([[0.85], [1.10], [1.40], [1.75], [2.05], [2.40]])
        train_ids = [1, 4, 8, 12, 17, 23]
        y_mean = float(train_y_km.mean())
        y_std = float(train_y_km.std(unbiased=False))

        for method, rows in (("RBD", 21), ("SCM", 231)):
            model_name = resolve_selection(method, "complex_BridgeProtoNet")["model"]
            for freq_bins in (22, 23, 64):
                shape = (2, rows, freq_bins)
                feats_pool = torch.randn(6, *shape)
                query_feats = torch.randn(3, *shape)
                for b1, b2, b3, b4 in itertools.product((True, False), repeat=4):
                    with self.subTest(
                        method=method,
                        freq_bins=freq_bins,
                        radial=b1,
                        striation=b2,
                        hybrid_ld=b3,
                        renorm=b4,
                    ):
                        torch.manual_seed(2026)
                        cfg = build_model_config(
                            model_name,
                            shape,
                            base_channels=8,
                            dropout=0.15,
                            use_radial_clean=b1,
                            use_striation_product=b2,
                            use_hybrid_ld_readout=b3,
                            use_batch_renorm=b4,
                        )
                        net = build_model(model_name, cfg)
                        self.assertEqual(net.radial_gate is not None, b1)
                        self.assertEqual(net.conformer is not None, b2)
                        self.assertEqual(net.ld_head is not None, b3)
                        has_renorm = any(isinstance(m, _RealBatchRenorm2d) for m in net.modules())
                        self.assertEqual(has_renorm, b4)

                        net.configure_training(train_y_km, y_mean, y_std, train_indices=train_ids)
                        # Test both rho_sup == 0.0 (default for N=6) and rho_sup > 0.0 across batches
                        for step_idx, (start, stop) in enumerate(((0, 4), (2, 6))):
                            if step_idx == 1:
                                net.rho_sup.fill_(0.65)
                            sub_f = feats_pool[start:stop].clone().detach().requires_grad_(True)
                            sub_ids = torch.tensor(train_ids[start:stop], dtype=torch.long)
                            sub_y_km = train_y_km[start:stop]
                            sub_y_norm = (sub_y_km - y_mean) / y_std

                            net.train()
                            pred, aux = net.forward_with_aux(
                                {"features": sub_f, "sample_id": sub_ids}
                            )
                            self.assertEqual(tuple(pred.shape), (stop - start, 1))
                            self.assertTrue(bool(torch.isfinite(pred).all()))
                            self.assertEqual("y_str_nw" in aux, b2)
                            self.assertEqual("y_ld_norm" in aux, b3)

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

        # Verify degenerate tiny spatial/frequency grids (E=1, F=1) and N=4 complete objective check
        tiny_cfg = RbdComplexBridgeProtoNetConfig(
            input_elements=1, input_freq_bins=1, base_channels=4, dropout=0.0
        )
        tiny_net = ComplexBridgeProtoNet(tiny_cfg)
        tiny_net.configure_training([0.9, 0.94, 1.5, 1.9], 1.31, 0.41, train_indices=[1, 3, 7, 11])
        tiny_net.train()
        tiny_x = torch.zeros(4, 2, 1, 1, requires_grad=True)
        p_tiny, aux_tiny = tiny_net.forward_with_aux(
            {"features": tiny_x, "sample_id": torch.tensor([1, 3, 7, 11])}
        )
        l_tiny = tiny_net.compute_loss(
            aux_tiny,
            (torch.tensor([[0.9], [0.94], [1.5], [1.9]]) - 1.31) / 0.41,
            torch.tensor([[0.9], [0.94], [1.5], [1.9]]),
        )
        l_tiny.backward()
        self.assertTrue(bool(torch.isfinite(p_tiny).all()))
        self.assertTrue(bool(torch.isfinite(l_tiny)))
        self.assertTrue(bool(torch.isfinite(tiny_x.grad).all()))
        for pname, param in tiny_net.named_parameters():
            if param.requires_grad:
                self.assertIsNotNone(param.grad, f"Missing grad on {pname}")
                self.assertTrue(bool(torch.isfinite(param.grad).all()))

    def test_clean_support_refresh_norm_stat_preservation_and_ema_retention(self) -> None:
        shape = (2, 21, 23)
        train_y_km = torch.tensor([[0.8], [1.1], [1.5], [1.9], [2.3], [2.7]])
        train_ids = [2, 5, 9, 14, 18, 25]
        y_mean = float(train_y_km.mean())
        y_std = float(train_y_km.std(unbiased=False))
        feats = torch.randn(6, *shape)

        for use_renorm in (True, False):
            cfg = RbdComplexBridgeProtoNetConfig(
                input_elements=21,
                input_freq_bins=23,
                base_channels=8,
                use_radial_clean=True,
                use_striation_product=True,
                use_hybrid_ld_readout=True,
                use_batch_renorm=use_renorm,
            )
            net = ComplexBridgeProtoNet(cfg)
            net.configure_training(train_y_km, y_mean, y_std, train_indices=train_ids)
            net.train()

            norm_layers = [
                m
                for m in net.modules()
                if isinstance(m, (_RealBatchRenorm2d, nn.BatchNorm2d))
            ]
            self.assertGreater(len(norm_layers), 0)

            rm_before = [m.running_mean.detach().clone() for m in norm_layers]
            rv_before = [m.running_var.detach().clone() for m in norm_layers]
            nbt_before = [int(m.num_batches_tracked.item()) for m in norm_layers]

            x_depth, x_lag = net.stem(feats[:4])
            c_ind = net._coherence_indicators(x_lag)
            with torch.no_grad(), net._preserve_norm_stats():
                _ = net._encode_stream_pass(x_depth, x_lag, c_ind, is_clean_pass=True)

            for idx, m in enumerate(norm_layers):
                self.assertTrue(torch.equal(m.running_mean, rm_before[idx]))
                self.assertTrue(torch.equal(m.running_var, rv_before[idx]))
                self.assertEqual(int(m.num_batches_tracked.item()), nbt_before[idx])

            # Single training step increments num_batches_tracked by exactly 1 (query pass only)
            _, aux = net.forward_with_aux(
                {"features": feats[:4], "sample_id": torch.tensor(train_ids[:4])}
            )
            for idx, m in enumerate(norm_layers):
                self.assertEqual(int(m.num_batches_tracked.item()), nbt_before[idx] + 1)
            self.assertTrue(bool(net.radial_ready))
            loss = net.compute_loss(aux, (train_y_km[:4] - y_mean) / y_std, train_y_km[:4])
            self.assertTrue(bool(torch.isfinite(loss)))
            net.on_epoch_end()
            assert net._support_state is not None
            self.assertEqual(
                net._support_state["valid"].tolist(),
                [True, True, True, True, False, False],
            )
            self.assertTrue(
                torch.allclose(
                    net._support_state["embeds"][:4].norm(dim=-1),
                    torch.ones(4),
                    atol=1e-5,
                )
            )
            self.assertTrue(
                torch.allclose(
                    net._support_state["str_embeds"][:4].norm(dim=-1),
                    torch.ones(4),
                    atol=1e-5,
                )
            )

    def test_eval_invariances_power_law_contrast_and_checkpoint_roundtrip(self) -> None:
        for method, rows in (("RBD", 21), ("SCM", 231)):
            with self.subTest(method=method):
                torch.manual_seed(2026)
                model_name = resolve_selection(method, "complex_BridgeProtoNet")["model"]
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
                self.assertTrue(bool(net.radial_ready))

                net.eval()
                assert net._support_state is not None
                cv_before = net.running_cv.clone()
                u_mean_before = net.running_u_mean.clone()
                u_std_before = net.running_u_std.clone()
                embeds_before = net._support_state["embeds"].clone()
                radial_before = net._support_state["radial_e"].clone()
                str_before = net._support_state["str_embeds"].clone()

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
                self.assertTrue(torch.equal(net.running_u_mean, u_mean_before))
                self.assertTrue(torch.equal(net.running_u_std, u_std_before))
                self.assertTrue(torch.equal(net._support_state["embeds"], embeds_before))
                self.assertTrue(torch.equal(net._support_state["radial_e"], radial_before))
                self.assertTrue(torch.equal(net._support_state["str_embeds"], str_before))
                self.assertEqual(int(net._support_state["pending_count"].sum().item()), 0)

                # Verify power-law contrast calibration acts in eval() and is NOT algebraically
                # canceled by embed_proj's leading LayerNorm!
                saved_cv = float(net.running_cv.item())
                with torch.no_grad():
                    net.running_cv.fill_(0.05)
                    h_low, z_low, *_ = net._encode_features(q)
                    pred_low = net(q)

                    net.running_cv.fill_(2.50)
                    h_high, z_high, *_ = net._encode_features(q)
                    pred_high = net(q)

                    net.running_cv.fill_(saved_cv)

                self.assertGreater(float((h_high - h_low).abs().max().item()), 1e-3)
                self.assertGreater(float((z_high - z_low).abs().max().item()), 1e-3)
                self.assertGreater(float((pred_high - pred_low).abs().max().item()), 1e-5)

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
            ComplexBridgeProtoNet(
                RbdComplexBridgeProtoNetConfig(
                    input_elements=21, input_freq_bins=23, base_channels=0
                )
            )
        with self.assertRaises(ValueError):
            ComplexBridgeProtoNet(
                ScmComplexBridgeProtoNetConfig(
                    input_pairs=231, input_freq_bins=23, dropout=1.0
                )
            )
        with self.assertRaises(ValueError):
            ComplexBridgeProtoNet(
                RbdComplexBridgeProtoNetConfig(
                    input_elements=21,
                    input_freq_bins=23,
                    use_radial_clean=1,  # type: ignore[arg-type]
                )
            )

        net = ComplexBridgeProtoNet(
            RbdComplexBridgeProtoNetConfig(
                input_elements=21,
                input_freq_bins=23,
                base_channels=8,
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
