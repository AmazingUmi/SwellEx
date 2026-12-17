"""Offline F-04 gates. No device command, subprocess, model or held-out data."""
from __future__ import annotations

import csv
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from scripts.remote_workflow.jetson_pack.benchmark import (
    load_asset_plan, plan_b_verification as verify, runner, sha256_file,
)


class OfflineCase(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name).resolve()


class V3Arrays(OfflineCase):
    def setUp(self):
        super().setUp()
        import h5py
        import numpy as np
        self.pressure = self.root / "s5.npy"
        self.h5 = self.root / "x.h5"
        # Sparse allocations. All-zero S5-shaped blocks have analytically zero SCM.
        np.lib.format.open_memmap(self.pressure, mode="w+", dtype="<f8", shape=(21, 1062000)).flush()
        with h5py.File(self.h5, "w") as f:
            f["time/window_center_s"] = 3602.5 + np.arange(700)
            f.create_dataset("X", (700, 231, 64, 2), dtype="<f4", chunks=(1, 231, 64, 2))

    def capture(self):
        self.files, self.evidence = {}, {}
        verify.capture_v3(self.pressure, self.h5, "1"*64, self.root, self.files, self.evidence)
        return self.evidence["v3_arrays"]

    def test_actual_stream_h5_700_ring_50_jump_wrap_and_zero_bits(self):
        groups = self.capture()
        self.assertEqual(len(self.files), 8)
        self.assertEqual(sum(p.stat().st_size for p in self.files.values()), 179300376)
        self.assertEqual(groups["h5"]["indices"], list(range(700)))
        self.assertEqual(groups["h5"]["max_abs"], [0.]*700)
        self.assertEqual(groups["continuous"]["indices"], [*range(50), 57])
        self.assertEqual(groups["wrap"]["indices"], [0,1,2,57,698,699,0])
        self.assertEqual(groups["zeros"]["max_ulp"], [0,1,1])
        self.assertEqual(self.files["raw/v3/zeros_left.bin"].read_bytes(), bytes.fromhex("000000800000803f000080bf"))
        for name in ("h5", "continuous", "wrap", "zeros"):
            for side in ("left", "right"):
                item = groups[name][side]
                self.assertEqual(item["dtype"], "<f4")
                self.assertEqual(item["sha256"], sha256_file(self.files[item["relpath"]]))

    def test_h5_window_300_only(self):
        import h5py
        with h5py.File(self.h5, "r+") as f:
            f["X"][300,0,0,0] = 2e-5
        with self.assertRaisesRegex(ValueError, "E_V3_TOLERANCE"):
            self.capture()
        g = self.evidence["v3_arrays"]
        self.assertEqual([i for i, d in enumerate(g["h5"]["max_abs"]) if d > 1e-5], [300])
        self.assertEqual(g["wrap"]["max_ulp"], [0]*7)

    def test_jump_and_wrap_excess_are_not_lost(self):
        from scripts.remote_workflow.jetson_pack.benchmark import streaming_frontends as fe
        import numpy as np
        cold = fe.Q3ScmFrontend.cold_start_9s
        def corrupt(front, samples, *, window_idx):
            prev = front._last_window_idx
            out = cold(front, samples, window_idx=window_idx)
            if (prev, window_idx) in ((49, 57), (699, 0)):
                out[0, 0, 0, 0] = 1.
            return out
        pressure = np.load(self.pressure, mmap_mode="r")
        with patch.object(fe.Q3ScmFrontend, "cold_start_9s", corrupt):
            ring = fe.verify_q3_ring_vs_cold_1ulp(pressure, num_windows=50)
            wrap = fe.verify_q3_functional_sequence(pressure)
        self.assertEqual(ring["status"], "FAIL")
        self.assertGreater(ring["jump_ulp"], 1)
        self.assertEqual(wrap["status"], "FAIL")
        self.assertGreater(wrap["steps"][-1]["ulp"], 1)

    def test_wrong_signed_zero_distance_fails(self):
        from scripts.remote_workflow.jetson_pack.benchmark import streaming_frontends as fe
        ordinary = fe._float32_ulp_distance
        def faulty(a, b):
            return 1 if not a.shape else ordinary(a, b)
        with patch.object(fe, "_float32_ulp_distance", faulty), self.assertRaisesRegex(ValueError, "E_V3_TOLERANCE"):
            self.capture()
        self.assertEqual(self.evidence["v3_arrays"]["zeros"]["max_ulp"], [1,1,1])


class V4Bindings(OfflineCase):
    def test_cpu_one_thread_measured_libraries_and_device(self):
        observed = dict(thread_env=dict.fromkeys(verify.THREAD_VARS, "1"), intra=1, inter=1,
                        library_threads={"openblas": 1}, cuda_visible=False, cuda_visible_devices="", autocast=False)
        verify.check_threads("cpu1", observed)
        for change in (dict(inter=4), dict(intra=4), dict(thread_env={}), dict(library_threads={}),
                       dict(library_threads={"openblas":4}), dict(cuda_visible=True), dict(autocast=True)):
            with self.subTest(change=change), self.assertRaisesRegex(ValueError, "THREAD_BINDING"):
                verify.check_threads("cpu1", {**observed, **change})
        with self.assertRaises(ValueError):
            verify.check_threads("cpu_fp32", observed)

    def test_both_cpu_must_execute_gpu_before_trt(self):
        deps = []
        for cid in verify.ASSETS:
            for backend in verify.BACKENDS:
                b = dict(config_id=cid, backend=backend, method="execute_r2", threads=1)
                if backend == "trt_accel":
                    b.update(build_meta_path=verify.build_path(cid))
                deps.append(dict(dep_id=f"{cid}__{backend}", binding=b, required=True,
                                 allowed_methods=["execute_r2", "recheck_r1"]))
        verify.check_declarations(deps)
        with self.assertRaises(ValueError):
            verify.check_declarations([deps[0], deps[2], deps[1], *deps[3:]])
        for i in (0, 3):
            for change in (dict(method="recheck_r1", record_sha256="0"*64, reason="cpu4"),
                           dict(backend="cpu_fp32"), dict(threads=4)):
                with patch.dict(deps[i]["binding"], change), self.assertRaises(ValueError):
                    verify.check_declarations(deps)
        with patch.dict(deps[1]["binding"], method="recheck_r1", record_sha256="0"*64, reason="original"):
            verify.check_declarations(deps)
            with patch.dict(deps[1]["binding"], reason=""), self.assertRaises(ValueError):
                verify.check_declarations(deps)

    def test_failed_or_wrong_weight_gpu_cannot_supply_reference(self):
        cid = verify.ASSETS[0]
        pred = self.root / "gpu.csv"
        pred.write_text("present")
        ident = dict(weight_sha256="1"*64)
        gpu = dict(config_id=cid, backend="gpu_native_fp32", status="PASS", asset_identity=ident,
                   prediction_file="raw/fidelity/gpu.csv", prediction_sha256=sha256_file(pred))
        self.assertEqual(verify.gpu_reference(gpu, cid, ident, self.root), pred)
        for change in (dict(status="FAIL"), dict(backend="trt_accel"), dict(asset_identity={"weight_sha256":"2"*64}),
                       dict(prediction_sha256="0"*64)):
            with self.assertRaises(ValueError):
                verify.gpu_reference({**gpu, **change}, cid, ident, self.root)

    def test_swap_engine_then_rehash_only_engine(self):
        cid = verify.ASSETS[0]
        cfg = next(row for row in load_asset_plan(Path(verify.__file__).parents[1] / "configs/asset-plan.csv")
                   if row["config_id"] == cid)
        weight = self.root / cfg["artifact_relpath"]
        engine = self.root / f"engines/{cid}__trt_accel.engine"
        meta = self.root / verify.build_path(cid)
        for file in (weight, engine, meta):
            file.parent.mkdir(parents=True)
        weight.write_bytes(b"checkpoint")
        engine.write_bytes(b"full")
        meta.write_text(json.dumps(dict(engine_path=f"{cid}__fp16_probe.engine", onnx_path=f"{cid}.onnx",
                                        engine_sha256=sha256_file(engine), engine_size_bytes=4, mode="fp16",
                                        status="BUILT", exit_code=0, no_tf32=True)))
        ident = verify.asset_identity(self.root, cfg, "trt_accel", engine)
        engine.write_bytes(b"swap")
        ident["engine_sha256"] = sha256_file(engine)
        with self.assertRaisesRegex(ValueError, "ENGINE_BINDING"):
            verify.asset_identity(self.root, cfg, "trt_accel", engine)

    def test_700_windows_reference_and_aggregate_gate(self):
        path, ref = self.root/"pred.csv", self.root/"reference.csv"
        def write(target, delta=0, reference=0, count=700):
            with target.open("w", newline="") as fp:
                w = csv.writer(fp)
                w.writerow("window_idx source_segment_idx window_center_s true_range_km pred_range_km ref_range_km".split())
                for i in range(count):
                    w.writerow([i,3599+i,3602.5+i,1,1+(delta if i==300 else 0),1+reference])
        write(ref)
        write(path)
        verify.check_rows(path, ref, accel=False)
        write(path, .001)
        verify.check_rows(path, ref, accel=True)
        with self.assertRaisesRegex(ValueError, "THRESHOLDS"):
            verify.check_rows(path, ref, accel=False)
        write(path, reference=.01)
        with self.assertRaisesRegex(ValueError, "REFERENCE"):
            verify.check_rows(path, ref, accel=True)
        write(path, count=699)
        with self.assertRaisesRegex(ValueError, "WINDOW_COUNT"):
            verify.check_rows(path, ref, accel=False)

    def test_v6_requires_exactly_eight_true(self):
        names = runner.R2_FAILURE_DRILLS
        drills = {name: {"rejected": True} for name in names}
        self.assertEqual(len(drills), 8)
        verify.check_drills(drills, names)
        for name in names:
            with self.assertRaisesRegex(ValueError, "E_V6_NOT_REJECTED"):
                verify.check_drills({k:v for k,v in drills.items() if k != name}, names)
            for bad in (False, "true", 1):
                with self.assertRaisesRegex(ValueError, "E_V6_NOT_REJECTED"):
                    verify.check_drills({**drills, name: {"rejected": bad}}, names)


class V4Sequence(OfflineCase):
    """Run the verification loop with isolated, file-producing stand-ins for hardware."""
    def setUp(self):
        super().setUp()
        from scripts.remote_workflow.jetson_pack.tests.unit import test_precision_audit as audit

        self.step = self.root / "step"
        self.step.mkdir()
        bundle = self.root / "bundle"
        pressure = bundle / "supplementary/s5_pressure_3598_4306_f64.npy"
        pressure.parent.mkdir(parents=True)
        pressure.touch()
        table = Path(verify.__file__).parents[1] / "configs/asset-plan.csv"
        pressure.with_name("topic11-asset-plan.csv").write_bytes(table.read_bytes())
        deps, files = [], {}
        self.rows = {}
        for row in load_asset_plan(table):
            cid = row["config_id"]
            if cid not in verify.ASSETS:
                continue
            self.rows[cid] = dict(row)
            weight = bundle / row["artifact_relpath"]
            hist = bundle / row["prediction_relpath"]
            engine = bundle / f"engines/{cid}__trt_accel.engine"
            meta = bundle / verify.build_path(cid)
            for path in (weight, hist, engine, meta):
                path.parent.mkdir(parents=True, exist_ok=True)
            weight.write_text(cid)
            engine.write_text(f"engine {cid}")
            self.write_series(hist, 0.0, 0.0)
            self.rows[cid]["prediction_sha256"] = sha256_file(hist)
            build = audit._meta("fp16", engine_sha=sha256_file(engine), engine_size_bytes=engine.stat().st_size,
                                engine_path=f"{cid}__fp16_probe.engine", onnx_path=f"{cid}.onnx",
                                layer_summary={"total_layers":1})
            build["command"][1:3] = ["--onnx="+build["onnx_path"], "--saveEngine="+build["engine_path"]]
            meta.write_text(json.dumps(build))
            meta.with_name("layer_info.json").write_text(json.dumps(audit._fp32_layer_info()))
            meta.with_name("build.log").write_text(audit._log(build, mode="fp16"))
            for path in (weight, hist, engine, meta):
                files[path.relative_to(bundle).as_posix()] = sha256_file(path)
            for backend in verify.BACKENDS:
                binding = dict(config_id=cid, backend=backend, method="execute_r2", threads=1)
                if backend == "trt_accel":
                    binding["build_meta_path"] = verify.build_path(cid)
                deps.append(dict(dep_id=f"{cid}__{backend}", binding=binding, required=True,
                                 allowed_methods=["execute_r2"]))
        self.req = dict(plan=dict(branch="plan_b_v01", dependencies=deps, bundle_files=files),
                        bundle_dir=str(bundle), dependencies=deps)
        self.bad_gpu = False
        self.calls, self.outcomes, self.raw = [], [], {}

    @staticmethod
    def write_series(path, delta, reference):
        with path.open("w", newline="") as fp:
            writer = csv.writer(fp)
            writer.writerow("window_idx source_segment_idx window_center_s true_range_km pred_range_km ref_range_km".split())
            writer.writerows((i,3599+i,3602.5+i,1.,1.+delta,1.+reference) for i in range(700))

    def isolated(self, cmd, payload, *, cpu_threads, hide_gpu, timeout_s):
        from scripts.remote_workflow.jetson_pack.verification import precision_audit as pa
        cid, backend = payload["config_row"]["config_id"], payload["backend"]
        self.calls.append((cid, backend))
        self.assertEqual(cmd, "_worker-fidelity")
        self.assertEqual(cpu_threads, 1)
        self.assertEqual(hide_gpu, backend == "cpu1")
        self.assertTrue(0 < timeout_s <= 480)
        gpu = backend == "gpu_native_fp32"
        pred = Path(payload["pred_csv_out"])
        self.write_series(pred, (.002 if self.bad_gpu else .00001) if gpu else 0.,
                          .00001 if backend == "trt_accel" else 0.)
        precision = pa.PrecisionRecord("worker", 42, pa.API_CPU_ONLY if hide_gpu else pa.API_LEGACY,
                                       cuda_used=not hide_gpu, matmul_tf32=False, cudnn_tf32=False)
        return dict(config_id=cid, backend=backend, status="PASS", pred_csv_sha256=sha256_file(pred),
                    num_windows=700, all_finite=True, mae_m=0., abs_delta_mae_m=0.,
                    fp32_info=dict(precision_record=precision.to_dict(), torch_num_threads=1, torch_num_interop_threads=1),
                    threads_actual=dict(thread_env=dict.fromkeys(verify.THREAD_VARS, "1"), inter=1, intra=1,
                                        autocast=False, cuda_visible=not hide_gpu, cuda_visible_devices="" if hide_gpu else None,
                                        library_threads={"openblas": 1}),
                    gate_basis="jetson_gpu_native_fp32" if backend=="trt_accel" else "historical_csv")

    def execute(self):
        from scripts.remote_workflow.jetson_pack.benchmark import plan_b_memory
        import time
        evidence = dict(verification_id="v", plan_id="p", r2_id="r", idle_baseline={"mean_tj_c":35})
        with patch.object(runner, "_run_isolated_worker", self.isolated), \
             patch.object(runner, "_resolve_config_row", side_effect=lambda req, bundle, cid: self.rows[cid]), \
             patch.object(verify, "load_asset_plan", return_value=list(self.rows.values())), \
             patch.object(plan_b_memory, "cooldown", return_value={"elapsed_s":30}) as cool:
            verify.verify_v4(self.req, self.step, time.monotonic()+3600, evidence, self.raw, self.outcomes)
            self.assertEqual(cool.call_count, 6)

    def test_six_verified_paths_with_original_csv_and_records(self):
        self.execute()
        self.assertEqual(self.calls, [(c,b) for c in verify.ASSETS for b in verify.BACKENDS])
        self.assertEqual([o["status"] for o in self.outcomes], ["PASS"]*6)
        self.assertEqual(len(self.raw), 14)
        for i in (2,5):
            self.assertEqual(self.outcomes[i]["reference_sha256"], self.outcomes[i-1]["prediction_sha256"])
            self.assertEqual(self.outcomes[i]["precision_audit_summary"]["internal_precision"], "not_fully_known")

    def test_gpu_csv_fails_recalculation_before_any_trt_call(self):
        self.bad_gpu = True
        with self.assertRaisesRegex(ValueError, "E_V4_THRESHOLDS"):
            self.execute()
        self.assertEqual(self.calls, [(verify.ASSETS[0], "cpu1"), (verify.ASSETS[0], "gpu_native_fp32")])
        self.assertEqual([o["status"] for o in self.outcomes], ["PASS","FAIL"])
