"""Offline evidence admission, no external transport."""
import json
from pathlib import Path
import subprocess
import tempfile
import unittest
from unittest.mock import patch

from scripts.remote_workflow.jetson_pack.dispatch import cli as ed, plan as ep
from scripts.remote_workflow.jetson_pack.benchmark import runner as jr

ROOT = Path(__file__).resolve().parents[5]


class AdmissionTests(unittest.TestCase):
    def test_inventory_recomputed_from_bytes_and_required_imports(self):
        local = ep.enumerate_snapshot(ROOT)
        files = {k: local[k] for k in ed._pilot_source_paths(ROOT, local)}
        bind = json.loads((ROOT / "scripts/remote_workflow/jetson_pack/configs/p1-asset-bindings.json").read_text())
        engine = bind["engine"]
        observed = dict(source_files=files, code=ep.layer_digests(ep.code_digest_layers(ROOT, snapshot=files)),
                        p1_files={k: v["sha256"] for k, v in bind["files"].items()})
        probe = dict(observed_digests=observed, env_manifest=dict(
            board_model=engine["board_model"], packages=dict(tensorrt=engine["tensorrt"]),
            cuda=dict(cuda_version=engine["cuda_version"], compute_capability=engine["capability"])))
        ed._verify_pilot_inventory(ROOT, probe, bind)
        for obj, key, bad in ((observed["code"], "snapshot", "0"*64), (files, "uv.lock", "0"*64),
                              (observed["p1_files"], "trt_accel", "0"*64),
                              (probe["env_manifest"]["cuda"], "compute_capability", [8, 6])):
            with patch.dict(obj, {key: bad}), self.assertRaises(ValueError):
                ed._verify_pilot_inventory(ROOT, probe, bind)
        del files["scripts/remote_workflow/jetson_pack/benchmark/deploy_loader.py"]
        observed["code"] = ep.layer_digests(ep.code_digest_layers(ROOT, snapshot=files))
        with self.assertRaisesRegex(ValueError, "incomplete"):
            ed._verify_pilot_inventory(ROOT, probe, bind)

    def test_engine_file_replaced_with_equal_size(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "test.engine"
            path.write_bytes(b"ABC")
            spec = dict(files=dict(trt_accel=dict(relpath=path.name, size_bytes=3, sha256=ep.sha256_bytes(b"ABC"))))
            self.assertIn("trt_accel", jr._check_p1_files(path.parent, spec))
            path.write_bytes(b"CBA")
            with self.assertRaisesRegex(ValueError, "digest"):
                jr._check_p1_files(path.parent, spec)

    def test_cloned_windows_worker_and_engine_substitution(self):
        task = dict(backend="trt_accel", experiment_kind="observer_aa")
        spec = dict(files=dict(trt_accel=dict(relpath="engine", sha256="a"*64)))

        def reply(start):
            workers = [dict(worker_pid=i, start_ticks=start) for i in (1, 2)]
            return dict(effective_parameters=dict(engine_path="/lab/engine", engine_sha256="a"*64),
                        boot_id="test", output_payloads={"timing.done.json": json.dumps(dict(passes=workers)),
                        "per_window.csv": str(start), "repeat_per_window.csv": str(start+1)})
        seen = set()
        ed._check_p1_reply(task, reply(1), spec, seen)
        for error in ("worker", "cloned", "engine"):
            res = reply(1 if error == "worker" else 4)
            if error == "cloned":
                res["output_payloads"]["per_window.csv"] = "2"
            elif error == "engine":
                res["effective_parameters"]["engine_sha256"] = "b"*64
            with self.assertRaisesRegex(ValueError, error):
                ed._check_p1_reply(task, res, spec, seen.copy())

    def test_rejected_probe_preserves_transport(self):
        reply = subprocess.CompletedProcess([], 1, '{"status":"FAIL","errors":["wrong template"]}', "diagnostic")
        device = ed.SshDevice(r2_id="isolated", runner=lambda *_a, **_k: reply)
        with patch.object(device, "_authorise"), self.assertRaises(ed.DeviceError):
            device._exec("probe", {})
        self.assertEqual(device.last_probe_transport["stdout"], reply.stdout)
        self.assertEqual(device.last_probe_transport["stderr"], reply.stderr)

    def test_budget_rejects_resealed_history_even_with_valid_elapsed(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            for token, prior in (("b", 0.), ("a", 2.)):
                path = root / ("same-pilot-15W-" + token) / "pilot_materials.json"
                path.parent.mkdir()
                rec = dict(pilot_id=path.parent.name, r2_id="test", mode="15W", elapsed_s=2.,
                           simulated=False, physical_pilot=True, execution_env="pilot",
                           prior_elapsed_s=prior, total_elapsed_s=prior+2, material=dict(elapsed_s=2.))
                rec["credential_sha256"] = ep.credential_digest(rec)
                path.write_text(json.dumps(rec))
            self.assertEqual(ed._prior_pilot_seconds(root, "test", "15W"), 4.)
            for update in (dict(physical_pilot=False), dict(prior_elapsed_s=1., total_elapsed_s=3.),
                           dict(material=dict(elapsed_s=1.)), dict(simulated=True)):
                altered = {**rec, **update}
                altered["credential_sha256"] = ep.credential_digest(altered)
                path.write_text(json.dumps(altered))
                with self.assertRaises(ValueError):
                    ed._prior_pilot_seconds(root, "test", "15W")
