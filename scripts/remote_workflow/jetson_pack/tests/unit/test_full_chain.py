"""Small public CLI → JSON pipe → real runner → raw file acceptance test.

Only substitutes the transport and hardware. No credential or network connection.
"""
from __future__ import annotations

import csv
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest import mock

from scripts.remote_workflow.jetson_pack.dispatch import cli as ed, plan as ep
from scripts.remote_workflow import remote
from scripts.remote_workflow.jetson_pack.benchmark import runner as jr

ROOT = Path(__file__).resolve().parents[5]

_CHILD = """
import sys
from scripts.remote_workflow.jetson_pack.benchmark import runner as jr
sm = int(sys.argv[1])
jr._probe_cuda_sm_count_subprocess = lambda: {"cuda_sm_count": sm}
jr._probe_runtime_packages_subprocess = lambda: ({}, {"cuda_sm_count": sm})
jr._run_cmd_readonly = lambda *a, **kw: (127, "", "isolated")
raise SystemExit(jr.main(sys.argv[2:]))
"""


class PublicPilotCLI(unittest.TestCase):
    def exercise(self, sm=4, corrupt=False):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        root = Path(temp.name).resolve()
        plan = ep.load_plan(ROOT / "scripts/remote_workflow/jetson_pack/configs/pilot-plan.json")
        # Small isolated test selection. Keep each mode's first precheck.
        tasks = plan["task_manifest"]["tasks"]
        tasks[:] = [t for t in tasks if t["experiment_kind"] == "hardware_precheck"]
        plan["plan_id"] = ep.compute_plan_id(plan)
        path = root / "lab.json"
        path.write_text(json.dumps(plan))
        calls = []
        sysfs = jr._create_synthetic_sysfs(root / "sys")
        conf, var = jr._create_synthetic_nvpmodel_conf(root / "etc")

        def wire(cmd, **kwargs):
            op = cmd[-1].split()[-3]
            self.assertIn(op, ("probe", "pilot-collect"))
            calls.append(op)
            payload = json.loads(kwargs["input"])
            self.assertIs(payload["fixture_mode"], False)
            payload.update(work_dir=str(root / "lab"), virtual_clock=True,
                           sysfs_root=str(sysfs), etc_nvpmodel_conf=str(conf),
                           var_conf_file_path=str(var), nvpmodel_query_output="NV Power Mode: 15W\n2\n")
            kwargs["input"] = json.dumps(payload)
            # Never pass a shell command to subprocess here.
            result = subprocess.run([sys.executable, "-B", "-c", _CHILD, str(sm), op, "--req-json", "-"],
                                    cwd=ROOT, **kwargs)
            self.assertEqual(result.returncode, 0, result.stderr)
            if corrupt and op == "pilot-collect":
                reply = json.loads(result.stdout)
                reply["output_payloads"]["idle_baseline_pre.csv"] = reply["output_payloads"]["environment.json"]
                result.stdout = json.dumps(reply)
            return result

        dev = ed.SshDevice("offline.invalid", r2_id=plan["r2_id"],
                           runner=wire, remote_project_root=str(ROOT), local_project_root=root)
        # The CLI's hidden offline switch selects an injected local-only transport.
        # No formal credential exists, even in the temp dir.
        with mock.patch.object(ed, "PROJECT", root), \
             mock.patch.object(ed, "default_device_factory", return_value=dev), \
             mock.patch.object(dev, "_authorise", return_value=None):
            rc = remote.main(["edge-benchmark", "verification", "--plan", str(path), "--profile", "pilot",
                              "--mode", "15W", "--phase", "P0", "--simulate-device", str(root)])
        record, = root.rglob("pilot_materials.json")
        doc = json.loads(record.read_text())
        self.assertFalse(doc["formal_credential"])
        self.assertFalse(list(root.rglob("verification.json")))
        if sm != 4 or corrupt:
            self.assertNotEqual(rc, 0)
            self.assertEqual(doc["status"], "FAIL")
            self.assertEqual(calls, ["probe", "pilot-collect"] if corrupt else ["probe"])
            return
        self.assertEqual(rc, 0, doc.get("errors"))
        self.assertEqual(calls, ["probe", "pilot-collect"])
        csv_path, = record.parent.rglob("idle_baseline_pre.csv")
        with csv_path.open(newline="") as f:
            rows = list(csv.DictReader(f))
        self.assertGreaterEqual(len(rows), 150)
        mode, = record.parent.rglob("mode_check.json")
        self.assertEqual(json.loads(mode.read_text())["cuda_sm_count"], sm)

    def test_p0_real_process_round_trip(self):
        self.exercise()

    def test_wrong_sm_stops_before_collect(self):
        self.exercise(sm=8)

    def test_corrupt_wire_file_stops_pilot(self):
        self.exercise(corrupt=True)

    def test_observe_manifest_bytes_not_claimed_digests(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            items = []
            for rel in ("a.h5", "f.pt", "ref.csv"):
                (root / rel).write_bytes(b"abc")
                items.append(dict(relpath=rel, size_bytes=3, sha256=hashlib.sha256(b"abc").hexdigest()))
            doc = dict(total_bundle_files=3, initial_files=items[:2], supplementary_files=items[2:],
                       digests={"weights": "f"*64})
            (root / "bundle_manifest.json").write_text(json.dumps(doc))
            self.assertNotEqual(jr._live_bundle_digests(root)["weights"], "f"*64)
            (root / "f.pt").write_bytes(b"xyz")
            with self.assertRaisesRegex(ValueError, "E_BUNDLE_DRIFT"):
                jr._live_bundle_digests(root)

    def test_engine_identity_for_implicit_search_and_record(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            eng = root / "engines/asset__trt_accel.engine"
            eng.parent.mkdir()
            eng.write_bytes(b"isolated test")
            bad = {"engine_sha256": "f"*64}
            for request in (bad, {**bad, "engine_path": str(eng)}):
                with self.assertRaisesRegex(ValueError, "E_TRT_ENGINE_SHA_MISMATCH"):
                    jr._resolve_trt_engine(request, {}, "asset", "trt_accel", bundle_dir=root)
            rec = dict(config_id="asset", engine_path=str(eng), backend="trt_accel",
                       engine_sha256=hashlib.sha256(eng.read_bytes()).hexdigest(), engine_size_bytes=99)
            (root / "fidelity").mkdir()
            (root / "fidelity/fidelity_summary.json").write_text(json.dumps(dict(records=[rec])))
            with self.assertRaisesRegex(ValueError, "E_TRT_ENGINE_SIZE_MISMATCH"):
                jr._resolve_trt_engine({}, {}, "asset", "trt_accel", bundle_dir=root)

    def test_pilot_subprocess_deadline_preserves_interruption(self):
        with tempfile.TemporaryDirectory() as tmp:
            # A sub-millisecond limit expires during interpreter startup.
            reply = jr._supervise_pilot(dict(work_dir=tmp, task=dict(task_id="cpu", max_seconds=.0001),
                                             pilot_id="test", call_timeout_s=.0001))[1]
            self.assertEqual(reply["status"], "TIMEOUT")
            doc = json.loads((Path(tmp) / "pilot/test/cpu/interruption.json").read_text())
            self.assertEqual(doc["measurement_exit"], 124)


class PilotBudgetHistoryTests(unittest.TestCase):
    def test_revised_plan_and_failed_p0_consume_same_mode_cap_once(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for mode, plan, seconds, status in (("15W", "a", 480, "PILOT"),
                                                ("10W", "a", 191, "PILOT"),
                                                ("15W", "b", 31, "FAIL")):
                attempt = root / f"stamp-pilot-{mode}-{plan}-abcd"
                attempt.mkdir()
                record = dict(pilot_id=attempt.name, r2_id="r2", mode=mode, plan_id=plan,
                              status=status, execution_env="pilot", simulated=False,
                              elapsed_s=seconds, material={"elapsed_s": seconds},
                              prior_elapsed_s=480 if plan == "b" else 0,
                              total_elapsed_s=511 if plan == "b" else seconds)
                record["credential_sha256"] = ep.credential_digest(record)
                path = attempt / "pilot_materials.json"
                path.write_text(json.dumps(record))
            self.assertEqual(ed._prior_pilot_seconds(root, "r2", "15W"), 511)
            self.assertEqual(ed._prior_pilot_seconds(root, "r2", "10W"), 191)
            path.write_text(json.dumps(dict(record, elapsed_s=0)))
            with self.assertRaises(ValueError):
                ed._prior_pilot_seconds(root, "r2", "15W")

            record["elapsed_s"] = 0
            record["credential_sha256"] = ep.credential_digest(record)
            path.write_text(json.dumps(record))
            with self.assertRaisesRegex(ValueError, "inconsistent elapsed"):
                ed._prior_pilot_seconds(root, "r2", "15W")

    def test_crash_without_materials_blocks_budget_reset(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "stamp-pilot-15W-a-abcd").mkdir()
            with self.assertRaisesRegex(ValueError, "unreconciled"):
                ed._prior_pilot_seconds(root, "r2", "15W")
