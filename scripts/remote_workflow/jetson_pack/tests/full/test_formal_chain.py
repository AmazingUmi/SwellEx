"""Offline V4/V7 exercise. Isolated TEST_ONLY bundle, no SSH or credentials."""
from __future__ import annotations

import csv
import json
from pathlib import Path
from unittest.mock import patch
import subprocess
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[5]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.remote_workflow.jetson_pack.dispatch import cli as ed
from scripts.remote_workflow.jetson_pack.verification import haiqin as hv
from scripts.remote_workflow.jetson_pack.dispatch import plan as ep
from scripts.remote_workflow.jetson_pack.benchmark import runner as jr


class TestOfflineFormalEvidence(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.tmp = Path(temp.name).resolve()
        self.bundle = self.tmp / "bundle"
        self.evidence = self.tmp / "results/H-01/TEST_ONLY/data"
        (self.tmp / "project").mkdir()
        self.contract = dict(mode="15W", r2_id="TEST_ONLY", plan_id="TEST_ONLY", verification_id="TEST_ONLY")
        self.base = dict(self.contract, work_dir=str(self.tmp), bundle_dir=str(self.bundle),
                         fixture_mode=False, step="V4")
        manifest = self.bundle / "manifests/bundle_manifest.json"
        ep.atomic_write_json(manifest, {"TEST_ONLY": True})
        supplemental = self.bundle / "supplementary"
        supplemental.mkdir()
        (supplemental / "s5_pressure_3598_4306_f64.npy").touch()  # V4 readonly checks require presence only
        with (ROOT / "scripts/remote_workflow/jetson_pack/configs/asset-plan.csv").open(newline="") as f:
            assets = list(csv.DictReader(f))
        asset = assets[0]
        cid = asset["config_id"]
        stem = f"{cid}__cpu_fp32"
        raw = ("window_idx,source_segment_idx,window_center_s,true_range_km,pred_range_km,ref_range_km\n"
               + "".join(f"{i},{i},{i}.5,1.0,1.25,1.25\n" for i in range(700)))
        pred = self.bundle / "fidelity/predictions" / (stem + ".csv")
        digest = ep.atomic_write_bytes(pred, raw.encode())
        ep.atomic_write_bytes(self.bundle / asset["prediction_relpath"], raw.encode())
        asset["prediction_sha256"] = digest
        with (supplemental / "topic11-asset-plan.csv").open("w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(asset))
            writer.writeheader()
            writer.writerows(assets)
        record = dict(config_id=cid, backend="cpu_fp32", is_formal=True, pred_csv_sha256=digest,
                      bundle_manifest_sha256=ep.sha256_file(manifest), fp32_info={"num_threads": 4},
                      num_windows=700, gate_basis="historical_csv", status_vs_historical_csv="PASS",
                      status="PASS", mae_m=250., abs_delta_mae_m=0.)
        rfile = self.bundle / "fidelity/records" / (stem + ".json")
        binding = dict(method="recheck_r1", config_id=cid, backend="cpu_fp32", threads=4,
                       record_sha256=ep.atomic_write_json(rfile, record))
        self.base["dependencies"] = [dict(dep_id="TEST_ONLY", required=True, allowed_methods=["recheck_r1"],
                                          binding=binding)]
        self.binding = binding
        self.pred = pred

    def test_unrelated_clean_records_cannot_satisfy_a_dependency(self):
        self.binding["config_id"] = "different_asset"
        rc, reply = jr.cmd_r2_verification_step(self.base)
        self.assertEqual(rc, 0)
        self.assertEqual(reply["status"], "FAIL")
        self.assertEqual(reply["dependencies"][0]["status"], "FAIL")

    def test_formal_manifest_and_mode_selection(self):
        from scripts.remote_workflow.jetson_pack.tests.unit.test_plan import make_plan, _sample_task
        task = _sample_task("memory", profile="run", loader="legacy_checkpoint",
                            expected_outputs=["phase_events.jsonl", "rss_trace.csv"])
        plan = make_plan(modes=("15W",), task_manifest=[task])
        key, = ep.order_keys(plan, "15W")
        self.assertEqual(tuple(key), ("15W", 1, "memory_startup", "cpu1", "cpk_full"))
        wrong = ep.expand_tasks(plan, "15W", profile="run")
        wrong[0]["round"] = 2
        with self.assertRaisesRegex(ValueError, "dispatched task parameters"):
            jr._check_board_run_request(dict(plan=plan, r2_id=plan["r2_id"], plan_id=plan["plan_id"],
                verification_id="TEST_ONLY", credential={"verification_id":"TEST_ONLY"},
                execution_env="formal", tasks=wrong), "15W", [list(key)])
        by_mode = {"15W":{"freq":1}, "10W":{"freq":2}}
        freeze = dict(environment={"device":{"by_mode":by_mode}}, modes=list(by_mode), digests={})
        for mode, device in by_mode.items():
            self.assertEqual(ep.freeze_for_mode(freeze, mode)["digests"]["device"], ep.canonical_sha256(device))
        self.assertEqual(freeze["digests"], {})
        del by_mode["10W"]
        with self.assertRaises(ep.FreezeError):
            ep.freeze_for_mode(freeze, "15W")

    def test_formal_run_refuses_resealed_stage_or_identity(self):
        key = ["15W", 1, "latency", "cpu1", "cpk_full"]
        identity = dict(r2_id="TEST_ONLY", plan_id="TEST_ONLY", run_id="r", verification_id="v")
        header = "window_idx,t_mono_begin_ns,t_mono_end_ns,wall_ms,stage_a_ms,stage_b_ms,stage_c_ms,gap_ms\n"
        def audit(row, *, env="formal", seal=True):
            text = header + row
            blob = dict(text=text, sha256=ep.sha256_bytes(text.encode()))
            result = dict(identity, status="PASS", execution_env=env, key=key,
                          task=dict(key=key, window_indices=[0]), n_win=1, mean_wall_ms=4.,
                          raw_evidence={"per_window.csv":blob})
            entries = [dict(key=key, valid=True, status="PASS", result=result, result_sha256=ep.canonical_sha256(result))]
            return ed._audit_results([key], dict(entries=entries, sealed_sha256=ep.canonical_sha256(entries) if seal else None),
                                     require_formal=True, identity=identity)
        good = "0,0,4000000,4,1,1,1,1\n"
        self.assertFalse(audit(good)[1])
        for valid, defects in (audit(good, env="simulation"), audit(good, seal=False),
                               audit(good.replace("4000000", "400")), audit(good.replace(",4,1", ",4,800"))):
            self.assertFalse(valid)
            self.assertTrue(defects)

    def test_wrong_cpu_thread_is_rejected(self):
        self.binding["threads"] = 1
        _, reply = jr.cmd_r2_verification_step(self.base)
        self.assertIn("thread mismatch", repr(reply["failures"]))

    def test_corrupt_predictions_cannot_be_replaced_by_summary(self):
        self.pred.write_text("not measurements")
        _, reply = jr.cmd_r2_verification_step(self.base)
        self.assertIn("pred_csv_sha256_mismatch", repr(reply["failures"]))

    def test_v7_independent_700_rows_and_energy_recomputation(self):
        rc, reply = jr.cmd_r2_verification_step(self.base)
        self.assertEqual((rc, reply["status"]), (0, "PASS"), reply["failures"])
        refs, errors = ed._collect_and_verify_step_evidence("V4", reply, self.evidence,
                                                           ep.PathGuard(self.tmp, [self.evidence]))
        self.assertEqual(errors, [])
        self.assertEqual(len(refs), 2)
        raw = self.evidence / "raw"

        def write(step, **kw):
            ep.atomic_write_json(raw / f"{step}_evidence.json",
                                 dict(self.contract, step=step, execution_env="formal", **kw))

        # The board snapshot differs from the freeze after a docs change. Only the code identity counts.
        code = dict.fromkeys(ep.CODE_IDENTITY, "a" * 64)
        write("V1", observed_digests={"code": {**code, "snapshot": "b" * 64}})
        write("V2", observed_digests={"device": "TEST_ONLY"},
              probe={"mode": "15W", "cuda_sm_count": 4, "status": "PASS", "failures": []})
        seq = [0, 1, 2, 57, 698, 699, 0]
        write("V3", sequence_validation={"ok": True}, max_ulp=1, q3_functional_sequence={
            "sequence": seq, "steps": [{"window_idx": i, "ulp": 1} for i in seq]})
        write("V5", latency_check={"n_win": 2}, power_check={"n_win": 2}, idle_vdd_in_w=1.,
              latency_mean_ms=5., energy={"total_mj_per_window": 20., "increment_mj_per_window": 15.})
        write("V6", drills={name: {"rejected": True} for name in ed.FAILURE_DRILLS})
        for kind in ("latency", "power"):
            ep.atomic_write_bytes(raw / kind / "per_window.csv",
                b"t_mono_begin_ns,t_mono_end_ns,wall_ms,stage_a_ms,stage_b_ms,stage_c_ms,gap_ms\n1000000,6000000,5,1,1,2,1\n6000000,11000000,5,1,1,2,1\n")
        ep.atomic_write_bytes(raw / "power/idle_pre.csv", b"t_mono_ns,vdd_in_w\n1,1\n2,1\n")
        telemetry_file = raw / "power/power_samples.csv"
        ep.atomic_write_bytes(telemetry_file, b"t_mono_ns,vdd_in_w\n0,4\n6000000,4\n12000000,4\n")
        contract = dict(self.contract, digests={"code": {**code, "snapshot": "c" * 64}, "device": "TEST_ONLY"},
                        drills=ed.FAILURE_DRILLS, dependencies={"TEST_ONLY": self.binding})
        def verify():
            files = [p.relative_to(self.evidence).as_posix() for p in raw.rglob("*") if p.is_file()]
            # Execute only the standalone remote verifier script, locally. No SSH.
            with patch.object(ep, "HAIQIN_ROOT", self.tmp):
                cmd = hv.SshHaiqinVerifier(base_python=sys.executable).build_verify_command(
                    "TEST_ONLY", files, contract)
            proc = subprocess.run(["sh", "-c", cmd[-1]], capture_output=True, text=True, check=False)
            return proc.returncode, json.loads(proc.stdout)

        rc, result = verify()
        self.assertEqual(rc, 0, result)
        self.assertTrue((self.tmp / "records/H-01/TEST_ONLY/task.json").is_file())
        self.assertFalse((self.evidence / "task.json").exists())
        self.assertEqual(result["recomputed"]["total_mj_per_window"], 20.)
        self.assertEqual(result["recomputed"]["fidelity"]["TEST_ONLY"]["mae_m"], 250.)
        for layer in ep.CODE_IDENTITY:
            with self.subTest(layer=layer), patch.dict(contract["digests"]["code"], {layer: "d" * 64}):
                rc, result = verify()
                self.assertEqual(rc, 2)
                self.assertIn("E_V7_RECOMPUTE: digest code", result["errors"])
        q3_path = raw / "V3_evidence.json"
        original = q3_path.read_bytes()
        for invalid in (-1, 0.5, True):
            with self.subTest(ulp=invalid):
                doc = json.loads(original)
                doc["q3_functional_sequence"]["steps"][1]["ulp"] = invalid
                ep.atomic_write_json(q3_path, doc)
                rc, result = verify()
                self.assertEqual(rc, 2)
                self.assertIn("E_V7_RECOMPUTE: Q3 ULP", result["errors"])
        ep.atomic_write_bytes(q3_path, original)
        # The averages still match. Invalid samples must fail before aggregation.
        for path, data, reason in (
            (raw / "power/idle_pre.csv", b"1,0\n2,2\n", "nonpositive idle VDD_IN"),
            (telemetry_file, b"0,-1\n6000000,4\n12000000,9\n", "nonpositive VDD_IN"),
        ):
            original = path.read_bytes()
            ep.atomic_write_bytes(path, b"t_mono_ns,vdd_in_w\n" + data)
            rc, result = verify()
            self.assertEqual(rc, 2)
            self.assertIn("E_V7_RECOMPUTE: " + reason, result["errors"])
            ep.atomic_write_bytes(path, original)
        ep.atomic_write_bytes(telemetry_file, b"t_mono_ns,vdd_in_w\n0,4\n6000000,5\n12000000,4\n")
        rc, result = verify()
        self.assertEqual(rc, 2)
        self.assertIn("E_V7_RECOMPUTE: total energy", result["errors"])


if __name__ == "__main__":
    unittest.main()
