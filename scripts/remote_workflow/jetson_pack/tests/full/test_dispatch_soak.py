"""Heavy regression (run separately, not discovered by the quick suite):

    python3 -B scripts/remote_workflow/jetson_pack/tests/full/test_dispatch_soak.py

Random fault sequences on the simulated Jetson; invariants that must hold after every sequence:
a run never has a duplicate valid key, the device never launches the same job twice, history files are never
rewritten, and the run eventually completes once the faults stop.
"""
from __future__ import annotations

import random
import sys
import unittest
from pathlib import Path
from unittest import mock

PROJECT = Path(__file__).resolve().parents[5]
if str(PROJECT) not in sys.path:
    sys.path.insert(0, str(PROJECT))

from scripts.remote_workflow.jetson_pack.dispatch import cli as ed
from scripts.remote_workflow.jetson_pack.dispatch import plan as ep
from scripts.remote_workflow.jetson_pack.tests.unit.test_dispatch import Env

FAULTS = (
    {"abnormal_exit": True},
    {"disconnect_on_call": 4},
    {"disconnect_after_dispatch": True},
    {"disconnect_on_fetch_once": True},
    {"corrupt_fetch_once": True},
    {"wrong_result_sha": True},
    {},
)


class DispatchSoak(Env):
    def test_random_fault_sequences_converge_without_duplicates(self):
        cred = self.issue("15W")
        for seed in range(25):
            rng = random.Random(seed)
            with self.subTest(seed=seed):
                for path in list(self.layout.run_root().glob("*")):
                    if path.is_dir() and path.name != "_rejected":
                        import shutil
                        shutil.rmtree(path)
                if (self.sim / "state").exists():
                    import shutil
                    shutil.rmtree(self.sim / "state")
                run_id = None
                history: dict[Path, bytes] = {}
                for attempt in range(8):
                    faults = rng.choice(FAULTS) if attempt < 4 else {}
                    self.set_sim("15W", faults)
                    extra = ("--resume-run", run_id) if run_id else ()
                    with mock.patch.object(ed, "MAX_POLLS", 3):
                        code, out, err = self.do_run(cred, extra=extra)
                    runs = self.run_dirs()
                    if runs:
                        run_id = runs[0].parent.name
                        for name in ("first_check.json", "run_manifest.json"):
                            data = (runs[0] / name).read_bytes()
                            self.assertEqual(history.setdefault(runs[0] / name, data), data)
                    if code == 0:
                        break
                self.assertEqual(code, 0, (seed, out, err))
                record = ep.RunRecord(self.only_run())
                self.assertTrue(record.is_sealed())
                self.assertEqual(ep.verify_results_on_disk(self.only_run()), [])
                results = ep.collect_results(self.only_run())          # raises on any duplicate valid key
                self.assertEqual(len(results), len(self.keys))
                jobs = [entry["job_id"] for entry in self.dispatch_log()]
                self.assertEqual(len(jobs), len(set(jobs)))
                self.assert_production_trees_untouched()

    def test_crash_missing_or_inconsistent_result_does_not_allow_remeasurement(self):
        import json as _json
        import shutil as _shutil

        cred = self.issue("15W")
        for seed in range(5):
            with self.subTest(seed=seed):
                for path in list(self.layout.run_root().glob("*")):
                    if path.is_dir() and path.name != "_rejected":
                        _shutil.rmtree(path)
                if (self.sim / "state").exists():
                    _shutil.rmtree(self.sim / "state")

                class CrashFirstSegmentDevice(ed.SimulatedDevice):
                    def dispatch_run(self, spec):
                        reply = super().dispatch_run(spec)
                        if self.dispatch_calls == 1:
                            job_dir = self._job(spec["job_id"])
                            data = _json.loads((job_dir / "results.json").read_text(encoding="utf-8"))
                            keep_n = seed % 3
                            if keep_n > 0:
                                (job_dir / "partial_units.json").write_text(
                                    _json.dumps({"entries": data["entries"][:keep_n], "measurement_exit": 137}),
                                    encoding="utf-8",
                                )
                            result = job_dir / "results.json"
                            if seed % 2:
                                data["entries"] = data["results"] = data["entries"][:keep_n]
                                data["measurement_exit"] = data["measurement_exit_code"] = 137
                                data["sealed_sha256"] = ep.canonical_sha256(data["entries"])
                                result.write_text(_json.dumps(data))
                            else:
                                result.unlink()
                            st = _json.loads((job_dir / "state.json").read_text(encoding="utf-8"))
                            st.update({"state": "INTERRUPTED", "measurement_exit": 137, "measurement_exit_code": 137, "alive": False})
                            (job_dir / "state.json").write_text(_json.dumps(st), encoding="utf-8")
                        return reply

                dev = CrashFirstSegmentDevice(self.sim)
                code1, _, _ = self.do_run(cred, device_factory=lambda *a, **kw: dev)
                self.assertEqual(code1, 1)
                run_dir = self.only_run()
                run_id = run_dir.parent.name
                code2, out2, err2 = self.do_run(cred, extra=("--resume-run", run_id), device_factory=lambda *a, **kw: dev)
                self.assertEqual(code2, 1, out2 + err2)
                self.assertIn("completed_keys" if seed % 2 else "E_RESULTS_NOT_FOUND", err2)
                self.assertFalse(ep.RunRecord(run_dir).is_sealed())
                self.assertEqual(ep.collect_results(run_dir), {})
                self.assertEqual(len(self.dispatch_log()), 1)


if __name__ == "__main__":
    unittest.main()
