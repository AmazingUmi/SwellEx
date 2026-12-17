"""Independent V7 and formal receipt controls for signed MemAvailable observations."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from scripts.remote_workflow.jetson_pack.verification import plan_b_audit as audit


MIB = 2**20
POLICY = dict(branch="plan_b_v01", mem_available_policy="record_only")


def observation(drop):
    pre = dict(mem_available_bytes=12_285_243_392, swap_free_bytes=8_087_166_976, tj_c=44.687, oom_kill=0)
    post = dict(pre, mem_available_bytes=pre["mem_available_bytes"] - drop, tj_c=45.250)
    details = dict(recovered=True, pause_next_round=False, failure_codes=[],
                   mem_available_policy="record_only", mem_available_drop_bytes=drop,
                   mem_available_drop_mib=drop / MIB,
                   thresholds=dict(max_mem_available_drop_mib=None, max_rss_drift_mib=32,
                                   max_swap_drift_mib=1, max_temp_drift_c=3))
    return dict(pre_baseline=pre, post_baseline=post, child_pid=123, child_exit_code=0,
                measured_after_child_exit=True, recovered=True, pause_next_round=False,
                reasons=[], details=details)


class RecordOnlyAudit(unittest.TestCase):
    def test_sign_and_legacy_boundary(self):
        # Include the exact observed 34.2890625 MiB drop without reclassifying v01.
        for drop in (35_954_688, 300*MIB, -35_954_688, 0, 32*MIB, 32*MIB+1):
            with self.subTest(drop=drop):
                rec = observation(drop)
                summary = audit._recovery(POLICY, rec)
                self.assertEqual(summary["mem_available_drop_bytes"], drop)
                self.assertEqual(summary["mem_available_drop_mib"], drop/MIB)
                with self.assertRaises(ValueError):
                    audit._recovery({}, rec)
                rec["details"] = dict(failure_codes=[])
                with self.assertRaises(ValueError):
                    audit._recovery(POLICY, rec)
                if drop <= 32*MIB:
                    self.assertEqual(audit._recovery({}, rec), {})
                else:
                    with self.assertRaises(ValueError):
                        audit._recovery({}, rec)

    def test_missing_invalid_or_ambiguous_counters(self):
        for side in ("pre_baseline", "post_baseline"):
            for value in (None, -1, False, 1., "0"):
                rec = observation(0)
                rec[side]["mem_available_bytes"] = value
                with self.subTest(side=side, value=value), self.assertRaises(ValueError):
                    audit._recovery(POLICY, rec)
            rec = observation(0)
            rec[side]["mem_available_mib"] = 0
            with self.assertRaises(ValueError):
                audit._recovery(POLICY, rec)
            del rec[side]["mem_available_bytes"]
            with self.assertRaises(ValueError):
                audit._recovery(POLICY, rec)

    def test_tampering_and_unrelated_hard_stops(self):
        for changes in (dict(mem_available_drop_bytes=-1), dict(mem_available_drop_mib=0),
                        dict(mem_available_policy="off"), dict(failure_codes=["OTHER"]),
                        dict(pause_next_round=True), dict(warning_codes=["MEM_AVAILABLE_DROP"])):
            rec = observation(1)
            rec["details"].update(changes)
            with self.subTest(changes=changes), self.assertRaises(ValueError):
                audit._recovery(POLICY, rec)
        rec = observation(0)
        rec["details"]["thresholds"]["max_mem_available_drop_mib"] = 32
        with self.assertRaises(ValueError):
            audit._recovery(POLICY, rec)
        for changes in (dict(oom_kill=1), dict(swap_free_bytes=8_087_166_976-MIB-1), dict(tj_c=47.688)):
            rec = observation(35_954_688)
            rec["post_baseline"].update(changes)
            with self.subTest(changes=changes), self.assertRaises(ValueError):
                audit._recovery(POLICY, rec)

    def test_original_and_summary_must_match(self):
        with TemporaryDirectory() as tmp:
            raw = Path(tmp).resolve()
            (raw/"worker").mkdir()
            parent = raw/"worker/recovery_observation.json"
            rec = observation(35_954_688)
            result = dict(post_exit_recovery=rec)
            (raw/"post_exit_recovery.json").write_text(json.dumps(dict(rec, status="PASS")))
            parent.write_text(json.dumps(rec))
            audit._recovery_source(raw, result)
            parent.write_text(json.dumps(observation(0)))
            with self.assertRaisesRegex(ValueError, "recovery observation"):
                audit._recovery_source(raw, result)
            result["post_exit_recovery"] = observation(0)
            with self.assertRaisesRegex(ValueError, "recovery observation"):
                audit._recovery_source(raw, result)
