"""Formal Plan B can record MemAvailable changes without making them a stop condition."""
import unittest

from scripts.remote_workflow.jetson_pack.benchmark import pilot_executors as pe
from scripts.remote_workflow.jetson_pack.measurement import memory_probe as mp


MIB = 2**20
PRE = dict(mem_available_bytes=12_285_243_392, swap_free_bytes=8_087_166_976, tj_c=44.687)
POST = dict(PRE, mem_available_bytes=12_249_288_704, tj_c=45.25)
PLAN = dict(branch="plan_b_v01", kind="formal", mem_available_policy="record_only")


class MemAvailableRecordOnly(unittest.TestCase):
    def test_failed_v01_observation_remains_a_failure_under_original_policy(self):
        strict = mp.check_post_exit_recovery(PRE, POST)
        self.assertEqual(strict["failure_codes"], [mp.F_MEM_RECOVERY_EXCEEDED])
        self.assertTrue(strict["pause_next_round"])
        self.assertNotIn("mem_available_policy", strict)
        for stage in ({"step": "V5"}, {}):
            req = dict(plan=PLAN, execution_env="formal", **stage)
            result = mp.check_post_exit_recovery(PRE, POST, mem_available_policy=pe._mem_available_policy(req))
            self.assertTrue(result["recovered"])
            self.assertFalse(result["pause_next_round"])
            self.assertEqual(result["mem_available_policy"], "record_only")
            self.assertIsNone(result["thresholds"]["max_mem_available_drop_mib"])
            self.assertEqual(result["mem_available_drop_bytes"], 35_954_688)
            self.assertEqual(result["mem_available_drop_mib"], 34.2890625)

    def test_no_limit_or_warning_and_signed_difference(self):
        for drop in (-MIB - 1, 0, 32*MIB, 32*MIB+1, 40*MIB+1, 1024*MIB):
            post = dict(POST, mem_available_bytes=PRE["mem_available_bytes"] - drop)
            result = mp.check_post_exit_recovery(PRE, post, mem_available_policy="record_only")
            self.assertEqual(result["mem_available_drop_bytes"], drop)
            self.assertEqual(result["mem_available_drop_mib"], drop / MIB)
            self.assertEqual(result["failure_codes"], [])
            self.assertNotIn("warning_codes", result)
            self.assertTrue(result["recovered"])
            self.assertFalse(result["pause_next_round"])

    def test_rss_cannot_replace_missing_or_invalid_mem_available(self):
        baseline = dict(PRE, vm_rss_bytes=100*MIB)
        incomplete = dict(baseline)
        del incomplete["mem_available_bytes"]
        invalid = [dict(baseline, mem_available_bytes=v) for v in (-1, None, False, "1", 1.5)]
        for sample in [incomplete, dict(baseline, mem_available_mib=1), *invalid]:
            for a, b in ((sample, baseline), (baseline, sample)):
                result = mp.check_post_exit_recovery(a, b, mem_available_policy="record_only")
                self.assertIn(mp.F_MISSING_RECOVERY_BASELINE, result["failure_codes"])
                self.assertIsNone(result["mem_available_drop_bytes"])
                self.assertTrue(result["pause_next_round"])

    def test_other_limits_still_stop(self):
        pre = dict(PRE, vm_rss_bytes=MIB)
        for update, code in (
            (dict(swap_free_bytes=PRE["swap_free_bytes"] - MIB - 1), mp.F_SWAP_RECOVERY_EXCEEDED),
            (dict(tj_c=PRE["tj_c"] + 3.001), mp.F_TEMP_RECOVERY_EXCEEDED),
            (dict(vm_rss_bytes=33*MIB + 1), mp.F_MEM_RECOVERY_EXCEEDED),
        ):
            result = mp.check_post_exit_recovery(pre, dict(POST, **update), mem_available_policy="record_only")
            self.assertEqual(result["failure_codes"], [code])
            self.assertTrue(result["pause_next_round"])
            self.assertFalse(result["recovered"])

    def test_only_frozen_formal_plan_b_can_select_policy(self):
        req = dict(plan=PLAN, execution_env="formal")
        for other in (
            dict(req, execution_env="pilot"),
            dict(req, plan=dict(PLAN, kind="pilot")),
            dict(req, plan=dict(PLAN, branch="other")),
            dict(req, plan=dict(branch="plan_b_v01", kind="formal"), mem_available_policy="record_only"),
            dict(req, step="V4"),
        ):
            self.assertIsNone(pe._mem_available_policy(other))
        with self.assertRaises(ValueError):
            mp.check_post_exit_recovery(PRE, POST, bartlett_pilot=True, mem_available_policy="record_only")
        with self.assertRaises(ValueError):
            mp.check_post_exit_recovery(PRE, POST, mem_available_policy="off")
