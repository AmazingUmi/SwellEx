"""Protect the distinction between host memory fluctuation and blocking failures."""
import copy
import unittest

from scripts.remote_workflow.jetson_pack.verification import artifacts as ea
from scripts.remote_workflow.jetson_pack.measurement import memory_probe as mp


MIB = 2**20
PRE = dict(mem_available_bytes=8192*MIB, swap_free_bytes=4096*MIB, tj_c=40.0)


def observation(drop):
    post = dict(PRE, mem_available_bytes=PRE["mem_available_bytes"] - drop)
    details = mp.check_post_exit_recovery(PRE, post, bartlett_pilot=True)
    return dict(pre_baseline=PRE.copy(), post_baseline=post, child_pid=123, child_exit_code=0,
                measured_after_child_exit=True, details=details,
                **{k: details[k] for k in ("recovered", "pause_next_round", "reasons")})


class BartlettRecovery(unittest.TestCase):
    def test_boundary_recovery_and_original_threshold(self):
        for drop in (-MIB, 0, 32*MIB, 32*MIB+1, 40*MIB, 40*MIB+1,
                     round(49.504*MIB), round(154.098*MIB)):
            with self.subTest(drop=drop):
                obs = observation(drop)
                d = obs["details"]
                self.assertEqual(d["warning_codes"], ["MEM_AVAILABLE_DROP"] if drop > 40*MIB else [])
                self.assertIs(d["above_original_32_mib"], drop > 32*MIB)
                self.assertIs(obs["recovered"], drop <= 40*MIB)
                self.assertIs(obs["pause_next_round"], False)
                self.assertEqual(d["failure_codes"], [])
                ea._verify_bartlett_recovery(obs, 123)
                strict = mp.check_post_exit_recovery(PRE, obs["post_baseline"])
                self.assertIs(strict["pause_next_round"], drop > 32*MIB)

    def test_concurrent_faults_block(self):
        for update in (dict(swap_free_bytes=PRE["swap_free_bytes"]-MIB-1),
                       dict(tj_c=43.001), dict(tj_c=None), dict(tj_c=float("nan")),
                       dict(mem_available_bytes=-1), dict(swap_free_bytes=False),
                       dict(vm_rss_bytes=33*MIB+1), dict(mem_available_mib=8192)):
            pre = dict(PRE, vm_rss_bytes=MIB)
            post = dict(pre, mem_available_bytes=8000*MIB)
            post.update(update)
            d = mp.check_post_exit_recovery(pre, post, bartlett_pilot=True)
            self.assertTrue(d["failure_codes"], update)
            self.assertTrue(d["pause_next_round"], update)
        for k in PRE:
            d = mp.check_post_exit_recovery(PRE, {x:y for x,y in PRE.items() if x != k}, bartlett_pilot=True)
            self.assertTrue(d["pause_next_round"])

    def test_forged_advisory(self):
        valid = observation(120*MIB)
        for field, value in (("child_exit_code", 1), ("child_pid", 456), ("recovered", True),
                             ("measured_after_child_exit", False), ("pause_next_round", True)):
            with self.assertRaises(ValueError):
                ea._verify_bartlett_recovery(dict(valid, **{field:value}), 123)
        for key, value in (("warning_codes", []), ("failure_codes", ["ERROR"]),
                           ("mem_available_drop_mib", 33), ("above_original_32_mib", False)):
            other = copy.deepcopy(valid)
            other["details"][key] = value
            with self.assertRaises(ValueError):
                ea._verify_bartlett_recovery(other, 123)
