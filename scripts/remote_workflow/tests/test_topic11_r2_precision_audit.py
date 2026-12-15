"""Topic 11 R2 / W1c: precision audit, reference split, engine audit and grid tracing tests.

Counter-examples first.  ``_legacy_*`` helpers embed the round-1 logic verbatim (summary.py
L952-970 TF32 check, L1568-1585 automatic exemption, L4616-4620 counting, jetson_runner
discrete judgement) so the old defects stay reproducible after the fixes.
Findings: M-BLK-02, M-BLK-05, M-BLK-06, M-IMP-01, M-IMP-02, M-IMP-12.
"""
from __future__ import annotations

import ast
import copy
import hashlib
import importlib.util
import json
import os
import stat
import sys
import tempfile
import unittest
from datetime import date
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

from scripts.remote_workflow.edge_benchmark import FIDELITY_THRESHOLDS
from scripts.remote_workflow.edge_benchmark import pack_haiqin_bundle as phb
from scripts.remote_workflow.edge_benchmark import precision_audit as pa

_HAS_TORCH = importlib.util.find_spec("torch") is not None

REPO = Path(__file__).resolve().parents[3]
R1_BUILDS = REPO / "output" / "data" / "topic11-jetson-edge-summary" / "raw" / "fidelity" / "trt_builds"
N = 700
TODAY = date.today().isoformat()
SHA_A = "a" * 64
SHA_B = "b" * 64


# ---------------------------------------------------------------------------
# Round-1 behaviour, verbatim
# ---------------------------------------------------------------------------
def _legacy_check_tf32_disabled(backend, rec, context):  # summary.py L952-970
    if backend in ("gpu_native_fp32", "gpu_static_fp32"):
        fp32_info = rec.get("fp32_info")
        if isinstance(fp32_info, dict):
            api = fp32_info.get("api")
            if api == "fp32_precision_ieee":
                if fp32_info.get("matmul_fp32_precision") != "ieee" or fp32_info.get("cudnn_fp32_precision") != "ieee":
                    return f"{context}: TF32 not disabled"
            elif api == "allow_tf32_false":
                if fp32_info.get("matmul_allow_tf32") is not False or fp32_info.get("cudnn_allow_tf32") is not False:
                    return f"{context}: TF32 not disabled"
    if backend in ("trt_fp32", "trt_accel"):
        if rec.get("no_tf32") is False:
            return f"{context}: TensorRT no_tf32 is False"
        cmd = rec.get("command")
        if isinstance(cmd, list) and "--noTF32" not in cmd:
            return f"{context}: TensorRT build command missing --noTF32"
    return None


def _legacy_continuous_gate(hist_errs, is_verified_tf32_gap, status_vs_ieee):  # summary.py L1580-1585
    """Returns (row_errors, gate_basis)."""
    if hist_errs:
        if is_verified_tf32_gap and status_vs_ieee == "PASS":
            return [], "haiqin_ieee_fp32_dual_ref"
        return list(hist_errs), "historical_csv"
    return [], "historical_csv"


def _legacy_count_historical(gate_bases):  # summary.py L4616-4620
    return sum(1 for g in gate_bases if g != "haiqin_ieee_fp32_dual_ref")


def _legacy_discrete_argmax_only(pred_idx, ref_idx):
    """R1 judged discrete outputs on the readout distance/argmax; a wrong grid never surfaced."""
    return all(a == b for a, b in zip(pred_idx, ref_idx))


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------
def _flat(value, n=N):
    return [value] * n


def _true():
    return _flat(2.0)


def _verdict(status="PASS", reference="historical_csv", sha=None, **metrics):
    return pa.RefVerdict(reference, status, N, metrics, () if status == "PASS" else ("FID-CONT-MAXWIN",), sha)


def _failing_historical(max_win=2.0):
    pred = _flat(2.1)
    ref = list(pred)
    pred[0] += max_win / 1000.0  # one window differs by max_win metres, MAE shift 2/700 m
    return pa.judge_continuous_fp32(pred, ref, _true(), reference_sha256=None)


def _ieee_pass(sha=SHA_A):
    return pa.judge_continuous_fp32(_flat(2.1), _flat(2.1), _true(), reference="haiqin_ieee_fp32", reference_sha256=sha)


# ---------------------------------------------------------------------------
# Thresholds
# ---------------------------------------------------------------------------
class ThresholdPinTests(unittest.TestCase):
    def test_constants_equal_frozen_r1_thresholds(self) -> None:
        self.assertEqual(pa.DELTA_MAE_FP32_M, FIDELITY_THRESHOLDS["fp32_delta_mae_m"])
        self.assertEqual(pa.CONTINUOUS_MAX_WINDOW_M, FIDELITY_THRESHOLDS["fp32_continuous_max_win_m"])
        self.assertEqual(pa.DISCRETE_SCORE_MAX_ABS, FIDELITY_THRESHOLDS["fp32_discrete_score_max_abs"])
        self.assertEqual(pa.ACCELERATED_DELTA_MAE_M, FIDELITY_THRESHOLDS["trt_accel_delta_mae_m"])


# ---------------------------------------------------------------------------
# TF32 evidence / single interface
# ---------------------------------------------------------------------------
class LegacyTf32DefectTests(unittest.TestCase):
    def test_legacy_accepts_missing_or_unknown_tf32_fields(self) -> None:
        for rec in ({}, {"fp32_info": None}, {"fp32_info": {}}, {"fp32_info": {"api": "mystery"}},
                    {"fp32_info": {"torch_version": "2.5.0"}}):
            self.assertIsNone(_legacy_check_tf32_disabled("gpu_native_fp32", rec, "ctx"), rec)

    def test_legacy_trt_check_is_dead_without_command_or_flag(self) -> None:
        self.assertIsNone(_legacy_check_tf32_disabled("trt_fp32", {"config_id": "x"}, "ctx"))

    def test_new_audit_rejects_every_legacy_pass(self) -> None:
        for rec in (None, {}, {"api": "mystery"}, pa.PrecisionRecord.from_r1_fp32_info({"api": "allow_tf32_false"})):
            ids = [f.check_id for f in pa.audit_precision_record(rec)]
            self.assertIn("PA-TF32-MISSING", ids, rec)
            self.assertEqual(pa.tf32_evidence_status(rec), pa.Tf32Evidence.MISSING)


def _rec(**kw):
    base = dict(process_role="w", pid=10, api=pa.API_LEGACY, interfaces_used=(pa.API_LEGACY,),
                matmul_tf32=False, cudnn_tf32=False, amp_enabled=False, cuda_used=True)
    base.update(kw)
    return pa.PrecisionRecord(**base)


class Tf32EvidenceTests(unittest.TestCase):
    def test_proven_off_and_on(self) -> None:
        self.assertEqual(pa.tf32_evidence_status(_rec()), pa.Tf32Evidence.PROVEN_OFF)
        self.assertEqual(pa.tf32_evidence_status(_rec(cudnn_tf32=True)), pa.Tf32Evidence.PROVEN_ON)
        self.assertEqual(pa.tf32_paths_enabled(_rec(cudnn_tf32=True)), ("cudnn",))

    def test_missing_each_flag(self) -> None:
        self.assertEqual(pa.tf32_evidence_status(_rec(matmul_tf32=None)), pa.Tf32Evidence.MISSING)
        self.assertEqual(pa.tf32_evidence_status(_rec(cudnn_tf32=None)), pa.Tf32Evidence.MISSING)
        self.assertEqual(pa.tf32_evidence_status(_rec(api=None)), pa.Tf32Evidence.MISSING)
        self.assertEqual(pa.tf32_evidence_status(None), pa.Tf32Evidence.MISSING)
        # S2-01 counterexample: under fp32_precision, cudnn_conv_tf32=None MUST be MISSING (never silently skipped!)
        missing_conv = _rec(
            api=pa.API_NEW,
            interfaces_used=(pa.API_NEW,),
            cudnn_conv_tf32=None,
            matmul_tf32=False,
            cudnn_tf32=False,
        )
        self.assertEqual(pa.tf32_evidence_status(missing_conv), pa.Tf32Evidence.MISSING)
        self.assertIn("PA-TF32-MISSING", [f.check_id for f in pa.audit_precision_record(missing_conv)])
        with_conv = _rec(
            api=pa.API_NEW,
            interfaces_used=(pa.API_NEW,),
            cudnn_conv_tf32=False,
            matmul_tf32=False,
            cudnn_tf32=False,
        )
        self.assertEqual(pa.tf32_evidence_status(with_conv), pa.Tf32Evidence.PROVEN_OFF)
        # When cudnn.rnn is present on PyTorch, cudnn_rnn_tf32=None is MISSING and True is PROVEN_ON
        missing_rnn = _rec(
            api=pa.API_NEW,
            interfaces_used=(pa.API_NEW,),
            matmul_tf32=False,
            cudnn_tf32=False,
            cudnn_conv_tf32=False,
            cudnn_rnn_present=True,
            cudnn_rnn_tf32=None,
        )
        self.assertEqual(pa.tf32_evidence_status(missing_rnn), pa.Tf32Evidence.MISSING)
        rnn_on = _rec(
            api=pa.API_NEW,
            interfaces_used=(pa.API_NEW,),
            matmul_tf32=False,
            cudnn_tf32=False,
            cudnn_conv_tf32=False,
            cudnn_rnn_present=True,
            cudnn_rnn_tf32=True,
        )
        self.assertEqual(pa.tf32_evidence_status(rnn_on), pa.Tf32Evidence.PROVEN_ON)
        self.assertEqual(pa.tf32_paths_enabled(rnn_on), ("cudnn_rnn",))
        rnn_off = _rec(
            api=pa.API_NEW,
            interfaces_used=(pa.API_NEW,),
            matmul_tf32=False,
            cudnn_tf32=False,
            cudnn_conv_tf32=False,
            cudnn_rnn_present=True,
            cudnn_rnn_tf32=False,
        )
        self.assertEqual(pa.tf32_evidence_status(rnn_off), pa.Tf32Evidence.PROVEN_OFF)

    def test_cpu_only_needs_explicit_cuda_not_used(self) -> None:
        cpu = pa.PrecisionRecord(process_role="cpu", pid=1, api=pa.API_CPU_ONLY, cuda_used=False)
        self.assertEqual(pa.tf32_evidence_status(cpu), pa.Tf32Evidence.PROVEN_OFF)
        unknown = pa.PrecisionRecord(process_role="cpu", pid=1, api=pa.API_CPU_ONLY, cuda_used=None)
        self.assertEqual(pa.tf32_evidence_status(unknown), pa.Tf32Evidence.MISSING)

    def test_conflicts(self) -> None:
        self.assertEqual(pa.tf32_evidence_status(_rec(cudnn_tf32=True, env={"NVIDIA_TF32_OVERRIDE": "0"})),
                         pa.Tf32Evidence.CONFLICT)
        self.assertEqual(pa.tf32_evidence_status(_rec(cudnn_tf32=True, claimed_tf32_off=True)),
                         pa.Tf32Evidence.CONFLICT)
        self.assertEqual(pa.tf32_evidence_status(_rec(claimed_tf32_off=False)), pa.Tf32Evidence.CONFLICT)
        mixed = _rec(interfaces_used=(pa.API_LEGACY, pa.API_NEW))
        self.assertEqual(pa.tf32_evidence_status(mixed), pa.Tf32Evidence.CONFLICT)
        # S2-01 counterexamples: TORCH_ALLOW_TF32_CUBLAS_OVERRIDE=1 / CUDNN_OVERRIDE=1 vs OFF flags
        cublas_conflict = _rec(env={"TORCH_ALLOW_TF32_CUBLAS_OVERRIDE": "1"})
        self.assertEqual(pa.tf32_evidence_status(cublas_conflict), pa.Tf32Evidence.CONFLICT)
        self.assertIn("PA-TF32-CONFLICT", [f.check_id for f in pa.audit_precision_record(cublas_conflict)])
        cudnn_conflict = _rec(env={"TORCH_ALLOW_TF32_CUDNN_OVERRIDE": "1"})
        self.assertEqual(pa.tf32_evidence_status(cudnn_conflict), pa.Tf32Evidence.CONFLICT)
        self.assertIn("PA-TF32-CONFLICT", [f.check_id for f in pa.audit_precision_record(cudnn_conflict)])
        # Even when cudnn_tf32=True, matmul_tf32=False still conflicts with CUBLAS override=1
        self.assertEqual(
            pa.tf32_evidence_status(_rec(matmul_tf32=False, cudnn_tf32=True,
                                         env={"TORCH_ALLOW_TF32_CUBLAS_OVERRIDE": "1"})),
            pa.Tf32Evidence.CONFLICT,
        )
        # Contradictory env vars: NVIDIA_TF32_OVERRIDE=0 + TORCH_ALLOW_TF32_CUBLAS_OVERRIDE=1
        self.assertEqual(
            pa.tf32_evidence_status(_rec(matmul_tf32=True, cudnn_tf32=False,
                                         env={"NVIDIA_TF32_OVERRIDE": "0",
                                              "TORCH_ALLOW_TF32_CUBLAS_OVERRIDE": "1"})),
            pa.Tf32Evidence.CONFLICT,
        )
        # Non-override "0" values do not cause spurious conflict with OFF flags
        self.assertEqual(
            pa.tf32_evidence_status(_rec(env={"TORCH_ALLOW_TF32_CUBLAS_OVERRIDE": "0",
                                              "TORCH_ALLOW_TF32_CUDNN_OVERRIDE": "0"})),
            pa.Tf32Evidence.PROVEN_OFF,
        )

    def test_env_override_zero_with_flags_off_is_still_proven_off(self) -> None:
        self.assertEqual(pa.tf32_evidence_status(_rec(env={"NVIDIA_TF32_OVERRIDE": "0"})), pa.Tf32Evidence.PROVEN_OFF)

    def test_audit_findings(self) -> None:
        self.assertEqual(pa.audit_precision_record(_rec()), [])
        self.assertEqual([f.check_id for f in pa.audit_precision_record(_rec(cudnn_tf32=True))], ["PA-TF32-ON"])
        self.assertEqual([f.check_id for f in pa.audit_precision_record(_rec(amp_enabled=None))], ["PA-AMP-MISSING"])
        self.assertEqual([f.check_id for f in pa.audit_precision_record(_rec(amp_enabled=True))], ["PA-AMP-ON"])
        self.assertEqual(pa.audit_precision_record(_rec(cudnn_tf32=True), expect_tf32_off=False), [])

    def test_record_round_trip_and_r1_adapter(self) -> None:
        rec = _rec(env={"NVIDIA_TF32_OVERRIDE": None}, torch_version="2.5.0", kind="run", r2_id="r")
        self.assertEqual(pa.PrecisionRecord.from_dict(rec.to_dict()), rec)
        r1 = {"api": "allow_tf32_false", "matmul_allow_tf32": False, "cudnn_allow_tf32": False,
              "cuda_available": True, "torch_version": "2.5.0a0", "env_NVIDIA_TF32_OVERRIDE": None}
        adapted = pa.PrecisionRecord.from_r1_fp32_info(r1)
        self.assertEqual(pa.tf32_evidence_status(adapted), pa.Tf32Evidence.PROVEN_OFF)
        self.assertIsNone(adapted.amp_enabled)  # R1 never recorded AMP -> strict audit flags it
        self.assertEqual([f.check_id for f in pa.audit_precision_record(adapted)], ["PA-AMP-MISSING"])
        new_api_missing_conv = pa.PrecisionRecord.from_r1_fp32_info(
            {"api": "fp32_precision_ieee", "matmul_fp32_precision": "ieee", "cudnn_fp32_precision": "ieee"})
        self.assertEqual(pa.tf32_evidence_status(new_api_missing_conv), pa.Tf32Evidence.MISSING)
        new_api_complete = pa.PrecisionRecord.from_r1_fp32_info(
            {"api": "fp32_precision_ieee", "matmul_fp32_precision": "ieee", "cudnn_fp32_precision": "ieee",
             "cudnn_conv_fp32_precision": "ieee", "cudnn_rnn_fp32_precision": "ieee"})
        self.assertEqual(pa.tf32_evidence_status(new_api_complete), pa.Tf32Evidence.PROVEN_OFF)
        cpu = pa.PrecisionRecord.from_r1_fp32_info({"api": "cpu_fp32", "num_threads": 4})
        self.assertEqual(pa.tf32_evidence_status(cpu), pa.Tf32Evidence.PROVEN_OFF)
        self.assertEqual(pa.tf32_evidence_status(pa.PrecisionRecord.from_r1_fp32_info(None)), pa.Tf32Evidence.MISSING)


class SingleInterfaceTests(unittest.TestCase):
    def test_same_process_two_interfaces_rejected(self) -> None:
        a = _rec(api=pa.API_NEW, interfaces_used=(pa.API_NEW,))
        b = _rec(api=pa.API_LEGACY, interfaces_used=(pa.API_LEGACY,))
        with self.assertRaises(pa.MixedPrecisionInterfaceError) as ctx:
            pa.require_single_precision_interface([a, b])
        self.assertEqual(ctx.exception.check_id, "PA-API-MIX")

    def test_one_record_using_both_rejected(self) -> None:
        with self.assertRaises(pa.MixedPrecisionInterfaceError):
            pa.require_single_precision_interface([_rec(interfaces_used=(pa.API_NEW, pa.API_LEGACY))])

    def test_different_processes_may_differ_and_same_may_repeat(self) -> None:
        recs = [_rec(pid=1), _rec(pid=1), _rec(pid=2, api=pa.API_NEW, interfaces_used=(pa.API_NEW,))]
        self.assertEqual(pa.require_single_precision_interface(recs),
                         {(1, None): pa.API_LEGACY, (2, None): pa.API_NEW})
        # same pid but different start token is a different process (pid reuse)
        recs = [_rec(pid=1, process_start_token="t1"),
                _rec(pid=1, process_start_token="t2", api=pa.API_NEW, interfaces_used=(pa.API_NEW,))]
        self.assertEqual(len(pa.require_single_precision_interface(recs)), 2)

    def test_unknown_api_is_missing_evidence(self) -> None:
        with self.assertRaises(pa.Tf32EvidenceError) as ctx:
            pa.require_single_precision_interface([_rec(api=None)])
        self.assertEqual(ctx.exception.check_id, "PA-TF32-MISSING")

    def test_cpu_only_record_does_not_conflict_with_gpu_record(self) -> None:
        cpu = pa.PrecisionRecord(process_role="c", pid=1, api=pa.API_CPU_ONLY, cuda_used=False)
        self.assertEqual(pa.require_single_precision_interface([cpu, _rec(pid=1)]), {(1, None): pa.API_LEGACY})


def _fake_torch(*, new_api: bool, strict_mix: bool = False, with_rnn: bool = False):
    """Minimal torch stand-in.  ``strict_mix`` models PyTorch >= 2.9 rejecting mixed interfaces."""
    state = {"used": set()}

    class Guard(SimpleNamespace):
        def __setattr__(self, name, value):
            if name in ("allow_tf32", "fp32_precision"):
                state["used"].add(name)
                if strict_mix and len(state["used"]) > 1:
                    raise RuntimeError("mixed legacy and new TF32 API")
            super().__setattr__(name, value)

    def make():
        obj = Guard()
        obj.__dict__["allow_tf32"] = True
        if new_api:
            obj.__dict__["fp32_precision"] = "tf32"
        return obj

    matmul, cudnn = make(), make()
    if new_api:
        cudnn.__dict__["conv"] = make()
        if with_rnn:
            cudnn.__dict__["rnn"] = make()
    torch = SimpleNamespace(
        __version__="9.9.9",
        backends=SimpleNamespace(cuda=SimpleNamespace(matmul=matmul), cudnn=cudnn),
        cuda=SimpleNamespace(is_available=lambda: True),
        is_autocast_enabled=lambda: False,
    )
    torch._state = state
    return torch


class ApplyAndReadbackTests(unittest.TestCase):
    def test_r1_pattern_mixes_interfaces_and_new_helper_does_not(self) -> None:
        torch = _fake_torch(new_api=True, strict_mix=True)
        # R1: disable via fp32_precision then flip the legacy attribute -> rejected by strict torch
        torch.backends.cuda.matmul.fp32_precision = "ieee"
        with self.assertRaises(RuntimeError):
            torch.backends.cudnn.allow_tf32 = True
        torch2 = _fake_torch(new_api=True, strict_mix=True)
        api = pa.apply_tf32_setting(torch2, matmul=False, cudnn=True)
        self.assertEqual(api, pa.API_NEW)
        self.assertEqual(torch2._state["used"], {"fp32_precision"})
        rec = pa.read_effective_precision(torch2, api, process_role="repro", pid=5)
        self.assertEqual((rec.matmul_tf32, rec.cudnn_tf32, rec.cudnn_conv_tf32), (False, True, True))
        self.assertEqual(pa.tf32_evidence_status(rec), pa.Tf32Evidence.PROVEN_ON)
        pa.apply_tf32_setting(torch2, matmul=False, cudnn=False, api=api)
        off = pa.read_effective_precision(torch2, api, process_role="ieee", pid=5)
        self.assertEqual(pa.tf32_evidence_status(off), pa.Tf32Evidence.PROVEN_OFF)
        self.assertEqual(pa.require_single_precision_interface([rec, off]), {(5, None): pa.API_NEW})

    def test_legacy_only_torch(self) -> None:
        torch = _fake_torch(new_api=False)
        self.assertEqual(pa.select_precision_api(torch), pa.API_LEGACY)
        pa.apply_tf32_setting(torch, matmul=False, cudnn=True)
        rec = pa.read_effective_precision(torch, pa.API_LEGACY, process_role="repro", pid=1,
                                          env={"NVIDIA_TF32_OVERRIDE": None})
        self.assertEqual((rec.matmul_tf32, rec.cudnn_tf32), (False, True))
        self.assertFalse(rec.amp_enabled)
        self.assertTrue(rec.cuda_used)
        self.assertEqual(rec.torch_version, "9.9.9")
        self.assertEqual(rec.env, {"NVIDIA_TF32_OVERRIDE": None})

    def test_none_precision_value_is_not_a_proven_state(self) -> None:
        torch = _fake_torch(new_api=True)
        torch.backends.cuda.matmul.fp32_precision = "none"
        rec = pa.read_effective_precision(torch, pa.API_NEW, process_role="x", pid=1)
        self.assertIsNone(rec.matmul_tf32)
        self.assertEqual(pa.tf32_evidence_status(rec), pa.Tf32Evidence.MISSING)

    def test_unreadable_amp_is_none(self) -> None:
        torch = _fake_torch(new_api=False)
        torch.is_autocast_enabled = lambda: (_ for _ in ()).throw(RuntimeError("x"))
        rec = pa.read_effective_precision(torch, pa.API_LEGACY, process_role="x", pid=1)
        self.assertIsNone(rec.amp_enabled)

    def test_bad_api_name(self) -> None:
        with self.assertRaises(ValueError):
            pa.read_effective_precision(_fake_torch(new_api=False), "bogus", process_role="x", pid=1)

    def test_read_effective_precision_cpu_only_succeeds_cleanly(self) -> None:
        # 1. With torch_mod=None and minimal arguments
        rec_none = pa.read_effective_precision(None, pa.API_CPU_ONLY)
        self.assertEqual(rec_none.api, pa.API_CPU_ONLY)
        self.assertEqual(rec_none.interfaces_used, (pa.API_CPU_ONLY,))
        self.assertFalse(rec_none.matmul_tf32)
        self.assertFalse(rec_none.cudnn_tf32)
        self.assertFalse(rec_none.cudnn_conv_tf32)
        self.assertFalse(rec_none.cudnn_rnn_tf32)
        self.assertFalse(rec_none.amp_enabled)
        self.assertFalse(rec_none.cuda_used)
        self.assertFalse(rec_none.cuda_available)
        self.assertIsNone(rec_none.torch_num_threads)
        self.assertIsNone(rec_none.torch_num_interop_threads)
        self.assertEqual(pa.tf32_evidence_status(rec_none), pa.Tf32Evidence.PROVEN_OFF)
        self.assertEqual(pa.audit_precision_record(rec_none), [])

        # 2. With a torch-like object exposing thread getters and env overrides
        ft = _fake_torch(new_api=True)
        ft.get_num_threads = lambda: 4
        ft.get_num_interop_threads = lambda: 1
        env = {"NVIDIA_TF32_OVERRIDE": "0", "TORCH_ALLOW_TF32_CUBLAS_OVERRIDE": None}
        rec = pa.read_effective_precision(
            ft,
            pa.API_CPU_ONLY,
            process_role="worker_cpu4",
            pid=42,
            env=env,
            kind="pilot",
            r2_id="r2-test",
        )
        self.assertEqual(rec.api, pa.API_CPU_ONLY)
        self.assertEqual(rec.pid, 42)
        self.assertEqual(rec.torch_version, "9.9.9")
        self.assertEqual(rec.torch_num_threads, 4)
        self.assertEqual(rec.torch_num_interop_threads, 1)
        self.assertFalse(rec.cuda_used)
        self.assertFalse(rec.cuda_available)
        self.assertFalse(rec.amp_enabled)
        self.assertEqual(rec.env, env)
        self.assertEqual(pa.PrecisionRecord.from_dict(rec.to_dict()), rec)
        self.assertEqual(pa.tf32_evidence_status(rec), pa.Tf32Evidence.PROVEN_OFF)
        self.assertEqual(pa.audit_precision_record(rec), [])

    def test_enabled_shorthand_and_cudnn_rnn_tracking(self) -> None:
        torch_rnn = _fake_torch(new_api=True, strict_mix=True, with_rnn=True)
        api = pa.apply_tf32_setting(torch_rnn, enabled=False)
        self.assertEqual(api, pa.API_NEW)
        self.assertEqual(torch_rnn._state["used"], {"fp32_precision"})
        rec = pa.read_effective_precision(torch_rnn, api, process_role="ieee", pid=7)
        self.assertEqual((rec.matmul_tf32, rec.cudnn_tf32, rec.cudnn_conv_tf32, rec.cudnn_rnn_tf32),
                         (False, False, False, False))
        self.assertTrue(rec.cudnn_rnn_present)
        self.assertEqual(pa.tf32_evidence_status(rec), pa.Tf32Evidence.PROVEN_OFF)
        # If cudnn.rnn is left at "none", evidence must be MISSING
        torch_rnn.backends.cudnn.rnn.fp32_precision = "none"
        rec_none = pa.read_effective_precision(torch_rnn, api, process_role="ieee", pid=7)
        self.assertIsNone(rec_none.cudnn_rnn_tf32)
        self.assertEqual(pa.tf32_evidence_status(rec_none), pa.Tf32Evidence.MISSING)
        # If cudnn.rnn is "tf32", it is reported in tf32_paths_enabled
        torch_rnn.backends.cudnn.rnn.fp32_precision = "tf32"
        rec_on = pa.read_effective_precision(torch_rnn, api, process_role="repro", pid=7)
        self.assertEqual(pa.tf32_evidence_status(rec_on), pa.Tf32Evidence.PROVEN_ON)
        self.assertEqual(pa.tf32_paths_enabled(rec_on), ("cudnn_rnn",))
        with self.assertRaises(ValueError):
            pa.apply_tf32_setting(torch_rnn)


# ---------------------------------------------------------------------------
# Judgements
# ---------------------------------------------------------------------------
class ContinuousJudgementTests(unittest.TestCase):
    def test_identical_series_pass_with_zero_metrics(self) -> None:
        v = pa.judge_continuous_fp32(_flat(2.1), _flat(2.1), _true())
        self.assertEqual(v.status, "PASS")
        self.assertEqual(v.metrics["delta_mae_m"], 0.0)
        self.assertAlmostEqual(v.metrics["mae_pred_m"], 100.0, places=9)  # km converted to m once

    def test_delta_mae_is_difference_of_maes_not_mean_of_differences(self) -> None:
        # pred errors +0.1 m and ref errors -0.1 m have the same |error|: dMAE = 0 though every window differs 0.2 m
        pred = _flat(2.1)
        ref = _flat(1.9)
        v = pa.judge_continuous_fp32(pred, ref, _true())
        self.assertAlmostEqual(v.metrics["delta_mae_m"], 0.0, places=9)
        self.assertAlmostEqual(v.metrics["max_win_diff_m"], 200.0, places=6)
        self.assertEqual(v.failed_checks, ("FID-CONT-MAXWIN",))

    def test_boundaries_dmae_005_and_maxwin_050(self) -> None:
        # all 700 windows shifted by exactly 0.05 m -> dMAE 0.05 (<=) passes; 0.0501 fails
        ref = _flat(2.1)
        ok = pa.judge_continuous_fp32(_flat(2.1 + 0.0000499), ref, _true())
        self.assertEqual(ok.status, "PASS", ok.metrics)
        bad = pa.judge_continuous_fp32(_flat(2.1 + 0.0000502), ref, _true())
        self.assertEqual(bad.failed_checks, ("FID-CONT-DMAE",))
        pred = _flat(2.1)
        pred[3] += 0.0004999  # 0.4999 m single window: dMAE tiny, max just under 0.5 -> pass
        self.assertEqual(pa.judge_continuous_fp32(pred, ref, _true()).status, "PASS")
        pred[3] += 0.0000011  # 0.5010 m
        v = pa.judge_continuous_fp32(pred, ref, _true())
        self.assertEqual(v.failed_checks, ("FID-CONT-MAXWIN",))
        self.assertEqual(v.extra["worst_window_idx"], 3)
        self.assertGreater(v.metrics["worst_window_signed_diff_m"], 0.0)  # direction preserved

    def test_p99_uses_linear_r7(self) -> None:
        pred = [2.1 + i * 1.0e-7 for i in range(N)]
        v = pa.judge_continuous_fp32(pred, _flat(2.1), _true())
        self.assertAlmostEqual(v.metrics["p99_win_diff_m"], pa.quantile_r7([i * 1.0e-4 for i in range(N)], 0.99),
                               places=9)

    def test_window_count_must_be_exactly_700(self) -> None:
        for n in (699, 701):
            with self.assertRaises(pa.FidelityInputError) as ctx:
                pa.judge_continuous_fp32(_flat(2.0, n), _flat(2.0, n), _flat(2.0, n))
            self.assertEqual(ctx.exception.check_id, "PA-FID-WINDOWS")
        with self.assertRaises(pa.FidelityInputError):
            pa.judge_continuous_fp32(_flat(2.0), _flat(2.0, 699), _true())

    def test_nonfinite_fails_with_check_id(self) -> None:
        pred = _flat(2.1)
        pred[5] = float("nan")
        v = pa.judge_continuous_fp32(pred, _flat(2.1), _true())
        self.assertEqual((v.status, v.failed_checks), ("FAIL", ("FID-NONFINITE",)))
        self.assertIsNone(v.metrics["delta_mae_m"])


class AcceleratedJudgementTests(unittest.TestCase):
    def test_gate_is_dmae_050_and_window_diffs_are_not_gated(self) -> None:
        pred = _flat(2.1)
        pred[0] += 0.004  # 4 m single window: reported only
        v = pa.judge_accelerated(pred, _flat(2.1), _true())
        self.assertEqual(v.status, "PASS")
        self.assertAlmostEqual(v.extra["window_diff_distribution"]["max_m"], 4.0, places=6)
        self.assertEqual(v.reference, "jetson_gpu_native_fp32")
        shifted = pa.judge_accelerated(_flat(2.1 + 0.00051), _flat(2.1), _true())
        self.assertEqual(shifted.failed_checks, ("FID-ACC-DMAE",))
        edge = pa.judge_accelerated(_flat(2.1 + 0.0004999), _flat(2.1), _true())
        self.assertEqual(edge.status, "PASS")


def _grid(n=5):
    return [1.0 + 0.5 * i for i in range(n)]


def _logits(window_idx, k):
    """Per-window logits whose argmax is window_idx[w] (second best close behind)."""
    out = []
    for w in range(N):
        row = [0.0] * k
        row[window_idx[w]] = 1.0
        row[(window_idx[w] + 1) % k] = 0.5
        out.extend(row)
    return pa.ScoreTensor((N, k), out)


class DiscreteJudgementTests(unittest.TestCase):
    def setUp(self) -> None:
        self.grid = _grid()
        self.idx = [w % 5 for w in range(N)]
        self.pred = [self.grid[i] for i in self.idx]
        self.true = [self.grid[i] + 0.1 for i in self.idx]
        self.scores = _logits(self.idx, 5)

    def _judge(self, pred=None, ref=None, scores=None, ref_scores=None, **kw):
        return pa.judge_discrete_fp32(
            pred if pred is not None else self.pred,
            ref if ref is not None else self.pred,
            self.true,
            scores or self.scores,
            ref_scores or self.scores,
            grid_km=kw.pop("grid_km", self.grid),
            **kw,
        )

    def test_identical_passes_and_reports_zero_flips(self) -> None:
        v = self._judge()
        self.assertEqual(v.status, "PASS", v.failed_checks)
        self.assertEqual(v.extra["argmax_flip_count"], 0)
        self.assertEqual(v.metrics["max_score_abs_diff"], 0.0)
        self.assertEqual(v.extra["expected_score_shape"], [700, 5])

    def test_legacy_argmax_only_misses_wrong_grid_new_judge_fails_it(self) -> None:
        wrong_grid = [g * 2.0 for g in self.grid]
        self.assertTrue(_legacy_discrete_argmax_only(self.idx, self.idx))  # R1: argmax equal => fine
        v = self._judge(ref_grid_km=wrong_grid)
        self.assertEqual(v.status, "FAIL")
        self.assertIn("FID-DISC-GRID", v.failed_checks)

    def test_prediction_not_matching_grid_readout_fails_recon(self) -> None:
        pred = list(self.pred)
        pred[10] += 0.25  # reported distance is not grid[argmax(scores)]
        v = self._judge(pred=pred, ref=self.pred)
        self.assertIn("FID-DISC-PRED-RECON", v.failed_checks)

    def test_bin_flip_is_reported_with_jump_and_margin(self) -> None:
        idx2 = list(self.idx)
        idx2[7] = (idx2[7] + 2) % 5
        scores2 = _logits(idx2, 5)
        v = self._judge(pred=[self.grid[i] for i in idx2], scores=scores2)
        self.assertEqual(v.extra["argmax_flip_count"], 1)
        flip = v.extra["flip_windows"][0]
        self.assertEqual(flip["window"], 7)
        self.assertEqual(flip["jump_bins"], abs(idx2[7] - self.idx[7]))
        self.assertAlmostEqual(flip["jump_m"], 500.0 * flip["jump_bins"], places=6)
        self.assertAlmostEqual(flip["ref_top1_top2_margin"], 0.5)
        self.assertIn("FID-DISC-SCORE", v.failed_checks)
        self.assertEqual(v.extra["max_jump_bins"], flip["jump_bins"])

    def test_score_tolerance_1e4_inclusive_and_near_tie_flip_allowed(self) -> None:
        flat = list(self.scores.flat)
        flat[0] += 1.0e-4 * 0.99
        ok = self._judge(scores=pa.ScoreTensor((N, 5), flat))
        self.assertEqual(ok.status, "PASS")
        flat[1] += 2.0e-3
        bad = self._judge(scores=pa.ScoreTensor((N, 5), flat))
        self.assertIn("FID-DISC-SCORE", bad.failed_checks)

    def test_shape_checks_including_bartlett_49x401(self) -> None:
        small = pa.ScoreTensor((N, 4), [0.0] * (N * 4))
        v = self._judge(scores=small)
        self.assertIn("FID-DISC-SHAPE", v.failed_checks)
        # tensor length inconsistent with its own shape
        with self.assertRaises(pa.FidelityInputError):
            pa.ScoreTensor((N, 5), [0.0])
        # Bartlett-like surface: use a tiny stand-in geometry (3 depths x 4 ranges) and the real check on 49x401
        grid = [1.0, 2.0, 3.0, 4.0]
        depth_idx = [w % 3 for w in range(N)]
        rng_idx = [w % 4 for w in range(N)]
        flat = []
        for w in range(N):
            block = [0.0] * 12
            block[depth_idx[w] * 4 + rng_idx[w]] = 1.0
            flat.extend(block)
        surf = pa.ScoreTensor((N, 3, 4), flat)
        pred = [grid[r] for r in rng_idx]
        ok = pa.judge_discrete_fp32(pred, pred, [p + 0.01 for p in pred], surf, surf, grid_km=grid,
                                    surface_shape=(3, 4))
        self.assertEqual(ok.status, "PASS", ok.failed_checks)
        wrong = pa.judge_discrete_fp32(pred, pred, [p + 0.01 for p in pred], surf, surf, grid_km=grid,
                                       surface_shape=(49, 401))
        self.assertIn("FID-DISC-SHAPE", wrong.failed_checks)
        self.assertIn("FID-DISC-GRID", wrong.failed_checks)
        self.assertEqual(wrong.extra["expected_score_shape"], [700, 49, 401])
        # depth-only flip is counted although the range readout is unchanged
        flat2 = list(flat)
        block = [0.0] * 12
        block[((depth_idx[0] + 1) % 3) * 4 + rng_idx[0]] = 1.0
        flat2[0:12] = block
        depth_flip = pa.judge_discrete_fp32(pred, pred, [p + 0.01 for p in pred],
                                            pa.ScoreTensor((N, 3, 4), flat2), surf, grid_km=grid,
                                            surface_shape=(3, 4))
        self.assertEqual(depth_flip.extra["depth_flip_count"], 1)
        self.assertEqual(depth_flip.extra["max_jump_bins"], 0)

    def test_nonfinite_scores_fail(self) -> None:
        flat = list(self.scores.flat)
        flat[3] = float("inf")
        v = self._judge(scores=pa.ScoreTensor((N, 5), flat))
        self.assertIn("FID-NONFINITE", v.failed_checks)

    def test_dmae_gate_still_applies(self) -> None:
        pred = [g + 0.0001 for g in self.pred]  # 0.1 m shift of every window
        v = self._judge(pred=pred, ref=self.pred)
        self.assertIn("FID-DISC-DMAE", v.failed_checks)

    def test_from_array_and_nested(self) -> None:
        class Arr:
            shape = (2, 3)

            def reshape(self, _):
                return self

            def tolist(self):
                return [1, 2, 3, 4, 5, 6]

        self.assertEqual(pa.ScoreTensor.from_array(Arr()).shape, (2, 3))
        self.assertEqual(pa.ScoreTensor.from_nested([[1, 2], [3, 4]]).flat, [1.0, 2.0, 3.0, 4.0])


# ---------------------------------------------------------------------------
# Classification: no automatic exemption, exclusive counting
# ---------------------------------------------------------------------------
def _exception(**over):
    base = dict(
        exception_id="EXC-1", decided_date=TODAY, asset_ids=("mtcl_ft_Q1_full",), backends=("cpu_fp32",),
        reference_sha256=SHA_A, original_failure={"max_win_diff_m": 2.0}, rationale="author-reviewed",
        scope="mtcl_ft_Q1_full only", authored_by="author",
    )
    base.update(over)
    return pa.AuthorException(**base)


GOOD_PRECISION = ()


class NoAutomaticExemptionTests(unittest.TestCase):
    def test_legacy_turns_twelve_historical_failures_into_pass(self) -> None:
        for _ in range(12):
            errs, basis = _legacy_continuous_gate(["max_abs_diff_m=2.0 > 0.5"], True, "PASS")
            self.assertEqual((errs, basis), ([], "haiqin_ieee_fp32_dual_ref"))

    def test_twelve_similar_failures_stay_fail_without_exception(self) -> None:
        recs = []
        for i in range(12):
            rec = pa.classify_fidelity_record(f"asset{i}", "cpu_fp32", historical=_failing_historical(),
                                              ieee=_ieee_pass(), precision_findings=GOOD_PRECISION)
            self.assertEqual(rec.status, pa.FidelityStatus.FAIL)
            self.assertEqual(rec.gate_basis, pa.GateBasis.HISTORICAL_CSV)
            self.assertEqual(rec.original_failed_checks, ("FID-CONT-MAXWIN",))
            self.assertEqual(rec.bucket, pa.CountBucket.HISTORICAL_FAIL_SUPPLEMENTARY_PASS)
            self.assertEqual(rec.judgement.ieee.status, "PASS")  # supplementary result kept, not used
            recs.append(rec)
        counts = pa.count_buckets(recs)
        self.assertEqual(counts["status"], {"PASS": 0, "FAIL": 12, "PASS_UNDER_EXCEPTION": 0})
        self.assertEqual(counts["historical_fail_total"], 12)

    def test_explicit_exception_gives_pass_under_exception_and_keeps_failure(self) -> None:
        hist = _failing_historical()
        exc = _exception(original_failure={"max_win_diff_m": hist.metrics["max_win_diff_m"]})
        rec = pa.classify_fidelity_record("mtcl_ft_Q1_full", "cpu_fp32", historical=hist, ieee=_ieee_pass(SHA_A),
                                          precision_findings=(), author_exception=exc,
                                          exception_not_before="2000-01-01")
        self.assertEqual(rec.status, pa.FidelityStatus.PASS_UNDER_EXCEPTION)
        self.assertEqual(rec.exception_id, "EXC-1")
        self.assertEqual(rec.original_status, "FAIL")
        self.assertEqual(rec.original_failed_checks, ("FID-CONT-MAXWIN",))
        self.assertEqual(rec.judgement.historical.status, "FAIL")
        self.assertEqual(rec.bucket, pa.CountBucket.HISTORICAL_FAIL_AUTHOR_EXCEPTION)
        # other assets are untouched by the same exception
        other = pa.classify_fidelity_record("mtcl_ft_Q3_full", "cpu_fp32", historical=hist, ieee=_ieee_pass(SHA_A),
                                            precision_findings=(), author_exception=exc,
                                            exception_not_before="2000-01-01")
        self.assertEqual(other.status, pa.FidelityStatus.FAIL)
        self.assertIn("does not cover", other.notes[-1])

    def test_exception_contradicting_data_is_rejected(self) -> None:
        hist = _failing_historical()
        good = {"max_win_diff_m": hist.metrics["max_win_diff_m"]}
        cases = [
            (_exception(original_failure={"max_win_diff_m": 9.9}), SHA_A, "PA-EXC-ORIGINAL"),
            (_exception(original_failure={"nonexistent_metric": 1.0}), SHA_A, "PA-EXC-ORIGINAL"),
            (_exception(original_failure=good, reference_sha256=SHA_B), SHA_A, "PA-EXC-REFERENCE"),
        ]
        for exc, used, expect in cases:
            with self.assertRaises(pa.AuthorExceptionError) as ctx:
                pa.classify_fidelity_record("mtcl_ft_Q1_full", "cpu_fp32", historical=hist,
                                            ieee=_ieee_pass(used), precision_findings=(), author_exception=exc,
                                            exception_not_before="2000-01-01")
            self.assertEqual(ctx.exception.check_id, expect)

    def test_exception_cannot_be_back_dated_and_needs_passing_supplement(self) -> None:
        hist = _failing_historical()
        good = {"max_win_diff_m": hist.metrics["max_win_diff_m"]}
        old = _exception(original_failure=good, decided_date="2026-12-14")
        with self.assertRaises(pa.AuthorExceptionError) as ctx:
            pa.classify_fidelity_record("mtcl_ft_Q1_full", "cpu_fp32", historical=hist, ieee=_ieee_pass(),
                                        precision_findings=(), author_exception=old)
        self.assertEqual(ctx.exception.check_id, "PA-EXC-DATE")
        ieee_fail = pa.judge_continuous_fp32(_flat(2.1 + 0.001), _flat(2.1), _true(), reference="haiqin_ieee_fp32",
                                             reference_sha256=SHA_A)
        rec = pa.classify_fidelity_record("mtcl_ft_Q1_full", "cpu_fp32", historical=hist, ieee=ieee_fail,
                                          precision_findings=(), author_exception=_exception(original_failure=good),
                                          exception_not_before="2000-01-01")
        self.assertEqual(rec.status, pa.FidelityStatus.FAIL)
        self.assertEqual(rec.bucket, pa.CountBucket.HISTORICAL_FAIL_SUPPLEMENTARY_NOT_PASS)

    def test_exception_object_structure_validation(self) -> None:
        bad_cases = [
            dict(origin="script"), dict(decided_date="yesterday"), dict(decided_date="2999-01-01"),
            dict(asset_ids=()), dict(backends=("*",)), dict(backends=()), dict(reference_sha256="xyz"),
            dict(original_failure={}), dict(original_failure={"x": float("nan")}), dict(rationale=" "),
            dict(authored_by=""),
        ]
        for over in bad_cases:
            with self.assertRaises(pa.AuthorExceptionError, msg=str(over)):
                _exception(**over)
        data = {
            "exception_id": "E", "decided_date": TODAY, "asset_ids": ["a"], "backends": ["cpu_fp32"],
            "reference_sha256": SHA_A, "original_failure": {"max_win_diff_m": 1.0}, "rationale": "r",
            "scope": "s", "authored_by": "author",
        }
        self.assertEqual(pa.author_exception_from_mapping(data).asset_ids, ("a",))
        with self.assertRaises(pa.AuthorExceptionError) as ctx:
            pa.author_exception_from_mapping({**data, "auto_generated": True})
        self.assertEqual(ctx.exception.check_id, "PA-EXC-ORIGIN")
        with self.assertRaises(pa.AuthorExceptionError):
            pa.author_exception_from_mapping({**data, "surprise": 1})
        missing = dict(data)
        del missing["rationale"]
        with self.assertRaises(pa.AuthorExceptionError):
            pa.author_exception_from_mapping(missing)

    def test_precision_evidence_missing_fails_a_numerically_passing_gpu_path(self) -> None:
        passing = pa.judge_continuous_fp32(_flat(2.1), _flat(2.1), _true())
        rec = pa.classify_fidelity_record("a", "gpu_native_fp32", historical=passing)  # no evidence supplied
        self.assertEqual(rec.status, pa.FidelityStatus.FAIL)
        self.assertEqual([f.check_id for f in rec.precision_findings], ["PA-TF32-MISSING"])
        self.assertEqual(rec.original_status, "PASS")
        cpu = pa.classify_fidelity_record("a", "cpu_fp32", historical=passing)
        self.assertEqual(cpu.status, pa.FidelityStatus.PASS)
        ok = pa.classify_fidelity_record("a", "gpu_native_fp32", historical=passing,
                                         precision_findings=pa.audit_precision_record(_rec()))
        self.assertEqual(ok.status, pa.FidelityStatus.PASS)


class ExclusiveCountingTests(unittest.TestCase):
    def _population(self):
        recs = []
        passing = pa.judge_continuous_fp32(_flat(2.1), _flat(2.1), _true())
        for i in range(80):
            recs.append(pa.classify_fidelity_record(f"h{i}", "cpu_fp32", historical=passing))
        for i in range(12):
            recs.append(pa.classify_fidelity_record(f"f{i}", "cpu_fp32", historical=_failing_historical(),
                                                    ieee=_ieee_pass()))
        gpu_ok = pa.judge_accelerated(_flat(2.1), _flat(2.1), _true())
        for i in range(24):
            recs.append(pa.classify_fidelity_record(f"g{i}", "trt_accel", gpu=gpu_ok, accelerated=True,
                                                    precision_findings=()))
        return recs

    def test_legacy_count_folds_gpu_paths_into_historical(self) -> None:
        # R1 sketch: gate_basis of the 24 accelerated paths is jetson_gpu_native_fp32 and the
        # 12 failures are (wrongly) exempted to dual_ref -> 104 "historical" instead of 80.
        legacy_bases = ["historical_csv"] * 80 + ["haiqin_ieee_fp32_dual_ref"] * 12 + ["jetson_gpu_native_fp32"] * 24
        self.assertEqual(_legacy_count_historical(legacy_bases), 104)

    def test_new_counts_partition_80_12_24(self) -> None:
        counts = pa.count_buckets(self._population())
        self.assertEqual(counts["total"], 116)
        self.assertEqual(counts["gate_basis"], {"historical_csv": 92, "haiqin_ieee_fp32_dual_ref": 0,
                                                "jetson_gpu_native_fp32": 24})
        b = counts["buckets"]
        self.assertEqual(b["historical_pass"], 80)
        self.assertEqual(b["historical_fail_supplementary_pass"], 12)
        self.assertEqual(b["gpu_reference_pass"], 24)
        self.assertEqual(sum(b.values()), 116)
        self.assertEqual(counts["status"]["PASS"], 104)  # 80 + 24 only; the 12 stay FAIL

    def test_exclusivity_violations(self) -> None:
        passing = pa.judge_continuous_fp32(_flat(2.1), _flat(2.1), _true())
        gpu = pa.judge_accelerated(_flat(2.1), _flat(2.1), _true())
        with self.assertRaises(pa.ExclusivityError):
            pa.classify_fidelity_record("a", "trt_accel", historical=passing, gpu=gpu, accelerated=True,
                                        precision_findings=())
        with self.assertRaises(pa.ExclusivityError):
            pa.classify_fidelity_record("a", "cpu_fp32", historical=passing, gpu=gpu)
        with self.assertRaises(pa.FidelityInputError):
            pa.classify_fidelity_record("a", "trt_accel", accelerated=True, precision_findings=())
        with self.assertRaises(pa.FidelityInputError):
            pa.classify_fidelity_record("a", "cpu_fp32")

    def test_gate_basis_parse(self) -> None:
        self.assertEqual(pa.parse_gate_basis("jetson_gpu_native_fp32"), pa.GateBasis.JETSON_GPU_NATIVE_FP32)
        with self.assertRaises(pa.FidelityInputError) as ctx:
            pa.parse_gate_basis("haiqin_ieee_fp32")
        self.assertEqual(ctx.exception.check_id, "PA-FID-GATE-BASIS")

    def test_classification_serialises(self) -> None:
        rec = self._population()[100]
        json.dumps(rec.to_dict())


# ---------------------------------------------------------------------------
# Engine audit
# ---------------------------------------------------------------------------
def _layer(name, ltype, ins, outs, meta="", weights=None, tactic="x"):
    layer = {
        "Name": name, "LayerType": ltype,
        "Inputs": [{"Name": n, "Format/Datatype": f} for n, f in ins],
        "Outputs": [{"Name": n, "Format/Datatype": f} for n, f in outs],
        "TacticName": tactic, "Metadata": meta,
    }
    if weights:
        layer["Weights"] = {"Type": weights, "Count": 4}
        layer["Bias"] = {"Type": weights, "Count": 4}
    return layer


def _onnx(*nodes):
    return "".join(f"[ONNX Layer: {n}]" for n in nodes)


F32, F16 = "Row major linear FP32", "Channel major FP16 format where channel % 8 == 0"
PROTECTED = ("/h/Conv", "/h/Relu", "/h/Gemm", "/h/Pool", "/h/l9/Gemm")


def _mixed_layer_info():
    return {
        "Layers": [
            _layer("/b/Conv", "CaskConvolution", [("scm", F16)], [("b", F16)], _onnx("/b/Conv"), "Half"),
            _layer("/h/Conv + /h/Relu", "CaskConvolution", [("b", F32)], [("h1", F32)], _onnx("/h/Conv", "/h/Relu"),
                   "Float"),
            _layer("Reformatting CopyNode for Input Tensor 0 to {ForeignNode[/h/Pool.../Add]}", "Reformat",
                   [("h1", F32)], [("h1r", F16)]),
            _layer("__myl_A", "kgen", [("w_const", "Half"), ("h1r", "Half")], [("o", "Float")],
                   _onnx("/h/Gemm", "/h/Relu")),
            _layer("__myl_B", "kgen", [("o", "Float"), ("w2_const", "Half")], [("pred_range_km", "Float")],
                   _onnx("/h/Relu", "/h/l9/Gemm")),
        ],
        "Bindings": ["scm", "pred_range_km"],
    }


def _meta(mode="fp16_mixed", protected=PROTECTED, engine_sha=SHA_A, onnx_sha=SHA_B, **over):
    cmd = ["/usr/src/tensorrt/bin/trtexec", "--onnx=/o.onnx", "--saveEngine=/e.engine", "--noTF32", "--skipInference"]
    if mode in ("fp16", "fp16_mixed"):
        cmd.append("--fp16")
    if mode == "fp16_mixed":
        cmd += ["--precisionConstraints=obey", "--layerPrecisions=" + ",".join(f"{n}:fp32" for n in protected)]
    meta = {
        "mode": mode, "command": cmd, "exit_code": 0, "onnx_path": "/o.onnx", "onnx_sha256": onnx_sha,
        "engine_path": "/e.engine", "engine_sha256": engine_sha, "engine_size_bytes": 1234,
        "status": "BUILT", "no_tf32": True,
        "protected_fp32_layers": list(protected) if mode == "fp16_mixed" else [],
        "layer_summary": {"total_layers": 5},
    }
    meta.update(over)
    return meta


def _log(meta, mode="fp16_mixed", protected=PROTECTED, version="v100300"):
    cmd = " ".join(meta["command"])
    prec = {"fp32": "FP32", "fp16": "FP32+FP16", "fp16_mixed": "FP32+FP16 (obey precision constraints)"}[mode]
    lines = [f"&&&& RUNNING TensorRT.trtexec [TensorRT {version}] # {cmd}",
             f"[12/13/2026-08:11:15] [I] Precision: {prec}"]
    if mode == "fp16_mixed":
        lines.append("[12/13/2026-08:11:15] [I] LayerPrecisions: " + ",".join(f"{n}:fp32" for n in protected))
        lines += [f"[12/13/2026-08:11:18] [I] Set layer {n} to precision fp32" for n in protected]
    lines += ["[12/13/2026-08:11:26] [I] Engine built in 8.1 sec.", f"&&&& PASSED TensorRT.trtexec [TensorRT {version}] # {cmd}"]
    return "\n".join(lines)


def _expected(mode="fp16_mixed", protected=PROTECTED, **over):
    base = dict(config_id="c", mode=mode, engine_sha256=SHA_A, onnx_sha256=SHA_B, protected_nodes=protected,
                engine_actual_sha256=SHA_A, engine_actual_size=1234, trt_version="v100300")
    base.update(over)
    return pa.ExpectedEngineBuild(**base)


def _fp32_layer_info():
    return {"Layers": [_layer("/m/Conv", "CaskConvolution", [("scm", F32)], [("pred_range_km", F32)],
                              _onnx("/m/Conv"), "Float")], "Bindings": ["scm", "pred_range_km"]}


def _audit(mode="fp16_mixed", *, meta=None, log=None, exp=None, layers=None, protected=None):
    prot = PROTECTED if mode == "fp16_mixed" else ()
    if protected is not None:
        prot = protected
    meta = meta if meta is not None else _meta(mode, prot)
    if mode != "fp16_mixed":
        meta["layer_summary"] = {"total_layers": 1}
    log = log if log is not None else _log(meta, mode, prot)
    exp = exp if exp is not None else _expected(mode, prot)
    if layers is None:
        layers = _mixed_layer_info() if mode == "fp16_mixed" else _fp32_layer_info()
    return pa.audit_engine_build(meta, log, exp, layer_info=layers)


class EngineAuditSyntheticTests(unittest.TestCase):
    def test_clean_fp32_build_passes_with_report_columns(self) -> None:
        res = _audit("fp32")
        self.assertEqual(res.status, "PASS", res.failed_check_ids)
        for col in ("requested_precision", "input_output_formats", "verifiable_weight_formats", "fusion",
                    "unknown_internal_accumulation", "claims"):
            self.assertIn(col, res.report)
        self.assertEqual(res.report["unknown_internal_accumulation"]["status"], "UNKNOWN_NOT_EXPOSED")
        self.assertFalse(res.report["claims"]["pure_half_graph_claim_allowed"])
        self.assertEqual(res.report["input_output_formats"]["scm"], ["FP32"])
        json.dumps(res.to_dict())

    def test_mixed_build_passes_audit_but_limits_state_protection_not_realised(self) -> None:
        res = _audit("fp16_mixed")
        self.assertEqual(res.status, "PASS", res.failed_check_ids)
        verdicts = {m["node"]: m["verdict"] for m in res.report["protected_node_mapping"]}
        self.assertEqual(verdicts["/h/Conv"], "VERIFIED_FP32")
        self.assertEqual(verdicts["/h/Gemm"], "CONTRADICTED_FP16")
        self.assertEqual(verdicts["/h/l9/Gemm"], "CONTRADICTED_FP16")
        self.assertEqual(verdicts["/h/Relu"], "UNVERIFIED_OPAQUE")  # one Cask host verified, two opaque hosts
        self.assertEqual(verdicts["/h/Pool"], "NOT_FOUND")
        pool = next(m for m in res.report["protected_node_mapping"] if m["node"] == "/h/Pool")
        self.assertTrue(pool["reformat_to_fp16"])
        self.assertIn("EB-PROTECTED-CONTRADICTED", res.limit_check_ids)
        self.assertIn("EB-PROTECTED-NOT-FOUND", res.limit_check_ids)
        self.assertFalse(res.report["claims"]["protection_fully_verified"])
        self.assertFalse(pa.precision_claim_allowed(res.report, "protected nodes run in FP32"))
        for claim in ("pure_half graph", "all layers FP16", "全图纯半精度", "pure-fp16"):
            self.assertFalse(pa.precision_claim_allowed(res.report, claim))

    def test_each_defect_is_caught_at_its_check(self) -> None:
        def ids(**kw):
            return _audit(**kw).failed_check_ids

        meta = _meta("fp32")
        meta["command"] = [t for t in meta["command"] if t != "--noTF32"]
        self.assertIn("EB-CMD-MISSING-FLAG", ids(mode="fp32", meta=meta, log=_log(meta, "fp32")))
        self.assertIn("EB-META-NOTF32", ids(mode="fp32", meta=meta, log=_log(meta, "fp32")))

        meta = _meta("fp32")
        meta["command"].append("--fp16")
        self.assertIn("EB-CMD-FORBIDDEN-FLAG", ids(mode="fp32", meta=meta, log=_log(meta, "fp32")))

        meta = _meta("fp32", engine_sha=SHA_B)
        self.assertIn("EB-ENGINE-MISBOUND", ids(mode="fp32", meta=meta, log=_log(meta, "fp32")))
        meta = _meta("fp32", onnx_sha=SHA_A)
        self.assertIn("EB-ONNX-MISBOUND", ids(mode="fp32", meta=meta, log=_log(meta, "fp32")))

        self.assertIn("EB-ENGINE-BYTES-MISSING", ids(mode="fp32", exp=_expected("fp32", engine_actual_sha256=None)))
        self.assertIn("EB-ENGINE-BYTES-MISMATCH", ids(mode="fp32", exp=_expected("fp32", engine_actual_sha256=SHA_B)))
        self.assertIn("EB-ENGINE-BYTES-MISMATCH", ids(mode="fp32", exp=_expected("fp32", engine_actual_size=99)))

        meta = _meta("fp32")
        self.assertIn("EB-LOG-MISSING", ids(mode="fp32", meta=meta, log=" "))
        self.assertIn("EB-LOG-CMD-MISMATCH", ids(mode="fp32", meta=meta, log=_log(meta, "fp32").replace("--noTF32", "")))
        self.assertIn("EB-LOG-NOT-PASSED", ids(mode="fp32", meta=meta, log=_log(meta, "fp32").replace("PASSED", "FAILED")))
        self.assertIn("EB-LOG-VERSION", ids(mode="fp32", meta=meta, log=_log(meta, "fp32", version="v100000")))
        self.assertIn("EB-LOG-TF32", ids(mode="fp32", meta=meta, log=_log(meta, "fp32").replace("Precision: FP32", "Precision: FP32+TF32")))
        self.assertIn("EB-LOG-PRECISION-LINE", ids(mode="fp32", meta=meta, log=_log(meta, "fp16")))

        self.assertIn("EB-LAYERINFO-MISSING",
                      pa.audit_engine_build(meta, _log(meta, "fp32"), _expected("fp32")).failed_check_ids)
        self.assertIn("EB-LAYERINFO-MALFORMED", ids(mode="fp32", layers={"Layers": []}))
        meta2 = _meta("fp32")
        meta2["layer_summary"] = {"total_layers": 99}
        res = pa.audit_engine_build(meta2, _log(meta2, "fp32"), _expected("fp32"), layer_info=_fp32_layer_info())
        self.assertIn("EB-LAYERINFO-COUNT", res.failed_check_ids)

        meta3 = _meta("fp32")
        del meta3["engine_sha256"]
        self.assertIn("EB-META-FIELDS", ids(mode="fp32", meta=meta3, log=_log(meta3, "fp32")))
        meta4 = _meta("fp32", exit_code=1)
        self.assertIn("EB-EXIT-STATUS", ids(mode="fp32", meta=meta4, log=_log(meta4, "fp32")))
        self.assertIn("EB-EXPECTED-INCOMPLETE", ids(mode="fp32", exp=_expected("fp32", engine_sha256=None)))

    def test_protected_request_mismatch_checks(self) -> None:
        meta = _meta("fp16_mixed")
        meta["command"][-1] = "--layerPrecisions=/h/Conv:fp32"  # dropped 4 of 5
        res = _audit("fp16_mixed", meta=meta, log=_log(meta, "fp16_mixed"))
        self.assertIn("EB-CMD-PROTECTED", res.failed_check_ids)
        meta = _meta("fp16_mixed")
        log = _log(meta, "fp16_mixed").replace("Set layer /h/Gemm to precision fp32", "")
        self.assertIn("EB-LOG-LAYERPREC", _audit("fp16_mixed", meta=meta, log=log).failed_check_ids)
        meta = _meta("fp16_mixed", protected_fp32_layers=["/h/Conv"])
        self.assertIn("EB-CMD-PROTECTED", _audit("fp16_mixed", meta=meta, log=_log(meta)).failed_check_ids)

    def test_fp16_visible_in_fp32_engine_and_tf32_tactic_fail(self) -> None:
        layers = _fp32_layer_info()
        layers["Layers"][0]["Outputs"][0]["Format/Datatype"] = F16
        self.assertIn("EB-LAYER-FP16-IN-FP32", _audit("fp32", layers=layers).failed_check_ids)
        layers = _fp32_layer_info()
        layers["Layers"][0]["TacticName"] = "sm80_xmma_fprop_tf32f32_tf32f32_f32"
        self.assertIn("EB-LAYER-TF32-TACTIC", _audit("fp32", layers=layers).failed_check_ids)

    def test_layer_tiers_and_format_normalisation(self) -> None:
        self.assertEqual(pa.normalise_tensor_format("Row major linear FP32"), "FP32")
        self.assertEqual(pa.normalise_tensor_format("Half"), "FP16")
        self.assertEqual(pa.normalise_tensor_format("Float"), "FP32")
        self.assertEqual(pa.normalise_tensor_format("Int32"), "INT_OR_BOOL")
        self.assertEqual(pa.normalise_tensor_format(None), "UNKNOWN")
        self.assertEqual(pa.classify_layer(_layer("a", "kgen", [], [])), "OPAQUE_MYELIN")
        self.assertEqual(pa.classify_layer(_layer("a", "Shuffle", [("i", "Int32")], [("o", "Int32")])), "NO_FLOAT_TENSORS")
        self.assertEqual(pa.classify_layer(_layer("a", "Cask", [("i", F32)], [("o", F16)])), "IO_MIXED")
        # FP16 I/O never proves FP16 compute: it is reported as a tier, not as a precision claim
        self.assertEqual(pa.classify_layer(_layer("a", "Cask", [("i", F16)], [("o", F16)], weights="Half")), "IO_FP16")

    def test_expected_from_mapping(self) -> None:
        exp = pa.ExpectedEngineBuild.from_mapping({"config_id": "c", "mode": "fp32", "engine_sha256": SHA_A,
                                                   "onnx_sha256": SHA_B, "engine_actual_sha256": SHA_A,
                                                   "engine_actual_size": 1234})
        meta = _meta("fp32")
        meta["layer_summary"] = {"total_layers": 1}
        res = pa.audit_engine_build(meta, _log(meta, "fp32"), exp, layer_info=_fp32_layer_info())
        self.assertEqual(res.status, "PASS", res.failed_check_ids)

    def test_engine_file_is_hashed_when_no_precomputed_digest(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            engine = Path(td) / "e.engine"
            engine.write_bytes(b"x" * 1234)
            sha = hashlib.sha256(b"x" * 1234).hexdigest()
            meta = _meta("fp32", engine_sha=sha)
            meta["layer_summary"] = {"total_layers": 1}
            exp = pa.ExpectedEngineBuild(config_id="c", mode="fp32", engine_sha256=sha, onnx_sha256=SHA_B,
                                         engine_file=str(engine))
            res = pa.audit_engine_build(meta, _log(meta, "fp32"), exp, layer_info=_fp32_layer_info())
            self.assertEqual(res.status, "PASS", res.failed_check_ids)
            engine.write_bytes(b"y" * 1234)
            res = pa.audit_engine_build(meta, _log(meta, "fp32"), exp, layer_info=_fp32_layer_info())
            self.assertIn("EB-ENGINE-BYTES-MISMATCH", res.failed_check_ids)


@unittest.skipUnless(R1_BUILDS.is_dir(), "round-1 raw trt_builds not present (read-only real-data check)")
class EngineAuditRealRoundOneTests(unittest.TestCase):
    """Read-only parse of two real round-1 builds (files are never modified)."""

    def _load(self, name):
        d = R1_BUILDS / name
        meta = json.loads((d / "build_meta.json").read_text(encoding="utf-8"))
        return meta, (d / "build.log").read_text(encoding="utf-8"), json.loads((d / "layer_info.json").read_text(encoding="utf-8"))

    def _expected(self, meta, mode, protected=()):
        return pa.ExpectedEngineBuild(config_id=meta["onnx_path"].rsplit("/", 1)[-1][:-5], mode=mode,
                                      engine_sha256=meta["engine_sha256"], onnx_sha256=meta["onnx_sha256"],
                                      protected_nodes=tuple(protected), engine_actual_sha256=meta["engine_sha256"],
                                      engine_actual_size=meta["engine_size_bytes"], trt_version="v100300")

    def test_real_fp32_build_passes(self) -> None:
        meta, log, layers = self._load("aca_Q1_sparse__fp32")
        res = pa.audit_engine_build(meta, log, self._expected(meta, "fp32"), layer_info=layers)
        self.assertEqual(res.status, "PASS", [f.message for f in res.findings])
        self.assertEqual(res.report["fusion"]["total_layers"], meta["layer_summary"]["total_layers"])
        self.assertFalse(res.report["claims"]["pure_half_graph_claim_allowed"])

    def test_real_mtcl_mixed_build_maps_nine_protected_requests(self) -> None:
        meta, log, layers = self._load("mtcl_ft_Q1_full__fp16_mixed_l1")
        protected = meta["protected_fp32_layers"]
        res = pa.audit_engine_build(meta, log, self._expected(meta, "fp16_mixed", protected), layer_info=layers)
        self.assertEqual(res.status, "PASS", [f.message for f in res.findings])
        mapping = {m["node"]: m["verdict"] for m in res.report["protected_node_mapping"]}
        self.assertEqual(len(mapping), 9)
        for node in protected[:4]:  # layers.0..3: the two Cask conv+relu blocks run with Float weights
            self.assertEqual(mapping[node], "VERIFIED_FP32", node)
        self.assertEqual(mapping["/head_s/layers/layers.6/Gemm"], "CONTRADICTED_FP16")
        self.assertEqual(mapping["/head_s/layers/layers.9/Gemm"], "CONTRADICTED_FP16")
        self.assertEqual(mapping["/head_s/layers/layers.4/GlobalAveragePool"], "NOT_FOUND")
        self.assertEqual(mapping["/head_s/layers/layers.5/Flatten"], "NOT_FOUND")
        flatten = next(m for m in res.report["protected_node_mapping"] if m["node"].endswith("Flatten"))
        self.assertTrue(flatten["reformat_to_fp16"])
        self.assertEqual(mapping["/head_s/layers/layers.7/Relu"], "UNVERIFIED_OPAQUE")
        self.assertFalse(res.report["claims"]["protection_fully_verified"])
        self.assertIn("EB-PROTECTED-CONTRADICTED", res.limit_check_ids)

    def test_real_build_with_tampered_command_fails(self) -> None:
        meta, log, layers = self._load("aca_Q1_sparse__fp32")
        tampered = copy.deepcopy(meta)
        tampered["command"] = [t for t in tampered["command"] if t != "--noTF32"]
        res = pa.audit_engine_build(tampered, log, self._expected(meta, "fp32"), layer_info=layers)
        for check in ("EB-CMD-MISSING-FLAG", "EB-META-NOTF32", "EB-LOG-CMD-MISMATCH"):
            self.assertIn(check, res.failed_check_ids)


# ---------------------------------------------------------------------------
# Distance grid tracing
# ---------------------------------------------------------------------------
GOOD_SRC = {"origin": "grid_json", "locator": "supplementary/discrete_refs/x_grid.json", "sha256": SHA_A}


def _trace(**over):
    kw = dict(grid_values=[1.0 + 0.005 * i for i in range(401)], unit="km", source=GOOD_SRC,
              axis_order=("window", "depth_m", "range_km"), scores_shape=(700, 49, 401),
              depth_values_m=[1.0 * i + 5 for i in range(49)], expected_surface_shape=(49, 401))
    kw.update(over)
    return pa.trace_distance_grid(kw.pop("grid_values"), **kw)


class GridTraceTests(unittest.TestCase):
    def test_bartlett_surface_passes(self) -> None:
        t = _trace()
        self.assertEqual(t.status, "PASS", t.failed_check_ids)
        self.assertEqual(t.n_points, 401)
        self.assertTrue(t.uniform)

    def test_class_logits_pass(self) -> None:
        t = pa.trace_distance_grid([1.0, 2.0, 3.0], unit="km", source=GOOD_SRC, axis_order=("window", "class"),
                                   scores_shape=(700, 3))
        self.assertEqual(t.status, "PASS", t.failed_check_ids)

    def test_each_defect(self) -> None:
        cases = {
            "GR-SOURCE": _trace(source={"origin": "memory"}),
            "GR-UNIT": _trace(unit="miles"),
            "GR-MONOTONIC": _trace(grid_values=[1.0, 3.0, 2.0] + [4.0 + i for i in range(398)]),
            "GR-AXIS-ORDER": _trace(axis_order=("window", "range_km", "depth_m")),
            "GR-SHAPE": _trace(scores_shape=(700, 401, 49)),
            "GR-DEPTH": _trace(depth_values_m=None),
            "GR-VALUES": _trace(grid_values=[1.0, float("nan")] + [2.0] * 399),
        }
        for check, trace in cases.items():
            self.assertIn(check, trace.failed_check_ids, check)

    def test_unit_conversion_happens_once_and_implausible_km_rejected(self) -> None:
        metres = _trace(grid_values=[1000.0 + 5.0 * i for i in range(401)], unit="m")
        self.assertEqual(metres.status, "PASS", metres.failed_check_ids)
        self.assertAlmostEqual(metres.grid_km[0], 1.0)
        mislabelled = _trace(grid_values=[1000.0 + 5.0 * i for i in range(401)], unit="km")
        self.assertIn("GR-UNIT", mislabelled.failed_check_ids)

    def test_window_axis_and_missing_shape(self) -> None:
        self.assertIn("GR-SHAPE", _trace(scores_shape=(699, 49, 401)).failed_check_ids)
        self.assertIn("GR-SHAPE", _trace(scores_shape=None, axis_order=None).failed_check_ids)
        self.assertIn("GR-AXIS-ORDER", _trace(axis_order=None).failed_check_ids)
        self.assertIn("GR-SHAPE", _trace(scores_shape=(700, 49, 400)).failed_check_ids)
        self.assertIn("GR-DEPTH", _trace(depth_values_m=[5.0] * 49).failed_check_ids)


# ---------------------------------------------------------------------------
# S2-01 expansion: unified AuthorException, trtexec parser, Bartlett readout,
# pack_haiqin_bundle & export_wrappers precision contracts
# ---------------------------------------------------------------------------
class UnifiedAuthorExceptionTests(unittest.TestCase):
    def test_edge_plan_aliases_and_canonical_to_dict_roundtrip(self) -> None:
        alias_payload = {
            "exception_id": "EXC-ALIAS-1",
            "date": TODAY,
            "asset": "mtcl_ft_Q1_full",
            "backends": ["cpu_fp32"],
            "reference_sha256": SHA_A,
            "original_failure_value": {"max_win_diff_m": 2.0},
            "reason": "author reviewed historical TF32 gap",
            "scope": "mtcl_ft_Q1_full/cpu_fp32 only",
            "approved_by": "author_name",
            "origin": "author",
        }
        exc = pa.author_exception_from_mapping(alias_payload)
        self.assertEqual(exc.decided_date, TODAY)
        self.assertEqual(exc.asset_ids, ("mtcl_ft_Q1_full",))
        self.assertEqual(exc.backends, ("cpu_fp32",))
        self.assertEqual(exc.rationale, "author reviewed historical TF32 gap")
        self.assertEqual(exc.authored_by, "author_name")
        self.assertEqual(exc.origin, "author_manual")
        canonical = exc.to_dict()
        self.assertEqual(
            set(canonical.keys()),
            {
                "exception_id",
                "decided_date",
                "asset_ids",
                "backends",
                "reference_sha256",
                "original_failure",
                "rationale",
                "scope",
                "authored_by",
                "origin",
            },
        )
        self.assertEqual(canonical["origin"], "author_manual")
        self.assertEqual(canonical["asset_ids"], ["mtcl_ft_Q1_full"])
        self.assertEqual(pa.author_exception_from_mapping(canonical), exc)

    def test_string_original_failure_applies_and_validates_metric(self) -> None:
        hist = _failing_historical(max_win=2.0)
        measured = hist.metrics["max_win_diff_m"]
        exc = pa.author_exception_from_mapping(
            {
                "exception_id": "EXC-STR-1",
                "date": TODAY,
                "asset": ["mtcl_ft_Q1_full"],
                "backends": ["cpu_fp32"],
                "reference_sha256": SHA_A,
                "original_failure_value": f"max_win_diff_m={measured:.9f}",
                "reason": "verified manually",
                "scope": "single asset",
                "approved_by": "lead_author",
                "origin": "author",
            }
        )
        rec = pa.classify_fidelity_record(
            "mtcl_ft_Q1_full",
            "cpu_fp32",
            historical=hist,
            ieee=_ieee_pass(SHA_A),
            precision_findings=(),
            author_exception=exc,
            exception_not_before="2000-01-01",
        )
        self.assertEqual(rec.status, pa.FidelityStatus.PASS_UNDER_EXCEPTION)
        # Unparseable string fails cleanly with PA-EXC-ORIGINAL
        bad_str_exc = _exception(original_failure="some prose without numbers")
        with self.assertRaises(pa.AuthorExceptionError) as ctx:
            pa.classify_fidelity_record(
                "mtcl_ft_Q1_full",
                "cpu_fp32",
                historical=hist,
                ieee=_ieee_pass(SHA_A),
                precision_findings=(),
                author_exception=bad_str_exc,
                exception_not_before="2000-01-01",
            )
        self.assertEqual(ctx.exception.check_id, "PA-EXC-ORIGINAL")

    def test_rejects_automated_origins_blank_fields_and_bad_sha(self) -> None:
        base = {
            "exception_id": "EXC-2",
            "decided_date": TODAY,
            "asset_ids": ["a"],
            "backends": ["cpu_fp32"],
            "reference_sha256": SHA_A,
            "original_failure": {"max_win_diff_m": 1.0},
            "rationale": "r",
            "scope": "s",
            "authored_by": "alice",
            "origin": "author_manual",
        }
        for bad_origin in ("auto", "script", "agent", "bundle_manifest", "bot", "pipeline", "", None):
            with self.assertRaises(pa.AuthorExceptionError, msg=f"origin={bad_origin!r}") as ctx:
                pa.author_exception_from_mapping({**base, "origin": bad_origin})
            self.assertEqual(ctx.exception.check_id, "PA-EXC-ORIGIN")
        for bad_author in ("auto", "script", "agent", "bundle_manifest", "bot"):
            with self.assertRaises(pa.AuthorExceptionError, msg=f"authored_by={bad_author!r}") as ctx:
                pa.author_exception_from_mapping({**base, "authored_by": bad_author})
            self.assertEqual(ctx.exception.check_id, "PA-EXC-ORIGIN")
        with self.assertRaises(pa.AuthorExceptionError) as ctx:
            pa.author_exception_from_mapping({**base, "generated_by": "pipeline"})
        self.assertEqual(ctx.exception.check_id, "PA-EXC-ORIGIN")
        for bad_sha in ("A" * 64, "a" * 63, "a" * 65, "z" * 64, ""):
            with self.assertRaises(pa.AuthorExceptionError, msg=f"sha={bad_sha!r}") as ctx:
                pa.author_exception_from_mapping({**base, "reference_sha256": bad_sha})
            self.assertEqual(ctx.exception.check_id, "PA-EXC-REFERENCE")
        # Non-YYYY-MM-DD compact date rejected
        with self.assertRaises(pa.AuthorExceptionError) as ctx:
            pa.author_exception_from_mapping({**base, "decided_date": "20261215"})
        self.assertEqual(ctx.exception.check_id, "PA-EXC-DATE")
        # Blank fields, wildcards, bare strings for list fields, and conflicting aliases rejected
        for bad_override in (
            {"exception_id": "   "},
            {"scope": "\t"},
            {"asset_ids": [" "]},
            {"asset_ids": ["*"]},
            {"asset_ids": "bare_string"},
            {"backends": "cpu_fp32"},
            {"backends": [" "]},
            {"original_failure": "   "},
            {"decided_date": TODAY, "date": "2025-01-01"},
            {"asset_ids": ["a"], "asset": "b"},
        ):
            with self.assertRaises(pa.AuthorExceptionError, msg=str(bad_override)):
                pa.author_exception_from_mapping({**base, **bad_override})


class TrtexecFlagParserTests(unittest.TestCase):
    def test_space_separated_flags_pass_audit(self) -> None:
        cmd = [
            "/usr/src/tensorrt/bin/trtexec",
            "--onnx", "/o.onnx",
            "--saveEngine", "/e.engine",
            "--noTF32",
            "--skipInference",
            "--fp16",
            "--precisionConstraints", "obey",
            "--layerPrecisions", ",".join(f"{n}:fp32" for n in PROTECTED),
        ]
        meta = _meta("fp16_mixed", command=cmd)
        res = _audit("fp16_mixed", meta=meta, log=_log(meta, "fp16_mixed"))
        self.assertEqual(res.status, "PASS", res.failed_check_ids)
        self.assertIn("--precisionConstraints=obey", res.report["requested_precision"]["flags"])

    def test_duplicate_and_conflicting_flags_rejected(self) -> None:
        # Duplicate --precisionConstraints with conflicting value
        meta = _meta("fp16_mixed")
        meta["command"] = list(meta["command"]) + ["--precisionConstraints", "none"]
        res = _audit("fp16_mixed", meta=meta, log=_log(meta, "fp16_mixed"))
        self.assertIn("EB-CMD-DUPLICATE-FLAG", res.failed_check_ids)
        self.assertIn("EB-CMD-CONFLICTING-FLAG", res.failed_check_ids)

        # --precisionConstraints=prefer in fp16_mixed is rejected
        meta2 = _meta("fp16_mixed")
        meta2["command"] = [t.replace("=obey", "=prefer") for t in meta2["command"]]
        res2 = _audit("fp16_mixed", meta=meta2, log=_log(meta2, "fp16_mixed"))
        self.assertIn("EB-CMD-CONFLICTING-FLAG", res2.failed_check_ids)

        # Duplicate --fp16 flag
        meta3 = _meta("fp16")
        meta3["command"] = list(meta3["command"]) + ["--fp16"]
        res3 = _audit("fp16", meta=meta3, log=_log(meta3, "fp16"))
        self.assertIn("EB-CMD-DUPLICATE-FLAG", res3.failed_check_ids)

        # Conflicting --noTF32 and --tf32
        meta4 = _meta("fp32")
        meta4["command"] = list(meta4["command"]) + ["--tf32"]
        res4 = _audit("fp32", meta=meta4, log=_log(meta4, "fp32"))
        self.assertIn("EB-CMD-FORBIDDEN-FLAG", res4.failed_check_ids)
        self.assertIn("EB-CMD-CONFLICTING-FLAG", res4.failed_check_ids)

        # Boolean flag given unexpected =false value
        meta5 = _meta("fp32")
        meta5["command"] = [t if t != "--noTF32" else "--noTF32=false" for t in meta5["command"]]
        res5 = _audit("fp32", meta=meta5, log=_log(meta5, "fp32"))
        self.assertIn("EB-CMD-CONFLICTING-FLAG", res5.failed_check_ids)

        # Missing value for space-separated --onnx
        meta6 = _meta("fp32")
        meta6["command"] = [
            "/usr/src/tensorrt/bin/trtexec", "--onnx", "--saveEngine", "/e.engine", "--noTF32", "--skipInference"
        ]
        res6 = _audit("fp32", meta=meta6, log=_log(meta6, "fp32"))
        self.assertIn("EB-CMD-CONFLICTING-FLAG", res6.failed_check_ids)
        self.assertIn("EB-CMD-BINDING", res6.failed_check_ids)

        # fp16_mixed with empty protected_nodes rejected
        meta7 = _meta("fp16_mixed", protected=())
        meta7["command"] = [t for t in meta7["command"] if not t.startswith("--layerPrecisions")] + ["--layerPrecisions="]
        res7 = _audit("fp16_mixed", meta=meta7, log=_log(meta7, "fp16_mixed", protected=()),
                      exp=_expected("fp16_mixed", protected=()), protected=())
        self.assertIn("EB-CMD-PROTECTED", res7.failed_check_ids)


class BartlettReadoutReconstructionTests(unittest.TestCase):
    def test_bartlett_49x401_flattened_argmax_and_jump_metrics(self) -> None:
        n_depth, n_range = pa.BARTLETT_SURFACE_SHAPE  # (49, 401)
        grid = [1.0 + 0.005 * i for i in range(n_range)]
        cell = n_depth * n_range
        # Window 0: (depth=12, range=100); Window 1: (depth=35, range=250)
        flat_ref = [0.0] * (2 * cell)
        flat_ref[12 * n_range + 100] = 0.90
        flat_ref[12 * n_range + 101] = 0.70  # margin 0.20
        flat_ref[cell + 35 * n_range + 250] = 0.85
        flat_ref[cell + 35 * n_range + 249] = 0.80  # margin 0.05
        surf_ref = pa.ScoreTensor((2, n_depth, n_range), flat_ref)
        recon = pa.reconstruct_discrete_readout(surf_ref, grid, surface_shape=pa.BARTLETT_SURFACE_SHAPE)
        self.assertEqual(recon["depth_idx"], [12, 35])
        self.assertEqual(recon["range_idx"], [100, 250])
        self.assertEqual(recon["flat_argmax"], [12 * n_range + 100, 35 * n_range + 250])
        self.assertAlmostEqual(recon["pred_km"][0], grid[100])
        self.assertAlmostEqual(recon["pred_km"][1], grid[250])
        self.assertAlmostEqual(recon["top1_top2_margin"][0], 0.20)
        self.assertAlmostEqual(recon["top1_top2_margin"][1], 0.05)

        # Flip window 1 by +3 range bins and +2 depth bins
        flat_pred = list(flat_ref)
        flat_pred[cell + 37 * n_range + 253] = 0.95
        surf_pred = pa.ScoreTensor((2, n_depth, n_range), flat_pred)
        pred_km = [grid[100], grid[253]]
        ref_km = [grid[100], grid[250]]
        true_km = [grid[100], grid[250]]
        verdict = pa.judge_discrete_fp32(
            pred_km,
            ref_km,
            true_km,
            surf_pred,
            surf_ref,
            grid_km=grid,
            surface_shape=pa.BARTLETT_SURFACE_SHAPE,
            expected_windows=2,
        )
        self.assertEqual(verdict.extra["argmax_flip_count"], 1)
        self.assertEqual(verdict.extra["range_flip_count"], 1)
        self.assertEqual(verdict.extra["depth_flip_count"], 1)
        self.assertEqual(verdict.extra["max_jump_bins"], 3)
        self.assertAlmostEqual(verdict.extra["max_jump_m"], 15.0, places=6)
        flip = verdict.extra["flip_windows"][0]
        self.assertEqual((flip["pred_depth_idx"], flip["ref_depth_idx"]), (37, 35))
        self.assertEqual((flip["pred_range_idx"], flip["ref_range_idx"]), (253, 250))
        self.assertAlmostEqual(flip["ref_top1_top2_margin"], 0.05, places=6)

    def test_nan_grid_fails_grid_check(self) -> None:
        grid = [1.0, float("nan"), 3.0]
        scores = pa.ScoreTensor((2, 3), [1.0, 0.0, 0.0, 0.0, 0.0, 1.0])
        v = pa.judge_discrete_fp32([1.0, 3.0], [1.0, 3.0], [1.0, 3.0], scores, scores, grid_km=grid, expected_windows=2)
        self.assertIn("FID-DISC-GRID", v.failed_checks)
        self.assertIn("FID-NONFINITE", v.failed_checks)


class PackHaiqinBundlePrecisionTests(unittest.TestCase):
    def test_capture_precision_record_defaults_to_bundle_pack_not_run(self) -> None:
        ft = _fake_torch(new_api=True, strict_mix=True, with_rnn=True)
        pa.apply_tf32_setting(ft, enabled=False)
        rec = phb._capture_precision_record(ft, "haiqin_discrete_reference_export")
        self.assertEqual(rec.kind, "bundle_pack")
        self.assertNotEqual(rec.kind, "run")
        rec_custom = phb._capture_precision_record(ft, "role", kind="verification", r2_id="r2-001")
        self.assertEqual(rec_custom.kind, "verification")
        self.assertEqual(rec_custom.r2_id, "r2-001")

    def test_tf32_repro_api_fields_never_hardcode_legacy_when_fp32_precision(self) -> None:
        ft_new = _fake_torch(new_api=True, strict_mix=True, with_rnn=True)
        pa.apply_tf32_setting(ft_new, matmul=False, cudnn=True)
        rec_new = phb._capture_precision_record(ft_new, "repro").to_dict()
        fields_new = phb._tf32_repro_api_fields(rec_new)
        self.assertEqual(fields_new["precision_api"], pa.API_NEW)
        self.assertNotIn("cudnn_allow_tf32", fields_new)
        self.assertNotIn("matmul_allow_tf32", fields_new)
        self.assertEqual(fields_new["matmul_fp32_precision"], "ieee")
        self.assertEqual(fields_new["cudnn_fp32_precision"], "tf32")
        self.assertEqual(fields_new["cudnn_conv_fp32_precision"], "tf32")
        self.assertEqual(fields_new["cudnn_rnn_fp32_precision"], "tf32")

        ft_leg = _fake_torch(new_api=False)
        pa.apply_tf32_setting(ft_leg, matmul=True, cudnn=False)
        rec_leg = phb._capture_precision_record(ft_leg, "repro").to_dict()
        fields_leg = phb._tf32_repro_api_fields(rec_leg)
        self.assertEqual(fields_leg["precision_api"], pa.API_LEGACY)
        self.assertTrue(fields_leg["matmul_allow_tf32"])
        self.assertFalse(fields_leg["cudnn_allow_tf32"])

    def test_static_contracts_on_pack_bundle_and_export_wrappers(self) -> None:
        pack_src = (REPO / "scripts/remote_workflow/edge_benchmark/pack_haiqin_bundle.py").read_text(encoding="utf-8")
        self.assertIn('"precision_record": precision_record', pack_src)
        self.assertIn("functional_sequence=DEFAULT_Q3_FUNCTIONAL_SEQUENCE", pack_src)
        self.assertNotIn('kind="run"', pack_src)

        ew_src = (REPO / "scripts/remote_workflow/edge_benchmark/export_wrappers.py").read_text(encoding="utf-8")
        tree = ast.parse(ew_src)
        funcs = {node.name: node for node in ast.walk(tree) if isinstance(node, ast.FunctionDef)}
        self.assertIn("disable_tf32_ieee", funcs)
        self.assertIn("build_trt_engine", funcs)
        self.assertIn("inspect_trt_layer_info", funcs)
        # inspect_trt_layer_info must never emit "pure_fp16" or "Pure FP16"
        inspect_src = ast.get_source_segment(ew_src, funcs["inspect_trt_layer_info"]) or ""
        self.assertNotIn("pure_fp16", inspect_src.lower())
        self.assertNotIn("pure fp16", inspect_src.lower())
        self.assertIn("classify_layer", inspect_src)
        self.assertIn("precision_claim_allowed", inspect_src)
        # disable_tf32_ieee must delegate to apply_tf32_setting
        disable_src = ast.get_source_segment(ew_src, funcs["disable_tf32_ieee"]) or ""
        self.assertIn("apply_tf32_setting", disable_src)
        self.assertNotIn("cudnn_fp32_precision", disable_src.replace('"cudnn_fp32_precision"', ""))

    def test_export_haiqin_ieee_fp32_references_refuses_silent_cpu_fallback(self) -> None:
        fake_torch = SimpleNamespace(
            cuda=SimpleNamespace(is_available=lambda: False),
            device=lambda d: SimpleNamespace(type=str(d)),
        )
        fake_ew = SimpleNamespace(
            SplitBartlettRunner=object,
            SplitGrnnRunner=object,
            disable_tf32_ieee=lambda: {},
            load_frozen_asset=lambda *a, **kw: None,
        )
        stubs = {
            "h5py": SimpleNamespace(),
            "numpy": SimpleNamespace(),
            "torch": fake_torch,
            "scripts.remote_workflow.edge_benchmark.export_wrappers": fake_ew,
        }
        with mock.patch.dict(sys.modules, stubs):
            with tempfile.TemporaryDirectory() as td:
                with self.assertRaises(RuntimeError) as ctx:
                    phb.export_haiqin_ieee_fp32_references(
                        Path(td),
                        [],
                        Path(td),
                        device="cuda",
                    )
        self.assertIn("refusing silent CPU fallback", str(ctx.exception))


@unittest.skipUnless(_HAS_TORCH, "torch required for export_wrappers runtime tests")
class ExportWrappersRuntimeTests(unittest.TestCase):
    def setUp(self) -> None:
        from scripts.remote_workflow.edge_benchmark import export_wrappers as ew

        self.ew = ew

    def test_disable_tf32_ieee_delegates_single_api_and_captures_env_and_amp(self) -> None:
        ft = _fake_torch(new_api=True, strict_mix=True, with_rnn=True)
        with mock.patch.dict(
            os.environ,
            {
                "NVIDIA_TF32_OVERRIDE": "0",
                "TORCH_ALLOW_TF32_CUBLAS_OVERRIDE": "0",
                "TORCH_ALLOW_TF32_CUDNN_OVERRIDE": "0",
            },
            clear=False,
        ):
            info = self.ew.disable_tf32_ieee(torch_mod=ft)
        self.assertEqual(ft._state["used"], {"fp32_precision"})
        self.assertEqual(info["api"], "fp32_precision_ieee")
        self.assertEqual(info["precision_api"], pa.API_NEW)
        self.assertEqual(info["matmul_fp32_precision"], "ieee")
        self.assertEqual(info["cudnn_fp32_precision"], "ieee")
        self.assertEqual(info["cudnn_conv_fp32_precision"], "ieee")
        self.assertEqual(info["cudnn_rnn_fp32_precision"], "ieee")
        self.assertFalse(info["amp_enabled"])
        self.assertEqual(info["env_TORCH_ALLOW_TF32_CUDNN_OVERRIDE"], "0")
        self.assertEqual(info["tf32_evidence_status"], pa.Tf32Evidence.PROVEN_OFF.value)

    def test_build_trt_engine_rejects_empty_fp16_mixed_and_enforces_notf32(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            onnx_p = root / "m.onnx"
            onnx_p.write_bytes(b"fake-onnx")
            for bad_layers in (None, [], ["  "]):
                with self.assertRaises(ValueError):
                    self.ew.build_trt_engine(
                        onnx_p,
                        root / "e.engine",
                        root / "b",
                        mode="fp16_mixed",
                        fp32_layer_names=bad_layers,  # type: ignore[arg-type]
                    )
            # Fake trtexec script verifying flags and creating engine + layer_info.json
            fake_bin = root / "fake_trtexec.py"
            fake_bin.write_text(
                "#!/usr/bin/env python3\n"
                "import json, pathlib, sys\n"
                "args = sys.argv[1:]\n"
                "assert '--noTF32' in args, args\n"
                "eng = [a.split('=',1)[1] for a in args if a.startswith('--saveEngine=')][0]\n"
                "linfo = [a.split('=',1)[1] for a in args if a.startswith('--exportLayerInfo=')][0]\n"
                "pathlib.Path(eng).write_bytes(b'engine-bytes')\n"
                "pathlib.Path(linfo).write_text(json.dumps("
                + json.dumps(_mixed_layer_info())
                + "), encoding='utf-8')\n"
                "print('&&&& PASSED TensorRT.trtexec')\n",
                encoding="utf-8",
            )
            fake_bin.chmod(fake_bin.stat().st_mode | stat.S_IEXEC)
            for mode, layers in (("fp32", None), ("fp16", None), ("fp16_mixed", list(PROTECTED))):
                meta = self.ew.build_trt_engine(
                    onnx_p,
                    root / f"{mode}.engine",
                    root / f"build_{mode}",
                    mode=mode,
                    fp32_layer_names=layers,
                    trtexec_bin=str(fake_bin),
                )
                self.assertEqual(meta["status"], "BUILT")
                self.assertIn("--noTF32", meta["command"])
                if mode == "fp16_mixed":
                    self.assertIn("--precisionConstraints=obey", meta["command"])
                    self.assertTrue(any(t.startswith("--layerPrecisions=") for t in meta["command"]))
                summary = meta["layer_summary"]
                self.assertEqual(summary["internal_accumulation_precision"], "unknown")
                self.assertIn("requested_precision", summary)
                self.assertIn("visible_io_formats", summary)
                self.assertIn("verifiable_weight_formats", summary)
                self.assertIn("opaque_and_fused_layers", summary)
                self.assertFalse(summary["claims"]["all_half_graph_claim_allowed"])
                self.assertFalse(summary["claims"]["half_precision_only_claim_allowed"])
                dumped = json.dumps(summary).lower()
                self.assertNotIn("pure_fp16", dumped)
                self.assertNotIn("pure fp16", dumped)

    def test_inspect_trt_layer_info_never_emits_pure_fp16(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "layer_info.json"
            p.write_text(json.dumps(_mixed_layer_info()), encoding="utf-8")
            summary = self.ew.inspect_trt_layer_info(p, requested_mode="fp16", protected_fp32_layers=PROTECTED)
            self.assertEqual(summary["total_layers"], 5)
            self.assertEqual(summary["opaque_and_fused_layers"]["opaque_myelin_count"], 2)
            for row in summary["opaque_and_fused_layers"]["opaque_myelin_layers"]:
                self.assertEqual(row["internal_accumulation_precision"], "unknown")
            dumped = json.dumps(summary).lower()
            self.assertNotIn("pure_fp16", dumped)
            self.assertNotIn("pure fp16", dumped)

    def test_real_torch_disable_tf32_ieee_and_cpu_only_readback(self) -> None:
        import torch  # type: ignore

        info = self.ew.disable_tf32_ieee(process_role="real_torch_unit_test")
        self.assertIn(info["precision_api"], (pa.API_LEGACY, pa.API_NEW))
        rec = pa.PrecisionRecord.from_dict(info["precision_record"])
        self.assertEqual(pa.tf32_evidence_status(rec), pa.Tf32Evidence.PROVEN_OFF)
        self.assertFalse(rec.amp_enabled)
        self.assertEqual(pa.audit_precision_record(rec), [])

        cpu_rec = pa.read_effective_precision(
            torch,
            pa.API_CPU_ONLY,
            process_role="real_torch_cpu_test",
            pid=os.getpid(),
        )
        self.assertEqual(cpu_rec.api, pa.API_CPU_ONLY)
        self.assertFalse(cpu_rec.cuda_available)
        self.assertFalse(cpu_rec.amp_enabled)
        self.assertEqual(cpu_rec.torch_num_threads, int(torch.get_num_threads()))
        self.assertEqual(cpu_rec.torch_num_interop_threads, int(torch.get_num_interop_threads()))
        self.assertEqual(pa.tf32_evidence_status(cpu_rec), pa.Tf32Evidence.PROVEN_OFF)

    def test_load_slim_asset_roundtrip_and_rejects_missing_weight(self) -> None:
        import torch  # type: ignore
        from scripts.network_training.neural.model import build_model, model_config_from_checkpoint
        from scripts.remote_workflow.edge_benchmark import deploy_loader as dl

        model_name = "scm_niu_fnn_range"
        model_cfg = {
            "input_pairs": 10,
            "input_freq_bins": 4,
            "hidden_size": 16,
            "dropout": 0.0,
            "num_classes": 5,

        }
        _, cfg_obj = model_config_from_checkpoint({"model_name": model_name, "model_config": model_cfg})
        orig_model = build_model(model_name, cfg_obj).eval()
        orig_model.target_mean_km.fill_(3.0)
        orig_model.target_std_km.fill_(1.25)
        orig_model.range_edges_km.copy_(torch.linspace(0.5, 5.5, 6))
        orig_model.grid_initialized.fill_(True)
        orig_model.range_centers_km.copy_(torch.linspace(1.0, 5.0, 5))

        input_sig = {
            "frequencies_hz": [100.0, 200.0, 300.0, 400.0],
            "element_depths_m": [10.0, 20.0, 30.0, 40.0],
            "pair_indices_1based": [[1, 1], [1, 2]],
        }
        fake_ckpt = {
            "model_name": model_name,
            "method": "SCM",
            "model_config": model_cfg,
            "model_state": orig_model.state_dict(),
            "target_mean_km": 3.0,
            "target_std_km": 1.25,
            "input_signature": input_sig,
            "optimizer_state": {"step": 99},
        }
        config_row = {
            "config_id": "unit_niu_slim",
            "kind": "neural",
            "model": model_name,
            "discrete": True,
        }
        with tempfile.TemporaryDirectory() as td:
            slim_path = Path(td) / "unit_niu.slim.pt"
            dl.export_slim_payload(fake_ckpt, slim_path, config_row=config_row)
            loaded = self.ew.load_slim_asset(
                config_row,
                slim_path,
                device="cpu",
                expected_input_signature=input_sig,
            )
            self.assertTrue(loaded.raw_checkpoint["slim_payload"])
            self.assertEqual(loaded.raw_checkpoint["loader_variant"], "slim_deploy")
            self.assertAlmostEqual(float(loaded.target_mean_km), 3.0)
            self.assertAlmostEqual(float(loaded.target_std_km), 1.25)
            self.assertIsNotNone(loaded.range_grid_km)
            x = torch.randn(2, 2, 10, 4)
            with torch.no_grad():
                y_orig = orig_model(x)
                y_slim = loaded.model(x)
            self.assertTrue(torch.equal(y_orig, y_slim))

            # Tamper: drop a real active weight tensor -> load_slim_asset must fail closed
            raw_slim = torch.load(str(slim_path), map_location="cpu", weights_only=False)
            dropped_key = next(k for k in raw_slim["tensors"] if "weight" in k)
            del raw_slim["tensors"][dropped_key]
            # Rebuild manifest so load_slim_payload integrity passes and load_slim_asset's own waiver guard catches it
            new_man = dl.extract_manifest_from_state_dict(
                raw_slim["tensors"],
                label="slim_deploy",
                loader_variant="slim_deploy",
                input_signature=input_sig,
                grid_source=raw_slim["grid_source"],
                sha256=True,
            )
            raw_slim["manifest"] = new_man.as_dict()
            bad_path = Path(td) / "unit_niu_missing_weight.slim.pt"
            torch.save(raw_slim, str(bad_path))
            with self.assertRaises(ValueError) as ctx:
                self.ew.load_slim_asset(config_row, bad_path, device="cpu")
            self.assertIn("non-waivable", str(ctx.exception))

    def test_trt_engine_runner_records_trt_context_requested_bytes(self) -> None:
        import torch  # type: ignore

        class _FakeEngine:
            device_memory_size_v2 = 12_345_678
            num_io_tensors = 0

            def create_execution_context(self) -> Any:
                return SimpleNamespace(set_tensor_address=lambda *a: None)

        fake_trt = SimpleNamespace(
            Logger=SimpleNamespace(ERROR=0, __call__=lambda self, lvl: lvl),
            Runtime=lambda _logger: SimpleNamespace(deserialize_cuda_engine=lambda _b: _FakeEngine()),
            DataType=SimpleNamespace(FLOAT=0, HALF=1, INT32=2, INT64=3),
            TensorIOMode=SimpleNamespace(INPUT=0, OUTPUT=1),
        )
        # Allow trt.Logger(trt.Logger.ERROR)
        class _FakeLogger:
            ERROR = 0
            def __init__(self, _lvl: int) -> None:
                pass
        fake_trt.Logger = _FakeLogger

        with tempfile.TemporaryDirectory() as td:
            eng = Path(td) / "dummy.engine"
            eng.write_bytes(b"fake-trt-engine")
            with mock.patch.dict(sys.modules, {"tensorrt": fake_trt}):
                runner = self.ew.TrtEngineRunner(eng)
            self.assertEqual(runner.trt_context_requested_bytes, 12_345_678)


if __name__ == "__main__":
    unittest.main()
