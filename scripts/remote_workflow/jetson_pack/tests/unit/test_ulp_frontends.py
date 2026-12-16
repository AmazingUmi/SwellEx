"""Topic 11 R2 / W1c: float32 ULP distance (sign-bit mapping) tests.

Counter-example first: ``_legacy_*`` below reproduces the round-1 formula
(``streaming_frontends._float32_ulp_distance``: ``np.where(ia < 0, 0x80000000 - ia, ia)`` on int64)
without numpy, and the tests pin its wrong answers before asserting the fixed behaviour.
Finding M-IMP-11.
"""
from __future__ import annotations

import ast
import importlib.util
from pathlib import Path
import random
import struct
import unittest
from unittest import mock

from scripts.remote_workflow.jetson_pack.verification import precision_audit as pa

REPO = Path(__file__).resolve().parents[5]
_HAS_NUMPY = importlib.util.find_spec("numpy") is not None
_HAS_SCIPY = importlib.util.find_spec("scipy") is not None


def _bits(x: float) -> int:
    return struct.unpack("<I", struct.pack("<f", x))[0]


def _from_bits(b: int) -> float:
    return struct.unpack("<f", struct.pack("<I", b))[0]


def _legacy_key(bits: int) -> int:
    """Round-1 mapping, verbatim in int64 semantics: view as int32, ``0x80000000 - ia`` if negative."""
    ia = bits - (1 << 32) if bits & 0x80000000 else bits
    return 0x80000000 - ia if ia < 0 else ia


def _legacy_ulp(a: float, b: float) -> int:
    return abs(_legacy_key(_bits(a)) - _legacy_key(_bits(b)))


class LegacyDefectReproductionTests(unittest.TestCase):
    """The round-1 mapping is wrong; these assertions document exactly how."""

    def test_legacy_positive_negative_zero_is_two_pow_32(self) -> None:
        self.assertEqual(_legacy_ulp(0.0, -0.0), 4_294_967_296)

    def test_legacy_cross_zero_distance_is_the_complement_to_two_pow_32(self) -> None:
        # true distance d = 2*|bits|; legacy returned 2**32 - d (acceptance finding: 3,255,769,493
        # reported where the true value is 1,039,197,803).
        true = pa.ulp_distance(1.0e-17, -1.0e-17)
        self.assertEqual(_legacy_ulp(1.0e-17, -1.0e-17) + true, 2**32)
        self.assertNotEqual(_legacy_ulp(1.0e-17, -1.0e-17), true)

    def test_legacy_negative_side_same_side_neighbours_happen_to_be_right(self) -> None:
        # same-side neighbours cancel the offset: the defect only bites across zero and for -0
        self.assertEqual(_legacy_ulp(-1.0, _from_bits(_bits(-1.0) + 1)), 1)


class UlpDistanceTests(unittest.TestCase):
    def test_signed_zeros_have_zero_distance(self) -> None:
        self.assertEqual(pa.ulp_distance(0.0, -0.0), 0)
        self.assertEqual(pa.ulp_distance(-0.0, 0.0), 0)
        self.assertEqual(pa.ulp_distance(-0.0, -0.0), 0)

    def test_same_side_neighbours_are_one_apart(self) -> None:
        one = _bits(1.0)
        self.assertEqual(pa.ulp_distance_bits(one, one + 1), 1)
        neg = _bits(-1.0)
        self.assertEqual(pa.ulp_distance_bits(neg, neg + 1), 1)
        self.assertEqual(pa.ulp_distance(1.0, 1.0), 0)

    def test_cross_zero_is_sum_of_both_sides_to_zero(self) -> None:
        self.assertEqual(pa.ulp_distance_bits(0x00000001, 0x80000001), 2)  # +/- smallest subnormal
        self.assertEqual(pa.ulp_distance(1.0, -1.0), 2 * _bits(1.0))
        self.assertEqual(pa.ulp_distance(2.0, -0.5), _bits(2.0) + _bits(0.5))
        self.assertEqual(pa.ulp_distance(0.0, 1.0), _bits(1.0))
        self.assertEqual(pa.ulp_distance(-0.0, -1.0), _bits(1.0))

    def test_subnormals_are_continuous_with_normals(self) -> None:
        self.assertEqual(pa.ulp_distance_bits(0x007FFFFF, 0x00800000), 1)  # max subnormal -> min normal
        self.assertEqual(pa.ulp_distance_bits(0x807FFFFF, 0x80800000), 1)
        self.assertEqual(pa.ulp_distance_bits(0x00000001, 0x00000002), 1)
        self.assertEqual(pa.ulp_distance_bits(0, 0x00000001), 1)  # zero to smallest subnormal
        self.assertEqual(pa.ulp_distance_bits(0x80000000, 0x00000001), 1)  # -0 to smallest subnormal

    def test_nan_always_raises_with_check_id(self) -> None:
        for args in ((float("nan"), 1.0), (1.0, float("nan")), (float("nan"), float("nan"))):
            with self.assertRaises(pa.NonFiniteUlpError) as ctx:
                pa.ulp_distance(*args)
            self.assertEqual(ctx.exception.check_id, "PA-ULP-NONFINITE")
            self.assertIsInstance(ctx.exception, ValueError)  # R1 callers caught ValueError
        with self.assertRaises(pa.NonFiniteUlpError):
            pa.ulp_distance(float("nan"), 1.0, allow_inf=True)
        with self.assertRaises(pa.NonFiniteUlpError):
            pa.ulp_distance_bits(0x7FC00000, 0, allow_inf=True)
        with self.assertRaises(pa.NonFiniteUlpError):  # signalling NaN pattern
            pa.ulp_distance_bits(0xFF800001, 0, allow_inf=True)

    def test_inf_rejected_by_default_and_ordered_when_allowed(self) -> None:
        for sign in (1, -1):
            with self.assertRaises(pa.NonFiniteUlpError):
                pa.ulp_distance(sign * float("inf"), 1.0)
        flt_max = _from_bits(0x7F7FFFFF)
        self.assertEqual(pa.ulp_distance(flt_max, float("inf"), allow_inf=True), 1)
        self.assertEqual(pa.ulp_distance(-flt_max, float("-inf"), allow_inf=True), 1)
        self.assertEqual(pa.ulp_distance(float("inf"), float("-inf"), allow_inf=True), 2 * 0x7F800000)

    def test_float32_overflow_is_rejected(self) -> None:
        with self.assertRaises(pa.NonFiniteUlpError):
            pa.ulp_distance(1.0e39, 1.0)

    def test_scalars_are_rounded_to_float32_first(self) -> None:
        self.assertEqual(pa.ulp_distance(1.0, 1.0 + 1.0e-12), 0)

    def test_bad_bit_patterns_rejected(self) -> None:
        for bad in (-1, 1 << 32, 1.5, True):
            with self.assertRaises(ValueError):
                pa.ulp_distance_bits(bad, 0)  # type: ignore[arg-type]

    def test_key_order_equals_float_order_and_is_a_metric(self) -> None:
        rng = random.Random(20261215)
        patterns = [0, 0x80000000, 1, 0x80000001, 0x007FFFFF, 0x807FFFFF, 0x7F7FFFFF, 0xFF7FFFFF, _bits(1.0), _bits(-1.0)]
        patterns += [rng.getrandbits(32) for _ in range(400)]
        patterns = [b for b in patterns if (b >> 23) & 0xFF != 0xFF]
        for _ in range(3000):
            a, b = rng.choice(patterns), rng.choice(patterns)
            fa, fb = _from_bits(a), _from_bits(b)
            ka, kb = pa.float32_ordered_key(a), pa.float32_ordered_key(b)
            self.assertEqual(fa < fb, ka < kb, (hex(a), hex(b)))
            self.assertEqual(fa == fb, ka == kb)
            self.assertEqual(pa.ulp_distance_bits(a, b), pa.ulp_distance_bits(b, a))
            self.assertEqual(pa.ulp_distance_bits(a, b), abs(ka - kb))


class MaxUlpTests(unittest.TestCase):
    def test_pairwise_arrays_and_pair_iterable(self) -> None:
        a = [1.0, [0.0, 2.0]]
        b = [1.0, [-0.0, _from_bits(_bits(2.0) + 3)]]
        self.assertEqual(pa.max_ulp(a, b), 3)
        self.assertEqual(pa.max_ulp([(0.0, -0.0), (1.0, _from_bits(_bits(1.0) + 2))]), 2)

    def test_tolist_objects_are_accepted(self) -> None:
        class Arr:
            def __init__(self, data):
                self._d = data

            def tolist(self):
                return self._d

        self.assertEqual(pa.max_ulp(Arr([0.0, 1.0]), Arr([-0.0, 1.0])), 0)

    def test_empty_and_length_mismatch_are_errors(self) -> None:
        with self.assertRaises(ValueError):
            pa.max_ulp([], [])
        with self.assertRaises(ValueError):
            pa.max_ulp([1.0], [1.0, 2.0])
        with self.assertRaises(ValueError):
            pa.max_ulp([])

    def test_nonfinite_inside_arrays_raises(self) -> None:
        with self.assertRaises(pa.NonFiniteUlpError):
            pa.max_ulp([1.0, float("nan")], [1.0, 1.0])


@unittest.skipUnless(_HAS_NUMPY and _HAS_SCIPY, "numpy/scipy required for streaming_frontends")
class StreamingFrontendUlpTests(unittest.TestCase):
    """The numpy implementation used by the frontend verifiers must equal the stdlib one."""

    def setUp(self) -> None:
        import numpy as np

        from scripts.remote_workflow.jetson_pack.benchmark import streaming_frontends as sf

        self.np, self.sf = np, sf

    def test_signed_zero_and_cross_zero(self) -> None:
        np, sf = self.np, self.sf
        f32 = np.float32
        self.assertEqual(sf._float32_ulp_distance(np.array([0.0], f32), np.array([-0.0], f32)), 0)
        self.assertEqual(sf._float32_ulp_distance(np.array([1.0e-17], f32), np.array([-1.0e-17], f32)),
                         pa.ulp_distance(1.0e-17, -1.0e-17))
        tiny = np.array([0x00000001], dtype=np.uint32).view(np.float32)
        self.assertEqual(sf._float32_ulp_distance(tiny, -tiny), 2)
        self.assertEqual(sf._float32_ulp_distance(np.float32(1.0), np.float32(-1.0)), 2 * _bits(1.0))

    def test_matches_stdlib_on_random_patterns(self) -> None:
        np, sf = self.np, self.sf
        rng = np.random.default_rng(7)
        bits = rng.integers(0, 2**32, size=2000, dtype=np.uint64).astype(np.uint32)
        bits2 = np.concatenate([bits[1:], bits[:1]])
        a, b = bits.view(np.float32), bits2.view(np.float32)
        keep = np.isfinite(a) & np.isfinite(b)
        a, b = a[keep], b[keep]
        expected = max(pa.ulp_distance(float(x), float(y)) for x, y in zip(a.tolist(), b.tolist()))
        self.assertEqual(sf._float32_ulp_distance(a, b), expected)
        keys = sf.float32_ordered_keys(a)
        self.assertEqual(keys.tolist(), [pa.float32_ordered_key(_bits(x)) for x in a.tolist()])

    def test_nonfinite_raises_value_error(self) -> None:
        np, sf = self.np, self.sf
        for bad in (np.nan, np.inf, -np.inf):
            with self.assertRaises(ValueError):
                sf._float32_ulp_distance(np.array([bad], np.float32), np.array([1.0], np.float32))

    def test_noncontiguous_and_scalar_inputs(self) -> None:
        np, sf = self.np, self.sf
        a = np.arange(12, dtype=np.float32).reshape(3, 4)[:, ::2]
        self.assertEqual(sf._float32_ulp_distance(a, a.copy()), 0)
        self.assertEqual(sf._float32_ulp_distance(np.float32(0.0), np.float32(-0.0)), 0)

    def test_mismatched_broadcastable_and_empty_arrays_rejected(self) -> None:
        np, sf = self.np, self.sf
        # Shape mismatch (even broadcastable!) MUST raise ValueError
        bad_pairs = [
            (np.ones((4,), np.float32), np.ones((5,), np.float32)),
            (np.ones((4,), np.float32), np.ones((1,), np.float32)),
            (np.ones((3, 4), np.float32), np.ones((3, 1), np.float32)),
            (np.ones((3, 4), np.float32), np.ones((12,), np.float32)),
            (np.float32(1.0), np.ones((1,), np.float32)),
            (np.array([], np.float32), np.array([], np.float32)),
            (np.empty((0, 3), np.float32), np.empty((0, 3), np.float32)),
        ]
        for a, b in bad_pairs:
            with self.assertRaises(ValueError, msg=f"{a.shape} vs {b.shape}"):
                sf._float32_ulp_distance(a, b)
            with self.assertRaises(ValueError, msg=f"cross_platform {a.shape} vs {b.shape}"):
                sf.compare_ulp_cross_platform(a, b)

    def test_subnormal_continuity_in_numpy_ulp(self) -> None:
        np, sf = self.np, self.sf
        max_sub = np.array([0x007FFFFF], dtype=np.uint32).view(np.float32)
        min_norm = np.array([0x00800000], dtype=np.uint32).view(np.float32)
        self.assertEqual(sf._float32_ulp_distance(max_sub, min_norm), 1)
        self.assertEqual(sf._float32_ulp_distance(-max_sub, -min_norm), 1)

    def test_compare_ulp_cross_platform_diagnostics(self) -> None:
        np, sf = self.np, self.sf
        one = np.float32(1.0)
        one_plus_1ulp = np.array([_bits(1.0) + 1], dtype=np.uint32).view(np.float32)[0]
        a = np.array([1.0e-17, 0.0, one, -2.5], dtype=np.float32)
        b = np.array([-1.0e-17, -0.0, one_plus_1ulp, -2.5], dtype=np.float32)
        diag = sf.compare_ulp_cross_platform(a, b, near_zero_abs_tol=1.0e-6)
        self.assertEqual(diag["comparison_scope"], "cross_platform_diagnostic")
        self.assertFalse(diag["hard_1ulp_gate_applied"])
        self.assertEqual(diag["element_count"], 4)
        self.assertEqual(diag["near_zero_pair_count"], 2)
        self.assertEqual(diag["sign_flip_count_near_zero"], 1)
        self.assertEqual(diag["sign_flip_count_total"], 1)
        self.assertEqual(diag["max_ulp_away_from_zero"], 1)
        self.assertEqual(diag["ulp_distribution"]["max_ulp"], pa.ulp_distance(1.0e-17, -1.0e-17))
        self.assertEqual(diag["ulp_distribution"]["min_ulp"], 0)
        self.assertEqual(diag["ulp_distribution"]["count_gt_1_ulp"], 1)
        self.assertAlmostEqual(diag["max_abs_diff"], float(abs(float(one_plus_1ulp) - 1.0)), places=12)
        # 0-d scalars work cleanly
        scalar_diag = sf.compare_ulp_cross_platform(np.float32(0.0), np.float32(-0.0))
        self.assertEqual(scalar_diag["ulp_distribution"]["max_ulp"], 0)
        with self.assertRaises(ValueError):
            sf.compare_ulp_cross_platform(a, b, near_zero_abs_tol=-1.0)

    def test_verify_q3_ring_jump_updates_max_abs_diff(self) -> None:
        np, sf = self.np, self.sf
        rng = np.random.default_rng(1234)
        # 25 s buffer supports num_windows=4 and jump_idx=11 (stop = 11*1500 + 13500 = 30000)
        buf = rng.standard_normal((21, 37_500)).astype(np.float64)
        clean = sf.verify_q3_ring_vs_cold_1ulp(buf, num_windows=4)
        self.assertEqual(clean["status"], "PASS")
        self.assertLessEqual(clean["max_ulp"], 1)
        self.assertIn("jump_max_abs_diff", clean)
        self.assertGreaterEqual(clean["max_abs_diff"], clean["jump_max_abs_diff"])

        # Counterexample: perturb ONLY the jump window's cold output; max_abs_diff MUST reflect it!
        orig_cold = sf.Q3ScmFrontend.cold_start_9s

        def perturbed_cold(self_fe, full_9s, *, window_idx=None):
            out = orig_cold(self_fe, full_9s, window_idx=window_idx)
            if window_idx == 11:
                out = out.copy()
                out[0, 0, 0, 0] = np.float32(out[0, 0, 0, 0] + np.float32(1.0e-3))
            return out

        with mock.patch.object(sf.Q3ScmFrontend, "cold_start_9s", perturbed_cold):
            res = sf.verify_q3_ring_vs_cold_1ulp(buf, num_windows=4)
        self.assertEqual(res["jump_window_idx"], 11)
        self.assertGreater(res["jump_max_abs_diff"], 5.0e-4)
        self.assertGreaterEqual(res["max_abs_diff"], res["jump_max_abs_diff"])
        self.assertEqual(res["status"], "FAIL")

    def test_verify_q3_functional_sequence_jump_699_and_wraparound_0(self) -> None:
        np, sf = self.np, self.sf
        from scripts.remote_workflow.jetson_pack.benchmark import SLICE_NUM_SAMPLES

        # Lightweight full-length buffer: populate slices around tested windows (0..10, 57, 698, 699)
        buf = np.zeros((21, SLICE_NUM_SAMPLES), dtype=np.float64)
        rng = np.random.default_rng(20261215)
        for idx in (0, 1, 2, 3, 4, 5, 11, 57, 698, 699):
            s, e = sf.slice_bounds_local("q3_scm", idx)
            buf[:, s:e] = rng.standard_normal((21, e - s))

        seq_res = sf.verify_q3_functional_sequence(buf)
        self.assertEqual(seq_res["sequence"], [0, 1, 2, 57, 698, 699, 0])
        self.assertEqual(seq_res["status"], "PASS", seq_res)
        self.assertLessEqual(seq_res["max_ulp"], 1)
        self.assertTrue(seq_res["tested_last_window"])
        self.assertTrue(seq_res["tested_wraparound"])
        self.assertTrue(seq_res["tested_699_to_0_wraparound"])
        self.assertTrue(seq_res["tested_jump"])
        transitions = [step["transition"] for step in seq_res["steps"]]
        self.assertEqual(
            transitions,
            ["init", "contiguous_step", "contiguous_step", "forward_jump", "forward_jump", "contiguous_step", "wraparound"],
        )

        combined = sf.verify_q3_ring_vs_cold_1ulp(
            buf,
            num_windows=4,
            functional_sequence=sf.DEFAULT_Q3_FUNCTIONAL_SEQUENCE,
        )
        self.assertEqual(combined["status"], "PASS", combined)
        self.assertLessEqual(combined["max_ulp"], 1)
        self.assertIn("functional_sequence_check", combined)
        self.assertTrue(combined["functional_sequence_check"]["tested_699_to_0_wraparound"])

        # Short buffer requesting window 699 fails loudly
        short_buf = np.zeros((21, 30_000), dtype=np.float64)
        with self.assertRaises(ValueError):
            sf.verify_q3_functional_sequence(short_buf)


class StreamingFrontendStaticContractTests(unittest.TestCase):
    """Stdlib-runnable static checks pinning S2-01 contracts in streaming_frontends.py."""

    def test_streaming_frontends_exports_and_contracts(self) -> None:
        src = (REPO / "scripts/remote_workflow/jetson_pack/benchmark/streaming_frontends.py").read_text(encoding="utf-8")
        tree = ast.parse(src)
        funcs = {node.name for node in ast.walk(tree) if isinstance(node, ast.FunctionDef)}
        for name in (
            "_float32_ulp_distance",
            "compare_ulp_cross_platform",
            "verify_q3_functional_sequence",
            "verify_q3_ring_vs_cold_1ulp",
        ):
            self.assertIn(name, funcs)
        self.assertIn("(0, 1, 2, 57, 698, 699, 0)", src)
        self.assertIn("max_abs = max(max_abs, jump_diff)", src)
        self.assertIn("if fa.shape != fb.shape:", src)
        self.assertIn("if fa.size == 0:", src)


if __name__ == "__main__":
    unittest.main()
