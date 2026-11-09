"""Independent Song 2024 formula and pressure information-contract checks.

Run only through the frozen remote validation environment on haiqin.
"""
from __future__ import annotations

import math
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import h5py
import numpy as np
import torch

from scripts.network_training.mfp.lfdmfp import (
    AGGREGATION, ALGORITHM_VERSION, INPUT_REPRESENTATION,
    cost_from_ambiguities, cost_from_operators, predict_lfdmfp, validate_lfd_artifact,
)
from scripts.network_training.mfp.processors import load_mfp_dataset, select_lfd_frequency_pairs
from scripts.network_training.mfp.quadrature import (
    composite_gauss_legendre, integrate_operators, build_converged_operators, operator_difference,
)


def _fixture():
    rng = np.random.default_rng(51)
    coefficients = rng.normal(size=(2, 7, 3, 3)) + 1j * rng.normal(size=(2, 7, 3, 3))
    def field(z, ranges):
        return (coefficients[0][None, ranges] + np.sin(z[:, None, None, None] / 8) * coefficients[1][None, ranges])
    pairs = torch.tensor([[0, 1], [1, 2]], dtype=torch.int64)
    quad = build_converged_operators(field, bottom_m=8., n_ranges=7, n_elements=3,
                                    n_frequencies=3, pairs=pairs)
    z = quad["integration_depth_grid_m"].numpy()
    g = field(z, slice(None))
    g /= np.linalg.norm(g, axis=2, keepdims=True)
    depth_g = field(np.asarray([1., 3., 6.]), slice(None))
    depth_g /= np.linalg.norm(depth_g, axis=2, keepdims=True)
    p = rng.normal(size=(2, 4, 3, 3)) + 1j * rng.normal(size=(2, 4, 3, 3))
    artifact = {
        **quad,
        "algorithm_version": ALGORITHM_VERSION,
        "input_representation": INPUT_REPRESENTATION,
        "lfd_aggregation": AGGREGATION,
        "water_bottom_m": 8.,
        "lfd_used_frequency_indices": torch.arange(3),
        "unit_replica": torch.tensor(depth_g, dtype=torch.complex128),
        "depth_grid_m": torch.tensor([1., 3., 6.], dtype=torch.float64),
        "range_grid_km": torch.arange(7, dtype=torch.float64) / 10 + .5,
        "receiver_depths_m": torch.tensor([1., 3., 6.]),
        "frequencies_hz": torch.tensor([100., 110., 125.]),
        "freq_pair_indices": pairs,
        "lfd_max_delta_freq_hz": 15.,
    }
    return artifact, p, g, quad["integration_weights_m"].numpy()


def _oracle(pressure, replica, weights, pairs):
    """Independent scalar NumPy formula with explicit sensor and depth sums."""
    output = np.zeros((len(pressure), replica.shape[1]))
    for b, snapshots in enumerate(pressure):
        for s in snapshots:
            for r in range(replica.shape[1]):
                for a, f in pairs:
                    aa = bb = 0.
                    cross = 0j
                    for j, weight in enumerate(weights):
                        ea = sum(np.conj(replica[j, r, e, a]) * s[e, a] for e in range(s.shape[0])) / np.linalg.norm(s[:, a])
                        eb = sum(np.conj(replica[j, r, e, f]) * s[e, f] for e in range(s.shape[0])) / np.linalg.norm(s[:, f])
                        aa += weight * abs(ea) ** 2
                        bb += weight * abs(eb) ** 2
                        cross += weight * eb * np.conj(ea)
                    output[b, r] += abs(2 * abs(cross) - aa - bb)
    return output / (pressure.shape[1] * len(pairs))


class TestLfdmfpFormula(unittest.TestCase):
    def test_high_order_oscillation_converges_to_analytic_cost(self):
        # 498.5 cycles over the real 216.5 m column, rather than cos(z) on [0,1].
        h, phase = 216.5, 997 * math.pi
        exact = 2 * h - 4 * h / phase
        errors = []
        for cells in (109, 218, 436):
            z, w = composite_gauss_legendre(h, cells)
            e = torch.stack([torch.exp(1j * phase * z / h), torch.ones_like(z)], dim=-1)
            got = cost_from_ambiguities(e[None, None, :, None, :], w, torch.tensor([[0, 1]]))
            errors.append(abs(float(got) - exact))
        self.assertLess(errors[-1], 1e-8)
        self.assertGreater(errors[0], errors[-1] * 100)

    def test_surface_removable_zero_and_analytic_high_modes(self):
        h = 216.5
        pairs = torch.tensor([[0, 1]])
        def field(z, ranges):
            # Raw pressure vanishes at z=0, but the normalized vector has a
            # nonzero one-sided limit. Open quadrature must retain its mass.
            phase = 400 * np.pi * z / h
            raw = np.zeros((len(z), 1, 2, 2), dtype=np.complex128)
            raw[:, 0, 0, 0] = z * np.cos(phase)
            raw[:, 0, 1, 0] = 1j * z * np.sin(phase)
            raw[:, 0, 0, 1] = z
            return raw[:, ranges]
        q = build_converged_operators(field, bottom_m=h, n_ranges=1, n_elements=2,
                                      n_frequencies=2, pairs=pairs, rtol=1e-9)
        a, c = q["lfd_auto_operators"], q["lfd_cross_operators"]
        torch.testing.assert_close(a[0, 0], torch.eye(2, dtype=torch.complex128) * h / 2, atol=1e-8, rtol=0)
        self.assertAlmostEqual(float(a[0, 1, 0, 0].real), h, places=8)
        self.assertLess(float(c.abs().max()), 1e-8)
        self.assertTrue(all(x["passed"] for x in q["lfd_quadrature"]["history"][-2:]))

    def test_complex_operator_factorization_and_scalar_oracle(self):
        artifact, pressure, replica, weights = _fixture()
        p = torch.tensor(pressure)
        p /= torch.linalg.vector_norm(p, dim=2, keepdim=True)
        e = torch.einsum("bsef,zref->bszrf", p, torch.tensor(replica).conj())
        direct = cost_from_ambiguities(e, artifact["integration_weights_m"], artifact["freq_pair_indices"])
        got = cost_from_operators(p, artifact["lfd_auto_operators"], artifact["lfd_cross_operators"], artifact["freq_pair_indices"])
        oracle = _oracle(pressure, replica, weights, [(0, 1), (1, 2)])
        np.testing.assert_allclose(direct.numpy(), oracle, atol=1e-12, rtol=1e-12)
        np.testing.assert_allclose(got.numpy(), oracle, atol=1e-12, rtol=1e-12)
        r, _, score = predict_lfdmfp(artifact, torch.tensor(pressure), batch_size=1, device=torch.device("cpu"))
        np.testing.assert_allclose(r.numpy(), artifact["range_grid_km"].numpy()[oracle.argmin(axis=1)])
        np.testing.assert_allclose(score.numpy(), -oracle.min(axis=1), atol=1e-12)

    def test_depth_and_range_chunking_preserve_operators(self):
        full, _, _, _ = _fixture()
        with patch("scripts.network_training.mfp.quadrature.FIELD_ELEMENT_BUDGET", 256):
            chunked, _, _, _ = _fixture()
        for name in ("lfd_auto_operators", "lfd_cross_operators"):
            torch.testing.assert_close(full[name], chunked[name], atol=1e-12, rtol=1e-12)

    def test_uniform_operator_cost_bound_and_nonconvergence_rejection(self):
        rng = torch.Generator().manual_seed(71)
        raw = torch.randn((40, 3, 4, 3), generator=rng, dtype=torch.complex128)
        unit = raw / torch.linalg.vector_norm(raw, dim=2, keepdim=True)
        pairs = torch.tensor([[0, 1], [1, 2]])
        old = integrate_operators(unit, torch.ones(40, dtype=torch.float64), pairs)
        new = integrate_operators(unit, torch.linspace(.9, 1.1, 40, dtype=torch.float64), pairs)
        _, _, bound = operator_difference(*old, *new, pairs)
        p = torch.randn((5, 2, 4, 3), generator=rng, dtype=torch.complex128)
        p /= torch.linalg.vector_norm(p, dim=2, keepdim=True)
        delta = (cost_from_operators(p, *old, pairs) - cost_from_operators(p, *new, pairs)).abs()
        self.assertTrue(bool((delta <= bound.mean(1)[None] + 1e-12).all()))
        def unresolved(z, ranges):
            # A deliberately unresolved field cannot obtain a passing artifact.
            raw = np.ones((len(z), 1, 2, 2), dtype=np.complex128)
            raw[:, 0, 1, :] = (len(z) % 3) + 1j
            return raw[:, ranges]
        with self.assertRaisesRegex(ValueError, "did not converge"):
            build_converged_operators(unresolved, bottom_m=2., n_ranges=1, n_elements=2,
                                      n_frequencies=2, pairs=torch.tensor([[0, 1]]), max_refinements=2)

    def test_independent_snapshot_frequency_phase_and_scale_invariance(self):
        artifact, pressure, _, _ = _fixture()
        phase = np.exp(1j * np.arange(24).reshape(2, 4, 1, 3) / 7)
        scaled = pressure * phase * np.arange(1, 25).reshape(2, 4, 1, 3)
        first = predict_lfdmfp(artifact, torch.tensor(pressure), batch_size=2, device=torch.device("cpu"))
        second = predict_lfdmfp(artifact, torch.tensor(scaled), batch_size=1, device=torch.device("cpu"))
        for x, y in zip(first, second):
            torch.testing.assert_close(x, y, atol=1e-11, rtol=1e-11)

    def test_frequency_snapshot_permutation_changes_joint_statistic_not_scm(self):
        artifact, pressure, replica, weights = _fixture()
        switched = pressure.copy()
        switched[..., 1] = pressure[:, ::-1, :, 1]
        # Every marginal-frequency averaged SCM is unchanged; paired snapshots differ.
        def scm(x):
            x = x / np.linalg.norm(x, axis=2, keepdims=True)
            return np.einsum("bsef,bsdf->bedf", x, x.conj()) / x.shape[1]
        np.testing.assert_allclose(scm(pressure), scm(switched), atol=1e-12)
        a = _oracle(pressure, replica, weights, [(0, 1), (1, 2)])
        b = _oracle(switched, replica, weights, [(0, 1), (1, 2)])
        self.assertGreater(float(np.max(np.abs(a - b))), 1e-4)

    def test_old_artifacts_incomplete_depth_and_empty_pairs_rejected(self):
        artifact, pressure, _, _ = _fixture()
        for key in ("algorithm_version", "input_representation", "lfd_aggregation"):
            broken = dict(artifact)
            broken.pop(key)
            with self.assertRaises(ValueError):
                validate_lfd_artifact(broken)
        old = dict(artifact, algorithm_version="song2024_eq3_5_11_pressure_v1")
        with self.assertRaisesRegex(ValueError, "Legacy or unknown"):
            validate_lfd_artifact(old)
        for key in ("lfd_quadrature_differences", "lfd_cross_operators"):
            broken = dict(artifact)
            broken.pop(key)
            with self.assertRaises(ValueError):
                validate_lfd_artifact(broken)
        changed_weights = artifact["integration_weights_m"].clone()
        changed_weights[0] *= 2
        with self.assertRaisesRegex(ValueError, "nodes/weights"):
            validate_lfd_artifact(dict(artifact, integration_weights_m=changed_weights))
        changed_evidence = [dict(e) for e in artifact["lfd_quadrature_differences"]]
        changed_evidence[-1]["pair_cost_difference_bound_m"] = torch.ones_like(changed_evidence[-1]["pair_cost_difference_bound_m"])
        with self.assertRaisesRegex(ValueError, "convergence evidence"):
            validate_lfd_artifact(dict(artifact, lfd_quadrature_differences=changed_evidence))
        broken = dict(artifact, water_bottom_m=9.)
        with self.assertRaisesRegex(ValueError, "full water column"):
            validate_lfd_artifact(broken)
        with self.assertRaisesRegex(ValueError, "no frequency pairs"):
            select_lfd_frequency_pairs(np.array([10., 100.]), max_delta_freq_hz=2.)
        pressure[:, :, :, 0] = 0
        with self.assertRaisesRegex(ValueError, "zero-power"):
            predict_lfdmfp(artifact, torch.tensor(pressure), batch_size=1, device=torch.device("cpu"))

    def test_hdf5_pressure_required_and_filtered_samples_align(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "rbd.h5"
            with h5py.File(path, "w") as h:
                x = h.create_dataset("X", data=np.zeros((3, 2, 2, 2), dtype=np.float32))
                x.attrs["axis_order"] = "sample,element,frequency,real_imag"
                x.attrs["storage_axis_order"] = "sample,element,frequency,real_imag"
                h.create_dataset("y_range_km", data=[1., 2., 3.])
                h.create_dataset("valid_sample", data=[1, 0, 1])
                h.create_dataset("frequency/freq_hz", data=[100., 110.])
                h.create_dataset("array/element_idx", data=[1, 2])
                h.create_dataset("array/depth_m", data=[10., 20.])
                h.create_dataset("time/window_start_s", data=[0., 1., 2.])
                h.create_dataset("time/window_stop_s", data=[1.5, 2.5, 3.5])
            with self.assertRaisesRegex(ValueError, "pressure sidecar"):
                load_mfp_dataset([path], method="RBD", require_pressure=True)
            with h5py.File(path, "a") as h:
                p = h.create_dataset("pressure/snapshots", data=np.arange(48, dtype=np.float32).reshape(3, 2, 2, 2, 2))
                p.attrs["axis_order"] = "sample,snapshot,element,frequency,real_imag"
                h["pressure"].attrs.update(normalization="none", schema="synchronous-pressure-v1",
                                           snapshot_duration_s=1., snapshot_step_s=.5)
                h.create_dataset("pressure/snapshot_start_s", data=[[0., .5], [1., 1.5], [2., 2.5]])
            bundle = load_mfp_dataset([path], method="RBD", require_pressure=True)
            self.assertEqual(tuple(bundle.pressure_snapshots.shape), (2, 2, 2, 2))
            self.assertEqual(float(bundle.pressure_snapshots[1, 0, 0, 0].real), 32.)
            self.assertEqual(bundle.pressure_snapshot_start_s.tolist(), [[0., .5], [2., 2.5]])


if __name__ == "__main__":
    unittest.main()
