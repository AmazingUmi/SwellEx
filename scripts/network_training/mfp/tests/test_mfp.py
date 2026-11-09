"""Unit tests for KRAKEN `.env` parsing, normal-mode physics, and Bartlett/LFD MFP."""
from __future__ import annotations

import math
from pathlib import Path
import tempfile
import unittest

import h5py
import numpy as np
import torch

from scripts.network_training.common.paths import PROJECT_ROOT
from scripts.network_training.mfp.cli import load_artifact
from scripts.network_training.mfp.env_parser import attenuation_np_per_m, parse_env_file
from scripts.network_training.mfp.normal_mode import (
    compute_replica_field,
    solve_normal_modes,
    steering_delays_from_ssp,
)
from scripts.network_training.mfp.processors import (
    build_mfp_reference,
    load_mfp_dataset,
    predict_mfp,
)


def _pekeris_analytical_wavenumbers(
    *,
    freq_hz: float,
    depth_m: float,
    c1: float,
    rho1: float,
    c2: float,
    rho2: float,
) -> np.ndarray:
    """Solve `tan(kz * H) = -(rho2 / rho1) * kz / gamma2` by bisection."""
    omega = 2.0 * math.pi * freq_hz
    k1 = omega / c1
    k2 = omega / c2
    kz_max = math.sqrt(k1 * k1 - k2 * k2)
    roots: list[float] = []
    n_branches = int(math.ceil(kz_max * depth_m / math.pi)) + 1
    for m in range(n_branches):
        lo = max(1.0e-7, (m + 0.5) * math.pi / depth_m + 1.0e-7)
        hi = min(kz_max - 1.0e-7, (m + 1.0) * math.pi / depth_m - 1.0e-7)
        if lo >= hi:
            continue

        def f(kz: float) -> float:
            gamma2 = math.sqrt(max(k1 * k1 - k2 * k2 - kz * kz, 0.0))
            return math.sin(kz * depth_m) * gamma2 + (rho2 / rho1) * kz * math.cos(kz * depth_m)

        flo = f(lo)
        fhi = f(hi)
        if flo * fhi > 0.0:
            continue
        for _ in range(80):
            mid = 0.5 * (lo + hi)
            fmid = f(mid)
            if flo * fmid <= 0.0:
                hi = mid
                fhi = fmid
            else:
                lo = mid
                flo = fmid
        kz_root = 0.5 * (lo + hi)
        roots.append(math.sqrt(k1 * k1 - kz_root * kz_root))
    return np.asarray(sorted(roots, reverse=True), dtype=np.float64)


class TestMfpPhysicsAndContracts(unittest.TestCase):
    def test_parse_swellex_env_file(self) -> None:
        env_path = PROJECT_ROOT / "simulation" / "kraken" / "input_kraken.env"
        env = parse_env_file(env_path)
        self.assertEqual(env.title, "SWELLEX3")
        self.assertEqual(len(env.layers), 3)
        self.assertAlmostEqual(env.water_bottom_m, 216.5)
        self.assertAlmostEqual(env.waveguide_bottom_m, 1040.0)
        self.assertEqual(env.top_bc, "V")
        self.assertEqual(env.atten_unit, "F")
        self.assertEqual(env.halfspace.bc_opt, "A")
        self.assertAlmostEqual(env.halfspace.cp_m_s, 5200.0)
        self.assertAlmostEqual(env.halfspace.rho_g_cm3, 2.66)
        beta = float(attenuation_np_per_m(0.2, cp_m_s=1580.0, freq_hz=200.0, atten_unit="F"))
        self.assertGreater(beta, 0.0)

    def test_pekeris_wavenumbers_and_exact_synthetic_localization(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            pekeris_env = tmp_dir / "pekeris.env"
            pekeris_env.write_text(
                "\n".join(
                    [
                        "'PEKERIS'",
                        "100.0",
                        "1",
                        "'CVF'",
                        "200 0.0 100.0",
                        "0.0   1500.0 /",
                        "100.0 1500.0 /",
                        "'A', 0.0",
                        "100.0 1800.0 0.0 1.8 0.0 0.0",
                        "1400.0 1799.0",
                    ]
                )
                + "\n",
                encoding="utf-8",
            )
            env = parse_env_file(pekeris_env)
            freqs = np.asarray([75.0, 90.0, 105.0, 120.0], dtype=np.float64)
            modals = solve_normal_modes(env, freqs, points_per_wavelength=24.0)
            exact_kr = _pekeris_analytical_wavenumbers(
                freq_hz=75.0,
                depth_m=100.0,
                c1=1500.0,
                rho1=1.0,
                c2=1800.0,
                rho2=1.8,
            )
            self.assertEqual(modals[0].num_modes, len(exact_kr))
            np.testing.assert_allclose(modals[0].kr_real_m_inv, exact_kr, rtol=2.0e-4, atol=2.0e-5)

            rec_depths = np.linspace(20.0, 90.0, 12, dtype=np.float64)
            true_ranges = np.asarray([0.85, 1.40], dtype=np.float64)
            true_depths = np.asarray([30.0, 54.0], dtype=np.float64)
            sim_field = compute_replica_field(
                modals,
                source_depths_m=true_depths,
                ranges_km=true_ranges,
                receiver_depths_m=rec_depths,
            )  # [2, 2, E, F]

            # Build noise-free synthetic SCM and RBD HDF5 fixtures from exact modal pressure
            n_elem = len(rec_depths)
            pairs = [(i, j) for j in range(n_elem) for i in range(j + 1)]
            pair_i = np.asarray([p[0] for p in pairs], dtype=np.int64)
            pair_j = np.asarray([p[1] for p in pairs], dtype=np.int64)

            scm_samples = []
            rbd_samples = []
            pressure_samples = []
            theta_vec = np.deg2rad(np.linspace(-90.0, 90.0, 91, dtype=np.float64))
            delays = steering_delays_from_ssp(theta_vec, rec_depths, env)
            omega = 2.0 * math.pi * freqs
            for s_idx in range(2):
                p_ef = sim_field[s_idx, s_idx].astype(np.complex128)  # [E, F]
                # Inject arbitrary per-frequency source phase psi_s(f) to test phase invariance!
                source_phase = np.exp(1j * np.asarray([0.3, -1.1, 2.2, 0.7]))
                p_ef = p_ef * source_phase[None, :]
                pressure_samples.append(np.stack([p_ef.real, p_ef.imag], axis=-1)[None])
                p_norm = p_ef / np.linalg.norm(p_ef, axis=0, keepdims=True)
                cov = np.einsum("if,jf->ijf", p_norm, p_norm.conj())
                scm_pf = cov[pair_i, pair_j, :]  # [P, F]
                scm_samples.append(np.stack([scm_pf.real, scm_pf.imag], axis=-1))

                # Emulate RBD green_freq phase rotation at dominant arrival angle
                beam = np.mean(np.exp(-1j * delays[:, :, None] * omega[None, None, :]) * p_ef[:, None, :], axis=0)
                best_ang = int(np.argmax(np.sum(np.abs(beam) ** 2, axis=1)))
                green = p_norm * np.exp(-1j * np.angle(beam[best_ang, :]))[None, :]
                rbd_samples.append(np.stack([green.real, green.imag], axis=-1))

            scm_h5 = tmp_dir / "scm_test.h5"
            with h5py.File(scm_h5, "w") as h5:
                h5.create_dataset("X", data=np.asarray(scm_samples, dtype=np.float32))
                h5.create_dataset("y_range_km", data=true_ranges.astype(np.float32))
                h5.create_dataset("valid_sample", data=np.ones((2,), dtype=np.uint8))
                h5.create_dataset("frequency/freq_hz", data=freqs)
                h5.create_dataset("array/element_idx", data=np.arange(1, n_elem + 1, dtype=np.int64))
                h5.create_dataset("array/depth_m", data=rec_depths)
                h5.create_dataset("pair/numerator_element_idx", data=pair_i + 1)
                h5.create_dataset("pair/denominator_element_idx", data=pair_j + 1)
                h5.create_dataset("split/source_segment_idx", data=np.asarray([1, 2], dtype=np.int64))
                h5.create_dataset("time/window_center_s", data=np.asarray([10.0, 20.0], dtype=np.float64))

            rbd_h5 = tmp_dir / "rbd_test.h5"
            with h5py.File(rbd_h5, "w") as h5:
                h5.create_dataset("X", data=np.asarray(rbd_samples, dtype=np.float32))
                h5.create_dataset("y_range_km", data=true_ranges.astype(np.float32))
                h5.create_dataset("valid_sample", data=np.ones((2,), dtype=np.uint8))
                h5.create_dataset("frequency/freq_hz", data=freqs)
                h5.create_dataset("array/element_idx", data=np.arange(1, n_elem + 1, dtype=np.int64))
                h5.create_dataset("array/depth_m", data=rec_depths)
                h5.create_dataset("rbd/theta_vec_rad", data=theta_vec)
                h5.create_dataset("split/source_segment_idx", data=np.asarray([1, 2], dtype=np.int64))
                h5.create_dataset("time/window_center_s", data=np.asarray([10.0, 20.0], dtype=np.float64))

            lfd_results = []
            for method, h5_path in (("SCM", scm_h5), ("RBD", rbd_h5)):
                bundle = load_mfp_dataset([h5_path], method=method)
                # Song LFDMFP is verified against an independent formula oracle
                # in test_lfdmfp.py; its depth-integrated minimum need not equal
                # the exact pointwise matched-field maximum in this fixture.
                for processor in ("bartlett",):
                    art = build_mfp_reference(
                        bundle,
                        method=method,
                        processor=processor,
                        env_path=pekeris_env,
                        dataset_name="synth",
                        range_min_km=0.60,
                        range_max_km=1.60,
                        range_step_km=0.05,
                        depth_min_m=18.0,
                        depth_max_m=66.0,
                        depth_step_m=6.0,
                        lfd_max_delta_freq_hz=25.0,
                    )
                    art_path = tmp_dir / f"{method}_{processor}.pt"
                    torch.save(art, art_path)
                    reloaded = load_artifact(art_path, torch.device("cpu"), method=method, processor=processor)
                    pred_r, pred_z, peak = predict_mfp(reloaded, bundle)
                    np.testing.assert_allclose(pred_r.numpy(), true_ranges, atol=1.0e-5)
                    np.testing.assert_allclose(pred_z.numpy(), true_depths, atol=1.0e-4)
                    self.assertTrue(np.all(peak.numpy() > 0.999))

                    wrong_method = "RBD" if method == "SCM" else "SCM"
                    with self.assertRaises(ValueError):
                        load_artifact(art_path, torch.device("cpu"), method=wrong_method, processor=processor)

                with h5py.File(h5_path, "a") as h5:
                    h5.create_dataset("time/window_start_s", data=[9.5, 19.5])
                    h5.create_dataset("time/window_stop_s", data=[10.5, 20.5])
                    pressure = h5.create_dataset("pressure/snapshots", data=np.asarray(pressure_samples, dtype=np.float32))
                    pressure.attrs["axis_order"] = "sample,snapshot,element,frequency,real_imag"
                    h5["pressure"].attrs.update(schema="synchronous-pressure-v1", normalization="none",
                                                snapshot_duration_s=1., snapshot_step_s=1.)
                    h5.create_dataset("pressure/snapshot_start_s", data=[[9.5], [19.5]])
                pressure_bundle = load_mfp_dataset([h5_path], method=method, require_pressure=True)
                lfd = build_mfp_reference(
                    pressure_bundle, method=method, processor="lfdmfp", env_path=pekeris_env,
                    dataset_name="synth", range_min_km=.6, range_max_km=1.6, range_step_km=.05,
                    depth_min_m=18., depth_max_m=66., depth_step_m=6.,
                )
                self.assertGreater(float(lfd["integration_depth_grid_m"][0]), 0.)
                self.assertLess(float(lfd["integration_depth_grid_m"][-1]), env.water_bottom_m)
                self.assertAlmostEqual(float(lfd["integration_weights_m"].sum()), env.water_bottom_m)
                self.assertEqual(lfd["lfd_quadrature"]["status"], "passed")
                if method == "SCM":
                    other_depth_grid = build_mfp_reference(
                        pressure_bundle, method=method, processor="lfdmfp", env_path=pekeris_env,
                        dataset_name="synth", range_min_km=.6, range_max_km=1.6, range_step_km=.05,
                        depth_min_m=12., depth_max_m=72., depth_step_m=12.,
                    )
                    for name in ("integration_depth_grid_m", "integration_weights_m", "lfd_auto_operators", "lfd_cross_operators"):
                        torch.testing.assert_close(lfd[name], other_depth_grid[name], rtol=0, atol=0)
                lfd_path = tmp_dir / f"{method}_pressure_lfd.pt"
                torch.save(lfd, lfd_path)
                reloaded = load_artifact(lfd_path, torch.device("cpu"), method=method, processor="lfdmfp")
                result = predict_mfp(reloaded, pressure_bundle)
                self.assertTrue(all(bool(torch.isfinite(value).all()) for value in result))
                lfd_results.append(result)
                # The new algorithm never silently accepts the pre-audit artifact.
                legacy = dict(lfd)
                legacy.pop("algorithm_version")
                torch.save(legacy, lfd_path)
                with self.assertRaisesRegex(ValueError, "Legacy or unknown"):
                    load_artifact(lfd_path, torch.device("cpu"), method=method, processor="lfdmfp")
            # Both datasets contain identical raw pressure. Their /X feature route
            # must have no effect on the physical LFDMFP result.
            for scm_value, rbd_value in zip(*lfd_results):
                torch.testing.assert_close(scm_value, rbd_value)


if __name__ == "__main__":
    unittest.main()
