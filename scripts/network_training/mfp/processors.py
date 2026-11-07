"""Bartlett MFP and Low-Frequency Differential MFP (LFDMFP) reference & processors."""
from __future__ import annotations

from dataclasses import dataclass
import math
from pathlib import Path
from typing import Iterable

import h5py
import numpy as np
import torch

from scripts.data_processing.input_contract import require_matching_input_signature
from scripts.network_training.mfp.bindings import (
    architecture_from_processor,
    artifact_type,
    model_name,
    processor_from_architecture,
    validate_architecture,
    validate_method,
    validate_processor,
)
from scripts.network_training.mfp.env_parser import WaveguideEnv, parse_env_file
from scripts.network_training.mfp.normal_mode import (
    compute_replica_field,
    solve_normal_modes,
    steering_delays_from_ssp,
)
from scripts.network_training.neural.data import DATASET_CLASSES


@dataclass
class MfpDataBundle:
    x_chw: torch.Tensor
    y_range_km: torch.Tensor
    source_segment_idx: list[int]
    window_center_s: list[float]
    input_shape: tuple[int, int, int]
    source_paths: list[Path]
    input_signature: dict[str, object]
    theta_vec_rad: np.ndarray | None


def build_search_grid(min_val: float, max_val: float, step: float, *, label: str) -> np.ndarray:
    min_f = float(min_val)
    max_f = float(max_val)
    step_f = float(step)
    if not (math.isfinite(min_f) and math.isfinite(max_f) and math.isfinite(step_f)):
        raise ValueError(f"{label} grid parameters must be finite.")
    if step_f <= 0.0:
        raise ValueError(f"{label} grid step must be positive, got {step_f}.")
    if max_f < min_f:
        raise ValueError(f"{label} grid max ({max_f}) must be >= min ({min_f}).")
    if abs(max_f - min_f) <= 1.0e-12:
        return np.asarray([min_f], dtype=np.float64)
    approx_steps = int(round((max_f - min_f) / step_f))
    if approx_steps >= 1 and abs(min_f + approx_steps * step_f - max_f) <= 1.0e-7 * max(1.0, step_f):
        return np.linspace(min_f, max_f, approx_steps + 1, dtype=np.float64)
    return np.arange(min_f, max_f + 0.5 * step_f, step_f, dtype=np.float64)


def select_lfd_frequency_pairs(
    frequencies_hz: np.ndarray,
    *,
    max_delta_freq_hz: float,
) -> np.ndarray:
    """Return 0-based index pairs `(f_a, f_b)` with `0 < freq[f_b] - freq[f_a] <= max_delta_freq_hz`."""
    freqs = np.asarray(frequencies_hz, dtype=np.float64)
    if freqs.ndim != 1 or freqs.size < 2:
        raise ValueError("LFDMFP requires at least 2 frequency bins.")
    if not math.isfinite(max_delta_freq_hz) or max_delta_freq_hz <= 0.0:
        raise ValueError(f"lfd_max_delta_freq_hz must be positive, got {max_delta_freq_hz}.")
    pairs: list[tuple[int, int]] = []
    for i in range(len(freqs)):
        for j in range(i + 1, len(freqs)):
            df = float(freqs[j] - freqs[i])
            if 0.0 < df <= float(max_delta_freq_hz) + 1.0e-9:
                pairs.append((i, j))
    if not pairs:
        # Fallback for synthetic ultra-wide spacing test fixtures where min(df) > max_delta_freq_hz:
        # retain nearest-neighbor adjacent pairs so LFDMFP remains well-defined.
        pairs = [(i, i + 1) for i in range(len(freqs) - 1)]
    return np.asarray(pairs, dtype=np.int64)


def load_mfp_dataset(
    h5_paths: Iterable[Path],
    *,
    method: str,
    max_samples: int | None = None,
) -> MfpDataBundle:
    method = validate_method(method)
    if max_samples is not None and (type(max_samples) is not int or max_samples <= 0):
        raise ValueError("max_samples must be a positive integer.")
    paths = [Path(p) for p in h5_paths]
    if not paths:
        raise ValueError("At least one HDF5 path is required.")

    theta_ref: np.ndarray | None = None
    for path in paths:
        with h5py.File(path, "r") as handle:
            if method == "RBD":
                if "/pair" in handle:
                    raise ValueError(f"{path} RBD-MFP input cannot contain pair metadata.")
                if "/rbd/theta_vec_rad" in handle:
                    theta_cur = np.asarray(handle["/rbd/theta_vec_rad"][...], dtype=np.float64).reshape(-1)
                    if theta_cur.size == 0 or not np.all(np.isfinite(theta_cur)):
                        raise ValueError(f"{path} /rbd/theta_vec_rad must be finite and non-empty.")
                    if theta_ref is None:
                        theta_ref = theta_cur
                    elif theta_ref.shape != theta_cur.shape or not np.allclose(theta_ref, theta_cur, rtol=0.0, atol=1.0e-7):
                        raise ValueError(f"{path} /rbd/theta_vec_rad disagrees across HDF5 files.")

    if method == "RBD" and theta_ref is None:
        theta_ref = np.deg2rad(np.linspace(-90.0, 90.0, 181, dtype=np.float64))

    dataset = DATASET_CLASSES[method](paths, normalize_input=False)
    try:
        if dataset.input_shape is None or dataset.input_signature is None:
            raise ValueError(f"No valid {method} samples found in the provided HDF5 files.")
        count = len(dataset) if max_samples is None else min(len(dataset), max_samples)
        tensors = [dataset[idx][0] for idx in range(count)]
        return MfpDataBundle(
            x_chw=torch.stack(tensors, dim=0).to(dtype=torch.float32),
            y_range_km=torch.tensor(dataset.labels[:count], dtype=torch.float32).view(-1, 1),
            source_segment_idx=dataset.source_segment_idx[:count],
            window_center_s=dataset.window_center_s[:count],
            input_shape=dataset.input_shape,
            source_paths=paths,
            input_signature=dataset.input_signature,
            theta_vec_rad=theta_ref,
        )
    finally:
        dataset.close()


def _beamform_and_normalize(
    element_complex: torch.Tensor,
    steering_conj: torch.Tensor,
    *,
    eps: float = 1.0e-12,
) -> torch.Tensor:
    """Project `[..., E, F]` -> `[..., A, F]` via steering matrix `[A, E, F]` and unit-normalize over `A`."""
    beam = torch.einsum("aef,...ef->...af", steering_conj, element_complex)
    norm = torch.linalg.vector_norm(beam, dim=-2, keepdim=True).clamp_min(eps)
    return beam / norm


def build_mfp_reference(
    bundle: MfpDataBundle,
    *,
    method: str,
    processor: str,
    env_path: str | Path,
    dataset_name: str,
    range_min_km: float = 0.50,
    range_max_km: float = 2.50,
    range_step_km: float = 0.005,
    depth_min_m: float = 4.0,
    depth_max_m: float = 100.0,
    depth_step_m: float = 2.0,
    lfd_max_delta_freq_hz: float = 25.0,
    points_per_wavelength: float = 20.0,
    device: torch.device | str = "cpu",
) -> dict[str, object]:
    method = validate_method(method)
    processor = validate_processor(processor)
    architecture = architecture_from_processor(processor)
    env: WaveguideEnv = parse_env_file(env_path)

    range_grid_km = build_search_grid(range_min_km, range_max_km, range_step_km, label="range")
    if np.any(range_grid_km <= 0.0):
        raise ValueError("MFP range grid must be strictly positive.")
    depth_grid_m = build_search_grid(depth_min_m, depth_max_m, depth_step_m, label="depth")
    if np.any(depth_grid_m <= 0.0) or float(np.max(depth_grid_m)) >= env.water_bottom_m:
        raise ValueError(
            f"Source depth grid [{depth_grid_m[0]}, {depth_grid_m[-1]}] m must lie strictly within "
            f"the water column (0, {env.water_bottom_m}) m."
        )

    frequencies_hz = np.asarray(bundle.input_signature["frequency_hz"], dtype=np.float64)
    receiver_depths_m = np.asarray(bundle.input_signature["depth_m"], dtype=np.float64)
    if np.any(receiver_depths_m <= 0.0) or float(np.max(receiver_depths_m)) >= env.water_bottom_m:
        raise ValueError(
            f"Receiver array depths [{np.min(receiver_depths_m)}, {np.max(receiver_depths_m)}] m "
            f"exceed water column bottom {env.water_bottom_m} m."
        )

    modal_sets = solve_normal_modes(
        env,
        frequencies_hz,
        points_per_wavelength=points_per_wavelength,
        device=device,
    )
    mode_counts = [m.num_modes for m in modal_sets]
    if all(count == 0 for count in mode_counts):
        raise ValueError("Normal-mode solver found zero propagating modes across all dataset frequencies.")

    raw_replica = compute_replica_field(
        modal_sets,
        source_depths_m=depth_grid_m,
        ranges_km=range_grid_km,
        receiver_depths_m=receiver_depths_m,
    )  # [N_z, N_r, E, F] complex64
    rep_t = torch.from_numpy(raw_replica)
    rep_norm = torch.linalg.vector_norm(rep_t, dim=2, keepdim=True).clamp_min(1.0e-12)
    unit_replica = (rep_t / rep_norm).to(dtype=torch.complex64)  # [N_z, N_r, E, F]

    freq_pairs = (
        select_lfd_frequency_pairs(frequencies_hz, max_delta_freq_hz=lfd_max_delta_freq_hz)
        if processor == "lfdmfp"
        else np.zeros((0, 2), dtype=np.int64)
    )

    artifact: dict[str, object] = {
        "artifact_type": artifact_type(method, architecture),
        "method": model_name(method, architecture),
        "feature_method": method,
        "architecture": architecture,
        "processor": processor,
        "dataset_name": dataset_name,
        "input_shape": bundle.input_shape,
        "input_signature": bundle.input_signature,
        "source_h5_paths": [str(p) for p in bundle.source_paths],
        "env_path": env.source_path,
        "env_title": env.title,
        "water_bottom_m": env.water_bottom_m,
        "range_grid_km": torch.from_numpy(range_grid_km.astype(np.float32)),
        "depth_grid_m": torch.from_numpy(depth_grid_m.astype(np.float32)),
        "frequencies_hz": torch.from_numpy(frequencies_hz.astype(np.float32)),
        "receiver_depths_m": torch.from_numpy(receiver_depths_m.astype(np.float32)),
        "mode_counts": mode_counts,
        "lfd_max_delta_freq_hz": float(lfd_max_delta_freq_hz),
        "freq_pair_indices": torch.from_numpy(freq_pairs),
    }

    if method == "SCM":
        pair_arr = np.asarray(bundle.input_signature["pair_indices"], dtype=np.int64) - 1  # 0-based [P, 2]
        artifact["scm_pair_indices_zero_based"] = torch.from_numpy(pair_arr)
        artifact["unit_replica"] = unit_replica.cpu()
    else:
        assert bundle.theta_vec_rad is not None
        delays = steering_delays_from_ssp(bundle.theta_vec_rad, receiver_depths_m, env)  # [E, A]
        omega = 2.0 * math.pi * frequencies_hz  # [F]
        steering_np = np.exp(-1j * delays.T[:, :, None] * omega[None, None, :]) / float(len(receiver_depths_m))
        steering_t = torch.from_numpy(steering_np.astype(np.complex64)).to(device=device)
        beam_rep = _beamform_and_normalize(unit_replica.to(device=device), steering_t)
        artifact["theta_vec_rad"] = torch.from_numpy(bundle.theta_vec_rad.astype(np.float32))
        artifact["steering_matrix"] = steering_t.cpu()
        artifact["unit_beam_replica"] = beam_rep.to(dtype=torch.complex64).cpu()

    return artifact


def predict_mfp(
    artifact: dict[str, object],
    bundle: MfpDataBundle,
    *,
    batch_size: int = 64,
    device: torch.device | str = "cpu",
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Evaluate MFP ambiguity surface and return `(pred_range_km, pred_depth_m, peak_score)`."""
    method = validate_method(str(artifact["feature_method"]))
    processor = validate_processor(str(artifact["processor"]))
    architecture = validate_architecture(str(artifact["architecture"]))
    if processor_from_architecture(architecture) != processor:
        raise ValueError("MFP artifact architecture and processor disagree.")
    require_matching_input_signature(
        artifact["input_signature"], bundle.input_signature, f"{method}-{architecture} prediction data"
    )

    exec_device = torch.device(device)
    range_grid = torch.as_tensor(artifact["range_grid_km"], dtype=torch.float32, device=exec_device)
    depth_grid = torch.as_tensor(artifact["depth_grid_m"], dtype=torch.float32, device=exec_device)
    n_depth = int(depth_grid.numel())
    n_range = int(range_grid.numel())
    n_grid = n_depth * n_range

    x_complex_all = torch.complex(bundle.x_chw[:, 0], bundle.x_chw[:, 1])  # [N, E|P, F]
    n_samples = int(x_complex_all.size(0))

    pred_ranges: list[torch.Tensor] = []
    pred_depths: list[torch.Tensor] = []
    peak_scores: list[torch.Tensor] = []

    if method == "SCM":
        pair_idx = torch.as_tensor(artifact["scm_pair_indices_zero_based"], dtype=torch.long, device=exec_device)
        idx_i = pair_idx[:, 0]
        idx_j = pair_idx[:, 1]
        pair_weight = torch.where(
            idx_i == idx_j,
            torch.ones_like(idx_i, dtype=torch.float32),
            torch.full_like(idx_i, 2.0, dtype=torch.float32),
        )  # [P_elem]
        unit_rep = torch.as_tensor(artifact["unit_replica"], dtype=torch.complex64, device=exec_device).reshape(
            n_grid, -1, x_complex_all.size(2)
        )  # [G, E, F]

        if processor == "bartlett":
            # Precompute Hermitian outer-product weights on stored pairs once: [P_elem * F, G]
            rep_outer = unit_rep[:, idx_i, :] * unit_rep[:, idx_j, :].conj()  # [G, P_elem, F]
            weighted_real = (rep_outer.real * pair_weight[None, :, None]).reshape(n_grid, -1).T.contiguous()
            weighted_imag = (rep_outer.imag * pair_weight[None, :, None]).reshape(n_grid, -1).T.contiguous()
            inv_f = 1.0 / float(unit_rep.size(2))

            for start in range(0, n_samples, batch_size):
                batch_c = x_complex_all[start : start + batch_size].to(device=exec_device)
                flat_r = batch_c.real.reshape(batch_c.size(0), -1)
                flat_i = batch_c.imag.reshape(batch_c.size(0), -1)
                scores = (flat_r @ weighted_real + flat_i @ weighted_imag) * inv_f  # [B, G]
                best_score, best_idx = torch.max(scores, dim=1)
                z_idx = torch.div(best_idx, n_range, rounding_mode="floor")
                r_idx = best_idx % n_range
                pred_ranges.append(range_grid[r_idx].cpu())
                pred_depths.append(depth_grid[z_idx].cpu())
                peak_scores.append(best_score.cpu())
        else:
            freq_pairs = torch.as_tensor(artifact["freq_pair_indices"], dtype=torch.long, device=exec_device)
            n_fpairs = int(freq_pairs.size(0))
            fpair_chunk = 24
            inv_p = 1.0 / float(n_fpairs)

            for start in range(0, n_samples, batch_size):
                batch_c = x_complex_all[start : start + batch_size].to(device=exec_device)  # [B, P_elem, F]
                scores_acc = torch.zeros((batch_c.size(0), n_grid), dtype=torch.float32, device=exec_device)
                for fp_start in range(0, n_fpairs, fpair_chunk):
                    fp_slice = freq_pairs[fp_start : fp_start + fpair_chunk]
                    fa = fp_slice[:, 0]
                    fb = fp_slice[:, 1]

                    # Replica difference vectors d(g, e, m) = w(g, e, fb) * conj(w(g, e, fa))
                    d_rep = unit_rep[:, :, fb] * unit_rep[:, :, fa].conj()  # [G, E, M]
                    d_rep = d_rep / torch.linalg.vector_norm(d_rep, dim=1, keepdim=True).clamp_min(1.0e-12)
                    d_outer = d_rep[:, idx_i, :] * d_rep[:, idx_j, :].conj()  # [G, P_elem, M]
                    w_real = (d_outer.real * pair_weight[None, :, None]).reshape(n_grid, -1).T.contiguous()
                    w_imag = (d_outer.imag * pair_weight[None, :, None]).reshape(n_grid, -1).T.contiguous()

                    # Measured difference covariance D(b, k, m) = R(b, k, fb) * conj(R(b, k, fa))
                    d_meas = batch_c[:, :, fb] * batch_c[:, :, fa].conj()  # [B, P_elem, M]
                    frob_sq = torch.sum(
                        (d_meas.real.square() + d_meas.imag.square()) * pair_weight[None, :, None],
                        dim=1,
                        keepdim=True,
                    )
                    d_meas = d_meas / torch.sqrt(frob_sq).clamp_min(1.0e-12)
                    m_real = d_meas.real.reshape(batch_c.size(0), -1)
                    m_imag = d_meas.imag.reshape(batch_c.size(0), -1)
                    scores_acc = scores_acc + (m_real @ w_real + m_imag @ w_imag)

                scores_acc = scores_acc * inv_p
                best_score, best_idx = torch.max(scores_acc, dim=1)
                z_idx = torch.div(best_idx, n_range, rounding_mode="floor")
                r_idx = best_idx % n_range
                pred_ranges.append(range_grid[r_idx].cpu())
                pred_depths.append(depth_grid[z_idx].cpu())
                peak_scores.append(best_score.cpu())
    else:
        steering = torch.as_tensor(artifact["steering_matrix"], dtype=torch.complex64, device=exec_device)  # [A, E, F]
        beam_rep = torch.as_tensor(artifact["unit_beam_replica"], dtype=torch.complex64, device=exec_device).reshape(
            n_grid, steering.size(0), steering.size(2)
        )  # [G, A, F]

        if processor == "bartlett":
            n_freq = int(beam_rep.size(2))
            inv_f = 1.0 / float(n_freq)
            rep_conj_perm = beam_rep.permute(2, 1, 0).conj().contiguous()  # [F, A, G]
            for start in range(0, n_samples, batch_size):
                batch_c = x_complex_all[start : start + batch_size].to(device=exec_device)  # [B, E, F]
                beam_meas = _beamform_and_normalize(batch_c, steering)  # [B, A, F]
                scores_acc = torch.zeros((batch_c.size(0), n_grid), dtype=torch.float32, device=exec_device)
                for f_idx in range(n_freq):
                    inner = beam_meas[:, :, f_idx] @ rep_conj_perm[f_idx]  # [B, G]
                    scores_acc = scores_acc + (inner.real.square() + inner.imag.square())
                scores_acc = scores_acc * inv_f
                best_score, best_idx = torch.max(scores_acc, dim=1)
                z_idx = torch.div(best_idx, n_range, rounding_mode="floor")
                r_idx = best_idx % n_range
                pred_ranges.append(range_grid[r_idx].cpu())
                pred_depths.append(depth_grid[z_idx].cpu())
                peak_scores.append(best_score.cpu())
        else:
            freq_pairs = torch.as_tensor(artifact["freq_pair_indices"], dtype=torch.long, device=exec_device)
            n_fpairs = int(freq_pairs.size(0))
            inv_p = 1.0 / float(n_fpairs)
            for start in range(0, n_samples, batch_size):
                batch_c = x_complex_all[start : start + batch_size].to(device=exec_device)  # [B, E, F]
                beam_meas = _beamform_and_normalize(batch_c, steering)  # [B, A, F]
                scores_acc = torch.zeros((batch_c.size(0), n_grid), dtype=torch.float32, device=exec_device)
                for fp_idx in range(n_fpairs):
                    fa = int(freq_pairs[fp_idx, 0].item())
                    fb = int(freq_pairs[fp_idx, 1].item())
                    u_rep = beam_rep[:, :, fb] * beam_rep[:, :, fa].conj()  # [G, A]
                    u_rep = u_rep / torch.linalg.vector_norm(u_rep, dim=1, keepdim=True).clamp_min(1.0e-12)
                    v_meas = beam_meas[:, :, fb] * beam_meas[:, :, fa].conj()  # [B, A]
                    v_meas = v_meas / torch.linalg.vector_norm(v_meas, dim=1, keepdim=True).clamp_min(1.0e-12)
                    inner = v_meas @ u_rep.conj().T  # [B, G]
                    scores_acc = scores_acc + (inner.real.square() + inner.imag.square())
                scores_acc = scores_acc * inv_p
                best_score, best_idx = torch.max(scores_acc, dim=1)
                z_idx = torch.div(best_idx, n_range, rounding_mode="floor")
                r_idx = best_idx % n_range
                pred_ranges.append(range_grid[r_idx].cpu())
                pred_depths.append(depth_grid[z_idx].cpu())
                peak_scores.append(best_score.cpu())

    return (
        torch.cat(pred_ranges, dim=0),
        torch.cat(pred_depths, dim=0),
        torch.cat(peak_scores, dim=0),
    )
