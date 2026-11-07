"""Self-contained Sturm-Liouville normal-mode acoustic field solver for MFP.

Discretizes the depth-separated modal equation

    rho(z) d/dz(1/rho(z) dPsi/dz) + (omega^2 / c(z)^2 - kr^2) Psi = 0

on an interface-aligned grid using the dispersion-minimizing 4th-order mixed
(50% consistent + 50% lumped) 1-D finite-element mass/stiffness formulation,
which enforces exact continuity of Psi and (1/rho) dPsi/dz across arbitrary
density jumps without external compiled binaries or scipy.
"""
from __future__ import annotations

from dataclasses import dataclass
import math

import numpy as np
import torch

from scripts.network_training.mfp.env_parser import (
    WaveguideEnv,
    attenuation_np_per_m,
    water_sound_speed_profile,
)


@dataclass(frozen=True)
class ModalSet:
    freq_hz: float
    kr_real_m_inv: np.ndarray
    kr_alpha_np_m: np.ndarray
    z_grid_m: np.ndarray
    psi: np.ndarray
    rho_grid_g_cm3: np.ndarray

    @property
    def num_modes(self) -> int:
        return int(self.kr_real_m_inv.shape[0])


@dataclass(frozen=True)
class _AssembledMesh:
    z_grid_m: np.ndarray
    elem_left_idx: np.ndarray
    elem_right_idx: np.ndarray
    elem_h_m: np.ndarray
    elem_cp_q: np.ndarray
    elem_rho_q: np.ndarray
    elem_atten_q: np.ndarray
    node_rho_water: np.ndarray
    active_node_indices: np.ndarray
    stiffness_active: torch.Tensor
    mass_chol_active: torch.Tensor
    mass_active: np.ndarray


def _build_mesh(
    env: WaveguideEnv,
    *,
    max_freq_hz: float,
    min_freq_hz: float,
    points_per_wavelength: float = 20.0,
) -> _AssembledMesh:
    c_min = min(float(np.min(layer.cp_m_s)) for layer in env.layers)
    min_wavelength_m = c_min / max(float(max_freq_hz), 1.0)
    fine_step_m = min(0.5, min_wavelength_m / max(points_per_wavelength, 8.0))
    fine_step_m = max(fine_step_m, 0.08)

    c_cut = float(env.c_high_m_s)
    if env.halfspace.bc_opt == "A":
        c_cut = min(c_cut, float(env.halfspace.cp_m_s) * 0.9999)

    node_z: list[np.ndarray] = [np.asarray([0.0], dtype=np.float64)]
    elem_cp_rows: list[np.ndarray] = []
    elem_rho_rows: list[np.ndarray] = []
    elem_atten_rows: list[np.ndarray] = []

    xi_minus = 0.5 - 0.5 / math.sqrt(3.0)
    xi_plus = 0.5 + 0.5 / math.sqrt(3.0)

    for layer in env.layers:
        layer_min_cp = float(np.min(layer.cp_m_s))
        if layer_min_cp <= c_cut * 1.02:
            # Propagating or weakly evanescent layer: uniform fine mesh preserving profile knots.
            knots = layer.z_m
            z_segments: list[np.ndarray] = []
            for seg_idx in range(len(knots) - 1):
                z0 = float(knots[seg_idx])
                z1 = float(knots[seg_idx + 1])
                n_sub = max(1, int(math.ceil((z1 - z0) / fine_step_m)))
                z_segments.append(np.linspace(z0, z1, n_sub + 1, dtype=np.float64)[1:])
            layer_z = np.concatenate(z_segments)
        else:
            # Purely evanescent sub-bottom layer: geometrically stretched mesh from fine_step_m.
            span = layer.bottom_depth_m - layer.top_depth_m
            steps: list[float] = []
            cur = layer.top_depth_m
            dz = fine_step_m
            while cur + dz < layer.bottom_depth_m - 1.0e-9:
                cur += dz
                steps.append(cur)
                dz = min(8.0, dz * 1.06)
            steps.append(layer.bottom_depth_m)
            layer_z = np.asarray(steps, dtype=np.float64)

        prev_z = node_z[-1][-1]
        full_layer_z = np.concatenate(([prev_z], layer_z))
        z_q = np.stack(
            [
                full_layer_z[:-1] + xi_minus * np.diff(full_layer_z),
                full_layer_z[:-1] + xi_plus * np.diff(full_layer_z),
            ],
            axis=1,
        )
        elem_cp_rows.append(np.interp(z_q, layer.z_m, layer.cp_m_s))
        elem_rho_rows.append(np.interp(z_q, layer.z_m, layer.rho_g_cm3))
        elem_atten_rows.append(np.interp(z_q, layer.z_m, layer.atten_p))
        node_z.append(layer_z)

    # Evanescent acoustic halfspace buffer when bc_opt == 'A' so modes with phase speed
    # near c_high decay smoothly to zero without artificial reflection.
    if env.halfspace.bc_opt == "A":
        hs = env.halfspace
        max_wavelength_m = float(hs.cp_m_s) / max(float(min_freq_hz), 1.0)
        tail_span_m = max(160.0, 10.0 * max_wavelength_m)
        steps = []
        cur = env.waveguide_bottom_m
        dz = fine_step_m
        target = cur + tail_span_m
        while cur + dz < target - 1.0e-9:
            cur += dz
            steps.append(cur)
            dz = min(10.0, dz * 1.07)
        steps.append(target)
        tail_z = np.asarray(steps, dtype=np.float64)
        n_tail = len(tail_z)
        elem_cp_rows.append(np.full((n_tail, 2), float(hs.cp_m_s), dtype=np.float64))
        elem_rho_rows.append(np.full((n_tail, 2), float(hs.rho_g_cm3), dtype=np.float64))
        elem_atten_rows.append(np.full((n_tail, 2), float(hs.atten_p), dtype=np.float64))
        node_z.append(tail_z)

    z_grid = np.concatenate(node_z)
    n_nodes = len(z_grid)
    left_idx = np.arange(n_nodes - 1, dtype=np.int64)
    right_idx = np.arange(1, n_nodes, dtype=np.int64)
    h = np.diff(z_grid)
    cp_q = np.concatenate(elem_cp_rows, axis=0)
    rho_q = np.concatenate(elem_rho_rows, axis=0)
    atten_q = np.concatenate(elem_atten_rows, axis=0)

    # 2-point Gauss-Legendre weights on [0, 1] are (0.5, 0.5)
    inv_rho_q = 1.0 / rho_q
    phi0_q = np.asarray([1.0 - xi_minus, 1.0 - xi_plus], dtype=np.float64)
    phi1_q = np.asarray([xi_minus, xi_plus], dtype=np.float64)

    # Stiffness K_e = (int (1/rho) dz) / h^2 * [[1, -1], [-1, 1]]
    int_inv_rho = 0.5 * h * np.sum(inv_rho_q, axis=1)
    k_coeff = int_inv_rho / (h * h)

    stiffness = np.zeros((n_nodes, n_nodes), dtype=np.float64)
    np.add.at(stiffness, (left_idx, left_idx), k_coeff)
    np.add.at(stiffness, (right_idx, right_idx), k_coeff)
    np.add.at(stiffness, (left_idx, right_idx), -k_coeff)
    np.add.at(stiffness, (right_idx, left_idx), -k_coeff)

    # 4th-order dispersion-minimizing mixed mass: 0.5 * consistent + 0.5 * lumped
    m00_cons = 0.5 * h * np.sum(inv_rho_q * (phi0_q[None, :] ** 2), axis=1)
    m11_cons = 0.5 * h * np.sum(inv_rho_q * (phi1_q[None, :] ** 2), axis=1)
    m01_cons = 0.5 * h * np.sum(inv_rho_q * (phi0_q * phi1_q)[None, :], axis=1)
    m00_lump = 0.5 * h * np.sum(inv_rho_q * phi0_q[None, :], axis=1)
    m11_lump = 0.5 * h * np.sum(inv_rho_q * phi1_q[None, :], axis=1)

    m00 = 0.5 * (m00_cons + m00_lump)
    m11 = 0.5 * (m11_cons + m11_lump)
    m01 = 0.5 * m01_cons

    mass = np.zeros((n_nodes, n_nodes), dtype=np.float64)
    np.add.at(mass, (left_idx, left_idx), m00)
    np.add.at(mass, (right_idx, right_idx), m11)
    np.add.at(mass, (left_idx, right_idx), m01)
    np.add.at(mass, (right_idx, left_idx), m01)

    start_node = 1 if env.top_bc == "V" else 0
    stop_node = n_nodes - 1 if env.halfspace.bc_opt in {"A", "V"} else n_nodes
    active = np.arange(start_node, stop_node, dtype=np.int64)

    mass_active = mass[np.ix_(active, active)]
    stiff_active = stiffness[np.ix_(active, active)]
    chol = torch.linalg.cholesky(torch.from_numpy(mass_active))

    water = env.layers[0]
    node_rho = np.interp(z_grid, water.z_m, water.rho_g_cm3)

    return _AssembledMesh(
        z_grid_m=z_grid,
        elem_left_idx=left_idx,
        elem_right_idx=right_idx,
        elem_h_m=h,
        elem_cp_q=cp_q,
        elem_rho_q=rho_q,
        elem_atten_q=atten_q,
        node_rho_water=node_rho,
        active_node_indices=active,
        stiffness_active=torch.from_numpy(stiff_active),
        mass_chol_active=chol,
        mass_active=mass_active,
    )


def solve_normal_modes(
    env: WaveguideEnv,
    frequencies_hz: np.ndarray | list[float],
    *,
    points_per_wavelength: float = 20.0,
    device: torch.device | str = "cpu",
) -> list[ModalSet]:
    freqs = np.asarray(frequencies_hz, dtype=np.float64)
    if freqs.ndim != 1 or freqs.size == 0 or np.any(~np.isfinite(freqs)) or np.any(freqs <= 0.0):
        raise ValueError("frequencies_hz must be a 1-D array of positive finite frequencies.")

    mesh = _build_mesh(
        env,
        max_freq_hz=float(np.max(freqs)),
        min_freq_hz=float(np.min(freqs)),
        points_per_wavelength=points_per_wavelength,
    )
    n_nodes = len(mesh.z_grid_m)
    active = mesh.active_node_indices
    n_active = len(active)

    xi_minus = 0.5 - 0.5 / math.sqrt(3.0)
    xi_plus = 0.5 + 0.5 / math.sqrt(3.0)
    phi0_q = np.asarray([1.0 - xi_minus, 1.0 - xi_plus], dtype=np.float64)
    phi1_q = np.asarray([xi_minus, xi_plus], dtype=np.float64)

    inv_rho_c2_q = 1.0 / (mesh.elem_rho_q * (mesh.elem_cp_q ** 2))
    w00_cons = 0.5 * mesh.elem_h_m * np.sum(inv_rho_c2_q * (phi0_q[None, :] ** 2), axis=1)
    w11_cons = 0.5 * mesh.elem_h_m * np.sum(inv_rho_c2_q * (phi1_q[None, :] ** 2), axis=1)
    w01_cons = 0.5 * mesh.elem_h_m * np.sum(inv_rho_c2_q * (phi0_q * phi1_q)[None, :], axis=1)
    w00_lump = 0.5 * mesh.elem_h_m * np.sum(inv_rho_c2_q * phi0_q[None, :], axis=1)
    w11_lump = 0.5 * mesh.elem_h_m * np.sum(inv_rho_c2_q * phi1_q[None, :], axis=1)

    w00 = 0.5 * (w00_cons + w00_lump)
    w11 = 0.5 * (w11_cons + w11_lump)
    w01 = 0.5 * w01_cons

    potential_unit = np.zeros((n_nodes, n_nodes), dtype=np.float64)
    np.add.at(potential_unit, (mesh.elem_left_idx, mesh.elem_left_idx), w00)
    np.add.at(potential_unit, (mesh.elem_right_idx, mesh.elem_right_idx), w11)
    np.add.at(potential_unit, (mesh.elem_left_idx, mesh.elem_right_idx), w01)
    np.add.at(potential_unit, (mesh.elem_right_idx, mesh.elem_left_idx), w01)
    potential_active = torch.from_numpy(potential_unit[np.ix_(active, active)])

    exec_device = torch.device(device)
    chol = mesh.mass_chol_active.to(device=exec_device, dtype=torch.float64)
    pot = potential_active.to(device=exec_device, dtype=torch.float64)
    stiff = mesh.stiffness_active.to(device=exec_device, dtype=torch.float64)
    eye = torch.eye(n_active, device=exec_device, dtype=torch.float64)
    inv_chol = torch.linalg.solve_triangular(chol, eye, upper=False)

    c_min = min(float(np.min(layer.cp_m_s)) for layer in env.layers)
    c_low_eff = float(env.c_low_m_s) if env.c_low_m_s > 0.0 else 0.95 * c_min
    c_high_eff = float(env.c_high_m_s)
    if env.halfspace.bc_opt == "A":
        c_high_eff = min(c_high_eff, float(env.halfspace.cp_m_s) * 0.999999)

    modal_sets: list[ModalSet] = []
    for freq_hz in freqs.tolist():
        omega = 2.0 * math.pi * float(freq_hz)
        operator = (omega * omega) * pot - stiff
        sym_op = inv_chol @ operator @ inv_chol.T
        sym_op = 0.5 * (sym_op + sym_op.T)
        eigvals, eigvecs = torch.linalg.eigh(sym_op)

        kr_sq = eigvals.detach().cpu().numpy()
        kr_min = omega / c_high_eff
        kr_max = omega / c_low_eff
        keep = np.flatnonzero((kr_sq >= kr_min * kr_min) & (kr_sq <= kr_max * kr_max) & (kr_sq > 0.0))
        if keep.size == 0:
            modal_sets.append(
                ModalSet(
                    freq_hz=float(freq_hz),
                    kr_real_m_inv=np.zeros((0,), dtype=np.float64),
                    kr_alpha_np_m=np.zeros((0,), dtype=np.float64),
                    z_grid_m=mesh.z_grid_m,
                    psi=np.zeros((n_nodes, 0), dtype=np.float64),
                    rho_grid_g_cm3=mesh.node_rho_water,
                )
            )
            continue

        # Sort descending in kr (mode 1 has largest horizontal wavenumber / lowest phase speed).
        keep = keep[np.argsort(-kr_sq[keep])]
        phi_keep = eigvecs[:, torch.from_numpy(keep).to(exec_device)]
        psi_active = torch.linalg.solve_triangular(chol.T, phi_keep, upper=True).detach().cpu().numpy()

        psi_full = np.zeros((n_nodes, keep.size), dtype=np.float64)
        psi_full[active, :] = psi_active
        # Canonical sign: first significant lobe in water column positive.
        for m in range(keep.size):
            peak_idx = int(np.argmax(np.abs(psi_full[:, m])))
            if psi_full[peak_idx, m] < 0.0:
                psi_full[:, m] = -psi_full[:, m]

        kr_real = np.sqrt(kr_sq[keep])
        beta_q = attenuation_np_per_m(
            mesh.elem_atten_q,
            cp_m_s=mesh.elem_cp_q,
            freq_hz=float(freq_hz),
            atten_unit=env.atten_unit,
        )
        if np.any(beta_q > 0.0):
            psi_left = psi_full[mesh.elem_left_idx, :]
            psi_right = psi_full[mesh.elem_right_idx, :]
            psi_q0 = phi0_q[0] * psi_left + phi1_q[0] * psi_right
            psi_q1 = phi0_q[1] * psi_left + phi1_q[1] * psi_right
            weight_q0 = (omega / mesh.elem_cp_q[:, 0]) * beta_q[:, 0] / mesh.elem_rho_q[:, 0]
            weight_q1 = (omega / mesh.elem_cp_q[:, 1]) * beta_q[:, 1] / mesh.elem_rho_q[:, 1]
            integrand = 0.5 * mesh.elem_h_m[:, None] * (
                weight_q0[:, None] * (psi_q0 ** 2) + weight_q1[:, None] * (psi_q1 ** 2)
            )
            kr_alpha = np.sum(integrand, axis=0) / np.maximum(kr_real, 1.0e-12)
        else:
            kr_alpha = np.zeros_like(kr_real)

        modal_sets.append(
            ModalSet(
                freq_hz=float(freq_hz),
                kr_real_m_inv=kr_real,
                kr_alpha_np_m=np.maximum(kr_alpha, 0.0),
                z_grid_m=mesh.z_grid_m,
                psi=psi_full,
                rho_grid_g_cm3=mesh.node_rho_water,
            )
        )
    return modal_sets


def _interp_modes(z_grid: np.ndarray, psi: np.ndarray, target_depths_m: np.ndarray) -> np.ndarray:
    if psi.shape[1] == 0:
        return np.zeros((len(target_depths_m), 0), dtype=np.float64)
    idx_hi = np.searchsorted(z_grid, target_depths_m, side="right")
    idx_hi = np.clip(idx_hi, 1, len(z_grid) - 1)
    idx_lo = idx_hi - 1
    z_lo = z_grid[idx_lo]
    z_hi = z_grid[idx_hi]
    alpha = ((target_depths_m - z_lo) / np.maximum(z_hi - z_lo, 1.0e-12))[:, None]
    return (1.0 - alpha) * psi[idx_lo, :] + alpha * psi[idx_hi, :]


def compute_replica_field(
    modal_sets: list[ModalSet],
    *,
    source_depths_m: np.ndarray,
    ranges_km: np.ndarray,
    receiver_depths_m: np.ndarray,
) -> np.ndarray:
    """Compute complex pressure replica p(z_s, r, e, f) matching `np.fft.fft` (`e^{+i omega t}`).

    Returns complex64 array of shape `[N_depth, N_range, N_elem, N_freq]`.
    """
    src_depths = np.asarray(source_depths_m, dtype=np.float64)
    ranges_m = np.asarray(ranges_km, dtype=np.float64) * 1000.0
    rec_depths = np.asarray(receiver_depths_m, dtype=np.float64)
    if np.any(ranges_m <= 0.0):
        raise ValueError("MFP search ranges_km must be strictly positive.")

    n_depth = len(src_depths)
    n_range = len(ranges_m)
    n_elem = len(rec_depths)
    n_freq = len(modal_sets)
    replica = np.zeros((n_depth, n_range, n_elem, n_freq), dtype=np.complex128)
    prefactor_const = 1j * np.exp(1j * math.pi / 4.0) * math.sqrt(2.0 * math.pi)

    for f_idx, modal in enumerate(modal_sets):
        if modal.num_modes == 0:
            continue
        psi_src = _interp_modes(modal.z_grid_m, modal.psi, src_depths)  # [N_z, M]
        psi_rec = _interp_modes(modal.z_grid_m, modal.psi, rec_depths)  # [E, M]
        rho_src = np.interp(src_depths, modal.z_grid_m, modal.rho_grid_g_cm3)[:, None]  # [N_z, 1]

        krm = modal.kr_real_m_inv - 1j * modal.kr_alpha_np_m  # [M]
        kr_r = krm[:, None] * ranges_m[None, :]  # [M, N_r]
        hankel_asym = np.exp(-1j * kr_r) / np.sqrt(kr_r)  # [M, N_r]

        # [N_z, M] x [E, M] x [M, N_r] -> [N_z, N_r, E]
        field_f = (prefactor_const / rho_src[:, :, None]) * np.einsum(
            "zm,em,mr->zre", psi_src, psi_rec, hankel_asym, optimize=True
        )
        replica[:, :, :, f_idx] = field_f

    return replica.astype(np.complex64)


def steering_delays_from_ssp(
    theta_rad: np.ndarray,
    array_depths_m: np.ndarray,
    env: WaveguideEnv,
) -> np.ndarray:
    """Compute ray-refraction steering delays `[E, N_theta]` from `.env` water SSP."""
    theta = np.asarray(theta_rad, dtype=np.float64)
    rec_depths = np.asarray(array_depths_m, dtype=np.float64)
    prof_z, prof_c = water_sound_speed_profile(env)
    req_depth = max(float(np.max(rec_depths)), float(np.max(prof_z)))
    dense_z_parts: list[np.ndarray] = [np.asarray([float(prof_z[0])], dtype=np.float64)]
    for idx in range(len(prof_z) - 1):
        z0_k = float(prof_z[idx])
        z1_k = float(prof_z[idx + 1])
        n_sub = max(1, int(math.ceil((z1_k - z0_k) / 0.5)))
        dense_z_parts.append(np.linspace(z0_k, z1_k, n_sub + 1, dtype=np.float64)[1:])
    prof_z_dense = np.concatenate(dense_z_parts)
    if float(prof_z_dense[-1]) < req_depth:
        extra = np.arange(float(prof_z_dense[-1]) + 0.5, req_depth + 0.5, 0.5, dtype=np.float64)
        prof_z_dense = np.concatenate([prof_z_dense, extra])
    prof_c_dense = np.interp(prof_z_dense, prof_z, prof_c)

    min_idx = int(np.argmin(prof_c_dense))
    c0 = float(prof_c_dense[min_idx])
    z0 = float(prof_z_dense[min_idx])
    plane = ((rec_depths - z0) / c0)[:, None] * np.sin(theta)[None, :]
    delays = np.zeros_like(plane)

    for a_idx, angle in enumerate(theta):
        if abs(math.sin(float(angle))) < 1.0e-15:
            delays[:, a_idx] = 0.0
            continue
        ray_param = (math.cos(float(angle)) ** 2) / (c0 * c0)
        fallback = False
        for e_idx, depth in enumerate(rec_depths):
            lo, hi = min(z0, float(depth)), max(z0, float(depth))
            if hi - lo <= 1.0e-12:
                delays[e_idx, a_idx] = 0.0
                continue
            interior = prof_z_dense[(prof_z_dense > lo + 1.0e-12) & (prof_z_dense < hi - 1.0e-12)]
            z_seg = np.concatenate(([lo], interior, [hi]))
            c_seg = np.interp(z_seg, prof_z_dense, prof_c_dense)
            integrand = 1.0 / (c_seg * c_seg) - ray_param
            if np.any(integrand < -1.0e-15) or not np.all(np.isfinite(integrand)):
                fallback = True
                break
            integrand = np.maximum(integrand, 0.0)
            sign = math.copysign(1.0, math.sin(float(angle))) * (1.0 if float(depth) >= z0 else -1.0)
            delays[e_idx, a_idx] = sign * float(np.trapezoid(np.sqrt(integrand), z_seg))
        if fallback or np.any(np.isnan(delays[:, a_idx])):
            delays[:, a_idx] = plane[:, a_idx]
    return delays
