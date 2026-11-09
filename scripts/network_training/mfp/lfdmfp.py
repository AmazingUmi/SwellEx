"""Song et al. (2024), Eqs. (3), (5), (11), and (15), on pressure snapshots.

The paper specifies one frequency pair and one pressure spectrum. This project's
explicit extension computes the scalar Eq. (11) cost separately for every
synchronous snapshot and predeclared frequency pair, then averages those costs.
Neither covariance averaging before the cross-frequency operation nor coherent
averaging of snapshots is used. Full-water-column open Gauss-Legendre
quadrature replaces the depth integral.
Preintegrated sensor-space operators preserve the complex amplitude formula.
The pressure-release surface is excluded from sampling, preserving its removable
normalized-field limit; convergence is checked independently of pressure/labels.
Auxiliary depth is a separate Bartlett
estimate at the selected range, averaged over the same snapshots/used frequencies.
That multi-frequency depth aggregation is also a project adaptation of Eq. (15).
"""
from __future__ import annotations

import math

import torch

from scripts.network_training.mfp.quadrature import (
    RULE, ORDER, CONVERGENCE_METRIC, REQUIRED_CONSECUTIVE_PASSES,
    composite_gauss_legendre, validate_integration_parameters,
)


ALGORITHM_VERSION = "song2024_eq3_5_11_pressure_gl8_operators_v2"
INPUT_REPRESENTATION = "synchronous_complex_pressure_snapshots"
AGGREGATION = "mean_scalar_cost_over_snapshots_and_frequency_pairs"


def trapezoid_weights(depths: torch.Tensor) -> torch.Tensor:
    """Audit-only legacy comparator; production artifacts require open GL8."""
    if depths.ndim != 1 or depths.numel() < 2 or not bool(torch.isfinite(depths).all()):
        raise ValueError("LFDMFP depth integration requires at least two finite nodes.")
    delta = depths[1:] - depths[:-1]
    if not bool((delta > 0).all()):
        raise ValueError("LFDMFP integration depths must strictly increase.")
    weights = torch.zeros_like(depths)
    weights[:-1] += delta / 2
    weights[1:] += delta / 2
    return weights


def validate_lfd_artifact(artifact: dict[str, object]) -> None:
    if artifact.get("algorithm_version") != ALGORITHM_VERSION:
        raise ValueError("Legacy or unknown LFDMFP artifact: rebuild the converged pressure-based Song 2024 reference.")
    if artifact.get("input_representation") != INPUT_REPRESENTATION:
        raise ValueError("LFDMFP artifact must declare synchronous pressure input.")
    if artifact.get("lfd_aggregation") != AGGREGATION:
        raise ValueError("LFDMFP artifact aggregation contract mismatch.")
    required = ("integration_depth_grid_m", "integration_weights_m", "lfd_auto_operators",
                "lfd_cross_operators", "lfd_used_frequency_indices", "lfd_quadrature",
                "lfd_quadrature_differences", "unit_replica")
    if any(name not in artifact for name in required):
        raise ValueError("LFDMFP artifact missing converged full-column quadrature or pressure operators.")
    bottom = float(artifact["water_bottom_m"])
    q = artifact["lfd_quadrature"]
    if not isinstance(q, dict):
        raise ValueError("LFDMFP quadrature contract must be a dictionary.")
    validate_integration_parameters(q.get("initial_max_cell_m", math.nan), q.get("rtol", math.nan),
                                    q.get("max_refinements", 0))
    if (not math.isfinite(bottom) or bottom <= 0 or q.get("interval_m") != [0.0, bottom]
            or q.get("rule") != RULE or q.get("order") != ORDER
            or q.get("metric") != CONVERGENCE_METRIC or q.get("matrix_norm") != "frobenius"
            or q.get("operator_dtype") != "complex128" or q.get("status") != "passed"
            or q.get("coverage") != "all_ranges_frequencies_and_pairs"
            or q.get("continuous_error_bound_claimed") is not False
            or q.get("required_consecutive_passes") != REQUIRED_CONSECUTIVE_PASSES):
        raise ValueError("LFDMFP quadrature contract must cover the full water column with a passed operator convergence gate.")
    refinement = q.get("refinement")
    base_cells = max(1, math.ceil(bottom / q["initial_max_cell_m"]))
    if (type(refinement) is not int or not 2 <= refinement <= q["max_refinements"]
            or q.get("initial_num_cells") != base_cells or q.get("num_cells") != base_cells * 2 ** refinement):
        raise ValueError("LFDMFP quadrature refinement metadata mismatch.")
    expected_z, expected_w = composite_gauss_legendre(bottom, q["num_cells"])
    z = torch.as_tensor(artifact["integration_depth_grid_m"]).cpu()
    weights = torch.as_tensor(artifact["integration_weights_m"]).cpu()
    if (z.dtype != torch.float64 or weights.dtype != torch.float64 or z.shape != expected_z.shape
            or weights.shape != expected_w.shape or not torch.allclose(z, expected_z, rtol=0, atol=1e-12)
            or not torch.allclose(weights, expected_w, rtol=0, atol=1e-12)):
        raise ValueError("LFDMFP quadrature nodes/weights disagree with the declared full water column rule.")
    n_range = len(artifact["range_grid_km"])
    n_elem = len(artifact["receiver_depths_m"])
    n_freq = len(artifact["frequencies_hz"])
    replica = torch.as_tensor(artifact["unit_replica"])
    if (replica.shape != (len(artifact["depth_grid_m"]), n_range, n_elem, n_freq)
            or not replica.is_complex() or not bool(torch.isfinite(replica).all())):
        raise ValueError("LFDMFP auxiliary depth replica has invalid shape or values.")
    pairs = torch.as_tensor(artifact["freq_pair_indices"])
    if pairs.ndim != 2 or pairs.size(0) == 0 or pairs.size(1) != 2 or pairs.dtype != torch.int64:
        raise ValueError("LFDMFP artifact requires nonempty int64 frequency pairs.")
    if not bool(((pairs[:, 0] >= 0) & (pairs[:, 0] < pairs[:, 1]) & (pairs[:, 1] < n_freq)).all()):
        raise ValueError("LFDMFP artifact frequency pair indices are invalid.")
    freq = torch.as_tensor(artifact["frequencies_hz"], device=pairs.device)
    delta = freq[pairs[:, 1]] - freq[pairs[:, 0]]
    if not bool(((delta > 0) & (delta <= float(artifact["lfd_max_delta_freq_hz"]) + 1e-5)).all()):
        raise ValueError("LFDMFP artifact pairs violate the declared frequency difference limit.")
    used = torch.as_tensor(artifact["lfd_used_frequency_indices"])
    if used.dtype != torch.int64 or not torch.equal(used.cpu(), torch.unique(pairs).cpu()):
        raise ValueError("LFDMFP compact operator frequency axes mismatch.")
    for name, count in (("lfd_auto_operators", len(used)), ("lfd_cross_operators", len(pairs))):
        op = torch.as_tensor(artifact[name])
        if op.shape != (n_range, count, n_elem, n_elem) or op.dtype != torch.complex128 or not bool(torch.isfinite(op).all()):
            raise ValueError(f"LFDMFP artifact {name} has invalid shape, dtype, or values.")
    history, differences = q.get("history", []), artifact["lfd_quadrature_differences"]
    if len(history) != refinement + 1 or len(differences) != refinement:
        raise ValueError("LFDMFP quadrature missing refinement evidence.")
    compact_pairs = torch.searchsorted(used.cpu(), pairs.cpu())
    for index, (entry, evidence) in enumerate(zip(history[1:], differences), start=1):
        da = torch.as_tensor(evidence["auto_frobenius_difference_m"])
        dc = torch.as_tensor(evidence["cross_frobenius_difference_m"])
        bound = torch.as_tensor(evidence["pair_cost_difference_bound_m"])
        if (da.shape != (n_range, len(used)) or dc.shape != (n_range, len(pairs)) or bound.shape != dc.shape
                or any(not bool(torch.isfinite(x).all()) or not bool((x >= 0).all()) for x in (da, dc, bound))):
            raise ValueError("LFDMFP quadrature operator-difference evidence shape/value mismatch.")
        expected_bound = 2 * dc + da[:, compact_pairs[:, 0]] + da[:, compact_pairs[:, 1]]
        relative_bound = float(bound.max()) / bottom
        if (entry.get("refinement") != index or evidence.get("refinement") != index
                or entry.get("num_cells") != base_cells * 2 ** index
                or not torch.allclose(bound, expected_bound, rtol=1e-12, atol=1e-12)
                or not math.isclose(entry.get("max_relative_pair_cost_difference_bound", math.nan), relative_bound, rel_tol=1e-12, abs_tol=1e-15)
                or entry.get("passed") != (relative_bound <= q["rtol"])):
            raise ValueError("LFDMFP quadrature convergence evidence mismatch.")
    if not all(entry["passed"] for entry in history[-REQUIRED_CONSECUTIVE_PASSES:]):
        raise ValueError("LFDMFP quadrature requires two successive passing comparisons.")


def cost_from_ambiguities(
    ambiguity: torch.Tensor, weights: torch.Tensor, pairs: torch.Tensor,
) -> torch.Tensor:
    """Eq. (11), then project adaptation: mean costs over S and frequency pairs.

    ``ambiguity`` is complex [B,S,Z,R,F]; result is real [B,R]. The modulus
    follows depth summation, not each depth product. Autospectra are never
    multiplied together as in the retired Hadamard-covariance implementation.
    """
    w = weights[None, None, :, None]
    cost = torch.zeros((ambiguity.size(0), ambiguity.size(3)), dtype=ambiguity.real.dtype, device=ambiguity.device)
    for fa, fb in pairs.tolist():
        ea, eb = ambiguity[..., fa], ambiguity[..., fb]
        cross = ((eb * ea.conj()) * w).sum(dim=2).abs()
        auto_a = (ea.abs().square() * w).sum(dim=2)
        auto_b = (eb.abs().square() * w).sum(dim=2)
        cost += (2 * cross - auto_a - auto_b).abs().mean(dim=1)
    return cost / pairs.size(0)


def cost_from_operators(
    pressure: torch.Tensor, auto: torch.Tensor, cross: torch.Tensor, pairs: torch.Tensor,
) -> torch.Tensor:
    """Exactly factor Eq. (11), preserving the per-snapshot scalar modulus.

    Unit pressure [B,S,E,F]; A[R,F,E,E], C[R,P,E,E]; output [B,R].
    C_ab=u_a u_b^H gives p_a^H C_ab p_b=integral E_b E_a*.
    """
    p = pressure.to(auto.dtype)
    pair_index = pairs.to(p.device)
    autos = torch.einsum("bsef,rfed,bsdf->bsrf", p.conj(), auto, p).real
    a, b = pair_index[:, 0], pair_index[:, 1]
    cross_values = torch.einsum("bsep,rped,bsdp->bsrp", p[..., a].conj(), cross, p[..., b]).abs()
    return (2 * cross_values - autos[..., a] - autos[..., b]).abs().mean(dim=(1, 3))


@torch.no_grad()
def predict_lfdmfp(
    artifact: dict[str, object], pressure: torch.Tensor, *, batch_size: int, device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Return range, auxiliary depth, and negative minimum (unnormalized) cost."""
    validate_lfd_artifact(artifact)
    if type(batch_size) is not int or batch_size <= 0:
        raise ValueError("LFDMFP batch_size must be positive.")
    if pressure.ndim != 4 or not pressure.is_complex() or not bool(torch.isfinite(pressure).all()):
        raise ValueError("LFDMFP pressure must be finite complex [sample,snapshot,element,frequency].")
    pairs = torch.as_tensor(artifact["freq_pair_indices"], dtype=torch.int64).cpu()
    used = torch.as_tensor(artifact["lfd_used_frequency_indices"], dtype=torch.int64).cpu()
    compact_pairs = torch.searchsorted(used, pairs)
    auto = torch.as_tensor(artifact["lfd_auto_operators"], device=device)
    cross = torch.as_tensor(artifact["lfd_cross_operators"], device=device)
    depth_replica = torch.as_tensor(artifact["unit_replica"], device=device)[..., used.to(device)].to(auto.dtype)
    n_range, n_freq, n_elem, _ = auto.shape
    if pressure.size(0) < 1 or pressure.size(1) < 1 or pressure.size(2) != n_elem or pressure.size(3) != len(artifact["frequencies_hz"]):
        raise ValueError("LFDMFP pressure shape disagrees with artifact physical axes.")
    ranges = torch.as_tensor(artifact["range_grid_km"], device=device)
    depths = torch.as_tensor(artifact["depth_grid_m"], device=device)
    outputs: list[list[torch.Tensor]] = [[], [], []]
    effective_batch = min(batch_size, 32)
    range_chunk = max(1, min(n_range, 2_000_000 // (effective_batch * pressure.size(1) * len(pairs))))
    for start in range(0, pressure.size(0), effective_batch):
        p = pressure[start:start + effective_batch].to(device=device, dtype=auto.dtype)[..., used.to(device)]
        norms = torch.linalg.vector_norm(p, dim=2, keepdim=True)
        if not bool(torch.isfinite(norms).all()) or not bool((norms > 0).all()):
            raise ValueError("LFDMFP selected frequencies contain a zero-power or nonfinite-norm pressure snapshot.")
        p = p / norms
        costs = [cost_from_operators(p, auto[r:r + range_chunk], cross[r:r + range_chunk], compact_pairs)
                 for r in range(0, n_range, range_chunk)]
        cost = torch.cat(costs, dim=1)
        if not bool(torch.isfinite(cost).all()):
            raise ValueError("LFDMFP cost is nonfinite.")
        minimum, r_idx = cost.min(dim=1)
        at_range = depth_replica[:, r_idx].permute(1, 0, 2, 3)
        depth_e = torch.einsum("bsef,bzef->bszf", p, at_range.conj())
        z_idx = depth_e.abs().square().mean(dim=(1, 3)).argmax(dim=1)
        for store, value in zip(outputs, (ranges[r_idx], depths[z_idx], -minimum)):
            store.append(value.cpu())
    return tuple(torch.cat(values) for values in outputs)
