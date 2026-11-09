"""Pressure-independent full-column quadrature and LFDMFP operator integration.

The convergence certificate compares discrete rules on the *same* modal field.
It bounds their cost difference for arbitrary unit pressure, not the unknown
continuous-integral error or environmental/model error.
"""
from __future__ import annotations

import math
from collections.abc import Callable

import numpy as np
import torch


RULE = "composite_gauss_legendre_open_8"
ORDER = 8
CONVERGENCE_METRIC = "max_pair_unit_pressure_cost_difference_bound_over_water_depth"
REQUIRED_CONSECUTIVE_PASSES = 2
FIELD_ELEMENT_BUDGET = 4_000_000


def validate_integration_parameters(max_cell_m: float, rtol: float, max_refinements: int) -> None:
    if not math.isfinite(max_cell_m) or max_cell_m <= 0:
        raise ValueError("LFDMFP integration max_cell_m must be finite and positive.")
    if not math.isfinite(rtol) or not 0 < rtol < 1:
        raise ValueError("LFDMFP integration rtol must be finite and in (0,1).")
    if type(max_refinements) is not int or not REQUIRED_CONSECUTIVE_PASSES <= max_refinements <= 8:
        raise ValueError("LFDMFP integration max_refinements must be an integer in [2,8].")


def composite_gauss_legendre(bottom_m: float, n_cells: int) -> tuple[torch.Tensor, torch.Tensor]:
    """Eight interior nodes per equal cell partitioning exactly [0,H]."""
    if not math.isfinite(bottom_m) or bottom_m <= 0 or type(n_cells) is not int or n_cells < 1:
        raise ValueError("LFDMFP full water column requires finite H > 0 and positive integer cells.")
    x, w = np.polynomial.legendre.leggauss(ORDER)
    edges = np.linspace(0.0, bottom_m, n_cells + 1, dtype=np.float64)
    half = np.diff(edges) / 2
    nodes = ((edges[:-1] + half)[:, None] + half[:, None] * x).reshape(-1)
    weights = (half[:, None] * w).reshape(-1)
    return torch.from_numpy(nodes), torch.from_numpy(weights)


def integrate_operators(
    unit_field: torch.Tensor, weights: torch.Tensor, pairs: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """A_f=integral u_f u_f^H and C_ab=integral u_a u_b^H.

    Field [Z,R,E,F] and weights [Z] produce A[R,F,E,E], C[R,P,E,E].
    Double precision accumulation preserves the convergence comparison.
    """
    u = unit_field.to(torch.complex128)
    w = weights.to(device=u.device, dtype=torch.float64)
    auto = torch.einsum("z,zref,zrdf->rfed", w, u, u.conj())
    # One pair at a time avoids copying two complete Z*R*E*P volumes.
    cross = torch.stack([
        torch.einsum("z,zre,zrd->red", w, u[..., a], u[..., b].conj())
        for a, b in pairs.tolist()
    ], dim=1)
    return auto, cross


def operator_difference(
    old_auto: torch.Tensor, old_cross: torch.Tensor,
    new_auto: torch.Tensor, new_cross: torch.Tensor, pairs: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Conservative Frobenius bound on each range/pair's unit-pressure cost change."""
    da = torch.linalg.matrix_norm(new_auto - old_auto, ord="fro", dim=(-2, -1))
    dc = torch.linalg.matrix_norm(new_cross - old_cross, ord="fro", dim=(-2, -1))
    p = pairs.to(da.device)
    bound = 2 * dc + da[:, p[:, 0]] + da[:, p[:, 1]]
    return da, dc, bound


def build_converged_operators(
    field_factory: Callable[[np.ndarray, slice], np.ndarray | torch.Tensor], *,
    bottom_m: float, n_ranges: int, n_elements: int, n_frequencies: int,
    pairs: torch.Tensor, max_cell_m: float = 2.0, rtol: float = 1e-5,
    max_refinements: int = 6, device: torch.device | str = "cpu",
) -> dict[str, object]:
    """Refine every range/frequency/pair without inspecting observations or labels.

    At least two successive differences must pass. Exceeding the fixed budget
    fails closed. The finest successful operators are retained in complex128.
    Only one range/depth block of raw/normalized fields is resident at a time.
    """
    validate_integration_parameters(max_cell_m, rtol, max_refinements)
    base_cells = max(1, math.ceil(bottom_m / max_cell_m))
    history = []
    differences = []
    previous = None
    consecutive = 0
    field_dtype = None
    for refinement in range(max_refinements + 1):
        n_cells = base_cells * 2 ** refinement
        nodes, weights = composite_gauss_legendre(bottom_m, n_cells)
        # Bound each raw field to ~32 MB complex64; matmul workspaces are separate.
        chunk = max(1, min(n_ranges, FIELD_ELEMENT_BUDGET // (len(nodes) * n_elements * n_frequencies)))
        autos, crosses = [], []
        for start in range(0, n_ranges, chunk):
            stop = min(n_ranges, start + chunk)
            # At very fine rules even one range can exceed the field budget.
            # Depth chunks add operators linearly, without averaging costs.
            depth_chunk = max(1, FIELD_ELEMENT_BUDGET // ((stop - start) * n_elements * n_frequencies))
            auto_sum = cross_sum = None
            for z_start in range(0, len(nodes), depth_chunk):
                z_stop = min(len(nodes), z_start + depth_chunk)
                source_field = torch.as_tensor(field_factory(nodes[z_start:z_stop].numpy(), slice(start, stop)))
                current_dtype = str(source_field.dtype).removeprefix("torch.")
                if not source_field.is_complex() or (field_dtype is not None and field_dtype != current_dtype):
                    raise ValueError("LFDMFP quadrature requires a consistent complex replica dtype.")
                field_dtype = current_dtype
                raw = source_field.to(dtype=torch.complex128, device=device)
                if raw.shape != (z_stop - z_start, stop - start, n_elements, n_frequencies):
                    raise ValueError("LFDMFP quadrature field shape mismatch.")
                norms = torch.linalg.vector_norm(raw, dim=2, keepdim=True)
                if not bool(torch.isfinite(raw).all()) or not bool(torch.isfinite(norms).all()) or not bool((norms > 0).all()):
                    raise ValueError("LFDMFP interior quadrature requires finite nonzero replica vectors.")
                auto, cross = integrate_operators(raw / norms, weights[z_start:z_stop], pairs)
                if auto_sum is None:
                    auto_sum, cross_sum = auto, cross
                else:
                    auto_sum += auto
                    cross_sum += cross
            autos.append(auto_sum.cpu())
            crosses.append(cross_sum.cpu())
        current = (torch.cat(autos), torch.cat(crosses))
        entry = {"refinement": refinement, "num_cells": n_cells, "num_nodes": len(nodes),
                 "cell_width_m": bottom_m / n_cells}
        if previous is not None:
            da, dc, bound = operator_difference(*previous, *current, pairs)
            relative_bound = float(bound.max()) / bottom_m
            passed = relative_bound <= rtol
            consecutive = consecutive + 1 if passed else 0
            entry.update(max_auto_frobenius_difference_m=float(da.max()),
                         max_cross_frobenius_difference_m=float(dc.max()),
                         max_pair_cost_difference_bound_m=float(bound.max()),
                         max_relative_pair_cost_difference_bound=relative_bound,
                         passed=passed)
            differences.append({"refinement": refinement, "auto_frobenius_difference_m": da,
                                "cross_frobenius_difference_m": dc, "pair_cost_difference_bound_m": bound})
        history.append(entry)
        print(f"LFDMFP quadrature: {entry}", flush=True)
        if consecutive >= REQUIRED_CONSECUTIVE_PASSES:
            return {"integration_depth_grid_m": nodes, "integration_weights_m": weights,
                    "lfd_auto_operators": current[0], "lfd_cross_operators": current[1],
                    "lfd_quadrature_differences": differences,
                    "lfd_quadrature": {"rule": RULE, "order": ORDER, "interval_m": [0.0, bottom_m],
                        "initial_max_cell_m": float(max_cell_m), "initial_num_cells": base_cells,
                        "num_cells": n_cells, "refinement": refinement, "rtol": float(rtol),
                        "max_refinements": max_refinements, "required_consecutive_passes": REQUIRED_CONSECUTIVE_PASSES,
                        "metric": CONVERGENCE_METRIC, "matrix_norm": "frobenius", "operator_dtype": "complex128",
                        "field_dtype": field_dtype, "coverage": "all_ranges_frequencies_and_pairs",
                        "status": "passed", "continuous_error_bound_claimed": False, "history": history}}
        previous = current
    raise ValueError(f"LFDMFP quadrature did not converge after {max_refinements} refinements; "
                     f"required two successive relative cost bounds <= {rtol}; history={history}")
