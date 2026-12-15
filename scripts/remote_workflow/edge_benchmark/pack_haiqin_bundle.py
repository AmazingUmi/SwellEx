"""Prepare supplementary reference data and final bundle manifest on haiqin.

Runs strictly read-only against historical runs/, datasets/, and Origindata/
inside haiqin's frozen uv environment. Outputs to an isolated batch directory:
  1. Verifies the 84-file initial manifest & 30-row asset plan (rejects bad SHA,
     broken symlinks, out-of-bounds targets, cross-protocol mismatches).
  2. Reads Origindata S5 21-channel .mat files, positions_vla.txt (CR-safe), and
     SproulToVLA.S5.txt; extracts [3598.0, 4306.0) s -> float64[21, 1062000].
  3. Verifies all 5 streaming frontends on haiqin against the frozen test HDF5s
     (including Q3 same-environment <= 1 ULP ring-buffer check).
  4. Re-runs all 8 discrete models (4 LD, 2 Niu-FNN, 2 Bartlett) with TF32 and
     AMP disabled, exporting NPY v1.0 <f4 pre-argmax logits/ambiguity surfaces
     and class/range/depth grids, checking readout distances against historical
     prediction CSVs without overwriting historical baselines.
  5. Writes immutable bundle_manifest.json + supplementary rsync file list.
"""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from typing import Any

from scripts.remote_workflow.edge_benchmark import (
    BATCH_SCHEMA_VERSION,
    FIDELITY_THRESHOLDS,
    FIRST_WINDOW_CENTER_S,
    FS_HZ,
    LAST_WINDOW_CENTER_S,
    NUM_ELEMENTS,
    SLICE_NUM_SAMPLES,
    SLICE_SAMPLE_START,
    SLICE_SAMPLE_STOP,
    SLICE_START_S,
    SLICE_STOP_S,
    WINDOW_COUNT,
    atomic_write_json,
    atomic_write_text,
    load_asset_plan,
    sha256_file,
    utc_now_iso,
    validate_safe_relpath,
    write_npy_v1_f32,
)
from scripts.remote_workflow.edge_benchmark.precision_audit import (
    API_LEGACY,
    API_NEW,
    ENV_OVERRIDE_KEYS,
    PrecisionAuditError,
    Tf32Evidence,
    apply_tf32_setting,
    read_effective_precision,
    require_single_precision_interface,
    select_precision_api,
    tf32_evidence_status,
)


def _capture_precision_record(
    torch_mod: Any,
    role: str,
    interfaces_used: tuple[str, ...] | None = None,
    *,
    kind: str = "bundle_pack",
    r2_id: str | None = None,
) -> Any:
    """Read back the effective TF32/AMP state through the single interface in use.

    Numerics are untouched: this only reads flags.  ``NVIDIA_TF32_OVERRIDE`` and the
    ``TORCH_ALLOW_TF32_*`` overrides are recorded verbatim.  ``kind`` defaults to
    ``"bundle_pack"`` (never hardcoded to ``"run"``).
    """
    import os

    api = select_precision_api(torch_mod)
    env = {k: os.environ.get(k) for k in ENV_OVERRIDE_KEYS}
    rec = read_effective_precision(
        torch_mod,
        api,
        process_role=role,
        pid=os.getpid(),
        interfaces_used=interfaces_used or (api,),
        env=env,
        kind=kind,
        r2_id=r2_id,
    )
    return rec  # type: ignore[return-value]


def _fp32_precision_label(flag: Any) -> str:
    if flag is True:
        return "tf32"
    if flag is False:
        return "ieee"
    return "unknown"


def _tf32_repro_api_fields(tf32_precision_record: dict[str, Any]) -> dict[str, Any]:
    """Build active-API TF32 reproduction metadata from the actual captured PrecisionRecord.

    Never hardcodes legacy ``cudnn_allow_tf32`` / ``matmul_allow_tf32`` when the active
    interface is ``fp32_precision``.
    """
    api = tf32_precision_record.get("api")
    matmul_tf32 = tf32_precision_record.get("matmul_tf32")
    cudnn_tf32 = tf32_precision_record.get("cudnn_tf32")
    fields: dict[str, Any] = {
        "precision_api": api,
        "matmul_tf32": matmul_tf32,
        "cudnn_tf32": cudnn_tf32,
    }
    if api == API_NEW:
        conv_tf32 = tf32_precision_record.get("cudnn_conv_tf32")
        fields["matmul_fp32_precision"] = _fp32_precision_label(matmul_tf32)
        fields["cudnn_fp32_precision"] = _fp32_precision_label(cudnn_tf32)
        fields["cudnn_conv_tf32"] = conv_tf32
        fields["cudnn_conv_fp32_precision"] = _fp32_precision_label(conv_tf32)
        if tf32_precision_record.get("cudnn_rnn_present") is True or (
            tf32_precision_record.get("cudnn_rnn_tf32") is not None
        ):
            rnn_tf32 = tf32_precision_record.get("cudnn_rnn_tf32")
            fields["cudnn_rnn_tf32"] = rnn_tf32
            fields["cudnn_rnn_fp32_precision"] = _fp32_precision_label(rnn_tf32)
    elif api == API_LEGACY:
        fields["matmul_allow_tf32"] = matmul_tf32
        fields["cudnn_allow_tf32"] = cudnn_tf32
    return fields


def _require_tf32_off(rec: Any, context: str) -> dict[str, Any]:
    """Fail loudly when TF32 is not proven off right after ``disable_tf32_ieee``."""
    status = tf32_evidence_status(rec)
    if status is not Tf32Evidence.PROVEN_OFF:
        raise PrecisionAuditError(
            f"{context}: TF32 evidence is {status.value} after disable_tf32_ieee()",
            check_id=f"PA-TF32-{status.value}",
            detail=rec.to_dict(),
        )
    return rec.to_dict()


def _read_positions_cr_safe(path: Path) -> Any:
    """Read positions_vla.txt safely despite CR-only line endings, reversed shallow->deep."""
    import numpy as np
    lines = [ln.strip() for ln in path.read_text(encoding="ascii").splitlines() if ln.strip()]
    rows = [[float(tok) for tok in ln.split()] for ln in lines]
    arr = np.asarray(rows, dtype=np.float64)
    if arr.shape != (NUM_ELEMENTS, 2) or not np.isfinite(arr).all():
        raise ValueError(f"Unexpected positions_vla shape: {arr.shape}")
    arr = arr[::-1].copy()
    if not np.all(np.diff(arr[:, 1]) > 0):
        raise ValueError("VLA depths after reversal must be strictly increasing shallow->deep")
    return arr


def _read_range_table(path: Path) -> tuple[Any, Any]:
    import numpy as np
    lines = [ln.strip() for ln in path.read_text(encoding="ascii").splitlines() if ln.strip()]
    rows = []
    for ln in lines[1:]:
        parts = ln.split()
        if len(parts) < 4:
            continue
        rows.append((float(parts[2]) * 60.0, float(parts[3])))
    arr = np.asarray(rows, dtype=np.float64)
    keep = np.all(np.isfinite(arr), axis=1)
    arr = arr[keep]
    order = np.argsort(arr[:, 0], kind="stable")
    times, ranges = arr[order, 0], arr[order, 1]
    if len(times) < 2 or np.any(np.diff(times) <= 0):
        raise ValueError("Invalid range table")
    return times, ranges


def extract_s5_pressure_slice(origindata_root: Path) -> tuple[Any, dict[str, Any]]:
    """Read S5 21 VLA channels and slice [3598.0, 4306.0) s -> float64[21, 1062000]."""
    import numpy as np
    from scripts.data_processing.generation_core import load_channel
    pos_path = origindata_root / "positions" / "positions_vla.txt"
    range_path = origindata_root / "events" / "range" / "RangeEventS5" / "SproulToVLA.S5.txt"
    mat_dir = origindata_root / "events" / "S5" / "vla_matfiles"

    positions = _read_positions_cr_safe(pos_path)
    range_times, ranges = _read_range_table(range_path)
    centers = FIRST_WINDOW_CENTER_S + np.arange(WINDOW_COUNT, dtype=np.float64)
    assert centers[0] == FIRST_WINDOW_CENTER_S and centers[-1] == LAST_WINDOW_CENTER_S
    true_ranges_km = np.interp(centers, range_times, ranges, left=np.nan, right=np.nan).astype(np.float32)
    if not np.isfinite(true_ranges_km).all():
        raise ValueError("Nonfinite interpolated S5 ranges")

    pressure = np.empty((NUM_ELEMENTS, SLICE_NUM_SAMPLES), dtype=np.float64)
    input_files: list[dict[str, Any]] = [
        {"relpath": "positions/positions_vla.txt", "sha256": sha256_file(pos_path), "size_bytes": pos_path.stat().st_size},
        {"relpath": "events/range/RangeEventS5/SproulToVLA.S5.txt", "sha256": sha256_file(range_path), "size_bytes": range_path.stat().st_size},
    ]
    for ch in range(1, NUM_ELEMENTS + 1):
        mat_path = mat_dir / f"S5_VLA_NO_{ch}.mat"
        if not mat_path.is_file():
            raise FileNotFoundError(f"Missing S5 channel matfile: {mat_path}")
        vec = load_channel(mat_path)
        if len(vec) != 6_750_000:
            raise ValueError(f"{mat_path}: expected 6,750,000 samples, got {len(vec)}")
        pressure[ch - 1] = vec[SLICE_SAMPLE_START:SLICE_SAMPLE_STOP]
        input_files.append(
            {
                "relpath": f"events/S5/vla_matfiles/S5_VLA_NO_{ch}.mat",
                "sha256": sha256_file(mat_path),
                "size_bytes": mat_path.stat().st_size,
            }
        )

    if not np.isfinite(pressure).all():
        raise ValueError("Extracted S5 pressure slice contains nonfinite values")

    meta = {
        "event": "S5",
        "fs_hz": FS_HZ,
        "slice_start_s": SLICE_START_S,
        "slice_stop_s": SLICE_STOP_S,
        "sample_start_zero_based": SLICE_SAMPLE_START,
        "sample_stop_zero_based": SLICE_SAMPLE_STOP,
        "shape": list(pressure.shape),
        "dtype": "float64",
        "window_count": WINDOW_COUNT,
        "first_window_center_s": FIRST_WINDOW_CENTER_S,
        "last_window_center_s": LAST_WINDOW_CENTER_S,
        "depths_m": positions[:, 1].tolist(),
        "physical_element_ids": positions[:, 0].astype(int).tolist(),
        "true_range_km_sha256": sha256_file_bytes(true_ranges_km.astype("<f4").tobytes()),
        "origindata_inputs": input_files,
    }
    return pressure, meta


def sha256_file_bytes(data: bytes) -> str:
    import hashlib

    return hashlib.sha256(data).hexdigest()


def verify_initial_manifest(
    workspace_root: Path,
    asset_plan_csv: Path,
    initial_manifest_path: Path,
) -> dict[str, Any]:
    """Re-verify the initial 84-file manifest strictly before generating references."""
    ws = workspace_root.resolve()
    plan_rows = load_asset_plan(asset_plan_csv)
    manifest = json.loads(initial_manifest_path.read_text(encoding="utf-8"))
    files_by_rel = {f["relpath"]: f for f in manifest.get("files", [])}
    if len(files_by_rel) != 84:
        raise ValueError(f"Expected 84 initial files, got {len(files_by_rel)}")

    for r in plan_rows:
        cid = r["config_id"]
        kind = r["kind"]
        for role_col in ("artifact_relpath", "test_h5_relpath", "prediction_relpath"):
            rel = validate_safe_relpath(r[role_col])
            if rel not in files_by_rel:
                raise ValueError(f"{cid}: {role_col}={rel} absent from initial manifest")
            logical = ws / rel
            if not logical.exists():
                raise FileNotFoundError(f"{cid}: missing {logical}")
            real = logical.resolve(strict=True)
            try:
                real_rel = real.relative_to(ws)
            except ValueError as exc:
                raise ValueError(f"{cid}: symlink target escapes workspace: {real}") from exc
            if not real.is_file():
                raise ValueError(f"{cid}: non-regular file target: {real}")
            if role_col == "test_h5_relpath":
                if kind in ("neural", "reference"):
                    if not (
                        str(real_rel).startswith("datasets/SCM/")
                        or str(real_rel).startswith("datasets/archive/SCM/")
                    ):
                        raise ValueError(f"{cid}: test_h5 target outside SCM dirs: {real_rel}")
                elif kind == "nativeq-target":
                    if not str(real_rel).startswith("datasets/paper_studies/native_q/v1/"):
                        raise ValueError(f"{cid}: nativeq test_h5 outside native_q/v1: {real_rel}")
                # Check protocol consistency: Q1 has F=22 (regular) or native; Q3 has F=64 (regular) or native
                if kind == "nativeq-target" and f"/{r['protocol']}/" not in rel:
                    raise ValueError(f"{cid}: cross-protocol nativeq HDF5 path {rel}")
            actual_sha = sha256_file(real)
            if actual_sha != files_by_rel[rel]["sha256"]:
                raise ValueError(f"{cid}: SHA256 drift on {rel}")
            if role_col == "prediction_relpath" and actual_sha != r["prediction_sha256"]:
                raise ValueError(f"{cid}: prediction SHA256 disagrees with asset plan")
    return manifest


def _read_prediction_csv(path: Path) -> tuple[Any, Any, Any, Any]:
    import numpy as np
    with path.open("r", encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))
    if len(rows) != WINDOW_COUNT:
        raise ValueError(f"{path}: expected {WINDOW_COUNT} rows, got {len(rows)}")
    seg_idx = np.asarray([int(r["source_segment_idx"]) for r in rows], dtype=np.int64)
    centers = np.asarray([float(r["window_center_s"]) for r in rows], dtype=np.float64)
    preds = np.asarray([float(r["pred_range_km"]) for r in rows], dtype=np.float64)
    trues = np.asarray([float(r["true_range_km"]) for r in rows], dtype=np.float64)
    return seg_idx, centers, preds, trues


def export_discrete_references(
    workspace_root: Path,
    plan_rows: list[dict[str, Any]],
    out_dir: Path,
    *,
    device: str = "cuda",
) -> list[dict[str, Any]]:
    """Re-run all 8 discrete models on haiqin (TF32/AMP off) and save NPY v1.0 <f4 scores."""
    import h5py
    import numpy as np
    import torch
    from scripts.remote_workflow.edge_benchmark.export_wrappers import (
        SplitBartlettRunner,
        disable_tf32_ieee,
        load_frozen_asset,
    )

    fp32_info = disable_tf32_ieee()
    precision_record = _require_tf32_off(
        _capture_precision_record(torch, "haiqin_discrete_reference_export"), "discrete reference export"
    )
    exec_device = torch.device(device if (device == "cpu" or torch.cuda.is_available()) else "cpu")
    if device == "cuda" and exec_device.type != "cuda":
        raise RuntimeError("CUDA requested for haiqin discrete reference export but unavailable")

    ref_dir = out_dir / "supplementary" / "discrete_refs"
    ref_dir.mkdir(parents=True, exist_ok=True)
    records: list[dict[str, Any]] = []

    with torch.no_grad():
        for row in plan_rows:
            if not row["discrete"]:
                continue
            cid = row["config_id"]
            art_path = workspace_root / row["artifact_relpath"]
            h5_path = workspace_root / row["test_h5_relpath"]
            pred_path = workspace_root / row["prediction_relpath"]

            asset = load_frozen_asset(row, art_path, device=exec_device)
            seg_csv, centers_csv, pred_csv_km, true_csv_km = _read_prediction_csv(pred_path)

            with h5py.File(h5_path, "r") as hf:
                x_h5 = np.asarray(hf["X"][:], dtype=np.float32)  # [700, 231, F, 2]
                centers_h5 = np.asarray(hf["time/window_center_s"]).reshape(-1)
                if x_h5.shape[0] != WINDOW_COUNT:
                    raise ValueError(f"{cid}: expected 700 test samples, got {x_h5.shape[0]}")
                if not np.allclose(centers_h5, centers_csv, atol=1e-9):
                    raise ValueError(f"{cid}: HDF5 window centers disagree with historical CSV")

            x_chw = np.ascontiguousarray(x_h5.transpose(0, 3, 1, 2))  # [700, 2, 231, F]

            if row["model"] == "scm_bartlett_mfp_range":
                runner = SplitBartlettRunner(asset.model, exec_device)
                scores_list = []
                pred_list = []
                for start in range(0, WINDOW_COUNT, 64):
                    xb = torch.from_numpy(x_chw[start : start + 64]).to(exec_device)
                    pk, surf = runner.compute_surface_on_device(xb)
                    pred_list.append(pk.cpu().numpy())
                    scores_list.append(surf.cpu().numpy())
                scores_arr = np.ascontiguousarray(np.concatenate(scores_list, axis=0), dtype="<f4")  # [700, 49, 401]
                pred_new_km = np.concatenate(pred_list, axis=0).astype(np.float64)
                assert scores_arr.shape == (WINDOW_COUNT, 49, 401), scores_arr.shape
                grid_payload = {
                    "range_grid_km": asset.range_grid_km.tolist(),
                    "depth_grid_m": asset.depth_grid_m.tolist(),
                    "axis_order": ["window", "depth_m", "range_km"],
                }
            else:
                model = asset.model.to(exec_device).eval()
                logits_list = []
                pred_list = []
                for start in range(0, WINDOW_COUNT, 64):
                    xb = torch.from_numpy(x_chw[start : start + 64]).to(exec_device)
                    _, aux = model.forward_with_aux(xb)
                    lg = aux["logits"]
                    if not bool(torch.isfinite(lg).all()):
                        raise ValueError(f"{cid}: nonfinite logits during haiqin reference export")
                    idx = lg.argmax(dim=-1)
                    grid = model.range_grid_km if row["model"] == "LD_Paper" else model.range_centers_km
                    pk = grid[idx]
                    logits_list.append(lg.cpu().numpy())
                    pred_list.append(pk.cpu().numpy())
                scores_arr = np.ascontiguousarray(np.concatenate(logits_list, axis=0), dtype="<f4")
                pred_new_km = np.concatenate(pred_list, axis=0).astype(np.float64)
                grid_payload = {
                    "range_grid_km": asset.range_grid_km.tolist(),
                    "axis_order": ["window", "class"],
                }

            # Save NPY v1.0 <f4 C-order scores
            score_rel = f"supplementary/discrete_refs/{cid}_scores.npy"
            score_path = out_dir / score_rel
            write_npy_v1_f32(score_path, tuple(int(d) for d in scores_arr.shape), scores_arr.tobytes(order="C"))

            grid_rel = f"supplementary/discrete_refs/{cid}_grid.json"
            grid_path = out_dir / grid_rel
            atomic_write_json(
                grid_path,
                {
                    "config_id": cid,
                    "model": row["model"],
                    "protocol": row["protocol"],
                    "density": row["density"],
                    "precision": "fp32_no_tf32",
                    "fp32_info": fp32_info,
                    "precision_record": precision_record,
                    "window_center_s": centers_csv.tolist(),
                    "source_segment_idx": seg_csv.tolist(),
                    "scores_shape": list(scores_arr.shape),
                    "scores_dtype": "<f4",
                    "scores_sha256": sha256_file(score_path),
                    **grid_payload,
                },
            )

            # Compare replayed distance against historical CSV (flag any discrepancy, never overwrite CSV)
            mae_hist_m = float(np.mean(np.abs(pred_csv_km - true_csv_km)) * 1000.0)
            mae_new_m = float(np.mean(np.abs(pred_new_km - true_csv_km)) * 1000.0)
            delta_mae_m = abs(mae_new_m - mae_hist_m)
            win_diff_m = np.abs(pred_new_km - pred_csv_km) * 1000.0
            max_win_diff_m = float(np.max(win_diff_m))
            bin_flips = int(np.sum(win_diff_m > 1.0e-3))

            records.append(
                {
                    "config_id": cid,
                    "model": row["model"],
                    "scores_relpath": score_rel,
                    "scores_sha256": sha256_file(score_path),
                    "scores_size_bytes": int(score_path.stat().st_size),
                    "scores_shape": list(scores_arr.shape),
                    "grid_relpath": grid_rel,
                    "grid_sha256": sha256_file(grid_path),
                    "grid_size_bytes": int(grid_path.stat().st_size),
                    "hist_mae_m": mae_hist_m,
                    "replay_no_tf32_mae_m": mae_new_m,
                    "abs_delta_mae_m": delta_mae_m,
                    "max_window_diff_m": max_win_diff_m,
                    "bin_flip_count_vs_hist": bin_flips,
                    "fp32_info": fp32_info,
                    "precision_record": precision_record,
                }
            )
    return records


def export_haiqin_ieee_fp32_references(
    workspace_root: Path,
    plan_rows: list[dict[str, Any]],
    out_dir: Path,
    *,
    device: str = "cuda",
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Export strict IEEE FP32 (TF32=OFF, B=1) reference predictions on haiqin for all 30 configs.

    Historical prediction CSVs are NEVER modified or overwritten. For any config where
    haiqin itself under strict IEEE FP32 exceeds the historical CSV fidelity threshold,
    an explicit provenance verification with PyTorch default cuDNN TF32 enabled is run;
    historical_tf32_provenance_gap is marked True ONLY when cuDNN TF32 reproduces the
    frozen historical CSV to within <= 0.005 m (proving historical TF32 origin).
    """
    import h5py
    import numpy as np
    import torch
    from scripts.remote_workflow.edge_benchmark.export_wrappers import (
        SplitBartlettRunner,
        SplitGrnnRunner,
        disable_tf32_ieee,
        load_frozen_asset,
    )

    if (device == "cuda" or str(device).startswith("cuda:")) and not torch.cuda.is_available():
        raise RuntimeError(
            "CUDA requested for export_haiqin_ieee_fp32_references but CUDA is unavailable; "
            "refusing silent CPU fallback"
        )
    exec_device = torch.device(device)
    fp32_info = disable_tf32_ieee()
    ref_dir = out_dir / "supplementary" / "haiqin_ieee_fp32_refs"
    ref_dir.mkdir(parents=True, exist_ok=True)

    records: list[dict[str, Any]] = []
    with torch.no_grad():
        for row in plan_rows:
            cid = row["config_id"]
            is_discrete = bool(row["discrete"])
            artifact_path = workspace_root / row["artifact_relpath"]
            h5_path = workspace_root / row["test_h5_relpath"]
            pred_csv = workspace_root / row["prediction_relpath"]

            seg_csv, centers_csv, pred_csv_km, true_csv_km = _read_prediction_csv(pred_csv)
            asset = load_frozen_asset(row, artifact_path, device=exec_device)

            def _run_model(batch_size: int) -> np.ndarray:
                preds: list[np.ndarray] = []
                if row["model"] == "ACA_Author":
                    with h5py.File(h5_path, "r") as hf:
                        grp = hf["aca_author"]
                        mel_k = next(k for k in grp.keys() if "mel" in k)
                        gcc_k = next(k for k in grp.keys() if "gcc" in k)
                        mel_arr = np.asarray(grp[mel_k], dtype=np.float32)
                        gcc_arr = np.asarray(grp[gcc_k], dtype=np.float32)
                        centers_h5 = np.asarray(hf["time/window_center_s"]).reshape(-1)
                    if mel_arr.shape[0] != WINDOW_COUNT or not np.allclose(centers_h5, centers_csv, atol=1e-9):
                        raise ValueError(f"{cid}: ACA HDF5 length or window centers disagree with historical CSV")
                    model = asset.model.to(exec_device).eval()
                    for start in range(0, WINDOW_COUNT, batch_size):
                        mb = torch.from_numpy(np.ascontiguousarray(mel_arr[start : start + batch_size])).to(exec_device)
                        gb = torch.from_numpy(np.ascontiguousarray(gcc_arr[start : start + batch_size])).to(exec_device)
                        out = model({"log_mel": mb, "gcc_phat": gb}).reshape(-1)
                        preds.append(out.detach().cpu().numpy().astype(np.float64))
                    raw_out = np.concatenate(preds, axis=0)
                    return raw_out * float(asset.target_std_km) + float(asset.target_mean_km)

                with h5py.File(h5_path, "r") as hf:
                    x_h5 = np.asarray(hf["X"], dtype=np.float32)
                    centers_h5 = np.asarray(hf["time/window_center_s"]).reshape(-1)
                if x_h5.shape[0] != WINDOW_COUNT or not np.allclose(centers_h5, centers_csv, atol=1e-9):
                    raise ValueError(f"{cid}: SCM HDF5 length or window centers disagree with historical CSV")
                x_chw = np.ascontiguousarray(x_h5.transpose(0, 3, 1, 2))

                if row["model"] == "scm_bartlett_mfp_range":
                    runner = SplitBartlettRunner(asset.model, exec_device)
                    for start in range(0, WINDOW_COUNT, batch_size):
                        xb = torch.from_numpy(x_chw[start : start + batch_size]).to(exec_device)
                        pk, _ = runner.compute_surface_on_device(xb)
                        preds.append(pk.detach().cpu().numpy().reshape(-1).astype(np.float64))
                    return np.concatenate(preds, axis=0)

                if row["model"] == "scm_grnn_range":
                    runner = SplitGrnnRunner(asset.model, exec_device)
                    for start in range(0, WINDOW_COUNT, batch_size):
                        xb = torch.from_numpy(x_chw[start : start + batch_size].reshape(-1, x_chw[0].size)).to(exec_device)
                        pk = runner.compute_on_device(xb)
                        preds.append(pk.detach().cpu().numpy().reshape(-1).astype(np.float64))
                    return np.concatenate(preds, axis=0)

                model = asset.model.to(exec_device).eval()
                for start in range(0, WINDOW_COUNT, batch_size):
                    xb = torch.from_numpy(x_chw[start : start + batch_size]).to(exec_device)
                    if is_discrete:
                        _, aux = model.forward_with_aux(xb)
                        lg = aux["logits"]
                        idx = lg.argmax(dim=-1)
                        grid = model.range_grid_km if row["model"] == "LD_Paper" else model.range_centers_km
                        pk = grid[idx]
                        preds.append(pk.detach().cpu().numpy().reshape(-1).astype(np.float64))
                    else:
                        out = model(xb)
                        if isinstance(out, (tuple, list)):
                            out = out[0]
                        preds.append(out.detach().cpu().numpy().reshape(-1).astype(np.float64))
                raw_out = np.concatenate(preds, axis=0)
                if is_discrete:
                    return raw_out
                return raw_out * float(asset.target_std_km) + float(asset.target_mean_km)

            # Strict IEEE FP32 (TF32=OFF, B=1)
            fp32_info = disable_tf32_ieee()
            ieee_precision_record = _require_tf32_off(
                _capture_precision_record(torch, "haiqin_ieee_fp32_reference_export"), f"{cid} IEEE reference"
            )
            pred_ieee_km = _run_model(batch_size=1)
            if pred_ieee_km.shape != (WINDOW_COUNT,) or not np.isfinite(pred_ieee_km).all():
                raise RuntimeError(f"{cid}: nonfinite haiqin IEEE FP32 reference predictions")

            csv_rel = f"supplementary/haiqin_ieee_fp32_refs/{cid}_ieee_fp32.csv"
            csv_path = out_dir / csv_rel
            with csv_path.open("w", encoding="utf-8", newline="") as handle:
                w = csv.writer(handle, lineterminator="\n")
                w.writerow(["window_idx", "source_segment_idx", "window_center_s", "true_range_km", "pred_range_km"])
                for k in range(WINDOW_COUNT):
                    w.writerow(
                        [
                            k,
                            int(seg_csv[k]),
                            f"{centers_csv[k]:.1f}",
                            f"{true_csv_km[k]:.9f}",
                            f"{pred_ieee_km[k]:.9f}",
                        ]
                    )

            mae_hist_m = float(np.mean(np.abs(pred_csv_km - true_csv_km)) * 1000.0)
            mae_ieee_m = float(np.mean(np.abs(pred_ieee_km - true_csv_km)) * 1000.0)
            dmae_m = abs(mae_ieee_m - mae_hist_m)
            diff_m = np.abs(pred_ieee_km - pred_csv_km) * 1000.0
            p99_m = float(np.percentile(diff_m, 99))
            max_m = float(np.max(diff_m))
            passes_vs_hist = (dmae_m <= FIDELITY_THRESHOLDS["fp32_delta_mae_m"]) and (
                is_discrete or max_m <= FIDELITY_THRESHOLDS["fp32_continuous_max_win_m"]
            )

            tf32_repro: dict[str, Any] | None = None
            hist_tf32_gap = False
            if not passes_vs_hist:
                if exec_device.type != "cuda":
                    raise RuntimeError(
                        f"{cid}: haiqin IEEE FP32 exceeds historical CSV (|dMAE|={dmae_m:.4f}m, max={max_m:.4f}m) "
                        "and CUDA is unavailable to verify historical cuDNN TF32 provenance"
                    )
                repro_bs = 1
                sib_manifest = artifact_path.parent / "manifest.json"
                if sib_manifest.is_file():
                    try:
                        sm = json.loads(sib_manifest.read_text(encoding="utf-8"))
                        raw_bs = sm.get("validation_batch_size") or sm.get("batch_size")
                        if isinstance(raw_bs, int) and raw_bs > 0:
                            repro_bs = int(raw_bs)
                    except Exception:
                        repro_bs = 1
                # One interface only (the one disable_tf32_ieee() selects): never mix the legacy
                # allow_tf32 attributes with the fp32_precision API inside one process.
                tf32_api = select_precision_api(torch)
                try:
                    apply_tf32_setting(torch, matmul=False, cudnn=True, api=tf32_api)
                    tf32_precision_record = _capture_precision_record(
                        torch, "haiqin_tf32_provenance_repro", interfaces_used=(tf32_api,)
                    ).to_dict()
                    pred_tf32_km = _run_model(batch_size=repro_bs)
                finally:
                    disable_tf32_ieee()
                mae_tf32_m = float(np.mean(np.abs(pred_tf32_km - true_csv_km)) * 1000.0)
                repro_dmae_m = abs(mae_tf32_m - mae_hist_m)
                repro_diff_m = np.abs(pred_tf32_km - pred_csv_km) * 1000.0
                repro_p99_m = float(np.percentile(repro_diff_m, 99))
                repro_max_m = float(np.max(repro_diff_m))
                verified_origin = bool(repro_dmae_m <= 0.005 and repro_max_m <= 0.005)
                tf32_repro = {
                    **_tf32_repro_api_fields(tf32_precision_record),
                    "precision_record": tf32_precision_record,
                    "batch_size": repro_bs,
                    "mae_m": mae_tf32_m,
                    "abs_delta_mae_m": repro_dmae_m,
                    "p99_abs_diff_m": repro_p99_m,
                    "max_abs_diff_m": repro_max_m,
                    "verified_tf32_origin": verified_origin,
                }
                if not verified_origin:
                    raise RuntimeError(
                        f"{cid}: haiqin IEEE FP32 exceeded historical CSV AND cuDNN TF32 reproduction failed "
                        f"(repro_dmae={repro_dmae_m:.5f}m, repro_max={repro_max_m:.5f}m)"
                    )
                hist_tf32_gap = True

            records.append(
                {
                    "config_id": cid,
                    "model": row["model"],
                    "kind": row["kind"],
                    "discrete": is_discrete,
                    "csv_relpath": csv_rel,
                    "csv_sha256": sha256_file(csv_path),
                    "csv_size_bytes": int(csv_path.stat().st_size),
                    "hist_mae_m": mae_hist_m,
                    "haiqin_ieee_mae_m": mae_ieee_m,
                    "abs_delta_mae_vs_hist_m": dmae_m,
                    "p99_abs_diff_vs_hist_m": p99_m,
                    "max_abs_diff_vs_hist_m": max_m,
                    "passes_vs_hist_under_ieee_fp32": passes_vs_hist,
                    "historical_tf32_provenance_gap": hist_tf32_gap,
                    "tf32_repro_check": tf32_repro,
                    "fp32_info": fp32_info,
                    "precision_record": ieee_precision_record,
                }
            )

    from scripts.remote_workflow.edge_benchmark.precision_audit import PrecisionRecord

    process_apis = require_single_precision_interface(
        [PrecisionRecord.from_dict(r["precision_record"]) for r in records]
        + [
            PrecisionRecord.from_dict(r["tf32_repro_check"]["precision_record"])
            for r in records
            if r.get("tf32_repro_check")
        ]
    )

    summary_rel = "supplementary/haiqin_ieee_fp32_refs/summary.json"
    summary_path = out_dir / summary_rel
    summary_payload = {
        "schema": BATCH_SCHEMA_VERSION,
        "generated_utc": utc_now_iso(),
        "device": str(exec_device),
        "fp32_info": fp32_info,
        "precision_interface_by_process": {f"{k[0]}:{k[1]}": v for k, v in process_apis.items()},
        "total_configs": len(records),
        "passes_vs_hist_count": sum(1 for r in records if r["passes_vs_hist_under_ieee_fp32"]),
        "historical_tf32_provenance_gap_configs": [
            r["config_id"] for r in records if r["historical_tf32_provenance_gap"]
        ],
        "records": records,
    }
    atomic_write_json(summary_path, summary_payload)
    summary_file_entry = {
        "relpath": summary_rel,
        "role": "haiqin_ieee_fp32_refs_summary",
        "size_bytes": int(summary_path.stat().st_size),
        "sha256": sha256_file(summary_path),
    }
    return records, summary_file_entry


def pack_haiqin_bundle(
    *,
    workspace_root: Path,
    origindata_root: Path,
    asset_plan_csv: Path,
    initial_manifest_path: Path,
    out_dir: Path,
    batch_id: str,
    wave0_source_sha256: str,
    code_sha256: str,
    device: str = "cuda",
) -> dict[str, Any]:
    """Execute Step 2.3 completely on haiqin and produce bundle_manifest.json."""
    import numpy as np
    from scripts.remote_workflow.edge_benchmark.streaming_frontends import (
        DEFAULT_Q3_FUNCTIONAL_SEQUENCE,
        verify_frontend_against_h5,
        verify_q3_ring_vs_cold_1ulp,
    )

    out_dir.mkdir(parents=True, exist_ok=True)
    init_manifest = verify_initial_manifest(workspace_root, asset_plan_csv, initial_manifest_path)
    plan_rows = load_asset_plan(asset_plan_csv)

    # 1. Extract S5 [3598.0, 4306.0) s pressure slice
    pressure, slice_meta = extract_s5_pressure_slice(origindata_root)
    supp_dir = out_dir / "supplementary"
    supp_dir.mkdir(parents=True, exist_ok=True)
    slice_rel = "supplementary/s5_pressure_3598_4306_f64.npy"
    slice_path = out_dir / slice_rel
    np.save(slice_path, pressure, allow_pickle=False)
    slice_meta["relpath"] = slice_rel
    slice_meta["sha256"] = sha256_file(slice_path)
    slice_meta["size_bytes"] = int(slice_path.stat().st_size)

    # 2. Verify all 5 frontends against haiqin HDF5s + Q3 1-ULP ring check
    rep_h5_by_frontend = {
        "q1_scm": next(r["test_h5_relpath"] for r in plan_rows if r["config_id"] == "cpk_Q1_full"),
        "q3_scm": next(r["test_h5_relpath"] for r in plan_rows if r["config_id"] == "cpk_Q3_full"),
        "aca_author": next(r["test_h5_relpath"] for r in plan_rows if r["config_id"] == "aca_Q3_full"),
        "ld_native": next(r["test_h5_relpath"] for r in plan_rows if r["config_id"] == "ld_Q3_full"),
        "mtcl_native": next(r["test_h5_relpath"] for r in plan_rows if r["config_id"] == "mtcl_ft_Q3_full"),
    }
    frontend_checks: dict[str, Any] = {}
    for fk, h5_rel in rep_h5_by_frontend.items():
        res = verify_frontend_against_h5(fk, pressure, workspace_root / h5_rel)
        frontend_checks[fk] = res
        if res["status"] != "PASS":
            raise RuntimeError(f"Haiqin frontend check FAILED for {fk}: {res}")
    q3_ulp_check = verify_q3_ring_vs_cold_1ulp(
        pressure,
        num_windows=30,
        functional_sequence=DEFAULT_Q3_FUNCTIONAL_SEQUENCE,
    )
    if q3_ulp_check["status"] != "PASS":
        raise RuntimeError(f"Haiqin Q3 1-ULP check FAILED: {q3_ulp_check}")

    # 3. Verify window centers & true labels across all 30 configs
    window_alignment: list[dict[str, Any]] = []
    for row in plan_rows:
        seg, centers, _, trues = _read_prediction_csv(workspace_root / row["prediction_relpath"])
        if not np.allclose(centers, FIRST_WINDOW_CENTER_S + np.arange(WINDOW_COUNT), atol=1e-9):
            raise ValueError(f"{row['config_id']}: prediction CSV centers mismatch")
        window_alignment.append(
            {
                "config_id": row["config_id"],
                "protocol": row["protocol"],
                "n_windows": int(len(centers)),
                "first_source_segment_idx": int(seg[0]),
                "last_source_segment_idx": int(seg[-1]),
                "first_center_s": float(centers[0]),
                "last_center_s": float(centers[-1]),
                "true_range_f32_sha256": sha256_file_bytes(trues.astype("<f4").tobytes()),
            }
        )

    # 4. Export 8 discrete pre-argmax FP32 (no-TF32) references
    discrete_refs = export_discrete_references(workspace_root, plan_rows, out_dir, device=device)

    # 4b. Export strict IEEE FP32 (no-TF32, B=1) reference predictions for all 30 configs
    #     and verify historical cuDNN TF32 provenance on any config whose IEEE FP32 exceeds historical CSV.
    ieee_fp32_refs, ieee_summary_entry = export_haiqin_ieee_fp32_references(
        workspace_root, plan_rows, out_dir, device=device
    )

    # 5. Copy asset plan CSV into supplementary/ for self-contained Jetson bundle
    plan_copy_rel = "supplementary/topic11-asset-plan.csv"
    plan_copy_path = out_dir / plan_copy_rel
    plan_copy_path.write_bytes(asset_plan_csv.read_bytes())

    supplementary_files: list[dict[str, Any]] = [
        {"relpath": slice_rel, "role": "s5_pressure_slice", "size_bytes": slice_meta["size_bytes"], "sha256": slice_meta["sha256"]},
        {"relpath": plan_copy_rel, "role": "asset_plan_csv", "size_bytes": int(plan_copy_path.stat().st_size), "sha256": sha256_file(plan_copy_path)},
    ]
    for drec in discrete_refs:
        supplementary_files.append(
            {
                "relpath": drec["scores_relpath"],
                "role": f"discrete_scores:{drec['config_id']}",
                "size_bytes": drec["scores_size_bytes"],
                "sha256": drec["scores_sha256"],
            }
        )
        supplementary_files.append(
            {
                "relpath": drec["grid_relpath"],
                "role": f"discrete_grid:{drec['config_id']}",
                "size_bytes": drec["grid_size_bytes"],
                "sha256": drec["grid_sha256"],
            }
        )
    supplementary_files.append(ieee_summary_entry)
    for irec in ieee_fp32_refs:
        supplementary_files.append(
            {
                "relpath": irec["csv_relpath"],
                "role": f"haiqin_ieee_fp32_ref:{irec['config_id']}",
                "size_bytes": irec["csv_size_bytes"],
                "sha256": irec["csv_sha256"],
            }
        )

    bundle_manifest = {
        "schema": BATCH_SCHEMA_VERSION,
        "batch_id": batch_id,
        "created_utc": utc_now_iso(),
        "wave0_source_sha256": wave0_source_sha256,
        "code_sha256": code_sha256,
        "initial_manifest_sha256": sha256_file(initial_manifest_path),
        "initial_file_count": len(init_manifest["files"]),
        "supplementary_file_count": len(supplementary_files),
        "total_bundle_files": len(init_manifest["files"]) + len(supplementary_files),
        "pressure_slice": slice_meta,
        "haiqin_frontend_checks": frontend_checks,
        "haiqin_q3_ring_1ulp_check": q3_ulp_check,
        "window_alignment": window_alignment,
        "discrete_references": discrete_refs,
        "haiqin_ieee_fp32_references": ieee_fp32_refs,
        "initial_files": init_manifest["files"],
        "supplementary_files": supplementary_files,
        "configs": init_manifest["configs"],
    }

    manifest_path = out_dir / "bundle_manifest.json"
    atomic_write_json(manifest_path, bundle_manifest)
    manifest_sha = sha256_file(manifest_path)
    atomic_write_text(out_dir / "bundle_manifest.sha256", f"{manifest_sha}  bundle_manifest.json\n")

    supp_list_rel = sorted(f["relpath"] for f in supplementary_files)
    atomic_write_text(out_dir / "supplementary_files.txt", "\n".join(supp_list_rel) + "\n")

    return {
        "status": "PASS",
        "bundle_manifest_path": str(manifest_path),
        "bundle_manifest_sha256": manifest_sha,
        "initial_file_count": len(init_manifest["files"]),
        "supplementary_file_count": len(supplementary_files),
        "discrete_references": [
            {
                "config_id": d["config_id"],
                "abs_delta_mae_m": d["abs_delta_mae_m"],
                "max_window_diff_m": d["max_window_diff_m"],
                "bin_flip_count_vs_hist": d["bin_flip_count_vs_hist"],
            }
            for d in discrete_refs
        ],
        "haiqin_ieee_fp32_summary": {
            "total_configs": len(ieee_fp32_refs),
            "passes_vs_hist_count": sum(1 for r in ieee_fp32_refs if r["passes_vs_hist_under_ieee_fp32"]),
            "historical_tf32_provenance_gap_configs": [
                r["config_id"] for r in ieee_fp32_refs if r["historical_tf32_provenance_gap"]
            ],
        },
    }


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="Pack Topic 11 S5 pressure slice, 8 discrete references, and bundle_manifest.json on haiqin."
    )
    p.add_argument("--workspace-root", type=Path, required=True)
    p.add_argument("--origindata-root", type=Path, required=True)
    p.add_argument("--asset-plan", type=Path, required=True)
    p.add_argument("--initial-manifest", type=Path, required=True)
    p.add_argument("--out-dir", type=Path, required=True)
    p.add_argument("--batch-id", type=str, required=True)
    p.add_argument("--wave0-source-sha256", type=str, required=True)
    p.add_argument("--code-sha256", type=str, required=True)
    p.add_argument("--device", type=str, default="cuda", choices=("cuda", "cpu"))
    return p


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    res = pack_haiqin_bundle(
        workspace_root=args.workspace_root,
        origindata_root=args.origindata_root,
        asset_plan_csv=args.asset_plan,
        initial_manifest_path=args.initial_manifest,
        out_dir=args.out_dir,
        batch_id=args.batch_id,
        wave0_source_sha256=args.wave0_source_sha256,
        code_sha256=args.code_sha256,
        device=args.device,
    )
    print(json.dumps(res, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
