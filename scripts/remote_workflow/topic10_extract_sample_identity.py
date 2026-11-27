#!/usr/bin/env python3
"""Read-only remote HDF5 sample-identity extractor for Topic 10 §4.2 verification.

Top-level imports are strictly Python standard library only. Numerical HDF5 reads
(`h5py`, `numpy`) are lazily imported inside `extract_sample_identities()` when run
inside the frozen `haiqin` uv environment.

Outputs a compact JSON manifest containing:
- Verified Native-Q manifest SHA256 and per-Q canonical held-out rows `(id, center, label)`
- Post-dispatch SHA256 verification of Q1/Q2 live SCM train/test HDF5 caches
- Per-run bound HDF5 paths/SHA256s, mapping provenance, rekey binding (for historical Q3/Q4),
  and chronologically sorted `(train, validation, heldout)` counts, compact-JSON ID SHA256,
  float64 center SHA256, float32 label SHA256, and endpoints
- Actual ordered training `source_segment_idx` sets for Q1/Q2 historical (`val_gap_s=1.0`)
  vs aligned (`val_gap_s=2.0`) CPK-Net runs to compute exact window intersections.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import struct
import sys

PROJECT = Path(__file__).resolve().parents[2]
if str(PROJECT) not in sys.path:
    sys.path.insert(0, str(PROJECT))

from scripts.data_processing.native_q_contract import (
    SUPPORTED_SUBSAMPLE_STRIDES,
    compact_int_sha256,
    subsample_chronological_rows,
)

DEFAULT_WORKSPACE = Path("/mnt/SDD/project/SwellEx_validation")
EXPECTED_NATIVE_Q_MANIFEST_SHA256 = "c80e5186cd75468115a28475e1c43ad295cc471a164801b824a27ab3f479ed22"

WAVE0_Q1_Q2_CACHE_BASELINE: dict[str, dict[str, str]] = {
    "Q1_SCM": {
        "cache_key": "f698683363a60709e8b35f632cc4cafa912df9ddb7376acd3b622fb1492c5879",
        "train_h5_sha256": "4719f8520e2bebd5b2bf566686ef91aefff9792507bcdc174fb0c073e4bd89f0",
        "test_h5_sha256": "0521242467f1ca056ddae8b67319e401da5d32f084e1425f7e98edda55afa15c",
    },
    "Q2_SCM": {
        "cache_key": "22e7e86fb5f7ae88ac24d9bf61b25c3c3f5c423eeca5951be768bca1959a2ee2",
        "train_h5_sha256": "0521242467f1ca056ddae8b67319e401da5d32f084e1425f7e98edda55afa15c",
        "test_h5_sha256": "4719f8520e2bebd5b2bf566686ef91aefff9792507bcdc174fb0c073e4bd89f0",
    },
}

LIVE_SCM_CACHE_KEYS: dict[str, str] = {
    "Q1": "f698683363a60709e8b35f632cc4cafa912df9ddb7376acd3b622fb1492c5879",
    "Q2": "22e7e86fb5f7ae88ac24d9bf61b25c3c3f5c423eeca5951be768bca1959a2ee2",
    "Q3": "7d0756ce09ef89f5eec4ba3f57f400949cced41a975f9317bb4435aa8e61a11b",
    "Q4": "2ba63a9ae9b01a191beef0826dc725e77189ab4e33a6f02f02b6e934e8c85877",
}


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def float64_sha256(values: list[float]) -> str:
    payload = struct.pack(f"<{len(values)}d", *(float(v) for v in values))
    return hashlib.sha256(payload).hexdigest()


def float32_sha256(values: list[float]) -> str:
    payload = struct.pack(f"<{len(values)}f", *(float(v) for v in values))
    return hashlib.sha256(payload).hexdigest()


def partition_digest(ids: list[int], centers: list[float], labels: list[float]) -> dict[str, object]:
    """Sort partition by (window_center_s, source_segment_idx) ascending and compute canonical digests."""
    if not (len(ids) == len(centers) == len(labels)) or not ids:
        raise ValueError("Partition arrays must be non-empty and equal length")
    order = sorted(range(len(ids)), key=lambda i: (float(centers[i]), int(ids[i])))
    s_ids = [int(ids[i]) for i in order]
    s_centers = [float(centers[i]) for i in order]
    s_labels = [float(labels[i]) for i in order]
    if len(set(s_ids)) != len(s_ids):
        raise ValueError("Duplicate source_segment_idx detected in partition")
    return {
        "count": len(s_ids),
        "ids_sha256": compact_int_sha256(s_ids),
        "centers_float64_sha256": float64_sha256(s_centers),
        "label_float32_sha256": float32_sha256(s_labels),
        "ids_endpoints": [s_ids[0], s_ids[-1]],
        "centers_endpoints": [s_centers[0], s_centers[-1]],
    }


def _read_h5_valid_arrays(path: Path) -> tuple[list[int], list[float], list[float]]:
    import h5py
    import numpy as np

    with h5py.File(path, "r") as h5:
        ids_raw = np.asarray(h5["/split/source_segment_idx"]).reshape(-1)
        centers_raw = np.asarray(h5["/time/window_center_s"]).reshape(-1)
        labels_raw = np.asarray(h5["/y_range_km"]).reshape(-1).astype(np.float32)
        if "/valid_sample" in h5:
            valid = np.asarray(h5["/valid_sample"]).reshape(-1).astype(bool) & np.isfinite(labels_raw)
            idxs = np.flatnonzero(valid)
        else:
            idxs = np.arange(len(labels_raw))
        ids = [int(ids_raw[i]) for i in idxs]
        centers = [float(centers_raw[i]) for i in idxs]
        labels = [float(labels_raw[i]) for i in idxs]
    return ids, centers, labels


def _read_h5_all_arrays(path: Path) -> tuple[list[int], list[float], list[float]]:
    import h5py
    import numpy as np

    with h5py.File(path, "r") as h5:
        ids = [int(v) for v in np.asarray(h5["/split/source_segment_idx"]).reshape(-1).tolist()]
        centers = [float(v) for v in np.asarray(h5["/time/window_center_s"]).reshape(-1).tolist()]
        labels = [float(v) for v in np.asarray(h5["/y_range_km"]).reshape(-1).astype(np.float32).tolist()]
    return ids, centers, labels


def _load_rekey_map(workspace: Path) -> dict[str, str]:
    rekey_path = workspace / "maintenance/topic07-rekey-20261117/rekey_report.json"
    if not rekey_path.is_file():
        return {}
    payload = json.loads(rekey_path.read_text(encoding="utf-8"))
    mapping: dict[str, str] = {}
    for entry in (
        payload.get("plan", [])
        + payload.get("live_rekeys", [])
        + payload.get("rekeys", [])
        + payload.get("records", [])
    ):
        if isinstance(entry, dict):
            old_k = entry.get("old_cache_key") or entry.get("old_key")
            new_k = entry.get("new_cache_key") or entry.get("new_key")
            if isinstance(old_k, str) and isinstance(new_k, str):
                mapping[old_k] = new_k
    return mapping


def extract_sample_identities(workspace: Path, runs_spec: dict[str, object]) -> dict[str, object]:
    """Extract HDF5-verified sample identities for all requested Topic 10 runs."""
    ws = workspace.resolve()
    nq_root = ws / "datasets/paper_studies/native_q/v1"
    nq_manifest_path = nq_root / "manifest.json"
    if not nq_manifest_path.is_file() or nq_manifest_path.resolve() != nq_manifest_path:
        raise ValueError(f"Missing or symlinked Native-Q manifest: {nq_manifest_path}")
    nq_manifest_sha = sha256_file(nq_manifest_path)
    if nq_manifest_sha != EXPECTED_NATIVE_Q_MANIFEST_SHA256:
        raise ValueError(f"Native-Q manifest SHA256 mismatch: {nq_manifest_sha}")
    nq_manifest = json.loads(nq_manifest_path.read_bytes())

    file_sha_cache: dict[Path, str] = {}
    h5_all_cache: dict[Path, tuple[list[int], list[float], list[float]]] = {}
    h5_valid_cache: dict[Path, tuple[list[int], list[float], list[float]]] = {}

    def cached_sha(path: Path) -> str:
        resolved = path.resolve()
        if resolved not in file_sha_cache:
            file_sha_cache[resolved] = sha256_file(resolved)
        return file_sha_cache[resolved]

    def cached_all(path: Path) -> tuple[list[int], list[float], list[float]]:
        resolved = path.resolve()
        if resolved not in h5_all_cache:
            h5_all_cache[resolved] = _read_h5_all_arrays(resolved)
        return h5_all_cache[resolved]

    def cached_valid(path: Path) -> tuple[list[int], list[float], list[float]]:
        resolved = path.resolve()
        if resolved not in h5_valid_cache:
            h5_valid_cache[resolved] = _read_h5_valid_arrays(resolved)
        return h5_valid_cache[resolved]

    # 1. Verify Q1/Q2 live SCM cache integrity against Wave 0 baseline
    cache_integrity: dict[str, dict[str, object]] = {}
    for label, expected in WAVE0_Q1_Q2_CACHE_BASELINE.items():
        cdir = ws / "datasets/SCM" / expected["cache_key"]
        prov = json.loads((cdir / "provenance.json").read_text(encoding="utf-8"))
        ds_dir = cdir / "Datasets" / prov["dataset_name"]
        train_h5 = next(ds_dir.glob("*_train.h5"))
        test_h5 = next(ds_dir.glob("*_test.h5"))
        tr_sha = cached_sha(train_h5)
        te_sha = cached_sha(test_h5)
        matches = (
            prov.get("pack") == "base_pack"
            and prov.get("method") == "SCM"
            and prov.get("cache_key") == expected["cache_key"]
            and tr_sha == expected["train_h5_sha256"]
            and te_sha == expected["test_h5_sha256"]
        )
        cache_integrity[label] = {
            "cache_key": expected["cache_key"],
            "train_h5_path": str(train_h5),
            "train_h5_sha256": tr_sha,
            "test_h5_path": str(test_h5),
            "test_h5_sha256": te_sha,
            "matches_wave0_baseline": matches,
        }
        if not matches:
            raise ValueError(f"Live cache {label} drifted from Wave 0 baseline")

    # 2. Build canonical per-Q heldout references directly from Native-Q manifest + verified HDF5
    protocol_references: dict[str, dict[str, object]] = {}
    for q in ("Q1", "Q2", "Q3", "Q4"):
        proto = nq_manifest["protocols"][q]
        proof_h = proto["partitions"]["heldout"]
        # Cross-check against LD_Paper heldout.h5 (all 3 models verified equal below)
        ref_h5 = nq_root / q / "LD_Paper/heldout.h5"
        h_ids, h_centers, h_labels = cached_all(ref_h5)
        if (
            h_ids != proof_h["legacy_source_segment_idx"]
            or h_centers != proof_h["window_center_s"]
            or float32_sha256(h_labels) != proof_h["label_float32_sha256"]
        ):
            raise ValueError(f"Heldout HDF5 disagrees with Native-Q manifest proof for {q}")
        digest = partition_digest(h_ids, h_centers, h_labels)
        order = sorted(range(len(h_ids)), key=lambda i: (float(h_centers[i]), int(h_ids[i])))
        protocol_references[q] = {
            "heldout_count": digest["count"],
            "heldout_ids_sha256": digest["ids_sha256"],
            "heldout_centers_float64_sha256": digest["centers_float64_sha256"],
            "heldout_label_float32_sha256": digest["label_float32_sha256"],
            "heldout_rows": [[int(h_ids[i]), float(h_centers[i]), float(h_labels[i])] for i in order],
        }

    rekey_map = _load_rekey_map(ws)
    run_records: dict[str, dict[str, object]] = {}
    aligned_cpk_q1_q2_train_ids: dict[str, dict[str, dict[str, object]]] = {"Q1": {}, "Q2": {}}
    historical_cpk_q1_q2_train_ids: dict[str, dict[str, dict[str, object]]] = {"Q1": {}, "Q2": {}}

    # 3. Extract per-run sample identity for every matrix slot
    for item in runs_spec["runs"]:
        run_id = str(item["run_id"])
        channel = str(item["channel"])
        source_origin = str(item["source_origin"])
        model = str(item["model"])
        protocol = str(item["protocol"])
        stride = int(item["stride"])
        seed = int(item["seed"])
        run_dir = ws / "runs" / run_id
        if not run_dir.is_dir():
            raise ValueError(f"Remote run directory missing: {run_dir}")

        if channel == "base_pack":
            ds_root = run_dir / "project/outputs/Datasets"
            train_links = sorted(ds_root.glob("*/*_train.h5"))
            test_links = sorted(ds_root.glob("*/*_test.h5"))
            if len(train_links) != 1 or len(test_links) != 1:
                raise ValueError(f"Expected 1 train and 1 test HDF5 in {run_id}")
            train_h5 = train_links[0].resolve()
            test_h5 = test_links[0].resolve()
            train_sha = cached_sha(train_h5)
            test_sha = cached_sha(test_h5)

            di = json.loads((run_dir / "data_identity.json").read_text(encoding="utf-8"))
            recorded_key = di["method_cache_keys"]["SCM"]
            live_key = LIVE_SCM_CACHE_KEYS[protocol]
            rekey_binding = None
            if recorded_key != live_key:
                # Verify historical rekey binding through live cache provenance & HDF5 file SHA
                live_prov = json.loads((ws / "datasets/SCM" / live_key / "provenance.json").read_text(encoding="utf-8"))
                live_ds_dir = ws / "datasets/SCM" / live_key / "Datasets" / live_prov["dataset_name"]
                live_train_sha = cached_sha(next(live_ds_dir.glob("*_train.h5")))
                live_test_sha = cached_sha(next(live_ds_dir.glob("*_test.h5")))
                if train_sha != live_train_sha or test_sha != live_test_sha:
                    raise ValueError(f"Historical run {run_id} HDF5 SHA does not match live {protocol} cache")
                rekey_binding = {
                    "historical_cache_key": recorded_key,
                    "live_cache_key": live_key,
                    "rekey_report_mapped": rekey_map.get(recorded_key) == live_key,
                    "hdf5_sha_verified_equal": True,
                }
                mapping_source = "summary_train_val_indices_via_rekeyed_live_cache_symlink"
            else:
                mapping_source = "summary_train_val_indices_via_live_cache_symlink"

            summary_candidates = sorted(
                (run_dir / "project/outputs/networks_results/SCM/scm_complex_bridge_proto_net_range/train_outputs")
                .glob("*_summary_*.json")
            )
            if len(summary_candidates) != 1:
                raise ValueError(f"Expected 1 training summary JSON in {run_id}")
            tr_summary = json.loads(summary_candidates[0].read_text(encoding="utf-8"))
            train_indices = [int(i) for i in tr_summary["train_indices"]]
            val_indices = [int(i) for i in tr_summary["val_indices"]]

            tr_all_ids, tr_all_centers, tr_all_labels = cached_valid(train_h5)
            te_ids, te_centers, te_labels = cached_valid(test_h5)

            tr_ids = [tr_all_ids[i] for i in train_indices]
            tr_centers = [tr_all_centers[i] for i in train_indices]
            tr_labels = [tr_all_labels[i] for i in train_indices]
            va_ids = [tr_all_ids[i] for i in val_indices]
            va_centers = [tr_all_centers[i] for i in val_indices]
            va_labels = [tr_all_labels[i] for i in val_indices]

            tr_digest = partition_digest(tr_ids, tr_centers, tr_labels)
            va_digest = partition_digest(va_ids, va_centers, va_labels)
            ho_digest = partition_digest(te_ids, te_centers, te_labels)

            if protocol in ("Q1", "Q2") and source_origin == "topic10_new":
                skey = str(stride)
                ordered_ids = sorted(tr_ids)
                existing = aligned_cpk_q1_q2_train_ids[protocol].get(skey)
                if existing is None:
                    aligned_cpk_q1_q2_train_ids[protocol][skey] = {
                        "count": len(ordered_ids),
                        "ids_sha256": compact_int_sha256(ordered_ids),
                        "ids": ordered_ids,
                    }
                elif existing["ids"] != ordered_ids:
                    raise ValueError(f"Aligned CPK-Net train IDs differ across seeds at {protocol} s{stride}")

            run_records[run_id] = {
                "run_id": run_id,
                "channel": channel,
                "source_origin": source_origin,
                "model": model,
                "protocol": protocol,
                "stride": stride,
                "seed": seed,
                "mapping_source": mapping_source,
                "train_h5_path": str(train_h5),
                "train_h5_sha256": train_sha,
                "heldout_h5_path": str(test_h5),
                "heldout_h5_sha256": test_sha,
                "rekey_binding": rekey_binding,
                "train": tr_digest,
                "validation": va_digest,
                "heldout": ho_digest,
            }

        elif channel == "nativeq_target":
            proto = nq_manifest["protocols"][protocol]
            proofs = proto["partitions"]
            mrec = proto["models"][model]
            target_h5 = nq_root / protocol / model / "target.h5"
            heldout_h5 = nq_root / protocol / model / "heldout.h5"
            target_sha = cached_sha(target_h5)
            heldout_sha = cached_sha(heldout_h5)
            if target_sha != mrec["target"]["sha256"] or heldout_sha != mrec["heldout"]["sha256"]:
                raise ValueError(f"Native-Q HDF5 SHA mismatch for {protocol}/{model}")

            t_ids, t_centers, t_labels = cached_all(target_h5)
            h_ids, h_centers, h_labels = cached_all(heldout_h5)
            full_tr_rows = [int(r) for r in mrec["target"]["train_rows"]]
            full_va_rows = [int(r) for r in mrec["target"]["validation_rows"]]

            # Always verify full partitions against manifest proofs first
            if (
                [t_ids[r] for r in full_tr_rows] != proofs["train"]["legacy_source_segment_idx"]
                or [t_centers[r] for r in full_tr_rows] != proofs["train"]["window_center_s"]
                or float32_sha256([t_labels[r] for r in full_tr_rows]) != proofs["train"]["label_float32_sha256"]
            ):
                raise ValueError(f"Full train proof mismatch in {target_h5}")
            if (
                [t_ids[r] for r in full_va_rows] != proofs["validation"]["legacy_source_segment_idx"]
                or [t_centers[r] for r in full_va_rows] != proofs["validation"]["window_center_s"]
                or float32_sha256([t_labels[r] for r in full_va_rows]) != proofs["validation"]["label_float32_sha256"]
            ):
                raise ValueError(f"Full validation proof mismatch in {target_h5}")

            target_stage = json.loads((run_dir / "reports/target-stage.json").read_text(encoding="utf-8"))
            if model in ("LD_Paper", "MTCL_Paper"):
                if target_stage["metadata"]["standard_h5"]["sha256"] != target_sha:
                    raise ValueError(f"{run_id} target-stage standard_h5 SHA mismatch")
                actual_tr_rows = [int(r) for r in target_stage["train"]["rows"]]
                actual_va_rows = [int(r) for r in target_stage["validation"]["rows"]]
                mapping_source = "target_stage_train_validation_rows"
            elif model == "ACA_Author":
                if target_stage["metadata"]["dataset_sha256"] != target_sha:
                    raise ValueError(f"{run_id} ACA target-stage dataset_sha256 mismatch")
                if source_origin == "topic10_new":
                    aca_summary = json.loads((run_dir / "reports/aca-summary.json").read_text(encoding="utf-8"))
                    study_art = json.loads((run_dir / "reports/study-artifacts.json").read_text(encoding="utf-8"))
                    expected_rows = subsample_chronological_rows(
                        full_tr_rows,
                        [t_centers[r] for r in full_tr_rows],
                        [t_ids[r] for r in full_tr_rows],
                        stride,
                    )
                    expected_ids = [t_ids[r] for r in expected_rows]
                    expected_sha = compact_int_sha256(expected_ids)
                    if (
                        aca_summary.get("train_subsample_stride") != stride
                        or aca_summary.get("active_train_count") != len(expected_rows)
                        or aca_summary.get("active_train_source_segment_idx_sha256") != expected_sha
                        or target_stage["metadata"].get("active_train_source_segment_idx_sha256") != expected_sha
                        or study_art.get("active_train_source_segment_idx") != expected_ids
                    ):
                        raise ValueError(f"New ACA run {run_id} subsampling identity mismatch")
                    actual_tr_rows = expected_rows
                    actual_va_rows = full_va_rows
                    mapping_source = "aca_summary_and_study_artifacts_active_train_ids"
                else:
                    # Historical 100% ACA_Author (Topic 02 §6.1)
                    if stride != 1 or target_stage["metadata"].get("stage") != "ACA-Q-scratch":
                        raise ValueError(f"Historical ACA run {run_id} invalid stride/stage")
                    if target_stage["metadata"].get("data_manifest_sha256") != nq_manifest_sha:
                        raise ValueError(f"Historical ACA run {run_id} manifest SHA mismatch")
                    actual_tr_rows = full_tr_rows
                    actual_va_rows = full_va_rows
                    mapping_source = "historical_full_manifest_verified_rows_and_frozen_entrypoint"
            else:
                raise ValueError(f"Unsupported Native-Q model: {model!r}")

            tr_digest = partition_digest(
                [t_ids[r] for r in actual_tr_rows],
                [t_centers[r] for r in actual_tr_rows],
                [t_labels[r] for r in actual_tr_rows],
            )
            va_digest = partition_digest(
                [t_ids[r] for r in actual_va_rows],
                [t_centers[r] for r in actual_va_rows],
                [t_labels[r] for r in actual_va_rows],
            )
            ho_digest = partition_digest(h_ids, h_centers, h_labels)
            run_records[run_id] = {
                "run_id": run_id,
                "channel": channel,
                "source_origin": source_origin,
                "model": model,
                "protocol": protocol,
                "stride": stride,
                "seed": seed,
                "mapping_source": mapping_source,
                "train_h5_path": str(target_h5),
                "train_h5_sha256": target_sha,
                "heldout_h5_path": str(heldout_h5),
                "heldout_h5_sha256": heldout_sha,
                "rekey_binding": None,
                "train": tr_digest,
                "validation": va_digest,
                "heldout": ho_digest,
            }
        else:
            raise ValueError(f"Unsupported channel: {channel!r}")

    # 4. Extract historical Topic 06 Q1/Q2 val_gap_s=1.0 CPK-Net train IDs for exact window-sensitivity intersections
    for item in runs_spec.get("historical_cpk_q1_q2", []):
        run_id = str(item["run_id"])
        protocol = str(item["protocol"])
        stride = int(item["stride"])
        run_dir = ws / "runs" / run_id
        ds_root = run_dir / "project/outputs/Datasets"
        train_h5 = next(ds_root.glob("*/*_train.h5")).resolve()
        summary_path = next(
            (run_dir / "project/outputs/networks_results/SCM/scm_complex_bridge_proto_net_range/train_outputs")
            .glob("*_summary_*.json")
        )
        tr_summary = json.loads(summary_path.read_text(encoding="utf-8"))
        tr_all_ids, _, _ = cached_valid(train_h5)
        ordered_ids = sorted(tr_all_ids[int(i)] for i in tr_summary["train_indices"])
        skey = str(stride)
        existing = historical_cpk_q1_q2_train_ids[protocol].get(skey)
        if existing is None:
            historical_cpk_q1_q2_train_ids[protocol][skey] = {
                "count": len(ordered_ids),
                "ids_sha256": compact_int_sha256(ordered_ids),
                "ids": ordered_ids,
            }
        elif existing["ids"] != ordered_ids:
            raise ValueError(f"Historical CPK-Net train IDs differ across seeds at {protocol} s{stride}")

    return {
        "schema_version": 1,
        "status": "PASS",
        "native_q_manifest_sha256": nq_manifest_sha,
        "cache_integrity": cache_integrity,
        "protocol_references": protocol_references,
        "runs": run_records,
        "aligned_cpk_q1_q2_train_ids": aligned_cpk_q1_q2_train_ids,
        "historical_cpk_q1_q2_train_ids": historical_cpk_q1_q2_train_ids,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workspace", type=Path, default=DEFAULT_WORKSPACE)
    parser.add_argument("--runs-spec", type=Path, required=True, help="JSON file listing runs to inspect.")
    parser.add_argument("--output", type=Path, required=True, help="Destination JSON path.")
    args = parser.parse_args(argv)

    spec = json.loads(args.runs_spec.read_text(encoding="utf-8"))
    result = extract_sample_identities(args.workspace, spec)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    tmp = args.output.with_suffix(args.output.suffix + ".tmp")
    tmp.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    tmp.replace(args.output)
    print(json.dumps({"status": result["status"], "runs_verified": len(result["runs"])}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
