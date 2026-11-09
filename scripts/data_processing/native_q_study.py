"""Derive method-native Q windows on frozen historical centers and labels."""
from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
import re
import shutil

import h5py
import numpy as np

from scripts.data_processing.aca2025_contract import CARRIER_HZ
from scripts.data_processing.aca_author_contract import aca_author_signature
from scripts.data_processing.aca_author_features import aca_author_features
from scripts.data_processing.feature_math import pair_indices, scm_feature
from scripts.data_processing.generation_core import load_channel
from scripts.data_processing.input_contract import read_input_signature
from scripts.data_processing.ld2022_study import FREQUENCIES as LD_HZ, FEATURE as LD_FEATURE
from scripts.data_processing.mtcl2026_study import FREQUENCIES as MTCL_HZ, FEATURE as MTCL_FEATURE, extract_pressure
from scripts.data_processing.native_q_contract import (
    DATA_SCHEMA, FS, GATE_COUNTS, MODEL_SECONDS, PLAN_SCHEMA, Q_CONTRACTS, RECORD_FRAMES, STUDY,
)
from scripts.data_processing.simulation_bank import pressure_to_scm


_FREQUENCIES = {"ACA_Author": CARRIER_HZ, "LD_Paper": LD_HZ, "MTCL_Paper": MTCL_HZ}
_LEGACY_ARTIFACTS = {"fit_h5", "heldout_h5", "summary", "checkpoint"}


@dataclass(frozen=True)
class LegacyRows:
    centers: np.ndarray
    labels: np.ndarray
    ids: np.ndarray
    starts: np.ndarray
    stops: np.ndarray

    def subset(self, indices) -> LegacyRows:
        return LegacyRows(self.centers[indices], self.labels[indices], self.ids[indices],
                          self.starts[indices], self.stops[indices])


def _sha(path: Path) -> str:
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def _canonical_sha(value) -> str:
    encoded = json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()
    return hashlib.sha256(encoded).hexdigest()


def _write_json(path: Path, data: dict) -> None:
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    temporary.replace(path)


def _check_plan(plan: dict) -> None:
    if (not isinstance(plan, dict)
            or set(plan) != {"schema", "profile", "inputs", "s5_mat", "positions", "historical"}
            or plan["schema"] != PLAN_SCHEMA or plan["profile"] not in ("gate", "formal")):
        raise ValueError("Invalid native-Q plan schema or fields.")
    mats = plan["s5_mat"]
    if (not isinstance(mats, list) or len(mats) != 21 or any(
        not isinstance(name, str) or Path(name).name != f"S5_VLA_NO_{index}.mat"
        for index, name in enumerate(mats, 1)
    )):
        raise ValueError("Native-Q requires the official S5 MAT channel order.")
    position = plan["positions"]
    if not isinstance(position, str) or Path(position).name != "positions_vla.txt":
        raise ValueError("Native-Q requires the audited VLA position file.")
    if not isinstance(plan["inputs"], dict):
        raise ValueError("Native-Q requires a pinned input map.")
    identities = [*mats, position]
    historical = plan["historical"]
    if not isinstance(historical, dict) or set(historical) != set(Q_CONTRACTS):
        raise ValueError("Native-Q requires all four historical Q references.")
    for protocol, entry in historical.items():
        if (not isinstance(entry, dict) or set(entry) != {"run_id", "artifacts", "split_indices_sha256"}
                or not isinstance(entry["run_id"], str)
                or set(entry["artifacts"]) != _LEGACY_ARTIFACTS
                or not re.fullmatch(r"[0-9a-f]{64}", entry["split_indices_sha256"])):
            raise ValueError(f"Invalid historical reference for {protocol}.")
        for value in entry["artifacts"].values():
            if (not isinstance(value, dict) or set(value) != {"path", "sha256"}
                    or not isinstance(value["path"], str) or not Path(value["path"]).is_absolute()
                    or entry["run_id"] not in Path(value["path"]).parts
                    or value["sha256"] != plan["inputs"].get(value["path"])):
                raise ValueError(f"Historical input identity mismatch for {protocol}.")
            identities.append(value["path"])
    if set(identities) != set(plan["inputs"]):
        raise ValueError("Native-Q requires exactly the consumed input identities.")


def _verify_inputs(inputs: dict) -> None:
    for raw, expected in inputs.items():
        path = Path(raw)
        if (not path.is_absolute() or not path.is_file() or not isinstance(expected, str)
                or re.fullmatch(r"[0-9a-f]{64}", expected) is None or _sha(path) != expected):
            raise ValueError(f"Native-Q input hash or path mismatch: {raw}")


def _legacy_rows(path: Path, seconds: int, positions: np.ndarray) -> LegacyRows:
    with h5py.File(path, "r") as h5:
        def vec(key):
            values = np.asarray(h5[key])
            if values.ndim != 2 or values.shape[1] != 1:
                raise ValueError(f"{path}: legacy vector has unexpected layout: {key}")
            return values[:, 0]
        labels = vec("/y_range_km")
        centers = vec("/time/window_center_s")
        ids = vec("/split/source_segment_idx")
        starts = vec("/time/window_start_s")
        stops = vec("/time/window_stop_s")
        first = vec("/time/sample_start_idx")
        last = vec("/time/sample_stop_idx")
        if (labels.dtype != np.float32 or not np.isfinite(labels).all() or np.any(labels <= 0)
                or not np.all(vec("/valid_sample") == 1)
                or not np.array_equal(vec("/array/depth_m"), positions[:, 1])
                or not np.array_equal(vec("/array/element_idx"), np.arange(1, 22))
                or h5["/X"].shape != (len(labels), 231, 22 if seconds == 1 else 64, 2)):
            raise ValueError(f"{path}: historical support or array geometry mismatch.")
    if (len({len(labels), len(centers), len(ids), len(starts), len(stops), len(first), len(last)}) != 1
            or not np.all(np.diff(centers) == 1) or not np.all(np.diff(ids) == 1)
            or not np.array_equal(starts, centers - seconds / 2)
            or not np.array_equal(stops, centers + seconds / 2)
            or not np.array_equal(first, starts * FS + 1)
            or not np.array_equal(last, stops * FS)
            or not np.array_equal(centers * FS, (centers * FS).astype(np.int64))):
        raise ValueError(f"{path}: historical window support disagrees with the frozen sample grid.")
    return LegacyRows(centers, labels, ids, starts, stops)


def _overlaps(left, right, seconds) -> np.ndarray:
    # Twice the radius in integer sample units. Equality is half-open adjacency.
    return np.any(np.abs(left[:, None] - right) < seconds * FS, axis=1)


def _freeze_partition(protocol, history, positions, profile):
    counts = Q_CONTRACTS[protocol]
    legacy_count, original_train, val_count, test_count, purge_count, legacy_seconds = counts
    artifacts = history["artifacts"]
    fit = _legacy_rows(Path(artifacts["fit_h5"]["path"]), legacy_seconds, positions)
    heldout = _legacy_rows(Path(artifacts["heldout_h5"]["path"]), legacy_seconds, positions)
    summary = json.loads(Path(artifacts["summary"]["path"]).read_bytes())
    train_list, val_list = summary["train_indices"], summary["val_indices"]
    if (summary.get("method") != "SCM" or summary.get("seed") != 2026
            or summary.get("val_split_mode") != "periodic_blocked"
            or summary.get("val_gap_s") != legacy_seconds
            or summary.get("best_checkpoint_path") != artifacts["checkpoint"]["path"]
            or _canonical_sha({"train": train_list, "validation": val_list}) != history["split_indices_sha256"]):
        raise ValueError(f"{protocol}: legacy checkpoint-derived partition proof mismatch.")
    if (len(fit.ids), len(train_list), len(val_list), len(heldout.ids)) != counts[:4]:
        raise ValueError(f"{protocol}: legacy counts differ from the frozen historical Q.")
    if any(type(row) is not int or not 0 <= row < legacy_count for row in train_list + val_list):
        raise ValueError(f"{protocol}: invalid legacy fit row.")
    if len(set(train_list + val_list)) != original_train + val_count:
        raise ValueError(f"{protocol}: overlapping/duplicate historical fit rows.")
    train, validation = np.asarray(train_list), np.asarray(val_list)
    fit_samples = (fit.centers * FS).astype(np.int64)
    test_samples = (heldout.centers * FS).astype(np.int64)
    # Keep even the historical W9 support safe where it is wider than every
    # native window. Do not change or refill an original train/validation set.
    safety_seconds = max(legacy_seconds, *MODEL_SECONDS.values())
    if np.any(_overlaps(fit_samples[validation], test_samples, safety_seconds)):
        raise ValueError(f"{protocol}: validation overlaps frozen held-out raw support.")
    overlap = (_overlaps(fit_samples[train], fit_samples[validation], safety_seconds)
               | _overlaps(fit_samples[train], test_samples, safety_seconds))
    if int(overlap.sum()) != purge_count:
        raise ValueError(f"{protocol}: support purge did not match the frozen count.")
    kept = train[~overlap]
    limit = GATE_COUNTS if profile == "gate" else {
        "train": len(kept), "validation": len(validation), "heldout": len(heldout.ids),
    }
    selected = {
        "train": fit.subset(kept[:limit["train"]]),
        "validation": fit.subset(validation[:limit["validation"]]),
        "heldout": heldout.subset(np.arange(limit["heldout"])),
    }
    fit_rows = np.sort(np.concatenate((kept[:limit["train"]], validation[:limit["validation"]])))
    train_rows = np.flatnonzero(np.isin(fit_rows, kept[:limit["train"]])).tolist()
    validation_rows = np.flatnonzero(np.isin(fit_rows, validation[:limit["validation"]])).tolist()
    report = {
        "historical_run_id": history["run_id"], "historical_support_s": legacy_seconds,
        "shared_safety_support_s": safety_seconds,
        "historical_train_count": original_train, "historical_fit_pool_count": legacy_count,
        "historical_fit_indices_sha256": history["split_indices_sha256"],
        "full_counts": {"train": len(kept), "validation": len(validation), "heldout": len(heldout.ids)},
        "emitted_counts": limit,
        "purged_legacy_fit_positions": train[overlap].tolist(),
        "purged_source_segment_idx": fit.ids[train[overlap]].tolist(),
        "purged_window_center_s": fit.centers[train[overlap]].tolist(),
        "partitions": {
            name: {"legacy_source_segment_idx": rows.ids.tolist(), "window_center_s": rows.centers.tolist(),
                   "label_float32_sha256": hashlib.sha256(rows.labels.astype("<f4").tobytes()).hexdigest()}
            for name, rows in selected.items()
        },
    }
    return selected, fit.subset(fit_rows), train_rows, validation_rows, report


def _window_support(rows: LegacyRows, seconds: int):
    center_samples = (rows.centers * FS).astype(np.int64)
    starts, stops = center_samples - seconds * FS // 2, center_samples + seconds * FS // 2
    if np.any(starts < 0) or np.any(stops > RECORD_FRAMES):
        raise ValueError("Native Q window exceeds the fixed raw S5 support.")
    return starts, stops


def _write_features(h5, audio, audio_first, starts, stops, model, frequencies, pair_i, pair_j):
    count = len(starts)
    shape = (231, len(frequencies), 2)
    x = h5.create_dataset("X", shape=(count, *shape), dtype="float32", chunks=(1, *shape),
                          compression="lzf", shuffle=True)
    axes = "sample,pair,frequency,real_imag"
    x.attrs.update(axis_order=axes, storage_axis_order=axes)
    if model == "ACA_Author":
        native = h5.create_group("aca_author")
        native_arrays = {}
    elif model == "MTCL_Paper":
        bin_axis = h5.create_dataset("frequency/selected_fft_bin_zero_based", shape=(count, 12), dtype="int64")
        hz_axis = h5.create_dataset("frequency/selected_frequency_hz", shape=(count, 12), dtype="float64")
    for row, (first, stop) in enumerate(zip(starts, stops, strict=True)):
        wave = audio[:, first-audio_first:stop-audio_first]
        if wave.shape != (21, MODEL_SECONDS[model] * FS) or not np.isfinite(wave).all():
            raise ValueError("Incomplete or invalid raw window in native-Q data.")
        if model == "ACA_Author":
            features, metadata = aca_author_features(wave, FS)
            if row == 0:
                metadata["record_centering"] = "none"
                native.attrs["feature_metadata_json"] = json.dumps(metadata, sort_keys=True)
                for name, feature in features.items():
                    native_arrays[name] = native.create_dataset(
                        name, shape=(count, *feature.shape), dtype="float32",
                        chunks=(1, *feature.shape), compression="lzf", shuffle=True,
                    )
                    native_arrays[name].attrs["axis_order"] = "sample," + ",".join(metadata[name + "_axis_order"])
            for name, feature in features.items():
                native_arrays[name][row] = feature
            scm, _ = scm_feature(wave, FS, FS, np.asarray(frequencies), pair_i, pair_j)
            x[row] = np.stack((scm.real, scm.imag), axis=-1).astype(np.float32)
        elif model == "LD_Paper":
            spectrum = np.fft.rfft(wave, axis=-1)[:, frequencies]
            x[row] = pressure_to_scm(spectrum[None])[0]
        else:
            # Helper takes integer-second offsets. Slice precisely at the native
            # half-second start first, then ask it for the window at local zero.
            pressure, selected = extract_pressure(wave, [0], beta=MTCL_FEATURE["kaiser_beta"])
            x[row] = pressure_to_scm(pressure)[0]
            bin_axis[row], hz_axis[row] = selected[0], selected[0] / 2.0
        if (row + 1) % 250 == 0:
            print(f"Native-Q {h5.attrs['protocol']}/{model}/{h5.attrs['role']}: {row + 1}/{count}", flush=True)


def _write_dataset(path, rows, positions, audio, audio_first, model, protocol, profile, role, splits):
    starts, stops = _window_support(rows, MODEL_SECONDS[model])
    frequencies = _FREQUENCIES[model]
    pair_i, pair_j = pair_indices(21, diagonal=True)
    temporary = path.with_suffix(".h5.tmp")
    with h5py.File(temporary, "x") as h5:
        h5.attrs.update(schema=DATA_SCHEMA, pack="base_pack", study=STUDY, method="SCM", profile=profile,
                        model=model, protocol=protocol, event="S5", role=role)
        vectors = {
            "y_range_km": rows.labels, "valid_sample": np.ones(len(rows.ids), dtype=np.uint8),
            "split/source_segment_idx": rows.ids,
            "time/window_start_s": starts / FS, "time/window_center_s": rows.centers, "time/window_stop_s": stops / FS,
            "time/sample_start_idx": starts + 1, "time/sample_stop_idx": stops,
            "time/legacy_window_start_s": rows.starts, "time/legacy_window_stop_s": rows.stops,
            "frequency/freq_hz": np.asarray(frequencies), "array/depth_m": positions[:, 1],
            "array/element_idx": np.arange(1, 22), "array/physical_element_id": positions[:, 0].astype(np.int64),
            "pair/numerator_element_idx": pair_i + 1, "pair/denominator_element_idx": pair_j + 1,
        }
        for key, vector in vectors.items():
            h5.create_dataset(key, data=np.asarray(vector).reshape(-1, 1))
        for key, indices in splits.items():
            h5.create_dataset("split/" + key + "_indices", data=np.asarray(indices, dtype=np.int64))
        _write_features(h5, audio, audio_first, starts, stops, model, frequencies, pair_i, pair_j)
        signature = read_input_signature(h5, (2, 231, len(frequencies)), "SCM")
        if model == "ACA_Author":
            native = aca_author_signature(h5, count=len(rows.ids), elements=21)
            scope = {"sample_rate_hz": FS, "window_s": 1, "native_features": "ACA21", "centering": "none"}
        else:
            native = {"representation": "packed_scm_ri", "axis_order": ["real_imag", "pair", "frequency"],
                      "pair_order": "upper_triangle_column_major_i_le_j", "model_input_normalization": "none"}
            scope = LD_FEATURE if model == "LD_Paper" else MTCL_FEATURE
        h5.attrs["processing_json"] = json.dumps(scope, sort_keys=True)
    temporary.replace(path)
    return {"path": str(path), "sha256": _sha(path), "input_signature": signature,
            "native_input_signature": native, "processing": scope, "samples": len(rows.ids)}


def prepare_native_q(*, config: dict, output_dir: Path) -> dict:
    """Build three native representations on identical audited Q row sets."""
    _check_plan(config)
    _verify_inputs(config["inputs"])
    output = Path(output_dir).absolute()
    positions = np.loadtxt(config["positions"])[::-1]
    if positions.shape != (21, 2) or not np.isfinite(positions).all() or not np.all(np.diff(positions[:, 1]) > 0):
        raise ValueError("Native-Q requires the official shallow-to-deep VLA axis.")
    plans = {q: _freeze_partition(q, config["historical"][q], positions, config["profile"]) for q in Q_CONTRACTS}
    rows_total = sum(len(fit.ids) + len(selected["heldout"].ids) for selected, fit, *_ in plans.values())
    estimated = rows_total * 4 * (231 * 75 * 64 + 231 * 2 * sum(map(len, _FREQUENCIES.values()))) + 1024**3
    if shutil.disk_usage(output.parent).free < estimated:
        raise ValueError(f"Native-Q requires approximately {estimated} bytes of free data workspace.")
    lower, upper = [], []
    for selected, fit, *_ in plans.values():
        for rows in (fit, selected["heldout"]):
            starts, stops = _window_support(rows, max(MODEL_SECONDS.values()))
            lower.append(int(starts.min()))
            upper.append(int(stops.max()))
    audio_first, audio_stop = min(lower), max(upper)
    output.mkdir(exist_ok=False)
    report_path = output / "manifest.json"
    report = {"schema": DATA_SCHEMA, "pack": "base_pack", "study": STUDY, "profile": config["profile"],
              "status": "RUNNING", "inputs": config["inputs"], "protocols": {},
              "scope": "Q center/label identity, shared safe train, separate native information and study results"}
    try:
        _write_json(report_path, report)
        audio = np.empty((21, audio_stop - audio_first), dtype=np.float64)
        for index, file in enumerate(config["s5_mat"]):
            channel = load_channel(Path(file))
            if len(channel) != RECORD_FRAMES:
                raise ValueError("Native-Q S5 MAT files must retain the complete raw event sample count.")
            audio[index] = channel[audio_first:audio_stop]
        for q, (selected, fit, train_rows, validation_rows, protocol_report) in plans.items():
            protocol_path = output / q
            protocol_path.mkdir()
            protocol_report["models"] = {}
            for model in MODEL_SECONDS:
                model_path = protocol_path / model
                model_path.mkdir()
                args = (positions, audio, audio_first, model, q, config["profile"])
                target = _write_dataset(model_path / "target.h5", fit, *args, "finetune",
                                        {"train": train_rows, "validation": validation_rows})
                target.update(train_rows=train_rows, validation_rows=validation_rows)
                heldout = _write_dataset(model_path / "heldout.h5", selected["heldout"], *args, "heldout", {})
                heldout["rows"] = list(range(heldout["samples"]))
                if any(target[key] != heldout[key] for key in ("input_signature", "native_input_signature")):
                    raise ValueError(f"{q}/{model}: fit and heldout feature signatures differ.")
                protocol_report["models"][model] = {"target": target, "heldout": heldout}
            report["protocols"][q] = protocol_report
            _write_json(report_path, report)
        _verify_inputs(config["inputs"])
        report["status"] = "PASS"
        _write_json(report_path, report)
    except Exception as exc:
        report["status"] = "FAIL"
        report["error"] = f"{type(exc).__name__}: {exc}"
        _write_json(report_path, report)
        raise
    return {"status": "PASS", "manifest": {"path": str(report_path), "sha256": _sha(report_path)}}
