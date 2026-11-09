"""Build full native ACA S5/S59 features from pinned real VLA recordings."""
from __future__ import annotations

from datetime import datetime, timedelta, timezone
import hashlib
import json
from pathlib import Path
import re
import shutil

import h5py
import numpy as np

from scripts.data_processing.aca2025_contract import (
    CARRIER_HZ, DATA_PLAN_SCHEMA, DATA_SCHEMA, STUDY, WINDOWS, dataset_window_ids, study_partitions,
)
from scripts.data_processing.aca_author_contract import aca_author_signature
from scripts.data_processing.aca_author_features import aca_author_features
from scripts.data_processing.feature_math import pair_indices, scm_feature
from scripts.data_processing.generation_core import load_channel
from scripts.data_processing.input_contract import read_input_signature
from scripts.data_processing.sio import read_sio, read_sio_header


_FS = 1500
_ORIGINS = {
    "S5": datetime(1996, 5, 10, 23, 15, tzinfo=timezone.utc),
    "S59": datetime(1996, 5, 13, 11, 45, tzinfo=timezone.utc),
}
_FULL_SECONDS = {"S5": 4500, "S59": 3900}


def _hash(path: Path) -> str:
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def _verify_inputs(inputs: dict) -> None:
    for name, expected in inputs.items():
        if not isinstance(expected, str) or re.fullmatch(r"[0-9a-f]{64}", expected) is None:
            raise ValueError("ACA2025 input requires a lowercase SHA256.")
        path = Path(name)
        if not path.is_absolute() or not path.is_file() or _hash(path) != expected:
            raise ValueError(f"ACA2025 input SHA256 mismatch: {name}")


def _check_plan(config: dict) -> None:
    fields = {"schema", "profile", "inputs", "s5_mat", "s59_sio", "s5_range", "s59_range", "positions", "split_seed"}
    if not isinstance(config, dict) or set(config) != fields or config["schema"] != DATA_PLAN_SCHEMA:
        raise ValueError("Invalid ACA2025 data plan fields or schema.")
    mats = config["s5_mat"]
    if not isinstance(mats, list) or len(mats) != 21:
        raise ValueError("ACA2025 requires all 21 ordered S5 VLA MAT files.")
    if any(Path(name).name != f"S5_VLA_NO_{index}.mat" for index, name in enumerate(mats, 1)):
        raise ValueError("ACA2025 S5 MAT inputs must follow official SIO order.")
    if Path(config["s59_sio"]).name != "J1341145.vla.21els.sio.gz":
        raise ValueError("ACA2025 requires the official S59 VLA recording.")
    for event in ("S5", "S59"):
        if Path(config[event.lower() + "_range"]).name != f"SproulToVLA.{event}.txt":
            raise ValueError("ACA2025 requires the published event-specific range tables.")
    paths = [*mats, config["s59_sio"], config["s5_range"], config["s59_range"], config["positions"]]
    if not isinstance(config["inputs"], dict) or len(set(paths)) != len(paths) or set(paths) != config["inputs"].keys():
        raise ValueError("ACA2025 requires exactly the consumed pinned input files.")
    study_partitions(config["profile"], config["split_seed"])


def _range_rows(path: Path, event: str) -> tuple[np.ndarray, np.ndarray]:
    start = _ORIGINS[event]
    year_start = datetime(1996, 1, 1, tzinfo=timezone.utc)
    times, ranges = [], []
    for line in path.read_text(encoding="ascii").splitlines()[1:]:
        day, clock, _duration, km = line.split()
        hh, mm = map(int, clock.split(":"))
        date = year_start + timedelta(days=int(day) - 1, hours=hh, minutes=mm)
        times.append((date - start).total_seconds())
        ranges.append(float(km))
    offsets, distances = np.asarray(times), np.asarray(ranges)
    expected = (0, 4620) if event == "S5" else (60, 4020)
    if (len(offsets) < 2 or (offsets[0], offsets[-1]) != expected or np.any(np.diff(offsets) <= 0)
            or not np.isfinite(distances).all() or np.any(distances <= 0)):
        raise ValueError(f"{event} published range table does not match the audited absolute-time support.")
    return offsets, distances


def _audio(config: dict, event: str, first: int, stop: int) -> np.ndarray:
    bounds = (first * _FS, stop * _FS)
    expected_frames = _FULL_SECONDS[event] * _FS
    if event == "S59":
        path = Path(config["s59_sio"])
        header = read_sio_header(path)
        if (header.channel_count != 21 or header.frame_count != expected_frames or header.sample_dtype.str != ">f4"):
            raise ValueError("S59 header does not match the audited 21-channel recording.")
        # A single forward gzip traversal for all selected channels and samples.
        return read_sio(path, channels=range(21), start=bounds[0], stop=bounds[1])
    audio = np.empty((21, bounds[1] - bounds[0]), dtype=np.float64)
    for index, name in enumerate(config["s5_mat"]):
        channel = load_channel(Path(name))
        if len(channel) != expected_frames:
            raise ValueError("S5 MAT length does not match the audited full SIO recording.")
        audio[index] = channel[bounds[0]:bounds[1]]
    return audio


def _build_event(config: dict, event: str, output: Path, positions: np.ndarray, partitions: dict) -> dict:
    first, stop = WINDOWS[config["profile"]][event]
    audio = _audio(config, event, first, stop)
    offsets, raw_ranges = _range_rows(Path(config[event.lower() + "_range"]), event)
    return {
        role: _build_file(profile=config["profile"], event=event, role=role, output=output, positions=positions,
                          audio=audio, first=first, windows=np.asarray(dataset_window_ids(partitions, event, role)),
                          offsets=offsets, raw_ranges=raw_ranges)
        for role in ("fit", "heldout")
    }


def _build_file(*, profile, event, role, output, positions, audio, first, windows, offsets, raw_ranges):
    labels = np.interp(windows + 0.5, offsets, raw_ranges, left=np.nan, right=np.nan)
    if not np.isfinite(labels).all():
        raise ValueError("ACA2025 selected an unsupported label time.")
    pair_i, pair_j = pair_indices(21, diagonal=True)
    bins = np.asarray(CARRIER_HZ, dtype=np.int64)
    path = output / (event + "-" + role + ".h5")
    temporary = path.with_suffix(".h5.tmp")
    count = len(windows)
    with h5py.File(temporary, "x") as h5:
        h5.attrs.update(schema=DATA_SCHEMA, pack="base_pack", study=STUDY, event=event,
                        audio_start_utc=_ORIGINS[event].isoformat(), profile=profile, role=role)
        def column(name, value):
            h5.create_dataset(name, data=np.asarray(value).reshape(-1, 1))
        column("y_range_km", labels.astype(np.float32))
        column("valid_sample", np.ones(count, dtype=np.uint8))
        column("split/source_segment_idx", windows + 1)
        for name, values in {
            "window_start_s": windows, "window_center_s": windows + .5, "window_stop_s": windows + 1,
            "sample_start_idx": windows * _FS + 1, "sample_stop_idx": (windows + 1) * _FS,
        }.items():
            column("time/" + name, values)
        column("range/range_time_s", offsets)
        column("range/range_km_raw", raw_ranges)
        column("array/element_idx", np.arange(1, 22))
        column("array/physical_element_id", positions[:, 0].astype(np.int64))
        column("array/depth_m", positions[:, 1])
        column("frequency/freq_hz", bins)
        column("pair/numerator_element_idx", pair_i + 1)
        column("pair/denominator_element_idx", pair_j + 1)
        shape = (len(pair_i), len(bins), 2)
        carrier = h5.create_dataset("X", shape=(count, *shape), dtype="float32", chunks=(1, *shape),
                                    compression="lzf", shuffle=True)
        order = "sample,pair,frequency,real_imag"
        carrier.attrs.update(axis_order=order, storage_axis_order=order,
                             scope="real SCM carrier only; the ACA network consumes native features")
        native = h5.create_group("aca_author")
        datasets = {}
        for local, row in enumerate(windows):
            start = (int(row) - first) * _FS
            sample = audio[:, start:start + _FS]
            features, meta = aca_author_features(sample, _FS)
            if local == 0:
                meta["record_centering"] = "none"
                native.attrs["feature_metadata_json"] = json.dumps(meta, sort_keys=True)
                for key, value in features.items():
                    datasets[key] = native.create_dataset(key, shape=(count, *value.shape), dtype="float32",
                                                          chunks=(1, *value.shape), compression="lzf", shuffle=True)
                    datasets[key].attrs["axis_order"] = "sample," + ",".join(meta[key + "_axis_order"])
            for key, value in features.items():
                datasets[key][local] = value
            scm, _ = scm_feature(sample, _FS, _FS, bins, pair_i, pair_j)
            carrier[local] = np.stack((scm.real, scm.imag), axis=-1).astype(np.float32)
            if (local + 1) % 250 == 0:
                print(f"ACA2025 {event}-{role}: generated {local + 1}/{count} native windows", flush=True)
        native_signature = aca_author_signature(h5, count=count, elements=21)
        input_signature = read_input_signature(h5, (2, len(pair_i), len(bins)), "SCM")
    temporary.replace(path)
    return {"path": str(path), "sha256": _hash(path), "input_signature": input_signature,
            "native_input_signature": native_signature, "samples": count, "size_bytes": path.stat().st_size}


def prepare_aca2025(*, config: dict, output_dir: Path) -> dict:
    """Write pinned, HDF5-native features and fixed label partitions in a new directory."""
    _check_plan(config)
    _verify_inputs(config["inputs"])
    output = Path(output_dir).absolute()
    partitions = study_partitions(config["profile"], config["split_seed"])
    windows = sum(len(dataset_window_ids(partitions, event, role))
                  for event in ("S5", "S59") for role in ("fit", "heldout"))
    # Uncompressed native and SCM footprint, plus HDF5 metadata/headroom.
    reserve_bytes = windows * 4 * (231 * 75 * 64 + 231 * len(CARRIER_HZ) * 2) + 1024**3
    if shutil.disk_usage(output.parent).free < reserve_bytes:
        raise ValueError(f"Insufficient space for the ACA2025 data build ({reserve_bytes} bytes required).")
    positions = np.loadtxt(config["positions"])[::-1]
    if positions.shape != (21, 2) or not np.isfinite(positions).all() or not np.all(np.diff(positions[:, 1]) > 0):
        raise ValueError("ACA2025 requires the official reversed 21-channel VLA position table.")
    output.mkdir(exist_ok=False)
    events = {event: _build_event(config, event, output, positions, partitions) for event in ("S5", "S59")}
    for key in ("input_signature", "native_input_signature"):
        if any(record[key] != events["S5"]["fit"][key] for event in events.values() for record in event.values()):
            raise ValueError("S5 and S59 ACA2025 input signatures differ.")
    _verify_inputs(config["inputs"])
    manifest = output / "manifest.json"
    report = {"schema": DATA_SCHEMA, "pack": "base_pack", "study": STUDY, "status": "PASS",
              "profile": config["profile"], "inputs": config["inputs"], "events": events,
              "partitions": partitions, "storage": "physical fit/heldout HDF5 isolation; unused target windows not materialized",
              "label_alignment": "UTC table time relative to recording start; window-center linear interpolation; no extrapolation",
              "s59_excluded_unlabeled_original_windows": [0, 60], "range_source": "UCSD SproulToVLA published table",
              "channel_order": "official shallow-to-deep SIO order, positions table reversed; no centering"}
    manifest.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    return {"status": "PASS", "manifest": {"path": str(manifest), "sha256": _hash(manifest)}}
