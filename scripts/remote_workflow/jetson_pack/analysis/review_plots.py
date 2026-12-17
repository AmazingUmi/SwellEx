"""J-02 review-only exports from the three signed-off J-01 CSVs.

Table-only checks use an isolated tmp directory. Export a formal revision
once on haiqin with --figure-dir and --allow-review-render.
REVIEW permits review display, never publication or scientific sign-off.
"""
from __future__ import annotations

import argparse
import csv
from decimal import Decimal, InvalidOperation
from itertools import combinations
import math
import os
from pathlib import Path

from scripts.remote_workflow.jetson_pack.analysis import plots
from scripts.remote_workflow.jetson_pack.dispatch import plan as ep
from scripts.remote_workflow.jetson_pack.verification import task_record

CLAIM = ("claim_id", "source_key")
FIELDS = ("panel", "config_id", "method", "density", "backend", "mode", "metric",
          "value", "unit", "status", "proxy", "sampled", "cv_failed", *CLAIM,
          "batch", "precision_source", "measurement")
# Metric -> label, unit, displayed decimal places. Raw CSV strings are never rounded.
METRICS = {
    "mae_m": ("MAE", "m", 2), "size_mib": ("Inference payload", "MiB", 4),
    "startup_mib": ("Startup RSS max", "MiB", 2), "steady_mib": ("Steady RSS median", "MiB", 2),
    "mean_ms": ("Mean latency", "ms", 3), "p99_ms": ("Pooled P99", "ms", 3),
    "max_ms": ("Max latency", "ms", 3), "timeouts": ("Timeouts", "count", 0),
    "cv_pct": ("CV", "%", 2), "power_w": ("1 Hz total", "W", 3),
    "frontend_ms": ("Frontend", "ms", 3), "transfer_ms": ("Transfer", "ms", 3),
    "inference_ms": ("Inference", "ms", 3), "residual_ms": ("Residual", "ms", 3),
    "idle_w": ("Idle", "W", 3),
}
PANELS = {"table": tuple(METRICS)[:10], "tradeoff": ("mae_m", "mean_ms", "size_mib"),
          "replay": ("frontend_ms", "transfer_ms", "inference_ms", "residual_ms", "power_w", "idle_w")}
CPK = ("cpk_Q3_full", "cpk_Q3_sparse")
TABLE_KEYS = [(c, b, "15W") for c in CPK for b in ("cpu1", "trt_accel", "gpu_native")]
BACKENDS = {"cpu1", "cpu4", "gpu_native", "gpu_static", "trt_accel", "trt_fp32"}
BANNER = plots.validate_summary_gate({"r1_strict_original_spec_status": "FAIL"},
                                     allow_review_render=True)["_review_banner"]


def _read(path, required):
    if path.is_symlink():
        raise ValueError("redirected J-02 input")
    with path.open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream, strict=True)
        names = reader.fieldnames or []
        if len(set(names)) != len(names) or not set(required) <= set(names):
            raise ValueError(f"{path}: missing or duplicate fields")
        for row in reader:
            if None in row or any(row[k] is None or row[k].strip() != row[k]
                                  or (not row[k] and k != "value") for k in required):
                raise ValueError(f"{path}:{reader.line_num}: missing or malformed fields")
            yield {k: row[k] for k in required}


def _display(row):
    metric, status, raw = row["metric"], row["status"], row["value"]
    _, unit, digits = METRICS[metric]
    if unit != row["unit"] or status not in {"MISSING", "NA", "OK", "FAIL"}:
        raise ValueError(f"{metric}: invalid unit or status")
    if (status in {"MISSING", "NA"} and raw) or (status == "OK" and not raw):
        raise ValueError(f"{metric}: value contradicts status")
    number = ""
    if raw:
        try:
            value = Decimal(raw)
        except InvalidOperation as exc:
            raise ValueError(f"{metric}: invalid number") from exc
        if not math.isfinite(value) or (value < 0 and metric != "residual_ms"):
            raise ValueError(f"{metric}: invalid range")
        if metric == "timeouts" and value != int(value):
            raise ValueError("non-integral timeout count")
        if metric == "cv_pct" and (value >= 10) != (row["cv_failed"] == "1"):
            raise ValueError("CV flag disagrees with unrounded percentage")
        number = f"{value:.{digits}f}"
        if Decimal(number) == 0:
            number = number.lstrip("-")
    labels = {"FAIL": "未通过", "MISSING": "缺测", "NA": "不适用"}
    return digits, number if status == "OK" else labels[status]


def _flags(row):
    return [name for name in ("proxy", "sampled", "cv_failed") if row[name] == "1"]


def prepare(folder: Path):
    released = {}
    for row in _read(folder / "claims.csv", (*CLAIM, "release")):
        key = row["claim_id"], row["source_key"]
        if key in released:
            raise ValueError(f"duplicate claim/source {key}")
        released[key] = row["release"]
    groups = {panel: {} for panel in PANELS}
    evidence = {}
    path_flags = {}
    for filename, panels in (("table-data.csv", ("table",)), ("plot-data.csv", ("tradeoff", "replay"))):
        for r in _read(folder / filename, FIELDS):
            panel, metric = r["panel"], r["metric"]
            key = cid, backend, mode = r["config_id"], r["backend"], r["mode"]
            if released.get((r["claim_id"], r["source_key"])) != "REVIEW":
                raise ValueError(f"{key}: no REVIEW release for claim/source")
            if panel not in panels or metric not in PANELS[panel] or backend not in BACKENDS:
                raise ValueError(f"{key}: invalid panel, metric or backend")
            if mode not in (("10W", "15W") if panel == "replay" else ("15W",)):
                raise ValueError(f"{key}: wrong power mode")
            if any(r[f] not in ("0", "1") for f in ("proxy", "sampled", "cv_failed")):
                raise ValueError(f"{key}: invalid flag")
            if panel == "tradeoff":
                spec = plots.PARETO_BY_CONFIG.get(cid)
                if not spec or r["method"] != spec["method"] or int(r["proxy"]) != spec["is_proxy"]:
                    raise ValueError(f"{key}: invalid Q3 method or proxy")
            elif cid not in CPK or r["method"] != "CPK-Net" or r["proxy"] != "0":
                raise ValueError(f"{key}: expected a direct CPK-Net Q3 path")
            if (backend == "gpu_native" and metric in ("startup_mib", "steady_mib")
                    and r["status"] not in ("NA", "MISSING")):
                raise ValueError(f"{key}: no independent GPU reference RSS in Plan B")
            if r["density"] != cid.rsplit("_", 1)[1]:
                raise ValueError(f"{key}: wrong resource density")
            group = groups[panel].setdefault(key, {})
            if metric in group:
                raise ValueError(f"{key}: duplicate {metric}")
            # A repeated historical path must keep its CV/sample warnings in every panel.
            flags = _flags(r)
            if path_flags.setdefault(key, flags) != flags:
                raise ValueError(f"{key}: inconsistent path flags across metrics or panels")
            r["digits"], r["display"] = _display(r)
            r["eligible"] = int(r["status"] == "OK" and not flags)
            # Historical multi-seed and deployed MAE may legitimately differ.
            # Only compare observations with identical provenance.
            origin = (key, metric, r["batch"], r["source_key"], r["measurement"], r["precision_source"])
            raw = Decimal(r["value"]) if r["value"] else None
            observation = raw, r["status"]
            if evidence.setdefault(origin, observation) != observation:
                raise ValueError(f"{key}: conflicting value or status for {metric} from one source")
            group[metric] = r
    if set(groups["table"]) != set(TABLE_KEYS):
        raise ValueError("expected exactly six CPK-Net table paths")
    for panel, paths in groups.items():
        if not paths or any(set(g) != set(PANELS[panel]) for g in paths.values()):
            raise ValueError(f"{panel}: missing metrics; use explicit MISSING or NA rows")
    for cid, backend, mode in groups["replay"]:
        other = "10W" if mode == "15W" else "15W"
        if (cid, backend, other) not in groups["replay"]:
            raise ValueError(f"unpaired replay path {cid} {backend}")
    return groups


def _label(metric):
    title, unit, _ = METRICS[metric]
    return f"{title} ({unit})"


def _table(rows):
    metrics = PANELS["table"]
    lines = ["# CPK-Net Q3 · 15 W", "", BANNER, "",
             "| Density | Backend | Flags | " + " | ".join(map(_label, metrics)) + " |",
             "|" + " --- |" * (3 + len(metrics))]
    for key in TABLE_KEYS:
        group = rows[key]
        flags = ", ".join(_flags(group["mae_m"])) or "—"
        cells = [group["mae_m"]["density"], key[1], flags] + [group[m]["display"] for m in metrics]
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines) + "\n"


def _render(panel, paths, target):
    # Fixed row order and separate axes avoid mixing units, modes or backends.
    from matplotlib.figure import Figure

    metrics = PANELS[panel]
    keys = sorted(paths, key=lambda key: (key[1], key[0], key[2] != "15W"))
    fig = Figure(figsize=(3.6 + 2.35 * len(metrics), max(4, 1.8 + .36 * len(keys))), layout="constrained")
    title = ("Q3 sparse MAE vs 15 W resources | fixed = density independent" if panel == "tradeoff"
             else "CPK-Net Q3 | latency decomposition and 1 Hz replay")
    fig.suptitle(title + "\n" + BANNER + "\nOpen squares: flagged observations (excluded from ranking)", fontsize=10)
    axes = fig.subplots(1, len(metrics), sharey=True)
    labels = []
    for y, key in enumerate(keys):
        group = paths[key]
        first = group[metrics[0]]
        flags = _flags(first)
        name = first["method"] + " / " + first["density"]
        labels.append("  ".join([key[1], name, key[2], *flags]))
        color = plots.COLOR_BLUE if key[2] == "15W" else plots.COLOR_VERMILION
        for ax, metric in zip(axes, metrics):
            row = group[metric]
            if row["status"] == "OK":
                ax.scatter(float(row["value"]), y, marker="s" if flags else "o", edgecolors=color,
                           facecolors="none" if flags else color)
            elif row["status"] != "MISSING":
                ax.text(.5, y, row["status"], transform=ax.get_yaxis_transform(),
                        va="center", ha="center", fontsize=8, color=plots.COLOR_DARK_GRAY)
    axes[0].set_yticks(range(len(keys)), labels, fontsize=8)
    axes[0].set_ylim(len(keys) - .5, -.5)
    for ax, metric in zip(axes, metrics):
        ax.set_title(_label(metric), fontsize=9)
        ax.grid(axis="y", alpha=.2)
        ax.tick_params(axis="x", labelsize=8)
    with target.open("xb") as stream:
        fig.savefig(stream, format="png", dpi=300, bbox_inches="tight")
    plots.verify_png_dpi(target)


def _check_paths(inputs, outputs):
    root = ep.HAIQIN_ROOT
    if Path.cwd() != root / "project":
        raise ValueError(f"run J-02 from {root / 'project'}")
    raw = [inputs, *outputs]
    paths = [p.resolve() for p in raw]
    if any(os.path.abspath(p) != str(real) for p, real in zip(raw, paths)):
        raise ValueError("redirected J-02 path")
    if any(a.is_relative_to(b) or b.is_relative_to(a) for a, b in combinations(paths, 2)):
        raise ValueError("input and output directories must be disjoint")
    source, *dest = paths
    script = Path(__file__).resolve()
    module = Path("scripts/remote_workflow/jetson_pack/analysis/review_plots.py")
    deployed = script == root / "project" / module
    if source.is_relative_to(root / "tmp"):
        parts = source.relative_to(root / "tmp").parts
        if len(parts) >= 2:
            scratch = root / "tmp" / parts[0]
            if Path(os.environ.get("TMPDIR", "")) != scratch:
                raise ValueError("use this test's absolute TMPDIR under tmp/")
            if not deployed and script not in (scratch / module, scratch / "project" / module):
                raise ValueError("use the deployed J-02 script or the same test snapshot")
            if all(p.is_relative_to(scratch) for p in dest):
                return None, source, dest
    else:
        target = root / "results/J-02" / source.name
        if source.parent == root / "bundle/J-01" and dest == [target / "data", target / "figure"]:
            if not deployed:
                raise ValueError("run the deployed J-02 script from project/")
            return source.name, source, dest
    raise ValueError("export both data and figures for one revision, or use an isolated directory under tmp/")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-dir", type=Path, required=True)
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--figure-dir", type=Path)
    parser.add_argument("--allow-review-render", action="store_true")
    args = parser.parse_args(argv)
    if bool(args.figure_dir) != args.allow_review_render:
        parser.error("--figure-dir and --allow-review-render must be supplied together")
    outputs = [args.data_dir] + ([args.figure_dir] if args.figure_dir else [])
    revision, source, dirs = _check_paths(args.input_dir, outputs)
    if any(p.exists() or p.is_symlink() for p in dirs):
        raise FileExistsError("use distinct new output directories")
    if revision is None:
        return _export(source, *dirs)

    records, results = task_record.task_folders("J-02", revision)
    if (records / "task.json").exists() or (records / "task.json").is_symlink():
        raise FileExistsError("J-02 already attempted for this revision")

    def export_revision():
        _export(source, *dirs)
        names = ("data/table.md", "data/figure-data.csv", "figure/tradeoff.png", "figure/replay.png")
        return {"files": {name: {"sha256": task_record.digest(results / name)} for name in names}}, 0

    task_record.recorded(records, "J-02", revision, task_record.digest(Path(__file__)), export_revision)


def _export(source, data_dir, figure_dir=None):
    groups = prepare(source)
    data_dir.mkdir(parents=True)
    if figure_dir:
        figure_dir.mkdir(parents=True)
    with (data_dir / "table.md").open("x", encoding="utf-8") as stream:
        stream.write(_table(groups["table"]))
    with (data_dir / "figure-data.csv").open("x", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=(*FIELDS, "digits", "display", "eligible"))
        writer.writeheader()
        for panel, paths in groups.items():
            for key in sorted(paths):
                writer.writerows(paths[key][m] for m in PANELS[panel])
    if figure_dir:
        for panel in ("tradeoff", "replay"):
            _render(panel, groups[panel], figure_dir / f"{panel}.png")


if __name__ == "__main__":
    main()
