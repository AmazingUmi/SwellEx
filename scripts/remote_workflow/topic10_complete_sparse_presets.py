#!/usr/bin/env python3
"""Deterministic preset and plan generator for Topic 10 complete field methods vs CPK-Net.

Pure standard library only. Generates:
1. ``cpk_aligned_toml/``: 24 frozen TOML presets (Q1/Q2 x strides {1,2,4,8} x seeds {2026,2027,2028},
   methods=["SCM"], networks=["complex_BridgeProtoNet"], batch_size=16, val_gap_s=2.0,
   verbatim [dataset]/[rbd]/[scm]/[grnn] from Topic 06 Part A2 for 100% SKIP live SCM cache reuse).
2. ``nativeq_gate_plans/``: 3 frozen 1-epoch Q4 stride=8 gate JSON plans
   (ACA_Author, LD_Paper, MTCL_Paper, seed=2026, epochs=1, train_subsample_stride=8).
3. ``nativeq_formal_plans/``: 108 frozen 100-epoch formal JSON plans
   (3 models x 4 protocols Q1-Q4 x 3 sparse strides {2,4,8} x 3 seeds {2026,2027,2028}),
   generated strictly after the 3 Native-Q gates pass and supply their run IDs and report SHA256s.
4. ``README.md`` summarizing directory structure, cache keys, and wave budget.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import sys
import tomllib

PROJECT = Path(__file__).resolve().parents[2]
if str(PROJECT) not in sys.path:
    sys.path.insert(0, str(PROJECT))

from scripts.data_processing.native_q_contract import SUPPORTED_SUBSAMPLE_STRIDES
from scripts.remote_workflow.config import load_config
from scripts.remote_workflow.paper_study import validate_plan

PRESETS_ROOT = PROJECT / "scripts/remote_workflow/presets/academic_baselines/topic10_complete_sparse"
TOPIC06_MAIN_BS16 = PROJECT / "scripts/remote_workflow/presets/small_sample_generalization/topic06_bridge_sota/main_bs16"

PROTOCOLS: tuple[str, ...] = ("Q1", "Q2", "Q3", "Q4")
ALIGNED_CPK_PROTOCOLS: tuple[str, ...] = ("Q1", "Q2")
COMPLETE_MODELS: tuple[str, ...] = ("ACA_Author", "LD_Paper", "MTCL_Paper")
SEEDS: tuple[int, ...] = (2026, 2027, 2028)
SPARSE_STRIDES: tuple[int, ...] = (2, 4, 8)
STRIDE_TO_FRAC: dict[int, str] = {1: "f100", 2: "f050", 4: "f025", 8: "f012"}

FROZEN_LIVE_SCM_CACHE_KEYS: dict[str, str] = {
    "Q1": "f698683363a60709e8b35f632cc4cafa912df9ddb7376acd3b622fb1492c5879",
    "Q2": "22e7e86fb5f7ae88ac24d9bf61b25c3c3f5c423eeca5951be768bca1959a2ee2",
    "Q3": "7d0756ce09ef89f5eec4ba3f57f400949cced41a975f9317bb4435aa8e61a11b",
    "Q4": "2ba63a9ae9b01a191beef0826dc725e77189ab4e33a6f02f02b6e934e8c85877",
}

NATIVE_Q_PREPARED_DATA: dict[str, object] = {
    "run_id": "20261109T023115Z-base-full-SCM-ACA_Author+LD_Paper+MTCL_Paper-33ba4966",
    "manifest": {
        "path": "/mnt/SDD/project/SwellEx_validation/datasets/paper_studies/native_q/v1/manifest.json",
        "sha256": "c80e5186cd75468115a28475e1c43ad295cc471a164801b824a27ab3f479ed22",
    },
}

NATIVE_Q_WARM_STARTS: dict[str, dict[str, object] | None] = {
    "ACA_Author": None,
    "LD_Paper": {
        "run_id": "20261109T050111Z-base-full-SCM-LD_Paper-97bcf12b",
        "checkpoint": {
            "path": "/mnt/SDD/project/SwellEx_validation/runs/20261109T050111Z-base-full-SCM-LD_Paper-97bcf12b/study/source/best.pt",
            "sha256": "f7eac123f751da65d01d0c183b21cd5d9965e89e34b0b674a4b5ab2443bb387e",
        },
        "manifest": {
            "path": "/mnt/SDD/project/SwellEx_validation/runs/20261109T050111Z-base-full-SCM-LD_Paper-97bcf12b/study/source/manifest.json",
            "sha256": "ed54f7e135260978d9f5ae2359cc128d2407af12d2b22002474b4569c3fb8265",
        },
    },
    "MTCL_Paper": {
        "run_id": "20261109T022017Z-base-full-SCM-MTCL_Paper-deb220c0",
        "checkpoint": {
            "path": "/mnt/SDD/project/SwellEx_validation/runs/20261109T022017Z-base-full-SCM-MTCL_Paper-deb220c0/study/source/best.pt",
            "sha256": "23a62609561d51fc766d6d6d5d77fb7512984efd3588003db05181c4c596fb08",
        },
        "manifest": {
            "path": "/mnt/SDD/project/SwellEx_validation/runs/20261109T022017Z-base-full-SCM-MTCL_Paper-deb220c0/study/source/manifest.json",
            "sha256": "3130ac3bd37ec1372603ef4a2a09e6baf32a6d5a2e89a506322310db1d40b56b",
        },
    },
}

GATE_PURPOSE = (
    "Topic 10 Wave 0 1-epoch Native-Q sparse subsampling engineering gate on Q4 @ 12.5% "
    "(train_subsample_stride=8, N_train=61, seed=2026, heldout_evaluated=false)."
)

FORMAL_PURPOSE = (
    "Topic 10 cross-density complete field method alignment on frozen Native-Q partitions. "
    "Deterministic chronological endpoint-preserving subsampling (stride in {2,4,8}), "
    "100 target epochs with model-native frozen optimizer/batch policy, earliest-tie "
    "validation RMSE checkpoint selection, and single held-out evaluation."
)


def _format_toml_value(value: object) -> str:
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, int):
        return str(value)
    if isinstance(value, float):
        if value == 0.0:
            return "0.0"
        if abs(value) < 1e-3 or abs(value) >= 1e6:
            text = f"{value:.12g}"
            return text if ("e" in text or "E" in text or "." in text) else f"{text}.0"
        return repr(value)
    if isinstance(value, str):
        return json.dumps(value)
    if isinstance(value, list):
        return "[" + ", ".join(_format_toml_value(item) for item in value) + "]"
    raise TypeError(f"Unsupported TOML value type: {type(value).__name__}")


def render_cpk_aligned_toml(protocol: str, stride: int, seed: int, *, template_root: Path = TOPIC06_MAIN_BS16) -> str:
    """Render one Topic 10 Q1/Q2 val_gap_s=2.0 CPK-Net TOML from Topic 06 Part A2."""
    if protocol not in ALIGNED_CPK_PROTOCOLS:
        raise ValueError(f"Expected Q1 or Q2 for aligned CPK-Net TOML, got {protocol!r}")
    if stride not in SUPPORTED_SUBSAMPLE_STRIDES:
        raise ValueError(f"Unsupported stride: {stride!r}")
    if seed not in SEEDS:
        raise ValueError(f"Unsupported seed: {seed!r}")
    frac = STRIDE_TO_FRAC[stride]
    q_lower = protocol.lower()
    src_path = template_root / f"{q_lower}_{frac}_s{seed}.toml"
    raw = tomllib.loads(src_path.read_text(encoding="utf-8"))

    lines = [
        f"# Topic 10 strict window-aligned CPK-Net preset ({protocol}, {frac}, stride={stride}, seed={seed}).",
        f"# Derived verbatim from Topic 06 Part A2 ({src_path.name}) with methods=[\"SCM\"] and val_gap_s=2.0.",
        f"# Zero-regeneration cache contract: hits live {protocol} SCM cache key {FROZEN_LIVE_SCM_CACHE_KEYS[protocol]}.",
        "schema_version = 1",
        "",
        "[experiment]",
        'methods = ["SCM"]',
        'networks = ["complex_BridgeProtoNet"]',
        "",
        "[remote]",
    ]
    for key in ("host", "repository", "workspace", "base_python", "uv"):
        lines.append(f"{key} = {_format_toml_value(raw['remote'][key])}")

    lines.extend(["", "[validation]"])
    for key in ("device", "seed", "threads", "quick_timeout_s", "generation_timeout_s", "training_timeout_s"):
        val = seed if key == "seed" else raw["validation"][key]
        lines.append(f"{key} = {_format_toml_value(val)}")

    lines.extend(["", "[dataset]"])
    ds = raw["dataset"]
    for key, value in ds.items():
        if key == "frequency_selection_config":
            continue
        lines.append(f"{key} = {_format_toml_value(value)}")

    lines.extend(["", "[dataset.frequency_selection_config]"])
    for key, value in ds["frequency_selection_config"].items():
        lines.append(f"{key} = {_format_toml_value(value)}")

    lines.extend(["", "[rbd]"])
    for key, value in raw["rbd"].items():
        if key == "multipath_options":
            continue
        lines.append(f"{key} = {_format_toml_value(value)}")

    lines.extend(["", "[rbd.multipath_options]"])
    for key, value in raw["rbd"]["multipath_options"].items():
        lines.append(f"{key} = {_format_toml_value(value)}")

    lines.extend(["", "[scm]"])
    for key, value in raw["scm"].items():
        lines.append(f"{key} = {_format_toml_value(value)}")

    lines.extend(["", "[training]"])
    tr = dict(raw["training"])
    tr["val_gap_s"] = 2.0
    if stride == 1:
        tr.pop("train_subsample_stride", None)
    else:
        tr["train_subsample_stride"] = stride
    for key, value in tr.items():
        lines.append(f"{key} = {_format_toml_value(value)}")

    lines.extend(["", "[grnn]"])
    for key, value in raw["grnn"].items():
        if key == "sigma_candidates":
            lines.append("sigma_candidates = [")
            for idx in range(0, len(value), 10):
                chunk = ", ".join(f"{x:.2f}" for x in value[idx : idx + 10])
                lines.append(f"    {chunk},")
            lines.append("]")
        else:
            lines.append(f"{key} = {_format_toml_value(value)}")
    return "\n".join(lines) + "\n"


def build_gate_plan(model: str) -> dict[str, object]:
    """Build one Wave 0 1-epoch Q4 stride=8 Native-Q gate plan."""
    if model not in COMPLETE_MODELS:
        raise ValueError(f"Unknown complete field model: {model!r}")
    plan = {
        "schema_version": 1,
        "study": "nativeq-target",
        "profile": "gate",
        "gate": None,
        "purpose": GATE_PURPOSE,
        "data": {
            "prepared": NATIVE_Q_PREPARED_DATA,
            "warm_start": NATIVE_Q_WARM_STARTS[model],
        },
        "case": {
            "protocol": "Q4",
            "model": model,
            "seed": 2026,
            "epochs": 1,
            "train_subsample_stride": 8,
        },
    }
    return validate_plan(plan)


def build_formal_plan(
    *,
    protocol: str,
    model: str,
    stride: int,
    seed: int,
    gate_run_id: str,
    gate_report_sha256: str,
) -> dict[str, object]:
    """Build one formal 100-epoch Native-Q sparse target plan referencing its passing gate."""
    if protocol not in PROTOCOLS:
        raise ValueError(f"Unknown protocol: {protocol!r}")
    if model not in COMPLETE_MODELS:
        raise ValueError(f"Unknown model: {model!r}")
    if stride not in SPARSE_STRIDES:
        raise ValueError(f"Formal sparse plans expect stride in {SPARSE_STRIDES}, got {stride!r}")
    if seed not in SEEDS:
        raise ValueError(f"Unknown seed: {seed!r}")
    plan = {
        "schema_version": 1,
        "study": "nativeq-target",
        "profile": "formal",
        "gate": {
            "run_id": gate_run_id,
            "report_sha256": gate_report_sha256,
        },
        "purpose": FORMAL_PURPOSE,
        "data": {
            "prepared": NATIVE_Q_PREPARED_DATA,
            "warm_start": NATIVE_Q_WARM_STARTS[model],
        },
        "case": {
            "protocol": protocol,
            "model": model,
            "seed": seed,
            "epochs": 100,
            "train_subsample_stride": stride,
        },
    }
    return validate_plan(plan)


def write_wave0_pre_gate_assets(output_root: Path = PRESETS_ROOT, *, template_root: Path = TOPIC06_MAIN_BS16) -> dict[str, int]:
    """Generate 24 aligned CPK-Net TOMLs, 3 Native-Q gate JSONs, and README.md."""
    toml_dir = output_root / "cpk_aligned_toml"
    gate_dir = output_root / "nativeq_gate_plans"
    toml_dir.mkdir(parents=True, exist_ok=True)
    gate_dir.mkdir(parents=True, exist_ok=True)

    toml_count = 0
    for protocol in ALIGNED_CPK_PROTOCOLS:
        q_lower = protocol.lower()
        for stride in SUPPORTED_SUBSAMPLE_STRIDES:
            frac = STRIDE_TO_FRAC[stride]
            for seed in SEEDS:
                dest = toml_dir / f"{q_lower}_{frac}_s{seed}.toml"
                dest.write_text(
                    render_cpk_aligned_toml(protocol, stride, seed, template_root=template_root),
                    encoding="utf-8",
                )
                load_config(dest)
                toml_count += 1

    gate_count = 0
    for model in COMPLETE_MODELS:
        plan = build_gate_plan(model)
        dest = gate_dir / f"Q4-{model}-s8-gate.json"
        dest.write_text(json.dumps(plan, indent=2) + "\n", encoding="utf-8")
        gate_count += 1

    write_presets_readme(output_root)
    return {"cpk_aligned_toml": toml_count, "nativeq_gate_plans": gate_count}


def write_formal_plans(
    gates: dict[str, dict[str, str]],
    output_root: Path = PRESETS_ROOT,
) -> dict[str, object]:
    """Generate all 108 frozen formal JSON plans after the 3 Native-Q gates pass."""
    if set(gates) != set(COMPLETE_MODELS):
        raise ValueError(f"Gates must cover exactly {COMPLETE_MODELS}, got {sorted(gates)}")
    formal_dir = output_root / "nativeq_formal_plans"
    formal_dir.mkdir(parents=True, exist_ok=True)
    written: list[dict[str, object]] = []
    for stride in SPARSE_STRIDES:
        for protocol in PROTOCOLS:
            for model in COMPLETE_MODELS:
                gate = gates[model]
                for seed in SEEDS:
                    plan = build_formal_plan(
                        protocol=protocol,
                        model=model,
                        stride=stride,
                        seed=seed,
                        gate_run_id=gate["run_id"],
                        gate_report_sha256=gate["report_sha256"],
                    )
                    filename = f"{protocol}-{model}-s{stride}-seed{seed}.json"
                    dest = formal_dir / filename
                    payload = (json.dumps(plan, indent=2) + "\n").encode("utf-8")
                    dest.write_bytes(payload)
                    written.append({
                        "path": dest.relative_to(output_root).as_posix(),
                        "protocol": protocol,
                        "model": model,
                        "stride": stride,
                        "seed": seed,
                        "sha256": hashlib.sha256(payload).hexdigest(),
                    })
    write_presets_readme(output_root, gates=gates)
    return {"count": len(written), "files": written}


def write_presets_readme(output_root: Path = PRESETS_ROOT, *, gates: dict[str, dict[str, str]] | None = None) -> None:
    lines = [
        "# 专题 10 冻结预设与计划：`topic10_complete_sparse`",
        "",
        "本目录存放专题 10（完整领域方法跨密度对齐基准与 `CPK-Net` 同窗补跑）的冻结预设与 JSON 计划：",
        "",
        "| 子目录 | 角色 | 文件数 | 说明 |",
        "|---|---|---:|---|",
        "| `cpk_aligned_toml/` | `CPK-Net` `Q1/Q2` 严格同窗对齐（`val_gap_s = 2.0`） | 24 | `SCM` / `complex_BridgeProtoNet` / `bs=16` / `4 密度 × 3 种子`（Wave 1 端点 12 + Wave 2 中间档 12） |",
        "| `nativeq_gate_plans/` | Wave 0 Native-Q 稀疏门禁计划 | 3 | `ACA_Author` / `LD_Paper` / `MTCL_Paper` 在 `Q4 @ 12.5% (stride=8, N_train=61)` 单轮门禁 |",
        "| `nativeq_formal_plans/` | Wave 1 + Wave 2 Native-Q 正式计划 | 108 | `3 模型 × Q1–Q4 × stride {2,4,8} × 3 种子`（Wave 1 `stride=8` 36 份 + Wave 2 `stride=2/4` 72 份） |",
        "",
        "## 零重生成缓存与资产绑定",
        "",
        f"- `Q1` 活体 SCM 缓存键：`{FROZEN_LIVE_SCM_CACHE_KEYS['Q1']}`（全部 12 份 Q1 TOML 强制 `data_generation == SKIP`）",
        f"- `Q2` 活体 SCM 缓存键：`{FROZEN_LIVE_SCM_CACHE_KEYS['Q2']}`（全部 12 份 Q2 TOML 强制 `data_generation == SKIP`）",
        f"- Native-Q 迁移准备清单：`{NATIVE_Q_PREPARED_DATA['manifest']['path']}`（SHA256 `{NATIVE_Q_PREPARED_DATA['manifest']['sha256']}`）",
        "- `LD_Paper` 仿真源权重：`20261109T050111Z-base-full-SCM-LD_Paper-97bcf12b`（`f7eac123...`）",
        "- `MTCL_Paper` 仿真源权重：`20261109T022017Z-base-full-SCM-MTCL_Paper-deb220c0`（`23a62609...`）",
        "- `ACA_Author`：`warm_start = null`（逐格从头训练）",
        "",
    ]
    if gates:
        lines.extend([
            "## Wave 0 Native-Q 门禁锚点",
            "",
            "| 模型 | Gate Run ID | Report SHA256 |",
            "|---|---|---|",
        ])
        for model in COMPLETE_MODELS:
            g = gates[model]
            lines.append(f"| `{model}` | `{g['run_id']}` | `{g['report_sha256']}` |")
        lines.append("")
    (output_root / "README.md").write_text("\n".join(lines), encoding="utf-8")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    p_pre = sub.add_parser("pre-gate", help="Generate 24 CPK TOMLs and 3 Native-Q gate JSON plans.")
    p_pre.add_argument("--output-root", type=Path, default=PRESETS_ROOT)
    p_formal = sub.add_parser("formal", help="Generate 108 formal Native-Q JSON plans from passing gate anchors.")
    p_formal.add_argument("--gates-json", type=Path, required=True, help="JSON mapping model -> {run_id, report_sha256}.")
    p_formal.add_argument("--output-root", type=Path, default=PRESETS_ROOT)
    args = parser.parse_args(argv)

    if args.command == "pre-gate":
        result = write_wave0_pre_gate_assets(args.output_root)
        print(json.dumps(result, indent=2))
        return 0
    gates = json.loads(args.gates_json.read_text(encoding="utf-8"))
    result = write_formal_plans(gates, args.output_root)
    print(json.dumps({"count": result["count"]}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
