"""Stdlib-only Topic 06 Bridge-Prototype SOTA auditor and cross-topic summarizer.

Validates an explicit JSON ledger of local ``output/data/<run_id>`` slots (supporting
the full 1,514-slot cross-topic matrix: 509 Topic 03 + 450 Topic 04 + 285 Topic 05 +
270 Topic 06, as well as standalone or partial cross-topic ledgers) without importing
numerical or neural-training libraries. Enforces:

- ``pack == "base_pack"``, ``status == "PASS"``, ``exit_code == 0``, ``not_run == []``
- Manifest / frozen source inventory / request & resolved_config SHA256 integrity
- Single frozen ``source_sha256`` gate across all Topic 06 runs by default
  (configurable via ``--allow-multiple-topic06-sha``)
- Intra-quadrant test window parity (``700 / 800 / 700 / 800 / 700``)
- ``periodic_blocked`` train/val window-budget parity (``640/321/161/81``, ``560/281/141/71``, ``480/241/121/61``)
- ``epochs == 100`` and strict ``batch_size`` (``64`` vs ``16``) separation
- Multi-source boolean flag consensus for ``complex_BridgeProtoNet`` (``bproto_*``),
  ``complex_ConformerProtoNet`` (``cproto_*``), and ``audio_ProtoKernelNet`` (``proto_*``)
- Capacity upper bound for ``complex_BridgeProtoNet`` (``<= 174,627`` SCM / ``<= 174,387`` RBD)
- Exact Near / Mid / Far bias & debiased-RMSE orthogonal decomposition (``RMSE^2 = Debiased_RMSE^2 + Bias^2``)

Emits structured Topic 06 artifacts into ``--output-dir`` (default ``output/data/topic06-bridge-sota-summary``):

- ``summary.json``
- ``slot_metrics.csv``
- ``main_matrix.csv``, ``main_matrix.md``
- ``ablation_matrix.csv``, ``ablation_matrix.md``
- ``range_zone_bias_matrix.csv``, ``range_zone_bias_matrix.md``
- ``bproto_ablation.csv``, ``bproto_ablation.md``
- ``renorm_factorial.csv``, ``renorm_factorial.md``
- ``bridge_a.csv``, ``bridge_a.md``
- ``boundary_bias.csv``, ``boundary_bias.md``
- ``diagnostics.json``

CLI::

    python3 -B scripts/remote_workflow/topic06_bridge_sota_summary.py \\
        --ledger PATH [--output-dir PATH] [--project-root PATH] \\
        [--topic06-source-sha256 HEX64] [--require-topic06-single-source-sha256] \\
        [--allow-multiple-topic06-sha]
"""
from __future__ import annotations

import argparse
from collections import defaultdict
import csv
from datetime import datetime, timezone
import hashlib
import json
import math
from pathlib import Path, PurePosixPath
import re
import statistics
import sys

PROJECT = Path(__file__).resolve().parents[2]
if str(PROJECT) not in sys.path:
    sys.path.insert(0, str(PROJECT))

from scripts.network_training.catalog import (
    ARCHITECTURES,
    TOPIC04_NEURAL_MODELS,
    TOPIC05_NEURAL_MODELS,
    TOPIC06_NEURAL_MODELS,
    architecture_family,
    resolve_selection,
)
from scripts.remote_workflow.config import subsampled_endpoint_count
from scripts.remote_workflow.metrics_contract import (
    PredictionRow,
    TIME_TOLERANCE,
    compute_prediction_metrics,
    parse_prediction_bytes,
)
from scripts.remote_workflow.packs import DEFAULT_PACK

EXPECTED_TOPIC03_SLOTS = 509
EXPECTED_TOPIC04_SLOTS = 450
EXPECTED_TOPIC05_SLOTS = 285
EXPECTED_TOPIC06_SLOTS = 270
EXPECTED_TOTAL_SLOTS = (
    EXPECTED_TOPIC03_SLOTS
    + EXPECTED_TOPIC04_SLOTS
    + EXPECTED_TOPIC05_SLOTS
    + EXPECTED_TOPIC06_SLOTS
)

DEFAULT_OUTPUT_DIR = PROJECT / "output/data/topic06-bridge-sota-summary"

QUADRANTS = ("Q1", "Q2", "Q3", "Q4", "Q5")
SCM_QUADRANTS = ("Q1", "Q2", "Q3", "Q4")
ALL_SCOPES = (*QUADRANTS, "SCM_Q1_Q4", "Q1_Q5")
VALID_STRIDES = (1, 2, 4, 8)
STRIDE_RATIO_LABELS = {1: "100%", 2: "50%", 4: "25%", 8: "12.5%"}
STRIDE_LOG2 = {1: 0.0, 2: 1.0, 4: 2.0, 8: 3.0}
VALID_NEURAL_BATCH_SIZES = (64, 16)
MAIN_NEURAL_BATCH_SIZE = 64
SENSITIVITY_NEURAL_BATCH_SIZE = 16
CANONICAL_EPOCHS = 100
VALID_TOPICS = ("topic03", "topic04", "topic05", "topic06")
VALID_GROUPS = (
    "main_matrix",
    "main_bs64",
    "main_bs16",
    "bridge_a",
    "proto_ablation",
    "cproto_ablation",
    "bproto_ablation",
    "ablation_loo",
    "batch_sensitivity",
    "batch_factorial",
    "renorm_factorial",
)

PART_SPECS: dict[str, dict[str, object]] = {
    "Part03_A1": {
        "topic": "topic03",
        "description": "Topic 03 full-budget baselines across Q1-Q5 (stride=1)",
        "expected_slots": 89,
    },
    "Part03_A2": {
        "topic": "topic03",
        "description": "Topic 03 multi-density curves across Q1-Q5 (strides=1,2,4,8)",
        "expected_slots": 360,
    },
    "Part03_B": {
        "topic": "topic03",
        "description": "Topic 03 Leave-One-Out ablations on complex_FreqConformer_LD and mtcl_Net",
        "expected_slots": 60,
    },
    "Part04_A": {
        "topic": "topic04",
        "description": "Topic 04 four audio-inspired neural models at batch_size=64 across strides=1,2,4,8",
        "expected_slots": 240,
    },
    "Part04_B": {
        "topic": "topic04",
        "description": "Topic 04 audio_ProtoKernelNet 4-way LOO ablations at batch_size=64 (100%, 12.5%)",
        "expected_slots": 120,
    },
    "Part04_C": {
        "topic": "topic04",
        "description": "Topic 04 batch_size=16 gradient-step sensitivity at 25% and 12.5%",
        "expected_slots": 90,
    },
    "Part05_A1": {
        "topic": "topic05",
        "description": "Topic 05 Bridge A (wo_bc_backbone) completions at batch_size=64 (50%, 25%)",
        "expected_slots": 30,
    },
    "Part05_A2": {
        "topic": "topic05",
        "description": "Topic 05 Bridge A (wo_bc_backbone) at batch_size=16 (25%, 12.5%)",
        "expected_slots": 30,
    },
    "Part05_B": {
        "topic": "topic05",
        "description": "Topic 05 complex_ConformerProtoNet main_matrix (60) + 4-way LOO ablations (120) at bs=64",
        "expected_slots": 180,
    },
    "Part05_C": {
        "topic": "topic05",
        "description": "Topic 05 complex_ConformerProtoNet batch_size=16 (25%, 12.5%) + cproto_wo_memrnc bs=16 (12.5%)",
        "expected_slots": 45,
    },
    "PartA1": {
        "topic": "topic06",
        "variant": "BProto_Full_bs64",
        "canonical_variant": "complex_BridgeProtoNet",
        "network": "complex_BridgeProtoNet",
        "batch_size": 64,
        "flags": (True, True, True, True),
        "strides": (1, 2, 4, 8),
        "expected_slots": 60,
        "description": "Topic 06 Part A1: complex_BridgeProtoNet Full at batch_size=64 across 100%, 50%, 25%, 12.5%",
    },
    "PartA2": {
        "topic": "topic06",
        "variant": "BProto_Full_bs16",
        "canonical_variant": "complex_BridgeProtoNet",
        "network": "complex_BridgeProtoNet",
        "batch_size": 16,
        "flags": (True, True, True, True),
        "strides": (1, 2, 4, 8),
        "expected_slots": 60,
        "description": "Topic 06 Part A2: complex_BridgeProtoNet Full at batch_size=16 across 100%, 50%, 25%, 12.5%",
    },
    "PartB": {
        "topic": "topic06",
        "variants": (
            "bproto_wo_radial_clean",
            "bproto_wo_striation_product",
            "bproto_wo_hybrid_ld",
            "bproto_wo_batch_renorm",
        ),
        "network": "complex_BridgeProtoNet",
        "batch_size": 64,
        "strides": (1, 8),
        "expected_slots": 120,
        "description": "Topic 06 Part B: 4-component Leave-One-Out ablations at batch_size=64 across 100% and 12.5%",
    },
    "PartC": {
        "topic": "topic06",
        "variant": "BProto_wo_batch_renorm_bs16",
        "canonical_variant": "bproto_wo_batch_renorm",
        "network": "complex_BridgeProtoNet",
        "batch_size": 16,
        "flags": (True, True, True, False),
        "strides": (4, 8),
        "expected_slots": 30,
        "description": "Topic 06 Part C: complex_BridgeProtoNet w/o BatchRenorm at batch_size=16 across 25% and 12.5%",
    },
}

CANONICAL_BASE_TRAIN_WINDOWS = {
    "Q1": 640,
    "Q2": 560,
    "Q3": 560,
    "Q4": 480,
    "Q5": 640,
}
CANONICAL_TEST_WINDOWS = {
    "Q1": 700,
    "Q2": 800,
    "Q3": 700,
    "Q4": 800,
    "Q5": 700,
}

# Topic 03 champion parameter counts (strict upper bound for complex_BridgeProtoNet Full).
CONFORMER_LD_ANCHOR_PARAMS = {
    "SCM": 174627,
    "RBD": 174387,
}
BRIDGE_A_ANCHOR_PARAMS = {
    "SCM": 120834,
    "RBD": 120594,
}
PARAM_PARITY_TOLERANCE_RATIO = 0.02

NEAR_UPPER_KM = 1.15
FAR_LOWER_KM = 1.65

METRIC_KEYS = (
    "mae",
    "rmse",
    "debiased_rmse",
    "bias",
    "abs_bias",
    "p95_abs",
    "near_mae",
    "near_rmse",
    "near_debiased_rmse",
    "near_bias",
    "near_abs_bias",
    "mid_mae",
    "mid_rmse",
    "mid_debiased_rmse",
    "mid_bias",
    "mid_abs_bias",
    "far_mae",
    "far_rmse",
    "far_debiased_rmse",
    "far_bias",
    "far_abs_bias",
)
RATIO_METRIC_KEYS = (
    "bias_energy_share",
    "near_bias_energy_share",
    "mid_bias_energy_share",
    "far_bias_energy_share",
)
REPORT_METRIC_FIELD_BY_KEY = {
    "mae": "mae_km",
    "rmse": "rmse_km",
    "debiased_rmse": "debiased_rmse_km",
    "bias": "bias_km",
    "p95_abs": "p95_abs_km",
}
SLOT_KM_FIELD_BY_KEY = {key: f"{key}_km" for key in METRIC_KEYS}
NONNEGATIVE_METRIC_KEYS = {
    key for key in METRIC_KEYS if not key.endswith("_bias") and key != "bias"
} | {"abs_bias", "near_abs_bias", "mid_abs_bias", "far_abs_bias"}

LFD_ALGORITHM_VERSION = "song2024_eq3_5_11_pressure_gl8_operators_v2"

CORE_OUTPUT_FILENAMES = (
    "summary.json",
    "slot_metrics.csv",
    "main_matrix.csv",
    "main_matrix.md",
    "ablation_matrix.csv",
    "ablation_matrix.md",
    "range_zone_bias_matrix.csv",
    "range_zone_bias_matrix.md",
    "bproto_ablation.csv",
    "bproto_ablation.md",
    "renorm_factorial.csv",
    "renorm_factorial.md",
    "bridge_a.csv",
    "bridge_a.md",
    "boundary_bias.csv",
    "boundary_bias.md",
    "diagnostics.json",
)
OPTIONAL_OUTPUT_FILENAMES = (
    "cproto_ablation.csv",
    "cproto_ablation.md",
    "memory_rnc_factorial.csv",
    "memory_rnc_factorial.md",
    "proto_ablation.csv",
    "proto_ablation.md",
    "batch_sensitivity.csv",
    "batch_sensitivity.md",
)
ALL_OUTPUT_FILENAMES = (*CORE_OUTPUT_FILENAMES, *OPTIONAL_OUTPUT_FILENAMES)

PROTO_ABLATION_SPECS = (
    ("audio_ProtoKernelNet", "Full: audio_ProtoKernelNet"),
    ("wo_bc_backbone", "Bridge A: w/o BCBackbone (proto_bc_backbone=false)"),
    ("wo_filter_mix", "w/o FilterMix (proto_filter_mix=false)"),
    ("wo_rnc_loss", "w/o RnCLoss (proto_rnc_loss=false)"),
    ("wo_local_residual", "w/o LocalResidual (proto_local_residual=false)"),
)
CPROTO_ABLATION_SPECS = (
    ("complex_ConformerProtoNet", "Full: complex_ConformerProtoNet"),
    ("cproto_wo_striation", "w/o StriationBranch (cproto_striation_branch=false)"),
    ("cproto_wo_contrast", "w/o ContrastCal (cproto_contrast_calibration=false)"),
    ("cproto_wo_memrnc", "w/o MemoryRnC (cproto_memory_rnc=false)"),
    ("cproto_wo_mstangent", "w/o MultiScaleTangent (cproto_multiscale_tangent=false)"),
)
BPROTO_ABLATION_SPECS = (
    ("complex_BridgeProtoNet", "Full: complex_BridgeProtoNet"),
    ("bproto_wo_radial_clean", "w/o RadialClean (bproto_radial_clean=false)"),
    ("bproto_wo_striation_product", "w/o StriationProduct (bproto_striation_product=false)"),
    ("bproto_wo_hybrid_ld", "w/o HybridLDReadout (bproto_hybrid_ld_readout=false)"),
    ("bproto_wo_batch_renorm", "w/o BatchRenorm (bproto_batch_renorm=false)"),
    ("wo_bc_backbone", "Bridge A Anchor: all 4 off (audio_ProtoKernelNet wo_bc_backbone)"),
)

PROTO_PURE_ABLATION_ONLY_VARIANTS = {
    "wo_filter_mix",
    "wo_rnc_loss",
    "wo_local_residual",
}
CPROTO_ABLATION_ONLY_VARIANTS = {
    "cproto_wo_striation",
    "cproto_wo_contrast",
    "cproto_wo_memrnc",
    "cproto_wo_mstangent",
}
BPROTO_ABLATION_ONLY_VARIANTS = {
    "bproto_wo_radial_clean",
    "bproto_wo_striation_product",
    "bproto_wo_hybrid_ld",
    "bproto_wo_batch_renorm",
    "bproto_bridge_a_equiv",
}
TOPIC03_ABLATION_ONLY_VARIANTS = {
    "mtcl_Net_cl020",
    "wo_StriationConformer",
    "wo_ContrastCal",
    "wo_HybridReadout",
}
ABLATION_ONLY_VARIANTS = (
    PROTO_PURE_ABLATION_ONLY_VARIANTS
    | CPROTO_ABLATION_ONLY_VARIANTS
    | BPROTO_ABLATION_ONLY_VARIANTS
    | TOPIC03_ABLATION_ONLY_VARIANTS
)
BS16_ALLOWED_ABLATION_VARIANTS = {
    "cproto_wo_memrnc",
    "bproto_wo_batch_renorm",
}

PROTO_VARIANT_FLAGS: dict[str, tuple[bool, bool, bool, bool]] = {
    "audio_ProtoKernelNet": (True, True, True, True),
    "wo_bc_backbone": (False, True, True, True),
    "wo_filter_mix": (True, False, True, True),
    "wo_rnc_loss": (True, True, False, True),
    "wo_local_residual": (True, True, True, False),
}
CPROTO_VARIANT_FLAGS: dict[str, tuple[bool, bool, bool, bool]] = {
    "complex_ConformerProtoNet": (True, True, True, True),
    "cproto_wo_striation": (False, True, True, True),
    "cproto_wo_contrast": (True, False, True, True),
    "cproto_wo_memrnc": (True, True, False, True),
    "cproto_wo_mstangent": (True, True, True, False),
}
BPROTO_VARIANT_FLAGS: dict[str, tuple[bool, bool, bool, bool]] = {
    "complex_BridgeProtoNet": (True, True, True, True),
    "bproto_wo_radial_clean": (False, True, True, True),
    "bproto_wo_striation_product": (True, False, True, True),
    "bproto_wo_hybrid_ld": (True, True, False, True),
    "bproto_wo_batch_renorm": (True, True, True, False),
    "bproto_bridge_a_equiv": (False, False, False, False),
}

# Curves included in the Topic 06 Main Matrix (supporting both bs=64 and bs=16 for key SOTA contenders)
MAIN_MATRIX_CURVE_SPECS: tuple[tuple[str, int | None, str], ...] = (
    ("complex_BridgeProtoNet", 64, "BProto_Full_bs64 (complex_BridgeProtoNet bs=64)"),
    ("complex_BridgeProtoNet", 16, "BProto_Full_bs16 (complex_BridgeProtoNet bs=16)"),
    ("wo_bc_backbone", 64, "Bridge_A (wo_bc_backbone bs=64)"),
    ("wo_bc_backbone", 16, "Bridge_A_bs16 (wo_bc_backbone bs=16)"),
    ("complex_ConformerProtoNet", 64, "complex_ConformerProtoNet (bs=64)"),
    ("complex_ConformerProtoNet", 16, "complex_ConformerProtoNet_bs16 (bs=16)"),
    ("audio_ProtoKernelNet", 64, "audio_ProtoKernelNet (bs=64)"),
    ("audio_ProtoKernelNet", 16, "audio_ProtoKernelNet_bs16 (bs=16)"),
    ("audio_FilterMixNet", 64, "audio_FilterMixNet"),
    ("audio_BCSubSpecNet", 64, "audio_BCSubSpecNet"),
    ("audio_SpecMAENet", 64, "audio_SpecMAENet"),
    ("complex_FreqConformer_LD", 64, "complex_FreqConformer_LD (bs=64)"),
    ("complex_FreqConformer_LD", 16, "complex_FreqConformer_LD_bs16 (bs=16)"),
    ("complex_FreqResNet_LD_MTCL", 64, "complex_FreqResNet_LD_MTCL"),
    ("complex_FreqResNet_LD", 64, "complex_FreqResNet_LD"),
    ("complex_FreqResNet", 64, "complex_FreqResNet (bs=64)"),
    ("complex_FreqResNet", 16, "complex_FreqResNet_bs16 (bs=16)"),
    ("aca_ResConformer", 64, "aca_ResConformer"),
    ("mtcl_Net_cl025", 64, "mtcl_Net_cl025"),
    ("niu_Classifier", 64, "niu_Classifier"),
    ("complex_CNN", 64, "complex_CNN"),
    ("ResNet18", 64, "ResNet18"),
    ("ResNet50", 64, "ResNet50"),
    ("GRNN_periodic_blocked", None, "GRNN_periodic_blocked"),
    ("GRNN_legacy", None, "GRNN_legacy"),
    ("LFDMFP", None, "LFDMFP"),
    ("Bartlett_MFP", None, "Bartlett_MFP"),
)

PREFERRED_MAIN_VARIANT_ORDER = (
    "complex_BridgeProtoNet",
    "wo_bc_backbone",
    "complex_ConformerProtoNet",
    "audio_ProtoKernelNet",
    "audio_FilterMixNet",
    "audio_BCSubSpecNet",
    "audio_SpecMAENet",
    "complex_FreqConformer_LD",
    "complex_FreqResNet_LD_MTCL",
    "complex_FreqResNet_LD",
    "complex_FreqResNet",
    "aca_ResConformer",
    "mtcl_Net_cl025",
    "niu_Classifier",
    "complex_CNN",
    "ResNet18",
    "ResNet50",
    "GRNN_periodic_blocked",
    "GRNN_legacy",
    "LFDMFP",
    "Bartlett_MFP",
)

PREFERRED_BATCH_SENSITIVITY_ORDER = (
    "complex_BridgeProtoNet",
    "bproto_wo_batch_renorm",
    "wo_bc_backbone",
    "complex_ConformerProtoNet",
    "cproto_wo_memrnc",
    "audio_ProtoKernelNet",
    "complex_FreqConformer_LD",
    "complex_FreqResNet",
)

BOUNDARY_BIAS_VARIANTS = (
    "complex_BridgeProtoNet",
    "bproto_wo_radial_clean",
    "bproto_wo_striation_product",
    "bproto_wo_hybrid_ld",
    "bproto_wo_batch_renorm",
    "wo_bc_backbone",
    "complex_ConformerProtoNet",
    "cproto_wo_mstangent",
    "audio_ProtoKernelNet",
    "complex_FreqConformer_LD",
    "complex_FreqResNet",
    "GRNN_periodic_blocked",
)

VARIANT_DISPLAY_LABELS: dict[str, str] = {
    "complex_BridgeProtoNet": "BProto_Full (complex_BridgeProtoNet)",
    "bproto_wo_radial_clean": "BProto_wo_radial_clean",
    "bproto_wo_striation_product": "BProto_wo_striation_product",
    "bproto_wo_hybrid_ld": "BProto_wo_hybrid_ld",
    "bproto_wo_batch_renorm": "BProto_wo_batch_renorm",
    "bproto_bridge_a_equiv": "BProto_bridge_a_equiv (all 4 off)",
    "wo_bc_backbone": "Bridge_A (wo_bc_backbone)",
    "cproto_wo_striation": "cproto_wo_striation",
    "cproto_wo_contrast": "cproto_wo_contrast",
    "cproto_wo_memrnc": "cproto_wo_memrnc",
    "cproto_wo_mstangent": "cproto_wo_mstangent",
}

VARIANT_ALIASES: dict[str, tuple[str, str]] = {
    # Topic 06 model & 4-component LOO ablations
    "complex_BridgeProtoNet": ("complex_BridgeProtoNet", "complex_BridgeProtoNet"),
    "full_complex_BridgeProtoNet": ("complex_BridgeProtoNet", "complex_BridgeProtoNet"),
    "Full_BridgeProtoNet": ("complex_BridgeProtoNet", "complex_BridgeProtoNet"),
    "BProto_Full": ("complex_BridgeProtoNet", "complex_BridgeProtoNet"),
    "BProto_Full_bs64": ("complex_BridgeProtoNet", "complex_BridgeProtoNet"),
    "BProto_Full_bs16": ("complex_BridgeProtoNet", "complex_BridgeProtoNet"),
    "bproto_wo_radial_clean": ("bproto_wo_radial_clean", "complex_BridgeProtoNet"),
    "BProto_wo_radial_clean": ("bproto_wo_radial_clean", "complex_BridgeProtoNet"),
    "wo_radial_clean": ("bproto_wo_radial_clean", "complex_BridgeProtoNet"),
    "w/o RadialClean": ("bproto_wo_radial_clean", "complex_BridgeProtoNet"),
    "w/o radial_clean": ("bproto_wo_radial_clean", "complex_BridgeProtoNet"),
    "no_bproto_radial_clean": ("bproto_wo_radial_clean", "complex_BridgeProtoNet"),
    "bproto_wo_striation_product": ("bproto_wo_striation_product", "complex_BridgeProtoNet"),
    "BProto_wo_striation_product": ("bproto_wo_striation_product", "complex_BridgeProtoNet"),
    "wo_striation_product": ("bproto_wo_striation_product", "complex_BridgeProtoNet"),
    "w/o StriationProduct": ("bproto_wo_striation_product", "complex_BridgeProtoNet"),
    "w/o striation_product": ("bproto_wo_striation_product", "complex_BridgeProtoNet"),
    "no_bproto_striation_product": ("bproto_wo_striation_product", "complex_BridgeProtoNet"),
    "bproto_wo_hybrid_ld": ("bproto_wo_hybrid_ld", "complex_BridgeProtoNet"),
    "BProto_wo_hybrid_ld": ("bproto_wo_hybrid_ld", "complex_BridgeProtoNet"),
    "bproto_wo_hybrid_ld_readout": ("bproto_wo_hybrid_ld", "complex_BridgeProtoNet"),
    "wo_hybrid_ld": ("bproto_wo_hybrid_ld", "complex_BridgeProtoNet"),
    "wo_hybrid_ld_readout": ("bproto_wo_hybrid_ld", "complex_BridgeProtoNet"),
    "w/o HybridLD": ("bproto_wo_hybrid_ld", "complex_BridgeProtoNet"),
    "w/o HybridLDReadout": ("bproto_wo_hybrid_ld", "complex_BridgeProtoNet"),
    "no_bproto_hybrid_ld_readout": ("bproto_wo_hybrid_ld", "complex_BridgeProtoNet"),
    "bproto_wo_batch_renorm": ("bproto_wo_batch_renorm", "complex_BridgeProtoNet"),
    "BProto_wo_batch_renorm": ("bproto_wo_batch_renorm", "complex_BridgeProtoNet"),
    "BProto_wo_batch_renorm_bs16": ("bproto_wo_batch_renorm", "complex_BridgeProtoNet"),
    "wo_batch_renorm": ("bproto_wo_batch_renorm", "complex_BridgeProtoNet"),
    "wo_batch_renorm_bs16": ("bproto_wo_batch_renorm", "complex_BridgeProtoNet"),
    "w/o BatchRenorm": ("bproto_wo_batch_renorm", "complex_BridgeProtoNet"),
    "w/o batch_renorm": ("bproto_wo_batch_renorm", "complex_BridgeProtoNet"),
    "no_bproto_batch_renorm": ("bproto_wo_batch_renorm", "complex_BridgeProtoNet"),
    "bproto_bridge_a_equiv": ("bproto_bridge_a_equiv", "complex_BridgeProtoNet"),
    # Topic 05 model & 4-component LOO ablations
    "complex_ConformerProtoNet": ("complex_ConformerProtoNet", "complex_ConformerProtoNet"),
    "full_complex_ConformerProtoNet": ("complex_ConformerProtoNet", "complex_ConformerProtoNet"),
    "Full_ConformerProtoNet": ("complex_ConformerProtoNet", "complex_ConformerProtoNet"),
    "cproto_wo_striation": ("cproto_wo_striation", "complex_ConformerProtoNet"),
    "wo_striation": ("cproto_wo_striation", "complex_ConformerProtoNet"),
    "w/o StriationBranch": ("cproto_wo_striation", "complex_ConformerProtoNet"),
    "w/o striation_branch": ("cproto_wo_striation", "complex_ConformerProtoNet"),
    "no_cproto_striation_branch": ("cproto_wo_striation", "complex_ConformerProtoNet"),
    "cproto_wo_contrast": ("cproto_wo_contrast", "complex_ConformerProtoNet"),
    "wo_contrast": ("cproto_wo_contrast", "complex_ConformerProtoNet"),
    "w/o ContrastCal_CProto": ("cproto_wo_contrast", "complex_ConformerProtoNet"),
    "w/o cproto_contrast": ("cproto_wo_contrast", "complex_ConformerProtoNet"),
    "no_cproto_contrast_calibration": ("cproto_wo_contrast", "complex_ConformerProtoNet"),
    "cproto_wo_memrnc": ("cproto_wo_memrnc", "complex_ConformerProtoNet"),
    "wo_memrnc": ("cproto_wo_memrnc", "complex_ConformerProtoNet"),
    "w/o MemoryRnC": ("cproto_wo_memrnc", "complex_ConformerProtoNet"),
    "w/o memory_rnc": ("cproto_wo_memrnc", "complex_ConformerProtoNet"),
    "no_cproto_memory_rnc": ("cproto_wo_memrnc", "complex_ConformerProtoNet"),
    "cproto_wo_mstangent": ("cproto_wo_mstangent", "complex_ConformerProtoNet"),
    "wo_mstangent": ("cproto_wo_mstangent", "complex_ConformerProtoNet"),
    "w/o MultiScaleTangent": ("cproto_wo_mstangent", "complex_ConformerProtoNet"),
    "w/o multiscale_tangent": ("cproto_wo_mstangent", "complex_ConformerProtoNet"),
    "no_cproto_multiscale_tangent": ("cproto_wo_mstangent", "complex_ConformerProtoNet"),
    # Bridge A & Topic 04 models / LOO ablations
    "audio_FilterMixNet": ("audio_FilterMixNet", "audio_FilterMixNet"),
    "audio_BCSubSpecNet": ("audio_BCSubSpecNet", "audio_BCSubSpecNet"),
    "audio_SpecMAENet": ("audio_SpecMAENet", "audio_SpecMAENet"),
    "audio_ProtoKernelNet": ("audio_ProtoKernelNet", "audio_ProtoKernelNet"),
    "full_audio_ProtoKernelNet": ("audio_ProtoKernelNet", "audio_ProtoKernelNet"),
    "wo_bc_backbone": ("wo_bc_backbone", "audio_ProtoKernelNet"),
    "bridge_a": ("wo_bc_backbone", "audio_ProtoKernelNet"),
    "Bridge_A": ("wo_bc_backbone", "audio_ProtoKernelNet"),
    "Bridge A": ("wo_bc_backbone", "audio_ProtoKernelNet"),
    "audio_ProtoKernelNet_nobc": ("wo_bc_backbone", "audio_ProtoKernelNet"),
    "w/o BCBackbone": ("wo_bc_backbone", "audio_ProtoKernelNet"),
    "w/o bc_backbone": ("wo_bc_backbone", "audio_ProtoKernelNet"),
    "no_bc_backbone": ("wo_bc_backbone", "audio_ProtoKernelNet"),
    "proto_wo_bc_backbone": ("wo_bc_backbone", "audio_ProtoKernelNet"),
    "wo_filter_mix": ("wo_filter_mix", "audio_ProtoKernelNet"),
    "w/o FilterMix": ("wo_filter_mix", "audio_ProtoKernelNet"),
    "w/o filter_mix": ("wo_filter_mix", "audio_ProtoKernelNet"),
    "no_filter_mix": ("wo_filter_mix", "audio_ProtoKernelNet"),
    "proto_wo_filter_mix": ("wo_filter_mix", "audio_ProtoKernelNet"),
    "wo_rnc_loss": ("wo_rnc_loss", "audio_ProtoKernelNet"),
    "w/o RnCLoss": ("wo_rnc_loss", "audio_ProtoKernelNet"),
    "w/o rnc_loss": ("wo_rnc_loss", "audio_ProtoKernelNet"),
    "no_rnc_loss": ("wo_rnc_loss", "audio_ProtoKernelNet"),
    "proto_wo_rnc_loss": ("wo_rnc_loss", "audio_ProtoKernelNet"),
    "wo_local_residual": ("wo_local_residual", "audio_ProtoKernelNet"),
    "w/o LocalResidual": ("wo_local_residual", "audio_ProtoKernelNet"),
    "w/o local_residual": ("wo_local_residual", "audio_ProtoKernelNet"),
    "no_local_residual": ("wo_local_residual", "audio_ProtoKernelNet"),
    "proto_wo_local_residual": ("wo_local_residual", "audio_ProtoKernelNet"),
    # Topic 03 baselines & ablations
    "complex_FreqResNet": ("complex_FreqResNet", "complex_FreqResNet"),
    "mtcl_Net_cl020": ("mtcl_Net_cl020", "mtcl_Net"),
    "mtcl_Net(lambda_cl=0.20)": ("mtcl_Net_cl020", "mtcl_Net"),
    "mtcl_cl020": ("mtcl_Net_cl020", "mtcl_Net"),
    "mtcl_Net_cl025": ("mtcl_Net_cl025", "mtcl_Net"),
    "mtcl_Net": ("mtcl_Net_cl025", "mtcl_Net"),
    "mtcl_Net(lambda_cl=0.25)": ("mtcl_Net_cl025", "mtcl_Net"),
    "mtcl_cl025": ("mtcl_Net_cl025", "mtcl_Net"),
    "complex_FreqResNet_LD": ("complex_FreqResNet_LD", "complex_FreqResNet_LD"),
    "complex_FreqResNet_LD_MTCL": ("complex_FreqResNet_LD_MTCL", "complex_FreqResNet_LD_MTCL"),
    "complex_FreqResNet_LD_MTCL(lambda_cl=0.20)": (
        "complex_FreqResNet_LD_MTCL",
        "complex_FreqResNet_LD_MTCL",
    ),
    "complex_FreqConformer_LD": ("complex_FreqConformer_LD", "complex_FreqConformer_LD"),
    "full_complex_FreqConformer_LD": ("complex_FreqConformer_LD", "complex_FreqConformer_LD"),
    "wo_StriationConformer": ("wo_StriationConformer", "complex_FreqConformer_LD"),
    "w/o StriationConformer": ("wo_StriationConformer", "complex_FreqConformer_LD"),
    "no_striation": ("wo_StriationConformer", "complex_FreqConformer_LD"),
    "wo_ContrastCal": ("wo_ContrastCal", "complex_FreqConformer_LD"),
    "w/o ContrastCal": ("wo_ContrastCal", "complex_FreqConformer_LD"),
    "no_contrast": ("wo_ContrastCal", "complex_FreqConformer_LD"),
    "wo_HybridReadout": ("wo_HybridReadout", "complex_FreqConformer_LD"),
    "w/o HybridReadout": ("wo_HybridReadout", "complex_FreqConformer_LD"),
    "no_hybrid_readout": ("wo_HybridReadout", "complex_FreqConformer_LD"),
    "GRNN_periodic_blocked": ("GRNN_periodic_blocked", "GRNN"),
    "periodic_blocked_GRNN": ("GRNN_periodic_blocked", "GRNN"),
    "GRNN_legacy": ("GRNN_legacy", "GRNN"),
    "legacy_GRNN": ("GRNN_legacy", "GRNN"),
}
for _arch in ARCHITECTURES:
    if _arch not in VARIANT_ALIASES and _arch != "GRNN":
        VARIANT_ALIASES[_arch] = (_arch, _arch)


def display_variant(variant: str, batch_size: int | None = None) -> str:
    if variant == "complex_BridgeProtoNet":
        if batch_size == 64:
            return "BProto_Full_bs64"
        if batch_size == 16:
            return "BProto_Full_bs16"
    if variant == "bproto_wo_batch_renorm" and batch_size == 16:
        return "BProto_wo_batch_renorm_bs16"
    base = VARIANT_DISPLAY_LABELS.get(variant, variant)
    if batch_size == 16 and not base.endswith("bs16"):
        return f"{base} (bs=16)"
    return base


def sha256_bytes(raw: bytes) -> str:
    return hashlib.sha256(raw).hexdigest()


def unique_object(pairs: list[tuple[str, object]]) -> dict[str, object]:
    result: dict[str, object] = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"Duplicate JSON field: {key}")
        result[key] = value
    return result


def parse_strict_json(raw: bytes) -> object:
    return json.loads(
        raw,
        object_pairs_hook=unique_object,
        parse_constant=lambda value: (_ for _ in ()).throw(ValueError(f"Nonfinite JSON: {value}")),
    )


def read_evidence_bytes(path: Path, sources: dict[str, dict], root: Path | None = None) -> bytes:
    if path.is_symlink() or not path.is_file():
        raise ValueError(f"Missing or symlinked evidence file: {path}")
    resolved = path.resolve()
    if root is not None and not resolved.is_relative_to(root.resolve()):
        raise ValueError(f"Evidence path escapes root {root}: {path}")
    raw = resolved.read_bytes()
    sources[str(resolved)] = {
        "path": str(resolved),
        "size_bytes": len(raw),
        "sha256": sha256_bytes(raw),
    }
    return raw


def read_evidence_json(path: Path, sources: dict[str, dict], root: Path | None = None) -> object:
    return parse_strict_json(read_evidence_bytes(path, sources, root))


def write_json(path: Path, payload: object) -> None:
    path.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )


def write_csv(path: Path, rows: list[dict[str, object]], columns: list[str]) -> None:
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=columns)
        writer.writeheader()
        for row in rows:
            serialized: dict[str, object] = {}
            for key in columns:
                val = row.get(key)
                if isinstance(val, (dict, list)):
                    serialized[key] = json.dumps(val, ensure_ascii=False, sort_keys=True)
                else:
                    serialized[key] = val
            writer.writerow(serialized)


def finite_float(value: object, label: str, *, nonnegative: bool = False) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
        raise ValueError(f"{label} must be a finite number")
    out = float(value)
    if nonnegative and out < 0.0:
        raise ValueError(f"{label} must be nonnegative")
    return out


def _zone_decomposition(residuals_km: list[float], prefix: str) -> dict[str, object]:
    n = len(residuals_km)
    mae_km = math.fsum(abs(r) for r in residuals_km) / n
    mse_km2 = math.fsum(r * r for r in residuals_km) / n
    rmse_km = math.sqrt(mse_km2)
    bias_km = math.fsum(residuals_km) / n
    abs_bias_km = abs(bias_km)
    debiased_rmse_km = math.sqrt(max(0.0, mse_km2 - bias_km * bias_km))
    bias_energy_share = (bias_km * bias_km) / max(mse_km2, 1e-12)
    return {
        f"{prefix}_samples": n,
        f"{prefix}_mae_km": mae_km,
        f"{prefix}_rmse_km": rmse_km,
        f"{prefix}_debiased_rmse_km": debiased_rmse_km,
        f"{prefix}_bias_km": bias_km,
        f"{prefix}_abs_bias_km": abs_bias_km,
        f"{prefix}_bias_energy_share": bias_energy_share,
    }


def compute_zone_metrics(rows: list[PredictionRow]) -> dict[str, object]:
    """Compute Near (<1.15 km), Mid (1.15-1.65 km), and Far (>=1.65 km) error & bias decomposition."""
    if not rows:
        raise ValueError("Cannot compute range-zone metrics on empty prediction rows")
    near_res = [r.residual_km for r in rows if r.true_km < NEAR_UPPER_KM]
    mid_res = [r.residual_km for r in rows if NEAR_UPPER_KM <= r.true_km < FAR_LOWER_KM]
    far_res = [r.residual_km for r in rows if r.true_km >= FAR_LOWER_KM]
    if len(near_res) + len(mid_res) + len(far_res) != len(rows):
        raise ValueError("Range-zone partition did not cover all prediction rows")
    if not near_res or not mid_res or not far_res:
        raise ValueError(
            "Prediction rows must cover Near (<1.15 km), Mid (1.15-1.65 km), and Far (>=1.65 km): "
            f"counts=({len(near_res)}, {len(mid_res)}, {len(far_res)})"
        )
    out: dict[str, object] = {}
    out.update(_zone_decomposition(near_res, "near"))
    out.update(_zone_decomposition(mid_res, "mid"))
    out.update(_zone_decomposition(far_res, "far"))
    return out


compute_zone_mae_metrics = compute_zone_metrics


def effective_steps_per_epoch(sample_count: int, batch_size: int) -> int:
    if sample_count < 1 or batch_size < 1:
        raise ValueError("sample_count and batch_size must be positive")
    drop_last = sample_count > batch_size and sample_count % batch_size == 1
    if drop_last:
        return sample_count // batch_size
    return math.ceil(sample_count / batch_size)


def _resolve_architecture_from_model(method: str, model_name: str) -> str:
    for arch in ARCHITECTURES:
        try:
            resolved = resolve_selection(method, arch)
        except ValueError:
            continue
        if resolved["model"] == model_name:
            return arch
    raise ValueError(f"Unknown model {model_name!r} for method {method}")


def _infer_slot_topic_and_part(
    *,
    network: str,
    canonical_variant: str,
    stride: int,
    batch_size: int | None,
    raw_group: str | None,
    raw_topic: str | None,
    raw_part: str | None,
    index: int,
) -> tuple[str, str]:
    is_inherently_t06_model = network in TOPIC06_NEURAL_MODELS or canonical_variant in BPROTO_VARIANT_FLAGS
    is_t06_group = raw_group in {"main_bs64", "main_bs16", "bproto_ablation", "ablation_loo", "renorm_factorial"}
    is_inherently_t05_model = network in TOPIC05_NEURAL_MODELS or canonical_variant in CPROTO_VARIANT_FLAGS
    is_t05_group = raw_group in {"bridge_a", "cproto_ablation", "batch_factorial"}
    is_new_bridge_a = canonical_variant == "wo_bc_backbone" and (
        batch_size == SENSITIVITY_NEURAL_BATCH_SIZE
        or (batch_size == MAIN_NEURAL_BATCH_SIZE and stride in {2, 4})
    )

    if raw_topic is not None:
        if raw_topic not in VALID_TOPICS:
            raise ValueError(f"Ledger slot #{index} topic must be one of {VALID_TOPICS}, got {raw_topic!r}")
        if (is_inherently_t06_model or is_t06_group) and raw_topic != "topic06":
            raise ValueError(
                f"Ledger slot #{index} ({network}/{canonical_variant}, group={raw_group!r}) must have topic='topic06', "
                f"got {raw_topic!r}"
            )
        if (is_inherently_t05_model or is_t05_group) and raw_topic != "topic05":
            raise ValueError(
                f"Ledger slot #{index} ({network}/{canonical_variant}, group={raw_group!r}) must have topic='topic05', "
                f"got {raw_topic!r}"
            )
        topic = raw_topic
    elif is_inherently_t06_model or is_t06_group:
        topic = "topic06"
    elif is_inherently_t05_model or is_t05_group or is_new_bridge_a:
        topic = "topic05"
    elif (
        network in TOPIC04_NEURAL_MODELS
        or canonical_variant in PROTO_VARIANT_FLAGS
        or raw_group in {"proto_ablation", "batch_sensitivity"}
        or batch_size == SENSITIVITY_NEURAL_BATCH_SIZE
    ):
        topic = "topic04"
    else:
        topic = "topic03"

    if topic == "topic06":
        if canonical_variant == "complex_BridgeProtoNet":
            inferred_part = "PartA1" if batch_size == MAIN_NEURAL_BATCH_SIZE else "PartA2"
        elif canonical_variant == "bproto_wo_batch_renorm" and batch_size == SENSITIVITY_NEURAL_BATCH_SIZE:
            inferred_part = "PartC"
        else:
            inferred_part = "PartB"
    elif topic == "topic05":
        if canonical_variant == "wo_bc_backbone":
            inferred_part = "Part05_A1" if batch_size == MAIN_NEURAL_BATCH_SIZE else "Part05_A2"
        elif batch_size == SENSITIVITY_NEURAL_BATCH_SIZE:
            inferred_part = "Part05_C"
        else:
            inferred_part = "Part05_B"
    elif topic == "topic04":
        if batch_size == SENSITIVITY_NEURAL_BATCH_SIZE:
            inferred_part = "Part04_C"
        elif canonical_variant in PROTO_VARIANT_FLAGS and canonical_variant != "audio_ProtoKernelNet":
            inferred_part = "Part04_B"
        else:
            inferred_part = "Part04_A"
    else:
        if canonical_variant in TOPIC03_ABLATION_ONLY_VARIANTS:
            inferred_part = "Part03_B"
        elif stride > 1:
            inferred_part = "Part03_A2"
        else:
            inferred_part = "Part03_A1"

    if raw_part is not None:
        if raw_part not in PART_SPECS:
            raise ValueError(f"Ledger slot #{index} part must be one of {sorted(PART_SPECS)}, got {raw_part!r}")
        if PART_SPECS[raw_part]["topic"] != topic:
            raise ValueError(
                f"Ledger slot #{index} part={raw_part!r} conflicts with topic={topic!r}"
            )
        return topic, raw_part
    return topic, inferred_part


def _normalize_slot(raw_slot: object, index: int) -> dict[str, object]:
    if not isinstance(raw_slot, dict):
        raise ValueError(f"Ledger slot #{index} must be an object")
    allowed = {
        "quadrant",
        "protocol",
        "method",
        "network",
        "model",
        "variant",
        "grnn_mode",
        "seed",
        "stride",
        "batch_size",
        "group",
        "topic",
        "part",
        "run_id",
        "expected_source_sha256",
        "expected_config_sha256",
    }
    unknown = set(raw_slot) - allowed
    if unknown:
        raise ValueError(f"Ledger slot #{index} contains unknown fields: {sorted(unknown)}")
    if "quadrant" in raw_slot and "protocol" in raw_slot and raw_slot["quadrant"] != raw_slot["protocol"]:
        raise ValueError(f"Ledger slot #{index} has conflicting quadrant and protocol")
    quadrant = raw_slot.get("quadrant", raw_slot.get("protocol"))
    if quadrant not in QUADRANTS:
        raise ValueError(f"Ledger slot #{index} quadrant must be one of {QUADRANTS}, got {quadrant!r}")
    method = raw_slot.get("method")
    if method not in {"RBD", "SCM"}:
        raise ValueError(f"Ledger slot #{index} method must be RBD or SCM, got {method!r}")
    if quadrant == "Q5" and method != "RBD":
        raise ValueError(f"Ledger slot #{index} Q5 requires method='RBD'")
    if quadrant in {"Q1", "Q3", "Q4"} and method != "SCM":
        raise ValueError(f"Ledger slot #{index} {quadrant} requires method='SCM'")

    network = raw_slot.get("network")
    model_field = raw_slot.get("model")
    if network is None and model_field is None:
        raise ValueError(f"Ledger slot #{index} requires network or model")
    if network is not None:
        if not isinstance(network, str):
            raise ValueError(f"Ledger slot #{index} network must be a string")
        resolved = resolve_selection(method, network)
        if model_field is not None and model_field != resolved["model"]:
            raise ValueError(
                f"Ledger slot #{index} model {model_field!r} disagrees with {method}/{network} -> {resolved['model']!r}"
            )
        canonical_model = resolved["model"]
    else:
        if not isinstance(model_field, str):
            raise ValueError(f"Ledger slot #{index} model must be a string")
        network = _resolve_architecture_from_model(method, model_field)
        canonical_model = model_field

    family = architecture_family(network)
    grnn_mode = raw_slot.get("grnn_mode")
    raw_variant = raw_slot.get("variant")
    if network == "GRNN":
        if grnn_mode is not None and grnn_mode not in {"periodic_blocked", "legacy"}:
            raise ValueError(f"Ledger slot #{index} grnn_mode must be 'periodic_blocked' or 'legacy'")
        if raw_variant is None or raw_variant == "GRNN":
            effective_mode = grnn_mode if grnn_mode is not None else "periodic_blocked"
            canonical_variant = "GRNN_periodic_blocked" if effective_mode == "periodic_blocked" else "GRNN_legacy"
        else:
            if not isinstance(raw_variant, str) or raw_variant not in VARIANT_ALIASES:
                raise ValueError(f"Ledger slot #{index} has unsupported GRNN variant: {raw_variant!r}")
            canonical_variant, expected_net = VARIANT_ALIASES[raw_variant]
            if expected_net != "GRNN":
                raise ValueError(f"Ledger slot #{index} variant {raw_variant!r} does not belong to GRNN")
            inferred_mode = "periodic_blocked" if canonical_variant == "GRNN_periodic_blocked" else "legacy"
            if grnn_mode is not None and grnn_mode != inferred_mode:
                raise ValueError(
                    f"Ledger slot #{index} has conflicting variant={raw_variant!r} and grnn_mode={grnn_mode!r}"
                )
            effective_mode = inferred_mode
        grnn_mode = effective_mode
    else:
        if grnn_mode is not None:
            raise ValueError(f"Ledger slot #{index} grnn_mode is only valid for GRNN slots")
        variant_key = network if raw_variant is None else raw_variant
        if not isinstance(variant_key, str) or variant_key not in VARIANT_ALIASES:
            raise ValueError(f"Ledger slot #{index} has unsupported variant: {variant_key!r}")
        canonical_variant, expected_net = VARIANT_ALIASES[variant_key]
        if expected_net != network:
            raise ValueError(
                f"Ledger slot #{index} variant {variant_key!r} requires network={expected_net!r}, got {network!r}"
            )

    seed = raw_slot.get("seed")
    if type(seed) is not int or seed < 0:
        raise ValueError(f"Ledger slot #{index} seed must be a nonnegative integer")
    stride = raw_slot.get("stride", 1)
    if type(stride) is not int or stride not in VALID_STRIDES:
        raise ValueError(f"Ledger slot #{index} stride must be one of {VALID_STRIDES}, got {stride!r}")
    if family == "mfp" and stride != 1:
        raise ValueError(f"Ledger slot #{index} MFP evaluator only supports stride=1")

    raw_group_obj = raw_slot.get("group")
    if raw_group_obj is not None and (not isinstance(raw_group_obj, str) or raw_group_obj not in VALID_GROUPS):
        raise ValueError(f"Ledger slot #{index} group must be one of {VALID_GROUPS}, got {raw_group_obj!r}")
    raw_group = raw_group_obj if isinstance(raw_group_obj, str) else None

    raw_bs = raw_slot.get("batch_size")
    if family == "neural":
        if raw_bs is None:
            if (
                raw_group in {"batch_sensitivity", "batch_factorial", "renorm_factorial", "main_bs16"}
                or raw_variant in {"BProto_Full_bs16", "BProto_wo_batch_renorm_bs16", "wo_batch_renorm_bs16"}
            ):
                batch_size: int | None = SENSITIVITY_NEURAL_BATCH_SIZE
            else:
                batch_size = MAIN_NEURAL_BATCH_SIZE
        else:
            if type(raw_bs) is not int or raw_bs not in VALID_NEURAL_BATCH_SIZES:
                raise ValueError(
                    f"Ledger slot #{index} neural batch_size must be one of {VALID_NEURAL_BATCH_SIZES}, got {raw_bs!r}"
                )
            batch_size = raw_bs

        if raw_variant == "BProto_Full_bs64" and batch_size != MAIN_NEURAL_BATCH_SIZE:
            raise ValueError(f"Ledger slot #{index} BProto_Full_bs64 requires batch_size=64")
        if raw_variant in {"BProto_Full_bs16", "BProto_wo_batch_renorm_bs16", "wo_batch_renorm_bs16"} and (
            batch_size != SENSITIVITY_NEURAL_BATCH_SIZE
        ):
            raise ValueError(f"Ledger slot #{index} {raw_variant} requires batch_size=16")

        if batch_size == SENSITIVITY_NEURAL_BATCH_SIZE:
            if raw_group in {
                "main_matrix",
                "main_bs64",
                "proto_ablation",
                "cproto_ablation",
                "bproto_ablation",
                "ablation_loo",
            }:
                raise ValueError(
                    f"Ledger slot #{index} batch_size=16 cannot be placed in group={raw_group!r}; "
                    "must be 'main_bs16', 'renorm_factorial', 'batch_factorial', 'bridge_a', or 'batch_sensitivity'"
                )
            if canonical_variant in (ABLATION_ONLY_VARIANTS - BS16_ALLOWED_ABLATION_VARIANTS):
                raise ValueError(
                    f"Ledger slot #{index} ablation variant {canonical_variant!r} requires batch_size=64"
                )
            if raw_group is not None:
                effective_group = raw_group
            elif canonical_variant == "wo_bc_backbone":
                effective_group = "bridge_a"
            elif canonical_variant == "complex_BridgeProtoNet":
                effective_group = "main_bs16"
            elif canonical_variant == "bproto_wo_batch_renorm":
                effective_group = "renorm_factorial"
            elif network == "complex_ConformerProtoNet":
                effective_group = "batch_factorial"
            else:
                effective_group = "batch_sensitivity"
        else:
            if raw_group in {"batch_sensitivity", "batch_factorial", "renorm_factorial", "main_bs16"}:
                raise ValueError(f"Ledger slot #{index} group={raw_group!r} requires batch_size=16")
            if canonical_variant in BPROTO_ABLATION_ONLY_VARIANTS:
                if raw_group in {"main_matrix", "main_bs64", "bridge_a", "proto_ablation", "cproto_ablation"}:
                    raise ValueError(
                        f"Ledger slot #{index} BProto LOO variant {canonical_variant!r} cannot be group={raw_group!r}"
                    )
                effective_group = raw_group if raw_group is not None else "bproto_ablation"
            elif canonical_variant in CPROTO_ABLATION_ONLY_VARIANTS:
                if raw_group in {"main_matrix", "main_bs64", "bridge_a", "proto_ablation", "bproto_ablation"}:
                    raise ValueError(
                        f"Ledger slot #{index} CProto LOO variant {canonical_variant!r} cannot be group={raw_group!r}"
                    )
                effective_group = "cproto_ablation"
            elif canonical_variant in PROTO_PURE_ABLATION_ONLY_VARIANTS:
                if raw_group in {"main_matrix", "main_bs64", "bridge_a", "cproto_ablation", "bproto_ablation"}:
                    raise ValueError(
                        f"Ledger slot #{index} LOO ablation variant {canonical_variant!r} cannot be group={raw_group!r}"
                    )
                effective_group = "proto_ablation"
            elif canonical_variant == "wo_bc_backbone":
                if raw_group in {"cproto_ablation", "bproto_ablation"}:
                    raise ValueError(f"Ledger slot #{index} wo_bc_backbone cannot be group={raw_group!r}")
                effective_group = raw_group if raw_group is not None else "bridge_a"
            elif canonical_variant == "complex_BridgeProtoNet":
                if raw_group in {"bridge_a", "proto_ablation", "cproto_ablation", "bproto_ablation", "ablation_loo"}:
                    raise ValueError(
                        f"Ledger slot #{index} variant {canonical_variant!r} cannot belong to group={raw_group!r}"
                    )
                effective_group = raw_group if raw_group is not None else "main_bs64"
            else:
                if raw_group in {"bridge_a", "proto_ablation", "cproto_ablation", "bproto_ablation", "ablation_loo"}:
                    raise ValueError(
                        f"Ledger slot #{index} variant {canonical_variant!r} cannot belong to group={raw_group!r}"
                    )
                effective_group = raw_group if raw_group is not None else "main_matrix"
    else:
        if raw_bs is not None:
            raise ValueError(f"Ledger slot #{index} batch_size is only valid for neural slots")
        if raw_group is not None and raw_group != "main_matrix":
            raise ValueError(f"Ledger slot #{index} non-neural slot cannot belong to group={raw_group!r}")
        batch_size = None
        effective_group = "main_matrix"

    raw_topic_obj = raw_slot.get("topic")
    if raw_topic_obj is not None and not isinstance(raw_topic_obj, str):
        raise ValueError(f"Ledger slot #{index} topic must be a string")
    raw_part_obj = raw_slot.get("part")
    if raw_part_obj is not None and not isinstance(raw_part_obj, str):
        raise ValueError(f"Ledger slot #{index} part must be a string")

    effective_topic, effective_part = _infer_slot_topic_and_part(
        network=network,
        canonical_variant=canonical_variant,
        stride=stride,
        batch_size=batch_size,
        raw_group=raw_group,
        raw_topic=raw_topic_obj,
        raw_part=raw_part_obj,
        index=index,
    )

    run_id = raw_slot.get("run_id")
    if (
        not isinstance(run_id, str)
        or not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.+\-]*", run_id)
        or run_id in {".", ".."}
    ):
        raise ValueError(f"Ledger slot #{index} run_id must be a literal directory name")

    normalized: dict[str, object] = {
        "quadrant": quadrant,
        "method": method,
        "network": network,
        "model": canonical_model,
        "variant": canonical_variant,
        "grnn_mode": grnn_mode,
        "seed": seed,
        "stride": stride,
        "batch_size": batch_size,
        "group": effective_group,
        "topic": effective_topic,
        "part": effective_part,
        "run_id": run_id,
    }
    for pin_key in ("expected_source_sha256", "expected_config_sha256"):
        if pin_key in raw_slot:
            pin = raw_slot[pin_key]
            if not isinstance(pin, str) or not re.fullmatch(r"[0-9a-f]{64}", pin):
                raise ValueError(f"Ledger slot #{index} {pin_key} must be a lowercase SHA256 hex digest")
            normalized[pin_key] = pin
    return normalized


def validate_ledger(
    raw: object,
) -> tuple[list[dict[str, object]], dict[str, int], dict[str, int], int, str | None, str | None]:
    if not isinstance(raw, dict):
        raise ValueError("Ledger root must be a JSON object")
    allowed_top = {
        "schema_version",
        "pack",
        "slots",
        "entries",
        "expected_slots",
        "expected_base_train_windows",
        "expected_test_windows",
        "expected_epochs",
        "topic05_source_sha256",
        "topic06_source_sha256",
        "description",
        "created_at",
        "status",
        "attempts",
        "predeclared_configs",
    }
    unknown_top = set(raw) - allowed_top
    if unknown_top:
        raise ValueError(f"Ledger contains unknown top-level keys: {sorted(unknown_top)}")
    if type(raw.get("schema_version")) is not int or raw["schema_version"] != 1:
        raise ValueError("Ledger requires schema_version=1")
    if raw.get("pack") != DEFAULT_PACK:
        raise ValueError(f"Ledger requires pack={DEFAULT_PACK!r}")
    if "slots" in raw and "entries" in raw:
        raise ValueError("Ledger cannot specify both 'slots' and 'entries'")
    raw_slots = raw.get("slots", raw.get("entries"))
    if not isinstance(raw_slots, list) or not raw_slots:
        raise ValueError("Ledger requires a nonempty 'slots' list")

    topic05_pin: str | None = None
    if "topic05_source_sha256" in raw and raw["topic05_source_sha256"] is not None:
        raw_t05_pin = raw["topic05_source_sha256"]
        if not isinstance(raw_t05_pin, str) or not re.fullmatch(r"[0-9a-f]{64}", raw_t05_pin):
            raise ValueError("Ledger topic05_source_sha256 must be a lowercase 64-char SHA256 hex digest")
        topic05_pin = raw_t05_pin

    topic06_pin: str | None = None
    if "topic06_source_sha256" in raw and raw["topic06_source_sha256"] is not None:
        raw_t06_pin = raw["topic06_source_sha256"]
        if not isinstance(raw_t06_pin, str) or not re.fullmatch(r"[0-9a-f]{64}", raw_t06_pin):
            raise ValueError("Ledger topic06_source_sha256 must be a lowercase 64-char SHA256 hex digest")
        topic06_pin = raw_t06_pin

    base_windows = dict(CANONICAL_BASE_TRAIN_WINDOWS)
    if "expected_base_train_windows" in raw:
        custom_windows = raw["expected_base_train_windows"]
        if not isinstance(custom_windows, dict) or not set(custom_windows).issubset(set(QUADRANTS)):
            raise ValueError(f"expected_base_train_windows keys must be a subset of {QUADRANTS}")
        for q, count in custom_windows.items():
            if type(count) is not int or count < 1:
                raise ValueError(f"expected_base_train_windows[{q!r}] must be a positive integer")
            base_windows[q] = count

    test_windows = dict(CANONICAL_TEST_WINDOWS)
    if "expected_test_windows" in raw:
        custom_test = raw["expected_test_windows"]
        if not isinstance(custom_test, dict) or not set(custom_test).issubset(set(QUADRANTS)):
            raise ValueError(f"expected_test_windows keys must be a subset of {QUADRANTS}")
        for q, count in custom_test.items():
            if type(count) is not int or count < 3:
                raise ValueError(f"expected_test_windows[{q!r}] must be an integer >= 3")
            test_windows[q] = count

    expected_epochs = raw.get("expected_epochs", CANONICAL_EPOCHS)
    if type(expected_epochs) is not int or expected_epochs < 1:
        raise ValueError("expected_epochs must be a positive integer")

    slots: list[dict[str, object]] = []
    seen: set[tuple[object, ...]] = set()
    for index, item in enumerate(raw_slots):
        slot = _normalize_slot(item, index)
        identity = (
            slot["quadrant"],
            slot["method"],
            slot["variant"],
            slot["stride"],
            slot["batch_size"],
            slot["seed"],
        )
        if identity in seen:
            raise ValueError(f"Duplicate ledger slot identity: {identity}")
        seen.add(identity)
        slots.append(slot)

    if "expected_slots" in raw:
        expected_slots = raw["expected_slots"]
        if type(expected_slots) is not int or expected_slots != len(slots):
            raise ValueError(f"Ledger expected_slots={expected_slots!r} differs from enumerated count {len(slots)}")
    return slots, base_windows, test_windows, expected_epochs, topic05_pin, topic06_pin


def validate_lfd_summary(summary: dict[str, object]) -> None:
    if summary.get("algorithm_version") != LFD_ALGORITHM_VERSION:
        raise ValueError("Active LFDMFP requires accepted v2 algorithm_version")
    quad = summary.get("lfd_quadrature")
    if not isinstance(quad, dict):
        raise ValueError("Active LFDMFP lacks quadrature convergence certificate")
    fixed = {
        "rule": "composite_gauss_legendre_open_8",
        "order": 8,
        "metric": "max_pair_unit_pressure_cost_difference_bound_over_water_depth",
        "matrix_norm": "frobenius",
        "operator_dtype": "complex128",
        "coverage": "all_ranges_frequencies_and_pairs",
        "status": "passed",
        "required_consecutive_passes": 2,
        "continuous_error_bound_claimed": False,
    }
    for key, expected in fixed.items():
        if quad.get(key) != expected or type(quad.get(key)) is not type(expected):
            raise ValueError(f"Active LFDMFP quadrature gate mismatch on {key}")
    history = quad.get("history")
    if not isinstance(history, list) or len(history) < 3 or not all(
        isinstance(r, dict) and r.get("passed") is True for r in history[-2:]
    ):
        raise ValueError("Active LFDMFP quadrature requires two consecutive passing refinements")


def _check_manifest_and_request(
    run_dir: Path,
    report: dict[str, object],
    request: dict[str, object] | None,
    resolved_cfg_doc: dict[str, object] | None,
    sources: dict[str, dict],
) -> None:
    manifest_path = run_dir / "manifest.json"
    manifest = read_evidence_json(manifest_path, sources, run_dir)
    if not isinstance(manifest, dict):
        raise ValueError(f"Invalid manifest.json in {run_dir.name}")
    if manifest.get("pack") != DEFAULT_PACK:
        raise ValueError(f"Manifest pack must be {DEFAULT_PACK!r} in {run_dir.name}, got {manifest.get('pack')!r}")
    if manifest.get("run_id") != run_dir.name:
        raise ValueError(f"Manifest run_id mismatch in {run_dir.name}: {manifest.get('run_id')!r}")
    for key in ("pack", "run_id", "source_sha256", "config_sha256"):
        if key in report and key in manifest and manifest.get(key) != report.get(key):
            raise ValueError(f"Manifest/report {key} mismatch in {run_dir.name}")
    if "files" in manifest:
        inventory = manifest["files"]
        if not isinstance(inventory, list) or not inventory:
            raise ValueError(f"Empty frozen source inventory in {run_dir.name}")
        seen_paths: set[str] = set()
        for item in inventory:
            if not isinstance(item, dict) or set(item) != {"path", "size", "sha256"}:
                raise ValueError(f"Invalid source inventory record in {run_dir.name}")
            rel = PurePosixPath(str(item["path"]))
            if rel.is_absolute() or ".." in rel.parts or str(rel) in seen_paths:
                raise ValueError(f"Invalid/duplicate source inventory path in {run_dir.name}")
            seen_paths.add(str(rel))
        if "source_sha256" in report:
            inv_hash = sha256_bytes(json.dumps(inventory, sort_keys=True, separators=(",", ":")).encode("utf-8"))
            if inv_hash != report.get("source_sha256"):
                raise ValueError(f"Frozen source inventory SHA256 mismatch in {run_dir.name}")

    if request is not None:
        for key in ("pack", "run_id"):
            if key in request and request.get(key) != report.get(key):
                raise ValueError(f"Request/report {key} mismatch in {run_dir.name}")
        if "config" in request and "config_sha256" in report:
            digest = sha256_bytes(json.dumps(request["config"], sort_keys=True).encode("utf-8"))
            if digest != report.get("config_sha256"):
                raise ValueError(f"Frozen request config_sha256 mismatch in {run_dir.name}")

    if resolved_cfg_doc is not None and request is not None and isinstance(request.get("config"), dict):
        cfg_candidate = resolved_cfg_doc.get("config", resolved_cfg_doc)
        if isinstance(cfg_candidate, dict) and "training" in cfg_candidate:
            if cfg_candidate.get("training") != request["config"].get("training"):
                raise ValueError(f"resolved_config.json training section disagrees with request.json in {run_dir.name}")


def _optional_single_glob(directory: Path, pattern: str) -> Path | None:
    if not directory.is_dir():
        return None
    matches = sorted(p for p in directory.glob(pattern) if not p.name.startswith("._"))
    if not matches:
        return None
    if len(matches) != 1:
        raise ValueError(f"Expected at most one {pattern} in {directory}, found {len(matches)}")
    return matches[0]


def _required_single_glob(directory: Path, pattern: str, label: str) -> Path:
    match = _optional_single_glob(directory, pattern)
    if match is None:
        raise ValueError(f"Missing required {label} ({pattern}) in {directory}")
    return match


def _parse_cli_option_int(argv: list[str], flag: str) -> int | None:
    if flag not in argv:
        return None
    idx = argv.index(flag)
    if idx + 1 >= len(argv):
        raise ValueError(f"CLI flag {flag} lacks value in command.json")
    return int(argv[idx + 1])


def _parse_cli_option_str(argv: list[str], flag: str) -> str | None:
    if flag not in argv:
        return None
    idx = argv.index(flag)
    if idx + 1 >= len(argv):
        raise ValueError(f"CLI flag {flag} lacks value in command.json")
    return str(argv[idx + 1])


def _consensus_value(observations: list[tuple[str, object]], label: str, *, required: bool = True) -> object:
    present = [(src, val) for src, val in observations if val is not None]
    if not present:
        if required:
            raise ValueError(f"Missing verifiable {label}")
        return None
    first_src, first_val = present[0]
    for src, val in present[1:]:
        if type(val) is not type(first_val) and not (
            isinstance(val, (int, float))
            and not isinstance(val, bool)
            and isinstance(first_val, (int, float))
            and not isinstance(first_val, bool)
            and math.isclose(float(val), float(first_val), rel_tol=0.0, abs_tol=1e-9)
        ):
            raise ValueError(f"Conflicting {label} between {first_src}={first_val!r} and {src}={val!r}")
        if isinstance(first_val, float) and isinstance(val, float):
            if not math.isclose(first_val, val, rel_tol=0.0, abs_tol=1e-9):
                raise ValueError(f"Conflicting {label} between {first_src}={first_val!r} and {src}={val!r}")
        elif val != first_val:
            raise ValueError(f"Conflicting {label} between {first_src}={first_val!r} and {src}={val!r}")
    return first_val


def _verify_boolean_switch_quad(
    *,
    run_id: str,
    variant: str,
    model_cfg: dict[str, object],
    training_cfg: dict[str, object] | None,
    cmd_argv: list[str] | None,
    metric_entry: dict[str, object],
    switch_pairs: tuple[tuple[str, str, str, bool], ...],
) -> dict[str, bool]:
    resolved: dict[str, bool] = {}
    for model_key, train_key, cli_no_flag, expected_bool in switch_pairs:
        if model_key not in model_cfg or type(model_cfg[model_key]) is not bool:
            raise ValueError(
                f"Run {run_id} summary model_config missing boolean {model_key!r} for variant {variant!r}"
            )
        req_val: object = None
        if training_cfg is not None:
            if train_key in training_cfg:
                req_val = training_cfg[train_key]
            elif not expected_bool:
                raise ValueError(
                    f"Run {run_id} variant {variant!r} requires request.training.{train_key}=False, but field was omitted"
                )
        cmd_val: bool | None = (cli_no_flag not in cmd_argv) if cmd_argv is not None else None
        obs = [
            (f"summary.model_config.{model_key}", model_cfg[model_key]),
            (f"request.training.{train_key}", req_val),
            (f"command.{cli_no_flag}", cmd_val),
            (f"report.metric.{train_key}", metric_entry.get(train_key)),
        ]
        actual_bool = _consensus_value(obs, f"{run_id} {model_key}", required=True)
        if type(actual_bool) is not bool or actual_bool is not expected_bool:
            raise ValueError(
                f"Run {run_id} variant {variant!r} requires {model_key}={expected_bool}, observed {actual_bool!r}"
            )
        resolved[model_key] = actual_bool
    return resolved


def _verify_neural_variant_config(
    *,
    run_id: str,
    network: str,
    variant: str,
    training_summary: dict[str, object] | None,
    training_cfg: dict[str, object] | None,
    cmd_argv: list[str] | None,
    metric_entry: dict[str, object],
) -> dict[str, object]:
    model_cfg: dict[str, object] = {}
    if training_summary is not None and isinstance(training_summary.get("model_config"), dict):
        model_cfg = dict(training_summary["model_config"])
    elif isinstance(metric_entry.get("model_config"), dict):
        model_cfg = dict(metric_entry["model_config"])

    # Guard against cross-model switch contamination:
    if network != "audio_ProtoKernelNet":
        if training_cfg is not None:
            for proto_key in ("proto_bc_backbone", "proto_filter_mix", "proto_rnc_loss", "proto_local_residual"):
                if training_cfg.get(proto_key) is False:
                    raise ValueError(
                        f"Run {run_id} network={network!r} unexpectedly disables {proto_key}=False"
                    )
        if cmd_argv is not None:
            for cli_flag in (
                "--no-proto-bc-backbone",
                "--no-proto-filter-mix",
                "--no-proto-rnc-loss",
                "--no-proto-local-residual",
            ):
                if cli_flag in cmd_argv:
                    raise ValueError(f"Run {run_id} network={network!r} unexpectedly passes {cli_flag}")

    if network != "complex_ConformerProtoNet":
        if training_cfg is not None:
            for cproto_key in (
                "cproto_striation_branch",
                "cproto_contrast_calibration",
                "cproto_memory_rnc",
                "cproto_multiscale_tangent",
            ):
                if training_cfg.get(cproto_key) is False:
                    raise ValueError(
                        f"Run {run_id} network={network!r} unexpectedly disables {cproto_key}=False"
                    )
        if cmd_argv is not None:
            for cli_flag in (
                "--no-cproto-striation-branch",
                "--no-cproto-contrast-calibration",
                "--no-cproto-memory-rnc",
                "--no-cproto-multiscale-tangent",
            ):
                if cli_flag in cmd_argv:
                    raise ValueError(f"Run {run_id} network={network!r} unexpectedly passes {cli_flag}")

    if network != "complex_BridgeProtoNet":
        if training_cfg is not None:
            for bproto_key in (
                "bproto_radial_clean",
                "bproto_striation_product",
                "bproto_hybrid_ld_readout",
                "bproto_batch_renorm",
            ):
                if training_cfg.get(bproto_key) is False:
                    raise ValueError(
                        f"Run {run_id} network={network!r} unexpectedly disables {bproto_key}=False"
                    )
        if cmd_argv is not None:
            for cli_flag in (
                "--no-bproto-radial-clean",
                "--no-bproto-striation-product",
                "--no-bproto-hybrid-ld-readout",
                "--no-bproto-batch-renorm",
            ):
                if cli_flag in cmd_argv:
                    raise ValueError(f"Run {run_id} network={network!r} unexpectedly passes {cli_flag}")

    if network == "complex_BridgeProtoNet" or variant in BPROTO_VARIANT_FLAGS:
        if training_summary is None or not isinstance(training_summary.get("model_config"), dict):
            raise ValueError(
                f"Run {run_id} complex_BridgeProtoNet requires model_config in train_outputs summary JSON"
            )
        expected_bproto = BPROTO_VARIANT_FLAGS[variant]
        bproto_pairs = (
            (
                "use_radial_clean",
                "bproto_radial_clean",
                "--no-bproto-radial-clean",
                expected_bproto[0],
            ),
            (
                "use_striation_product",
                "bproto_striation_product",
                "--no-bproto-striation-product",
                expected_bproto[1],
            ),
            (
                "use_hybrid_ld_readout",
                "bproto_hybrid_ld_readout",
                "--no-bproto-hybrid-ld-readout",
                expected_bproto[2],
            ),
            (
                "use_batch_renorm",
                "bproto_batch_renorm",
                "--no-bproto-batch-renorm",
                expected_bproto[3],
            ),
        )
        return _verify_boolean_switch_quad(
            run_id=run_id,
            variant=variant,
            model_cfg=model_cfg,
            training_cfg=training_cfg,
            cmd_argv=cmd_argv,
            metric_entry=metric_entry,
            switch_pairs=bproto_pairs,
        )

    if network == "complex_ConformerProtoNet" or variant in CPROTO_VARIANT_FLAGS:
        if training_summary is None or not isinstance(training_summary.get("model_config"), dict):
            raise ValueError(
                f"Run {run_id} complex_ConformerProtoNet requires model_config in train_outputs summary JSON"
            )
        expected_cproto = CPROTO_VARIANT_FLAGS[variant]
        cproto_pairs = (
            (
                "use_striation_branch",
                "cproto_striation_branch",
                "--no-cproto-striation-branch",
                expected_cproto[0],
            ),
            (
                "use_contrast_calibration",
                "cproto_contrast_calibration",
                "--no-cproto-contrast-calibration",
                expected_cproto[1],
            ),
            (
                "use_memory_rnc",
                "cproto_memory_rnc",
                "--no-cproto-memory-rnc",
                expected_cproto[2],
            ),
            (
                "use_multiscale_tangent",
                "cproto_multiscale_tangent",
                "--no-cproto-multiscale-tangent",
                expected_cproto[3],
            ),
        )
        return _verify_boolean_switch_quad(
            run_id=run_id,
            variant=variant,
            model_cfg=model_cfg,
            training_cfg=training_cfg,
            cmd_argv=cmd_argv,
            metric_entry=metric_entry,
            switch_pairs=cproto_pairs,
        )

    if network == "audio_ProtoKernelNet" or variant in PROTO_VARIANT_FLAGS:
        if training_summary is None or not isinstance(training_summary.get("model_config"), dict):
            raise ValueError(f"Run {run_id} audio_ProtoKernelNet requires model_config in train_outputs summary JSON")
        expected_flags = PROTO_VARIANT_FLAGS[variant]
        proto_pairs = (
            ("use_bc_backbone", "proto_bc_backbone", "--no-proto-bc-backbone", expected_flags[0]),
            ("use_filter_mix", "proto_filter_mix", "--no-proto-filter-mix", expected_flags[1]),
            ("use_rnc_loss", "proto_rnc_loss", "--no-proto-rnc-loss", expected_flags[2]),
            ("use_local_residual", "proto_local_residual", "--no-proto-local-residual", expected_flags[3]),
        )
        return _verify_boolean_switch_quad(
            run_id=run_id,
            variant=variant,
            model_cfg=model_cfg,
            training_cfg=training_cfg,
            cmd_argv=cmd_argv,
            metric_entry=metric_entry,
            switch_pairs=proto_pairs,
        )

    if variant in {"mtcl_Net_cl020", "mtcl_Net_cl025"}:
        obs_lambda: list[tuple[str, object]] = [
            ("summary.model_config.lambda_cl", model_cfg.get("lambda_cl")),
            (
                "request.training.mtcl_lambda_cl",
                training_cfg.get("mtcl_lambda_cl") if training_cfg is not None else None,
            ),
            ("report.metric.mtcl_lambda_cl", metric_entry.get("mtcl_lambda_cl")),
        ]
        if variant == "mtcl_Net_cl020":
            lam = _consensus_value(obs_lambda, f"{run_id} mtcl lambda_cl", required=True)
            if not math.isclose(finite_float(lam, "lambda_cl", nonnegative=True), 0.20, rel_tol=0.0, abs_tol=1e-9):
                raise ValueError(f"Variant mtcl_Net_cl020 requires lambda_cl=0.20, got {lam!r}")
            return {"lambda_cl": 0.20}
        lam_opt = _consensus_value(obs_lambda, f"{run_id} mtcl lambda_cl", required=False)
        lam_val = 0.25 if lam_opt is None else finite_float(lam_opt, "lambda_cl", nonnegative=True)
        if not math.isclose(lam_val, 0.25, rel_tol=0.0, abs_tol=1e-9):
            raise ValueError(f"Variant mtcl_Net_cl025 requires lambda_cl=0.25, got {lam_val!r}")
        return {"lambda_cl": 0.25}

    if variant in {
        "complex_FreqConformer_LD",
        "wo_StriationConformer",
        "wo_ContrastCal",
        "wo_HybridReadout",
    }:
        expected_conformer = {
            "complex_FreqConformer_LD": (True, True, True),
            "wo_StriationConformer": (False, True, True),
            "wo_ContrastCal": (True, False, True),
            "wo_HybridReadout": (True, True, False),
        }[variant]
        flag_pairs = (
            ("use_striation_branch", "conformer_striation_branch", expected_conformer[0]),
            ("use_contrast_calibration", "conformer_contrast_calibration", expected_conformer[1]),
            ("use_hybrid_readout", "conformer_hybrid_readout", expected_conformer[2]),
        )
        resolved_flags: dict[str, bool] = {}
        for model_key, train_key, expected_bool in flag_pairs:
            obs = [
                (f"summary.model_config.{model_key}", model_cfg.get(model_key)),
                (
                    f"request.training.{train_key}",
                    training_cfg.get(train_key) if training_cfg is not None else None,
                ),
                (f"report.metric.{train_key}", metric_entry.get(train_key)),
            ]
            raw_flag = _consensus_value(obs, f"{run_id} {model_key}", required=not expected_bool)
            actual_bool = True if raw_flag is None else raw_flag
            if type(actual_bool) is not bool or actual_bool is not expected_bool:
                raise ValueError(
                    f"Run {run_id} variant {variant!r} requires {model_key}={expected_bool}, observed {actual_bool!r}"
                )
            resolved_flags[model_key] = actual_bool
        return resolved_flags

    return model_cfg


def verify_slot(
    slot: dict[str, object],
    data_root: Path,
    base_windows: dict[str, int],
    sources: dict[str, dict],
    *,
    test_windows: dict[str, int] | None = None,
    expected_epochs: int = CANONICAL_EPOCHS,
) -> dict[str, object]:
    effective_test_windows = CANONICAL_TEST_WINDOWS if test_windows is None else test_windows
    run_id = str(slot["run_id"])
    raw_run_dir = data_root / run_id
    if raw_run_dir.is_symlink() or not raw_run_dir.is_dir():
        raise ValueError(f"Missing or symlinked run directory: {raw_run_dir}")
    run_dir = raw_run_dir.resolve()
    if not run_dir.is_relative_to(data_root.resolve()):
        raise ValueError(f"Run directory escapes output/data root: {raw_run_dir}")

    report_obj = read_evidence_json(run_dir / "report.json", sources, run_dir)
    if not isinstance(report_obj, dict):
        raise ValueError(f"report.json in {run_id} must be a JSON object")
    if report_obj.get("status") != "PASS":
        raise ValueError(f"Run {run_id} report status must be PASS, got {report_obj.get('status')!r}")
    if report_obj.get("pack") != DEFAULT_PACK:
        raise ValueError(f"Run {run_id} pack mismatch: {report_obj.get('pack')!r}")
    if report_obj.get("run_id") != run_id:
        raise ValueError(f"Run {run_id} report.run_id mismatch: {report_obj.get('run_id')!r}")
    if "exit_code" in report_obj and report_obj.get("exit_code") != 0:
        raise ValueError(f"Run {run_id} exit_code must be 0, got {report_obj.get('exit_code')!r}")
    if "not_run" in report_obj and report_obj.get("not_run") != []:
        raise ValueError(f"Run {run_id} has unexecuted phases: {report_obj.get('not_run')!r}")

    for pin_field, report_field in (
        ("expected_source_sha256", "source_sha256"),
        ("expected_config_sha256", "config_sha256"),
    ):
        if pin_field in slot and report_obj.get(report_field) != slot[pin_field]:
            raise ValueError(f"Run {run_id} {report_field} differs from ledger pin")

    request_obj: dict[str, object] | None = None
    if (run_dir / "request.json").exists():
        loaded_req = read_evidence_json(run_dir / "request.json", sources, run_dir)
        if not isinstance(loaded_req, dict):
            raise ValueError(f"Invalid request.json in {run_id}")
        request_obj = loaded_req

    resolved_cfg_obj: dict[str, object] | None = None
    if (run_dir / "resolved_config.json").exists():
        loaded_res = read_evidence_json(run_dir / "resolved_config.json", sources, run_dir)
        if not isinstance(loaded_res, dict):
            raise ValueError(f"Invalid resolved_config.json in {run_id}")
        resolved_cfg_obj = loaded_res

    _check_manifest_and_request(run_dir, report_obj, request_obj, resolved_cfg_obj, sources)

    dataset_manifest_obj: dict[str, object] | None = None
    if (run_dir / "dataset_manifest.json").exists():
        loaded_dm = read_evidence_json(run_dir / "dataset_manifest.json", sources, run_dir)
        if not isinstance(loaded_dm, dict):
            raise ValueError(f"Invalid dataset_manifest.json in {run_id}")
        dataset_manifest_obj = loaded_dm
        if "pack" in dataset_manifest_obj and dataset_manifest_obj.get("pack") != DEFAULT_PACK:
            raise ValueError(f"dataset_manifest.json pack mismatch in {run_id}")

    if (run_dir / "reports/metrics.json").exists():
        metrics_doc = read_evidence_json(run_dir / "reports/metrics.json", sources, run_dir)
        if not isinstance(metrics_doc, dict) or metrics_doc.get("status") != "PASS":
            raise ValueError(f"reports/metrics.json is not PASS in {run_id}")
        if metrics_doc.get("metrics") != report_obj.get("metrics"):
            raise ValueError(f"reports/metrics.json differs from report.json metrics in {run_id}")

    if (run_dir / "delivery-verification.json").exists():
        delivery = read_evidence_json(run_dir / "delivery-verification.json", sources, run_dir)
        if not isinstance(delivery, dict) or delivery.get("status") != "PASS" or delivery.get("run_id") != run_id:
            raise ValueError(f"delivery-verification.json is not PASS in {run_id}")

    method = str(slot["method"])
    model = str(slot["model"])
    network = str(slot["network"])
    variant = str(slot["variant"])
    quadrant = str(slot["quadrant"])
    stride = int(slot["stride"])
    seed = int(slot["seed"])
    expected_batch_size = slot["batch_size"]
    group = str(slot["group"])
    topic = str(slot["topic"])
    part = str(slot["part"])
    family = architecture_family(network)

    if "checks" in report_obj:
        checks = report_obj["checks"]
        if not isinstance(checks, list) or any(not isinstance(c, dict) for c in checks):
            raise ValueError(f"Invalid checks list in {run_id}")
        for check in checks:
            st = check.get("status")
            if st not in {"PASS", "SKIP"} or (st == "SKIP" and check.get("name") != "data_generation"):
                raise ValueError(f"Unsuccessful check {check.get('name')!r}={st!r} in {run_id}")
        eval_phase = f"evaluate_{method}_{model}"
        if not any(c.get("name") == eval_phase and c.get("status") == "PASS" for c in checks):
            raise ValueError(f"Missing PASS phase {eval_phase} in {run_id}")

    raw_metrics = report_obj.get("metrics")
    if not isinstance(raw_metrics, list) or not raw_metrics:
        raise ValueError(f"report.json in {run_id} contains no model metrics")
    matched_metrics = [
        m for m in raw_metrics if isinstance(m, dict) and m.get("method") == method and m.get("model") == model
    ]
    if len(matched_metrics) != 1:
        raise ValueError(f"Expected exactly 1 metric entry for {method}/{model} in {run_id}, found {len(matched_metrics)}")
    metric_entry = matched_metrics[0]

    samples = metric_entry.get("samples")
    expected_test_count = effective_test_windows[quadrant]
    if type(samples) is not int or samples != expected_test_count:
        raise ValueError(
            f"Test sample count mismatch in {run_id} {quadrant} {method}/{model}: "
            f"got {samples!r}, expected {expected_test_count}"
        )
    indices = metric_entry.get("source_segment_indices")
    if (
        not isinstance(indices, list)
        or len(indices) != samples
        or any(type(idx) is not int or idx < 1 for idx in indices)
        or any(left >= right for left, right in zip(indices, indices[1:]))
    ):
        raise ValueError(f"Invalid or unsorted source_segment_indices in {run_id} {method}/{model}")

    km_values: dict[str, float] = {}
    for key, raw_field in REPORT_METRIC_FIELD_BY_KEY.items():
        km_values[key] = finite_float(
            metric_entry.get(raw_field),
            f"{run_id}:{raw_field}",
            nonnegative=key in NONNEGATIVE_METRIC_KEYS,
        )
    max_error_km = finite_float(metric_entry.get("max_error_km"), f"{run_id}:max_error_km", nonnegative=True)
    mape_pct = finite_float(metric_entry.get("mape_pct"), f"{run_id}:mape_pct", nonnegative=True)

    model_dir = run_dir / "project/outputs/networks_results" / method / model
    pred_csv = _required_single_glob(model_dir / "test_outputs", "*_predictions_*.csv", f"{run_id} prediction CSV")
    pred_rows = parse_prediction_bytes(read_evidence_bytes(pred_csv, sources, run_dir), source=pred_csv)
    recomputed = compute_prediction_metrics(pred_rows)
    if recomputed["samples"] != samples or recomputed["source_segment_indices"] != indices:
        raise ValueError(f"Prediction CSV indices/samples differ from report.json in {run_id} {method}/{model}")
    for raw_field in ("mae_km", "rmse_km", "bias_km", "debiased_rmse_km", "p95_abs_km", "max_error_km"):
        if not math.isclose(
            finite_float(metric_entry[raw_field], raw_field),
            recomputed[raw_field],
            rel_tol=1e-9,
            abs_tol=1e-9,
        ):
            raise ValueError(f"Recomputed {raw_field} from prediction CSV differs from report in {run_id}")

    pred_metrics_csv = run_dir / f"project/outputs/networks_results/{method}/prediction_metrics_{method.lower()}.csv"
    if pred_metrics_csv.is_file():
        read_evidence_bytes(pred_metrics_csv, sources, run_dir)

    zone_metrics = compute_zone_metrics(pred_rows)
    prediction_triplets = [(r.source_index, r.time_s, r.true_km) for r in pred_rows]

    abs_bias_km = abs(km_values["bias"])
    bias_energy_share = (km_values["bias"] * km_values["bias"]) / max(km_values["rmse"] * km_values["rmse"], 1e-12)

    req_cfg = (
        request_obj.get("config")
        if request_obj is not None and isinstance(request_obj.get("config"), dict)
        else (resolved_cfg_obj.get("config", resolved_cfg_obj) if isinstance(resolved_cfg_obj, dict) else None)
    )
    req_val = req_cfg.get("validation") if isinstance(req_cfg, dict) and isinstance(req_cfg.get("validation"), dict) else None
    req_train = req_cfg.get("training") if isinstance(req_cfg, dict) and isinstance(req_cfg.get("training"), dict) else None
    req_grnn = req_cfg.get("grnn") if isinstance(req_cfg, dict) and isinstance(req_cfg.get("grnn"), dict) else None

    if req_val is not None and "device" in req_val and not str(req_val["device"]).startswith("cuda"):
        raise ValueError(f"Run {run_id} violates CUDA execution contract: device={req_val['device']!r}")

    expected_windows = subsampled_endpoint_count(base_windows[quadrant], stride)
    if dataset_manifest_obj is not None:
        dm_split = dataset_manifest_obj.get("split_mode")
        if dm_split is not None and family == "neural" and dm_split != "periodic_blocked":
            raise ValueError(f"Run {run_id} dataset_manifest.json split_mode={dm_split!r} != 'periodic_blocked'")
        dm_test = dataset_manifest_obj.get("test_windows")
        if dm_test is not None and dm_test != expected_test_count:
            raise ValueError(
                f"Run {run_id} dataset_manifest.json test_windows={dm_test!r} != expected {expected_test_count}"
            )
        dm_train = dataset_manifest_obj.get("train_windows")
        if dm_train is not None and family == "neural" and dm_train != expected_windows:
            raise ValueError(
                f"Run {run_id} dataset_manifest.json train_windows={dm_train!r} != expected {expected_windows}"
            )

    train_or_ref_windows: int | None = None
    val_windows: int | None = None
    observed_batch_size: int | None = None
    train_indices: list[int] | None = None
    val_indices: list[int] | None = None
    observed_val_split_mode: str | None = None
    parameter_count: int | None = None
    variant_details: dict[str, object] = {}

    if family == "neural":
        assert isinstance(expected_batch_size, int)
        require_summary_json = (
            network in TOPIC04_NEURAL_MODELS
            or network in TOPIC05_NEURAL_MODELS
            or network in TOPIC06_NEURAL_MODELS
            or variant in PROTO_VARIANT_FLAGS
            or variant in CPROTO_VARIANT_FLAGS
            or variant in BPROTO_VARIANT_FLAGS
            or expected_batch_size != MAIN_NEURAL_BATCH_SIZE
            or stride > 1
            or topic in {"topic05", "topic06"}
        )
        summary_path = _optional_single_glob(model_dir / "train_outputs", "*_summary_*.json")
        if summary_path is None and require_summary_json:
            raise ValueError(f"Missing required neural train_outputs/*_summary_*.json in {run_id} {method}/{model}")
        training_summary: dict[str, object] | None = None
        if summary_path is not None:
            loaded_sum = read_evidence_json(summary_path, sources, run_dir)
            if not isinstance(loaded_sum, dict):
                raise ValueError(f"Invalid neural training summary in {run_id}")
            if loaded_sum.get("method") != method or loaded_sum.get("model_name") != model:
                raise ValueError(f"Neural summary method/model mismatch in {run_id}")
            training_summary = loaded_sum
            if "parameter_count" in training_summary and training_summary["parameter_count"] is not None:
                raw_pc = training_summary["parameter_count"]
                if type(raw_pc) is not int or raw_pc < 1:
                    raise ValueError(f"Invalid parameter_count={raw_pc!r} in {run_id}")
                parameter_count = raw_pc

        cmd_argv: list[str] | None = None
        cmd_path = run_dir / f"logs/train_{method}_{model}.command.json"
        if cmd_path.is_file():
            cmd_doc = read_evidence_json(cmd_path, sources, run_dir)
            if isinstance(cmd_doc, dict) and isinstance(cmd_doc.get("argv"), list):
                cmd_argv = [str(x) for x in cmd_doc["argv"]]

        epochs = metric_entry.get("epochs")
        if type(epochs) is not int or epochs != expected_epochs:
            raise ValueError(
                f"Neural slot {run_id} {method}/{model} requires epochs={expected_epochs}, got {epochs!r}"
            )
        if training_summary is not None:
            start_ep = training_summary.get("start_epoch")
            end_ep = training_summary.get("end_epoch")
            if type(start_ep) is not int or type(end_ep) is not int or start_ep < 1 or end_ep < start_ep:
                raise ValueError(
                    f"Neural summary in {run_id} has invalid start_epoch={start_ep!r}, end_epoch={end_ep!r}"
                )
            span_epochs = end_ep - start_ep + 1
            if span_epochs != expected_epochs or end_ep != epochs:
                raise ValueError(
                    f"Neural summary epoch span mismatch in {run_id}: "
                    f"start_epoch={start_ep}, end_epoch={end_ep} (span={span_epochs}), expected {expected_epochs}"
                )
        if req_train is not None and req_train.get("epochs") != expected_epochs:
            raise ValueError(
                f"Configured request.training.epochs={req_train.get('epochs')!r} != {expected_epochs} in {run_id}"
            )
        if cmd_argv is not None:
            cmd_ep = _parse_cli_option_int(cmd_argv, "--epochs")
            if cmd_ep is not None and cmd_ep != expected_epochs:
                raise ValueError(f"CLI --epochs={cmd_ep} != {expected_epochs} in {run_id}")

        hist_path = _optional_single_glob(model_dir / "train_outputs", "*_history_*.json")
        if hist_path is not None:
            hist = read_evidence_json(hist_path, sources, run_dir)
            if not isinstance(hist, list) or len(hist) != expected_epochs:
                raise ValueError(f"Training history length differs from epochs={expected_epochs} in {run_id}")

        obs_seed = _consensus_value(
            [
                ("summary.seed", training_summary.get("seed") if training_summary else None),
                ("request.validation.seed", req_val.get("seed") if req_val else None),
                ("command.seed", _parse_cli_option_int(cmd_argv, "--seed") if cmd_argv else None),
                ("report.metric.seed", metric_entry.get("seed")),
                ("report.seed", report_obj.get("seed")),
            ],
            f"{run_id} seed",
            required=True,
        )
        if obs_seed != seed:
            raise ValueError(f"Run {run_id} seed={obs_seed!r} differs from ledger seed={seed}")

        obs_split = _consensus_value(
            [
                ("summary.val_split_mode", training_summary.get("val_split_mode") if training_summary else None),
                ("request.training.val_split_mode", req_train.get("val_split_mode") if req_train else None),
                ("command.val_split_mode", _parse_cli_option_str(cmd_argv, "--val-split-mode") if cmd_argv else None),
                ("report.metric.val_split_mode", metric_entry.get("val_split_mode")),
            ],
            f"{run_id} neural val_split_mode",
            required=True,
        )
        if obs_split != "periodic_blocked":
            raise ValueError(f"Neural slot in {run_id} requires val_split_mode='periodic_blocked', got {obs_split!r}")
        observed_val_split_mode = "periodic_blocked"

        cmd_stride = (
            (_parse_cli_option_int(cmd_argv, "--train-subsample-stride") or 1) if cmd_argv is not None else None
        )
        obs_stride = _consensus_value(
            [
                (
                    "summary.train_subsample_stride",
                    training_summary.get("train_subsample_stride") if training_summary else None,
                ),
                (
                    "request.training.train_subsample_stride",
                    int(req_train.get("train_subsample_stride", 1)) if req_train is not None else None,
                ),
                ("command.train_subsample_stride", cmd_stride),
                ("report.metric.train_subsample_stride", metric_entry.get("train_subsample_stride")),
            ],
            f"{run_id} train_subsample_stride",
            required=True,
        )
        if obs_stride != stride:
            raise ValueError(f"Run {run_id} train_subsample_stride={obs_stride!r} differs from ledger stride={stride}")

        obs_bs = _consensus_value(
            [
                ("summary.batch_size", training_summary.get("batch_size") if training_summary else None),
                ("request.training.batch_size", req_train.get("batch_size") if req_train else None),
                ("command.batch_size", _parse_cli_option_int(cmd_argv, "--batch-size") if cmd_argv else None),
                ("report.metric.batch_size", metric_entry.get("batch_size")),
            ],
            f"{run_id} neural batch_size",
            required=True,
        )
        if type(obs_bs) is not int or obs_bs != expected_batch_size:
            raise ValueError(
                f"Run {run_id} neural batch_size={obs_bs!r} differs from declared slot batch_size={expected_batch_size} "
                f"(group={group!r}; batch_size=16 runs are strictly barred from batch_size=64 main_matrix/ablation)"
            )
        observed_batch_size = obs_bs

        log_train_count: int | None = None
        log_val_count: int | None = None
        train_log = run_dir / f"logs/train_{method}_{model}.log"
        if train_log.is_file():
            log_text = read_evidence_bytes(train_log, sources, run_dir).decode("utf-8", errors="replace")
            match = re.search(r"Train/val samples:\s*(\d+)/(\d+)", log_text)
            if match:
                log_train_count = int(match.group(1))
                log_val_count = int(match.group(2))

        raw_train_count = _consensus_value(
            [
                (
                    "summary.train_sample_count",
                    training_summary.get("train_sample_count") if training_summary else None,
                ),
                ("log.train_sample_count", log_train_count),
                ("report.metric.train_sample_count", metric_entry.get("train_sample_count")),
            ],
            f"{run_id} train_sample_count",
            required=True,
        )
        if type(raw_train_count) is not int or raw_train_count != expected_windows:
            raise ValueError(
                f"Neural slot {run_id} {quadrant} stride={stride} train_sample_count={raw_train_count!r} "
                f"differs from expected {expected_windows}"
            )
        train_or_ref_windows = raw_train_count

        raw_val_count = _consensus_value(
            [
                ("summary.val_sample_count", training_summary.get("val_sample_count") if training_summary else None),
                ("log.val_sample_count", log_val_count),
                ("report.metric.val_sample_count", metric_entry.get("val_sample_count")),
            ],
            f"{run_id} val_sample_count",
            required=False,
        )
        if raw_val_count is not None:
            if type(raw_val_count) is not int or raw_val_count < 1:
                raise ValueError(f"Invalid val_sample_count in {run_id}")
            val_windows = raw_val_count

        if training_summary is not None and isinstance(training_summary.get("train_indices"), list):
            t_idx = training_summary["train_indices"]
            if len(t_idx) != train_or_ref_windows or any(type(x) is not int for x in t_idx):
                raise ValueError(f"Invalid summary train_indices in {run_id}")
            train_indices = list(t_idx)
        if training_summary is not None and isinstance(training_summary.get("val_indices"), list):
            v_idx = training_summary["val_indices"]
            if any(type(x) is not int for x in v_idx):
                raise ValueError(f"Invalid summary val_indices in {run_id}")
            val_indices = list(v_idx)

        variant_details = _verify_neural_variant_config(
            run_id=run_id,
            network=network,
            variant=variant,
            training_summary=training_summary,
            training_cfg=req_train,
            cmd_argv=cmd_argv,
            metric_entry=metric_entry,
        )

        if network == "complex_BridgeProtoNet":
            if parameter_count is None:
                raise ValueError(f"Run {run_id} complex_BridgeProtoNet requires parameter_count in summary JSON")
            max_allowed_params = CONFORMER_LD_ANCHOR_PARAMS[method]
            if parameter_count > max_allowed_params:
                raise ValueError(
                    f"Run {run_id} {method}/complex_BridgeProtoNet ({variant}) parameter_count={parameter_count} "
                    f"exceeds capacity upper bound {max_allowed_params}"
                )
            if variant == "bproto_bridge_a_equiv" and parameter_count != BRIDGE_A_ANCHOR_PARAMS[method]:
                raise ValueError(
                    f"Run {run_id} {method}/bproto_bridge_a_equiv parameter_count={parameter_count} "
                    f"must equal Bridge A ({BRIDGE_A_ANCHOR_PARAMS[method]})"
                )

    elif family == "grnn":
        grnn_summary_path = _optional_single_glob(model_dir / "reference_outputs", "*_summary*.json")
        grnn_summary: dict[str, object] | None = None
        if grnn_summary_path is not None:
            loaded_gsum = read_evidence_json(grnn_summary_path, sources, run_dir)
            if not isinstance(loaded_gsum, dict):
                raise ValueError(f"Invalid GRNN summary JSON in {run_id}")
            if loaded_gsum.get("method") != method or loaded_gsum.get("model_name") != model:
                raise ValueError(f"GRNN summary method/model mismatch in {run_id}")
            grnn_summary = loaded_gsum

        sigma_search_path = _optional_single_glob(model_dir / "reference_outputs", "*_sigma_search*.json")
        sigma_has_cv_fields = False
        if sigma_search_path is not None:
            sigma_rows = read_evidence_json(sigma_search_path, sources, run_dir)
            if not isinstance(sigma_rows, list) or not sigma_rows:
                raise ValueError(f"Invalid GRNN sigma_search JSON in {run_id}")
            sigma_has_cv_fields = any(isinstance(r, dict) and "mean_mape_pct" in r for r in sigma_rows)

        obs_seed = _consensus_value(
            [
                ("request.validation.seed", req_val.get("seed") if req_val else None),
                ("report.metric.seed", metric_entry.get("seed")),
                ("report.seed", report_obj.get("seed")),
            ],
            f"{run_id} seed",
            required=True,
        )
        if obs_seed != seed:
            raise ValueError(f"GRNN run {run_id} seed={obs_seed!r} differs from ledger seed={seed}")

        obs_stride = _consensus_value(
            [
                (
                    "summary.reference_subsample_stride",
                    grnn_summary.get("reference_subsample_stride") if grnn_summary else None,
                ),
                (
                    "request.grnn.reference_subsample_stride",
                    int(req_grnn.get("reference_subsample_stride", 1)) if req_grnn is not None else None,
                ),
                ("report.metric.reference_subsample_stride", metric_entry.get("reference_subsample_stride")),
            ],
            f"{run_id} reference_subsample_stride",
            required=True,
        )
        if obs_stride != stride:
            raise ValueError(
                f"GRNN run {run_id} reference_subsample_stride={obs_stride!r} differs from ledger stride={stride}"
            )

        log_pattern_count: int | None = None
        log_sigma_source: str | None = None
        grnn_log = run_dir / f"logs/grnn_{method}_build.log"
        if grnn_log.is_file():
            glog_text = read_evidence_bytes(grnn_log, sources, run_dir).decode("utf-8", errors="replace")
            m_pat = re.search(r"Pattern layer size:\s*(\d+)", glog_text)
            if m_pat:
                log_pattern_count = int(m_pat.group(1))
            m_src = re.search(r"Spread sigma:\s*[0-9.eE+-]+\s*\(([^)]+)\)", glog_text)
            if m_src:
                log_sigma_source = m_src.group(1).strip()

        mode_obs = [
            ("summary.val_split_mode", grnn_summary.get("val_split_mode") if grnn_summary else None),
            (
                "request.grnn.val_split_mode",
                str(req_grnn.get("val_split_mode", "legacy")) if req_grnn is not None else None,
            ),
            ("report.metric.val_split_mode", metric_entry.get("val_split_mode")),
        ]
        expected_grnn_mode = str(slot["grnn_mode"])
        if expected_grnn_mode == "periodic_blocked":
            obs_mode = _consensus_value(mode_obs, f"{run_id} GRNN val_split_mode", required=True)
            if obs_mode != "periodic_blocked":
                raise ValueError(
                    f"GRNN slot in {run_id} claims periodic_blocked but observed val_split_mode={obs_mode!r}"
                )
            if sigma_has_cv_fields or log_sigma_source == "cross_validation":
                raise ValueError(f"GRNN slot in {run_id} used cross_validation (legacy), not periodic_blocked")
            if grnn_summary is not None and grnn_summary.get("sigma_source") not in {
                None,
                "periodic_blocked_validation",
            }:
                raise ValueError(
                    f"GRNN periodic_blocked summary in {run_id} has invalid sigma_source={grnn_summary.get('sigma_source')!r}"
                )
            observed_val_split_mode = "periodic_blocked"
        else:
            obs_mode_opt = _consensus_value(mode_obs, f"{run_id} GRNN val_split_mode", required=False)
            obs_mode_final = "legacy" if obs_mode_opt is None else str(obs_mode_opt)
            if obs_mode_final != "legacy":
                raise ValueError(
                    f"GRNN slot in {run_id} claims legacy but observed val_split_mode={obs_mode_final!r}"
                )
            observed_val_split_mode = "legacy"

        raw_ref_count = _consensus_value(
            [
                (
                    "summary.reference_sample_count",
                    grnn_summary.get("reference_sample_count") if grnn_summary else None,
                ),
                ("summary.train_sample_count", grnn_summary.get("train_sample_count") if grnn_summary else None),
                ("log.pattern_layer_size", log_pattern_count),
                ("report.metric.reference_sample_count", metric_entry.get("reference_sample_count")),
            ],
            f"{run_id} GRNN reference_sample_count",
            required=True,
        )
        if type(raw_ref_count) is not int or raw_ref_count < 1:
            raise ValueError(f"Invalid GRNN reference_sample_count in {run_id}")
        if expected_grnn_mode == "periodic_blocked" and raw_ref_count != expected_windows:
            raise ValueError(
                f"Periodic-blocked GRNN {run_id} {quadrant} stride={stride} reference_sample_count={raw_ref_count} "
                f"differs from expected {expected_windows}"
            )
        train_or_ref_windows = raw_ref_count

        if grnn_summary is not None:
            if isinstance(grnn_summary.get("val_sample_count"), int):
                val_windows = int(grnn_summary["val_sample_count"])
            if isinstance(grnn_summary.get("train_indices"), list):
                g_t_idx = grnn_summary["train_indices"]
                if len(g_t_idx) != train_or_ref_windows or any(type(x) is not int for x in g_t_idx):
                    raise ValueError(f"Invalid GRNN summary train_indices in {run_id}")
                train_indices = list(g_t_idx)
            if isinstance(grnn_summary.get("val_indices"), list):
                g_v_idx = grnn_summary["val_indices"]
                if any(type(x) is not int for x in g_v_idx):
                    raise ValueError(f"Invalid GRNN summary val_indices in {run_id}")
                val_indices = list(g_v_idx)
            if "spread" in grnn_summary:
                variant_details["spread"] = finite_float(grnn_summary["spread"], "grnn.spread", nonnegative=True)

    elif family == "mfp":
        obs_seed = _consensus_value(
            [
                ("request.validation.seed", req_val.get("seed") if req_val else None),
                ("report.metric.seed", metric_entry.get("seed")),
                ("report.seed", report_obj.get("seed")),
            ],
            f"{run_id} seed",
            required=True,
        )
        if obs_seed != seed:
            raise ValueError(f"MFP run {run_id} seed={obs_seed!r} differs from ledger seed={seed}")
        mfp_sum_path = _optional_single_glob(model_dir / "reference_outputs", "*_mfp_summary_*.json")
        mfp_summary: dict[str, object] | None = None
        if mfp_sum_path is not None:
            loaded_mfp = read_evidence_json(mfp_sum_path, sources, run_dir)
            if not isinstance(loaded_mfp, dict):
                raise ValueError(f"Invalid MFP summary JSON in {run_id}")
            if loaded_mfp.get("method") != method or loaded_mfp.get("architecture") != network:
                raise ValueError(f"MFP summary method/architecture mismatch in {run_id}")
            mfp_summary = loaded_mfp
        elif isinstance(metric_entry.get("physics_summary"), dict):
            mfp_summary = dict(metric_entry["physics_summary"])
        if network == "LFDMFP":
            if mfp_summary is None:
                raise ValueError(f"Active LFDMFP in {run_id} requires v2 mfp_summary certificate")
            validate_lfd_summary(mfp_summary)
            variant_details["algorithm_version"] = LFD_ALGORITHM_VERSION

    raw_src_sha = report_obj.get("source_sha256")
    if topic in {"topic05", "topic06"} and (
        not isinstance(raw_src_sha, str) or not re.fullmatch(r"[0-9a-f]{64}", raw_src_sha)
    ):
        raise ValueError(f"{topic.upper()} run {run_id} requires valid 64-char hex source_sha256 in report.json")

    indices_sha256 = sha256_bytes(json.dumps(indices, separators=(",", ":")).encode("utf-8"))

    slot_record: dict[str, object] = {
        "quadrant": quadrant,
        "method": method,
        "network": network,
        "model": model,
        "variant": variant,
        "family": family,
        "group": group,
        "topic": topic,
        "part": part,
        "grnn_mode": slot["grnn_mode"],
        "seed": seed,
        "stride": stride,
        "nominal_ratio": STRIDE_RATIO_LABELS[stride],
        "batch_size": observed_batch_size,
        "epochs": expected_epochs if family == "neural" else None,
        "parameter_count": parameter_count,
        "run_id": run_id,
        "status": "PASS",
        "test_samples": samples,
        "near_samples": zone_metrics["near_samples"],
        "mid_samples": zone_metrics["mid_samples"],
        "far_samples": zone_metrics["far_samples"],
        "train_or_ref_windows": train_or_ref_windows,
        "val_windows": val_windows,
        "expected_same_budget_windows": expected_windows if family in {"neural", "grnn"} else None,
        "same_budget_as_neural": (
            True if family == "neural" else (slot["grnn_mode"] == "periodic_blocked" if family == "grnn" else False)
        ),
        "val_split_mode": observed_val_split_mode,
        "mae_km": km_values["mae"],
        "rmse_km": km_values["rmse"],
        "debiased_rmse_km": km_values["debiased_rmse"],
        "bias_km": km_values["bias"],
        "abs_bias_km": abs_bias_km,
        "bias_energy_share": bias_energy_share,
        "p95_abs_km": km_values["p95_abs"],
        "max_error_km": max_error_km,
        "mape_pct": mape_pct,
        "source_segment_indices": indices,
        "test_indices_sha256": indices_sha256,
        "source_sha256": raw_src_sha,
        "config_sha256": report_obj.get("config_sha256"),
        "variant_details": variant_details,
        "_train_indices": train_indices,
        "_val_indices": val_indices,
        "_prediction_triplets": prediction_triplets,
    }
    for zprefix in ("near", "mid", "far"):
        for zfield in ("mae_km", "rmse_km", "debiased_rmse_km", "bias_km", "abs_bias_km", "bias_energy_share"):
            slot_record[f"{zprefix}_{zfield}"] = float(zone_metrics[f"{zprefix}_{zfield}"])
    for mkey in METRIC_KEYS:
        slot_record[f"{mkey}_m"] = float(slot_record[f"{mkey}_km"]) * 1000.0
    slot_record["max_error_m"] = max_error_km * 1000.0
    return slot_record


def audit_source_sha256_and_parameters(
    verified_slots: list[dict[str, object]],
    *,
    expected_topic05_sha256: str | None = None,
    require_topic05_present: bool = False,
    expected_topic06_sha256: str | None = None,
    require_topic06_present: bool = False,
    allow_multiple_topic06_sha: bool = False,
) -> tuple[dict[str, object], dict[str, object]]:
    by_topic_counts: dict[str, dict[str, int]] = {t: defaultdict(int) for t in VALID_TOPICS}
    topic_slot_totals: dict[str, int] = {t: 0 for t in VALID_TOPICS}
    part_slot_totals: dict[str, int] = {p: 0 for p in PART_SPECS}
    t05_runs_by_sha: dict[str, list[str]] = defaultdict(list)
    t06_runs_by_sha: dict[str, list[str]] = defaultdict(list)

    for row in verified_slots:
        t = str(row["topic"])
        p = str(row["part"])
        sha = str(row["source_sha256"]) if row["source_sha256"] is not None else "<missing>"
        by_topic_counts[t][sha] += 1
        topic_slot_totals[t] += 1
        if p in part_slot_totals:
            part_slot_totals[p] += 1
        if t == "topic05":
            t05_runs_by_sha[sha].append(str(row["run_id"]))
        elif t == "topic06":
            t06_runs_by_sha[sha].append(str(row["run_id"]))

    t05_count = topic_slot_totals["topic05"]
    unique_t05_shas = sorted(t05_runs_by_sha)
    if (require_topic05_present or expected_topic05_sha256 is not None) and t05_count == 0:
        raise ValueError(
            "Single-source-SHA256 Topic 05 gate required Topic 05 slots, but ledger contains 0 Topic 05 slots"
        )
    if t05_count > 0:
        if len(unique_t05_shas) != 1:
            detail05 = {sha: rids[:3] for sha, rids in sorted(t05_runs_by_sha.items())}
            raise ValueError(
                f"Topic 05 single-source-SHA256 gate violated: observed {len(unique_t05_shas)} distinct "
                f"source_sha256 digests across {t05_count} Topic 05 slots: {detail05}"
            )
        observed_t05_sha: str | None = unique_t05_shas[0]
        if expected_topic05_sha256 is not None and observed_t05_sha != expected_topic05_sha256:
            raise ValueError(
                f"Topic 05 source_sha256 mismatch: observed {observed_t05_sha}, "
                f"expected {expected_topic05_sha256}"
            )
        single_t05_verified = True
    else:
        observed_t05_sha = None
        single_t05_verified = False

    t06_count = topic_slot_totals["topic06"]
    unique_t06_shas = sorted(t06_runs_by_sha)
    if (require_topic06_present or expected_topic06_sha256 is not None) and t06_count == 0:
        raise ValueError(
            "Single-source-SHA256 Topic 06 gate required Topic 06 slots, but ledger contains 0 Topic 06 slots"
        )
    if t06_count > 0:
        if len(unique_t06_shas) != 1 and not allow_multiple_topic06_sha:
            detail06 = {sha: rids[:3] for sha, rids in sorted(t06_runs_by_sha.items())}
            raise ValueError(
                f"Topic 06 single-source-SHA256 gate violated: observed {len(unique_t06_shas)} distinct "
                f"source_sha256 digests across {t06_count} Topic 06 slots: {detail06}"
            )
        observed_t06_sha: str | None = unique_t06_shas[0] if len(unique_t06_shas) == 1 else None
        if expected_topic06_sha256 is not None and (
            len(unique_t06_shas) != 1 or observed_t06_sha != expected_topic06_sha256
        ):
            raise ValueError(
                f"Topic 06 source_sha256 mismatch: observed {unique_t06_shas}, "
                f"expected {expected_topic06_sha256}"
            )
        single_t06_verified = len(unique_t06_shas) == 1
    else:
        observed_t06_sha = None
        single_t06_verified = False

    source_audit = {
        "topic_slot_counts": topic_slot_totals,
        "part_slot_counts": part_slot_totals,
        "expected_topic_slot_counts": {
            "topic03": EXPECTED_TOPIC03_SLOTS,
            "topic04": EXPECTED_TOPIC04_SLOTS,
            "topic05": EXPECTED_TOPIC05_SLOTS,
            "topic06": EXPECTED_TOPIC06_SLOTS,
            "total": EXPECTED_TOTAL_SLOTS,
        },
        "topic05_slot_count": t05_count,
        "topic05_expected_source_sha256": expected_topic05_sha256,
        "topic05_observed_source_sha256": observed_t05_sha,
        "topic05_unique_source_sha256s": unique_t05_shas,
        "topic05_single_source_verified": single_t05_verified,
        "topic06_slot_count": t06_count,
        "topic06_expected_source_sha256": expected_topic06_sha256,
        "topic06_observed_source_sha256": observed_t06_sha,
        "topic06_unique_source_sha256s": unique_t06_shas,
        "topic06_single_source_verified": single_t06_verified,
        "allow_multiple_topic06_sha": allow_multiple_topic06_sha,
        "by_topic": {t: dict(sorted(by_topic_counts[t].items())) for t in VALID_TOPICS},
    }

    param_groups: dict[tuple[str, str, str], set[int]] = defaultdict(set)
    param_slot_counts: dict[tuple[str, str, str], int] = defaultdict(int)
    for row in verified_slots:
        pc = row.get("parameter_count")
        if isinstance(pc, int):
            key = (str(row["method"]), str(row["network"]), str(row["variant"]))
            param_groups[key].add(pc)
            param_slot_counts[key] += 1

    param_records: list[dict[str, object]] = []
    full_cproto_by_method: dict[str, int] = {}
    full_bproto_by_method: dict[str, int] = {}
    for (method, network, variant), pcs in sorted(param_groups.items()):
        sorted_pcs = sorted(pcs)
        if (variant in CPROTO_VARIANT_FLAGS or variant in BPROTO_VARIANT_FLAGS) and len(sorted_pcs) > 1:
            raise ValueError(
                f"Inconsistent parameter_count across slots for ({method}, {network}, {variant}): {sorted_pcs}"
            )
        rec: dict[str, object] = {
            "method": method,
            "network": network,
            "variant": variant,
            "slots_with_parameter_count": param_slot_counts[(method, network, variant)],
            "parameter_count": sorted_pcs[0] if len(sorted_pcs) == 1 else None,
            "observed_parameter_counts": sorted_pcs,
        }
        if variant == "complex_ConformerProtoNet" and len(sorted_pcs) == 1:
            full_cproto_by_method[method] = sorted_pcs[0]
        if variant == "complex_BridgeProtoNet" and len(sorted_pcs) == 1:
            full_bproto_by_method[method] = sorted_pcs[0]
        param_records.append(rec)

    cproto_parity_checks: dict[str, dict[str, object]] = {}
    for method, actual_params in sorted(full_cproto_by_method.items()):
        anchor_params = CONFORMER_LD_ANCHOR_PARAMS[method]
        rel_diff = (actual_params - anchor_params) / anchor_params
        within_tol = abs(rel_diff) <= PARAM_PARITY_TOLERANCE_RATIO
        cproto_parity_checks[method] = {
            "method": method,
            "cproto_full_params": actual_params,
            "conformer_ld_anchor_params": anchor_params,
            "delta_params": actual_params - anchor_params,
            "relative_diff_pct": rel_diff * 100.0,
            "within_2pct_budget": within_tol,
        }

    bproto_capacity_checks: dict[str, dict[str, object]] = {}
    for method, actual_params in sorted(full_bproto_by_method.items()):
        anchor_params = CONFORMER_LD_ANCHOR_PARAMS[method]
        bridge_a_params = BRIDGE_A_ANCHOR_PARAMS[method]
        rel_diff = (actual_params - anchor_params) / anchor_params
        within_upper_bound = actual_params <= anchor_params
        bproto_capacity_checks[method] = {
            "method": method,
            "bproto_full_params": actual_params,
            "conformer_ld_anchor_params": anchor_params,
            "bridge_a_anchor_params": bridge_a_params,
            "delta_vs_conformer_ld": actual_params - anchor_params,
            "delta_vs_bridge_a": actual_params - bridge_a_params,
            "relative_diff_vs_conformer_ld_pct": rel_diff * 100.0,
            "within_upper_bound": within_upper_bound,
        }

    param_audit = {
        "anchor_conformer_ld_params": dict(CONFORMER_LD_ANCHOR_PARAMS),
        "anchor_bridge_a_params": dict(BRIDGE_A_ANCHOR_PARAMS),
        "tolerance_pct": PARAM_PARITY_TOLERANCE_RATIO * 100.0,
        "cproto_1to1_parity": cproto_parity_checks,
        "bproto_capacity_bounds": bproto_capacity_checks,
        "by_model_variant": param_records,
    }
    return source_audit, param_audit


def verify_cross_slot_consistency(
    verified_slots: list[dict[str, object]],
    base_windows: dict[str, int],
) -> tuple[dict[str, dict[str, object]], list[dict[str, object]], list[dict[str, object]]]:
    by_quadrant: dict[str, list[dict[str, object]]] = defaultdict(list)
    for row in verified_slots:
        by_quadrant[str(row["quadrant"])].append(row)

    quadrant_identities: dict[str, dict[str, object]] = {}
    for quadrant in sorted(by_quadrant):
        rows = by_quadrant[quadrant]
        anchor = rows[0]
        anchor_indices = anchor["source_segment_indices"]
        anchor_triplets = anchor["_prediction_triplets"]
        anchor_zones = (anchor["near_samples"], anchor["mid_samples"], anchor["far_samples"])
        for other in rows[1:]:
            if other["source_segment_indices"] != anchor_indices:
                raise ValueError(
                    f"Test source_segment_indices mismatch in {quadrant}: "
                    f"{anchor['run_id']} ({anchor['variant']}) vs {other['run_id']} ({other['variant']})"
                )
            other_triplets = other["_prediction_triplets"]
            if len(anchor_triplets) != len(other_triplets) or any(
                a[0] != b[0]
                or abs(a[1] - b[1]) > TIME_TOLERANCE
                or abs(a[2] - b[2]) > TIME_TOLERANCE
                for a, b in zip(anchor_triplets, other_triplets)
            ):
                raise ValueError(
                    f"Prediction CSV timestamps/targets differ in {quadrant}: "
                    f"{anchor['run_id']} vs {other['run_id']}"
                )
            other_zones = (other["near_samples"], other["mid_samples"], other["far_samples"])
            if other_zones != anchor_zones:
                raise ValueError(
                    f"Range-zone sample counts differ in {quadrant}: {anchor_zones} vs {other_zones}"
                )
        quadrant_identities[quadrant] = {
            "quadrant": quadrant,
            "slot_count": len(rows),
            "test_samples": anchor["test_samples"],
            "near_samples": anchor["near_samples"],
            "mid_samples": anchor["mid_samples"],
            "far_samples": anchor["far_samples"],
            "first_source_segment_idx": anchor_indices[0],
            "last_source_segment_idx": anchor_indices[-1],
            "test_indices_sha256": anchor["test_indices_sha256"],
        }

    by_q_stride: dict[tuple[str, int], list[dict[str, object]]] = defaultdict(list)
    for row in verified_slots:
        by_q_stride[(str(row["quadrant"]), int(row["stride"]))].append(row)

    budget_audit: list[dict[str, object]] = []
    steps_schedule: list[dict[str, object]] = []
    for (quadrant, stride), rows in sorted(by_q_stride.items()):
        expected_windows = subsampled_endpoint_count(base_windows[quadrant], stride)
        neural_rows = [r for r in rows if r["family"] == "neural"]
        periodic_grnn_rows = [r for r in rows if r["variant"] == "GRNN_periodic_blocked"]
        legacy_grnn_rows = [r for r in rows if r["variant"] == "GRNN_legacy"]

        for nrow in neural_rows:
            if nrow["train_or_ref_windows"] != expected_windows:
                raise ValueError(
                    f"Neural window count mismatch at {quadrant} stride={stride}: "
                    f"{nrow['run_id']} has {nrow['train_or_ref_windows']}, expected {expected_windows}"
                )
        if len(neural_rows) >= 2:
            anchor_neural = next((r for r in neural_rows if r["_train_indices"] is not None), None)
            if anchor_neural is not None:
                for other_n in neural_rows:
                    if other_n["_train_indices"] is not None and other_n["_train_indices"] != anchor_neural["_train_indices"]:
                        raise ValueError(
                            f"Neural train_indices differ across models at {quadrant} stride={stride}: "
                            f"{anchor_neural['run_id']} vs {other_n['run_id']}"
                        )
                    if other_n["_val_indices"] is not None and anchor_neural["_val_indices"] is not None:
                        if other_n["_val_indices"] != anchor_neural["_val_indices"]:
                            raise ValueError(
                                f"Neural val_indices differ across models at {quadrant} stride={stride}: "
                                f"{anchor_neural['run_id']} vs {other_n['run_id']}"
                            )

        for grow in periodic_grnn_rows:
            if grow["train_or_ref_windows"] != expected_windows:
                raise ValueError(
                    f"Periodic-blocked GRNN window count mismatch at {quadrant} stride={stride}: "
                    f"{grow['run_id']} has {grow['train_or_ref_windows']}, expected {expected_windows}"
                )
            for nrow in neural_rows:
                if grow["train_or_ref_windows"] != nrow["train_or_ref_windows"]:
                    raise ValueError(
                        f"GRNN reference windows ({grow['train_or_ref_windows']}) != neural train windows "
                        f"({nrow['train_or_ref_windows']}) at {quadrant} stride={stride}"
                    )
                if grow["_train_indices"] is not None and nrow["_train_indices"] is not None:
                    if grow["_train_indices"] != nrow["_train_indices"]:
                        raise ValueError(
                            f"GRNN train_indices differ from neural train_indices at {quadrant} stride={stride}: "
                            f"{grow['run_id']} vs {nrow['run_id']}"
                        )
                if grow["_val_indices"] is not None and nrow["_val_indices"] is not None:
                    if grow["_val_indices"] != nrow["_val_indices"]:
                        raise ValueError(
                            f"GRNN val_indices differ from neural val_indices at {quadrant} stride={stride}: "
                            f"{grow['run_id']} vs {nrow['run_id']}"
                        )

        steps_64 = effective_steps_per_epoch(expected_windows, MAIN_NEURAL_BATCH_SIZE)
        steps_16 = effective_steps_per_epoch(expected_windows, SENSITIVITY_NEURAL_BATCH_SIZE)
        budget_audit.append(
            {
                "quadrant": quadrant,
                "stride": stride,
                "nominal_ratio": STRIDE_RATIO_LABELS[stride],
                "expected_same_budget_windows": expected_windows,
                "steps_per_epoch_bs64": steps_64,
                "steps_per_epoch_bs16": steps_16,
                "neural_slot_count": len(neural_rows),
                "neural_bs64_slot_count": sum(1 for r in neural_rows if r["batch_size"] == MAIN_NEURAL_BATCH_SIZE),
                "neural_bs16_slot_count": sum(
                    1 for r in neural_rows if r["batch_size"] == SENSITIVITY_NEURAL_BATCH_SIZE
                ),
                "neural_windows": neural_rows[0]["train_or_ref_windows"] if neural_rows else None,
                "periodic_grnn_windows": (
                    periodic_grnn_rows[0]["train_or_ref_windows"] if periodic_grnn_rows else None
                ),
                "legacy_grnn_windows": legacy_grnn_rows[0]["train_or_ref_windows"] if legacy_grnn_rows else None,
                "parity_verified": bool(periodic_grnn_rows and neural_rows),
            }
        )
        steps_schedule.append(
            {
                "quadrant": quadrant,
                "stride": stride,
                "nominal_ratio": STRIDE_RATIO_LABELS[stride],
                "train_windows": expected_windows,
                "steps_per_epoch_bs64": steps_64,
                "steps_per_epoch_bs16": steps_16,
                "total_steps_100ep_bs64": steps_64 * CANONICAL_EPOCHS,
                "total_steps_100ep_bs16": steps_16 * CANONICAL_EPOCHS,
                "drop_last_singleton_bs64": expected_windows > 64 and expected_windows % 64 == 1,
                "drop_last_singleton_bs16": expected_windows > 16 and expected_windows % 16 == 1,
            }
        )

    return quadrant_identities, budget_audit, steps_schedule


def describe_km(values_km: list[float]) -> dict[str, object]:
    if not values_km:
        raise ValueError("Cannot describe empty metric sequence")
    n = len(values_km)
    values_m = [v * 1000.0 for v in values_km]
    mean_km = math.fsum(values_km) / n
    mean_m = math.fsum(values_m) / n
    sd_km = statistics.stdev(values_km) if n > 1 else None
    sd_m = statistics.stdev(values_m) if n > 1 else None
    return {
        "n": n,
        "mean_m": mean_m,
        "sd_m": sd_m,
        "mean_km": mean_km,
        "sd_km": sd_km,
        "values_km": list(values_km),
        "values_m": values_m,
    }


def describe_ratio(values: list[float]) -> dict[str, object]:
    if not values:
        raise ValueError("Cannot describe empty ratio sequence")
    n = len(values)
    values_pct = [v * 100.0 for v in values]
    mean_val = math.fsum(values) / n
    mean_pct = math.fsum(values_pct) / n
    sd_val = statistics.stdev(values) if n > 1 else None
    sd_pct = statistics.stdev(values_pct) if n > 1 else None
    return {
        "n": n,
        "mean": mean_val,
        "sd": sd_val,
        "mean_pct": mean_pct,
        "sd_pct": sd_pct,
        "values": list(values),
        "values_pct": values_pct,
    }


def _difference_stats(
    lhs_by_seed: dict[int, float] | None,
    rhs_by_seed: dict[int, float] | None,
    lhs_stat: dict[str, object],
    rhs_stat: dict[str, object],
) -> dict[str, object]:
    if lhs_by_seed and rhs_by_seed and set(lhs_by_seed) == set(rhs_by_seed):
        seeds = sorted(lhs_by_seed)
        diffs_km = [lhs_by_seed[s] - rhs_by_seed[s] for s in seeds]
        out = describe_km(diffs_km)
        out["paired_seeds"] = seeds
        return out
    diff_km = float(lhs_stat["mean_km"]) - float(rhs_stat["mean_km"])
    return {
        "n": min(int(lhs_stat["n"]), int(rhs_stat["n"])),
        "mean_m": diff_km * 1000.0,
        "sd_m": None,
        "mean_km": diff_km,
        "sd_km": None,
        "paired_seeds": None,
    }


def _ols_log2_slope_km(stride_to_km: dict[int, float]) -> float | None:
    if len(stride_to_km) < 2 or 1 not in stride_to_km:
        return None
    strides = sorted(stride_to_km)
    xs = [STRIDE_LOG2[s] for s in strides]
    ys = [stride_to_km[s] for s in strides]
    x_mean = math.fsum(xs) / len(xs)
    y_mean = math.fsum(ys) / len(ys)
    denom = math.fsum((x - x_mean) ** 2 for x in xs)
    if denom <= 0.0:
        return None
    numer = math.fsum((x - x_mean) * (y - y_mean) for x, y in zip(xs, ys))
    return numer / denom


def _compute_degradation_slope(
    cells_by_stride: dict[int, dict[str, object]],
    metric_key: str,
) -> dict[str, object] | None:
    if len(cells_by_stride) < 2 or 1 not in cells_by_stride:
        return None
    strides = sorted(cells_by_stride)
    seed_maps = [cells_by_stride[s]["_seed_metrics_km"].get(metric_key, {}) for s in strides]
    seed_sets = [set(m) for m in seed_maps]
    if seed_sets[0] and all(st == seed_sets[0] for st in seed_sets[1:]):
        seeds = sorted(seed_sets[0])
        slopes_km: list[float] = []
        for sd in seeds:
            slp = _ols_log2_slope_km({st: cells_by_stride[st]["_seed_metrics_km"][metric_key][sd] for st in strides})
            assert slp is not None
            slopes_km.append(slp)
        out = describe_km(slopes_km)
        out["strides"] = strides
        out["paired_seeds"] = seeds
        return out
    mean_map = {st: float(cells_by_stride[st]["metrics"][metric_key]["mean_km"]) for st in strides}
    slope_km = _ols_log2_slope_km(mean_map)
    if slope_km is None:
        return None
    return {
        "n": min(int(cells_by_stride[st]["n"]) for st in strides),
        "mean_m": slope_km * 1000.0,
        "sd_m": None,
        "mean_km": slope_km,
        "sd_km": None,
        "strides": strides,
        "paired_seeds": None,
    }


def build_scope_cells(
    verified_slots: list[dict[str, object]],
) -> tuple[
    dict[tuple[str, str, int, int | None], dict[str, object]],
    list[dict[str, object]],
    list[dict[str, object]],
]:
    grouped: dict[tuple[str, str, int, int | None], list[dict[str, object]]] = defaultdict(list)
    for row in verified_slots:
        quadrant = str(row["quadrant"])
        if quadrant in SCM_QUADRANTS and row["method"] != "SCM":
            continue
        bs = int(row["batch_size"]) if row["batch_size"] is not None else None
        grouped[(quadrant, str(row["variant"]), int(row["stride"]), bs)].append(row)

    scope_map: dict[tuple[str, str, int, int | None], dict[str, object]] = {}
    quadrant_rows: list[dict[str, object]] = []

    def _cell_sort_key(item: tuple[tuple[str, str, int, int | None], list[dict[str, object]]]) -> tuple[object, ...]:
        q, var, st, bs = item[0]
        return (q, var, st, 0 if bs is None else bs)

    for (quadrant, variant, stride, batch_size), rows in sorted(grouped.items(), key=_cell_sort_key):
        rows_sorted = sorted(rows, key=lambda r: int(r["seed"]))
        seeds = [int(r["seed"]) for r in rows_sorted]
        if len(seeds) != len(set(seeds)):
            raise ValueError(f"Duplicate seed in ({quadrant}, {variant}, stride={stride}, batch_size={batch_size})")
        metrics_bundle: dict[str, dict[str, object]] = {}
        seed_metric_map: dict[str, dict[int, float]] = {}
        for mkey, raw_field in SLOT_KM_FIELD_BY_KEY.items():
            seq = [float(r[raw_field]) for r in rows_sorted]
            metrics_bundle[mkey] = describe_km(seq)
            seed_metric_map[mkey] = {int(r["seed"]): float(r[raw_field]) for r in rows_sorted}
        ratio_bundle: dict[str, dict[str, object]] = {}
        seed_ratio_map: dict[str, dict[int, float]] = {}
        for rkey in RATIO_METRIC_KEYS:
            rseq = [float(r[rkey]) for r in rows_sorted]
            ratio_bundle[rkey] = describe_ratio(rseq)
            seed_ratio_map[rkey] = {int(r["seed"]): float(r[rkey]) for r in rows_sorted}

        first = rows_sorted[0]
        cell = {
            "scope": quadrant,
            "quadrant": quadrant,
            "method": first["method"],
            "network": first["network"],
            "model": first["model"],
            "variant": variant,
            "family": first["family"],
            "group": first["group"],
            "topic": first["topic"],
            "part": first["part"],
            "grnn_mode": first["grnn_mode"],
            "same_budget_as_neural": first["same_budget_as_neural"],
            "stride": stride,
            "nominal_ratio": STRIDE_RATIO_LABELS[stride],
            "batch_size": batch_size,
            "train_or_ref_windows": first["train_or_ref_windows"],
            "expected_same_budget_windows": first["expected_same_budget_windows"],
            "n": len(rows_sorted),
            "seeds": seeds,
            "run_ids": [str(r["run_id"]) for r in rows_sorted],
            "metrics": metrics_bundle,
            "ratios": ratio_bundle,
            "_seed_metrics_km": seed_metric_map,
            "_seed_ratios": seed_ratio_map,
        }
        scope_map[(quadrant, variant, stride, batch_size)] = cell
        quadrant_rows.append(cell)

    combos = sorted(
        {(str(c["variant"]), int(c["stride"]), c["batch_size"]) for c in quadrant_rows},
        key=lambda t: (t[0], t[1], 0 if t[2] is None else int(t[2])),
    )
    equal_weight_rows: list[dict[str, object]] = []
    for scope_name, target_quadrants in (("SCM_Q1_Q4", SCM_QUADRANTS), ("Q1_Q5", QUADRANTS)):
        for variant, stride, batch_size in combos:
            sub_cells = [scope_map.get((q, variant, stride, batch_size)) for q in target_quadrants]
            if any(c is None for c in sub_cells):
                continue
            valid_cells = [c for c in sub_cells if c is not None]
            seed_sets = [set(c["seeds"]) for c in valid_cells]
            paired = bool(seed_sets[0]) and all(s == seed_sets[0] for s in seed_sets[1:])
            metrics_bundle = {}
            seed_metric_map = {}
            ratio_bundle = {}
            seed_ratio_map = {}
            if paired:
                seeds = sorted(seed_sets[0])
                for mkey in METRIC_KEYS:
                    per_seed_km = [
                        math.fsum(c["_seed_metrics_km"][mkey][s] for c in valid_cells) / len(valid_cells)
                        for s in seeds
                    ]
                    metrics_bundle[mkey] = describe_km(per_seed_km)
                    seed_metric_map[mkey] = dict(zip(seeds, per_seed_km))
                for rkey in RATIO_METRIC_KEYS:
                    per_seed_ratio = [
                        math.fsum(c["_seed_ratios"][rkey][s] for c in valid_cells) / len(valid_cells)
                        for s in seeds
                    ]
                    ratio_bundle[rkey] = describe_ratio(per_seed_ratio)
                    seed_ratio_map[rkey] = dict(zip(seeds, per_seed_ratio))
                n_val = len(seeds)
                pairing_mode = "paired_by_seed_equal_quadrant_weight"
            else:
                seeds = sorted(set().union(*seed_sets))
                for mkey in METRIC_KEYS:
                    mean_km = math.fsum(float(c["metrics"][mkey]["mean_km"]) for c in valid_cells) / len(valid_cells)
                    metrics_bundle[mkey] = {
                        "n": len(valid_cells),
                        "mean_m": mean_km * 1000.0,
                        "sd_m": None,
                        "mean_km": mean_km,
                        "sd_km": None,
                    }
                    seed_metric_map[mkey] = {}
                for rkey in RATIO_METRIC_KEYS:
                    mean_r = math.fsum(float(c["ratios"][rkey]["mean"]) for c in valid_cells) / len(valid_cells)
                    ratio_bundle[rkey] = {
                        "n": len(valid_cells),
                        "mean": mean_r,
                        "sd": None,
                        "mean_pct": mean_r * 100.0,
                        "sd_pct": None,
                    }
                    seed_ratio_map[rkey] = {}
                n_val = min(int(c["n"]) for c in valid_cells)
                pairing_mode = "unpaired_quadrant_means"

            first = valid_cells[0]
            run_ids = sorted({rid for c in valid_cells for rid in c["run_ids"]})
            eq_cell = {
                "scope": scope_name,
                "quadrants": list(target_quadrants),
                "method": "SCM" if scope_name == "SCM_Q1_Q4" else "SCM+RBD",
                "network": first["network"],
                "variant": variant,
                "family": first["family"],
                "group": first["group"],
                "topic": first["topic"],
                "part": first["part"],
                "grnn_mode": first["grnn_mode"],
                "same_budget_as_neural": first["same_budget_as_neural"],
                "stride": stride,
                "nominal_ratio": STRIDE_RATIO_LABELS[stride],
                "batch_size": batch_size,
                "train_or_ref_windows": None,
                "expected_same_budget_windows": None,
                "n": n_val,
                "seeds": seeds,
                "pairing_mode": pairing_mode,
                "run_ids": run_ids,
                "metrics": metrics_bundle,
                "ratios": ratio_bundle,
                "_seed_metrics_km": seed_metric_map,
                "_seed_ratios": seed_ratio_map,
            }
            scope_map[(scope_name, variant, stride, batch_size)] = eq_cell
            equal_weight_rows.append(eq_cell)

    return scope_map, quadrant_rows, equal_weight_rows


def _curve_code(variant: str, batch_size: int | None) -> str:
    if variant == "complex_BridgeProtoNet":
        return "BProto_Full_bs16" if batch_size == 16 else "BProto_Full_bs64"
    if variant == "wo_bc_backbone":
        return "Bridge_A_bs16" if batch_size == 16 else "Bridge_A_bs64"
    if batch_size == 16:
        return f"{variant}_bs16"
    return variant


def build_main_matrix(
    scope_map: dict[tuple[str, str, int, int | None], dict[str, object]],
) -> dict[str, object]:
    available_curves: list[tuple[str, int | None, str, str]] = []
    seen_curves: set[tuple[str, int | None]] = set()

    for var, bs, label in MAIN_MATRIX_CURVE_SPECS:
        matching_cells = [c for (_, v, _, b), c in scope_map.items() if v == var and b == bs]
        if matching_cells:
            fam = str(matching_cells[0]["family"])
            available_curves.append((var, bs, label, fam))
            seen_curves.add((var, bs))

    for (_, variant, _, batch_size), cell in sorted(
        scope_map.items(),
        key=lambda item: (item[0][1], 0 if item[0][3] is None else int(item[0][3])),
    ):
        if variant in ABLATION_ONLY_VARIANTS:
            continue
        if (variant, batch_size) in seen_curves:
            continue
        fam = str(cell["family"])
        available_curves.append((variant, batch_size, display_variant(variant, batch_size), fam))
        seen_curves.add((variant, batch_size))

    detail_rows: list[dict[str, object]] = []
    degradation_rows: list[dict[str, object]] = []

    for scope in ALL_SCOPES:
        for variant, bs_key, curve_label, fam in available_curves:
            cells_by_stride = {
                st: scope_map[(scope, variant, st, bs_key)]
                for st in VALID_STRIDES
                if (scope, variant, st, bs_key) in scope_map
            }
            if not cells_by_stride:
                continue

            base_100 = cells_by_stride.get(1)
            for stride in VALID_STRIDES:
                cell = cells_by_stride.get(stride)
                if cell is None:
                    continue
                delta_mae_vs_100 = None
                delta_rmse_vs_100 = None
                if base_100 is not None:
                    delta_mae_vs_100 = _difference_stats(
                        cell["_seed_metrics_km"].get("mae"),
                        base_100["_seed_metrics_km"].get("mae"),
                        cell["metrics"]["mae"],
                        base_100["metrics"]["mae"],
                    )
                    delta_rmse_vs_100 = _difference_stats(
                        cell["_seed_metrics_km"].get("rmse"),
                        base_100["_seed_metrics_km"].get("rmse"),
                        cell["metrics"]["rmse"],
                        base_100["metrics"]["rmse"],
                    )

                def _delta_vs_ref(ref_variant: str, ref_bs: int = MAIN_NEURAL_BATCH_SIZE) -> dict[str, object] | None:
                    ref_cell = scope_map.get((scope, ref_variant, stride, ref_bs))
                    if ref_cell is None:
                        return None
                    return _difference_stats(
                        cell["_seed_metrics_km"].get("mae"),
                        ref_cell["_seed_metrics_km"].get("mae"),
                        cell["metrics"]["mae"],
                        ref_cell["metrics"]["mae"],
                    )

                detail_rows.append(
                    {
                        "scope": scope,
                        "method": cell["method"],
                        "network": cell["network"],
                        "variant": variant,
                        "curve_id": _curve_code(variant, bs_key),
                        "display_label": curve_label,
                        "family": fam,
                        "grnn_mode": cell["grnn_mode"],
                        "same_budget_as_neural": cell["same_budget_as_neural"],
                        "batch_size": cell["batch_size"],
                        "stride": stride,
                        "nominal_ratio": STRIDE_RATIO_LABELS[stride],
                        "train_or_ref_windows": cell["train_or_ref_windows"],
                        "n": cell["n"],
                        "seeds": cell["seeds"],
                        "run_ids": cell["run_ids"],
                        "metrics": cell["metrics"],
                        "ratios": cell["ratios"],
                        "delta_mae_vs_100pct": delta_mae_vs_100,
                        "delta_rmse_vs_100pct": delta_rmse_vs_100,
                        "delta_mae_vs_freq_resnet": _delta_vs_ref("complex_FreqResNet", MAIN_NEURAL_BATCH_SIZE),
                        "delta_mae_vs_conformer_ld": _delta_vs_ref("complex_FreqConformer_LD", MAIN_NEURAL_BATCH_SIZE),
                        "delta_mae_vs_proto_kernel": _delta_vs_ref("audio_ProtoKernelNet", MAIN_NEURAL_BATCH_SIZE),
                        "delta_mae_vs_bridge_a": _delta_vs_ref("wo_bc_backbone", MAIN_NEURAL_BATCH_SIZE),
                        "delta_mae_vs_bridge_a_same_bs": _delta_vs_ref(
                            "wo_bc_backbone", bs_key if isinstance(bs_key, int) else MAIN_NEURAL_BATCH_SIZE
                        ),
                        "delta_mae_vs_cproto_full": _delta_vs_ref("complex_ConformerProtoNet", MAIN_NEURAL_BATCH_SIZE),
                    }
                )

            sample_cell = next(iter(cells_by_stride.values()))
            deg_50_mae = None
            deg_25_mae = None
            deg_12p5_mae = None
            deg_25_rmse = None
            deg_12p5_rmse = None
            ratio_12p5_over_100 = None
            if base_100 is not None:
                if 2 in cells_by_stride:
                    deg_50_mae = _difference_stats(
                        cells_by_stride[2]["_seed_metrics_km"].get("mae"),
                        base_100["_seed_metrics_km"].get("mae"),
                        cells_by_stride[2]["metrics"]["mae"],
                        base_100["metrics"]["mae"],
                    )
                if 4 in cells_by_stride:
                    deg_25_mae = _difference_stats(
                        cells_by_stride[4]["_seed_metrics_km"].get("mae"),
                        base_100["_seed_metrics_km"].get("mae"),
                        cells_by_stride[4]["metrics"]["mae"],
                        base_100["metrics"]["mae"],
                    )
                    deg_25_rmse = _difference_stats(
                        cells_by_stride[4]["_seed_metrics_km"].get("rmse"),
                        base_100["_seed_metrics_km"].get("rmse"),
                        cells_by_stride[4]["metrics"]["rmse"],
                        base_100["metrics"]["rmse"],
                    )
                if 8 in cells_by_stride:
                    deg_12p5_mae = _difference_stats(
                        cells_by_stride[8]["_seed_metrics_km"].get("mae"),
                        base_100["_seed_metrics_km"].get("mae"),
                        cells_by_stride[8]["metrics"]["mae"],
                        base_100["metrics"]["mae"],
                    )
                    deg_12p5_rmse = _difference_stats(
                        cells_by_stride[8]["_seed_metrics_km"].get("rmse"),
                        base_100["_seed_metrics_km"].get("rmse"),
                        cells_by_stride[8]["metrics"]["rmse"],
                        base_100["metrics"]["rmse"],
                    )
                    m100 = float(base_100["metrics"]["mae"]["mean_km"])
                    if m100 > 0.0:
                        ratio_12p5_over_100 = float(cells_by_stride[8]["metrics"]["mae"]["mean_km"]) / m100

            slope_mae = _compute_degradation_slope(cells_by_stride, "mae")
            slope_rmse = _compute_degradation_slope(cells_by_stride, "rmse")

            degradation_rows.append(
                {
                    "scope": scope,
                    "method": sample_cell["method"],
                    "network": sample_cell["network"],
                    "variant": variant,
                    "curve_id": _curve_code(variant, bs_key),
                    "display_label": curve_label,
                    "family": fam,
                    "batch_size": sample_cell["batch_size"],
                    "available_strides": sorted(cells_by_stride),
                    "mae_100pct": cells_by_stride[1]["metrics"]["mae"] if 1 in cells_by_stride else None,
                    "mae_50pct": cells_by_stride[2]["metrics"]["mae"] if 2 in cells_by_stride else None,
                    "mae_25pct": cells_by_stride[4]["metrics"]["mae"] if 4 in cells_by_stride else None,
                    "mae_12p5pct": cells_by_stride[8]["metrics"]["mae"] if 8 in cells_by_stride else None,
                    "delta_mae_50_vs_100": deg_50_mae,
                    "delta_mae_25_vs_100": deg_25_mae,
                    "delta_mae_12p5_vs_100": deg_12p5_mae,
                    "delta_rmse_25_vs_100": deg_25_rmse,
                    "delta_rmse_12p5_vs_100": deg_12p5_rmse,
                    "mae_degradation_slope_per_halving": slope_mae,
                    "rmse_degradation_slope_per_halving": slope_rmse,
                    "mae_ratio_12p5_over_100": ratio_12p5_over_100,
                }
            )

    leaderboard_rows: list[dict[str, object]] = []
    for scope in ALL_SCOPES:
        for stride in VALID_STRIDES:
            candidates = [r for r in detail_rows if r["scope"] == scope and r["stride"] == stride]
            if not candidates:
                continue
            candidates_sorted = sorted(candidates, key=lambda r: float(r["metrics"]["mae"]["mean_m"]))
            best = candidates_sorted[0]
            runner_up = candidates_sorted[1] if len(candidates_sorted) > 1 else None

            bs64_candidates = [
                r for r in candidates_sorted if r["batch_size"] == MAIN_NEURAL_BATCH_SIZE or r["family"] != "neural"
            ]
            best_bs64 = bs64_candidates[0] if bs64_candidates else None

            bproto_64 = next((r for r in candidates if r["curve_id"] == "BProto_Full_bs64"), None)
            bproto_16 = next((r for r in candidates if r["curve_id"] == "BProto_Full_bs16"), None)
            bridge_64 = next((r for r in candidates if r["curve_id"] == "Bridge_A_bs64"), None)
            bridge_16 = next((r for r in candidates if r["curve_id"] == "Bridge_A_bs16"), None)

            leaderboard_rows.append(
                {
                    "scope": scope,
                    "stride": stride,
                    "nominal_ratio": STRIDE_RATIO_LABELS[stride],
                    "overall_champion_curve": best["curve_id"],
                    "overall_champion_label": best["display_label"],
                    "overall_champion_mae": best["metrics"]["mae"],
                    "runner_up_curve": runner_up["curve_id"] if runner_up else None,
                    "runner_up_label": runner_up["display_label"] if runner_up else None,
                    "runner_up_mae": runner_up["metrics"]["mae"] if runner_up else None,
                    "champion_margin_m": (
                        float(runner_up["metrics"]["mae"]["mean_m"]) - float(best["metrics"]["mae"]["mean_m"])
                        if runner_up
                        else None
                    ),
                    "bs64_champion_curve": best_bs64["curve_id"] if best_bs64 else None,
                    "bs64_champion_mae": best_bs64["metrics"]["mae"] if best_bs64 else None,
                    "bproto_bs64_mae": bproto_64["metrics"]["mae"] if bproto_64 else None,
                    "bproto_bs16_mae": bproto_16["metrics"]["mae"] if bproto_16 else None,
                    "bridge_a_bs64_mae": bridge_64["metrics"]["mae"] if bridge_64 else None,
                    "bridge_a_bs16_mae": bridge_16["metrics"]["mae"] if bridge_16 else None,
                }
            )

    return {
        "definition": (
            "Cross-topic main model matrix comparing Topic 06 BProto_Full_bs64 and BProto_Full_bs16 against "
            "Bridge A (bs=64 / bs=16), ConformerProtoNet (bs=64 / bs=16), Topic 04 audio models, and Topic 03 "
            "baselines across 100%, 50%, 25%, 12.5%; pure Leave-One-Out ablation variants are excluded."
        ),
        "degradation_slope_definition": (
            "OLS slope of metric vs log2(stride) over available strides in {1,2,4,8} "
            "(units: m per 2x window halving), computed per seed and summarized as mean ± sample_sd (ddof=1)."
        ),
        "rows": detail_rows,
        "degradation_summary": degradation_rows,
        "single_subject_leaderboard": leaderboard_rows,
    }


def build_bridge_a_table(
    scope_map: dict[tuple[str, str, int, int | None], dict[str, object]],
) -> dict[str, object]:
    """Build Bridge A vs BProto_Full, CProto_Full, ProtoKernel, and ConformerLD comparison table."""
    rows: list[dict[str, object]] = []
    regimes = (
        (MAIN_NEURAL_BATCH_SIZE, 1),
        (MAIN_NEURAL_BATCH_SIZE, 2),
        (MAIN_NEURAL_BATCH_SIZE, 4),
        (MAIN_NEURAL_BATCH_SIZE, 8),
        (SENSITIVITY_NEURAL_BATCH_SIZE, 1),
        (SENSITIVITY_NEURAL_BATCH_SIZE, 2),
        (SENSITIVITY_NEURAL_BATCH_SIZE, 4),
        (SENSITIVITY_NEURAL_BATCH_SIZE, 8),
    )
    for scope in ALL_SCOPES:
        for bs, stride in regimes:
            cell_bridge = scope_map.get((scope, "wo_bc_backbone", stride, bs))
            cell_bproto = scope_map.get((scope, "complex_BridgeProtoNet", stride, bs))
            if cell_bridge is None and cell_bproto is None:
                continue
            cell_proto = scope_map.get((scope, "audio_ProtoKernelNet", stride, bs))
            cell_cproto = scope_map.get((scope, "complex_ConformerProtoNet", stride, bs))
            cell_conf_ld = scope_map.get((scope, "complex_FreqConformer_LD", stride, bs))
            cell_bridge_64 = scope_map.get((scope, "wo_bc_backbone", stride, MAIN_NEURAL_BATCH_SIZE))
            cell_bproto_64 = scope_map.get((scope, "complex_BridgeProtoNet", stride, MAIN_NEURAL_BATCH_SIZE))

            delta_bproto_minus_bridge = (
                _difference_stats(
                    cell_bproto["_seed_metrics_km"].get("mae"),
                    cell_bridge["_seed_metrics_km"].get("mae"),
                    cell_bproto["metrics"]["mae"],
                    cell_bridge["metrics"]["mae"],
                )
                if cell_bproto is not None and cell_bridge is not None
                else None
            )
            delta_bproto_minus_bridge_64 = (
                _difference_stats(
                    cell_bproto["_seed_metrics_km"].get("mae"),
                    cell_bridge_64["_seed_metrics_km"].get("mae"),
                    cell_bproto["metrics"]["mae"],
                    cell_bridge_64["metrics"]["mae"],
                )
                if cell_bproto is not None and cell_bridge_64 is not None
                else None
            )
            delta_bridge_minus_proto = (
                _difference_stats(
                    cell_bridge["_seed_metrics_km"].get("mae"),
                    cell_proto["_seed_metrics_km"].get("mae"),
                    cell_bridge["metrics"]["mae"],
                    cell_proto["metrics"]["mae"],
                )
                if cell_bridge is not None and cell_proto is not None
                else None
            )
            delta_cproto_minus_bridge = (
                _difference_stats(
                    cell_cproto["_seed_metrics_km"].get("mae"),
                    cell_bridge["_seed_metrics_km"].get("mae"),
                    cell_cproto["metrics"]["mae"],
                    cell_bridge["metrics"]["mae"],
                )
                if cell_cproto is not None and cell_bridge is not None
                else None
            )
            delta_bridge_minus_conf_ld = (
                _difference_stats(
                    cell_bridge["_seed_metrics_km"].get("mae"),
                    cell_conf_ld["_seed_metrics_km"].get("mae"),
                    cell_bridge["metrics"]["mae"],
                    cell_conf_ld["metrics"]["mae"],
                )
                if cell_bridge is not None and cell_conf_ld is not None
                else None
            )
            delta_bridge_bs16_minus_bs64 = (
                _difference_stats(
                    cell_bridge["_seed_metrics_km"].get("mae"),
                    cell_bridge_64["_seed_metrics_km"].get("mae"),
                    cell_bridge["metrics"]["mae"],
                    cell_bridge_64["metrics"]["mae"],
                )
                if bs == SENSITIVITY_NEURAL_BATCH_SIZE and cell_bridge is not None and cell_bridge_64 is not None
                else None
            )
            delta_bproto_bs16_minus_bs64 = (
                _difference_stats(
                    cell_bproto["_seed_metrics_km"].get("mae"),
                    cell_bproto_64["_seed_metrics_km"].get("mae"),
                    cell_bproto["metrics"]["mae"],
                    cell_bproto_64["metrics"]["mae"],
                )
                if bs == SENSITIVITY_NEURAL_BATCH_SIZE and cell_bproto is not None and cell_bproto_64 is not None
                else None
            )

            ref_cell = cell_bridge if cell_bridge is not None else cell_bproto
            assert ref_cell is not None
            win = ref_cell["train_or_ref_windows"]
            steps = effective_steps_per_epoch(int(win), bs) if isinstance(win, int) else None

            rows.append(
                {
                    "scope": scope,
                    "method": ref_cell["method"],
                    "variant": "wo_bc_backbone" if cell_bridge is not None else "complex_BridgeProtoNet",
                    "display_label": "Bridge_A vs BProto_Full",
                    "batch_size": bs,
                    "stride": stride,
                    "nominal_ratio": STRIDE_RATIO_LABELS[stride],
                    "train_windows": win,
                    "steps_per_epoch": steps,
                    "n": ref_cell["n"],
                    "seeds": ref_cell["seeds"],
                    "run_ids": ref_cell["run_ids"],
                    "metrics_bridge_a": cell_bridge["metrics"] if cell_bridge is not None else None,
                    "ratios_bridge_a": cell_bridge["ratios"] if cell_bridge is not None else None,
                    "metrics_bproto_full": cell_bproto["metrics"] if cell_bproto is not None else None,
                    "ratios_bproto_full": cell_bproto["ratios"] if cell_bproto is not None else None,
                    "metrics_proto_kernel": cell_proto["metrics"] if cell_proto is not None else None,
                    "metrics_cproto_full": cell_cproto["metrics"] if cell_cproto is not None else None,
                    "metrics_conformer_ld": cell_conf_ld["metrics"] if cell_conf_ld is not None else None,
                    "delta_mae_bproto_minus_bridge": delta_bproto_minus_bridge,
                    "delta_mae_bproto_minus_bridge_bs64": delta_bproto_minus_bridge_64,
                    "delta_mae_bridge_minus_proto": delta_bridge_minus_proto,
                    "delta_mae_cproto_minus_bridge": delta_cproto_minus_bridge,
                    "delta_mae_bridge_minus_conformer_ld": delta_bridge_minus_conf_ld,
                    "delta_mae_bridge_bs16_minus_bs64": delta_bridge_bs16_minus_bs64,
                    "delta_mae_bproto_bs16_minus_bs64": delta_bproto_bs16_minus_bs64,
                }
            )

    return {
        "present": bool(rows),
        "definition": (
            "Bridge A reference curve (audio_ProtoKernelNet with proto_bc_backbone=false) vs "
            "Topic 06 complex_BridgeProtoNet (Full), complex_ConformerProtoNet (Full), audio_ProtoKernelNet (Full), "
            "and complex_FreqConformer_LD across batch_size=64 and batch_size=16."
        ),
        "rows": rows,
    }


def _build_loo_ablation_table(
    scope_map: dict[tuple[str, str, int, int | None], dict[str, object]],
    *,
    full_variant: str,
    specs: tuple[tuple[str, str], ...],
    ablation_only_set: set[str],
    stride_anchor_set: set[str] | None = None,
    definition: str,
) -> dict[str, object]:
    has_loo = any(
        variant in ablation_only_set and bs == MAIN_NEURAL_BATCH_SIZE
        for (_, variant, _, bs) in scope_map
    )
    rows: list[dict[str, object]] = []
    if has_loo:
        anchor_variants = stride_anchor_set if stride_anchor_set is not None else ablation_only_set
        target_strides = sorted(
            {
                stride
                for (_, variant, stride, bs) in scope_map
                if variant in anchor_variants and bs == MAIN_NEURAL_BATCH_SIZE
            }
        )
        if not target_strides:
            target_strides = sorted(
                {
                    stride
                    for (_, variant, stride, bs) in scope_map
                    if variant in ablation_only_set and stride in {1, 8} and bs == MAIN_NEURAL_BATCH_SIZE
                }
            )
        for scope in ALL_SCOPES:
            full_100 = scope_map.get((scope, full_variant, 1, MAIN_NEURAL_BATCH_SIZE))
            full_12p5 = scope_map.get((scope, full_variant, 8, MAIN_NEURAL_BATCH_SIZE))
            for stride in target_strides:
                full_at_stride = scope_map.get((scope, full_variant, stride, MAIN_NEURAL_BATCH_SIZE))
                bridge_at_stride = scope_map.get((scope, "wo_bc_backbone", stride, MAIN_NEURAL_BATCH_SIZE))
                for variant, label in specs:
                    cell = scope_map.get((scope, variant, stride, MAIN_NEURAL_BATCH_SIZE))
                    if cell is None:
                        continue
                    delta_mae = None
                    delta_rmse = None
                    delta_debiased = None
                    delta_abs_bias = None
                    delta_p95 = None
                    delta_vs_bridge_a = None
                    if full_at_stride is not None:
                        delta_mae = _difference_stats(
                            cell["_seed_metrics_km"].get("mae"),
                            full_at_stride["_seed_metrics_km"].get("mae"),
                            cell["metrics"]["mae"],
                            full_at_stride["metrics"]["mae"],
                        )
                        delta_rmse = _difference_stats(
                            cell["_seed_metrics_km"].get("rmse"),
                            full_at_stride["_seed_metrics_km"].get("rmse"),
                            cell["metrics"]["rmse"],
                            full_at_stride["metrics"]["rmse"],
                        )
                        delta_debiased = _difference_stats(
                            cell["_seed_metrics_km"].get("debiased_rmse"),
                            full_at_stride["_seed_metrics_km"].get("debiased_rmse"),
                            cell["metrics"]["debiased_rmse"],
                            full_at_stride["metrics"]["debiased_rmse"],
                        )
                        delta_abs_bias = _difference_stats(
                            cell["_seed_metrics_km"].get("abs_bias"),
                            full_at_stride["_seed_metrics_km"].get("abs_bias"),
                            cell["metrics"]["abs_bias"],
                            full_at_stride["metrics"]["abs_bias"],
                        )
                        delta_p95 = _difference_stats(
                            cell["_seed_metrics_km"].get("p95_abs"),
                            full_at_stride["_seed_metrics_km"].get("p95_abs"),
                            cell["metrics"]["p95_abs"],
                            full_at_stride["metrics"]["p95_abs"],
                        )
                    if bridge_at_stride is not None:
                        delta_vs_bridge_a = _difference_stats(
                            cell["_seed_metrics_km"].get("mae"),
                            bridge_at_stride["_seed_metrics_km"].get("mae"),
                            cell["metrics"]["mae"],
                            bridge_at_stride["metrics"]["mae"],
                        )

                    deg_vs_self_100_mae = None
                    excess_deg_vs_full_mae = None
                    if stride == 8:
                        self_100 = scope_map.get((scope, variant, 1, MAIN_NEURAL_BATCH_SIZE))
                        if self_100 is not None:
                            deg_vs_self_100_mae = _difference_stats(
                                cell["_seed_metrics_km"].get("mae"),
                                self_100["_seed_metrics_km"].get("mae"),
                                cell["metrics"]["mae"],
                                self_100["metrics"]["mae"],
                            )
                            if full_100 is not None and full_12p5 is not None:
                                s_c8 = cell["_seed_metrics_km"].get("mae", {})
                                s_c1 = self_100["_seed_metrics_km"].get("mae", {})
                                s_f8 = full_12p5["_seed_metrics_km"].get("mae", {})
                                s_f1 = full_100["_seed_metrics_km"].get("mae", {})
                                if s_c8 and set(s_c8) == set(s_c1) == set(s_f8) == set(s_f1):
                                    seeds = sorted(s_c8)
                                    dd_km = [(s_c8[s] - s_c1[s]) - (s_f8[s] - s_f1[s]) for s in seeds]
                                    excess_deg_vs_full_mae = describe_km(dd_km)
                                    excess_deg_vs_full_mae["paired_seeds"] = seeds

                    rows.append(
                        {
                            "scope": scope,
                            "method": cell["method"],
                            "variant": variant,
                            "label": label,
                            "stride": stride,
                            "nominal_ratio": STRIDE_RATIO_LABELS[stride],
                            "batch_size": MAIN_NEURAL_BATCH_SIZE,
                            "train_windows": cell["train_or_ref_windows"],
                            "n": cell["n"],
                            "seeds": cell["seeds"],
                            "run_ids": cell["run_ids"],
                            "metrics": cell["metrics"],
                            "ratios": cell["ratios"],
                            "delta_mae_vs_full": delta_mae,
                            "delta_rmse_vs_full": delta_rmse,
                            "delta_debiased_rmse_vs_full": delta_debiased,
                            "delta_abs_bias_vs_full": delta_abs_bias,
                            "delta_p95_abs_vs_full": delta_p95,
                            "delta_mae_vs_bridge_a": delta_vs_bridge_a,
                            "degradation_mae_12p5_vs_100": deg_vs_self_100_mae,
                            "excess_degradation_mae_vs_full": excess_deg_vs_full_mae,
                        }
                    )

    return {
        "present": has_loo,
        "definition": definition,
        "rows": rows,
    }


def build_bproto_ablation(
    scope_map: dict[tuple[str, str, int, int | None], dict[str, object]],
) -> dict[str, object]:
    return _build_loo_ablation_table(
        scope_map,
        full_variant="complex_BridgeProtoNet",
        specs=BPROTO_ABLATION_SPECS,
        ablation_only_set=BPROTO_ABLATION_ONLY_VARIANTS,
        stride_anchor_set=BPROTO_ABLATION_ONLY_VARIANTS,
        definition=(
            "Leave-One-Out orthogonal ablation on complex_BridgeProtoNet at batch_size=64 across "
            "100% (stride=1) and 12.5% (stride=8), plus Bridge A anchor (all 4 switches off); "
            "delta_MAE = MAE(variant) - MAE(Full complex_BridgeProtoNet), where positive values indicate "
            "error increase when removing that module."
        ),
    )


def build_cproto_ablation(
    scope_map: dict[tuple[str, str, int, int | None], dict[str, object]],
) -> dict[str, object]:
    return _build_loo_ablation_table(
        scope_map,
        full_variant="complex_ConformerProtoNet",
        specs=CPROTO_ABLATION_SPECS,
        ablation_only_set=CPROTO_ABLATION_ONLY_VARIANTS,
        definition=(
            "Leave-One-Out orthogonal ablation on complex_ConformerProtoNet at batch_size=64 across "
            "100% (stride=1) and 12.5% (stride=8); delta_MAE = MAE(variant) - MAE(Full complex_ConformerProtoNet)."
        ),
    )


def build_proto_ablation(
    scope_map: dict[tuple[str, str, int, int | None], dict[str, object]],
) -> dict[str, object]:
    return _build_loo_ablation_table(
        scope_map,
        full_variant="audio_ProtoKernelNet",
        specs=PROTO_ABLATION_SPECS,
        ablation_only_set=PROTO_PURE_ABLATION_ONLY_VARIANTS | {"wo_bc_backbone"},
        stride_anchor_set=PROTO_PURE_ABLATION_ONLY_VARIANTS,
        definition=(
            "Leave-One-Out orthogonal ablation on audio_ProtoKernelNet at batch_size=64 across "
            "100% (stride=1) and 12.5% (stride=8); delta_MAE = MAE(variant) - MAE(Full audio_ProtoKernelNet)."
        ),
    )


def _compute_2x2_factorial_terms(
    cell_ctrl_64: dict[str, object] | None,
    cell_ctrl_16: dict[str, object] | None,
    cell_treat_64: dict[str, object] | None,
    cell_treat_16: dict[str, object] | None,
    metric_key: str,
) -> dict[str, dict[str, object] | None]:
    delta_ctrl_bs = (
        _difference_stats(
            cell_ctrl_16["_seed_metrics_km"].get(metric_key),
            cell_ctrl_64["_seed_metrics_km"].get(metric_key),
            cell_ctrl_16["metrics"][metric_key],
            cell_ctrl_64["metrics"][metric_key],
        )
        if cell_ctrl_16 is not None and cell_ctrl_64 is not None
        else None
    )
    delta_treat_bs = (
        _difference_stats(
            cell_treat_16["_seed_metrics_km"].get(metric_key),
            cell_treat_64["_seed_metrics_km"].get(metric_key),
            cell_treat_16["metrics"][metric_key],
            cell_treat_64["metrics"][metric_key],
        )
        if cell_treat_16 is not None and cell_treat_64 is not None
        else None
    )
    effect_treat_64 = (
        _difference_stats(
            cell_treat_64["_seed_metrics_km"].get(metric_key),
            cell_ctrl_64["_seed_metrics_km"].get(metric_key),
            cell_treat_64["metrics"][metric_key],
            cell_ctrl_64["metrics"][metric_key],
        )
        if cell_treat_64 is not None and cell_ctrl_64 is not None
        else None
    )
    effect_treat_16 = (
        _difference_stats(
            cell_treat_16["_seed_metrics_km"].get(metric_key),
            cell_ctrl_16["_seed_metrics_km"].get(metric_key),
            cell_treat_16["metrics"][metric_key],
            cell_ctrl_16["metrics"][metric_key],
        )
        if cell_treat_16 is not None and cell_ctrl_16 is not None
        else None
    )

    interaction_stat: dict[str, object] | None = None
    main_effect_treat: dict[str, object] | None = None
    main_effect_bs: dict[str, object] | None = None
    if (
        cell_ctrl_64 is not None
        and cell_ctrl_16 is not None
        and cell_treat_64 is not None
        and cell_treat_16 is not None
    ):
        s_c64 = cell_ctrl_64["_seed_metrics_km"].get(metric_key, {})
        s_c16 = cell_ctrl_16["_seed_metrics_km"].get(metric_key, {})
        s_t64 = cell_treat_64["_seed_metrics_km"].get(metric_key, {})
        s_t16 = cell_treat_16["_seed_metrics_km"].get(metric_key, {})
        if s_c64 and set(s_c64) == set(s_c16) == set(s_t64) == set(s_t16):
            seeds = sorted(s_c64)
            inter_km = [(s_t16[s] - s_t64[s]) - (s_c16[s] - s_c64[s]) for s in seeds]
            me_t_km = [0.5 * ((s_t64[s] - s_c64[s]) + (s_t16[s] - s_c16[s])) for s in seeds]
            me_bs_km = [0.5 * ((s_t16[s] - s_t64[s]) + (s_c16[s] - s_c64[s])) for s in seeds]
            interaction_stat = describe_km(inter_km)
            interaction_stat["paired_seeds"] = seeds
            main_effect_treat = describe_km(me_t_km)
            main_effect_treat["paired_seeds"] = seeds
            main_effect_bs = describe_km(me_bs_km)
            main_effect_bs["paired_seeds"] = seeds
        else:
            m_c64 = float(cell_ctrl_64["metrics"][metric_key]["mean_km"])
            m_c16 = float(cell_ctrl_16["metrics"][metric_key]["mean_km"])
            m_t64 = float(cell_treat_64["metrics"][metric_key]["mean_km"])
            m_t16 = float(cell_treat_16["metrics"][metric_key]["mean_km"])
            i_km = (m_t16 - m_t64) - (m_c16 - m_c64)
            me_t = 0.5 * ((m_t64 - m_c64) + (m_t16 - m_c16))
            me_bs = 0.5 * ((m_t16 - m_t64) + (m_c16 - m_c64))
            n_min = min(
                int(cell_ctrl_64["n"]),
                int(cell_ctrl_16["n"]),
                int(cell_treat_64["n"]),
                int(cell_treat_16["n"]),
            )
            interaction_stat = {
                "n": n_min,
                "mean_m": i_km * 1000.0,
                "sd_m": None,
                "mean_km": i_km,
                "sd_km": None,
                "paired_seeds": None,
            }
            main_effect_treat = {
                "n": n_min,
                "mean_m": me_t * 1000.0,
                "sd_m": None,
                "mean_km": me_t,
                "sd_km": None,
                "paired_seeds": None,
            }
            main_effect_bs = {
                "n": n_min,
                "mean_m": me_bs * 1000.0,
                "sd_m": None,
                "mean_km": me_bs,
                "sd_km": None,
                "paired_seeds": None,
            }

    return {
        "delta_ctrl_bs16_minus_bs64": delta_ctrl_bs,
        "delta_treat_bs16_minus_bs64": delta_treat_bs,
        "effect_treat_at_bs64": effect_treat_64,
        "effect_treat_at_bs16": effect_treat_16,
        "main_effect_treat": main_effect_treat,
        "main_effect_bs16_minus_bs64": main_effect_bs,
        "interaction_I": interaction_stat,
    }


def build_renorm_factorial(
    scope_map: dict[tuple[str, str, int, int | None], dict[str, object]],
) -> dict[str, object]:
    """Build Topic 06 2x2 (BatchNorm vs BatchRenorm) x (bs=64 vs bs=16) factorial table at 25% and 12.5%."""
    rows: list[dict[str, object]] = []
    for stride in (4, 8):
        for scope in ALL_SCOPES:
            c_bn64 = scope_map.get((scope, "bproto_wo_batch_renorm", stride, MAIN_NEURAL_BATCH_SIZE))
            c_bn16 = scope_map.get((scope, "bproto_wo_batch_renorm", stride, SENSITIVITY_NEURAL_BATCH_SIZE))
            c_rn64 = scope_map.get((scope, "complex_BridgeProtoNet", stride, MAIN_NEURAL_BATCH_SIZE))
            c_rn16 = scope_map.get((scope, "complex_BridgeProtoNet", stride, SENSITIVITY_NEURAL_BATCH_SIZE))
            c_ba64 = scope_map.get((scope, "wo_bc_backbone", stride, MAIN_NEURAL_BATCH_SIZE))
            c_ba16 = scope_map.get((scope, "wo_bc_backbone", stride, SENSITIVITY_NEURAL_BATCH_SIZE))

            has_bproto_cell = any(c is not None for c in (c_bn64, c_bn16, c_rn64, c_rn16))
            has_bridge_pair = c_ba64 is not None and c_ba16 is not None
            if not has_bproto_cell and not has_bridge_pair:
                continue

            mae_terms = _compute_2x2_factorial_terms(c_bn64, c_bn16, c_rn64, c_rn16, "mae")
            rmse_terms = _compute_2x2_factorial_terms(c_bn64, c_bn16, c_rn64, c_rn16, "rmse")
            delta_bridge_bs = (
                _difference_stats(
                    c_ba16["_seed_metrics_km"].get("mae"),
                    c_ba64["_seed_metrics_km"].get("mae"),
                    c_ba16["metrics"]["mae"],
                    c_ba64["metrics"]["mae"],
                )
                if c_ba16 is not None and c_ba64 is not None
                else None
            )
            effect_renorm_vs_bridge_bs16 = (
                _difference_stats(
                    c_rn16["_seed_metrics_km"].get("mae"),
                    c_ba16["_seed_metrics_km"].get("mae"),
                    c_rn16["metrics"]["mae"],
                    c_ba16["metrics"]["mae"],
                )
                if c_rn16 is not None and c_ba16 is not None
                else None
            )

            ref_cell = next(c for c in (c_rn16, c_rn64, c_bn16, c_bn64, c_ba16, c_ba64) if c is not None)
            win = ref_cell["train_or_ref_windows"]
            steps_64 = effective_steps_per_epoch(int(win), MAIN_NEURAL_BATCH_SIZE) if isinstance(win, int) else None
            steps_16 = (
                effective_steps_per_epoch(int(win), SENSITIVITY_NEURAL_BATCH_SIZE) if isinstance(win, int) else None
            )

            rows.append(
                {
                    "scope": scope,
                    "method": ref_cell["method"],
                    "stride": stride,
                    "nominal_ratio": STRIDE_RATIO_LABELS[stride],
                    "train_windows": win,
                    "steps_per_epoch_bs64": steps_64,
                    "steps_per_epoch_bs16": steps_16,
                    "complete_2x2": all(c is not None for c in (c_bn64, c_bn16, c_rn64, c_rn16)),
                    "batchnorm_bs64": c_bn64["metrics"] if c_bn64 is not None else None,
                    "batchnorm_bs16": c_bn16["metrics"] if c_bn16 is not None else None,
                    "renorm_bs64": c_rn64["metrics"] if c_rn64 is not None else None,
                    "renorm_bs16": c_rn16["metrics"] if c_rn16 is not None else None,
                    "bridge_a_bs64": c_ba64["metrics"] if c_ba64 is not None else None,
                    "bridge_a_bs16": c_ba16["metrics"] if c_ba16 is not None else None,
                    "delta_mae_batchnorm_bs16_minus_bs64": mae_terms["delta_ctrl_bs16_minus_bs64"],
                    "delta_mae_renorm_bs16_minus_bs64": mae_terms["delta_treat_bs16_minus_bs64"],
                    "delta_mae_bridge_a_bs16_minus_bs64": delta_bridge_bs,
                    "effect_mae_renorm_at_bs64": mae_terms["effect_treat_at_bs64"],
                    "effect_mae_renorm_at_bs16": mae_terms["effect_treat_at_bs16"],
                    "effect_mae_renorm_vs_bridge_a_at_bs16": effect_renorm_vs_bridge_bs16,
                    "main_effect_mae_renorm": mae_terms["main_effect_treat"],
                    "main_effect_mae_bs16_minus_bs64": mae_terms["main_effect_bs16_minus_bs64"],
                    "interaction_I_mae": mae_terms["interaction_I"],
                    "interaction_I_rmse": rmse_terms["interaction_I"],
                    "run_ids": {
                        "batchnorm_bs64": c_bn64["run_ids"] if c_bn64 is not None else None,
                        "batchnorm_bs16": c_bn16["run_ids"] if c_bn16 is not None else None,
                        "renorm_bs64": c_rn64["run_ids"] if c_rn64 is not None else None,
                        "renorm_bs16": c_rn16["run_ids"] if c_rn16 is not None else None,
                        "bridge_a_bs64": c_ba64["run_ids"] if c_ba64 is not None else None,
                        "bridge_a_bs16": c_ba16["run_ids"] if c_ba16 is not None else None,
                    },
                }
            )

    return {
        "present": bool(rows),
        "complete_2x2_present": any(bool(r["complete_2x2"]) for r in rows),
        "definition": (
            "Orthogonal BatchRenorm x BatchSize design across 25% (stride=4) and 12.5% (stride=8): "
            "(Standard ComplexBatchNorm2d [bproto_wo_batch_renorm] vs ComplexBatchRenorm2d [complex_BridgeProtoNet]) x "
            "(batch_size=64 vs batch_size=16), with interaction term "
            "I = (MAE_{Renorm,16} - MAE_{Renorm,64}) - (MAE_{BatchNorm,16} - MAE_{BatchNorm,64})."
        ),
        "rows": rows,
    }


def build_memory_rnc_factorial(
    scope_map: dict[tuple[str, str, int, int | None], dict[str, object]],
) -> dict[str, object]:
    """Build Topic 05 2x2 orthogonal factorial table at 12.5% (stride=8) plus 25% step-budget rows."""
    rows: list[dict[str, object]] = []
    stride = 8
    for scope in ALL_SCOPES:
        c_ib64 = scope_map.get((scope, "cproto_wo_memrnc", stride, MAIN_NEURAL_BATCH_SIZE))
        c_ib16 = scope_map.get((scope, "cproto_wo_memrnc", stride, SENSITIVITY_NEURAL_BATCH_SIZE))
        c_mr64 = scope_map.get((scope, "complex_ConformerProtoNet", stride, MAIN_NEURAL_BATCH_SIZE))
        c_mr16 = scope_map.get((scope, "complex_ConformerProtoNet", stride, SENSITIVITY_NEURAL_BATCH_SIZE))
        c_ba64 = scope_map.get((scope, "wo_bc_backbone", stride, MAIN_NEURAL_BATCH_SIZE))
        c_ba16 = scope_map.get((scope, "wo_bc_backbone", stride, SENSITIVITY_NEURAL_BATCH_SIZE))

        has_factorial_cell = any(c is not None for c in (c_ib64, c_ib16, c_mr64, c_mr16))
        has_bridge_pair = c_ba64 is not None and c_ba16 is not None
        if not has_factorial_cell and not has_bridge_pair:
            continue

        mae_terms = _compute_2x2_factorial_terms(c_ib64, c_ib16, c_mr64, c_mr16, "mae")
        rmse_terms = _compute_2x2_factorial_terms(c_ib64, c_ib16, c_mr64, c_mr16, "rmse")
        delta_bridge_bs = (
            _difference_stats(
                c_ba16["_seed_metrics_km"].get("mae"),
                c_ba64["_seed_metrics_km"].get("mae"),
                c_ba16["metrics"]["mae"],
                c_ba64["metrics"]["mae"],
            )
            if c_ba16 is not None and c_ba64 is not None
            else None
        )

        ref_cell = next(c for c in (c_mr16, c_mr64, c_ib16, c_ib64, c_ba16, c_ba64) if c is not None)
        win = ref_cell["train_or_ref_windows"]
        steps_64 = effective_steps_per_epoch(int(win), MAIN_NEURAL_BATCH_SIZE) if isinstance(win, int) else None
        steps_16 = effective_steps_per_epoch(int(win), SENSITIVITY_NEURAL_BATCH_SIZE) if isinstance(win, int) else None

        rows.append(
            {
                "scope": scope,
                "method": ref_cell["method"],
                "stride": stride,
                "nominal_ratio": STRIDE_RATIO_LABELS[stride],
                "train_windows": win,
                "steps_per_epoch_bs64": steps_64,
                "steps_per_epoch_bs16": steps_16,
                "complete_2x2": all(c is not None for c in (c_ib64, c_ib16, c_mr64, c_mr16)),
                "inbatch_bs64": c_ib64["metrics"] if c_ib64 is not None else None,
                "inbatch_bs16": c_ib16["metrics"] if c_ib16 is not None else None,
                "memrnc_bs64": c_mr64["metrics"] if c_mr64 is not None else None,
                "memrnc_bs16": c_mr16["metrics"] if c_mr16 is not None else None,
                "bridge_a_bs64": c_ba64["metrics"] if c_ba64 is not None else None,
                "bridge_a_bs16": c_ba16["metrics"] if c_ba16 is not None else None,
                "delta_mae_inbatch_bs16_minus_bs64": mae_terms["delta_ctrl_bs16_minus_bs64"],
                "delta_mae_memrnc_bs16_minus_bs64": mae_terms["delta_treat_bs16_minus_bs64"],
                "delta_mae_bridge_a_bs16_minus_bs64": delta_bridge_bs,
                "effect_mae_memrnc_at_bs64": mae_terms["effect_treat_at_bs64"],
                "effect_mae_memrnc_at_bs16": mae_terms["effect_treat_at_bs16"],
                "main_effect_mae_memrnc": mae_terms["main_effect_treat"],
                "main_effect_mae_bs16_minus_bs64": mae_terms["main_effect_bs16_minus_bs64"],
                "interaction_I_mae": mae_terms["interaction_I"],
                "interaction_I_rmse": rmse_terms["interaction_I"],
                "run_ids": {
                    "inbatch_bs64": c_ib64["run_ids"] if c_ib64 is not None else None,
                    "inbatch_bs16": c_ib16["run_ids"] if c_ib16 is not None else None,
                    "memrnc_bs64": c_mr64["run_ids"] if c_mr64 is not None else None,
                    "memrnc_bs16": c_mr16["run_ids"] if c_mr16 is not None else None,
                    "bridge_a_bs64": c_ba64["run_ids"] if c_ba64 is not None else None,
                    "bridge_a_bs16": c_ba16["run_ids"] if c_ba16 is not None else None,
                },
            }
        )

    return {
        "present": any(bool(r["complete_2x2"]) for r in rows) or bool(rows),
        "complete_2x2_present": any(bool(r["complete_2x2"]) for r in rows),
        "definition": (
            "Topic 05 2x2 orthogonal factorial design at 12.5% (stride=8): "
            "(In-Batch RnC [cproto_wo_memrnc] vs Global Memory-RnC [complex_ConformerProtoNet]) x "
            "(batch_size=64 vs batch_size=16)."
        ),
        "rows": rows,
    }


def build_boundary_bias(
    scope_map: dict[tuple[str, str, int, int | None], dict[str, object]],
) -> dict[str, object]:
    """Build Near/Mid/Far MAE, Bias, |Bias|, RMSE, Debiased RMSE, and Bias^2/RMSE^2 decomposition table."""
    rows: list[dict[str, object]] = []
    for batch_regime in (MAIN_NEURAL_BATCH_SIZE, SENSITIVITY_NEURAL_BATCH_SIZE):
        for scope in ALL_SCOPES:
            for stride in VALID_STRIDES:
                for variant in BOUNDARY_BIAS_VARIANTS:
                    bs_lookup: int | None
                    if variant == "GRNN_periodic_blocked":
                        if batch_regime != MAIN_NEURAL_BATCH_SIZE:
                            continue
                        bs_lookup = None
                    else:
                        bs_lookup = batch_regime
                    cell = scope_map.get((scope, variant, stride, bs_lookup))
                    if cell is None:
                        continue

                    ref_bridge = scope_map.get((scope, "wo_bc_backbone", stride, batch_regime))
                    ref_bproto = scope_map.get((scope, "complex_BridgeProtoNet", stride, batch_regime))

                    delta_abs_bias_vs_bridge = (
                        _difference_stats(
                            cell["_seed_metrics_km"].get("abs_bias"),
                            ref_bridge["_seed_metrics_km"].get("abs_bias"),
                            cell["metrics"]["abs_bias"],
                            ref_bridge["metrics"]["abs_bias"],
                        )
                        if ref_bridge is not None
                        else None
                    )
                    delta_abs_bias_vs_bproto = (
                        _difference_stats(
                            cell["_seed_metrics_km"].get("abs_bias"),
                            ref_bproto["_seed_metrics_km"].get("abs_bias"),
                            cell["metrics"]["abs_bias"],
                            ref_bproto["metrics"]["abs_bias"],
                        )
                        if ref_bproto is not None
                        else None
                    )

                    rows.append(
                        {
                            "scope": scope,
                            "method": cell["method"],
                            "network": cell["network"],
                            "variant": variant,
                            "display_label": display_variant(variant, cell["batch_size"]),
                            "family": cell["family"],
                            "batch_size": cell["batch_size"],
                            "stride": stride,
                            "nominal_ratio": STRIDE_RATIO_LABELS[stride],
                            "n": cell["n"],
                            "seeds": cell["seeds"],
                            "run_ids": cell["run_ids"],
                            "metrics": cell["metrics"],
                            "ratios": cell["ratios"],
                            "delta_abs_bias_vs_bridge_a": delta_abs_bias_vs_bridge,
                            "delta_abs_bias_vs_bproto_full": delta_abs_bias_vs_bproto,
                        }
                    )

    return {
        "present": bool(rows),
        "definition": (
            "Range-zone (Near < 1.15 km, Mid 1.15-1.65 km, Far >= 1.65 km) and global orthogonal "
            "error decomposition RMSE^2 = Debiased_RMSE^2 + Bias^2 and Bias^2 / max(RMSE^2, 1e-12) "
            "comparing complex_BridgeProtoNet (Full & LOO), Bridge A (wo_bc_backbone), "
            "complex_ConformerProtoNet, audio_ProtoKernelNet, complex_FreqConformer_LD, and GRNN_periodic_blocked."
        ),
        "rows": rows,
    }


def build_batch_sensitivity(
    scope_map: dict[tuple[str, str, int, int | None], dict[str, object]],
) -> dict[str, object]:
    bs16_variants = sorted(
        {
            variant
            for (_, variant, _, bs) in scope_map
            if bs == SENSITIVITY_NEURAL_BATCH_SIZE
        },
        key=lambda v: (
            PREFERRED_BATCH_SENSITIVITY_ORDER.index(v)
            if v in PREFERRED_BATCH_SENSITIVITY_ORDER
            else len(PREFERRED_BATCH_SENSITIVITY_ORDER),
            v,
        ),
    )
    bs16_strides = sorted(
        {
            stride
            for (_, _, stride, bs) in scope_map
            if bs == SENSITIVITY_NEURAL_BATCH_SIZE
        }
    )

    rows: list[dict[str, object]] = []
    for scope in ALL_SCOPES:
        for stride in bs16_strides:
            for variant in bs16_variants:
                cell_16 = scope_map.get((scope, variant, stride, SENSITIVITY_NEURAL_BATCH_SIZE))
                if cell_16 is None:
                    continue
                cell_64 = scope_map.get((scope, variant, stride, MAIN_NEURAL_BATCH_SIZE))
                delta_mae = None
                delta_rmse = None
                delta_debiased = None
                delta_p95 = None
                if cell_64 is not None:
                    delta_mae = _difference_stats(
                        cell_16["_seed_metrics_km"].get("mae"),
                        cell_64["_seed_metrics_km"].get("mae"),
                        cell_16["metrics"]["mae"],
                        cell_64["metrics"]["mae"],
                    )
                    delta_rmse = _difference_stats(
                        cell_16["_seed_metrics_km"].get("rmse"),
                        cell_64["_seed_metrics_km"].get("rmse"),
                        cell_16["metrics"]["rmse"],
                        cell_64["metrics"]["rmse"],
                    )
                    delta_debiased = _difference_stats(
                        cell_16["_seed_metrics_km"].get("debiased_rmse"),
                        cell_64["_seed_metrics_km"].get("debiased_rmse"),
                        cell_16["metrics"]["debiased_rmse"],
                        cell_64["metrics"]["debiased_rmse"],
                    )
                    delta_p95 = _difference_stats(
                        cell_16["_seed_metrics_km"].get("p95_abs"),
                        cell_64["_seed_metrics_km"].get("p95_abs"),
                        cell_16["metrics"]["p95_abs"],
                        cell_64["metrics"]["p95_abs"],
                    )

                win = cell_16["train_or_ref_windows"]
                steps_64 = effective_steps_per_epoch(int(win), MAIN_NEURAL_BATCH_SIZE) if isinstance(win, int) else None
                steps_16 = (
                    effective_steps_per_epoch(int(win), SENSITIVITY_NEURAL_BATCH_SIZE) if isinstance(win, int) else None
                )

                rows.append(
                    {
                        "scope": scope,
                        "method": cell_16["method"],
                        "network": cell_16["network"],
                        "variant": variant,
                        "display_label": display_variant(variant, SENSITIVITY_NEURAL_BATCH_SIZE),
                        "stride": stride,
                        "nominal_ratio": STRIDE_RATIO_LABELS[stride],
                        "train_windows": win,
                        "steps_per_epoch_bs64": steps_64,
                        "steps_per_epoch_bs16": steps_16,
                        "n_bs16": cell_16["n"],
                        "seeds_bs16": cell_16["seeds"],
                        "run_ids_bs16": cell_16["run_ids"],
                        "run_ids_bs64": cell_64["run_ids"] if cell_64 is not None else None,
                        "metrics_bs16": cell_16["metrics"],
                        "metrics_bs64": cell_64["metrics"] if cell_64 is not None else None,
                        "delta_mae_bs16_minus_bs64": delta_mae,
                        "delta_rmse_bs16_minus_bs64": delta_rmse,
                        "delta_debiased_rmse_bs16_minus_bs64": delta_debiased,
                        "delta_p95_abs_bs16_minus_bs64": delta_p95,
                    }
                )

    return {
        "present": bool(rows),
        "definition": (
            "Controlled gradient-step / batch-size sensitivity diagnostic comparing batch_size=16 vs "
            "batch_size=64 at identical epochs=100, lr=3e-4, and window indices."
        ),
        "rows": rows,
    }


def build_hypothesis_checks(
    scope_map: dict[tuple[str, str, int, int | None], dict[str, object]],
    bproto_ablation: dict[str, object],
    renorm_factorial: dict[str, object],
) -> dict[str, object]:
    """Evaluate pre-registered Topic 06 hypotheses H1-H4 objectively."""
    h1_by_scope: dict[str, dict[str, object]] = {}
    h2_by_scope: dict[str, dict[str, object]] = {}
    for scope in ALL_SCOPES:
        bp64_100 = scope_map.get((scope, "complex_BridgeProtoNet", 1, MAIN_NEURAL_BATCH_SIZE))
        bp16_100 = scope_map.get((scope, "complex_BridgeProtoNet", 1, SENSITIVITY_NEURAL_BATCH_SIZE))
        conf_100 = scope_map.get((scope, "complex_FreqConformer_LD", 1, MAIN_NEURAL_BATCH_SIZE))
        if bp64_100 is not None:
            by_ratio_64: dict[str, object] = {}
            for st in VALID_STRIDES:
                bp_st = scope_map.get((scope, "complex_BridgeProtoNet", st, MAIN_NEURAL_BATCH_SIZE))
                ba_st = scope_map.get((scope, "wo_bc_backbone", st, MAIN_NEURAL_BATCH_SIZE))
                if bp_st is not None:
                    by_ratio_64[STRIDE_RATIO_LABELS[st]] = {
                        "bproto_bs64_mae_m": bp_st["metrics"]["mae"]["mean_m"],
                        "bridge_a_bs64_mae_m": ba_st["metrics"]["mae"]["mean_m"] if ba_st else None,
                        "delta_vs_bridge_a_m": (
                            bp_st["metrics"]["mae"]["mean_m"] - ba_st["metrics"]["mae"]["mean_m"]
                            if ba_st
                            else None
                        ),
                    }
            h1_by_scope[scope] = {
                "bproto_bs64_100pct_mae_m": bp64_100["metrics"]["mae"]["mean_m"],
                "conformer_ld_100pct_mae_m": conf_100["metrics"]["mae"]["mean_m"] if conf_100 else None,
                "delta_100pct_vs_conformer_ld_m": (
                    bp64_100["metrics"]["mae"]["mean_m"] - conf_100["metrics"]["mae"]["mean_m"]
                    if conf_100
                    else None
                ),
                "by_density": by_ratio_64,
            }
        if bp16_100 is not None or scope_map.get((scope, "complex_BridgeProtoNet", 8, SENSITIVITY_NEURAL_BATCH_SIZE)):
            by_ratio_16: dict[str, object] = {}
            for st in VALID_STRIDES:
                bp16 = scope_map.get((scope, "complex_BridgeProtoNet", st, SENSITIVITY_NEURAL_BATCH_SIZE))
                bp64 = scope_map.get((scope, "complex_BridgeProtoNet", st, MAIN_NEURAL_BATCH_SIZE))
                ba16 = scope_map.get((scope, "wo_bc_backbone", st, SENSITIVITY_NEURAL_BATCH_SIZE))
                if bp16 is not None:
                    by_ratio_16[STRIDE_RATIO_LABELS[st]] = {
                        "bproto_bs16_mae_m": bp16["metrics"]["mae"]["mean_m"],
                        "bproto_bs64_mae_m": bp64["metrics"]["mae"]["mean_m"] if bp64 else None,
                        "delta_bs16_minus_bs64_m": (
                            bp16["metrics"]["mae"]["mean_m"] - bp64["metrics"]["mae"]["mean_m"]
                            if bp64
                            else None
                        ),
                        "bridge_a_bs16_mae_m": ba16["metrics"]["mae"]["mean_m"] if ba16 else None,
                        "delta_vs_bridge_a_bs16_m": (
                            bp16["metrics"]["mae"]["mean_m"] - ba16["metrics"]["mae"]["mean_m"]
                            if ba16
                            else None
                        ),
                    }
            if by_ratio_16:
                h2_by_scope[scope] = by_ratio_16

    h3_by_scope: dict[str, list[dict[str, object]]] = {}
    if bproto_ablation["present"]:
        for scope in ALL_SCOPES:
            items = [
                {
                    "variant": r["variant"],
                    "stride": r["stride"],
                    "nominal_ratio": r["nominal_ratio"],
                    "delta_mae_vs_full_m": r["delta_mae_vs_full"]["mean_m"] if r["delta_mae_vs_full"] else None,
                    "delta_mae_vs_bridge_a_m": (
                        r["delta_mae_vs_bridge_a"]["mean_m"] if r["delta_mae_vs_bridge_a"] else None
                    ),
                    "excess_degradation_mae_m": (
                        r["excess_degradation_mae_vs_full"]["mean_m"]
                        if r["excess_degradation_mae_vs_full"]
                        else None
                    ),
                    "delta_abs_bias_vs_full_m": (
                        r["delta_abs_bias_vs_full"]["mean_m"] if r["delta_abs_bias_vs_full"] else None
                    ),
                }
                for r in bproto_ablation["rows"]
                if r["scope"] == scope and r["variant"] != "complex_BridgeProtoNet"
            ]
            if items:
                h3_by_scope[scope] = items

    h4_factorial_by_scope_stride: dict[str, dict[str, object]] = {}
    for r in renorm_factorial["rows"]:
        key = f"{r['scope']}@{r['nominal_ratio']}"
        h4_factorial_by_scope_stride[key] = {
            "scope": r["scope"],
            "stride": r["stride"],
            "nominal_ratio": r["nominal_ratio"],
            "complete_2x2": r["complete_2x2"],
            "interaction_I_mae_m": r["interaction_I_mae"]["mean_m"] if r["interaction_I_mae"] else None,
            "delta_renorm_bs16_minus_bs64_m": (
                r["delta_mae_renorm_bs16_minus_bs64"]["mean_m"]
                if r["delta_mae_renorm_bs16_minus_bs64"]
                else None
            ),
            "delta_batchnorm_bs16_minus_bs64_m": (
                r["delta_mae_batchnorm_bs16_minus_bs64"]["mean_m"]
                if r["delta_mae_batchnorm_bs16_minus_bs64"]
                else None
            ),
            "delta_bridge_a_bs16_minus_bs64_m": (
                r["delta_mae_bridge_a_bs16_minus_bs64"]["mean_m"]
                if r["delta_mae_bridge_a_bs16_minus_bs64"]
                else None
            ),
            "effect_renorm_at_bs16_m": (
                r["effect_mae_renorm_at_bs16"]["mean_m"] if r["effect_mae_renorm_at_bs16"] else None
            ),
            "effect_renorm_at_bs64_m": (
                r["effect_mae_renorm_at_bs64"]["mean_m"] if r["effect_mae_renorm_at_bs64"] else None
            ),
        }

    return {
        "H1_bs64_full_density_sota": {
            "evaluated": bool(h1_by_scope),
            "by_scope": h1_by_scope,
        },
        "H2_bs16_step_restoration_sota": {
            "evaluated": bool(h2_by_scope),
            "by_scope": h2_by_scope,
        },
        "H3_bproto_4way_loo_attribution": {
            "evaluated": bool(h3_by_scope),
            "by_scope": h3_by_scope,
        },
        "H4_batch_renorm_x_batch_size_factorial": {
            "evaluated": any(bool(v.get("complete_2x2")) for v in h4_factorial_by_scope_stride.values()),
            "by_scope_ratio": h4_factorial_by_scope_stride,
        },
    }


def _strip_private(obj: object) -> object:
    if isinstance(obj, dict):
        return {k: _strip_private(v) for k, v in obj.items() if not str(k).startswith("_")}
    if isinstance(obj, list):
        return [_strip_private(v) for v in obj]
    return obj


def format_stat_m(stat: dict[str, object] | None, *, signed: bool = False) -> str:
    if stat is None:
        return "—"
    mean_m = float(stat["mean_m"])
    sd_m = stat.get("sd_m")
    mean_str = f"{mean_m:+.2f}" if signed else f"{mean_m:.2f}"
    if sd_m is None:
        return mean_str
    return f"{mean_str} ± {float(sd_m):.2f}"


def format_ratio_pct(stat: dict[str, object] | None) -> str:
    if stat is None:
        return "—"
    mean_pct = float(stat["mean_pct"])
    sd_pct = stat.get("sd_pct")
    if sd_pct is None:
        return f"{mean_pct:.2f}%"
    return f"{mean_pct:.2f}% ± {float(sd_pct):.2f}%"


def render_main_matrix_markdown(payload: dict[str, object]) -> str:
    mm = payload["main_matrix"]
    src_audit = payload["source_sha256_audit"]
    t_counts = src_audit["topic_slot_counts"]
    lines: list[str] = [
        "# 专题 06 跨专题主实验矩阵、小样本退化曲线与单科 SOTA 排行榜",
        "",
        f"- 核验状态：`{payload['status']}`；实验包：`{payload['pack']}`；总核验槽位数：`{len(payload['slots'])}`"
        f"（Topic 03: `{t_counts['topic03']}`，Topic 04: `{t_counts['topic04']}`，"
        f"Topic 05: `{t_counts['topic05']}`，Topic 06: `{t_counts['topic06']}`）",
        "- 统计口径：距离误差统一以 `m` 展示（`summary.json` 同时保留原始 `km` 精度）；先对单种子求 `SCM Q1–Q4` 四象限等权均值或 `Q1–Q5` 五象限等权均值，再对多种子求均值与样本标准差 `sample_sd`（`ddof=1`；`n=1` 不估计标准差）。",
        f"- 距离分区定义：Near `< {NEAR_UPPER_KM:.2f} km`、Mid `{NEAR_UPPER_KM:.2f}–{FAR_LOWER_KM:.2f} km`、Far `>= {FAR_LOWER_KM:.2f} km`；同一象限跨所有模型与所有 `stride` 测试窗口 `source_segment_indices` 逐窗严格一致。",
        "",
        "## 1. 四档采样率退化与 `log2(stride)` 斜率汇总表（MAE，单位：`m`）",
        "",
        "| 范围 | 模型曲线 | 批大小 | `100%` (`s=1`) | `50%` (`s=2`) | `25%` (`s=4`) | `12.5%` (`s=8`) | `12.5% vs 100%` ΔMAE | `12.5%/100%` 保持比 | 退化斜率 (`m / halving`) |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for deg in mm["degradation_summary"]:
        bs_str = str(deg["batch_size"]) if deg["batch_size"] is not None else "—"
        ratio_val = deg["mae_ratio_12p5_over_100"]
        ratio_str = f"{float(ratio_val):.3f}" if isinstance(ratio_val, (int, float)) else "—"
        lines.append(
            f"| {deg['scope']} | `{deg['display_label']}` | `{bs_str}` | "
            f"{format_stat_m(deg['mae_100pct'])} | "
            f"{format_stat_m(deg['mae_50pct'])} | "
            f"{format_stat_m(deg['mae_25pct'])} | "
            f"{format_stat_m(deg['mae_12p5pct'])} | "
            f"{format_stat_m(deg['delta_mae_12p5_vs_100'], signed=True)} | "
            f"{ratio_str} | "
            f"{format_stat_m(deg['mae_degradation_slope_per_halving'], signed=True)} |"
        )

    lines.extend(
        [
            "",
            "## 2. 单科与综合总分 SOTA 排行榜（按 `(范围, 密度)` 排序，MAE 单位：`m`）",
            "",
            "| 范围 | 密度 (`stride`) | 全场冠军 (`#1`) | 冠军 MAE (`m`) | 亚军 (`#2`) | 亚军 MAE (`m`) | 领先优势 (`m`) | `BProto bs=64` | `BProto bs=16` | `Bridge A bs=64` | `Bridge A bs=16` |",
            "|---|---|---|---:|---|---:|---:|---:|---:|---:|---:|",
        ]
    )
    for lb in mm["single_subject_leaderboard"]:
        margin_val = lb["champion_margin_m"]
        margin_str = f"{float(margin_val):.2f}" if isinstance(margin_val, (int, float)) else "—"
        lines.append(
            f"| {lb['scope']} | {lb['nominal_ratio']} (`s={lb['stride']}`) | "
            f"`{lb['overall_champion_curve']}` | {format_stat_m(lb['overall_champion_mae'])} | "
            f"`{lb['runner_up_curve'] or '—'}` | {format_stat_m(lb['runner_up_mae'])} | "
            f"{margin_str} | "
            f"{format_stat_m(lb['bproto_bs64_mae'])} | "
            f"{format_stat_m(lb['bproto_bs16_mae'])} | "
            f"{format_stat_m(lb['bridge_a_bs64_mae'])} | "
            f"{format_stat_m(lb['bridge_a_bs16_mae'])} |"
        )

    lines.extend(
        [
            "",
            "## 3. 全五象限 + `SCM Q1–Q4` + `Q1–Q5` 分档全指标与 Near-Mid-Far 明细表（单位：`m`）",
            "",
            "| 范围 | 模型曲线 | 批大小 | 密度 (`stride`) | 窗数 | n | MAE | RMSE | Debiased RMSE | Bias | |Bias| | P95 | Near MAE | Mid MAE | Far MAE |",
            "|---|---|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
        ]
    )
    for row in mm["rows"]:
        m = row["metrics"]
        win_str = str(row["train_or_ref_windows"]) if row["train_or_ref_windows"] is not None else "—"
        bs_str = str(row["batch_size"]) if row["batch_size"] is not None else "—"
        lines.append(
            f"| {row['scope']} | `{row['display_label']}` | `{bs_str}` | {row['nominal_ratio']} (`s={row['stride']}`) | "
            f"{win_str} | {row['n']} | "
            f"{format_stat_m(m['mae'])} | {format_stat_m(m['rmse'])} | "
            f"{format_stat_m(m['debiased_rmse'])} | {format_stat_m(m['bias'], signed=True)} | "
            f"{format_stat_m(m['abs_bias'])} | {format_stat_m(m['p95_abs'])} | "
            f"{format_stat_m(m['near_mae'])} | {format_stat_m(m['mid_mae'])} | {format_stat_m(m['far_mae'])} |"
        )
    lines.append("")
    return "\n".join(lines)


def render_bridge_a_markdown(bridge_a: dict[str, object]) -> str:
    lines: list[str] = [
        "# 专题 06 `Bridge A` 与 `complex_BridgeProtoNet` 全密度及双批大小对照汇总",
        "",
        "- 定义：`Bridge A`（`wo_bc_backbone`）为四开关全关退化锚点（`120.8k / 120.6k` 参数）；`BProto Full`（`complex_BridgeProtoNet`）在其基座上叠加干净原型径向核、幂律对比度与双流条纹乘积核、支持密度自适应混合 `LD` 读出及复数批重归一化。",
        r"- 差值约定：`BProto - Bridge A` 为 $\text{MAE}(\texttt{complex\_BridgeProtoNet}) - \text{MAE}(\text{Bridge A})$（负值表示 `BProto` 超越 `Bridge A`）。",
        "",
    ]
    if not bridge_a["rows"]:
        lines.append("_当前账本不包含 `Bridge A` 或 `complex_BridgeProtoNet` 槽位。_")
        lines.append("")
        return "\n".join(lines)

    lines.extend(
        [
            "| 范围 | 批大小 | 密度 (`stride`) | 窗数 (`steps/ep`) | n | `BProto Full` MAE (`m`) | `Bridge A` MAE (`m`) | `CProto Full` MAE (`m`) | `BProto - Bridge A` | `BProto bs16 - bs64` | `Bridge A bs16 - bs64` |",
            "|---|---:|---|---|---:|---:|---:|---:|---:|---:|---:|",
        ]
    )
    for row in bridge_a["rows"]:
        m_bp = row["metrics_bproto_full"]
        m_ba = row["metrics_bridge_a"]
        m_cp = row["metrics_cproto_full"]
        win_str = (
            f"{row['train_windows']} ({row['steps_per_epoch']})"
            if row["train_windows"] is not None
            else "—"
        )
        lines.append(
            f"| {row['scope']} | `{row['batch_size']}` | {row['nominal_ratio']} (`s={row['stride']}`) | "
            f"{win_str} | {row['n']} | "
            f"{format_stat_m(m_bp['mae']) if m_bp else '—'} | "
            f"{format_stat_m(m_ba['mae']) if m_ba else '—'} | "
            f"{format_stat_m(m_cp['mae']) if m_cp else '—'} | "
            f"{format_stat_m(row['delta_mae_bproto_minus_bridge'], signed=True)} | "
            f"{format_stat_m(row['delta_mae_bproto_bs16_minus_bs64'], signed=True)} | "
            f"{format_stat_m(row['delta_mae_bridge_bs16_minus_bs64'], signed=True)} |"
        )
    lines.append("")
    return "\n".join(lines)


def render_bproto_ablation_markdown(bproto_ablation: dict[str, object]) -> str:
    lines: list[str] = [
        "# `complex_BridgeProtoNet` 四组件 Leave-One-Out 正交消融与 `Bridge A` 归因汇总（`100%` vs `12.5%`，`batch_size = 64`）",
        "",
        r"- 定义：$\Delta\text{MAE}_{\text{vs Full}} = \text{MAE}(\text{variant}) - \text{MAE}(\text{Full } \texttt{complex\_BridgeProtoNet})$，正值表示剥离该模块后误差恶化（即该模块具有正向净贡献）。",
        r"- 相对 `Bridge A` 增益：$\Delta\text{MAE}_{\text{vs Bridge A}} = \text{MAE}(\text{variant}) - \text{MAE}(\text{Bridge A})$，负值表示相对 `Bridge A` 基座取得净改进。",
        "",
    ]
    if not bproto_ablation["rows"]:
        lines.append("_当前账本不包含 `complex_BridgeProtoNet` Leave-One-Out 消融槽位。_")
        lines.append("")
        return "\n".join(lines)

    lines.extend(
        [
            "| 范围 | 密度 (`stride`) | 消融配置 | n | MAE (`m`) | ΔMAE vs Full | ΔMAE vs Bridge A | 超额退化 ΔΔMAE | RMSE (`m`) | Debiased RMSE (`m`) | |Bias| (`m`) | P95 (`m`) |",
            "|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
        ]
    )
    for row in bproto_ablation["rows"]:
        m = row["metrics"]
        lines.append(
            f"| {row['scope']} | {row['nominal_ratio']} (`s={row['stride']}`) | `{row['label']}` | "
            f"{row['n']} | {format_stat_m(m['mae'])} | "
            f"{format_stat_m(row['delta_mae_vs_full'], signed=True)} | "
            f"{format_stat_m(row['delta_mae_vs_bridge_a'], signed=True)} | "
            f"{format_stat_m(row['excess_degradation_mae_vs_full'], signed=True)} | "
            f"{format_stat_m(m['rmse'])} | "
            f"{format_stat_m(m['debiased_rmse'])} | "
            f"{format_stat_m(m['abs_bias'])} | "
            f"{format_stat_m(m['p95_abs'])} |"
        )
    lines.append("")
    return "\n".join(lines)


def render_renorm_factorial_markdown(renorm_factorial: dict[str, object]) -> str:
    lines: list[str] = [
        "# 专题 06 `BatchRenorm × BatchSize` 正交 `2×2` 析因汇总（`25%` 与 `12.5%`）",
        "",
        r"- 正交因子设计（固定 `epochs = 100`，`lr = 3e-4`）：因子 A 为标准 `ComplexBatchNorm2d`（`bproto_wo_batch_renorm`）vs 尾批稳健 `ComplexBatchRenorm2d`（`complex_BridgeProtoNet` Full）；因子 B 为 `batch_size = 64` vs `batch_size = 16`。",
        r"- 交互作用项：$$I = \big(\text{MAE}_{\text{Renorm},16} - \text{MAE}_{\text{Renorm},64}\big) - \big(\text{MAE}_{\text{BatchNorm},16} - \text{MAE}_{\text{BatchNorm},64}\big)$$",
        r"  负值 $I < 0$ 表示 `ComplexBatchRenorm2d` 抑制了小批尾批统计漂移，使 `bs=16` 的 `4×` 梯度步数转化为净收益。",
        "",
    ]
    if not renorm_factorial["rows"]:
        lines.append("_当前账本不包含 `BatchRenorm × BatchSize` 析因槽位。_")
        lines.append("")
        return "\n".join(lines)

    lines.extend(
        [
            "| 范围 | 密度 (`stride`) | 窗数 (`steps@64->16`) | `BatchNorm bs=64` | `BatchNorm bs=16` | `BatchNorm 16-64` | `BatchRenorm bs=64` | `BatchRenorm bs=16` | `BatchRenorm 16-64` | `Renorm@64` 效应 | `Renorm@16` 效应 | 交互项 `I` (`m`) | `Bridge A 16-64` |",
            "|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
        ]
    )
    for row in renorm_factorial["rows"]:
        bn64 = row["batchnorm_bs64"]
        bn16 = row["batchnorm_bs16"]
        rn64 = row["renorm_bs64"]
        rn16 = row["renorm_bs16"]
        win_info = (
            f"{row['train_windows']} ({row['steps_per_epoch_bs64']}->{row['steps_per_epoch_bs16']})"
            if row["train_windows"] is not None
            else "—"
        )
        lines.append(
            f"| {row['scope']} | {row['nominal_ratio']} (`s={row['stride']}`) | {win_info} | "
            f"{format_stat_m(bn64['mae']) if bn64 else '—'} | "
            f"{format_stat_m(bn16['mae']) if bn16 else '—'} | "
            f"{format_stat_m(row['delta_mae_batchnorm_bs16_minus_bs64'], signed=True)} | "
            f"{format_stat_m(rn64['mae']) if rn64 else '—'} | "
            f"{format_stat_m(rn16['mae']) if rn16 else '—'} | "
            f"{format_stat_m(row['delta_mae_renorm_bs16_minus_bs64'], signed=True)} | "
            f"{format_stat_m(row['effect_mae_renorm_at_bs64'], signed=True)} | "
            f"{format_stat_m(row['effect_mae_renorm_at_bs16'], signed=True)} | "
            f"{format_stat_m(row['interaction_I_mae'], signed=True)} | "
            f"{format_stat_m(row['delta_mae_bridge_a_bs16_minus_bs64'], signed=True)} |"
        )
    lines.append("")
    return "\n".join(lines)


def render_ablation_matrix_markdown(
    bproto_ablation: dict[str, object],
    renorm_factorial: dict[str, object],
) -> str:
    return (
        render_bproto_ablation_markdown(bproto_ablation)
        + "\n---\n\n"
        + render_renorm_factorial_markdown(renorm_factorial)
    )


def render_cproto_ablation_markdown(cproto_ablation: dict[str, object]) -> str:
    lines: list[str] = [
        "# `complex_ConformerProtoNet` 四组件 Leave-One-Out 正交消融汇总（`100%` vs `12.5%`，`batch_size = 64`）",
        "",
        "| 范围 | 密度 (`stride`) | 消融配置 | n | MAE (`m`) | ΔMAE vs Full | 超额退化 ΔΔMAE | RMSE (`m`) | Debiased RMSE (`m`) | |Bias| (`m`) | P95 (`m`) |",
        "|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for row in cproto_ablation["rows"]:
        m = row["metrics"]
        lines.append(
            f"| {row['scope']} | {row['nominal_ratio']} (`s={row['stride']}`) | `{row['label']}` | "
            f"{row['n']} | {format_stat_m(m['mae'])} | "
            f"{format_stat_m(row['delta_mae_vs_full'], signed=True)} | "
            f"{format_stat_m(row['excess_degradation_mae_vs_full'], signed=True)} | "
            f"{format_stat_m(m['rmse'])} | "
            f"{format_stat_m(m['debiased_rmse'])} | "
            f"{format_stat_m(m['abs_bias'])} | "
            f"{format_stat_m(m['p95_abs'])} |"
        )
    lines.append("")
    return "\n".join(lines)


def render_memory_rnc_factorial_markdown(memory_factorial: dict[str, object]) -> str:
    lines: list[str] = [
        "# 专题 05 `12.5%` 极低密度区 `2×2` 记忆库排序对比 × 批大小正交析因汇总",
        "",
        "| 范围 | 窗数 (`steps@64->16`) | `InBatch bs=64` | `InBatch bs=16` | `InBatch 16-64` | `MemRnC bs=64` | `MemRnC bs=16` | `MemRnC 16-64` | 交互项 `I` (`m`) |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for row in memory_factorial["rows"]:
        ib64 = row["inbatch_bs64"]
        ib16 = row["inbatch_bs16"]
        mr64 = row["memrnc_bs64"]
        mr16 = row["memrnc_bs16"]
        win_info = (
            f"{row['train_windows']} ({row['steps_per_epoch_bs64']}->{row['steps_per_epoch_bs16']})"
            if row["train_windows"] is not None
            else "—"
        )
        lines.append(
            f"| {row['scope']} | {win_info} | "
            f"{format_stat_m(ib64['mae']) if ib64 else '—'} | "
            f"{format_stat_m(ib16['mae']) if ib16 else '—'} | "
            f"{format_stat_m(row['delta_mae_inbatch_bs16_minus_bs64'], signed=True)} | "
            f"{format_stat_m(mr64['mae']) if mr64 else '—'} | "
            f"{format_stat_m(mr16['mae']) if mr16 else '—'} | "
            f"{format_stat_m(row['delta_mae_memrnc_bs16_minus_bs64'], signed=True)} | "
            f"{format_stat_m(row['interaction_I_mae'], signed=True)} |"
        )
    lines.append("")
    return "\n".join(lines)


def render_boundary_bias_markdown(boundary_bias: dict[str, object]) -> str:
    lines: list[str] = [
        "# 专题 06 距离分区误差与正交偏置–方差分解汇总（`RMSE^2 = Debiased_RMSE^2 + Bias^2`）",
        "",
        f"- 距离分区：Near `< {NEAR_UPPER_KM:.2f} km`、Mid `{NEAR_UPPER_KM:.2f}–{FAR_LOWER_KM:.2f} km`、Far `>= {FAR_LOWER_KM:.2f} km`。",
        r"- 正交分解：$\text{RMSE}^2 = \text{Debiased\_RMSE}^2 + \text{Bias}^2$，偏差能量占比 $\text{Bias}^2 / \max(\text{RMSE}^2, 10^{-12})$。",
        "",
    ]
    if not boundary_bias["rows"]:
        lines.append("_当前账本不包含边界偏差对比模型槽位。_")
        lines.append("")
        return "\n".join(lines)

    lines.extend(
        [
            "| 范围 | 批大小 | 密度 (`stride`) | 模型 | MAE (`m`) | RMSE (`m`) | Debiased RMSE (`m`) | Bias (`m`) | |Bias| (`m`) | Bias²/RMSE² | Near MAE (`m`) | Mid MAE (`m`) | Far MAE (`m`) | Near Bias (`m`) | Far Bias (`m`) |",
            "|---|---:|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
        ]
    )
    for row in boundary_bias["rows"]:
        m = row["metrics"]
        rat = row["ratios"]
        bs_str = str(row["batch_size"]) if row["batch_size"] is not None else "GRNN"
        lines.append(
            f"| {row['scope']} | `{bs_str}` | {row['nominal_ratio']} (`s={row['stride']}`) | "
            f"`{row['display_label']}` | "
            f"{format_stat_m(m['mae'])} | {format_stat_m(m['rmse'])} | {format_stat_m(m['debiased_rmse'])} | "
            f"{format_stat_m(m['bias'], signed=True)} | {format_stat_m(m['abs_bias'])} | "
            f"{format_ratio_pct(rat['bias_energy_share'])} | "
            f"{format_stat_m(m['near_mae'])} | {format_stat_m(m['mid_mae'])} | {format_stat_m(m['far_mae'])} | "
            f"{format_stat_m(m['near_bias'], signed=True)} | {format_stat_m(m['far_bias'], signed=True)} |"
        )
    lines.append("")
    return "\n".join(lines)


def render_proto_ablation_markdown(proto_ablation: dict[str, object]) -> str:
    lines: list[str] = [
        "# `audio_ProtoKernelNet` 四组件 Leave-One-Out 正交消融汇总（`100%` vs `12.5%`）",
        "",
        "| 范围 | 密度 (`stride`) | 消融配置 | n | MAE (`m`) | RMSE (`m`) | Debiased RMSE (`m`) | |Bias| (`m`) | P95 (`m`) | ΔMAE vs Full | 12.5% vs 100% 退化 | 超额退化 ΔΔMAE |",
        "|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for row in proto_ablation["rows"]:
        m = row["metrics"]
        lines.append(
            f"| {row['scope']} | {row['nominal_ratio']} (`s={row['stride']}`) | `{row['label']}` | "
            f"{row['n']} | {format_stat_m(m['mae'])} | {format_stat_m(m['rmse'])} | "
            f"{format_stat_m(m['debiased_rmse'])} | {format_stat_m(m['abs_bias'])} | "
            f"{format_stat_m(m['p95_abs'])} | "
            f"{format_stat_m(row['delta_mae_vs_full'], signed=True)} | "
            f"{format_stat_m(row['degradation_mae_12p5_vs_100'], signed=True)} | "
            f"{format_stat_m(row['excess_degradation_mae_vs_full'], signed=True)} |"
        )
    lines.append("")
    return "\n".join(lines)


def render_batch_sensitivity_markdown(batch_sens: dict[str, object]) -> str:
    lines: list[str] = [
        "# 小样本梯度步数 / 批大小敏感性全量诊断汇总（`batch_size = 16` vs `batch_size = 64`）",
        "",
        "| 范围 | 密度 (`stride`) | 模型 | 窗数 (`steps@64 -> steps@16`) | `bs=64` MAE (`m`) | `bs=16` MAE (`m`) | `bs=16 - bs=64` ΔMAE | `bs=64` RMSE (`m`) | `bs=16` RMSE (`m`) | `bs=16 - bs=64` ΔRMSE |",
        "|---|---|---|---|---:|---:|---:|---:|---:|---:|",
    ]
    for row in batch_sens["rows"]:
        m16 = row["metrics_bs16"]
        m64 = row["metrics_bs64"]
        if row["train_windows"] is not None:
            win_info = f"{row['train_windows']} ({row['steps_per_epoch_bs64']} -> {row['steps_per_epoch_bs16']})"
        else:
            win_info = "—"
        lines.append(
            f"| {row['scope']} | {row['nominal_ratio']} (`s={row['stride']}`) | `{row['display_label']}` | "
            f"{win_info} | "
            f"{format_stat_m(m64['mae']) if m64 else '—'} | "
            f"{format_stat_m(m16['mae'])} | "
            f"{format_stat_m(row['delta_mae_bs16_minus_bs64'], signed=True)} | "
            f"{format_stat_m(m64['rmse']) if m64 else '—'} | "
            f"{format_stat_m(m16['rmse'])} | "
            f"{format_stat_m(row['delta_rmse_bs16_minus_bs64'], signed=True)} |"
        )
    lines.append("")
    return "\n".join(lines)


def _flatten_slot_metrics_csv(slots: list[dict[str, object]]) -> tuple[list[dict[str, object]], list[str]]:
    columns = [
        "run_id",
        "topic",
        "part",
        "group",
        "quadrant",
        "method",
        "network",
        "model",
        "variant",
        "family",
        "grnn_mode",
        "seed",
        "stride",
        "nominal_ratio",
        "batch_size",
        "epochs",
        "parameter_count",
        "train_or_ref_windows",
        "val_windows",
        "test_samples",
        "near_samples",
        "mid_samples",
        "far_samples",
        "mae_m",
        "rmse_m",
        "debiased_rmse_m",
        "bias_m",
        "abs_bias_m",
        "bias_energy_share",
        "p95_abs_m",
        "max_error_m",
        "mape_pct",
        "near_mae_m",
        "mid_mae_m",
        "far_mae_m",
        "near_bias_m",
        "mid_bias_m",
        "far_bias_m",
        "source_sha256",
        "config_sha256",
        "test_indices_sha256",
    ]
    out: list[dict[str, object]] = []
    for s in slots:
        out.append({col: s.get(col) for col in columns})
    return out, columns


def _flatten_main_matrix_csv(main_matrix: dict[str, object]) -> tuple[list[dict[str, object]], list[str]]:
    slope_lookup = {
        (str(r["scope"]), str(r["curve_id"])): r["mae_degradation_slope_per_halving"]
        for r in main_matrix["degradation_summary"]
    }
    retention_lookup = {
        (str(r["scope"]), str(r["curve_id"])): r["mae_ratio_12p5_over_100"]
        for r in main_matrix["degradation_summary"]
    }
    columns = [
        "scope",
        "method",
        "network",
        "variant",
        "curve_id",
        "display_label",
        "family",
        "grnn_mode",
        "same_budget_as_neural",
        "batch_size",
        "stride",
        "nominal_ratio",
        "train_or_ref_windows",
        "n",
        "seeds",
    ]
    for mkey in METRIC_KEYS:
        columns.extend([f"{mkey}_m_mean", f"{mkey}_m_sd"])
    for rkey in RATIO_METRIC_KEYS:
        columns.extend([f"{rkey}_mean", f"{rkey}_sd"])
    columns.extend(
        [
            "delta_mae_vs_100pct_m_mean",
            "delta_mae_vs_100pct_m_sd",
            "delta_rmse_vs_100pct_m_mean",
            "delta_rmse_vs_100pct_m_sd",
            "delta_mae_vs_freq_resnet_m_mean",
            "delta_mae_vs_conformer_ld_m_mean",
            "delta_mae_vs_proto_kernel_m_mean",
            "delta_mae_vs_bridge_a_m_mean",
            "delta_mae_vs_bridge_a_same_bs_m_mean",
            "delta_mae_vs_cproto_full_m_mean",
            "mae_degradation_slope_m_per_halving_mean",
            "mae_degradation_slope_m_per_halving_sd",
            "mae_ratio_12p5_over_100",
            "run_ids",
        ]
    )

    out: list[dict[str, object]] = []
    for row in main_matrix["rows"]:
        m = row["metrics"]
        rat = row["ratios"]
        dm = row["delta_mae_vs_100pct"]
        dr = row["delta_rmse_vs_100pct"]
        d_fr = row["delta_mae_vs_freq_resnet"]
        d_cl = row["delta_mae_vs_conformer_ld"]
        d_pk = row["delta_mae_vs_proto_kernel"]
        d_ba = row["delta_mae_vs_bridge_a"]
        d_ba_bs = row["delta_mae_vs_bridge_a_same_bs"]
        d_cp = row["delta_mae_vs_cproto_full"]
        slp = slope_lookup.get((str(row["scope"]), str(row["curve_id"])))
        ret = retention_lookup.get((str(row["scope"]), str(row["curve_id"])))
        flat: dict[str, object] = {
            "scope": row["scope"],
            "method": row["method"],
            "network": row["network"],
            "variant": row["variant"],
            "curve_id": row["curve_id"],
            "display_label": row["display_label"],
            "family": row["family"],
            "grnn_mode": row["grnn_mode"],
            "same_budget_as_neural": row["same_budget_as_neural"],
            "batch_size": row["batch_size"],
            "stride": row["stride"],
            "nominal_ratio": row["nominal_ratio"],
            "train_or_ref_windows": row["train_or_ref_windows"],
            "n": row["n"],
            "seeds": row["seeds"],
            "delta_mae_vs_100pct_m_mean": dm["mean_m"] if dm else None,
            "delta_mae_vs_100pct_m_sd": dm["sd_m"] if dm else None,
            "delta_rmse_vs_100pct_m_mean": dr["mean_m"] if dr else None,
            "delta_rmse_vs_100pct_m_sd": dr["sd_m"] if dr else None,
            "delta_mae_vs_freq_resnet_m_mean": d_fr["mean_m"] if d_fr else None,
            "delta_mae_vs_conformer_ld_m_mean": d_cl["mean_m"] if d_cl else None,
            "delta_mae_vs_proto_kernel_m_mean": d_pk["mean_m"] if d_pk else None,
            "delta_mae_vs_bridge_a_m_mean": d_ba["mean_m"] if d_ba else None,
            "delta_mae_vs_bridge_a_same_bs_m_mean": d_ba_bs["mean_m"] if d_ba_bs else None,
            "delta_mae_vs_cproto_full_m_mean": d_cp["mean_m"] if d_cp else None,
            "mae_degradation_slope_m_per_halving_mean": slp["mean_m"] if slp else None,
            "mae_degradation_slope_m_per_halving_sd": slp["sd_m"] if slp else None,
            "mae_ratio_12p5_over_100": ret,
            "run_ids": row["run_ids"],
        }
        for mkey in METRIC_KEYS:
            flat[f"{mkey}_m_mean"] = m[mkey]["mean_m"]
            flat[f"{mkey}_m_sd"] = m[mkey]["sd_m"]
        for rkey in RATIO_METRIC_KEYS:
            flat[f"{rkey}_mean"] = rat[rkey]["mean"]
            flat[f"{rkey}_sd"] = rat[rkey]["sd"]
        out.append(flat)
    return out, columns


def _flatten_bridge_a_csv(bridge_a: dict[str, object]) -> tuple[list[dict[str, object]], list[str]]:
    columns = [
        "scope",
        "method",
        "variant",
        "display_label",
        "batch_size",
        "stride",
        "nominal_ratio",
        "train_windows",
        "steps_per_epoch",
        "n",
        "seeds",
        "bproto_full_mae_m_mean",
        "bproto_full_mae_m_sd",
        "bridge_a_mae_m_mean",
        "bridge_a_mae_m_sd",
        "proto_kernel_mae_m_mean",
        "cproto_full_mae_m_mean",
        "conformer_ld_mae_m_mean",
        "delta_mae_bproto_minus_bridge_m_mean",
        "delta_mae_bproto_minus_bridge_m_sd",
        "delta_mae_bproto_minus_bridge_bs64_m_mean",
        "delta_mae_bridge_minus_proto_m_mean",
        "delta_mae_cproto_minus_bridge_m_mean",
        "delta_mae_bridge_minus_conformer_ld_m_mean",
        "delta_mae_bproto_bs16_minus_bs64_m_mean",
        "delta_mae_bproto_bs16_minus_bs64_m_sd",
        "delta_mae_bridge_bs16_minus_bs64_m_mean",
        "delta_mae_bridge_bs16_minus_bs64_m_sd",
        "run_ids",
    ]
    out: list[dict[str, object]] = []
    for row in bridge_a["rows"]:
        m_bp = row["metrics_bproto_full"]
        m_ba = row["metrics_bridge_a"]
        m_pr = row["metrics_proto_kernel"]
        m_cp = row["metrics_cproto_full"]
        m_cl = row["metrics_conformer_ld"]
        d_bpb = row["delta_mae_bproto_minus_bridge"]
        d_bpb64 = row["delta_mae_bproto_minus_bridge_bs64"]
        d_bp = row["delta_mae_bridge_minus_proto"]
        d_cb = row["delta_mae_cproto_minus_bridge"]
        d_bc = row["delta_mae_bridge_minus_conformer_ld"]
        d_bp_bs = row["delta_mae_bproto_bs16_minus_bs64"]
        d_ba_bs = row["delta_mae_bridge_bs16_minus_bs64"]
        out.append(
            {
                "scope": row["scope"],
                "method": row["method"],
                "variant": row["variant"],
                "display_label": row["display_label"],
                "batch_size": row["batch_size"],
                "stride": row["stride"],
                "nominal_ratio": row["nominal_ratio"],
                "train_windows": row["train_windows"],
                "steps_per_epoch": row["steps_per_epoch"],
                "n": row["n"],
                "seeds": row["seeds"],
                "bproto_full_mae_m_mean": m_bp["mae"]["mean_m"] if m_bp else None,
                "bproto_full_mae_m_sd": m_bp["mae"]["sd_m"] if m_bp else None,
                "bridge_a_mae_m_mean": m_ba["mae"]["mean_m"] if m_ba else None,
                "bridge_a_mae_m_sd": m_ba["mae"]["sd_m"] if m_ba else None,
                "proto_kernel_mae_m_mean": m_pr["mae"]["mean_m"] if m_pr else None,
                "cproto_full_mae_m_mean": m_cp["mae"]["mean_m"] if m_cp else None,
                "conformer_ld_mae_m_mean": m_cl["mae"]["mean_m"] if m_cl else None,
                "delta_mae_bproto_minus_bridge_m_mean": d_bpb["mean_m"] if d_bpb else None,
                "delta_mae_bproto_minus_bridge_m_sd": d_bpb["sd_m"] if d_bpb else None,
                "delta_mae_bproto_minus_bridge_bs64_m_mean": d_bpb64["mean_m"] if d_bpb64 else None,
                "delta_mae_bridge_minus_proto_m_mean": d_bp["mean_m"] if d_bp else None,
                "delta_mae_cproto_minus_bridge_m_mean": d_cb["mean_m"] if d_cb else None,
                "delta_mae_bridge_minus_conformer_ld_m_mean": d_bc["mean_m"] if d_bc else None,
                "delta_mae_bproto_bs16_minus_bs64_m_mean": d_bp_bs["mean_m"] if d_bp_bs else None,
                "delta_mae_bproto_bs16_minus_bs64_m_sd": d_bp_bs["sd_m"] if d_bp_bs else None,
                "delta_mae_bridge_bs16_minus_bs64_m_mean": d_ba_bs["mean_m"] if d_ba_bs else None,
                "delta_mae_bridge_bs16_minus_bs64_m_sd": d_ba_bs["sd_m"] if d_ba_bs else None,
                "run_ids": row["run_ids"],
            }
        )
    return out, columns


def _flatten_loo_ablation_csv(ablation: dict[str, object]) -> tuple[list[dict[str, object]], list[str]]:
    columns = [
        "scope",
        "method",
        "variant",
        "label",
        "stride",
        "nominal_ratio",
        "batch_size",
        "train_windows",
        "n",
        "seeds",
        "mae_m_mean",
        "mae_m_sd",
        "rmse_m_mean",
        "rmse_m_sd",
        "debiased_rmse_m_mean",
        "debiased_rmse_m_sd",
        "bias_m_mean",
        "abs_bias_m_mean",
        "abs_bias_m_sd",
        "bias_energy_share_mean",
        "p95_abs_m_mean",
        "p95_abs_m_sd",
        "near_mae_m_mean",
        "mid_mae_m_mean",
        "far_mae_m_mean",
        "delta_mae_vs_full_m_mean",
        "delta_mae_vs_full_m_sd",
        "delta_mae_vs_bridge_a_m_mean",
        "delta_mae_vs_bridge_a_m_sd",
        "delta_rmse_vs_full_m_mean",
        "delta_rmse_vs_full_m_sd",
        "delta_debiased_rmse_vs_full_m_mean",
        "delta_abs_bias_vs_full_m_mean",
        "delta_abs_bias_vs_full_m_sd",
        "delta_p95_abs_vs_full_m_mean",
        "degradation_mae_12p5_vs_100_m_mean",
        "degradation_mae_12p5_vs_100_m_sd",
        "excess_degradation_mae_vs_full_m_mean",
        "excess_degradation_mae_vs_full_m_sd",
        "run_ids",
    ]
    out: list[dict[str, object]] = []
    for row in ablation["rows"]:
        m = row["metrics"]
        rat = row["ratios"]
        dm = row["delta_mae_vs_full"]
        dba = row.get("delta_mae_vs_bridge_a")
        dr = row["delta_rmse_vs_full"]
        dd = row["delta_debiased_rmse_vs_full"]
        dab = row["delta_abs_bias_vs_full"]
        dp = row["delta_p95_abs_vs_full"]
        deg = row["degradation_mae_12p5_vs_100"]
        ex = row["excess_degradation_mae_vs_full"]
        out.append(
            {
                "scope": row["scope"],
                "method": row["method"],
                "variant": row["variant"],
                "label": row["label"],
                "stride": row["stride"],
                "nominal_ratio": row["nominal_ratio"],
                "batch_size": row["batch_size"],
                "train_windows": row["train_windows"],
                "n": row["n"],
                "seeds": row["seeds"],
                "mae_m_mean": m["mae"]["mean_m"],
                "mae_m_sd": m["mae"]["sd_m"],
                "rmse_m_mean": m["rmse"]["mean_m"],
                "rmse_m_sd": m["rmse"]["sd_m"],
                "debiased_rmse_m_mean": m["debiased_rmse"]["mean_m"],
                "debiased_rmse_m_sd": m["debiased_rmse"]["sd_m"],
                "bias_m_mean": m["bias"]["mean_m"],
                "abs_bias_m_mean": m["abs_bias"]["mean_m"],
                "abs_bias_m_sd": m["abs_bias"]["sd_m"],
                "bias_energy_share_mean": rat["bias_energy_share"]["mean"],
                "p95_abs_m_mean": m["p95_abs"]["mean_m"],
                "p95_abs_m_sd": m["p95_abs"]["sd_m"],
                "near_mae_m_mean": m["near_mae"]["mean_m"],
                "mid_mae_m_mean": m["mid_mae"]["mean_m"],
                "far_mae_m_mean": m["far_mae"]["mean_m"],
                "delta_mae_vs_full_m_mean": dm["mean_m"] if dm else None,
                "delta_mae_vs_full_m_sd": dm["sd_m"] if dm else None,
                "delta_mae_vs_bridge_a_m_mean": dba["mean_m"] if dba else None,
                "delta_mae_vs_bridge_a_m_sd": dba["sd_m"] if dba else None,
                "delta_rmse_vs_full_m_mean": dr["mean_m"] if dr else None,
                "delta_rmse_vs_full_m_sd": dr["sd_m"] if dr else None,
                "delta_debiased_rmse_vs_full_m_mean": dd["mean_m"] if dd else None,
                "delta_abs_bias_vs_full_m_mean": dab["mean_m"] if dab else None,
                "delta_abs_bias_vs_full_m_sd": dab["sd_m"] if dab else None,
                "delta_p95_abs_vs_full_m_mean": dp["mean_m"] if dp else None,
                "degradation_mae_12p5_vs_100_m_mean": deg["mean_m"] if deg else None,
                "degradation_mae_12p5_vs_100_m_sd": deg["sd_m"] if deg else None,
                "excess_degradation_mae_vs_full_m_mean": ex["mean_m"] if ex else None,
                "excess_degradation_mae_vs_full_m_sd": ex["sd_m"] if ex else None,
                "run_ids": row["run_ids"],
            }
        )
    return out, columns


def _flatten_renorm_factorial_csv(
    renorm_factorial: dict[str, object],
) -> tuple[list[dict[str, object]], list[str]]:
    columns = [
        "scope",
        "method",
        "stride",
        "nominal_ratio",
        "train_windows",
        "steps_per_epoch_bs64",
        "steps_per_epoch_bs16",
        "complete_2x2",
        "batchnorm_bs64_mae_m_mean",
        "batchnorm_bs64_mae_m_sd",
        "batchnorm_bs16_mae_m_mean",
        "batchnorm_bs16_mae_m_sd",
        "renorm_bs64_mae_m_mean",
        "renorm_bs64_mae_m_sd",
        "renorm_bs16_mae_m_mean",
        "renorm_bs16_mae_m_sd",
        "bridge_a_bs64_mae_m_mean",
        "bridge_a_bs64_mae_m_sd",
        "bridge_a_bs16_mae_m_mean",
        "bridge_a_bs16_mae_m_sd",
        "delta_mae_batchnorm_bs16_minus_bs64_m_mean",
        "delta_mae_batchnorm_bs16_minus_bs64_m_sd",
        "delta_mae_renorm_bs16_minus_bs64_m_mean",
        "delta_mae_renorm_bs16_minus_bs64_m_sd",
        "delta_mae_bridge_a_bs16_minus_bs64_m_mean",
        "delta_mae_bridge_a_bs16_minus_bs64_m_sd",
        "effect_mae_renorm_at_bs64_m_mean",
        "effect_mae_renorm_at_bs64_m_sd",
        "effect_mae_renorm_at_bs16_m_mean",
        "effect_mae_renorm_at_bs16_m_sd",
        "effect_mae_renorm_vs_bridge_a_at_bs16_m_mean",
        "main_effect_mae_renorm_m_mean",
        "main_effect_mae_renorm_m_sd",
        "main_effect_mae_bs16_minus_bs64_m_mean",
        "main_effect_mae_bs16_minus_bs64_m_sd",
        "interaction_I_mae_m_mean",
        "interaction_I_mae_m_sd",
        "interaction_I_rmse_m_mean",
        "interaction_I_rmse_m_sd",
        "run_ids",
    ]
    out: list[dict[str, object]] = []
    for row in renorm_factorial["rows"]:
        bn64 = row["batchnorm_bs64"]
        bn16 = row["batchnorm_bs16"]
        rn64 = row["renorm_bs64"]
        rn16 = row["renorm_bs16"]
        ba64 = row["bridge_a_bs64"]
        ba16 = row["bridge_a_bs16"]
        d_bn = row["delta_mae_batchnorm_bs16_minus_bs64"]
        d_rn = row["delta_mae_renorm_bs16_minus_bs64"]
        d_ba = row["delta_mae_bridge_a_bs16_minus_bs64"]
        e_64 = row["effect_mae_renorm_at_bs64"]
        e_16 = row["effect_mae_renorm_at_bs16"]
        e_ba16 = row["effect_mae_renorm_vs_bridge_a_at_bs16"]
        me_r = row["main_effect_mae_renorm"]
        me_b = row["main_effect_mae_bs16_minus_bs64"]
        i_mae = row["interaction_I_mae"]
        i_rmse = row["interaction_I_rmse"]
        out.append(
            {
                "scope": row["scope"],
                "method": row["method"],
                "stride": row["stride"],
                "nominal_ratio": row["nominal_ratio"],
                "train_windows": row["train_windows"],
                "steps_per_epoch_bs64": row["steps_per_epoch_bs64"],
                "steps_per_epoch_bs16": row["steps_per_epoch_bs16"],
                "complete_2x2": row["complete_2x2"],
                "batchnorm_bs64_mae_m_mean": bn64["mae"]["mean_m"] if bn64 else None,
                "batchnorm_bs64_mae_m_sd": bn64["mae"]["sd_m"] if bn64 else None,
                "batchnorm_bs16_mae_m_mean": bn16["mae"]["mean_m"] if bn16 else None,
                "batchnorm_bs16_mae_m_sd": bn16["mae"]["sd_m"] if bn16 else None,
                "renorm_bs64_mae_m_mean": rn64["mae"]["mean_m"] if rn64 else None,
                "renorm_bs64_mae_m_sd": rn64["mae"]["sd_m"] if rn64 else None,
                "renorm_bs16_mae_m_mean": rn16["mae"]["mean_m"] if rn16 else None,
                "renorm_bs16_mae_m_sd": rn16["mae"]["sd_m"] if rn16 else None,
                "bridge_a_bs64_mae_m_mean": ba64["mae"]["mean_m"] if ba64 else None,
                "bridge_a_bs64_mae_m_sd": ba64["mae"]["sd_m"] if ba64 else None,
                "bridge_a_bs16_mae_m_mean": ba16["mae"]["mean_m"] if ba16 else None,
                "bridge_a_bs16_mae_m_sd": ba16["mae"]["sd_m"] if ba16 else None,
                "delta_mae_batchnorm_bs16_minus_bs64_m_mean": d_bn["mean_m"] if d_bn else None,
                "delta_mae_batchnorm_bs16_minus_bs64_m_sd": d_bn["sd_m"] if d_bn else None,
                "delta_mae_renorm_bs16_minus_bs64_m_mean": d_rn["mean_m"] if d_rn else None,
                "delta_mae_renorm_bs16_minus_bs64_m_sd": d_rn["sd_m"] if d_rn else None,
                "delta_mae_bridge_a_bs16_minus_bs64_m_mean": d_ba["mean_m"] if d_ba else None,
                "delta_mae_bridge_a_bs16_minus_bs64_m_sd": d_ba["sd_m"] if d_ba else None,
                "effect_mae_renorm_at_bs64_m_mean": e_64["mean_m"] if e_64 else None,
                "effect_mae_renorm_at_bs64_m_sd": e_64["sd_m"] if e_64 else None,
                "effect_mae_renorm_at_bs16_m_mean": e_16["mean_m"] if e_16 else None,
                "effect_mae_renorm_at_bs16_m_sd": e_16["sd_m"] if e_16 else None,
                "effect_mae_renorm_vs_bridge_a_at_bs16_m_mean": e_ba16["mean_m"] if e_ba16 else None,
                "main_effect_mae_renorm_m_mean": me_r["mean_m"] if me_r else None,
                "main_effect_mae_renorm_m_sd": me_r["sd_m"] if me_r else None,
                "main_effect_mae_bs16_minus_bs64_m_mean": me_b["mean_m"] if me_b else None,
                "main_effect_mae_bs16_minus_bs64_m_sd": me_b["sd_m"] if me_b else None,
                "interaction_I_mae_m_mean": i_mae["mean_m"] if i_mae else None,
                "interaction_I_mae_m_sd": i_mae["sd_m"] if i_mae else None,
                "interaction_I_rmse_m_mean": i_rmse["mean_m"] if i_rmse else None,
                "interaction_I_rmse_m_sd": i_rmse["sd_m"] if i_rmse else None,
                "run_ids": row["run_ids"],
            }
        )
    return out, columns


def _flatten_ablation_matrix_csv(
    bproto_ablation: dict[str, object],
    renorm_factorial: dict[str, object],
) -> tuple[list[dict[str, object]], list[str]]:
    loo_rows, loo_cols = _flatten_loo_ablation_csv(bproto_ablation)
    fac_rows, fac_cols = _flatten_renorm_factorial_csv(renorm_factorial)
    all_cols = ["section"]
    for col in loo_cols + fac_cols:
        if col not in all_cols:
            all_cols.append(col)
    combined: list[dict[str, object]] = []
    for r in loo_rows:
        row_copy = dict(r)
        row_copy["section"] = "PartB_LOO"
        combined.append(row_copy)
    for r in fac_rows:
        row_copy = dict(r)
        row_copy["section"] = "PartC_RenormFactorial"
        combined.append(row_copy)
    return combined, all_cols


def _flatten_memory_rnc_factorial_csv(
    memory_factorial: dict[str, object],
) -> tuple[list[dict[str, object]], list[str]]:
    columns = [
        "scope",
        "method",
        "stride",
        "nominal_ratio",
        "train_windows",
        "steps_per_epoch_bs64",
        "steps_per_epoch_bs16",
        "complete_2x2",
        "inbatch_bs64_mae_m_mean",
        "inbatch_bs64_mae_m_sd",
        "inbatch_bs16_mae_m_mean",
        "inbatch_bs16_mae_m_sd",
        "memrnc_bs64_mae_m_mean",
        "memrnc_bs64_mae_m_sd",
        "memrnc_bs16_mae_m_mean",
        "memrnc_bs16_mae_m_sd",
        "bridge_a_bs64_mae_m_mean",
        "bridge_a_bs64_mae_m_sd",
        "bridge_a_bs16_mae_m_mean",
        "bridge_a_bs16_mae_m_sd",
        "delta_mae_inbatch_bs16_minus_bs64_m_mean",
        "delta_mae_inbatch_bs16_minus_bs64_m_sd",
        "delta_mae_memrnc_bs16_minus_bs64_m_mean",
        "delta_mae_memrnc_bs16_minus_bs64_m_sd",
        "delta_mae_bridge_a_bs16_minus_bs64_m_mean",
        "delta_mae_bridge_a_bs16_minus_bs64_m_sd",
        "effect_mae_memrnc_at_bs64_m_mean",
        "effect_mae_memrnc_at_bs64_m_sd",
        "effect_mae_memrnc_at_bs16_m_mean",
        "effect_mae_memrnc_at_bs16_m_sd",
        "main_effect_mae_memrnc_m_mean",
        "main_effect_mae_memrnc_m_sd",
        "main_effect_mae_bs16_minus_bs64_m_mean",
        "main_effect_mae_bs16_minus_bs64_m_sd",
        "interaction_I_mae_m_mean",
        "interaction_I_mae_m_sd",
        "interaction_I_rmse_m_mean",
        "interaction_I_rmse_m_sd",
        "run_ids",
    ]
    out: list[dict[str, object]] = []
    for row in memory_factorial["rows"]:
        ib64 = row["inbatch_bs64"]
        ib16 = row["inbatch_bs16"]
        mr64 = row["memrnc_bs64"]
        mr16 = row["memrnc_bs16"]
        ba64 = row["bridge_a_bs64"]
        ba16 = row["bridge_a_bs16"]
        d_ib = row["delta_mae_inbatch_bs16_minus_bs64"]
        d_mr = row["delta_mae_memrnc_bs16_minus_bs64"]
        d_ba = row["delta_mae_bridge_a_bs16_minus_bs64"]
        e_64 = row["effect_mae_memrnc_at_bs64"]
        e_16 = row["effect_mae_memrnc_at_bs16"]
        me_m = row["main_effect_mae_memrnc"]
        me_b = row["main_effect_mae_bs16_minus_bs64"]
        i_mae = row["interaction_I_mae"]
        i_rmse = row["interaction_I_rmse"]
        out.append(
            {
                "scope": row["scope"],
                "method": row["method"],
                "stride": row["stride"],
                "nominal_ratio": row["nominal_ratio"],
                "train_windows": row["train_windows"],
                "steps_per_epoch_bs64": row["steps_per_epoch_bs64"],
                "steps_per_epoch_bs16": row["steps_per_epoch_bs16"],
                "complete_2x2": row["complete_2x2"],
                "inbatch_bs64_mae_m_mean": ib64["mae"]["mean_m"] if ib64 else None,
                "inbatch_bs64_mae_m_sd": ib64["mae"]["sd_m"] if ib64 else None,
                "inbatch_bs16_mae_m_mean": ib16["mae"]["mean_m"] if ib16 else None,
                "inbatch_bs16_mae_m_sd": ib16["mae"]["sd_m"] if ib16 else None,
                "memrnc_bs64_mae_m_mean": mr64["mae"]["mean_m"] if mr64 else None,
                "memrnc_bs64_mae_m_sd": mr64["mae"]["sd_m"] if mr64 else None,
                "memrnc_bs16_mae_m_mean": mr16["mae"]["mean_m"] if mr16 else None,
                "memrnc_bs16_mae_m_sd": mr16["mae"]["sd_m"] if mr16 else None,
                "bridge_a_bs64_mae_m_mean": ba64["mae"]["mean_m"] if ba64 else None,
                "bridge_a_bs64_mae_m_sd": ba64["mae"]["sd_m"] if ba64 else None,
                "bridge_a_bs16_mae_m_mean": ba16["mae"]["mean_m"] if ba16 else None,
                "bridge_a_bs16_mae_m_sd": ba16["mae"]["sd_m"] if ba16 else None,
                "delta_mae_inbatch_bs16_minus_bs64_m_mean": d_ib["mean_m"] if d_ib else None,
                "delta_mae_inbatch_bs16_minus_bs64_m_sd": d_ib["sd_m"] if d_ib else None,
                "delta_mae_memrnc_bs16_minus_bs64_m_mean": d_mr["mean_m"] if d_mr else None,
                "delta_mae_memrnc_bs16_minus_bs64_m_sd": d_mr["sd_m"] if d_mr else None,
                "delta_mae_bridge_a_bs16_minus_bs64_m_mean": d_ba["mean_m"] if d_ba else None,
                "delta_mae_bridge_a_bs16_minus_bs64_m_sd": d_ba["sd_m"] if d_ba else None,
                "effect_mae_memrnc_at_bs64_m_mean": e_64["mean_m"] if e_64 else None,
                "effect_mae_memrnc_at_bs64_m_sd": e_64["sd_m"] if e_64 else None,
                "effect_mae_memrnc_at_bs16_m_mean": e_16["mean_m"] if e_16 else None,
                "effect_mae_memrnc_at_bs16_m_sd": e_16["sd_m"] if e_16 else None,
                "main_effect_mae_memrnc_m_mean": me_m["mean_m"] if me_m else None,
                "main_effect_mae_memrnc_m_sd": me_m["sd_m"] if me_m else None,
                "main_effect_mae_bs16_minus_bs64_m_mean": me_b["mean_m"] if me_b else None,
                "main_effect_mae_bs16_minus_bs64_m_sd": me_b["sd_m"] if me_b else None,
                "interaction_I_mae_m_mean": i_mae["mean_m"] if i_mae else None,
                "interaction_I_mae_m_sd": i_mae["sd_m"] if i_mae else None,
                "interaction_I_rmse_m_mean": i_rmse["mean_m"] if i_rmse else None,
                "interaction_I_rmse_m_sd": i_rmse["sd_m"] if i_rmse else None,
                "run_ids": row["run_ids"],
            }
        )
    return out, columns


def _flatten_boundary_bias_csv(boundary_bias: dict[str, object]) -> tuple[list[dict[str, object]], list[str]]:
    columns = [
        "scope",
        "method",
        "network",
        "variant",
        "display_label",
        "family",
        "batch_size",
        "stride",
        "nominal_ratio",
        "n",
        "seeds",
        "mae_m_mean",
        "rmse_m_mean",
        "debiased_rmse_m_mean",
        "bias_m_mean",
        "abs_bias_m_mean",
        "abs_bias_m_sd",
        "bias_energy_share_mean",
        "bias_energy_share_sd",
        "p95_abs_m_mean",
        "near_mae_m_mean",
        "near_rmse_m_mean",
        "near_debiased_rmse_m_mean",
        "near_bias_m_mean",
        "near_abs_bias_m_mean",
        "near_bias_energy_share_mean",
        "mid_mae_m_mean",
        "mid_rmse_m_mean",
        "mid_debiased_rmse_m_mean",
        "mid_bias_m_mean",
        "mid_abs_bias_m_mean",
        "mid_bias_energy_share_mean",
        "far_mae_m_mean",
        "far_rmse_m_mean",
        "far_debiased_rmse_m_mean",
        "far_bias_m_mean",
        "far_abs_bias_m_mean",
        "far_bias_energy_share_mean",
        "delta_abs_bias_vs_bridge_a_m_mean",
        "delta_abs_bias_vs_bproto_full_m_mean",
        "run_ids",
    ]
    out: list[dict[str, object]] = []
    for row in boundary_bias["rows"]:
        m = row["metrics"]
        rat = row["ratios"]
        d_ba = row["delta_abs_bias_vs_bridge_a"]
        d_bp = row["delta_abs_bias_vs_bproto_full"]
        out.append(
            {
                "scope": row["scope"],
                "method": row["method"],
                "network": row["network"],
                "variant": row["variant"],
                "display_label": row["display_label"],
                "family": row["family"],
                "batch_size": row["batch_size"],
                "stride": row["stride"],
                "nominal_ratio": row["nominal_ratio"],
                "n": row["n"],
                "seeds": row["seeds"],
                "mae_m_mean": m["mae"]["mean_m"],
                "rmse_m_mean": m["rmse"]["mean_m"],
                "debiased_rmse_m_mean": m["debiased_rmse"]["mean_m"],
                "bias_m_mean": m["bias"]["mean_m"],
                "abs_bias_m_mean": m["abs_bias"]["mean_m"],
                "abs_bias_m_sd": m["abs_bias"]["sd_m"],
                "bias_energy_share_mean": rat["bias_energy_share"]["mean"],
                "bias_energy_share_sd": rat["bias_energy_share"]["sd"],
                "p95_abs_m_mean": m["p95_abs"]["mean_m"],
                "near_mae_m_mean": m["near_mae"]["mean_m"],
                "near_rmse_m_mean": m["near_rmse"]["mean_m"],
                "near_debiased_rmse_m_mean": m["near_debiased_rmse"]["mean_m"],
                "near_bias_m_mean": m["near_bias"]["mean_m"],
                "near_abs_bias_m_mean": m["near_abs_bias"]["mean_m"],
                "near_bias_energy_share_mean": rat["near_bias_energy_share"]["mean"],
                "mid_mae_m_mean": m["mid_mae"]["mean_m"],
                "mid_rmse_m_mean": m["mid_rmse"]["mean_m"],
                "mid_debiased_rmse_m_mean": m["mid_debiased_rmse"]["mean_m"],
                "mid_bias_m_mean": m["mid_bias"]["mean_m"],
                "mid_abs_bias_m_mean": m["mid_abs_bias"]["mean_m"],
                "mid_bias_energy_share_mean": rat["mid_bias_energy_share"]["mean"],
                "far_mae_m_mean": m["far_mae"]["mean_m"],
                "far_rmse_m_mean": m["far_rmse"]["mean_m"],
                "far_debiased_rmse_m_mean": m["far_debiased_rmse"]["mean_m"],
                "far_bias_m_mean": m["far_bias"]["mean_m"],
                "far_abs_bias_m_mean": m["far_abs_bias"]["mean_m"],
                "far_bias_energy_share_mean": rat["far_bias_energy_share"]["mean"],
                "delta_abs_bias_vs_bridge_a_m_mean": d_ba["mean_m"] if d_ba else None,
                "delta_abs_bias_vs_bproto_full_m_mean": d_bp["mean_m"] if d_bp else None,
                "run_ids": row["run_ids"],
            }
        )
    return out, columns


def _flatten_batch_sensitivity_csv(batch_sens: dict[str, object]) -> tuple[list[dict[str, object]], list[str]]:
    columns = [
        "scope",
        "method",
        "network",
        "variant",
        "display_label",
        "stride",
        "nominal_ratio",
        "train_windows",
        "steps_per_epoch_bs64",
        "steps_per_epoch_bs16",
        "n_bs16",
        "seeds_bs16",
        "bs64_mae_m_mean",
        "bs64_mae_m_sd",
        "bs16_mae_m_mean",
        "bs16_mae_m_sd",
        "delta_mae_bs16_minus_bs64_m_mean",
        "delta_mae_bs16_minus_bs64_m_sd",
        "bs64_rmse_m_mean",
        "bs64_rmse_m_sd",
        "bs16_rmse_m_mean",
        "bs16_rmse_m_sd",
        "delta_rmse_bs16_minus_bs64_m_mean",
        "delta_rmse_bs16_minus_bs64_m_sd",
        "run_ids_bs16",
        "run_ids_bs64",
    ]
    out: list[dict[str, object]] = []
    for row in batch_sens["rows"]:
        m16 = row["metrics_bs16"]
        m64 = row["metrics_bs64"]
        dm = row["delta_mae_bs16_minus_bs64"]
        dr = row["delta_rmse_bs16_minus_bs64"]
        out.append(
            {
                "scope": row["scope"],
                "method": row["method"],
                "network": row["network"],
                "variant": row["variant"],
                "display_label": row["display_label"],
                "stride": row["stride"],
                "nominal_ratio": row["nominal_ratio"],
                "train_windows": row["train_windows"],
                "steps_per_epoch_bs64": row["steps_per_epoch_bs64"],
                "steps_per_epoch_bs16": row["steps_per_epoch_bs16"],
                "n_bs16": row["n_bs16"],
                "seeds_bs16": row["seeds_bs16"],
                "bs64_mae_m_mean": m64["mae"]["mean_m"] if m64 else None,
                "bs64_mae_m_sd": m64["mae"]["sd_m"] if m64 else None,
                "bs16_mae_m_mean": m16["mae"]["mean_m"],
                "bs16_mae_m_sd": m16["mae"]["sd_m"],
                "delta_mae_bs16_minus_bs64_m_mean": dm["mean_m"] if dm else None,
                "delta_mae_bs16_minus_bs64_m_sd": dm["sd_m"] if dm else None,
                "bs64_rmse_m_mean": m64["rmse"]["mean_m"] if m64 else None,
                "bs64_rmse_m_sd": m64["rmse"]["sd_m"] if m64 else None,
                "bs16_rmse_m_mean": m16["rmse"]["mean_m"],
                "bs16_rmse_m_sd": m16["rmse"]["sd_m"],
                "delta_rmse_bs16_minus_bs64_m_mean": dr["mean_m"] if dr else None,
                "delta_rmse_bs16_minus_bs64_m_sd": dr["sd_m"] if dr else None,
                "run_ids_bs16": row["run_ids_bs16"],
                "run_ids_bs64": row["run_ids_bs64"],
            }
        )
    return out, columns


def summarize_topic06(
    ledger_path: Path,
    output_dir: Path = DEFAULT_OUTPUT_DIR,
    *,
    project_root: Path = PROJECT,
    topic05_source_sha256: str | None = None,
    require_topic05_single_source_sha256: bool = False,
    topic06_source_sha256: str | None = None,
    require_topic06_single_source_sha256: bool = False,
    allow_multiple_topic06_sha: bool = False,
) -> dict[str, object]:
    """Audit Topic 06 / cross-topic ledger & runs and emit summary artifacts; raises ValueError on audit failure."""
    resolved_project = project_root.resolve()
    data_root = (resolved_project / "output" / "data").resolve()
    output = output_dir.resolve()
    output.mkdir(parents=True, exist_ok=True)
    existing = [name for name in ALL_OUTPUT_FILENAMES if (output / name).exists()]
    if existing:
        raise FileExistsError(f"Refusing to overwrite existing summary artifacts in {output}: {existing}")

    sources: dict[str, dict] = {}
    errors: list[dict[str, object]] = []
    ledger_raw: object = None
    normalized_slots: list[dict[str, object]] = []
    base_windows = dict(CANONICAL_BASE_TRAIN_WINDOWS)
    test_windows = dict(CANONICAL_TEST_WINDOWS)
    expected_epochs = CANONICAL_EPOCHS
    ledger_topic05_pin: str | None = None
    ledger_topic06_pin: str | None = None

    for cli_flag, cli_val in (
        ("--topic05-source-sha256", topic05_source_sha256),
        ("--topic06-source-sha256", topic06_source_sha256),
    ):
        if cli_val is not None and not re.fullmatch(r"[0-9a-f]{64}", cli_val):
            errors.append(
                {
                    "scope": "cli",
                    "error": f"ValueError: {cli_flag} must be a lowercase 64-char SHA256 hex digest",
                }
            )

    if not errors:
        try:
            ledger_raw = read_evidence_json(ledger_path, sources)
            (
                normalized_slots,
                base_windows,
                test_windows,
                expected_epochs,
                ledger_topic05_pin,
                ledger_topic06_pin,
            ) = validate_ledger(ledger_raw)
            if (
                topic05_source_sha256 is not None
                and ledger_topic05_pin is not None
                and topic05_source_sha256 != ledger_topic05_pin
            ):
                raise ValueError(
                    f"CLI --topic05-source-sha256 ({topic05_source_sha256}) disagrees with "
                    f"ledger topic05_source_sha256 ({ledger_topic05_pin})"
                )
            if (
                topic06_source_sha256 is not None
                and ledger_topic06_pin is not None
                and topic06_source_sha256 != ledger_topic06_pin
            ):
                raise ValueError(
                    f"CLI --topic06-source-sha256 ({topic06_source_sha256}) disagrees with "
                    f"ledger topic06_source_sha256 ({ledger_topic06_pin})"
                )
        except (OSError, ValueError, TypeError, KeyError) as exc:
            errors.append({"scope": "ledger", "error": f"{type(exc).__name__}: {exc}"})

    effective_topic05_pin = topic05_source_sha256 if topic05_source_sha256 is not None else ledger_topic05_pin
    effective_topic06_pin = topic06_source_sha256 if topic06_source_sha256 is not None else ledger_topic06_pin

    verified_slots: list[dict[str, object]] = []
    if not errors:
        if not data_root.is_dir():
            errors.append({"scope": "data_root", "error": f"Missing output/data directory: {data_root}"})
        else:
            for slot in normalized_slots:
                try:
                    verified_slots.append(
                        verify_slot(
                            slot,
                            data_root,
                            base_windows,
                            sources,
                            test_windows=test_windows,
                            expected_epochs=expected_epochs,
                        )
                    )
                except (OSError, ValueError, TypeError, KeyError) as exc:
                    errors.append({"scope": "slot", "slot": slot, "error": f"{type(exc).__name__}: {exc}"})

    quadrant_identities: dict[str, dict[str, object]] = {}
    budget_audit: list[dict[str, object]] = []
    steps_schedule: list[dict[str, object]] = []
    source_audit: dict[str, object] = {}
    param_audit: dict[str, object] = {}

    if not errors:
        try:
            quadrant_identities, budget_audit, steps_schedule = verify_cross_slot_consistency(
                verified_slots, base_windows
            )
        except (ValueError, TypeError, KeyError) as exc:
            errors.append({"scope": "cross_slot_consistency", "error": f"{type(exc).__name__}: {exc}"})

    if not errors:
        try:
            source_audit, param_audit = audit_source_sha256_and_parameters(
                verified_slots,
                expected_topic05_sha256=effective_topic05_pin,
                require_topic05_present=require_topic05_single_source_sha256,
                expected_topic06_sha256=effective_topic06_pin,
                require_topic06_present=require_topic06_single_source_sha256,
                allow_multiple_topic06_sha=allow_multiple_topic06_sha,
            )
        except (ValueError, TypeError, KeyError) as exc:
            errors.append({"scope": "source_or_parameter_audit", "error": f"{type(exc).__name__}: {exc}"})

    slot_budget_records = [
        {
            "run_id": r["run_id"],
            "topic": r["topic"],
            "part": r["part"],
            "quadrant": r["quadrant"],
            "method": r["method"],
            "network": r["network"],
            "variant": r["variant"],
            "group": r["group"],
            "seed": r["seed"],
            "stride": r["stride"],
            "batch_size": r["batch_size"],
            "epochs": r["epochs"],
            "parameter_count": r["parameter_count"],
            "train_or_ref_windows": r["train_or_ref_windows"],
            "expected_same_budget_windows": r["expected_same_budget_windows"],
            "test_samples": r["test_samples"],
            "near_samples": r["near_samples"],
            "mid_samples": r["mid_samples"],
            "far_samples": r["far_samples"],
            "source_sha256": r["source_sha256"],
            "test_indices_sha256": r["test_indices_sha256"],
        }
        for r in verified_slots
    ]

    if errors:
        diagnostics_fail = {
            "schema_version": 1,
            "status": "FAIL",
            "pack": DEFAULT_PACK,
            "project_root": str(resolved_project),
            "data_root": str(data_root),
            "expected_slots": len(normalized_slots),
            "verified_slots": len(verified_slots),
            "source_sha256_audit": source_audit,
            "parameter_counts": param_audit,
            "steps_per_epoch_schedule": steps_schedule,
            "quadrant_test_identities": quadrant_identities,
            "window_budget_audit": budget_audit,
            "slot_audits": slot_budget_records,
            "errors": errors,
            "sources": list(sources.values()),
        }
        write_json(output / "diagnostics.json", diagnostics_fail)
        joined = "; ".join(str(item["error"]) for item in errors)
        raise ValueError(f"Topic 06 audit failed with {len(errors)} error(s): {joined}")

    scope_map, quadrant_rows, equal_weight_rows = build_scope_cells(verified_slots)
    main_matrix = build_main_matrix(scope_map)
    bridge_a = build_bridge_a_table(scope_map)
    bproto_ablation = build_bproto_ablation(scope_map)
    renorm_factorial = build_renorm_factorial(scope_map)
    cproto_ablation = build_cproto_ablation(scope_map)
    proto_ablation = build_proto_ablation(scope_map)
    memory_factorial = build_memory_rnc_factorial(scope_map)
    boundary_bias = build_boundary_bias(scope_map)
    batch_sens = build_batch_sensitivity(scope_map)
    hypothesis_checks = build_hypothesis_checks(scope_map, bproto_ablation, renorm_factorial)

    diagnostics_pass = _strip_private(
        {
            "schema_version": 1,
            "status": "PASS",
            "pack": DEFAULT_PACK,
            "project_root": str(resolved_project),
            "data_root": str(data_root),
            "expected_slots": len(normalized_slots),
            "verified_slots": len(verified_slots),
            "source_sha256_audit": source_audit,
            "parameter_counts": param_audit,
            "steps_per_epoch_schedule": steps_schedule,
            "hypothesis_checks": hypothesis_checks,
            "quadrant_test_identities": quadrant_identities,
            "window_budget_audit": budget_audit,
            "slot_audits": slot_budget_records,
            "errors": [],
            "sources": list(sources.values()),
        }
    )
    write_json(output / "diagnostics.json", diagnostics_pass)

    clean_payload = _strip_private(
        {
            "schema_version": 1,
            "status": "PASS",
            "pack": DEFAULT_PACK,
            "created_at": datetime.now(timezone.utc).isoformat(),
            "script_sha256": sha256_bytes(Path(__file__).resolve().read_bytes()),
            "units": {
                "display": "m",
                "raw_retained": "km",
                "ratio_display": "pct (0-100) and fraction (0-1)",
                "sd_definition": "sample standard deviation across seeds (ddof=1); null when n=1",
                "range_zones_km": {
                    "near": f"< {NEAR_UPPER_KM:.2f}",
                    "mid": f"[{NEAR_UPPER_KM:.2f}, {FAR_LOWER_KM:.2f})",
                    "far": f">= {FAR_LOWER_KM:.2f}",
                },
            },
            "ledger": ledger_raw,
            "source_sha256_audit": source_audit,
            "parameter_counts": param_audit,
            "steps_per_epoch_schedule": steps_schedule,
            "hypothesis_checks": hypothesis_checks,
            "quadrant_test_identities": quadrant_identities,
            "window_budget_audit": budget_audit,
            "slots": verified_slots,
            "quadrant_summary": quadrant_rows,
            "equal_weight_summary": equal_weight_rows,
            "main_matrix": main_matrix,
            "bridge_a": bridge_a,
            "bproto_ablation": bproto_ablation,
            "renorm_factorial": renorm_factorial,
            "ablation_matrix": {
                "bproto_ablation": bproto_ablation,
                "renorm_factorial": renorm_factorial,
            },
            "range_zone_bias_matrix": boundary_bias,
            "boundary_bias": boundary_bias,
            "cproto_ablation": cproto_ablation,
            "memory_rnc_factorial": memory_factorial,
            "proto_ablation": proto_ablation,
            "batch_sensitivity": batch_sens,
            "sources": list(sources.values()),
        }
    )
    assert isinstance(clean_payload, dict)

    write_json(output / "summary.json", clean_payload)

    slot_rows, slot_cols = _flatten_slot_metrics_csv(clean_payload["slots"])
    write_csv(output / "slot_metrics.csv", slot_rows, slot_cols)

    mm_rows, mm_cols = _flatten_main_matrix_csv(clean_payload["main_matrix"])
    write_csv(output / "main_matrix.csv", mm_rows, mm_cols)
    (output / "main_matrix.md").write_text(render_main_matrix_markdown(clean_payload), encoding="utf-8")

    ab_rows, ab_cols = _flatten_ablation_matrix_csv(
        clean_payload["bproto_ablation"],
        clean_payload["renorm_factorial"],
    )
    write_csv(output / "ablation_matrix.csv", ab_rows, ab_cols)
    (output / "ablation_matrix.md").write_text(
        render_ablation_matrix_markdown(clean_payload["bproto_ablation"], clean_payload["renorm_factorial"]),
        encoding="utf-8",
    )

    bp_rows, bp_cols = _flatten_loo_ablation_csv(clean_payload["bproto_ablation"])
    write_csv(output / "bproto_ablation.csv", bp_rows, bp_cols)
    (output / "bproto_ablation.md").write_text(
        render_bproto_ablation_markdown(clean_payload["bproto_ablation"]),
        encoding="utf-8",
    )

    rf_rows, rf_cols = _flatten_renorm_factorial_csv(clean_payload["renorm_factorial"])
    write_csv(output / "renorm_factorial.csv", rf_rows, rf_cols)
    (output / "renorm_factorial.md").write_text(
        render_renorm_factorial_markdown(clean_payload["renorm_factorial"]),
        encoding="utf-8",
    )

    ba_rows, ba_cols = _flatten_bridge_a_csv(clean_payload["bridge_a"])
    write_csv(output / "bridge_a.csv", ba_rows, ba_cols)
    (output / "bridge_a.md").write_text(render_bridge_a_markdown(clean_payload["bridge_a"]), encoding="utf-8")

    bb_rows, bb_cols = _flatten_boundary_bias_csv(clean_payload["boundary_bias"])
    write_csv(output / "boundary_bias.csv", bb_rows, bb_cols)
    write_csv(output / "range_zone_bias_matrix.csv", bb_rows, bb_cols)
    bb_md = render_boundary_bias_markdown(clean_payload["boundary_bias"])
    (output / "boundary_bias.md").write_text(bb_md, encoding="utf-8")
    (output / "range_zone_bias_matrix.md").write_text(bb_md, encoding="utf-8")

    if clean_payload["cproto_ablation"]["present"]:
        cp_rows, cp_cols = _flatten_loo_ablation_csv(clean_payload["cproto_ablation"])
        write_csv(output / "cproto_ablation.csv", cp_rows, cp_cols)
        (output / "cproto_ablation.md").write_text(
            render_cproto_ablation_markdown(clean_payload["cproto_ablation"]),
            encoding="utf-8",
        )

    if clean_payload["memory_rnc_factorial"]["present"]:
        mf_rows, mf_cols = _flatten_memory_rnc_factorial_csv(clean_payload["memory_rnc_factorial"])
        write_csv(output / "memory_rnc_factorial.csv", mf_rows, mf_cols)
        (output / "memory_rnc_factorial.md").write_text(
            render_memory_rnc_factorial_markdown(clean_payload["memory_rnc_factorial"]),
            encoding="utf-8",
        )

    if clean_payload["proto_ablation"]["present"]:
        pa_rows, pa_cols = _flatten_loo_ablation_csv(clean_payload["proto_ablation"])
        write_csv(output / "proto_ablation.csv", pa_rows, pa_cols)
        (output / "proto_ablation.md").write_text(
            render_proto_ablation_markdown(clean_payload["proto_ablation"]),
            encoding="utf-8",
        )

    if clean_payload["batch_sensitivity"]["present"]:
        bs_rows, bs_cols = _flatten_batch_sensitivity_csv(clean_payload["batch_sensitivity"])
        write_csv(output / "batch_sensitivity.csv", bs_rows, bs_cols)
        (output / "batch_sensitivity.md").write_text(
            render_batch_sensitivity_markdown(clean_payload["batch_sensitivity"]),
            encoding="utf-8",
        )

    return clean_payload


# Backward-compatible alias
summarize_topic05 = summarize_topic06


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("--ledger", type=Path, required=True, help="Path to explicit Topic 06 / cross-topic JSON ledger")
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=DEFAULT_OUTPUT_DIR,
        help="Directory for structured summary outputs (default: output/data/topic06-bridge-sota-summary)",
    )
    parser.add_argument(
        "--project-root",
        type=Path,
        default=PROJECT,
        help="Repository root containing output/data/<run_id> (default: project root)",
    )
    parser.add_argument(
        "--topic05-source-sha256",
        type=str,
        default=None,
        help="Optional 64-char SHA256 digest that every Topic 05 slot must match",
    )
    parser.add_argument(
        "--require-topic05-single-source-sha256",
        action="store_true",
        help="Require >= 1 Topic 05 slot in ledger and enforce single frozen source_sha256 across all Topic 05 slots",
    )
    parser.add_argument(
        "--topic06-source-sha256",
        type=str,
        default=None,
        help="Optional 64-char SHA256 digest that every Topic 06 slot must match",
    )
    parser.add_argument(
        "--require-topic06-single-source-sha256",
        action="store_true",
        help="Require >= 1 Topic 06 slot in ledger and enforce single frozen source_sha256 across all Topic 06 slots",
    )
    parser.add_argument(
        "--allow-multiple-topic06-sha",
        action="store_true",
        default=False,
        help="Allow multiple distinct source_sha256 digests across Topic 06 slots (default: False, strict single SHA)",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_arg_parser().parse_args(argv)
    try:
        payload = summarize_topic06(
            args.ledger,
            args.output_dir,
            project_root=args.project_root,
            topic05_source_sha256=args.topic05_source_sha256,
            require_topic05_single_source_sha256=args.require_topic05_single_source_sha256,
            topic06_source_sha256=args.topic06_source_sha256,
            require_topic06_single_source_sha256=args.require_topic06_single_source_sha256,
            allow_multiple_topic06_sha=args.allow_multiple_topic06_sha,
        )
    except (OSError, ValueError, FileExistsError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1
    src_audit = payload["source_sha256_audit"]
    t_counts = src_audit["topic_slot_counts"]
    print(
        f"Verified {len(payload['slots'])} slots "
        f"(topic03={t_counts['topic03']}, topic04={t_counts['topic04']}, "
        f"topic05={t_counts['topic05']}, topic06={t_counts['topic06']}) -> {args.output_dir.resolve()}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
