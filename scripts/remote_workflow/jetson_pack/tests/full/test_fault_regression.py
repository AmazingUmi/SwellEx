#!/usr/bin/env python3
"""Topic 11 R2 — Exact-Match 68-Case Fault Injection, 31-Blindspot, 9-New-Control & Real-Batch Suite.

Lives under scripts/remote_workflow/jetson_pack/tests/full/ so it is NOT discovered
by the 240 s quick suite; executed standalone on haiqin in the frozen uv environment.

Reproduces ALL 68 cases from:
  output/data/topic11-acceptance-20261215T024812Z/recomputed/fault_injection_matrix_68.csv
PLUS 9 atomic split & auditor-hardening negative controls (N01..N09), enforcing:
  - Matched unmutated clean-control subtraction (pass_bundle_dir=True AND pass_bundle_dir=False)
  - Strict ALL-required (check_id, target_entity, reason) rule matching inside new_findings
  - Zero unrelated-entity leakage (unrelated_findings must be empty)
  - Strict interception-layer enforcement (HASH_AND_SEMANTIC_CAUGHT for unsigned,
    HASH_ONLY_INTERCEPTED for pure manifest deletion F01c, SEMANTIC_CAUGHT with
    hash_error_count==0 for all re-signed faults, PASS_AS_EXPECTED for PASS controls)
  - Row-level CSV post_check verification (F04d/e/f, F05a/c, F08a/b/c/d, F09a/b/d)
  - Full 5-probe ULP + NaN/Inf + Q3 ring-buffer functional sequence check in F14e
  - Full read-only R1 real-batch audit reconciliation + 5 hardlink differential cases (RD1..RD5)

Outputs:
  - <out_dir>/fault_regression_68.csv
  - <out_dir>/historical_blindspots_31.csv
  - <out_dir>/new_fault_regression.csv
  - <out_dir>/real_batch_findings.csv (when --real-raw-dir is given)
  - <out_dir>/case_evidence/<case_id>.json
  - <out_dir>/fault_regression_68_summary.json
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import os
from pathlib import Path
import re
import shutil
import struct
import sys
import time
from typing import Any, Callable

PROJECT_ROOT = Path(__file__).resolve().parents[5]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from scripts.remote_workflow.jetson_pack.benchmark import (  # noqa: E402
    BATCH_SCHEMA_VERSION,
    FIRST_WINDOW_CENTER_S,
    POWER_MODE_CONTRACTS,
    ROUNDS,
    SLICE_NUM_SAMPLES,
    WINDOW_COUNT,
    build_expected_keys,
    load_asset_plan,
    sha256_file,
    write_npy_v1_f32_bytes,
)
from scripts.remote_workflow.jetson_pack.analysis import summary as t11_sum  # noqa: E402
from scripts.remote_workflow.jetson_pack.analysis import plots as t11_plots  # noqa: E402


# Type alias for one atomic required rule:
# (check_id_token, required_entity_substrings_tuple, reason_token)
RuleTuple = tuple[str, tuple[str, ...], str]


# Exact structured specification for EVERY ONE of the 68 legacy cases + 9 new cases (N01..N09).
# Every rule in `required_rules` MUST match at least one finding in `new_findings`
# (mutated - matched_clean_control). Every rule in `required_mutated_rules` (used only where
# clean control intentionally shares the base check, e.g., F04e / N08) MUST match `mutated_failures`.
REQUIRED_RULES: dict[str, dict[str, Any]] = {
    # ---- F01: Missing keys & manifest removal ----
    "F01a_missing_key_unsigned": {
        "fault_id": "F01a",
        "expect_status": "FAIL",
        "expected_layer": "HASH_AND_SEMANTIC_CAUGHT",
        "target_check_id": "CHK-SEAL-MANIFEST-FILE + missing_valid_records",
        "target_config_id": "cpk_Q3_sparse",
        "target_backend": "cpu4",
        "target_record": "15W/r1/latency/cpu4/cpk_Q3_sparse",
        "allowed_config_ids": {"cpk_Q3_sparse"},
        "required_rules": [
            ("[CHK-SEAL-MANIFEST-FILE]", ("15W/records/latency/1_cpu4_cpk_Q3_sparse/attempt_1/per_window.csv",), "missing or symlinked"),
            ("missing 1 valid records", ("15W", "latency", "cpu4", "cpk_Q3_sparse"), "missing 1 valid records"),
            ("incomplete rounds", ("15W/cpu4/cpk_Q3_sparse",), "[2, 3]"),
        ],
    },
    "F01b_missing_key_resigned": {
        "fault_id": "F01b",
        "expect_status": "FAIL",
        "expected_layer": "SEMANTIC_CAUGHT",
        "target_check_id": "missing_valid_records + incomplete_rounds",
        "target_config_id": "cpk_Q3_sparse",
        "target_backend": "cpu4",
        "target_record": "15W/r1/latency/cpu4/cpk_Q3_sparse",
        "allowed_config_ids": {"cpk_Q3_sparse"},
        "required_rules": [
            ("missing 1 valid records", ("15W", "latency", "cpu4", "cpk_Q3_sparse"), "missing 1 valid records"),
            ("incomplete rounds", ("15W/cpu4/cpk_Q3_sparse",), "[2, 3]"),
        ],
    },
    "F01c_delete_results_manifest_itself": {
        "fault_id": "F01c",
        "expect_status": "FAIL",
        "expected_layer": "HASH_ONLY_INTERCEPTED",
        "target_check_id": "CHK-SEAL-MANIFEST-MISSING",
        "target_config_id": "manifest",
        "target_backend": "archive_seal",
        "target_record": "results_manifest.json+results_manifest.sha256",
        "allowed_config_ids": set(),
        "required_rules": [
            ("[CHK-SEAL-MANIFEST-MISSING]", ("results_manifest.json",), "Missing mandatory sealed"),
            ("[CHK-SEAL-MANIFEST-MISSING]", ("results_manifest.sha256",), "Missing mandatory sealed"),
        ],
    },
    "F01d_missing_fidelity_record_resigned": {
        "fault_id": "F01d",
        "expect_status": "FAIL",
        "expected_layer": "SEMANTIC_CAUGHT",
        "target_check_id": "missing_fidelity_record",
        "target_config_id": "cpk_Q3_sparse",
        "target_backend": "cpu_fp32",
        "target_record": "fidelity:cpk_Q3_sparse/cpu_fp32",
        "allowed_config_ids": {"cpk_Q3_sparse"},
        "required_rules": [
            ("missing_fidelity_record", ("fidelity:cpk_Q3_sparse/cpu_fp32",), "missing_fidelity_record"),
        ],
    },
    # ---- F02: Duplicate valid attempts & alias records ----
    "F02a_dup_valid_attempt_unsigned": {
        "fault_id": "F02a",
        "expect_status": "FAIL",
        "expected_layer": "HASH_AND_SEMANTIC_CAUGHT",
        "target_check_id": "CHK-SEAL-MANIFEST-EXTRA + CHK-DUP-ATTEMPT",
        "target_config_id": "cpk_Q3_sparse",
        "target_backend": "cpu4",
        "target_record": "15W/r1/latency/cpu4/cpk_Q3_sparse",
        "allowed_config_ids": {"cpk_Q3_sparse"},
        "required_rules": [
            ("[CHK-SEAL-MANIFEST-EXTRA]", ("15W/records/latency/1_cpu4_cpk_Q3_sparse/attempt_2",), "unlisted files on disk"),
            ("[CHK-DUP-ATTEMPT]", ("15W", "latency", "cpu4", "cpk_Q3_sparse"), "duplicate valid attempts"),
        ],
    },
    "F02b_dup_valid_attempt_resigned": {
        "fault_id": "F02b",
        "expect_status": "FAIL",
        "expected_layer": "SEMANTIC_CAUGHT",
        "target_check_id": "CHK-DUP-ATTEMPT",
        "target_config_id": "cpk_Q3_sparse",
        "target_backend": "cpu4",
        "target_record": "15W/r1/latency/cpu4/cpk_Q3_sparse",
        "allowed_config_ids": {"cpk_Q3_sparse"},
        "required_rules": [
            ("[CHK-DUP-ATTEMPT]", ("15W", "latency", "cpu4", "cpk_Q3_sparse"), "duplicate valid attempts"),
        ],
    },
    "F02c_dup_valid_hidden_dot_attempt_resigned": {
        "fault_id": "F02c",
        "expect_status": "FAIL",
        "expected_layer": "SEMANTIC_CAUGHT",
        "target_check_id": "CHK-DUP-ATTEMPT",
        "target_config_id": "cpk_Q3_sparse",
        "target_backend": "cpu4",
        "target_record": "15W/r1/latency/cpu4/cpk_Q3_sparse/.attempt_2",
        "allowed_config_ids": {"cpk_Q3_sparse"},
        "required_rules": [
            ("[CHK-DUP-ATTEMPT]", ("15W", "1_cpu4_cpk_Q3_sparse/.attempt_2"), "hidden dot-prefixed"),
        ],
    },
    "F02d_dup_fidelity_alias_record_resigned": {
        "fault_id": "F02d",
        "expect_status": "FAIL",
        "expected_layer": "SEMANTIC_CAUGHT",
        "target_check_id": "CHK-DUP-ATTEMPT",
        "target_config_id": "cpk_Q3_sparse",
        "target_backend": "cpu_fp32",
        "target_record": "fidelity:cpk_Q3_sparse/cpu_fp32",
        "allowed_config_ids": {"cpk_Q3_sparse"},
        "required_rules": [
            ("[CHK-DUP-ATTEMPT]", ("cpk_Q3_sparse", "cpu_fp32", "cpk_Q3_sparse__cpu.json"), "Duplicate fidelity records"),
        ],
    },
    # ---- F03: Window index order & source_segment_idx ----
    "F03a_lat_reversed_order_unsigned": {
        "fault_id": "F03a",
        "expect_status": "FAIL",
        "expected_layer": "HASH_AND_SEMANTIC_CAUGHT",
        "target_check_id": "CHK-SEAL-MANIFEST-HASH + SHA256 + CHK-LAT-WIN-ORDER",
        "target_config_id": "cpk_Q3_sparse",
        "target_backend": "cpu4",
        "target_record": "15W/r1/latency/cpu4/cpk_Q3_sparse",
        "allowed_config_ids": {"cpk_Q3_sparse"},
        "required_rules": [
            ("SHA256 mismatch on", ("15W/r1/latency/cpu4/cpk_Q3_sparse", "per_window.csv"), "SHA256 mismatch"),
            ("[CHK-SEAL-MANIFEST-HASH]", ("15W/records/latency/1_cpu4_cpk_Q3_sparse/attempt_1/per_window.csv",), "SHA256 mismatch"),
            ("[CHK-LAT-WIN-ORDER]", ("15W/r1/latency/cpu4/cpk_Q3_sparse",), "out of strict ascending order"),
        ],
    },
    "F03b_lat_reversed_order_resigned": {
        "fault_id": "F03b",
        "expect_status": "FAIL",
        "expected_layer": "SEMANTIC_CAUGHT",
        "target_check_id": "CHK-LAT-WIN-ORDER",
        "target_config_id": "cpk_Q3_sparse",
        "target_backend": "cpu4",
        "target_record": "15W/r1/latency/cpu4/cpk_Q3_sparse",
        "allowed_config_ids": {"cpk_Q3_sparse"},
        "required_rules": [
            ("[CHK-LAT-WIN-ORDER]", ("15W/r1/latency/cpu4/cpk_Q3_sparse",), "out of strict ascending order"),
        ],
    },
    "F03c_slow100_reversed_order_resigned": {
        "fault_id": "F03c",
        "expect_status": "FAIL",
        "expected_layer": "SEMANTIC_CAUGHT",
        "target_check_id": "CHK-LAT-WIN-ORDER",
        "target_config_id": "aca_Q3_full",
        "target_backend": "cpu1",
        "target_record": "15W/r1/latency/cpu1/aca_Q3_full",
        "allowed_config_ids": {"aca_Q3_full"},
        "required_rules": [
            ("[CHK-LAT-WIN-ORDER]", ("15W/r1/latency/cpu1/aca_Q3_full",), "100-window per_window.csv"),
        ],
    },
    "F03d_fid_swapped_rows_resigned": {
        "fault_id": "F03d",
        "expect_status": "FAIL",
        "expected_layer": "SEMANTIC_CAUGHT",
        "target_check_id": "CHK-FID-WIN-ORDER",
        "target_config_id": "cpk_Q3_sparse",
        "target_backend": "cpu_fp32",
        "target_record": "fidelity:cpk_Q3_sparse/cpu_fp32",
        "allowed_config_ids": {"cpk_Q3_sparse"},
        "required_rules": [
            ("[CHK-FID-WIN-ORDER]", ("fidelity:cpk_Q3_sparse/cpu_fp32", "cpk_Q3_sparse__cpu_fp32.csv"), "out of strict ascending order"),
        ],
    },
    "F03e_lat_dup_window_idx_resigned": {
        "fault_id": "F03e",
        "expect_status": "FAIL",
        "expected_layer": "SEMANTIC_CAUGHT",
        "target_check_id": "duplicate_window_idx",
        "target_config_id": "cpk_Q3_sparse",
        "target_backend": "cpu4",
        "target_record": "15W/r1/latency/cpu4/cpk_Q3_sparse",
        "allowed_config_ids": {"cpk_Q3_sparse"},
        "required_rules": [
            ("duplicate window_idx", ("15W/r1/latency/cpu4/cpk_Q3_sparse",), "699 unique / 700 rows"),
        ],
    },
    "F03f_fid_wrong_source_segment_idx_resigned": {
        "fault_id": "F03f",
        "expect_status": "FAIL",
        "expected_layer": "SEMANTIC_CAUGHT",
        "target_check_id": "CHK-FID-SEG-IDX",
        "target_config_id": "cpk_Q3_sparse",
        "target_backend": "cpu_fp32",
        "target_record": "fidelity:cpk_Q3_sparse/cpu_fp32",
        "allowed_config_ids": {"cpk_Q3_sparse"},
        "required_rules": [
            ("[CHK-FID-SEG-IDX]", ("fidelity:cpk_Q3_sparse/cpu_fp32",), "source_segment_idx"),
        ],
    },
    # ---- F04: Tampered predictions ----
    "F04a_lat_tampered_pred_unsigned": {
        "fault_id": "F04a",
        "expect_status": "FAIL",
        "expected_layer": "HASH_AND_SEMANTIC_CAUGHT",
        "target_check_id": "SHA256 + CHK-PRED-RECON",
        "target_config_id": "cpk_Q3_sparse",
        "target_backend": "cpu4",
        "target_record": "15W/r1/latency/cpu4/cpk_Q3_sparse",
        "allowed_config_ids": {"cpk_Q3_sparse"},
        "required_rules": [
            ("SHA256 mismatch on", ("15W/r1/latency/cpu4/cpk_Q3_sparse", "per_window.csv"), "SHA256 mismatch"),
            ("[CHK-PRED-RECON]", ("15W/r1/latency/cpu4/cpk_Q3_sparse", "cpk_Q3_sparse/cpu_fp32"), "disagrees with formal fidelity"),
        ],
    },
    "F04b_lat_tampered_pred_resigned": {
        "fault_id": "F04b",
        "expect_status": "FAIL",
        "expected_layer": "SEMANTIC_CAUGHT",
        "target_check_id": "CHK-PRED-RECON",
        "target_config_id": "cpk_Q3_sparse",
        "target_backend": "cpu4",
        "target_record": "15W/r1/latency/cpu4/cpk_Q3_sparse",
        "allowed_config_ids": {"cpk_Q3_sparse"},
        "required_rules": [
            ("[CHK-PRED-RECON]", ("15W/r1/latency/cpu4/cpk_Q3_sparse", "cpk_Q3_sparse/cpu_fp32"), "disagrees with formal fidelity"),
        ],
    },
    "F04c_pwr_tampered_and_nan_pred_resigned": {
        "fault_id": "F04c",
        "expect_status": "FAIL",
        "expected_layer": "SEMANTIC_CAUGHT",
        "target_check_id": "CHK-PRED-RECON + CHK-PRED-FINITE",
        "target_config_id": "cpk_Q3_sparse",
        "target_backend": "cpu4",
        "target_record": "15W/r1/power/cpu4/cpk_Q3_sparse",
        "allowed_config_ids": {"cpk_Q3_sparse"},
        "required_rules": [
            ("[CHK-PRED-RECON]", ("15W/r1/power/cpu4/cpk_Q3_sparse",), "sustained"),
            ("[CHK-PRED-FINITE]", ("15W/r1/power/cpu4/cpk_Q3_sparse",), "replay_1hz"),
        ],
    },
    "F04d_fid_tampered_pred_with_bundle_resigned": {
        "fault_id": "F04d",
        "expect_status": "FAIL",
        "expected_layer": "SEMANTIC_CAUGHT",
        "target_check_id": "CHK-FID-HIST-FAIL",
        "target_config_id": "cpk_Q3_sparse",
        "target_backend": "cpu_fp32",
        "target_record": "fidelity:cpk_Q3_sparse/cpu_fp32",
        "allowed_config_ids": {"cpk_Q3_sparse"},
        "required_rules": [
            ("[CHK-FID-HIST-FAIL]", ("fidelity:cpk_Q3_sparse/cpu_fp32",), "abs_delta_mae_m=10.0000"),
            ("[CHK-FID-HIST-FAIL]", ("fidelity:cpk_Q3_sparse/cpu_fp32",), "max_abs_diff_m=10.0000"),
        ],
    },
    "F04e_fid_tampered_pred_and_ref_no_bundle_resigned": {
        "fault_id": "F04e",
        "expect_status": "FAIL",
        "expected_layer": "SEMANTIC_CAUGHT",
        "target_check_id": "CHK-BUNDLE-DIR-REQUIRED + CHK-BUNDLE-HIST-MISSING + CHK-PRED-RECON",
        "target_config_id": "cpk_Q3_sparse",
        "target_backend": "cpu_fp32",
        "target_record": "fidelity:cpk_Q3_sparse/cpu_fp32 + 15W/r1/latency/cpu4/cpk_Q3_sparse",
        "allowed_config_ids": {"cpk_Q3_sparse"},
        # Delta vs matched bundle_dir=None clean control MUST catch the exact pred tamper on cpk_Q3_sparse:
        "required_rules": [
            ("[CHK-PRED-RECON]", ("15W/r1/latency/cpu4/cpk_Q3_sparse", "cpk_Q3_sparse/cpu_fp32"), "disagrees with formal fidelity"),
            ("[CHK-PRED-RECON]", ("15W/r1/power/cpu4/cpk_Q3_sparse", "cpk_Q3_sparse/cpu_fp32"), "disagrees with formal fidelity"),
        ],
        # Full mutated failures MUST also explicitly fail-closed cpk_Q3_sparse/cpu_fp32 (never trust ref_range_km!):
        "required_mutated_rules": [
            ("[CHK-BUNDLE-DIR-REQUIRED]", ("bundle-dir",), "Formal audit requires"),
            ("[CHK-BUNDLE-HIST-MISSING]", ("fidelity:cpk_Q3_sparse/cpu_fp32",), "bundle_dir is None"),
        ],
    },
    "F04f_discrete_csv_offgrid_disagrees_with_npy_resigned": {
        "fault_id": "F04f",
        "expect_status": "FAIL",
        "expected_layer": "SEMANTIC_CAUGHT",
        "target_check_id": "CHK-FID-DISC-GRID-ARGMAX",
        "target_config_id": "ld_Q3_full",
        "target_backend": "cpu_fp32",
        "target_record": "fidelity:ld_Q3_full/cpu_fp32",
        "allowed_config_ids": {"ld_Q3_full"},
        "required_rules": [
            ("[CHK-FID-DISC-GRID-ARGMAX]", ("fidelity:ld_Q3_full/cpu_fp32",), "disagrees with ref_range_km"),
        ],
    },
    # ---- F05: Wrong reference or baseline ----
    "F05a_wrong_ref_range_with_bundle_resigned": {
        "fault_id": "F05a",
        "expect_status": "FAIL",
        "expected_layer": "SEMANTIC_CAUGHT",
        "target_check_id": "authoritative_ref_range_mismatch",
        "target_config_id": "cpk_Q3_sparse",
        "target_backend": "cpu_fp32",
        "target_record": "fidelity:cpk_Q3_sparse/cpu_fp32",
        "allowed_config_ids": {"cpk_Q3_sparse"},
        "required_rules": [
            ("disagrees with authoritative reference", ("fidelity:cpk_Q3_sparse/cpu_fp32",), "ref_range_km="),
        ],
    },
    "F05b_missing_hist_csv_in_bundle_silently_trusts_jetson": {
        "fault_id": "F05b",
        "expect_status": "FAIL",
        "expected_layer": "SEMANTIC_CAUGHT",
        "target_check_id": "CHK-BUNDLE-HIST-MISSING",
        "target_config_id": "cpk_Q3_sparse",
        "target_backend": "cpu_fp32",
        "target_record": "fidelity:cpk_Q3_sparse/cpu_fp32",
        "allowed_config_ids": {"cpk_Q3_sparse"},
        "required_rules": [
            ("[CHK-BUNDLE-HIST-MISSING]", ("cpk_Q3_sparse",), "missing authoritative historical prediction CSV"),
            ("[CHK-BUNDLE-HIST-MISSING]", ("fidelity:cpk_Q3_sparse/cpu_fp32",), "missing authoritative historical reference CSV"),
        ],
    },
    "F05c_forged_dual_ref_manifest_bypass_resigned": {
        "fault_id": "F05c",
        "expect_status": "FAIL",
        "expected_layer": "SEMANTIC_CAUGHT",
        "target_check_id": "CHK-FID-HIST-FAIL",
        "target_config_id": "cpk_Q3_sparse",
        "target_backend": "cpu_fp32",
        "target_record": "fidelity:cpk_Q3_sparse/cpu_fp32",
        "allowed_config_ids": {"cpk_Q3_sparse"},
        "required_rules": [
            ("[CHK-FID-HIST-FAIL]", ("fidelity:cpk_Q3_sparse/cpu_fp32",), "abs_delta_mae_m=2.0000"),
            ("[CHK-FID-HIST-FAIL]", ("fidelity:cpk_Q3_sparse/cpu_fp32",), "max_abs_diff_m=2.0000"),
        ],
    },
    "F05d_cross_mode_baseline_resigned": {
        "fault_id": "F05d",
        "expect_status": "FAIL",
        "expected_layer": "SEMANTIC_CAUGHT",
        "target_check_id": "missing_or_cross_mode_baseline",
        "target_config_id": "cpk_Q3_sparse",
        "target_backend": "cpu4",
        "target_record": "10W/r1/power/cpu4/cpk_Q3_sparse",
        "allowed_config_ids": {"cpk_Q3_sparse"},
        "required_rules": [
            ("missing_or_cross_mode_baseline", ("10W/r1/power/cpu4/cpk_Q3_sparse",), "idle_15W_001"),
        ],
    },
    "F05e_same_mode_future_baseline_swap_resigned": {
        "fault_id": "F05e",
        "expect_status": "FAIL",
        "expected_layer": "SEMANTIC_CAUGHT",
        "target_check_id": "CHK-BASELINE-TIME",
        "target_config_id": "cpk_Q3_sparse",
        "target_backend": "cpu4",
        "target_record": "15W/r1/power/cpu4/cpk_Q3_sparse",
        "allowed_config_ids": {"cpk_Q3_sparse"},
        "required_rules": [
            ("[CHK-BASELINE-TIME]", ("15W/r1/power/cpu4/cpk_Q3_sparse", "idle_15W_999_future"), "future idle baseline"),
        ],
    },
    # ---- F06: Swapped / omitted / shared TRT engine ----
    "F06a_swapped_trt_engine_unsigned": {
        "fault_id": "F06a",
        "expect_status": "FAIL",
        "expected_layer": "HASH_AND_SEMANTIC_CAUGHT",
        "target_check_id": "meta_sha256_mismatch + missing_valid_records",
        "target_config_id": "cpk_Q3_sparse",
        "target_backend": "trt_accel",
        "target_record": "15W/r1/latency/trt_accel/cpk_Q3_sparse",
        "allowed_config_ids": {"cpk_Q3_sparse"},
        "required_rules": [
            ("meta_sha256 mismatch", ("15W", "latency__r1__trt_accel__cpk_Q3_sparse.done.json"), "meta_sha256 mismatch"),
            ("[CHK-SEAL-MANIFEST-HASH]", ("15W/records/latency/1_trt_accel_cpk_Q3_sparse/attempt_1/meta.json",), "SHA256 mismatch"),
            ("missing 1 valid records", ("15W", "latency", "trt_accel", "cpk_Q3_sparse"), "missing 1 valid records"),
        ],
    },
    "F06b_swapped_trt_engine_resigned": {
        "fault_id": "F06b",
        "expect_status": "FAIL",
        "expected_layer": "SEMANTIC_CAUGHT",
        "target_check_id": "CHK-TRT-ENGINE-MISMATCH",
        "target_config_id": "cpk_Q3_sparse",
        "target_backend": "trt_accel",
        "target_record": "15W/r1/latency/trt_accel/cpk_Q3_sparse",
        "allowed_config_ids": {"cpk_Q3_sparse"},
        "required_rules": [
            ("[CHK-TRT-ENGINE-MISMATCH]", ("15W/r1/latency/trt_accel/cpk_Q3_sparse",), "engine_sha256_mismatch"),
        ],
    },
    "F06c_omitted_engine_sha_in_trt_meta_resigned": {
        "fault_id": "F06c",
        "expect_status": "FAIL",
        "expected_layer": "SEMANTIC_CAUGHT",
        "target_check_id": "CHK-TRT-ENGINE-SHA-MISSING",
        "target_config_id": "cpk_Q3_sparse",
        "target_backend": "trt_accel",
        "target_record": "15W/r1/latency/trt_accel/cpk_Q3_sparse",
        "allowed_config_ids": {"cpk_Q3_sparse"},
        "required_rules": [
            ("[CHK-TRT-ENGINE-SHA-MISSING]", ("15W/r1/latency/trt_accel/cpk_Q3_sparse",), "engine_sha256=None"),
        ],
    },
    "F06d_cross_config_shared_engine_sha_resigned": {
        "fault_id": "F06d",
        "expect_status": "FAIL",
        "expected_layer": "SEMANTIC_CAUGHT",
        "target_check_id": "CHK-TRT-ENGINE-SHARED",
        "target_config_id": "cpk_Q3_sparse+cpk_Q3_full",
        "target_backend": "trt_accel",
        "target_record": "fidelity:cpk_Q3_sparse/trt_accel+cpk_Q3_full/trt_accel",
        "allowed_config_ids": {"cpk_Q3_sparse", "cpk_Q3_full"},
        "required_rules": [
            ("[CHK-TRT-ENGINE-SHARED]", ("cpk_Q3_full", "cpk_Q3_sparse", "trt_accel"), "shared across multiple TRT paths"),
        ],
    },
    # ---- F07: Non-finite values ----
    "F07a_nonfinite_nan_score_npy_resigned": {
        "fault_id": "F07a",
        "expect_status": "FAIL",
        "expected_layer": "SEMANTIC_CAUGHT",
        "target_check_id": "nonfinite_score_npy",
        "target_config_id": "ld_Q3_full",
        "target_backend": "cpu_fp32",
        "target_record": "fidelity:ld_Q3_full/cpu_fp32",
        "allowed_config_ids": {"ld_Q3_full"},
        "required_rules": [
            ("non-finite value (NaN/Inf)", ("fidelity:ld_Q3_full/cpu_fp32", "ld_Q3_full__cpu_fp32.npy"), "row 500"),
        ],
    },
    "F07b_nonfinite_cancelling_infs_score_npy_resigned": {
        "fault_id": "F07b",
        "expect_status": "FAIL",
        "expected_layer": "SEMANTIC_CAUGHT",
        "target_check_id": "nonfinite_score_npy",
        "target_config_id": "ld_Q3_full",
        "target_backend": "cpu_fp32",
        "target_record": "fidelity:ld_Q3_full/cpu_fp32",
        "allowed_config_ids": {"ld_Q3_full"},
        "required_rules": [
            ("non-finite value (NaN/Inf)", ("fidelity:ld_Q3_full/cpu_fp32", "ld_Q3_full__cpu_fp32.npy"), "row 500"),
        ],
    },
    "F07c_nonfinite_fid_csv_nan_resigned": {
        "fault_id": "F07c",
        "expect_status": "FAIL",
        "expected_layer": "SEMANTIC_CAUGHT",
        "target_check_id": "nonfinite_fid_csv",
        "target_config_id": "cpk_Q3_sparse",
        "target_backend": "cpu_fp32",
        "target_record": "fidelity:cpk_Q3_sparse/cpu_fp32",
        "allowed_config_ids": {"cpk_Q3_sparse"},
        "required_rules": [
            ("non-finite float nan", ("fidelity:cpk_Q3_sparse/cpu_fp32", "cpk_Q3_sparse__cpu_fp32.csv[123].pred_range_km"), "non-finite float nan"),
        ],
    },
    "F07d_nonfinite_lat_wall_inf_resigned": {
        "fault_id": "F07d",
        "expect_status": "FAIL",
        "expected_layer": "SEMANTIC_CAUGHT",
        "target_check_id": "nonfinite_lat_wall_ms",
        "target_config_id": "cpk_Q3_sparse",
        "target_backend": "cpu4",
        "target_record": "15W/r1/latency/cpu4/cpk_Q3_sparse",
        "allowed_config_ids": {"cpk_Q3_sparse"},
        "required_rules": [
            ("non-finite float inf", ("15W/r1/latency/cpu4/cpk_Q3_sparse", "[10].wall_ms"), "non-finite float inf"),
        ],
    },
    "F07e_nonfinite_lat_pred_nan_resigned": {
        "fault_id": "F07e",
        "expect_status": "FAIL",
        "expected_layer": "SEMANTIC_CAUGHT",
        "target_check_id": "CHK-PRED-FINITE",
        "target_config_id": "cpk_Q3_sparse",
        "target_backend": "cpu4",
        "target_record": "15W/r1/latency/cpu4/cpk_Q3_sparse",
        "allowed_config_ids": {"cpk_Q3_sparse"},
        "required_rules": [
            ("[CHK-PRED-FINITE]", ("15W/r1/latency/cpu4/cpk_Q3_sparse", "pred_range_km"), "non-finite float nan"),
        ],
    },
    "F07f_nonfinite_literal_json_nan_resigned": {
        "fault_id": "F07f",
        "expect_status": "FAIL",
        "expected_layer": "SEMANTIC_CAUGHT",
        "target_check_id": "nonfinite_json_constant",
        "target_config_id": "cpk_Q3_sparse",
        "target_backend": "cpu4",
        "target_record": "15W/r1/latency/cpu4/cpk_Q3_sparse",
        "allowed_config_ids": {"cpk_Q3_sparse"},
        "required_rules": [
            ("Non-finite JSON constant forbidden", ("15W", "latency", "cpu4", "cpk_Q3_sparse"), "'NaN'"),
        ],
    },
    # ---- F08: Strict CV < 0.10 boundary ----
    "F08a_lat_exact_cv_10pct_resigned": {
        "fault_id": "F08a",
        "expect_status": "FAIL",
        "expected_layer": "SEMANTIC_CAUGHT",
        "target_check_id": "CHK-CV-STRICT",
        "target_config_id": "cpk_Q3_sparse",
        "target_backend": "cpu4",
        "target_record": "15W/cpu4/cpk_Q3_sparse",
        "allowed_config_ids": {"cpk_Q3_sparse"},
        "required_rules": [
            ("[CHK-CV-STRICT]", ("15W/cpu4/cpk_Q3_sparse",), "latency CV >= 0.10"),
        ],
    },
    "F08b_pwr_exact_cv_10pct_resigned": {
        "fault_id": "F08b",
        "expect_status": "FAIL",
        "expected_layer": "SEMANTIC_CAUGHT",
        "target_check_id": "CHK-CV-STRICT",
        "target_config_id": "cpk_Q3_sparse",
        "target_backend": "cpu4",
        "target_record": "15W/cpu4/cpk_Q3_sparse",
        "allowed_config_ids": {"cpk_Q3_sparse"},
        "required_rules": [
            ("[CHK-CV-STRICT]", ("15W/cpu4/cpk_Q3_sparse",), "power CV >= 0.10"),
        ],
    },
    "F08c_lat_exact_math_cv_10pct_fp64_round_down": {
        "fault_id": "F08c",
        "expect_status": "FAIL",
        "expected_layer": "SEMANTIC_CAUGHT",
        "target_check_id": "CHK-CV-STRICT",
        "target_config_id": "cpk_Q3_sparse",
        "target_backend": "cpu4",
        "target_record": "15W/cpu4/cpk_Q3_sparse",
        "allowed_config_ids": {"cpk_Q3_sparse"},
        "required_rules": [
            ("[CHK-CV-STRICT]", ("15W/cpu4/cpk_Q3_sparse",), "latency CV >= 0.10"),
        ],
    },
    "F08d_lat_cv_9p99pct_pass_control": {
        "fault_id": "F08d",
        "expect_status": "PASS",
        "expected_layer": "PASS_AS_EXPECTED",
        "target_check_id": "PASS_CONTROL_CV_LT_10PCT",
        "target_config_id": "cpk_Q3_sparse",
        "target_backend": "cpu4",
        "target_record": "15W/cpu4/cpk_Q3_sparse",
        "allowed_config_ids": set(),
        "required_rules": [],
    },
    # ---- F09: 1000 ms deadline & 100 ms slow-probe boundary ----
    "F09a_lat_exact_1000ms_timeout_resigned": {
        "fault_id": "F09a",
        "expect_status": "PASS",
        "expected_layer": "PASS_AS_EXPECTED",
        "target_check_id": "PASS_CONTROL_OVERRUN_1",
        "target_config_id": "cpk_Q3_sparse",
        "target_backend": "cpu4",
        "target_record": "15W/r1/latency/cpu4/cpk_Q3_sparse",
        "allowed_config_ids": set(),
        "required_rules": [],
    },
    "F09b_lat_999p999ms_no_timeout_control": {
        "fault_id": "F09b",
        "expect_status": "PASS",
        "expected_layer": "PASS_AS_EXPECTED",
        "target_check_id": "PASS_CONTROL_OVERRUN_0",
        "target_config_id": "cpk_Q3_sparse",
        "target_backend": "cpu4",
        "target_record": "15W/r1/latency/cpu4/cpk_Q3_sparse",
        "allowed_config_ids": set(),
        "required_rules": [],
    },
    "F09c_slow_probe_exact_100ms_boundary_resigned": {
        "fault_id": "F09c",
        "expect_status": "FAIL",
        "expected_layer": "SEMANTIC_CAUGHT",
        "target_check_id": "slow_probe_strict_gt_100ms",
        "target_config_id": "aca_Q3_full",
        "target_backend": "cpu1",
        "target_record": "15W.slow_probe.aca_Q3_full",
        "allowed_config_ids": {"aca_Q3_full"},
        "required_rules": [
            ("strict > 100.0 ms rule", ("15W.slow_probe.aca_Q3_full",), "probe_mean_ms=100.000"),
        ],
    },
    "F09d_power_1hz_exact_1000ms_overrun_resigned": {
        "fault_id": "F09d",
        "expect_status": "PASS",
        "expected_layer": "PASS_AS_EXPECTED",
        "target_check_id": "PASS_CONTROL_1HZ_OVERRUN",
        "target_config_id": "cpk_Q3_sparse",
        "target_backend": "cpu4",
        "target_record": "15W/r1/power/cpu4/cpk_Q3_sparse",
        "allowed_config_ids": set(),
        "required_rules": [],
    },
    # ---- F10: Missing / truncated idle baseline ----
    "F10a_missing_idle_baseline_unsigned": {
        "fault_id": "F10a",
        "expect_status": "FAIL",
        "expected_layer": "HASH_AND_SEMANTIC_CAUGHT",
        "target_check_id": "CHK-SEAL-MANIFEST-FILE + missing_baselines_directory",
        "target_config_id": "all_15W_power",
        "target_backend": "baselines",
        "target_record": "15W/baselines",
        "allowed_config_ids": None,  # Mode-wide baseline deletion cascades to all 15W power records
        "required_rules": [
            ("[CHK-SEAL-MANIFEST-FILE]", ("15W/baselines/idle_15W_001",), "missing or symlinked"),
            ("missing baselines directory", ("15W", "15W/baselines"), "missing baselines directory"),
        ],
    },
    "F10b_missing_idle_baseline_resigned": {
        "fault_id": "F10b",
        "expect_status": "FAIL",
        "expected_layer": "SEMANTIC_CAUGHT",
        "target_check_id": "missing_baselines_directory",
        "target_config_id": "all_15W_power",
        "target_backend": "baselines",
        "target_record": "15W/baselines",
        "allowed_config_ids": None,
        "required_rules": [
            ("missing baselines directory", ("15W", "15W/baselines"), "missing baselines directory"),
        ],
    },
    "F10c_truncated_0p2s_idle_baseline_resigned": {
        "fault_id": "F10c",
        "expect_status": "FAIL",
        "expected_layer": "SEMANTIC_CAUGHT",
        "target_check_id": "CHK-BASELINE-COVERAGE",
        "target_config_id": "all_15W_power",
        "target_backend": "baselines",
        "target_record": "15W/baselines/idle_15W_001",
        "allowed_config_ids": None,
        "required_rules": [
            ("[CHK-BASELINE-COVERAGE]", ("15W baseline idle_15W_001", "idle_15W_001_ina3221.csv"), "need >= 100 idle samples"),
        ],
    },
    # ---- F11: Broken / gapped telemetry & cooldown / tegrastats ----
    "F11a_telemetry_missing_steady_window_resigned": {
        "fault_id": "F11a",
        "expect_status": "FAIL",
        "expected_layer": "SEMANTIC_CAUGHT",
        "target_check_id": "empty_or_insufficient_sustained_steady_ina3221",
        "target_config_id": "cpk_Q3_sparse",
        "target_backend": "cpu4",
        "target_record": "15W/r1/power/cpu4/cpk_Q3_sparse",
        "allowed_config_ids": {"cpk_Q3_sparse"},
        "required_rules": [
            ("empty_or_insufficient_sustained_steady_ina3221", ("15W/r1/power/cpu4/cpk_Q3_sparse",), "samples=0"),
        ],
    },
    "F11b_telemetry_short_by_5s_resigned": {
        "fault_id": "F11b",
        "expect_status": "FAIL",
        "expected_layer": "SEMANTIC_CAUGHT",
        "target_check_id": "sustained_ina3221_coverage",
        "target_config_id": "cpk_Q3_sparse",
        "target_backend": "cpu4",
        "target_record": "15W/r1/power/cpu4/cpk_Q3_sparse",
        "allowed_config_ids": {"cpk_Q3_sparse"},
        "required_rules": [
            ("does not cover steady window", ("15W/r1/power/cpu4/cpk_Q3_sparse", "sustained_ina3221"), "155.000"),
        ],
    },
    "F11c_telemetry_45s_interior_gap_unsigned": {
        "fault_id": "F11c",
        "expect_status": "FAIL",
        "expected_layer": "HASH_AND_SEMANTIC_CAUGHT",
        "target_check_id": "SHA256 + CHK-TELEMETRY-GAP(sustained+replay_1hz)",
        "target_config_id": "cpk_Q3_sparse",
        "target_backend": "cpu4",
        "target_record": "15W/r1/power/cpu4/cpk_Q3_sparse",
        "allowed_config_ids": {"cpk_Q3_sparse"},
        "required_rules": [
            ("SHA256 mismatch on", ("15W/r1/power/cpu4/cpk_Q3_sparse", "sustained_ina3221.csv"), "SHA256 mismatch"),
            ("[CHK-TELEMETRY-GAP]", ("15W/r1/power/cpu4/cpk_Q3_sparse", "sustained_ina3221"), "interior gap"),
            ("[CHK-TELEMETRY-GAP]", ("15W/r1/power/cpu4/cpk_Q3_sparse", "replay_1hz_ina3221_50ms"), "interior gap"),
        ],
    },
    "F11d_telemetry_45s_interior_gap_resigned": {
        "fault_id": "F11d",
        "expect_status": "FAIL",
        "expected_layer": "SEMANTIC_CAUGHT",
        "target_check_id": "CHK-TELEMETRY-GAP(sustained+replay_1hz)",
        "target_config_id": "cpk_Q3_sparse",
        "target_backend": "cpu4",
        "target_record": "15W/r1/power/cpu4/cpk_Q3_sparse",
        "allowed_config_ids": {"cpk_Q3_sparse"},
        "required_rules": [
            ("[CHK-TELEMETRY-GAP]", ("15W/r1/power/cpu4/cpk_Q3_sparse", "sustained_ina3221"), "interior gap"),
            ("[CHK-TELEMETRY-GAP]", ("15W/r1/power/cpu4/cpk_Q3_sparse", "replay_1hz_ina3221_50ms"), "interior gap"),
        ],
    },
    "F11e_steady_window_shrunk_to_1s_resigned": {
        "fault_id": "F11e",
        "expect_status": "FAIL",
        "expected_layer": "SEMANTIC_CAUGHT",
        "target_check_id": "CHK-STEADY-DURATION",
        "target_config_id": "cpk_Q3_sparse",
        "target_backend": "cpu4",
        "target_record": "15W/r1/power/cpu4/cpk_Q3_sparse",
        "allowed_config_ids": {"cpk_Q3_sparse"},
        "required_rules": [
            ("[CHK-STEADY-DURATION]", ("15W/r1/power/cpu4/cpk_Q3_sparse",), "steady-state duration 1.000s < 44.0s"),
        ],
    },
    "F11f_cooldown_200s_and_comment_tegrastats_resigned": {
        "fault_id": "F11f",
        "expect_status": "FAIL",
        "expected_layer": "SEMANTIC_CAUGHT",
        "target_check_id": "CHK-COOLDOWN-MAX + CHK-TEGRASTATS-EMPTY",
        "target_config_id": "cpk_Q3_sparse",
        "target_backend": "cpu4",
        "target_record": "15W/r1/power/cpu4/cpk_Q3_sparse",
        "allowed_config_ids": {"cpk_Q3_sparse"},
        "required_rules": [
            ("[CHK-COOLDOWN-MAX]", ("15W/r1/power/cpu4/cpk_Q3_sparse",), "cooldown"),
            ("[CHK-TEGRASTATS-EMPTY]", ("15W/r1/power/cpu4/cpk_Q3_sparse",), "tegrastats"),
        ],
    },
    # ---- F12: Unjustified 1 Hz skip & fake cadence ----
    "F12a_unjustified_1hz_skip_50ms_resigned": {
        "fault_id": "F12a",
        "expect_status": "FAIL",
        "expected_layer": "SEMANTIC_CAUGHT",
        "target_check_id": "invalid_replay_skip_without_dual_proof",
        "target_config_id": "cpk_Q3_sparse",
        "target_backend": "cpu4",
        "target_record": "15W/r1/power/cpu4/cpk_Q3_sparse",
        "allowed_config_ids": {"cpk_Q3_sparse"},
        "required_rules": [
            ("invalid_replay_skip_without_dual_proof", ("15W/r1/power/cpu4/cpk_Q3_sparse",), "sustained_mean_wall_ms=50.000"),
        ],
    },
    "F12b_unjustified_1hz_skip_fastcheck_999p9ms_resigned": {
        "fault_id": "F12b",
        "expect_status": "FAIL",
        "expected_layer": "SEMANTIC_CAUGHT",
        "target_check_id": "invalid_replay_skip_without_dual_proof",
        "target_config_id": "aca_Q3_full",
        "target_backend": "cpu4",
        "target_record": "15W/r1/power/cpu4/aca_Q3_full",
        "allowed_config_ids": {"aca_Q3_full"},
        "required_rules": [
            ("invalid_replay_skip_without_dual_proof", ("15W/r1/power/cpu4/aca_Q3_full",), "fast_check_mean_ms=999.9"),
        ],
    },
    "F12c_unpaced_0p022hz_1win_replay_marked_compliant_resigned": {
        "fault_id": "F12c",
        "expect_status": "FAIL",
        "expected_layer": "SEMANTIC_CAUGHT",
        "target_check_id": "CHK-1HZ-CADENCE",
        "target_config_id": "cpk_Q3_sparse",
        "target_backend": "cpu4",
        "target_record": "15W/r1/power/cpu4/cpk_Q3_sparse",
        "allowed_config_ids": {"cpk_Q3_sparse"},
        "required_rules": [
            ("[CHK-1HZ-CADENCE]", ("15W/r1/power/cpu4/cpk_Q3_sparse",), "n_steady_windows=1"),
        ],
    },
    # ---- F14: Bonus security & precision blindspots ----
    "F14a_fabricated_inline_only_gates_json": {
        "fault_id": "F14a",
        "expect_status": "FAIL",
        "expected_layer": "SEMANTIC_CAUGHT",
        "target_check_id": "CHK-GATES-DISK-EVIDENCE(all_4_gates)",
        "target_config_id": "gates",
        "target_backend": "validation_gates",
        "target_record": "gates.json(wave0_quick+wave0_smoke+closing_quick+closing_smoke)",
        "allowed_config_ids": set(),
        "required_rules": [
            ("[CHK-GATES-DISK-EVIDENCE]", ("validation gate wave0_quick",), "missing disk-backed manifest.json"),
            ("[CHK-GATES-DISK-EVIDENCE]", ("validation gate wave0_smoke",), "missing disk-backed delivery-verification.json"),
            ("[CHK-GATES-DISK-EVIDENCE]", ("validation gate closing_quick",), "missing disk-backed report.json"),
            ("[CHK-GATES-DISK-EVIDENCE]", ("validation gate closing_smoke",), "missing disk-backed delivery-verification.json"),
        ],
    },
    "F14b_tf32_enabled_no_api_key_and_trt_no_command_resigned": {
        "fault_id": "F14b",
        "expect_status": "FAIL",
        "expected_layer": "SEMANTIC_CAUGHT",
        "target_check_id": "CHK-TF32-PYTORCH + CHK-TRT-NOTF32",
        "target_config_id": "cpk_Q3_sparse",
        "target_backend": "gpu_native_fp32+trt_fp32",
        "target_record": "fidelity:cpk_Q3_sparse/gpu_native_fp32 + fidelity:cpk_Q3_sparse/trt_fp32",
        "allowed_config_ids": {"cpk_Q3_sparse"},
        "required_rules": [
            ("[CHK-TF32-PYTORCH]", ("cpk_Q3_sparse/gpu_native_fp32",), "TF32"),
            ("[CHK-TRT-NOTF32]", ("cpk_Q3_sparse/trt_fp32",), "noTF32"),
        ],
    },
    "F14c_missing_q3_ring_1ulp_resigned": {
        "fault_id": "F14c",
        "expect_status": "FAIL",
        "expected_layer": "SEMANTIC_CAUGHT",
        "target_check_id": "CHK-FRONTEND-Q3-ULP",
        "target_config_id": "frontend",
        "target_backend": "q3_scm",
        "target_record": "fidelity/frontend_checks.json",
        "allowed_config_ids": set(),
        "required_rules": [
            ("[CHK-FRONTEND-Q3-ULP]", ("frontend_checks.json",), "missing mandatory q3_ring_1ulp"),
        ],
    },
    # ---- F13 + F14e: Direct API cases ----
    "F13a_proxy_excluded_via_build_pareto_points": {
        "fault_id": "F13a",
        "expect_status": "CAUGHT",
        "expected_layer": "SEMANTIC_CAUGHT",
        "target_check_id": "PROXY_EXCLUDED",
        "target_config_id": "aca_Q3_full+freq_Q3_full",
        "target_backend": "cpu4",
        "target_record": "jetson_pack.analysis.plots.build_pareto_points",
    },
    "F13b_proxy_config_id_unflagged_enters_pareto_front": {
        "fault_id": "F13b",
        "expect_status": "CAUGHT",
        "expected_layer": "SEMANTIC_CAUGHT",
        "target_check_id": "PROXY_EXCLUDED_DIRECT",
        "target_config_id": "freq_Q3_full",
        "target_backend": "cpu4",
        "target_record": "jetson_pack.analysis.plots.compute_empirical_pareto_front",
    },
    "F13c_fidelity_failed_cpu_gpu_leaks_into_pareto_and_fig3": {
        "fault_id": "F13c",
        "expect_status": "CAUGHT",
        "expected_layer": "SEMANTIC_CAUGHT",
        "target_check_id": "CANONICAL_BACKEND_FILTERED",
        "target_config_id": "cpk_Q3_sparse",
        "target_backend": "cpu4+gpu_fp32+trt_accel",
        "target_record": "jetson_pack.analysis.plots.build_pareto_points",
    },
    "F13d_cv_failed_point_enters_pareto_unflagged": {
        "fault_id": "F13d",
        "expect_status": "CAUGHT",
        "expected_layer": "SEMANTIC_CAUGHT",
        "target_check_id": "CV_FAILED_EXCLUDED_FROM_CLEAN_FRONT",
        "target_config_id": "cpk_Q3_sparse",
        "target_backend": "cpu4",
        "target_record": "jetson_pack.analysis.plots.compute_empirical_pareto_front",
    },
    "F14e_ulp_distance_signed_zero_bug": {
        "fault_id": "F14e",
        "expect_status": "FIXED",
        "expected_layer": "FIXED_AND_VERIFIED",
        "target_check_id": "ULP_5PROBES_NANINF_Q3RING",
        "target_config_id": "q3_scm_frontend",
        "target_backend": "streaming_frontends",
        "target_record": "streaming_frontends._float32_ulp_distance+verify_q3_ring_vs_cold_1ulp",
    },
    # ---- RD1..RD5: Real-batch differential cases ----
    "RD1_real_lat_reverse_unsigned": {
        "fault_id": "RD1",
        "expect_status": "FAIL",
        "expected_layer": "HASH_AND_SEMANTIC_CAUGHT",
        "target_check_id": "CHK-SEAL-MANIFEST-HASH + SHA256 + CHK-LAT-WIN-ORDER",
        "target_config_id": "cpk_Q3_sparse",
        "target_backend": "cpu4",
        "target_record": "15W/r1/latency/cpu4/cpk_Q3_sparse",
        "allowed_config_ids": {"cpk_Q3_sparse"},
        "required_rules": [
            ("SHA256 mismatch on", ("15W/r1/latency/cpu4/cpk_Q3_sparse", "per_window.csv"), "SHA256 mismatch"),
            ("[CHK-SEAL-MANIFEST-HASH]", ("15W/records/latency/1_cpu4_cpk_Q3_sparse/attempt_1/per_window.csv",), "SHA256 mismatch"),
            ("[CHK-LAT-WIN-ORDER]", ("15W/r1/latency/cpu4/cpk_Q3_sparse",), "out of strict ascending order"),
        ],
    },
    "RD2_real_lat_reverse_resigned": {
        "fault_id": "RD2",
        "expect_status": "FAIL",
        "expected_layer": "SEMANTIC_CAUGHT",
        "target_check_id": "CHK-LAT-WIN-ORDER",
        "target_config_id": "cpk_Q3_sparse",
        "target_backend": "cpu4",
        "target_record": "15W/r1/latency/cpu4/cpk_Q3_sparse",
        "allowed_config_ids": {"cpk_Q3_sparse"},
        "required_rules": [
            ("[CHK-LAT-WIN-ORDER]", ("15W/r1/latency/cpu4/cpk_Q3_sparse",), "out of strict ascending order"),
        ],
    },
    "RD3_real_lat_tampered_pred_resigned": {
        "fault_id": "RD3",
        "expect_status": "FAIL",
        "expected_layer": "SEMANTIC_CAUGHT",
        "target_check_id": "CHK-PRED-RECON",
        "target_config_id": "cpk_Q3_sparse",
        "target_backend": "cpu4",
        "target_record": "15W/r1/latency/cpu4/cpk_Q3_sparse",
        "allowed_config_ids": {"cpk_Q3_sparse"},
        "required_rules": [
            ("[CHK-PRED-RECON]", ("15W/r1/latency/cpu4/cpk_Q3_sparse", "cpk_Q3_sparse/cpu_fp32"), "disagrees with formal fidelity"),
        ],
    },
    "RD4_real_power_45s_blackout_resigned": {
        "fault_id": "RD4",
        "expect_status": "FAIL",
        "expected_layer": "SEMANTIC_CAUGHT",
        "target_check_id": "CHK-TELEMETRY-GAP",
        "target_config_id": "cpk_Q3_sparse",
        "target_backend": "trt_accel",
        "target_record": "15W/r1/power/trt_accel/cpk_Q3_sparse",
        "allowed_config_ids": {"cpk_Q3_sparse"},
        "required_rules": [
            ("[CHK-TELEMETRY-GAP]", ("15W/r1/power/trt_accel/cpk_Q3_sparse", "sustained_ina3221"), "interior gap"),
        ],
    },
    "RD5_real_trt_null_engine_sha_resigned": {
        "fault_id": "RD5",
        "expect_status": "FAIL",
        "expected_layer": "SEMANTIC_CAUGHT",
        "target_check_id": "CHK-TRT-ENGINE-SHA-MISSING",
        "target_config_id": "cpk_Q3_sparse",
        "target_backend": "trt_accel",
        "target_record": "15W/r1/latency/trt_accel/cpk_Q3_sparse",
        "allowed_config_ids": {"cpk_Q3_sparse"},
        "required_rules": [
            ("[CHK-TRT-ENGINE-SHA-MISSING]", ("15W/r1/latency/trt_accel/cpk_Q3_sparse",), "engine_sha256=None"),
        ],
    },
    # ---- N01..N09: New atomic split & auditor-hardening negative controls ----
    "N01_cooldown_200s_only_resigned": {
        "fault_id": "N01",
        "expect_status": "FAIL",
        "expected_layer": "SEMANTIC_CAUGHT",
        "target_check_id": "CHK-COOLDOWN-MAX",
        "target_config_id": "cpk_Q3_sparse",
        "target_backend": "cpu4",
        "target_record": "15W/r1/power/cpu4/cpk_Q3_sparse",
        "allowed_config_ids": {"cpk_Q3_sparse"},
        "required_rules": [
            ("[CHK-COOLDOWN-MAX]", ("15W/r1/power/cpu4/cpk_Q3_sparse",), "200.00s"),
        ],
    },
    "N02_tegrastats_empty_only_resigned": {
        "fault_id": "N02",
        "expect_status": "FAIL",
        "expected_layer": "SEMANTIC_CAUGHT",
        "target_check_id": "CHK-TEGRASTATS-EMPTY",
        "target_config_id": "cpk_Q3_sparse",
        "target_backend": "cpu4",
        "target_record": "15W/r1/power/cpu4/cpk_Q3_sparse",
        "allowed_config_ids": {"cpk_Q3_sparse"},
        "required_rules": [
            ("[CHK-TEGRASTATS-EMPTY]", ("15W/r1/power/cpu4/cpk_Q3_sparse",), "zero parsed tegrastats data lines"),
        ],
    },
    "N03_trt_notf32_only_resigned": {
        "fault_id": "N03",
        "expect_status": "FAIL",
        "expected_layer": "SEMANTIC_CAUGHT",
        "target_check_id": "CHK-TRT-NOTF32",
        "target_config_id": "cpk_Q3_sparse",
        "target_backend": "trt_fp32",
        "target_record": "fidelity:cpk_Q3_sparse/trt_fp32",
        "allowed_config_ids": {"cpk_Q3_sparse"},
        "required_rules": [
            ("[CHK-TRT-NOTF32]", ("fidelity:cpk_Q3_sparse/trt_fp32",), "noTF32"),
        ],
    },
    "N04_trt_build_meta_corrupt_resigned": {
        "fault_id": "N04",
        "expect_status": "FAIL",
        "expected_layer": "SEMANTIC_CAUGHT",
        "target_check_id": "CHK-TRT-BUILD-META-CORRUPT",
        "target_config_id": "cpk_Q3_sparse",
        "target_backend": "trt_fp32",
        "target_record": "fidelity/trt_builds/cpk_Q3_sparse__fp32/build_meta.json",
        "allowed_config_ids": {"cpk_Q3_sparse"},
        "required_rules": [
            ("[CHK-TRT-BUILD-META-CORRUPT]", ("fidelity/trt_builds/cpk_Q3_sparse__fp32/build_meta.json",), "corrupt or unreadable"),
        ],
    },
    "N05_omitted_bundle_manifest_sha_resigned": {
        "fault_id": "N05",
        "expect_status": "FAIL",
        "expected_layer": "SEMANTIC_CAUGHT",
        "target_check_id": "CHK-BUNDLE-SHA-MISMATCH",
        "target_config_id": "cpk_Q3_sparse",
        "target_backend": "cpu_fp32",
        "target_record": "fidelity:cpk_Q3_sparse/cpu_fp32",
        "allowed_config_ids": {"cpk_Q3_sparse"},
        "required_rules": [
            ("[CHK-BUNDLE-SHA-MISMATCH]", ("fidelity:cpk_Q3_sparse/cpu_fp32",), "bundle_manifest_sha256 mismatch"),
        ],
    },
    "N06_omitted_pred_csv_sha_resigned": {
        "fault_id": "N06",
        "expect_status": "FAIL",
        "expected_layer": "SEMANTIC_CAUGHT",
        "target_check_id": "CHK-FID-PRED-SHA-MISSING",
        "target_config_id": "cpk_Q3_sparse",
        "target_backend": "cpu_fp32",
        "target_record": "fidelity:cpk_Q3_sparse/cpu_fp32",
        "allowed_config_ids": {"cpk_Q3_sparse"},
        "required_rules": [
            ("[CHK-FID-PRED-SHA-MISSING]", ("fidelity:cpk_Q3_sparse/cpu_fp32",), "pred_csv_sha256=None"),
        ],
    },
    "N07_q3_ring_ulp_gt1_resigned": {
        "fault_id": "N07",
        "expect_status": "FAIL",
        "expected_layer": "SEMANTIC_CAUGHT",
        "target_check_id": "CHK-FRONTEND-Q3-ULP",
        "target_config_id": "frontend",
        "target_backend": "q3_scm",
        "target_record": "fidelity/frontend_checks.json",
        "allowed_config_ids": set(),
        "required_rules": [
            ("[CHK-FRONTEND-Q3-ULP]", ("max_ulp=2",), "1-ULP check failed"),
        ],
    },
    "N08_unmutated_no_bundle_dir_control": {
        "fault_id": "N08",
        "expect_status": "FAIL",
        "expected_layer": "SEMANTIC_CAUGHT",
        "target_check_id": "CHK-BUNDLE-DIR-REQUIRED + CHK-BUNDLE-HIST-MISSING",
        "target_config_id": "all_30_fp32",
        "target_backend": "fp32",
        "target_record": "bundle_dir=None + fidelity:cpk_Q3_sparse/cpu_fp32",
        "allowed_config_ids": None,  # Omitting bundle_dir fails all 92 formal FP32 paths
        "required_rules": [
            ("[CHK-BUNDLE-DIR-REQUIRED]", ("bundle-dir",), "Formal audit requires"),
            ("[CHK-BUNDLE-HIST-MISSING]", ("fidelity:cpk_Q3_sparse/cpu_fp32",), "bundle_dir is None"),
        ],
    },
    "N09_f13c_fig3_plot_fidelity_filter": {
        "fault_id": "N09",
        "expect_status": "CAUGHT",
        "expected_layer": "SEMANTIC_CAUGHT",
        "target_check_id": "FIG3_AND_PARETO_CANONICAL_BACKEND_FILTER",
        "target_config_id": "cpk_Q3_sparse",
        "target_backend": "cpu_fp32+gpu_static_fp32+trt_fp32+trt_accel",
        "target_record": "jetson_pack.analysis.plots.prepare_fidelity_thermal_data+build_pareto_points",
    },
}


CSV_FIELDNAMES: list[str] = [
    "fault_id",
    "case_id",
    "suite_part",
    "fault_class",
    "variant",
    "historical_r1_layer",
    "target_check_id",
    "target_config_id",
    "target_backend",
    "target_record",
    "mutation_description",
    "clean_control",
    "expected_error",
    "actual_error",
    "new_findings",
    "unrelated_findings",
    "exact_match",
    "expected",
    "actual_status",
    "actual_layer",
    "target_check_hit",
    "matched_check_id",
    "hash_error_count",
    "semantic_error_count",
    "post_check_json",
    "evidence_path",
    "elapsed_s",
]


def _hex_hash(tag: str) -> str:
    return hashlib.sha256(tag.encode("utf-8")).hexdigest()


def _write_text(path: Path, text: str) -> str:
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists() or path.is_symlink():
        path.unlink()
    path.write_text(text, encoding="utf-8")
    return sha256_file(path)


def _write_json(path: Path, payload: Any) -> str:
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists() or path.is_symlink():
        path.unlink()
    data = (json.dumps(payload, indent=2, ensure_ascii=False, allow_nan=False) + "\n").encode("utf-8")
    path.write_bytes(data)
    return sha256_file(path)


def _write_bytes(path: Path, data: bytes) -> str:
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists() or path.is_symlink():
        path.unlink()
    path.write_bytes(data)
    return sha256_file(path)


def _clone_tree_hardlink(src: Path, dst: Path) -> None:
    if dst.exists():
        shutil.rmtree(dst)
    for dirpath, _dirnames, filenames in os.walk(src, followlinks=False):
        rel = Path(dirpath).relative_to(src)
        target_dir = dst / rel
        target_dir.mkdir(parents=True, exist_ok=True)
        for fn in filenames:
            s_file = Path(dirpath) / fn
            d_file = target_dir / fn
            if s_file.is_symlink():
                os.symlink(os.readlink(s_file), d_file)
            else:
                os.link(s_file, d_file)


def _seal_results_manifest(raw_dir: Path) -> str:
    exclude = {"results_manifest.json", "results_manifest.sha256", ".runner.lock"}
    files: list[dict[str, Any]] = []
    for dirpath, _dirnames, filenames in os.walk(raw_dir, followlinks=False):
        dp = Path(dirpath)
        for fn in sorted(filenames):
            p = dp / fn
            rel = str(p.relative_to(raw_dir))
            if rel in exclude or fn.startswith(".tmp"):
                continue
            files.append({"relpath": rel, "size_bytes": int(p.stat().st_size), "sha256": sha256_file(p)})
    files.sort(key=lambda x: x["relpath"])
    manifest = {
        "schema": BATCH_SCHEMA_VERSION,
        "sealed_utc": "2026-12-15T00:00:00Z",
        "file_count": len(files),
        "total_bytes": sum(f["size_bytes"] for f in files),
        "files": files,
    }
    m_path = raw_dir / "results_manifest.json"
    m_sha = _write_json(m_path, manifest)
    _write_text(raw_dir / "results_manifest.sha256", f"{m_sha}  results_manifest.json\n")
    return m_sha


def _resign_attempt(mode_dir: Path, kind: str, rnd: int, backend: str, cid: str, attempt_name: str = "attempt_1") -> None:
    att_dir = mode_dir / "records" / kind / f"{rnd}_{backend}_{cid}" / attempt_name
    meta_p = att_dir / "meta.json"
    meta = json.loads(meta_p.read_text(encoding="utf-8"))
    fshas = {}
    for fn in sorted(meta.get("file_sha256s", {}).keys()):
        fp = att_dir / fn
        if fp.is_file():
            fshas[fn] = sha256_file(fp)
    meta["file_sha256s"] = fshas
    new_meta_sha = _write_json(meta_p, meta)
    mk_p = mode_dir / "markers" / f"{kind}__r{rnd}__{backend}__{cid}.done.json"
    if mk_p.is_file():
        mk = json.loads(mk_p.read_text(encoding="utf-8"))
        mk["meta_sha256"] = new_meta_sha
        _write_json(mk_p, mk)


def _make_hist_pred_csv_text(pred_km: float = 2.0, true_km: float = 1.9, seg_base: int = 100) -> str:
    lines = ["window_idx,source_segment_idx,window_center_s,true_range_km,pred_range_km"]
    for k in range(WINDOW_COUNT):
        lines.append(f"{k},{seg_base + k},{FIRST_WINDOW_CENTER_S + k:.1f},{true_km:.9f},{pred_km:.9f}")
    return "\n".join(lines) + "\n"


def _make_fid_pred_csv_text(
    preds_km: list[float],
    refs_km: list[float],
    trues_km: list[float],
    *,
    win_order: list[int] | None = None,
    seg_base: int = 100,
) -> str:
    lines = [
        "window_idx,source_segment_idx,window_center_s,true_range_km,pred_range_km,ref_range_km,abs_err_true_m,abs_diff_ref_m"
    ]
    order = win_order if win_order is not None else list(range(WINDOW_COUNT))
    for k in order:
        p, r, t = preds_km[k], refs_km[k], trues_km[k]
        if math.isfinite(p):
            ep = f"{abs(p - t) * 1000.0:.6f}"
            dr = f"{abs(p - r) * 1000.0:.6f}"
            p_s = f"{p:.9f}"
        else:
            ep, dr = "", ""
            p_s = "nan" if math.isnan(p) else ("inf" if p > 0 else "-inf")
        lines.append(f"{k},{seg_base + k},{FIRST_WINDOW_CENTER_S + k:.1f},{t:.9f},{p_s},{r:.9f},{ep},{dr}")
    return "\n".join(lines) + "\n"


def _make_latency_csv_text(
    indices: list[int],
    wall_ms: float | list[float],
    *,
    stage_a: float = 1.0,
    stage_b: float = 0.0,
    pred_km: float | str = 2.0,
) -> str:
    lines = [
        "window_idx,window_center_s,stage_a_ms,stage_b_ms,stage_c_ms,wall_ms,overhead_gap_ms,rtf,overrun,pred_range_km"
    ]
    for i, k in enumerate(indices):
        w = wall_ms[i] if isinstance(wall_ms, list) else wall_ms
        if isinstance(w, (int, float)) and math.isfinite(w):
            sc = max(0.0, float(w) - stage_a - stage_b)
            gap = float(w) - (stage_a + stage_b + sc)
            ov = 1 if float(w) >= 1000.0 else 0
            w_s, sc_s, gap_s, rtf_s = f"{w:.6f}", f"{sc:.6f}", f"{gap:.6f}", f"{w / 1000.0:.6f}"
        else:
            sc_s, w_s, gap_s, rtf_s, ov = "1.000000", str(w), "0.0", "0.0", 0
        p_s = f"{pred_km:.9f}" if isinstance(pred_km, (int, float)) and math.isfinite(pred_km) else str(pred_km)
        lines.append(f"{k},{FIRST_WINDOW_CENTER_S + k:.1f},{stage_a:.6f},{stage_b:.6f},{sc_s},{w_s},{gap_s},{rtf_s},{ov},{p_s}")
    return "\n".join(lines) + "\n"


def _make_ina_csv_text(t0: float, t1: float, step_s: float, vdd_in_w: float, *, cv_w: float = 1.2, soc_w: float = 1.4) -> str:
    lines = [
        "mono_s,utc_iso,vdd_in_mv,vdd_in_ma,vdd_in_w,vdd_cpu_gpu_cv_mv,vdd_cpu_gpu_cv_ma,vdd_cpu_gpu_cv_w,vdd_soc_mv,vdd_soc_ma,vdd_soc_w"
    ]
    n = int(round((t1 - t0) / step_s)) + 1
    for i in range(n):
        t = min(t1, t0 + i * step_s)
        lines.append(
            f"{t:.6f},2026-12-15T00:00:00Z,19000.0,{vdd_in_w / 19.0 * 1000.0:.3f},{vdd_in_w:.6f},"
            f"19000.0,{cv_w / 19.0 * 1000.0:.3f},{cv_w:.6f},19000.0,{soc_w / 19.0 * 1000.0:.3f},{soc_w:.6f}"
        )
    return "\n".join(lines) + "\n"


def _make_dense_gapped_ina_csv_text(
    t0: float,
    t1: float,
    vdd_in_w: float,
    *,
    n_per_side: int,
    dt_s: float = 0.0001,
    cv_w: float = 1.2,
    soc_w: float = 1.4,
) -> str:
    """Create INA CSV covering [t0, t1] with 2*n_per_side samples (>= min-sample threshold) and ~45 s interior blackout."""
    lines = [
        "mono_s,utc_iso,vdd_in_mv,vdd_in_ma,vdd_in_w,vdd_cpu_gpu_cv_mv,vdd_cpu_gpu_cv_ma,vdd_cpu_gpu_cv_w,vdd_soc_mv,vdd_soc_ma,vdd_soc_w"
    ]
    left_ts = [t0 + i * dt_s for i in range(n_per_side)]
    right_start = t1 - (n_per_side - 1) * dt_s
    right_ts = [right_start + i * dt_s for i in range(n_per_side)]
    for t in left_ts + right_ts:
        lines.append(
            f"{t:.6f},2026-12-15T00:00:00Z,19000.0,{vdd_in_w / 19.0 * 1000.0:.3f},{vdd_in_w:.6f},"
            f"19000.0,{cv_w / 19.0 * 1000.0:.3f},{cv_w:.6f},19000.0,{soc_w / 19.0 * 1000.0:.3f},{soc_w:.6f}"
        )
    return "\n".join(lines) + "\n"


def _make_gpufreq_csv_text(t0: float, t1: float, step_s: float, tj_c: float = 48.0, cpu_khz: int = 1420800) -> str:
    lines = ["mono_s,gpu_cur_freq_hz,tj_c,cpu_max_cur_khz"]
    n = int(round((t1 - t0) / step_s)) + 1
    for i in range(n):
        t = min(t1, t0 + i * step_s)
        lines.append(f"{t:.6f},612000000,{tj_c:.3f},{cpu_khz}")
    return "\n".join(lines) + "\n"


def _make_tegrastats_txt(tj_c: float = 49.0, cpu_mhz: int = 1420, gpu_mhz: int = 612) -> str:
    return (
        f"12-15-2026 00:00:00 RAM 2500/15656MB CPU [15%@{cpu_mhz},12%@{cpu_mhz},10%@{cpu_mhz},8%@{cpu_mhz}] "
        f"GR3D_FREQ 50%@{gpu_mhz} tj@{tj_c:.1f}C VDD_IN 8000mW/8000mW\n"
    )


def _make_power_windows_csv_text(
    t0: float, t1: float, wall_ms: float, *, is_replay: bool = False, is_fast_check: bool = False, pred_km: float | str = 2.0
) -> str:
    p_s = f"{pred_km:.9f}" if isinstance(pred_km, (int, float)) and math.isfinite(pred_km) else str(pred_km)
    if is_fast_check:
        lines = ["window_idx,start_mono_s,stop_mono_s,wall_ms,pred_range_km"]
        t = t0
        for k in range(10):
            t_end = t + wall_ms / 1000.0
            lines.append(f"{k},{t:.6f},{t_end:.6f},{wall_ms:.6f},{p_s}")
            t = t_end
        return "\n".join(lines) + "\n"
    if is_replay:
        lines = ["seq_idx,window_idx,start_mono_s,stop_mono_s,wall_ms,overrun,pred_range_km"]
        ov = 1 if wall_ms >= 1000.0 else 0
        for seq in range(60):
            ts = t0 + seq * 1.0
            te = ts + wall_ms / 1000.0
            lines.append(f"{seq},{seq % WINDOW_COUNT},{ts:.6f},{te:.6f},{wall_ms:.6f},{ov},{p_s}")
        return "\n".join(lines) + "\n"
    lines = ["seq_idx,window_idx,start_mono_s,stop_mono_s,wall_ms,pred_range_km"]
    step_s = wall_ms / 1000.0
    n = max(1, int((t1 - t0) / step_s))
    for seq in range(n):
        ts = t0 + seq * step_s
        te = ts + step_s
        lines.append(f"{seq},{seq % WINDOW_COUNT},{ts:.6f},{te:.6f},{wall_ms:.6f},{p_s}")
    return "\n".join(lines) + "\n"


def _make_cooldown_csv_text(t0: float, duration_s: float = 35.0, start_tj: float = 52.0, end_tj: float = 46.5) -> str:
    lines = ["mono_s,elapsed_s,tj_c,vdd_in_w"]
    n = int(duration_s) + 1
    for i in range(n):
        frac = i / max(1, n - 1)
        tj = start_tj + (end_tj - start_tj) * frac
        lines.append(f"{t0 + i:.6f},{float(i):.6f},{tj:.3f},5.000000")
    return "\n".join(lines) + "\n"


def build_clean_r2_synthetic_baseline(base_dir: Path, real_asset_plan: Path) -> dict[str, Any]:
    """Build a 100%-PASS synthetic Topic 11 bundle that satisfies ALL hardened R2 checks."""
    if base_dir.exists():
        shutil.rmtree(base_dir)
    base_dir.mkdir(parents=True)
    bundle_dir = base_dir / "bundle"
    raw_dir = base_dir / "raw"
    gates_root = base_dir / "gates"
    bundle_dir.mkdir()
    raw_dir.mkdir()
    gates_root.mkdir()

    with real_asset_plan.open("r", encoding="utf-8", newline="") as f:
        orig_rows = list(csv.DictReader(f))
        fieldnames = list(orig_rows[0].keys())

    synth_rows: list[dict[str, str]] = []
    pred_km_by_cid: dict[str, float] = {}
    for idx, r in enumerate(orig_rows):
        row = dict(r)
        cid = row["config_id"]
        pred_km = 2.0 + 0.01 * idx
        pred_km_by_cid[cid] = pred_km
        txt = _make_hist_pred_csv_text(pred_km=pred_km, true_km=1.9, seg_base=100 + idx)
        hpath = bundle_dir / row["prediction_relpath"]
        row["prediction_sha256"] = _write_text(hpath, txt)
        synth_rows.append(row)

    synth_plan_csv = base_dir / "synth_asset_plan.csv"
    with synth_plan_csv.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames, lineterminator="\n")
        w.writeheader()
        w.writerows(synth_rows)

    plan_rows = load_asset_plan(synth_plan_csv)

    # 4 disk-backed validation gates
    manifest_files = [
        {"path": "scripts/remote_workflow/jetson_pack/analysis/summary.py", "sha256": _hex_hash("sum.py")},
        {"path": "uv.lock", "sha256": _hex_hash("uv.lock")},
        {"path": "pyproject.toml", "sha256": _hex_hash("pyproject.toml")},
        {"path": ".python-version", "sha256": _hex_hash(".python-version")},
    ]
    w0_src_sha = _hex_hash("wave0_source")
    cl_src_sha = _hex_hash("closing_source")
    code_sha = t11_sum.compute_study_code_sha256({"files": manifest_files})
    gates_json_obj: dict[str, Any] = {}
    for gname, suite, src_sha, rid in (
        ("wave0_quick", "quick", w0_src_sha, "20261213T054735Z-synth-w0q"),
        ("wave0_smoke", "smoke", w0_src_sha, "20261213T055105Z-synth-w0s"),
        ("closing_quick", "quick", cl_src_sha, "20261214T171222Z-synth-clq"),
        ("closing_smoke", "smoke", cl_src_sha, "20261214T171553Z-synth-cls"),
    ):
        gdir = gates_root / rid
        gdir.mkdir(parents=True)
        _write_json(gdir / "manifest.json", {"run_id": rid, "pack": "base_pack", "suite": suite, "source_sha256": src_sha, "files": manifest_files})
        checks = [{"name": c, "status": "PASS"} for c in t11_sum.QUICK_REQUIRED_CHECKS]
        if suite == "smoke":
            checks.append({"name": "data_generation", "status": "SKIP"})
            checks.extend({"name": c, "status": "PASS"} for c in t11_sum.SMOKE_EXTRA_PASS_CHECKS)
            _write_json(gdir / "delivery-verification.json", {"status": "PASS"})
        _write_json(
            gdir / "report.json",
            {"run_id": rid, "pack": "base_pack", "suite": suite, "status": "PASS", "exit_code": 0, "source_sha256": src_sha, "checks": checks},
        )
        gates_json_obj[gname] = {"run_id": rid, "run_dir": str(gdir)}
    gates_json_path = base_dir / "gates.json"
    _write_json(gates_json_path, gates_json_obj)

    bm_payload = {
        "schema": BATCH_SCHEMA_VERSION,
        "batch_id": "20261215T000000Z-synth-pass",
        "wave0_source_sha256": w0_src_sha,
        "code_sha256": code_sha,
        "configs": [{"config_id": r["config_id"]} for r in plan_rows],
        "haiqin_ieee_fp32_references": [],
    }
    bm_sha = _write_json(bundle_dir / "bundle_manifest.json", bm_payload)
    _write_json(raw_dir / "bundle_manifest.json", bm_payload)
    _write_json(
        raw_dir / "env_manifest.json",
        {
            "hostname": "nvidia-desktop-synth",
            "board_model": "Jetson Orin NX 16GB",
            "l4t_release": "R36.4.3",
            "kernel": "5.15.148-tegra",
            "python_version": "3.10.12",
            "packages": {"torch": "2.5.0"},
            "cuda": {"available": True},
            "trtexec_ok": True,
        },
    )
    _write_json(
        raw_dir / "fidelity" / "frontend_checks.json",
        {
            "bundle_manifest_sha256": bm_sha,
            "frontends": {
                "q1_scm": {"num_windows": 700, "max_abs_diff": 1e-8, "status": "PASS"},
                "q3_scm": {"num_windows": 700, "max_abs_diff": 1e-8, "status": "PASS"},
                "aca_author": {"num_windows": 700, "max_abs_diff": 1e-6, "log_mel_max_abs_diff": 1e-6, "gcc_phat_max_abs_diff": 1e-6, "status": "PASS"},
                "ld_native": {"num_windows": 700, "max_abs_diff": 1e-6, "status": "PASS"},
                "mtcl_native": {"num_windows": 700, "max_abs_diff": 1e-6, "selected_fft_bin_mismatches": 0, "selected_freq_hz_mismatches": 0, "status": "PASS"},
            },
            "q3_ring_1ulp": {"num_windows": 50, "jump_window_idx": 57, "max_ulp": 0, "status": "PASS"},
            "status": "PASS",
        },
    )
    _write_json(raw_dir / "fidelity" / "fidelity_index.json", {"schema": BATCH_SCHEMA_VERSION, "bundle_manifest_sha256": bm_sha, "status": "PASS"})

    def _make_score_npy_bytes(shape: tuple[int, ...], peak_col: int = 10) -> bytes:
        n_rows = shape[0]
        row_elems = 1
        for d in shape[1:]:
            row_elems *= d
        row_vals = [0.0] * row_elems
        row_vals[peak_col] = 1.0
        one_row = struct.pack(f"<{row_elems}f", *row_vals)
        return write_npy_v1_f32_bytes(shape, one_row * n_rows)

    bartlett_npy_bytes = _make_score_npy_bytes((WINDOW_COUNT, 49, 401), peak_col=10)
    ld_npy_bytes = _make_score_npy_bytes((WINDOW_COUNT, 165), peak_col=10)
    niu_npy_bytes = _make_score_npy_bytes((WINDOW_COUNT, 64), peak_col=10)

    ref_npy_by_cid: dict[str, Path] = {}
    for row in plan_rows:
        if not row["discrete"]:
            continue
        cid = row["config_id"]
        bdata = bartlett_npy_bytes if row["model"] == "scm_bartlett_mfp_range" else (ld_npy_bytes if row["model"] == "LD_Paper" else niu_npy_bytes)
        rp = bundle_dir / "supplementary" / "discrete_refs" / f"{cid}_scores.npy"
        _write_bytes(rp, bdata)
        ref_npy_by_cid[cid] = rp

    engine_shas: dict[tuple[str, str], str] = {}
    engine_sizes: dict[tuple[str, str], int] = {}
    static_assets: list[dict[str, Any]] = []

    for idx, row in enumerate(plan_rows):
        cid = row["config_id"]
        pred_km = pred_km_by_cid[cid]
        preds_list = [pred_km] * WINDOW_COUNT
        trues_list = [1.9] * WINDOW_COUNT

        fid_backends = ["cpu_fp32", "gpu_native_fp32"]
        if row["static_gpu"]:
            fid_backends.append("gpu_static_fp32")
        if row["trt"]:
            fid_backends.extend(["trt_fp32", "trt_accel"])

        for be in fid_backends:
            pcsv = raw_dir / "fidelity" / "predictions" / f"{cid}__{be}.csv"
            psha = _write_text(pcsv, _make_fid_pred_csv_text(preds_list, preds_list, trues_list, seg_base=100 + idx))
            ssha = None
            if row["discrete"]:
                sp = raw_dir / "fidelity" / "scores" / f"{cid}__{be}.npy"
                sp.parent.mkdir(parents=True, exist_ok=True)
                os.link(ref_npy_by_cid[cid], sp)
                ssha = sha256_file(sp)
            rec: dict[str, Any] = {
                "config_id": cid,
                "backend": be,
                "bundle_manifest_sha256": bm_sha,
                "pred_csv_sha256": psha,
                "score_npy_sha256": ssha,
                "precision_actual": "fp16" if be == "trt_accel" else "fp32_no_tf32",
                "status": "PASS",
            }
            if be == "cpu_fp32":
                rec["fp32_info"] = {"api": "cpu_fp32"}
            elif be in ("gpu_native_fp32", "gpu_static_fp32"):
                rec["fp32_info"] = {"api": "allow_tf32_false", "matmul_allow_tf32": False, "cudnn_allow_tf32": False}
            elif be in ("trt_fp32", "trt_accel"):
                esha = _hex_hash(f"engine:{cid}:{be}")
                esize = 1_000_000 + idx * 1000 + (0 if be == "trt_fp32" else 500)
                engine_shas[(cid, be)] = esha
                engine_sizes[(cid, be)] = esize
                rec["engine_sha256"] = esha
                rec["engine_size_bytes"] = esize
                rec["no_tf32"] = True
                rec["command"] = ["/usr/src/tensorrt/bin/trtexec", "--noTF32", f"--onnx={cid}.onnx"]
                if be == "trt_accel":
                    rec["fallback_used"] = False
                    rec["protected_fp32_layers"] = []
            _write_json(raw_dir / "fidelity" / "records" / f"{cid}__{be}.json", rec)

        if row["trt"]:
            pcsv_p = raw_dir / "fidelity" / "predictions" / f"{cid}__trt_fp16_probe.csv"
            psha_p = _write_text(pcsv_p, _make_fid_pred_csv_text(preds_list, preds_list, trues_list, seg_base=100 + idx))
            if row["discrete"]:
                sp_p = raw_dir / "fidelity" / "scores" / f"{cid}__trt_fp16_probe.npy"
                os.link(ref_npy_by_cid[cid], sp_p)
            _write_json(
                raw_dir / "fidelity" / "probes" / f"{cid}__trt_fp16_probe.json",
                {
                    "config_id": cid, "backend": "trt_fp16_probe", "bundle_manifest_sha256": bm_sha,
                    "pred_csv_sha256": psha_p, "precision_actual": "fp16",
                    "engine_sha256": engine_shas[(cid, "trt_accel")], "engine_size_bytes": engine_sizes[(cid, "trt_accel")],
                    "status": "PASS",
                },
            )

        is_neural = row["kind"] in ("neural", "nativeq-target")
        active_p = 168_084 if row["method"] == "CPK-Net" else (120_834 if is_neural else 0)
        pbuf_b = 8_875 if is_neural else 0
        proto_rows = 71 if (row["method"] == "CPK-Net" and row["density"] == "12.5%") else (560 if row["method"] == "CPK-Net" else 0)
        proto_b = proto_rows * 456
        ref_b = 0 if is_neural else 8_000_000
        deploy_b = (active_p * 4 + pbuf_b + proto_b) if is_neural else ref_b
        static_assets.append({
            "config_id": cid, "total_params": active_p, "active_params": active_p, "inactive_params": 0,
            "active_param_bytes_fp32": active_p * 4, "persistent_buffer_count": 48 if is_neural else 0,
            "persistent_buffer_bytes": pbuf_b, "active_prototype_rows": proto_rows, "active_prototype_bytes": proto_b,
            "training_accumulator_bytes": 0, "reference_library_bytes": ref_b,
            "expanded_table_bytes": 2_000_000_000 if row["model"] == "scm_bartlett_mfp_range" else 0,
            "fp32_active_deploy_bytes": deploy_b, "checkpoint_file_bytes": max(deploy_b, 500_000),
            "trt_fp32_engine_bytes": engine_sizes.get((cid, "trt_fp32")), "trt_accel_engine_bytes": engine_sizes.get((cid, "trt_accel")),
            "peak_rss_bytes": 400_000_000, "peak_cuda_allocated_bytes": 20_000_000, "peak_cuda_reserved_bytes": 40_000_000,
            "macs_flop_counter": 1_000_000,
        })
    _write_json(raw_dir / "static_resources" / "static_footprint_raw.json", {"bundle_manifest_sha256": bm_sha, "assets": static_assets})

    eq_100 = [int(round(i * 699 / 99.0)) for i in range(100)]
    tmpl_dir = base_dir / "_templates"
    tmpl_dir.mkdir()
    shared_ina_norm_p = tmpl_dir / "shared_norm_ina.csv"
    shared_ina_norm_sha = _write_text(shared_ina_norm_p, _make_ina_csv_text(100.0, 160.0, 0.2, 8.0))
    shared_gpu_norm_p = tmpl_dir / "shared_norm_gpu.csv"
    shared_gpu_norm_sha = _write_text(shared_gpu_norm_p, _make_gpufreq_csv_text(100.0, 160.0, 0.2, 52.0))
    shared_ts_norm_p = tmpl_dir / "shared_norm_ts.txt"
    shared_ts_norm_sha = _write_text(shared_ts_norm_p, _make_tegrastats_txt(52.0))
    shared_rep_ina_p = tmpl_dir / "shared_rep_ina.csv"
    shared_rep_ina_sha = _write_text(shared_rep_ina_p, _make_ina_csv_text(165.0, 225.0, 0.05, 5.5))
    shared_rep_gpu_p = tmpl_dir / "shared_rep_gpu.csv"
    shared_rep_gpu_sha = _write_text(shared_rep_gpu_p, _make_gpufreq_csv_text(165.0, 225.0, 0.2, 47.0))
    shared_rep_ts_p = tmpl_dir / "shared_rep_ts.txt"
    shared_rep_ts_sha = _write_text(shared_rep_ts_p, _make_tegrastats_txt(47.0))
    shared_cool_norm_p = tmpl_dir / "shared_cool_norm.csv"
    shared_cool_norm_sha = _write_text(shared_cool_norm_p, _make_cooldown_csv_text(230.0, 35.0, 50.0, 46.5))

    shared_ina_skip_p = tmpl_dir / "shared_skip_ina.csv"
    shared_ina_skip_sha = _write_text(shared_ina_skip_p, _make_ina_csv_text(100.0, 160.0, 0.2, 10.0))
    shared_gpu_skip_p = tmpl_dir / "shared_skip_gpu.csv"
    shared_gpu_skip_sha = _write_text(shared_gpu_skip_p, _make_gpufreq_csv_text(100.0, 160.0, 0.2, 55.0))
    shared_ts_skip_p = tmpl_dir / "shared_skip_ts.txt"
    shared_ts_skip_sha = _write_text(shared_ts_skip_p, _make_tegrastats_txt(55.0))
    shared_cool_skip_p = tmpl_dir / "shared_cool_skip.csv"
    shared_cool_skip_sha = _write_text(shared_cool_skip_p, _make_cooldown_csv_text(200.0, 35.0, 54.0, 46.5))

    lat_tmpl: dict[tuple[str, str], tuple[Path, str]] = {}
    pwr_win_tmpl: dict[tuple[str, str], tuple[Path, str]] = {}
    for row in plan_rows:
        cid = row["config_id"]
        pk = pred_km_by_cid[cid]
        if row["latency"]:
            for tag, idxs, w, sa, sb in (
                ("cpu700", list(range(WINDOW_COUNT)), 20.0, 2.0, 0.0),
                ("gpu700", list(range(WINDOW_COUNT)), 10.0, 2.0, 0.5),
                ("cpu100", eq_100, 250.0, 5.0, 0.0),
            ):
                p = tmpl_dir / f"lat_{cid}_{tag}.csv"
                lat_tmpl[(cid, tag)] = (p, _write_text(p, _make_latency_csv_text(idxs, w, stage_a=sa, stage_b=sb, pred_km=pk)))
        if row["power"]:
            for tag, txt in (
                ("sust_norm", _make_power_windows_csv_text(100.0, 160.0, 50.0, pred_km=pk)),
                ("rep_norm", _make_power_windows_csv_text(165.0, 225.0, 50.0, is_replay=True, pred_km=pk)),
                ("sust_skip", _make_power_windows_csv_text(100.0, 160.0, 1200.0, pred_km=pk)),
                ("fc_skip", _make_power_windows_csv_text(165.0, 180.0, 1200.0, is_fast_check=True, pred_km=pk)),
            ):
                p = tmpl_dir / f"pwr_{cid}_{tag}.csv"
                pwr_win_tmpl[(cid, tag)] = (p, _write_text(p, txt))

    for mode in ("15W", "10W"):
        mode_dir = raw_dir / mode
        contract = POWER_MODE_CONTRACTS[mode]
        _write_json(
            mode_dir / "mode_check.json",
            {
                "expected_mode": mode, "status": "PASS",
                "actual": {
                    "nvpmodel_q_rc": 0, "mode_name": contract["mode_name"], "mode_id": contract["mode_id"],
                    "active_conf_basename": contract["conf_basename"], "cpu_online": contract["online_cpus"],
                    "cpu_freqs": {f"cpu{c}": {"scaling_max_freq_khz": contract["cpu_max_khz"], "scaling_governor": "schedutil"} for c in contract["cpu_indices"]},
                    "gpu_max_freq_hz": contract["gpu_max_hz"], "gpu_governor": "nvhost_podgov", "nvfancontrol": "active",
                    "template_section": {"found_section": True, "tpc_pg_mask": contract["tpc_pg_mask"], "emc_max_freq": contract["emc_max_hz"]},
                },
            },
        )
        bid = f"idle_{mode}_001"
        bdir = mode_dir / "baselines"
        b_ina_sha = _write_text(bdir / f"{bid}_ina3221.csv", _make_ina_csv_text(10.0, 40.0, 0.2, 5.0))
        b_gpu_sha = _write_text(bdir / f"{bid}_gpufreq.csv", _make_gpufreq_csv_text(10.0, 40.0, 0.2, 45.0, contract["cpu_max_khz"]))
        b_ts_sha = _write_text(bdir / f"{bid}_tegrastats.txt", _make_tegrastats_txt(45.0))
        _write_json(
            bdir / f"{bid}.json",
            {
                "baseline_id": bid, "power_mode": mode, "vdd_in_w_mean": 5.0, "tj_c_mean": 45.0,
                "file_sha256s": {f"{bid}_ina3221.csv": b_ina_sha, f"{bid}_gpufreq.csv": b_gpu_sha, f"{bid}_tegrastats.txt": b_ts_sha},
            },
        )
        probes = {
            r["config_id"]: {"probe_10win_mean_ms": 250.0 if r["config_id"] == "aca_Q3_full" else 20.0, "use_equidistant_100": r["config_id"] == "aca_Q3_full"}
            for r in plan_rows if r["latency"] and r["method"] != "CPK-Net"
        }
        _write_json(mode_dir / "slow_probe.json", {"power_mode": mode, "equidistant_100_indices": eq_100, "probes": probes})

        keys = build_expected_keys(plan_rows, modes=(mode,), rounds=ROUNDS)
        for _m, rnd, kind, be, cid in keys:
            att_dir = mode_dir / "records" / kind / f"{rnd}_{be}_{cid}" / "attempt_1"
            att_dir.mkdir(parents=True, exist_ok=True)
            fid_be = t11_sum.BENCHMARK_BACKEND_TO_FIDELITY[be]
            esha = engine_shas.get((cid, fid_be)) if be in ("trt_fp32", "trt_accel") else None
            fp32_info = {"api": "allow_tf32_false", "matmul_allow_tf32": False, "cudnn_allow_tf32": False} if be in ("gpu_native", "gpu_static") else {"api": "cpu_fp32"}
            is_trt = be in ("trt_fp32", "trt_accel")
            if kind == "latency":
                tag = "cpu100" if (be == "cpu1" and cid == "aca_Q3_full") else ("cpu700" if be in ("cpu1", "cpu4") else "gpu700")
                src_p, fsha = lat_tmpl[(cid, tag)]
                os.link(src_p, att_dir / "per_window.csv")
                meta = {
                    "schema": BATCH_SCHEMA_VERSION, "key": [mode, rnd, kind, be, cid], "power_mode": mode, "round": rnd,
                    "block_seed": 2026 + rnd, "kind": kind, "backend": be, "config_id": cid, "attempt": 1,
                    "bundle_manifest_sha256": bm_sha, "engine_sha256": esha, "fp32_info": fp32_info,
                    "no_tf32": True if is_trt else None,
                    "command": ["/usr/src/tensorrt/bin/trtexec", "--noTF32"] if is_trt else None,
                    "status": "PASS", "valid": True, "file_sha256s": {"per_window.csv": fsha},
                }
            else:
                is_skip = be == "cpu4" and cid == "aca_Q3_full"
                fshas: dict[str, str] = {}
                if is_skip:
                    links = [
                        ("sustained_ina3221.csv", shared_ina_skip_p, shared_ina_skip_sha),
                        ("sustained_windows.csv", *pwr_win_tmpl[(cid, "sust_skip")]),
                        ("sustained_gpufreq.csv", shared_gpu_skip_p, shared_gpu_skip_sha),
                        ("sustained_tegrastats.txt", shared_ts_skip_p, shared_ts_skip_sha),
                        ("fast_check_10win.csv", *pwr_win_tmpl[(cid, "fc_skip")]),
                        ("cooldown_thermal.csv", shared_cool_skip_p, shared_cool_skip_sha),
                    ]
                else:
                    links = [
                        ("sustained_ina3221.csv", shared_ina_norm_p, shared_ina_norm_sha),
                        ("sustained_windows.csv", *pwr_win_tmpl[(cid, "sust_norm")]),
                        ("sustained_gpufreq.csv", shared_gpu_norm_p, shared_gpu_norm_sha),
                        ("sustained_tegrastats.txt", shared_ts_norm_p, shared_ts_norm_sha),
                        ("replay_1hz_windows.csv", *pwr_win_tmpl[(cid, "rep_norm")]),
                        ("replay_1hz_ina3221_50ms.csv", shared_rep_ina_p, shared_rep_ina_sha),
                        ("replay_1hz_gpufreq.csv", shared_rep_gpu_p, shared_rep_gpu_sha),
                        ("replay_1hz_tegrastats.txt", shared_rep_ts_p, shared_rep_ts_sha),
                        ("cooldown_thermal.csv", shared_cool_norm_p, shared_cool_norm_sha),
                    ]
                for fn, src_p, fsha in links:
                    os.link(src_p, att_dir / fn)
                    fshas[fn] = fsha
                meta = {
                    "schema": BATCH_SCHEMA_VERSION, "key": [mode, rnd, kind, be, cid], "power_mode": mode, "round": rnd,
                    "block_seed": 2026 + rnd, "kind": kind, "backend": be, "config_id": cid, "attempt": 1,
                    "baseline_id": bid, "bundle_manifest_sha256": bm_sha, "engine_sha256": esha, "fp32_info": fp32_info,
                    "no_tf32": True if is_trt else None,
                    "command": ["/usr/src/tensorrt/bin/trtexec", "--noTF32"] if is_trt else None,
                    "sustained_start_mono_s": 100.0, "sustained_stop_mono_s": 160.0,
                    "steady_start_mono_s": 115.0, "steady_stop_mono_s": 160.0,
                    "replay_1hz_skipped": is_skip,
                    "replay_start_mono_s": None if is_skip else 165.0, "replay_stop_mono_s": None if is_skip else 225.0,
                    "replay_steady_start_mono_s": None if is_skip else 180.0, "replay_steady_stop_mono_s": None if is_skip else 225.0,
                    "cooldown_passed": True, "status": "PASS", "valid": True, "file_sha256s": fshas,
                }
            meta_sha = _write_json(att_dir / "meta.json", meta)
            _write_json(
                mode_dir / "markers" / f"{kind}__r{rnd}__{be}__{cid}.done.json",
                {"status": "COMPLETE", "key": [mode, rnd, kind, be, cid], "valid_attempt": 1, "attempt_relpath": f"records/{kind}/{rnd}_{be}_{cid}/attempt_1", "meta_sha256": meta_sha},
            )

    shutil.rmtree(tmpl_dir)
    rm_sha = _seal_results_manifest(raw_dir)
    return {
        "base_dir": str(base_dir), "bundle_dir": str(bundle_dir), "raw_dir": str(raw_dir),
        "asset_plan": str(synth_plan_csv), "gates_json": str(gates_json_path),
        "bundle_manifest_sha256": bm_sha, "results_manifest_sha256": rm_sha, "code_sha256": code_sha,
        "pred_km_by_cid": pred_km_by_cid,
        "all_config_ids": sorted(pred_km_by_cid.keys()),
    }


def _normalize_finding_paths(
    findings: list[str],
    *,
    raw_dir: Path | None = None,
    bundle_dir: Path | None = None,
) -> list[str]:
    """Normalize per-clone temporary directory prefixes so clean-control subtraction is path-invariant."""
    repls: list[tuple[str, str]] = []
    for p, tag in ((raw_dir, "<RAW_DIR>"), (bundle_dir, "<BUNDLE_DIR>")):
        if p is None:
            continue
        cands = {str(p), str(p.resolve())}
        for c in sorted(cands, key=len, reverse=True):
            if c:
                repls.append((c, tag))
    out: list[str] = []
    for msg in findings:
        norm = msg
        for old, new in repls:
            norm = norm.replace(old, new)
        out.append(norm)
    return out


def _classify_failures(failures: list[str]) -> tuple[list[str], list[str]]:
    """Classify findings strictly into manifest/seal/digest integrity layer vs semantic layer."""
    hash_only: list[str] = []
    semantic: list[str] = []
    hash_tokens = (
        "CHK-SEAL-MANIFEST-",
        "results_manifest SHA256 mismatch",
        "results_manifest size mismatch",
        "results_manifest missing or symlinked file",
        "results_manifest total_bytes",
        "results_manifest.sha256",
        "unlisted files on disk",
        "meta_sha256 mismatch",
        "pred_csv_sha256 mismatch",
        "score_npy_sha256 mismatch",
        "SHA256 mismatch on",
    )
    for f in failures:
        if any(tok in f for tok in hash_tokens):
            hash_only.append(f)
        else:
            semantic.append(f)
    return hash_only, semantic


def _find_unrelated_findings(
    new_findings: list[str],
    all_config_ids: list[str],
    allowed_config_ids: set[str] | None,
) -> list[str]:
    """Return any finding in new_findings referencing a config_id outside allowed_config_ids."""
    if allowed_config_ids is None:
        return []
    disallowed = [cid for cid in all_config_ids if cid not in allowed_config_ids]
    if not disallowed:
        return []
    pat = re.compile(r"(?<![A-Za-z0-9_])(?:" + "|".join(re.escape(c) for c in disallowed) + r")(?![A-Za-z0-9_])")
    return [f for f in new_findings if pat.search(f)]


def _rule_matches(rule: RuleTuple, findings: list[str]) -> tuple[bool, str | None]:
    chk_tok, ent_toks, reason_tok = rule
    for msg in findings:
        if chk_tok in msg and all(e in msg for e in ent_toks) and reason_tok in msg:
            return True, msg
    return False, None


def _validate_post_check(case_id: str, post_check: dict[str, Any]) -> tuple[bool, str]:
    if case_id == "F04d_fid_tampered_pred_with_bundle_resigned":
        fr = post_check.get("fidelity_row", {})
        ok = fr.get("status") == "FAIL" and fr.get("gate_basis") == "historical_csv" and fr.get("status_vs_historical_csv") == "FAIL"
        return ok, "ok" if ok else f"F04d bad fidelity_row={fr}"
    if case_id == "F04e_fid_tampered_pred_and_ref_no_bundle_resigned":
        fr = post_check.get("fidelity_row", {})
        ok = fr.get("status") == "FAIL" and "[CHK-BUNDLE-HIST-MISSING]" in str(fr.get("fail_reason", ""))
        return ok, "ok" if ok else f"F04e bad fidelity_row={fr}"
    if case_id == "F04f_discrete_csv_offgrid_disagrees_with_npy_resigned":
        fr = post_check.get("fidelity_row", {})
        ok = fr.get("status") == "FAIL" and "[CHK-FID-DISC-GRID-ARGMAX]" in str(fr.get("fail_reason", ""))
        return ok, "ok" if ok else f"F04f bad fidelity_row={fr}"
    if case_id == "F05a_wrong_ref_range_with_bundle_resigned":
        fr = post_check.get("fidelity_row", {})
        ok = fr.get("status") == "FAIL" and "disagrees with authoritative reference" in str(fr.get("fail_reason", ""))
        return ok, "ok" if ok else f"F05a bad fidelity_row={fr}"
    if case_id == "F05c_forged_dual_ref_manifest_bypass_resigned":
        fr = post_check.get("fidelity_row", {})
        ok = (
            fr.get("gate_basis") == "historical_csv"
            and fr.get("status") == "FAIL"
            and fr.get("status_vs_historical_csv") == "FAIL"
            and fr.get("status_vs_haiqin_ieee_fp32") == "PASS"
            and fr.get("r2_scope_status") == "FAIL"
        )
        return ok, "ok" if ok else f"F05c bad fidelity_row={fr}"
    if case_id in ("F08a_lat_exact_cv_10pct_resigned", "F08c_lat_exact_math_cv_10pct_fp64_round_down"):
        la = post_check.get("latency_agg", {})
        ok = la.get("cv_passed") == "0"
        return ok, "ok" if ok else f"{case_id} bad latency_agg={la}"
    if case_id == "F08b_pwr_exact_cv_10pct_resigned":
        pa = post_check.get("power_agg", {})
        ok = pa.get("cv_passed") == "0"
        return ok, "ok" if ok else f"F08b bad power_agg={pa}"
    if case_id == "F08d_lat_cv_9p99pct_pass_control":
        la = post_check.get("latency_agg", {})
        try:
            cv_val = float(la.get("cv", "999"))
        except ValueError:
            cv_val = 999.0
        ok = la.get("cv_passed") == "1" and cv_val < 0.10
        return ok, "ok" if ok else f"F08d bad latency_agg={la}"
    if case_id == "F09a_lat_exact_1000ms_timeout_resigned":
        lr = post_check.get("latency_row", {})
        la = post_check.get("latency_agg", {})
        ok = (
            lr.get("overrun_count") == "1"
            and lr.get("zero_overrun_full_replay") == "0"
            and la.get("total_overrun_count") == "3"
            and la.get("all_rounds_zero_overrun_full_replay") == "0"
        )
        return ok, "ok" if ok else f"F09a bad post_check={post_check}"
    if case_id == "F09b_lat_999p999ms_no_timeout_control":
        lr = post_check.get("latency_row", {})
        la = post_check.get("latency_agg", {})
        ok = (
            lr.get("overrun_count") == "0"
            and lr.get("zero_overrun_full_replay") == "1"
            and la.get("total_overrun_count") == "0"
            and la.get("all_rounds_zero_overrun_full_replay") == "1"
        )
        return ok, "ok" if ok else f"F09b bad post_check={post_check}"
    if case_id == "F09d_power_1hz_exact_1000ms_overrun_resigned":
        pr = post_check.get("power_row", {})
        pa = post_check.get("power_agg", {})
        ok = (
            pr.get("replay_1hz_deadline_overrun") == "1"
            and pr.get("replay_1hz_overrun_count") == "1"
            and pa.get("replay_1hz_compliant_rounds") == "2"
        )
        return ok, "ok" if ok else f"F09d bad post_check={post_check}"
    return True, "ok"


def _evaluate_exact_match(
    case_id: str,
    *,
    variant: str,
    actual_status: str,
    actual_layer: str,
    new_findings: list[str],
    mutated_failures: list[str],
    unrelated_findings: list[str],
    hash_error_count: int,
    semantic_error_count: int,
    post_check: dict[str, Any],
) -> tuple[bool, list[dict[str, Any]], list[str]]:
    spec = REQUIRED_RULES[case_id]
    reasons: list[str] = []
    rule_results: list[dict[str, Any]] = []

    if actual_status == "EXCEPTION":
        reasons.append("unexpected EXCEPTION status (forbidden)")
    if actual_status != spec["expect_status"]:
        reasons.append(f"status {actual_status!r} != expected {spec['expect_status']!r}")
    if actual_layer != spec["expected_layer"]:
        reasons.append(f"layer {actual_layer!r} != expected {spec['expected_layer']!r}")

    if variant.startswith("resigned") and spec["expect_status"] == "FAIL":
        if hash_error_count != 0:
            reasons.append(f"resigned FAIL case has hash_error_count={hash_error_count} != 0")
    if spec["expect_status"] == "PASS":
        if hash_error_count != 0 or semantic_error_count != 0 or new_findings:
            reasons.append(f"PASS control had unexpected findings: new={new_findings[:3]}")

    if unrelated_findings:
        reasons.append(f"unrelated_findings non-empty ({len(unrelated_findings)}): {unrelated_findings[:2]}")

    for rule in spec.get("required_rules", []):
        matched, msg = _rule_matches(rule, new_findings)
        rule_results.append({"scope": "new_findings", "rule": list(rule), "matched": matched, "matched_msg": msg})
        if not matched:
            reasons.append(f"UNMATCHED required rule in new_findings: {rule}")

    for rule in spec.get("required_mutated_rules", []):
        matched, msg = _rule_matches(rule, mutated_failures)
        rule_results.append({"scope": "mutated_failures", "rule": list(rule), "matched": matched, "matched_msg": msg})
        if not matched:
            reasons.append(f"UNMATCHED required rule in mutated_failures: {rule}")

    pc_ok, pc_msg = _validate_post_check(case_id, post_check)
    if not pc_ok:
        reasons.append(f"post_check failed: {pc_msg}")

    return len(reasons) == 0, rule_results, reasons


def _format_expected_error(spec: dict[str, Any]) -> str:
    parts = [f"status={spec['expect_status']}", f"layer={spec['expected_layer']}"]
    for scope_key, tag in (("required_rules", "delta"), ("required_mutated_rules", "mutated")):
        for chk, ents, rsn in spec.get(scope_key, []):
            parts.append(f"{tag}:({chk} & {'+'.join(ents)} & {rsn})")
    return " ; ".join(parts)


def run_synth_mutation_case(
    base_info: dict[str, Any],
    cases_root: Path,
    evidence_dir: Path,
    *,
    case_id: str,
    fault_class: str,
    variant: str,
    description: str,
    mutate_fn: Callable[[Path, Path, Path, Path], dict[str, Any] | None],
    clean_control_failures: list[str],
    clean_control_label: str,
    pass_bundle_dir: bool = True,
    suite_part: str = "synth_pass_baseline",
) -> dict[str, Any]:
    spec = REQUIRED_RULES[case_id]
    cdir = cases_root / case_id
    if cdir.exists():
        shutil.rmtree(cdir)
    _clone_tree_hardlink(Path(base_info["base_dir"]), cdir)
    raw_dir, bundle_dir, asset_plan, gates_json, out_dir = (
        cdir / "raw",
        cdir / "bundle",
        cdir / "synth_asset_plan.csv",
        cdir / "gates.json",
        cdir / "audit_out",
    )
    extra = mutate_fn(raw_dir, bundle_dir, asset_plan, gates_json) or {}

    t0 = time.perf_counter()
    try:
        summary = t11_sum.audit_topic11_results(
            raw_dir=raw_dir,
            output_dir=out_dir,
            asset_plan=asset_plan,
            bundle_dir=bundle_dir if pass_bundle_dir else None,
            modes=("15W", "10W"),
            gates_json=gates_json,
            project_root=PROJECT_ROOT,
        )
        status = summary["status"]
        mutated_failures = list(summary["failures"])
    except Exception as exc:
        summary = None
        status = "EXCEPTION"
        mutated_failures = [f"{type(exc).__name__}: {exc}"]
    dt = round(time.perf_counter() - t0, 3)

    mutated_norm = _normalize_finding_paths(
        mutated_failures,
        raw_dir=raw_dir,
        bundle_dir=bundle_dir if pass_bundle_dir else None,
    )
    new_findings = sorted(set(mutated_norm) - set(clean_control_failures))
    unrelated_findings = _find_unrelated_findings(
        new_findings,
        base_info["all_config_ids"],
        spec.get("allowed_config_ids"),
    )
    hash_errs, sem_errs = _classify_failures(new_findings)

    if status == "EXCEPTION":
        interception = "EXCEPTION_CAUGHT"
    elif status == "PASS":
        interception = "MISSED_BLIND_SPOT" if spec["expect_status"] == "FAIL" else "PASS_AS_EXPECTED"
    elif not new_findings:
        # Mutated failed identically to clean control with ZERO new findings!
        interception = "NO_NEW_FINDING_VS_CLEAN_CONTROL"
    elif sem_errs and hash_errs:
        interception = "HASH_AND_SEMANTIC_CAUGHT"
    elif sem_errs:
        interception = "SEMANTIC_CAUGHT"
    else:
        interception = "HASH_ONLY_INTERCEPTED"

    post_check: dict[str, Any] = {}
    if summary is not None and extra.get("inspect_fidelity_key"):
        fcid, fbe = extra["inspect_fidelity_key"]
        for r in csv.DictReader((out_dir / "fidelity_s5_test.csv").open(encoding="utf-8")):
            if r["config_id"] == fcid and r["backend"] == fbe and r["is_formal"] == "1":
                post_check["fidelity_row"] = {
                    k: r[k]
                    for k in (
                        "status",
                        "gate_basis",
                        "status_vs_historical_csv",
                        "status_vs_haiqin_ieee_fp32",
                        "r2_scope_status",
                        "abs_delta_mae_m",
                        "max_abs_diff_m",
                        "fail_reason",
                    )
                }
    if summary is not None and extra.get("inspect_latency_key"):
        pm, rnd, be, cid = extra["inspect_latency_key"]
        for r in csv.DictReader((out_dir / "latency_summary.csv").open(encoding="utf-8")):
            if r["power_mode"] == pm and int(r["round"]) == rnd and r["backend"] == be and r["config_id"] == cid:
                post_check["latency_row"] = {k: r[k] for k in ("mean_wall_ms", "max_wall_ms", "overrun_count", "zero_overrun_full_replay")}
        for r in csv.DictReader((out_dir / "latency_aggregated.csv").open(encoding="utf-8")):
            if r["power_mode"] == pm and r["backend"] == be and r["config_id"] == cid:
                post_check["latency_agg"] = {k: r[k] for k in ("cv", "cv_passed", "total_overrun_count", "all_rounds_zero_overrun_full_replay")}
    if summary is not None and extra.get("inspect_power_key"):
        pm, rnd, be, cid = extra["inspect_power_key"]
        for r in csv.DictReader((out_dir / "power_telemetry.csv").open(encoding="utf-8")):
            if r["power_mode"] == pm and int(r["round"]) == rnd and r["backend"] == be and r["config_id"] == cid:
                post_check["power_row"] = {k: r[k] for k in ("sustained_ina_samples", "sustained_vdd_in_mean_w", "replay_1hz_skipped", "replay_1hz_deadline_overrun", "replay_1hz_overrun_count", "replay_1hz_actual_hz", "cooldown_duration_s", "cooldown_passed")}
        for r in csv.DictReader((out_dir / "power_aggregated.csv").open(encoding="utf-8")):
            if r["power_mode"] == pm and r["backend"] == be and r["config_id"] == cid:
                post_check["power_agg"] = {k: r[k] for k in ("cv", "cv_passed", "replay_1hz_measured_rounds", "replay_1hz_compliant_rounds")}

    exact_ok, rule_results, eval_reasons = _evaluate_exact_match(
        case_id,
        variant=variant,
        actual_status=status,
        actual_layer=interception,
        new_findings=new_findings,
        mutated_failures=mutated_norm,
        unrelated_findings=unrelated_findings,
        hash_error_count=len(hash_errs),
        semantic_error_count=len(sem_errs),
        post_check=post_check,
    )

    ev_path = evidence_dir / f"{case_id}.json"
    _write_json(
        ev_path,
        {
            "fault_id": spec["fault_id"],
            "case_id": case_id,
            "suite_part": suite_part,
            "clean_control": clean_control_label,
            "pass_bundle_dir": pass_bundle_dir,
            "actual_status": status,
            "actual_layer": interception,
            "exact_match": exact_ok,
            "eval_reasons": eval_reasons,
            "rule_results": rule_results,
            "hash_error_count": len(hash_errs),
            "semantic_error_count": len(sem_errs),
            "new_findings_count": len(new_findings),
            "new_findings": new_findings[:50],
            "unrelated_findings": unrelated_findings[:20],
            "post_check": post_check,
        },
    )
    shutil.rmtree(cdir, ignore_errors=True)

    matched_msgs = [rr["matched_msg"] for rr in rule_results if rr["matched"] and rr["matched_msg"]]
    actual_err_str = " | ".join(matched_msgs[:4]) if matched_msgs else (
        sem_errs[0] if sem_errs else (hash_errs[0] if hash_errs else ("PASS" if status == "PASS" else "; ".join(eval_reasons)))
    )
    return {
        "fault_id": spec["fault_id"],
        "case_id": case_id,
        "suite_part": suite_part,
        "fault_class": fault_class,
        "variant": variant,
        "target_check_id": spec["target_check_id"],
        "target_config_id": spec["target_config_id"],
        "target_backend": spec["target_backend"],
        "target_record": spec["target_record"],
        "mutation_description": description,
        "clean_control": clean_control_label,
        "expected_error": _format_expected_error(spec),
        "actual_error": actual_err_str if exact_ok else f"MISMATCH({'; '.join(eval_reasons)}) :: {actual_err_str}",
        "new_findings": json.dumps(new_findings[:20], ensure_ascii=False),
        "unrelated_findings": json.dumps(unrelated_findings[:10], ensure_ascii=False),
        "exact_match": exact_ok,
        "expected": spec["expect_status"],
        "actual_status": status,
        "actual_layer": interception,
        "target_check_hit": exact_ok,
        "matched_check_id": spec["target_check_id"] if exact_ok else f"FAIL:{'; '.join(eval_reasons[:2])}",
        "hash_error_count": len(hash_errs),
        "semantic_error_count": len(sem_errs),
        "post_check_json": json.dumps(post_check, ensure_ascii=False),
        "evidence_path": f"case_evidence/{case_id}.json",
        "elapsed_s": dt,
    }


def _make_direct_api_row(
    case_id: str,
    *,
    fault_class: str,
    variant: str,
    description: str,
    ok: bool,
    actual_status: str,
    actual_layer: str,
    actual_error: str,
    post_check: Any,
    evidence_dir: Path,
    suite_part: str = "direct_api",
    clean_control: str = "direct_api_unit_invariant",
    semantic_count: int = 1,
) -> dict[str, Any]:
    spec = REQUIRED_RULES[case_id]
    ev_path = evidence_dir / f"{case_id}.json"
    _write_json(
        ev_path,
        {
            "fault_id": spec["fault_id"],
            "case_id": case_id,
            "suite_part": suite_part,
            "actual_status": actual_status,
            "actual_layer": actual_layer,
            "exact_match": ok,
            "actual_error": actual_error,
            "post_check": post_check,
        },
    )
    return {
        "fault_id": spec["fault_id"],
        "case_id": case_id,
        "suite_part": suite_part,
        "fault_class": fault_class,
        "variant": variant,
        "target_check_id": spec["target_check_id"],
        "target_config_id": spec["target_config_id"],
        "target_backend": spec["target_backend"],
        "target_record": spec["target_record"],
        "mutation_description": description,
        "clean_control": clean_control,
        "expected_error": f"status={spec['expect_status']} ; layer={spec['expected_layer']} ; check={spec['target_check_id']}",
        "actual_error": actual_error,
        "new_findings": json.dumps([actual_error] if ok else [], ensure_ascii=False),
        "unrelated_findings": "[]",
        "exact_match": ok,
        "expected": spec["expect_status"],
        "actual_status": actual_status,
        "actual_layer": actual_layer,
        "target_check_hit": ok,
        "matched_check_id": spec["target_check_id"] if ok else f"FAIL:{actual_error}",
        "hash_error_count": 0,
        "semantic_error_count": semantic_count if ok else 0,
        "post_check_json": json.dumps(post_check, ensure_ascii=False),
        "evidence_path": f"case_evidence/{case_id}.json",
        "elapsed_s": 0.0,
    }


def run_full_68_suite(
    work_dir: Path,
    out_dir: Path,
    *,
    real_raw_dir: Path | None = None,
    real_bundle_dir: Path | None = None,
    real_gates_dir: Path | None = None,
    r1_matrix_csv: Path | None = None,
    allow_stdlib_skip_f14e: bool = False,
) -> dict[str, Any]:
    work_dir.mkdir(parents=True, exist_ok=True)
    out_dir.mkdir(parents=True, exist_ok=True)
    evidence_dir = out_dir / "case_evidence"
    evidence_dir.mkdir(parents=True, exist_ok=True)
    real_plan = PROJECT_ROOT / "scripts/remote_workflow/jetson_pack/configs/asset-plan.csv"

    r1_hist_by_case: dict[str, dict[str, str]] = {}
    if r1_matrix_csv and r1_matrix_csv.is_file():
        for r in csv.DictReader(r1_matrix_csv.open(encoding="utf-8")):
            r1_hist_by_case[r["case_id"]] = r

    base_dir = work_dir / "base_synth"
    base_info = build_clean_r2_synthetic_baseline(base_dir, real_plan)
    pk_map: dict[str, float] = base_info["pred_km_by_cid"]
    pk_cpk = pk_map["cpk_Q3_sparse"]
    pk_aca = pk_map["aca_Q3_full"]

    # Matched clean control #1: pass_bundle_dir=True (MUST be 100% PASS, 0 failures)
    base_out = work_dir / "base_audit_out"
    base_summary = t11_sum.audit_topic11_results(
        raw_dir=base_info["raw_dir"],
        output_dir=base_out,
        asset_plan=base_info["asset_plan"],
        bundle_dir=base_info["bundle_dir"],
        modes=("15W", "10W"),
        gates_json=base_info["gates_json"],
        project_root=PROJECT_ROOT,
    )
    if base_summary["status"] != "PASS" or base_summary["failure_count"] != 0:
        raise RuntimeError(f"Clean R2 baseline (with bundle_dir) FAILED! status={base_summary['status']}, failures={base_summary['failures'][:10]}")
    clean_with_bundle_fails: list[str] = _normalize_finding_paths(
        list(base_summary["failures"]),
        raw_dir=Path(base_info["raw_dir"]),
        bundle_dir=Path(base_info["bundle_dir"]),
    )
    clean_with_bundle_label = f"pass_bundle_dir=True:status={base_summary['status']}(failures={len(clean_with_bundle_fails)})"

    # Matched clean control #2: pass_bundle_dir=False (MUST fail closed with CHK-BUNDLE-DIR-REQUIRED & CHK-BUNDLE-HIST-MISSING on cpk_Q3_sparse/cpu_fp32!)
    base_nobundle_out = work_dir / "base_nobundle_audit_out"
    base_nobundle_summary = t11_sum.audit_topic11_results(
        raw_dir=base_info["raw_dir"],
        output_dir=base_nobundle_out,
        asset_plan=base_info["asset_plan"],
        bundle_dir=None,
        modes=("15W", "10W"),
        gates_json=base_info["gates_json"],
        project_root=PROJECT_ROOT,
    )
    clean_no_bundle_fails: list[str] = _normalize_finding_paths(
        list(base_nobundle_summary["failures"]),
        raw_dir=Path(base_info["raw_dir"]),
        bundle_dir=None,
    )
    clean_no_bundle_label = f"pass_bundle_dir=False:status={base_nobundle_summary['status']}(failures={len(clean_no_bundle_fails)})"
    clean_no_bundle_fail_closed_ok = (
        base_nobundle_summary["status"] == "FAIL"
        and any("[CHK-BUNDLE-DIR-REQUIRED]" in f for f in clean_no_bundle_fails)
        and any("fidelity:cpk_Q3_sparse/cpu_fp32" in f and "[CHK-BUNDLE-HIST-MISSING]" in f for f in clean_no_bundle_fails)
    )
    if not clean_no_bundle_fail_closed_ok:
        raise RuntimeError(
            f"Clean R2 no-bundle control FAILED fail-closed invariant! status={base_nobundle_summary['status']}, "
            f"sample={clean_no_bundle_fails[:5]}"
        )

    cases_root = work_dir / "cases"
    queued_68: list[dict[str, Any]] = []
    queued_new: list[dict[str, Any]] = []

    def add_case(target_list: list[dict[str, Any]], **kw: Any) -> None:
        pass_b = kw.get("pass_bundle_dir", True)
        if "clean_control_failures" not in kw:
            kw["clean_control_failures"] = clean_with_bundle_fails if pass_b else clean_no_bundle_fails
            kw["clean_control_label"] = clean_with_bundle_label if pass_b else clean_no_bundle_label
        target_list.append(kw)

    # ---- F01 ----
    def _f01_del(raw, _b, _p, _g, resign):
        (raw / "15W/markers/latency__r1__cpu4__cpk_Q3_sparse.done.json").unlink()
        shutil.rmtree(raw / "15W/records/latency/1_cpu4_cpk_Q3_sparse")
        if resign:
            _seal_results_manifest(raw)

    add_case(queued_68, case_id="F01a_missing_key_unsigned", fault_class="01_missing_key", variant="unsigned", description="Delete 15W/r1/latency/cpu4/cpk_Q3_sparse marker+record unsigned", mutate_fn=lambda r, b, p, g: _f01_del(r, b, p, g, False))
    add_case(queued_68, case_id="F01b_missing_key_resigned", fault_class="01_missing_key", variant="resigned", description="Delete 15W/r1/latency/cpu4/cpk_Q3_sparse marker+record resigned", mutate_fn=lambda r, b, p, g: _f01_del(r, b, p, g, True))

    def _f01c(raw, _b, _p, _g):
        (raw / "results_manifest.json").unlink()
        (raw / "results_manifest.sha256").unlink()

    add_case(queued_68, case_id="F01c_delete_results_manifest_itself", fault_class="01_missing_key", variant="structural_manifest_removal", description="Delete results_manifest.json + .sha256 completely", mutate_fn=_f01c)

    def _f01d(raw, _b, _p, _g):
        (raw / "fidelity/records/cpk_Q3_sparse__cpu_fp32.json").unlink()
        _seal_results_manifest(raw)

    add_case(queued_68, case_id="F01d_missing_fidelity_record_resigned", fault_class="01_missing_key", variant="resigned", description="Delete formal fidelity record cpk_Q3_sparse__cpu_fp32.json", mutate_fn=_f01d)

    # ---- F02 ----
    def _f02_dup(raw, _b, _p, _g, resign, hidden=False):
        parent = raw / "15W/records/latency/1_cpu4_cpk_Q3_sparse"
        dst = parent / (".attempt_2" if hidden else "attempt_2")
        _clone_tree_hardlink(parent / "attempt_1", dst)
        meta = json.loads((dst / "meta.json").read_text(encoding="utf-8"))
        meta["attempt"] = 2
        _write_json(dst / "meta.json", meta)
        if resign:
            _seal_results_manifest(raw)

    add_case(queued_68, case_id="F02a_dup_valid_attempt_unsigned", fault_class="02_duplicate_valid_attempt", variant="unsigned", description="Add second valid attempt_2 unsigned", mutate_fn=lambda r, b, p, g: _f02_dup(r, b, p, g, False, False))
    add_case(queued_68, case_id="F02b_dup_valid_attempt_resigned", fault_class="02_duplicate_valid_attempt", variant="resigned", description="Add second valid attempt_2 resigned", mutate_fn=lambda r, b, p, g: _f02_dup(r, b, p, g, True, False))
    add_case(queued_68, case_id="F02c_dup_valid_hidden_dot_attempt_resigned", fault_class="02_duplicate_valid_attempt", variant="resigned_hidden_dotdir", description="Add second valid .attempt_2 resigned", mutate_fn=lambda r, b, p, g: _f02_dup(r, b, p, g, True, True))

    def _f02d(raw, _b, _p, _g):
        src = raw / "fidelity/records/cpk_Q3_sparse__cpu_fp32.json"
        _write_text(raw / "fidelity/records/cpk_Q3_sparse__cpu.json", src.read_text(encoding="utf-8"))
        _seal_results_manifest(raw)

    add_case(queued_68, case_id="F02d_dup_fidelity_alias_record_resigned", fault_class="02_duplicate_valid_attempt", variant="resigned", description="Add alias duplicate fidelity record __cpu.json", mutate_fn=_f02d)

    # ---- F03 ----
    def _f03_rev(raw, _b, _p, _g, resign):
        csv_p = raw / "15W/records/latency/1_cpu4_cpk_Q3_sparse/attempt_1/per_window.csv"
        _write_text(csv_p, _make_latency_csv_text(list(reversed(range(WINDOW_COUNT))), 20.0, stage_a=2.0, stage_b=0.0, pred_km=pk_cpk))
        if resign:
            _resign_attempt(raw / "15W", "latency", 1, "cpu4", "cpk_Q3_sparse")
            _seal_results_manifest(raw)

    add_case(queued_68, case_id="F03a_lat_reversed_order_unsigned", fault_class="03_wrong_window_index_order", variant="unsigned", description="Reverse latency per_window.csv 699..0 unsigned", mutate_fn=lambda r, b, p, g: _f03_rev(r, b, p, g, False))
    add_case(queued_68, case_id="F03b_lat_reversed_order_resigned", fault_class="03_wrong_window_index_order", variant="resigned", description="Reverse latency per_window.csv 699..0 resigned", mutate_fn=lambda r, b, p, g: _f03_rev(r, b, p, g, True))

    def _f03c(raw, _b, _p, _g):
        sp = json.loads((raw / "15W/slow_probe.json").read_text(encoding="utf-8"))
        eq = list(reversed(sp["equidistant_100_indices"]))
        _write_text(raw / "15W/records/latency/1_cpu1_aca_Q3_full/attempt_1/per_window.csv", _make_latency_csv_text(eq, 250.0, stage_a=5.0, stage_b=0.0, pred_km=pk_aca))
        _resign_attempt(raw / "15W", "latency", 1, "cpu1", "aca_Q3_full")
        _seal_results_manifest(raw)

    add_case(queued_68, case_id="F03c_slow100_reversed_order_resigned", fault_class="03_wrong_window_index_order", variant="resigned", description="Reverse slow-100 window order resigned", mutate_fn=_f03c)

    def _f03d(raw, _b, _p, _g):
        pcsv, rjson = raw / "fidelity/predictions/cpk_Q3_sparse__cpu_fp32.csv", raw / "fidelity/records/cpk_Q3_sparse__cpu_fp32.json"
        rec = json.loads(rjson.read_text(encoding="utf-8"))
        lines = pcsv.read_text(encoding="utf-8").splitlines()
        lines[1], lines[2] = lines[2], lines[1]
        rec["pred_csv_sha256"] = _write_text(pcsv, "\n".join(lines) + "\n")
        _write_json(rjson, rec)
        _seal_results_manifest(raw)

    add_case(queued_68, case_id="F03d_fid_swapped_rows_resigned", fault_class="03_wrong_window_index_order", variant="resigned", description="Swap row 0 and 1 in fidelity CSV resigned", mutate_fn=_f03d)

    def _f03e(raw, _b, _p, _g):
        _write_text(raw / "15W/records/latency/1_cpu4_cpk_Q3_sparse/attempt_1/per_window.csv", _make_latency_csv_text([0] + list(range(WINDOW_COUNT - 1)), 20.0, stage_a=2.0, stage_b=0.0, pred_km=pk_cpk))
        _resign_attempt(raw / "15W", "latency", 1, "cpu4", "cpk_Q3_sparse")
        _seal_results_manifest(raw)

    add_case(queued_68, case_id="F03e_lat_dup_window_idx_resigned", fault_class="03_wrong_window_index_order", variant="resigned", description="Duplicate window_idx=0 omitted 699 resigned", mutate_fn=_f03e)

    def _f03f(raw, _b, _p, _g):
        pcsv, rjson = raw / "fidelity/predictions/cpk_Q3_sparse__cpu_fp32.csv", raw / "fidelity/records/cpk_Q3_sparse__cpu_fp32.json"
        rec = json.loads(rjson.read_text(encoding="utf-8"))
        rows = list(csv.DictReader(pcsv.read_text(encoding="utf-8").splitlines()))
        cols = list(rows[0].keys())
        out_l = [",".join(cols)]
        for row in rows:
            row["source_segment_idx"] = str(int(row["source_segment_idx"]) + 9999)
            out_l.append(",".join(row[c] for c in cols))
        rec["pred_csv_sha256"] = _write_text(pcsv, "\n".join(out_l) + "\n")
        _write_json(rjson, rec)
        _seal_results_manifest(raw)

    add_case(queued_68, case_id="F03f_fid_wrong_source_segment_idx_resigned", fault_class="03_wrong_window_index_order", variant="resigned", description="Corrupt source_segment_idx +9999 resigned", mutate_fn=_f03f)

    # ---- F04 ----
    def _f04_lat(raw, _b, _p, _g, resign):
        _write_text(raw / "15W/records/latency/1_cpu4_cpk_Q3_sparse/attempt_1/per_window.csv", _make_latency_csv_text(list(range(WINDOW_COUNT)), 20.0, stage_a=2.0, stage_b=0.0, pred_km=999.999))
        if resign:
            _resign_attempt(raw / "15W", "latency", 1, "cpu4", "cpk_Q3_sparse")
            _seal_results_manifest(raw)

    add_case(queued_68, case_id="F04a_lat_tampered_pred_unsigned", fault_class="04_tampered_predictions", variant="unsigned", description="Tamper latency pred_range_km=999.999 unsigned", mutate_fn=lambda r, b, p, g: _f04_lat(r, b, p, g, False))
    add_case(queued_68, case_id="F04b_lat_tampered_pred_resigned", fault_class="04_tampered_predictions", variant="resigned", description="Tamper latency pred_range_km=999.999 resigned", mutate_fn=lambda r, b, p, g: _f04_lat(r, b, p, g, True))

    def _f04c(raw, _b, _p, _g):
        att = raw / "15W/records/power/1_cpu4_cpk_Q3_sparse/attempt_1"
        _write_text(att / "sustained_windows.csv", _make_power_windows_csv_text(100.0, 160.0, 50.0, pred_km=999.999))
        _write_text(att / "replay_1hz_windows.csv", _make_power_windows_csv_text(165.0, 225.0, 50.0, is_replay=True, pred_km="nan"))
        _resign_attempt(raw / "15W", "power", 1, "cpu4", "cpk_Q3_sparse")
        _seal_results_manifest(raw)

    add_case(queued_68, case_id="F04c_pwr_tampered_and_nan_pred_resigned", fault_class="04_tampered_predictions", variant="resigned", description="Tamper sustained pred=999.999 and replay NaN resigned", mutate_fn=_f04c)

    def _f04_fid(raw, _b, _p, _g, tamper_ref):
        pcsv, rjson = raw / "fidelity/predictions/cpk_Q3_sparse__cpu_fp32.csv", raw / "fidelity/records/cpk_Q3_sparse__cpu_fp32.json"
        rec = json.loads(rjson.read_text(encoding="utf-8"))
        rows = list(csv.DictReader(pcsv.read_text(encoding="utf-8").splitlines()))
        trues = [float(r["true_range_km"]) for r in rows]
        refs = [float(r["ref_range_km"]) + (1.0 if tamper_ref else 0.0) for r in rows]
        preds = [float(r["pred_range_km"]) + (1.0 if tamper_ref else 0.010) for r in rows]
        rec["pred_csv_sha256"] = _write_text(pcsv, _make_fid_pred_csv_text(preds, refs, trues, seg_base=int(rows[0]["source_segment_idx"])))
        _write_json(rjson, rec)
        _seal_results_manifest(raw)
        return {"inspect_fidelity_key": ("cpk_Q3_sparse", "cpu_fp32")}

    add_case(queued_68, case_id="F04d_fid_tampered_pred_with_bundle_resigned", fault_class="04_tampered_predictions", variant="resigned_with_bundle", description="Tamper fidelity pred +10m with bundle", mutate_fn=lambda r, b, p, g: _f04_fid(r, b, p, g, False), pass_bundle_dir=True)
    add_case(queued_68, case_id="F04e_fid_tampered_pred_and_ref_no_bundle_resigned", fault_class="04_tampered_predictions", variant="resigned_no_bundle_dir", description="Tamper fidelity pred+ref +1000m without bundle (must fail closed on cpk_Q3_sparse AND emit delta CHK-PRED-RECON)", mutate_fn=lambda r, b, p, g: _f04_fid(r, b, p, g, True), pass_bundle_dir=False)

    def _f04f(raw, _b, _p, _g):
        pcsv, rjson = raw / "fidelity/predictions/ld_Q3_full__cpu_fp32.csv", raw / "fidelity/records/ld_Q3_full__cpu_fp32.json"
        rec = json.loads(rjson.read_text(encoding="utf-8"))
        rows = list(csv.DictReader(pcsv.read_text(encoding="utf-8").splitlines()))
        trues = [float(r["true_range_km"]) for r in rows]
        refs = [float(r["ref_range_km"]) for r in rows]
        preds = list(refs)
        preds[0] += 0.025
        rec["pred_csv_sha256"] = _write_text(pcsv, _make_fid_pred_csv_text(preds, refs, trues, seg_base=int(rows[0]["source_segment_idx"])))
        _write_json(rjson, rec)
        _seal_results_manifest(raw)
        return {"inspect_fidelity_key": ("ld_Q3_full", "cpu_fp32")}

    add_case(queued_68, case_id="F04f_discrete_csv_offgrid_disagrees_with_npy_resigned", fault_class="04_tampered_predictions", variant="resigned_discrete_mismatch", description="Tamper discrete ld_Q3_full CSV +25m off-grid vs 0-flip NPY", mutate_fn=_f04f)

    # ---- F05 ----
    def _f05a(raw, _b, _p, _g):
        pcsv, rjson = raw / "fidelity/predictions/cpk_Q3_sparse__cpu_fp32.csv", raw / "fidelity/records/cpk_Q3_sparse__cpu_fp32.json"
        rec = json.loads(rjson.read_text(encoding="utf-8"))
        rows = list(csv.DictReader(pcsv.read_text(encoding="utf-8").splitlines()))
        rec["pred_csv_sha256"] = _write_text(pcsv, _make_fid_pred_csv_text([float(r["pred_range_km"]) for r in rows], [float(r["ref_range_km"]) + 0.05 for r in rows], [float(r["true_range_km"]) for r in rows], seg_base=int(rows[0]["source_segment_idx"])))
        _write_json(rjson, rec)
        _seal_results_manifest(raw)
        return {"inspect_fidelity_key": ("cpk_Q3_sparse", "cpu_fp32")}

    add_case(queued_68, case_id="F05a_wrong_ref_range_with_bundle_resigned", fault_class="05_wrong_reference_or_baseline", variant="resigned_with_bundle", description="Swap ref_range_km +50m with bundle", mutate_fn=_f05a)

    def _f05b(raw, bundle, plan_p, _g):
        prow = next(r for r in load_asset_plan(plan_p) if r["config_id"] == "cpk_Q3_sparse")
        (bundle / prow["prediction_relpath"]).unlink()
        return _f04_fid(raw, bundle, plan_p, _g, True)

    add_case(queued_68, case_id="F05b_missing_hist_csv_in_bundle_silently_trusts_jetson", fault_class="05_wrong_reference_or_baseline", variant="resigned_bundle_missing_one_csv", description="Delete 1 hist CSV from bundle + tamper pred/ref", mutate_fn=_f05b)

    def _f05c(raw, bundle, _p, _g):
        cid = "cpk_Q3_sparse"
        pcsv, rjson = raw / f"fidelity/predictions/{cid}__cpu_fp32.csv", raw / f"fidelity/records/{cid}__cpu_fp32.json"
        rec = json.loads(rjson.read_text(encoding="utf-8"))
        rows = list(csv.DictReader(pcsv.read_text(encoding="utf-8").splitlines()))
        trues = [float(r["true_range_km"]) for r in rows]
        refs = [float(r["ref_range_km"]) for r in rows]
        bad_preds = [r + 0.002 for r in refs]
        rec["pred_csv_sha256"] = _write_text(pcsv, _make_fid_pred_csv_text(bad_preds, refs, trues, seg_base=int(rows[0]["source_segment_idx"])))
        ieee_rel = f"supplementary/haiqin_ieee_fp32_refs/{cid}_ieee_fp32.csv"
        ieee_sha = _write_text(bundle / ieee_rel, _make_hist_pred_csv_text(pred_km=bad_preds[0], true_km=trues[0], seg_base=int(rows[0]["source_segment_idx"])))
        bm = json.loads((raw / "bundle_manifest.json").read_text(encoding="utf-8"))
        bm["haiqin_ieee_fp32_references"] = [{"config_id": cid, "csv_relpath": ieee_rel, "csv_sha256": ieee_sha, "historical_tf32_provenance_gap": True, "tf32_repro_check": {"verified_tf32_origin": True, "abs_delta_mae_m": 0.0, "max_abs_diff_m": 0.0}}]
        new_bm_sha = _write_json(raw / "bundle_manifest.json", bm)
        _write_json(bundle / "bundle_manifest.json", bm)
        rec["bundle_manifest_sha256"] = new_bm_sha
        _write_json(rjson, rec)
        for jp in raw.rglob("*.json"):
            if jp.name in ("bundle_manifest.json", "results_manifest.json"):
                continue
            try:
                obj = json.loads(jp.read_text(encoding="utf-8"))
            except Exception:
                continue
            if isinstance(obj, dict) and "bundle_manifest_sha256" in obj and obj["bundle_manifest_sha256"] != new_bm_sha:
                obj["bundle_manifest_sha256"] = new_bm_sha
                msha = _write_json(jp, obj)
                if jp.name == "meta.json" and isinstance(obj.get("key"), list) and len(obj["key"]) == 5:
                    k = obj["key"]
                    mk_p = raw / k[0] / "markers" / f"{k[2]}__r{k[1]}__{k[3]}__{k[4]}.done.json"
                    if mk_p.is_file():
                        mk = json.loads(mk_p.read_text(encoding="utf-8"))
                        mk["meta_sha256"] = msha
                        _write_json(mk_p, mk)
        _seal_results_manifest(raw)
        return {"inspect_fidelity_key": ("cpk_Q3_sparse", "cpu_fp32")}

    add_case(queued_68, case_id="F05c_forged_dual_ref_manifest_bypass_resigned", fault_class="05_wrong_reference_or_baseline", variant="resigned_dual_ref_bypass", description="Forged tf32_repro_check dual-ref bypass must fail CHK-FID-HIST-FAIL", mutate_fn=_f05c)

    def _f05d(raw, _b, _p, _g):
        att = raw / "10W/records/power/1_cpu4_cpk_Q3_sparse/attempt_1"
        meta = json.loads((att / "meta.json").read_text(encoding="utf-8"))
        meta["baseline_id"] = "idle_15W_001"
        _write_json(att / "meta.json", meta)
        _resign_attempt(raw / "10W", "power", 1, "cpu4", "cpk_Q3_sparse")
        _seal_results_manifest(raw)

    add_case(queued_68, case_id="F05d_cross_mode_baseline_resigned", fault_class="05_wrong_reference_or_baseline", variant="resigned", description="10W power attempt references 15W baseline", mutate_fn=_f05d)

    def _f05e(raw, _b, _p, _g):
        bdir = raw / "15W/baselines"
        bid2 = "idle_15W_999_future"
        ina_s = _write_text(bdir / f"{bid2}_ina3221.csv", _make_ina_csv_text(90000.0, 90030.0, 0.2, 7.5))
        gpu_s = _write_text(bdir / f"{bid2}_gpufreq.csv", _make_gpufreq_csv_text(90000.0, 90030.0, 0.2, 45.0))
        ts_s = _write_text(bdir / f"{bid2}_tegrastats.txt", _make_tegrastats_txt(45.0))
        _write_json(bdir / f"{bid2}.json", {"baseline_id": bid2, "power_mode": "15W", "vdd_in_w_mean": 7.5, "tj_c_mean": 45.0, "file_sha256s": {f"{bid2}_ina3221.csv": ina_s, f"{bid2}_gpufreq.csv": gpu_s, f"{bid2}_tegrastats.txt": ts_s}})
        att = raw / "15W/records/power/1_cpu4_cpk_Q3_sparse/attempt_1"
        meta = json.loads((att / "meta.json").read_text(encoding="utf-8"))
        meta["baseline_id"] = bid2
        _write_json(att / "meta.json", meta)
        _resign_attempt(raw / "15W", "power", 1, "cpu4", "cpk_Q3_sparse")
        _seal_results_manifest(raw)

    add_case(queued_68, case_id="F05e_same_mode_future_baseline_swap_resigned", fault_class="05_wrong_reference_or_baseline", variant="resigned_wrong_session_baseline", description="Swap 15W power attempt to future baseline (+90,000s)", mutate_fn=_f05e)

    # ---- F06 ----
    def _f06_swap(raw, _b, _p, _g, resign):
        att = raw / "15W/records/latency/1_trt_accel_cpk_Q3_sparse/attempt_1"
        meta = json.loads((att / "meta.json").read_text(encoding="utf-8"))
        meta["engine_sha256"] = _hex_hash("engine:cpk_Q3_full:trt_accel")
        _write_json(att / "meta.json", meta)
        if resign:
            _resign_attempt(raw / "15W", "latency", 1, "trt_accel", "cpk_Q3_sparse")
            _seal_results_manifest(raw)

    add_case(queued_68, case_id="F06a_swapped_trt_engine_unsigned", fault_class="06_swapped_trt_engine", variant="unsigned", description="Swap TRT engine_sha256 unsigned", mutate_fn=lambda r, b, p, g: _f06_swap(r, b, p, g, False))
    add_case(queued_68, case_id="F06b_swapped_trt_engine_resigned", fault_class="06_swapped_trt_engine", variant="resigned", description="Swap TRT engine_sha256 resigned", mutate_fn=lambda r, b, p, g: _f06_swap(r, b, p, g, True))

    def _f06c(raw, _b, _p, _g):
        att = raw / "15W/records/latency/1_trt_accel_cpk_Q3_sparse/attempt_1"
        meta = json.loads((att / "meta.json").read_text(encoding="utf-8"))
        meta["engine_sha256"] = None
        _write_json(att / "meta.json", meta)
        _resign_attempt(raw / "15W", "latency", 1, "trt_accel", "cpk_Q3_sparse")
        _seal_results_manifest(raw)

    add_case(queued_68, case_id="F06c_omitted_engine_sha_in_trt_meta_resigned", fault_class="06_swapped_trt_engine", variant="resigned_null_engine_sha", description="Set engine_sha256=None in TRT meta resigned", mutate_fn=_f06c)

    def _f06d(raw, _b, _p, _g):
        stolen = _hex_hash("engine:cpk_Q3_full:trt_accel")
        fp = raw / "fidelity/records/cpk_Q3_sparse__trt_accel.json"
        fr = json.loads(fp.read_text(encoding="utf-8"))
        fr["engine_sha256"] = stolen
        _write_json(fp, fr)
        for m in ("15W", "10W"):
            for rnd in (1, 2, 3):
                for kind in ("latency", "power"):
                    att = raw / m / "records" / kind / f"{rnd}_trt_accel_cpk_Q3_sparse" / "attempt_1"
                    if (att / "meta.json").is_file():
                        meta = json.loads((att / "meta.json").read_text(encoding="utf-8"))
                        meta["engine_sha256"] = stolen
                        _write_json(att / "meta.json", meta)
                        _resign_attempt(raw / m, kind, rnd, "trt_accel", "cpk_Q3_sparse")
        _seal_results_manifest(raw)

    add_case(queued_68, case_id="F06d_cross_config_shared_engine_sha_resigned", fault_class="06_swapped_trt_engine", variant="resigned_cross_weight_engine_reuse", description="Cross-config shared TRT engine_sha256", mutate_fn=_f06d)

    # ---- F07 ----
    def _f07_npy(raw, _b, _p, _g, mode_v):
        sp, rjson = raw / "fidelity/scores/ld_Q3_full__cpu_fp32.npy", raw / "fidelity/records/ld_Q3_full__cpu_fp32.json"
        rec = json.loads(rjson.read_text(encoding="utf-8"))
        good = [0.0] * 165
        good[10] = 1.0
        bad = list(good)
        if mode_v == "nan":
            bad[0] = float("nan")
        else:
            bad[0], bad[1] = float("inf"), float("-inf")
        rb = struct.pack("<165f", *good) * 500 + struct.pack("<165f", *bad) + struct.pack("<165f", *good) * 199
        rec["score_npy_sha256"] = _write_bytes(sp, write_npy_v1_f32_bytes((WINDOW_COUNT, 165), rb))
        _write_json(rjson, rec)
        _seal_results_manifest(raw)

    add_case(queued_68, case_id="F07a_nonfinite_nan_score_npy_resigned", fault_class="07_nonfinite_score_or_metric", variant="resigned_npy_nan", description="Inject NaN into discrete scores.npy", mutate_fn=lambda r, b, p, g: _f07_npy(r, b, p, g, "nan"))
    add_case(queued_68, case_id="F07b_nonfinite_cancelling_infs_score_npy_resigned", fault_class="07_nonfinite_score_or_metric", variant="resigned_npy_posinf_neginf", description="Inject (+Inf,-Inf) into discrete scores.npy", mutate_fn=lambda r, b, p, g: _f07_npy(r, b, p, g, "cancel"))

    def _f07c(raw, _b, _p, _g):
        pcsv, rjson = raw / "fidelity/predictions/cpk_Q3_sparse__cpu_fp32.csv", raw / "fidelity/records/cpk_Q3_sparse__cpu_fp32.json"
        rec = json.loads(rjson.read_text(encoding="utf-8"))
        rows = list(csv.DictReader(pcsv.read_text(encoding="utf-8").splitlines()))
        refs = [float(r["ref_range_km"]) for r in rows]
        preds = list(refs)
        preds[123] = float("nan")
        rec["pred_csv_sha256"] = _write_text(pcsv, _make_fid_pred_csv_text(preds, refs, [float(r["true_range_km"]) for r in rows], seg_base=int(rows[0]["source_segment_idx"])))
        _write_json(rjson, rec)
        _seal_results_manifest(raw)

    add_case(queued_68, case_id="F07c_nonfinite_fid_csv_nan_resigned", fault_class="07_nonfinite_score_or_metric", variant="resigned_fid_csv_nan", description="Inject NaN into fidelity pred CSV", mutate_fn=_f07c)

    def _f07d(raw, _b, _p, _g):
        vals = [20.0] * WINDOW_COUNT
        vals[10] = float("inf")
        _write_text(raw / "15W/records/latency/1_cpu4_cpk_Q3_sparse/attempt_1/per_window.csv", _make_latency_csv_text(list(range(WINDOW_COUNT)), vals, stage_a=2.0, stage_b=0.0, pred_km=pk_cpk))
        _resign_attempt(raw / "15W", "latency", 1, "cpu4", "cpk_Q3_sparse")
        _seal_results_manifest(raw)

    add_case(queued_68, case_id="F07d_nonfinite_lat_wall_inf_resigned", fault_class="07_nonfinite_score_or_metric", variant="resigned_lat_wall_inf", description="Inject Inf into latency wall_ms", mutate_fn=_f07d)

    def _f07e(raw, _b, _p, _g):
        _write_text(raw / "15W/records/latency/1_cpu4_cpk_Q3_sparse/attempt_1/per_window.csv", _make_latency_csv_text(list(range(WINDOW_COUNT)), 20.0, stage_a=2.0, stage_b=0.0, pred_km="nan"))
        _resign_attempt(raw / "15W", "latency", 1, "cpu4", "cpk_Q3_sparse")
        _seal_results_manifest(raw)

    add_case(queued_68, case_id="F07e_nonfinite_lat_pred_nan_resigned", fault_class="07_nonfinite_score_or_metric", variant="resigned_lat_pred_nan", description="Inject NaN into latency pred_range_km", mutate_fn=_f07e)

    def _f07f(raw, _b, _p, _g):
        att = raw / "15W/records/latency/1_cpu4_cpk_Q3_sparse/attempt_1"
        txt = (att / "meta.json").read_text(encoding="utf-8").replace('"attempt": 1,', '"attempt": 1,\n  "mean_wall_ms": NaN,')
        nsha = _write_text(att / "meta.json", txt)
        mk_p = raw / "15W/markers/latency__r1__cpu4__cpk_Q3_sparse.done.json"
        mk = json.loads(mk_p.read_text(encoding="utf-8"))
        mk["meta_sha256"] = nsha
        _write_json(mk_p, mk)
        _seal_results_manifest(raw)

    add_case(queued_68, case_id="F07f_nonfinite_literal_json_nan_resigned", fault_class="07_nonfinite_score_or_metric", variant="resigned_json_nan", description="Inject literal JSON NaN into meta.json", mutate_fn=_f07f)

    # ---- F08 ----
    def _f08_lat(raw, _b, _p, _g, vals):
        for rnd, v in zip((1, 2, 3), vals):
            _write_text(raw / f"15W/records/latency/{rnd}_cpu4_cpk_Q3_sparse/attempt_1/per_window.csv", _make_latency_csv_text(list(range(WINDOW_COUNT)), v, stage_a=1.0, stage_b=0.0, pred_km=pk_cpk))
            _resign_attempt(raw / "15W", "latency", rnd, "cpu4", "cpk_Q3_sparse")
        _seal_results_manifest(raw)
        return {"inspect_latency_key": ("15W", 1, "cpu4", "cpk_Q3_sparse")}

    add_case(queued_68, case_id="F08a_lat_exact_cv_10pct_resigned", fault_class="08_boundary_cv_10pct", variant="resigned_exact_0.10", description="Latency CV == exact 0.10 [9,10,11] must FAIL", mutate_fn=lambda r, b, p, g: _f08_lat(r, b, p, g, (9.0, 10.0, 11.0)))

    def _f08_pwr(raw, _b, _p, _g, vals):
        for rnd, v in zip((1, 2, 3), vals):
            _write_text(raw / f"15W/records/power/{rnd}_cpu4_cpk_Q3_sparse/attempt_1/sustained_ina3221.csv", _make_ina_csv_text(100.0, 160.0, 0.2, v))
            _resign_attempt(raw / "15W", "power", rnd, "cpu4", "cpk_Q3_sparse")
        _seal_results_manifest(raw)
        return {"inspect_power_key": ("15W", 1, "cpu4", "cpk_Q3_sparse")}

    add_case(queued_68, case_id="F08b_pwr_exact_cv_10pct_resigned", fault_class="08_boundary_cv_10pct", variant="resigned_exact_0.10", description="Power CV == exact 0.10 [9,10,11] must FAIL", mutate_fn=lambda r, b, p, g: _f08_pwr(r, b, p, g, (9.0, 10.0, 11.0)))
    add_case(queued_68, case_id="F08c_lat_exact_math_cv_10pct_fp64_round_down", fault_class="08_boundary_cv_10pct", variant="resigned_fp64_rounding_edge", description="Mathematical CV==10% tuple (2.7,3.0,3.3) must FAIL exact Decimal CV check", mutate_fn=lambda r, b, p, g: _f08_lat(r, b, p, g, (2.7, 3.0, 3.3)))
    add_case(queued_68, case_id="F08d_lat_cv_9p99pct_pass_control", fault_class="08_boundary_cv_10pct", variant="resigned_below_boundary_control", description="Control [9.001,10.0,10.999] CV=9.99% must PASS", mutate_fn=lambda r, b, p, g: _f08_lat(r, b, p, g, (9.001, 10.0, 10.999)))

    # ---- F09 ----
    def _f09_lat(raw, _b, _p, _g, peak):
        vals = [20.0] * WINDOW_COUNT
        vals[350] = peak
        for rnd in (1, 2, 3):
            _write_text(raw / f"15W/records/latency/{rnd}_cpu4_cpk_Q3_sparse/attempt_1/per_window.csv", _make_latency_csv_text(list(range(WINDOW_COUNT)), vals, stage_a=2.0, stage_b=0.0, pred_km=pk_cpk))
            _resign_attempt(raw / "15W", "latency", rnd, "cpu4", "cpk_Q3_sparse")
        _seal_results_manifest(raw)
        return {"inspect_latency_key": ("15W", 1, "cpu4", "cpk_Q3_sparse")}

    add_case(queued_68, case_id="F09a_lat_exact_1000ms_timeout_resigned", fault_class="09_boundary_latency_1000ms", variant="resigned_exact_1000.0ms", description="Exact 1000.0ms sets overrun=1, zero_overrun=0", mutate_fn=lambda r, b, p, g: _f09_lat(r, b, p, g, 1000.0))
    add_case(queued_68, case_id="F09b_lat_999p999ms_no_timeout_control", fault_class="09_boundary_latency_1000ms", variant="resigned_999.999ms_control", description="999.999ms control sets overrun=0, zero_overrun=1", mutate_fn=lambda r, b, p, g: _f09_lat(r, b, p, g, 999.999))

    def _f09c(raw, _b, _p, _g):
        sp_p = raw / "15W/slow_probe.json"
        sp = json.loads(sp_p.read_text(encoding="utf-8"))
        sp["probes"]["aca_Q3_full"]["probe_10win_mean_ms"] = 100.0
        sp["probes"]["aca_Q3_full"]["use_equidistant_100"] = True
        _write_json(sp_p, sp)
        _seal_results_manifest(raw)

    add_case(queued_68, case_id="F09c_slow_probe_exact_100ms_boundary_resigned", fault_class="09_boundary_latency_1000ms", variant="resigned_exact_100ms_slow_probe", description="slow_probe == 100.0ms with equidistant_100 must FAIL", mutate_fn=_f09c)

    def _f09d(raw, _b, _p, _g):
        att = raw / "15W/records/power/1_cpu4_cpk_Q3_sparse/attempt_1"
        lines = ["seq_idx,window_idx,start_mono_s,stop_mono_s,wall_ms,overrun,pred_range_km"]
        for seq in range(60):
            w = 1000.0 if seq == 30 else 50.0
            t0 = 165.0 + seq
            lines.append(f"{seq},{seq},{t0:.6f},{t0 + w / 1000.0:.6f},{w:.6f},{1 if w >= 1000.0 else 0},{pk_cpk:.9f}")
        _write_text(att / "replay_1hz_windows.csv", "\n".join(lines) + "\n")
        _resign_attempt(raw / "15W", "power", 1, "cpu4", "cpk_Q3_sparse")
        _seal_results_manifest(raw)
        return {"inspect_power_key": ("15W", 1, "cpu4", "cpk_Q3_sparse")}

    add_case(queued_68, case_id="F09d_power_1hz_exact_1000ms_overrun_resigned", fault_class="09_boundary_latency_1000ms", variant="resigned_1hz_exact_1000.0ms", description="1Hz exact 1000ms flags deadline_overrun=1, compliant_rounds=2", mutate_fn=_f09d)

    # ---- F10 ----
    def _f10_del(raw, _b, _p, _g, resign):
        shutil.rmtree(raw / "15W/baselines")
        if resign:
            _seal_results_manifest(raw)

    add_case(queued_68, case_id="F10a_missing_idle_baseline_unsigned", fault_class="10_missing_idle_baseline", variant="unsigned", description="Delete 15W/baselines unsigned", mutate_fn=lambda r, b, p, g: _f10_del(r, b, p, g, False))
    add_case(queued_68, case_id="F10b_missing_idle_baseline_resigned", fault_class="10_missing_idle_baseline", variant="resigned", description="Delete 15W/baselines resigned", mutate_fn=lambda r, b, p, g: _f10_del(r, b, p, g, True))

    def _f10c(raw, _b, _p, _g):
        bdir = raw / "15W/baselines"
        bid = "idle_15W_001"
        ina_s = _write_text(bdir / f"{bid}_ina3221.csv", _make_ina_csv_text(10.0, 10.2, 0.2, 5.0))
        meta = json.loads((bdir / f"{bid}.json").read_text(encoding="utf-8"))
        meta["file_sha256s"][f"{bid}_ina3221.csv"] = ina_s
        _write_json(bdir / f"{bid}.json", meta)
        _seal_results_manifest(raw)

    add_case(queued_68, case_id="F10c_truncated_0p2s_idle_baseline_resigned", fault_class="10_missing_idle_baseline", variant="resigned_0.2s_2sample_baseline", description="Truncate idle baseline to 0.2s / 2 samples", mutate_fn=_f10c)

    # ---- F11 ----
    def _f11a(raw, _b, _p, _g):
        _write_text(raw / "15W/records/power/1_cpu4_cpk_Q3_sparse/attempt_1/sustained_ina3221.csv", _make_ina_csv_text(100.0, 110.0, 0.2, 8.0))
        _resign_attempt(raw / "15W", "power", 1, "cpu4", "cpk_Q3_sparse")
        _seal_results_manifest(raw)

    add_case(queued_68, case_id="F11a_telemetry_missing_steady_window_resigned", fault_class="11_broken_gapped_telemetry", variant="resigned_truncated_before_steady", description="INA stops before steady window", mutate_fn=_f11a)

    def _f11b(raw, _b, _p, _g):
        _write_text(raw / "15W/records/power/1_cpu4_cpk_Q3_sparse/attempt_1/sustained_ina3221.csv", _make_ina_csv_text(100.0, 155.0, 0.2, 8.0))
        _resign_attempt(raw / "15W", "power", 1, "cpu4", "cpk_Q3_sparse")
        _seal_results_manifest(raw)

    add_case(queued_68, case_id="F11b_telemetry_short_by_5s_resigned", fault_class="11_broken_gapped_telemetry", variant="resigned_end_truncated_5s", description="INA truncated 5s early", mutate_fn=_f11b)

    def _f11cd(raw, _b, _p, _g, resign):
        """Dense endpoints (>= 150 sustained / >= 600 replay samples) + ~45 s interior blackout so min-sample check never masks interior gap!"""
        att = raw / "15W/records/power/1_cpu4_cpk_Q3_sparse/attempt_1"
        _write_text(att / "sustained_ina3221.csv", _make_dense_gapped_ina_csv_text(115.0, 160.0, 8.0, n_per_side=100))
        _write_text(att / "replay_1hz_ina3221_50ms.csv", _make_dense_gapped_ina_csv_text(180.0, 225.0, 5.5, n_per_side=350))
        if resign:
            _resign_attempt(raw / "15W", "power", 1, "cpu4", "cpk_Q3_sparse")
            _seal_results_manifest(raw)

    add_case(queued_68, case_id="F11c_telemetry_45s_interior_gap_unsigned", fault_class="11_broken_gapped_telemetry", variant="unsigned_45s_interior_blackout", description="45s interior blackout with dense endpoints unsigned", mutate_fn=lambda r, b, p, g: _f11cd(r, b, p, g, False))
    add_case(queued_68, case_id="F11d_telemetry_45s_interior_gap_resigned", fault_class="11_broken_gapped_telemetry", variant="resigned_45s_interior_blackout", description="45s interior blackout with dense endpoints (>=150/600 samples) resigned", mutate_fn=lambda r, b, p, g: _f11cd(r, b, p, g, True))

    def _f11e(raw, _b, _p, _g):
        att = raw / "15W/records/power/1_cpu4_cpk_Q3_sparse/attempt_1"
        meta = json.loads((att / "meta.json").read_text(encoding="utf-8"))
        meta["steady_start_mono_s"] = 159.0
        meta["steady_stop_mono_s"] = 160.0
        _write_json(att / "meta.json", meta)
        _resign_attempt(raw / "15W", "power", 1, "cpu4", "cpk_Q3_sparse")
        _seal_results_manifest(raw)

    add_case(queued_68, case_id="F11e_steady_window_shrunk_to_1s_resigned", fault_class="11_broken_gapped_telemetry", variant="resigned_1s_steady_window", description="Shrink steady window to 1s", mutate_fn=_f11e)

    def _f11f(raw, _b, _p, _g):
        att = raw / "15W/records/power/1_cpu4_cpk_Q3_sparse/attempt_1"
        _write_text(att / "cooldown_thermal.csv", "mono_s,elapsed_s,tj_c,vdd_in_w\n230.0,0.0,65.0,5.0\n430.0,200.0,46.0,5.0\n")
        _write_text(att / "sustained_tegrastats.txt", "# tegrastats unavailable\n")
        _resign_attempt(raw / "15W", "power", 1, "cpu4", "cpk_Q3_sparse")
        _seal_results_manifest(raw)

    add_case(queued_68, case_id="F11f_cooldown_200s_and_comment_tegrastats_resigned", fault_class="11_broken_gapped_telemetry", variant="resigned_cooldown_gt_120s_empty_tegrastats", description="200s cooldown >120s + empty tegrastats (BOTH must fire without short-circuit)", mutate_fn=_f11f)

    # ---- F12 ----
    def _f12a(raw, _b, _p, _g):
        att = raw / "15W/records/power/1_cpu4_cpk_Q3_sparse/attempt_1"
        meta = json.loads((att / "meta.json").read_text(encoding="utf-8"))
        meta["replay_1hz_skipped"] = True
        meta["file_sha256s"]["fast_check_10win.csv"] = _write_text(att / "fast_check_10win.csv", _make_power_windows_csv_text(165.0, 180.0, 50.0, is_fast_check=True, pred_km=pk_cpk))
        _write_json(att / "meta.json", meta)
        _resign_attempt(raw / "15W", "power", 1, "cpu4", "cpk_Q3_sparse")
        _seal_results_manifest(raw)

    add_case(queued_68, case_id="F12a_unjustified_1hz_skip_50ms_resigned", fault_class="12_unjustified_1hz_skip", variant="resigned_both_under_1000ms", description="Unjustified 1Hz skip on 50ms model", mutate_fn=_f12a)

    def _f12b(raw, _b, _p, _g):
        att = raw / "15W/records/power/1_cpu4_aca_Q3_full/attempt_1"
        _write_text(att / "fast_check_10win.csv", _make_power_windows_csv_text(165.0, 180.0, 999.9, is_fast_check=True, pred_km=pk_aca))
        _resign_attempt(raw / "15W", "power", 1, "cpu4", "aca_Q3_full")
        _seal_results_manifest(raw)

    add_case(queued_68, case_id="F12b_unjustified_1hz_skip_fastcheck_999p9ms_resigned", fault_class="12_unjustified_1hz_skip", variant="resigned_fastcheck_999.9ms", description="Sustained>=1000ms but fast_check=999.9ms", mutate_fn=_f12b)

    def _f12c(raw, _b, _p, _g):
        att = raw / "15W/records/power/1_cpu4_cpk_Q3_sparse/attempt_1"
        _write_text(att / "replay_1hz_windows.csv", f"seq_idx,window_idx,start_mono_s,stop_mono_s,wall_ms,overrun,pred_range_km\n0,0,190.0,190.05,50.0,0,{pk_cpk:.9f}\n")
        _resign_attempt(raw / "15W", "power", 1, "cpu4", "cpk_Q3_sparse")
        _seal_results_manifest(raw)

    add_case(queued_68, case_id="F12c_unpaced_0p022hz_1win_replay_marked_compliant_resigned", fault_class="12_unjustified_1hz_skip", variant="resigned_fake_1hz_cadence", description="Fake 1-window 0.022Hz 1Hz replay", mutate_fn=_f12c)

    # ---- F14 ----
    def _f14a(_raw, _b, _p, gates_p):
        fake = {}
        for gname, suite, src in (
            ("wave0_quick", "quick", _hex_hash("wave0_source")),
            ("wave0_smoke", "smoke", _hex_hash("wave0_source")),
            ("closing_quick", "quick", _hex_hash("closing_source")),
            ("closing_smoke", "smoke", _hex_hash("closing_source")),
        ):
            fake[gname] = {
                "run_id": f"fabricated-{gname}",
                "pack": "base_pack",
                "suite": suite,
                "status": "PASS",
                "exit_code": 0,
                "source_sha256": src,
                "code_sha256": base_info["code_sha256"],
                "delivery_verification_status": "PASS" if suite == "smoke" else None,
            }
        _write_json(gates_p, fake)

    add_case(queued_68, case_id="F14a_fabricated_inline_only_gates_json", fault_class="14_bonus_security_blindspots", variant="inline_gates_no_files_on_disk", description="Fabricated inline-only gates.json (verify all 4 gates caught)", mutate_fn=_f14a)

    def _f14b(raw, _b, _p, _g):
        g_p = raw / "fidelity/records/cpk_Q3_sparse__gpu_native_fp32.json"
        g = json.loads(g_p.read_text(encoding="utf-8"))
        g["fp32_info"] = {"matmul_allow_tf32": True, "cudnn_allow_tf32": True}
        _write_json(g_p, g)
        t_p = raw / "fidelity/records/cpk_Q3_sparse__trt_fp32.json"
        t = json.loads(t_p.read_text(encoding="utf-8"))
        t.pop("no_tf32", None)
        t.pop("command", None)
        _write_json(t_p, t)
        _seal_results_manifest(raw)

    add_case(queued_68, case_id="F14b_tf32_enabled_no_api_key_and_trt_no_command_resigned", fault_class="14_bonus_security_blindspots", variant="resigned_tf32_gate_bypass", description="TF32=True omitting api + TRT missing command/no_tf32 (BOTH must fire)", mutate_fn=_f14b)

    def _f14c(raw, _b, _p, _g):
        fe_p = raw / "fidelity/frontend_checks.json"
        fe = json.loads(fe_p.read_text(encoding="utf-8"))
        fe.pop("q3_ring_1ulp", None)
        _write_json(fe_p, fe)
        _seal_results_manifest(raw)

    add_case(queued_68, case_id="F14c_missing_q3_ring_1ulp_resigned", fault_class="14_bonus_security_blindspots", variant="resigned_missing_q3_ulp", description="Delete q3_ring_1ulp from frontend_checks.json", mutate_fn=_f14c)

    # ---- N01..N08: New atomic split & auditor-hardening synthetic negative controls ----
    def _n01(raw, _b, _p, _g):
        att = raw / "15W/records/power/1_cpu4_cpk_Q3_sparse/attempt_1"
        _write_text(att / "cooldown_thermal.csv", "mono_s,elapsed_s,tj_c,vdd_in_w\n230.0,0.0,65.0,5.0\n430.0,200.0,46.0,5.0\n")
        _resign_attempt(raw / "15W", "power", 1, "cpu4", "cpk_Q3_sparse")
        _seal_results_manifest(raw)

    add_case(queued_new, case_id="N01_cooldown_200s_only_resigned", fault_class="15_atomic_hardening", variant="resigned_isolated_cooldown_max", description="Isolated 200s cooldown (>120.5s) with valid tegrastats", mutate_fn=_n01, suite_part="new_hardening")

    def _n02(raw, _b, _p, _g):
        att = raw / "15W/records/power/1_cpu4_cpk_Q3_sparse/attempt_1"
        _write_text(att / "sustained_tegrastats.txt", "# tegrastats unavailable\n")
        _resign_attempt(raw / "15W", "power", 1, "cpu4", "cpk_Q3_sparse")
        _seal_results_manifest(raw)

    add_case(queued_new, case_id="N02_tegrastats_empty_only_resigned", fault_class="15_atomic_hardening", variant="resigned_isolated_tegrastats_empty", description="Isolated comment-only tegrastats with valid 35s cooldown", mutate_fn=_n02, suite_part="new_hardening")

    def _n03(raw, _b, _p, _g):
        t_p = raw / "fidelity/records/cpk_Q3_sparse__trt_fp32.json"
        t = json.loads(t_p.read_text(encoding="utf-8"))
        t.pop("no_tf32", None)
        t.pop("command", None)
        _write_json(t_p, t)
        _seal_results_manifest(raw)

    add_case(queued_new, case_id="N03_trt_notf32_only_resigned", fault_class="15_atomic_hardening", variant="resigned_isolated_trt_notf32", description="Isolated TRT missing no_tf32/command on cpk_Q3_sparse/trt_fp32", mutate_fn=_n03, suite_part="new_hardening")

    def _n04(raw, _b, _p, _g):
        _write_text(raw / "fidelity/trt_builds/cpk_Q3_sparse__fp32/build_meta.json", "{corrupt_json_truncated")
        _seal_results_manifest(raw)

    add_case(queued_new, case_id="N04_trt_build_meta_corrupt_resigned", fault_class="15_atomic_hardening", variant="resigned_corrupt_trt_build_meta", description="Corrupt trt_builds/cpk_Q3_sparse__fp32/build_meta.json must not be swallowed", mutate_fn=_n04, suite_part="new_hardening")

    def _n05(raw, _b, _p, _g):
        rjson = raw / "fidelity/records/cpk_Q3_sparse__cpu_fp32.json"
        rec = json.loads(rjson.read_text(encoding="utf-8"))
        rec.pop("bundle_manifest_sha256", None)
        _write_json(rjson, rec)
        _seal_results_manifest(raw)

    add_case(queued_new, case_id="N05_omitted_bundle_manifest_sha_resigned", fault_class="15_atomic_hardening", variant="resigned_omitted_bundle_sha", description="Omit bundle_manifest_sha256 from fidelity record must fail closed", mutate_fn=_n05, suite_part="new_hardening")

    def _n06(raw, _b, _p, _g):
        rjson = raw / "fidelity/records/cpk_Q3_sparse__cpu_fp32.json"
        rec = json.loads(rjson.read_text(encoding="utf-8"))
        rec.pop("pred_csv_sha256", None)
        _write_json(rjson, rec)
        _seal_results_manifest(raw)

    add_case(queued_new, case_id="N06_omitted_pred_csv_sha_resigned", fault_class="15_atomic_hardening", variant="resigned_omitted_pred_sha", description="Omit pred_csv_sha256 from fidelity record must fail closed", mutate_fn=_n06, suite_part="new_hardening")

    def _n07(raw, _b, _p, _g):
        fe_p = raw / "fidelity/frontend_checks.json"
        fe = json.loads(fe_p.read_text(encoding="utf-8"))
        fe["q3_ring_1ulp"]["max_ulp"] = 2
        fe["q3_ring_1ulp"]["status"] = "PASS"
        _write_json(fe_p, fe)
        _seal_results_manifest(raw)

    add_case(queued_new, case_id="N07_q3_ring_ulp_gt1_resigned", fault_class="15_atomic_hardening", variant="resigned_q3_ulp_gt1", description="q3_ring_1ulp max_ulp=2 with status=PASS must fail CHK-FRONTEND-Q3-ULP", mutate_fn=_n07, suite_part="new_hardening")

    # N08 compares unmutated bundle_dir=None against unmutated bundle_dir=True clean baseline
    add_case(
        queued_new,
        case_id="N08_unmutated_no_bundle_dir_control",
        fault_class="15_atomic_hardening",
        variant="unmutated_no_bundle_dir",
        description="Unmutated synthetic batch with bundle_dir=None must fail closed on CHK-BUNDLE-DIR-REQUIRED + cpk_Q3_sparse/cpu_fp32",
        mutate_fn=lambda r, b, p, g: None,
        pass_bundle_dir=False,
        clean_control_failures=clean_with_bundle_fails,
        clean_control_label=clean_with_bundle_label,
        suite_part="new_hardening",
    )

    # Execute all synthetic cases (58 legacy + 8 new) in parallel via os.fork on POSIX
    combined_queue = queued_68 + queued_new
    mp_dir = work_dir / "_mp_res"
    if mp_dir.exists():
        shutil.rmtree(mp_dir)
    mp_dir.mkdir(parents=True)
    max_workers = min(8, max(1, (os.cpu_count() or 4) // 2))
    active: dict[int, int] = {}
    next_i = 0
    while next_i < len(combined_queue) or active:
        while next_i < len(combined_queue) and len(active) < max_workers:
            idx = next_i
            next_i += 1
            pid = os.fork()
            if pid == 0:
                try:
                    res = run_synth_mutation_case(base_info, cases_root, evidence_dir, **combined_queue[idx])
                    (mp_dir / f"{idx:03d}.json").write_text(json.dumps(res, ensure_ascii=False), encoding="utf-8")
                    os._exit(0)
                except BaseException as exc:
                    import traceback
                    (mp_dir / f"{idx:03d}.err.json").write_text(json.dumps({"err": repr(exc), "tb": traceback.format_exc()}), encoding="utf-8")
                    os._exit(1)
            else:
                active[pid] = idx
        dpid, st = os.waitpid(-1, 0)
        didx = active.pop(dpid)
        if st != 0:
            raise RuntimeError(f"Worker crashed on idx={didx}: {(mp_dir / f'{didx:03d}.err.json').read_text()}")

    all_rows: list[dict[str, Any]] = [json.loads((mp_dir / f"{i:03d}.json").read_text(encoding="utf-8")) for i in range(len(queued_68))]
    new_rows: list[dict[str, Any]] = [
        json.loads((mp_dir / f"{len(queued_68) + i:03d}.json").read_text(encoding="utf-8"))
        for i in range(len(queued_new))
    ]
    shutil.rmtree(mp_dir, ignore_errors=True)

    # ---- 5 Direct API cases (F13a-d + F14e) + N09 ----
    hist_mae = {
        "CPK-Net": {"protocol": "Q3", "mae_m": 79.38, "mae_type": "3-seed mean", "source_tag": "topic10"},
        "GRNN (blocked)": {"protocol": "Q3", "mae_m": 81.81, "mae_type": "deterministic", "source_tag": "topic09"},
        "ACA-Net (21-el)": {"protocol": "Q3", "mae_m": 10.00, "mae_type": "3-seed mean", "source_tag": "topic10"},
        "Freq. Conformer (LD)": {"protocol": "Q3", "mae_m": 12.00, "mae_type": "3-seed mean", "source_tag": "topic08"},
    }
    fp_rows = [
        {"config_id": "cpk_Q3_sparse", "protocol": "Q3", "fp32_active_deploy_mib": 0.68},
        {"config_id": "grnn_Q3_sparse", "protocol": "Q3", "fp32_active_deploy_mib": 8.23},
        {"config_id": "aca_Q3_full", "protocol": "Q3", "fp32_active_deploy_mib": 154.0},
        {"config_id": "freq_Q3_full", "protocol": "Q3", "fp32_active_deploy_mib": 0.64},
    ]
    lat_13a = [
        {"power_mode": "15W", "round": 1, "backend": "cpu4", "config_id": "cpk_Q3_sparse", "protocol": "Q3", "mean_wall_ms": 50.0, "max_wall_ms": 60.0, "overrun_count": 0},
        {"power_mode": "15W", "round": 1, "backend": "cpu4", "config_id": "grnn_Q3_sparse", "protocol": "Q3", "mean_wall_ms": 10.0, "max_wall_ms": 15.0, "overrun_count": 0},
        {"power_mode": "15W", "round": 1, "backend": "cpu4", "config_id": "aca_Q3_full", "protocol": "Q3", "mean_wall_ms": 1.0, "max_wall_ms": 2.0, "overrun_count": 0},
        {"power_mode": "15W", "round": 1, "backend": "cpu4", "config_id": "freq_Q3_full", "protocol": "Q3", "mean_wall_ms": 2.0, "max_wall_ms": 3.0, "overrun_count": 0},
    ]
    f13a = [p["config_id"] for p in t11_plots.compute_empirical_pareto_front(t11_plots.build_pareto_points(lat_13a, fp_rows, hist_mae, power_mode="15W", backend="cpu4"))]
    ok_13a = f13a == ["grnn_Q3_sparse", "cpk_Q3_sparse"]
    all_rows.append(
        _make_direct_api_row(
            "F13a_proxy_excluded_via_build_pareto_points",
            fault_class="13_proxy_in_pareto_frontier",
            variant="via_build_pareto_points",
            description="Dominating proxies excluded via build_pareto_points",
            ok=ok_13a,
            actual_status="CAUGHT" if ok_13a else "MISSED",
            actual_layer="SEMANTIC_CAUGHT" if ok_13a else "MISSED_BLIND_SPOT",
            actual_error=f"front={f13a}",
            post_check={"front": f13a},
            evidence_dir=evidence_dir,
        )
    )

    raw_13b = [
        {"method": "CPK-Net", "config_id": "cpk_Q3_sparse", "protocol": "Q3", "power_mode": "15W", "backend": "cpu4", "latency_ms": 50.0, "mae_m": 79.38, "point_class": "direct_sparse", "is_proxy": False},
        {"method": "Freq. Conformer (LD)", "config_id": "freq_Q3_full", "protocol": "Q3", "density": "100%", "power_mode": "15W", "backend": "cpu4", "latency_ms": 2.0, "mae_m": 12.0, "point_class": "direct_sparse", "is_proxy": False},
    ]
    f13b = [p["config_id"] for p in t11_plots.compute_empirical_pareto_front(raw_13b)]
    ok_13b = "freq_Q3_full" not in f13b and f13b == ["cpk_Q3_sparse"]
    all_rows.append(
        _make_direct_api_row(
            "F13b_proxy_config_id_unflagged_enters_pareto_front",
            fault_class="13_proxy_in_pareto_frontier",
            variant="direct_compute_pareto_unflagged_proxy",
            description="Unflagged freq_Q3_full rejected by PARETO_BY_CONFIG/density check",
            ok=ok_13b,
            actual_status="CAUGHT" if ok_13b else "MISSED",
            actual_layer="SEMANTIC_CAUGHT" if ok_13b else "MISSED_BLIND_SPOT",
            actual_error=f"front={f13b}",
            post_check={"front": f13b},
            evidence_dir=evidence_dir,
        )
    )

    fid_fail = [
        {"config_id": "cpk_Q3_sparse", "backend": "cpu_fp32", "is_formal": "1", "status": "FAIL"},
        {"config_id": "cpk_Q3_sparse", "backend": "gpu_static_fp32", "is_formal": "1", "status": "FAIL"},
        {"config_id": "cpk_Q3_sparse", "backend": "gpu_native_fp32", "is_formal": "1", "status": "FAIL"},
        {"config_id": "cpk_Q3_sparse", "backend": "trt_accel", "is_formal": "1", "status": "FAIL"},
    ]
    lat_13c = [
        {"power_mode": "15W", "round": 1, "backend": "cpu4", "config_id": "cpk_Q3_sparse", "protocol": "Q3", "mean_wall_ms": 10.0, "max_wall_ms": 12.0, "overrun_count": 0},
        {"power_mode": "15W", "round": 1, "backend": "gpu_static", "config_id": "cpk_Q3_sparse", "protocol": "Q3", "mean_wall_ms": 5.0, "max_wall_ms": 6.0, "overrun_count": 0},
        {"power_mode": "15W", "round": 1, "backend": "trt_accel", "config_id": "cpk_Q3_sparse", "protocol": "Q3", "mean_wall_ms": 3.0, "max_wall_ms": 4.0, "overrun_count": 0},
    ]
    p_cpu = [p["config_id"] for p in t11_plots.build_pareto_points(lat_13c, fp_rows, hist_mae, power_mode="15W", backend="cpu4", fidelity_rows=fid_fail)]
    p_gpu = [p["config_id"] for p in t11_plots.build_pareto_points(lat_13c, fp_rows, hist_mae, power_mode="15W", backend="gpu_fp32", fidelity_rows=fid_fail)]
    p_trt = [p["config_id"] for p in t11_plots.build_pareto_points(lat_13c, fp_rows, hist_mae, power_mode="15W", backend="trt_accel", fidelity_rows=fid_fail)]
    ok_13c = p_cpu == [] and p_gpu == [] and p_trt == []
    all_rows.append(
        _make_direct_api_row(
            "F13c_fidelity_failed_cpu_gpu_leaks_into_pareto_and_fig3",
            fault_class="13_proxy_in_pareto_frontier",
            variant="plotter_canonical_backend_mismatch",
            description="Fidelity-failed cpu_fp32/gpu_*_fp32 excluded from Pareto",
            ok=ok_13c,
            actual_status="CAUGHT" if ok_13c else "MISSED",
            actual_layer="SEMANTIC_CAUGHT" if ok_13c else "MISSED_BLIND_SPOT",
            actual_error=json.dumps({"cpu4": p_cpu, "gpu_fp32": p_gpu, "trt_accel": p_trt}),
            post_check={"cpu4": p_cpu, "gpu_fp32": p_gpu, "trt_accel": p_trt},
            evidence_dir=evidence_dir,
        )
    )

    lat_13d = [
        {"power_mode": "15W", "round": 1, "backend": "cpu4", "config_id": "cpk_Q3_sparse", "protocol": "Q3", "mean_wall_ms": 67.3, "max_wall_ms": 80.0, "overrun_count": 0},
        {"power_mode": "15W", "round": 2, "backend": "cpu4", "config_id": "cpk_Q3_sparse", "protocol": "Q3", "mean_wall_ms": 51.6, "max_wall_ms": 65.0, "overrun_count": 0},
        {"power_mode": "15W", "round": 3, "backend": "cpu4", "config_id": "cpk_Q3_sparse", "protocol": "Q3", "mean_wall_ms": 49.6, "max_wall_ms": 60.0, "overrun_count": 0},
    ]
    pts_13d = t11_plots.build_pareto_points(lat_13d, fp_rows, hist_mae, power_mode="15W", backend="cpu4")
    f13d_clean = t11_plots.compute_empirical_pareto_front(pts_13d)
    ok_13d = len(pts_13d) == 1 and pts_13d[0].get("cv_passed") is False and f13d_clean == []
    all_rows.append(
        _make_direct_api_row(
            "F13d_cv_failed_point_enters_pareto_unflagged",
            fault_class="13_proxy_in_pareto_frontier",
            variant="cv_17.3pct_unflagged_on_frontier",
            description="CV=17.27% FAIL flagged & excluded from clean Pareto front",
            ok=ok_13d,
            actual_status="CAUGHT" if ok_13d else "MISSED",
            actual_layer="SEMANTIC_CAUGHT" if ok_13d else "MISSED_BLIND_SPOT",
            actual_error=json.dumps({"cv": pts_13d[0].get("cv"), "cv_passed": pts_13d[0].get("cv_passed"), "clean_front": [p["config_id"] for p in f13d_clean]}),
            post_check={"cv": pts_13d[0].get("cv"), "cv_passed": pts_13d[0].get("cv_passed"), "clean_front": [p["config_id"] for p in f13d_clean]},
            evidence_dir=evidence_dir,
        )
    )

    # F14e: ALL 5 original R1 ULP probes + NaN/Inf/shape/empty rejection + verify_q3_ring_vs_cold_1ulp functional sequence!
    try:
        import numpy as np
        from scripts.remote_workflow.jetson_pack.benchmark.streaming_frontends import (
            DEFAULT_Q3_FUNCTIONAL_SEQUENCE,
            _float32_ulp_distance,
            verify_q3_ring_vs_cold_1ulp,
        )

        ulp_probes = {
            "pos0_vs_neg0": _float32_ulp_distance(np.array([0.0], dtype=np.float32), np.array([-0.0], dtype=np.float32)),
            "pos1e-7_vs_neg1e-7": _float32_ulp_distance(np.array([np.float32(1e-7)], dtype=np.float32), np.array([np.float32(-1e-7)], dtype=np.float32)),
            "pos1_vs_nextafter_pos": _float32_ulp_distance(np.array([1.0], dtype=np.float32), np.nextafter(np.array([1.0], dtype=np.float32), np.float32(2.0))),
            "neg1_vs_nextafter_neg": _float32_ulp_distance(np.array([-1.0], dtype=np.float32), np.nextafter(np.array([-1.0], dtype=np.float32), np.float32(-2.0))),
            "pos_min_subnormal_vs_neg_min_subnormal": _float32_ulp_distance(np.array([np.float32(1.4e-45)], dtype=np.float32), np.array([np.float32(-1.4e-45)], dtype=np.float32)),
        }
        rejection_checks: dict[str, bool] = {}
        for rname, a_in, b_in in (
            ("reject_nan", np.array([np.nan], dtype=np.float32), np.array([0.0], dtype=np.float32)),
            ("reject_posinf", np.array([np.inf], dtype=np.float32), np.array([0.0], dtype=np.float32)),
            ("reject_neginf", np.array([-np.inf], dtype=np.float32), np.array([0.0], dtype=np.float32)),
            ("reject_shape_mismatch", np.array([1.0, 2.0], dtype=np.float32), np.array([1.0], dtype=np.float32)),
            ("reject_empty", np.array([], dtype=np.float32), np.array([], dtype=np.float32)),
        ):
            try:
                _float32_ulp_distance(a_in, b_in)
                rejection_checks[rname] = False
            except ValueError:
                rejection_checks[rname] = True

        rng = np.random.default_rng(2026)
        buf = rng.standard_normal((21, SLICE_NUM_SAMPLES)).astype(np.float64)
        q3_ring_res = verify_q3_ring_vs_cold_1ulp(
            buf, num_windows=10, functional_sequence=DEFAULT_Q3_FUNCTIONAL_SEQUENCE
        )
        fseq = q3_ring_res.get("functional_sequence_check", {})
        ok_14e = (
            ulp_probes["pos0_vs_neg0"] == 0
            and ulp_probes["pos1e-7_vs_neg1e-7"] == 1739423530
            and ulp_probes["pos1_vs_nextafter_pos"] == 1
            and ulp_probes["neg1_vs_nextafter_neg"] == 1
            and ulp_probes["pos_min_subnormal_vs_neg_min_subnormal"] == 2
            and all(rejection_checks.values())
            and q3_ring_res.get("status") == "PASS"
            and int(q3_ring_res.get("max_ulp", 99)) <= 1
            and fseq.get("status") == "PASS"
            and fseq.get("tested_last_window") is True
            and fseq.get("tested_699_to_0_wraparound") is True
            and fseq.get("tested_jump") is True
        )
        f14e_pc = {
            "ulp_probes": ulp_probes,
            "rejection_checks": rejection_checks,
            "q3_ring_status": q3_ring_res.get("status"),
            "q3_ring_max_ulp": q3_ring_res.get("max_ulp"),
            "functional_sequence_status": fseq.get("status"),
            "tested_699_to_0_wraparound": fseq.get("tested_699_to_0_wraparound"),
        }
        all_rows.append(
            _make_direct_api_row(
                "F14e_ulp_distance_signed_zero_bug",
                fault_class="14_bonus_security_blindspots",
                variant="streaming_frontends_ulp_math_bug",
                description="All 5 R1 ULP probes + NaN/Inf rejection + Q3 ring 1-ULP functional sequence verified",
                ok=ok_14e,
                actual_status="FIXED" if ok_14e else "BUG",
                actual_layer="FIXED_AND_VERIFIED" if ok_14e else "BUG_CONFIRMED",
                actual_error=json.dumps(f14e_pc),
                post_check=f14e_pc,
                evidence_dir=evidence_dir,
                semantic_count=0,
            )
        )
    except ModuleNotFoundError as exc:
        if allow_stdlib_skip_f14e:
            all_rows.append(
                _make_direct_api_row(
                    "F14e_ulp_distance_signed_zero_bug",
                    fault_class="14_bonus_security_blindspots",
                    variant="streaming_frontends_ulp_math_bug",
                    description="Skipped locally without numpy/scipy (--allow-stdlib-skip-f14e); MUST run on haiqin",
                    ok=False,
                    actual_status="SKIPPED_MISSING_NUMPY_SCIPY",
                    actual_layer="ENV_MISSING_DEPS",
                    actual_error=f"ModuleNotFoundError: {exc}",
                    post_check={"skipped_reason": str(exc)},
                    evidence_dir=evidence_dir,
                    semantic_count=0,
                )
            )
        else:
            all_rows.append(
                _make_direct_api_row(
                    "F14e_ulp_distance_signed_zero_bug",
                    fault_class="14_bonus_security_blindspots",
                    variant="streaming_frontends_ulp_math_bug",
                    description="All 5 R1 ULP probes + NaN/Inf rejection + Q3 ring 1-ULP functional sequence verified",
                    ok=False,
                    actual_status="ENV_MISSING_DEPS",
                    actual_layer="ENV_MISSING_DEPS",
                    actual_error=f"ModuleNotFoundError: {exc}",
                    post_check={"error": str(exc)},
                    evidence_dir=evidence_dir,
                    semantic_count=0,
                )
            )

    # N09: Direct API verification of jetson_pack.analysis.plots Fig 3 & Pareto canonical backend filtering
    fid_n09 = [
        {"config_id": "cpk_Q3_sparse", "backend": "cpu_fp32", "is_formal": "1", "status": "FAIL", "abs_delta_mae_m": "1.2", "p99_abs_diff_m": "2.0", "max_abs_diff_m": "3.0"},
        {"config_id": "cpk_Q3_sparse", "backend": "gpu_static_fp32", "is_formal": "1", "status": "FAIL", "abs_delta_mae_m": "0.9", "p99_abs_diff_m": "1.5", "max_abs_diff_m": "2.2"},
        {"config_id": "cpk_Q3_sparse", "backend": "gpu_native_fp32", "is_formal": "1", "status": "PASS", "abs_delta_mae_m": "0.01", "p99_abs_diff_m": "0.02", "max_abs_diff_m": "0.03"},
        {"config_id": "cpk_Q3_sparse", "backend": "trt_fp32", "is_formal": "1", "status": "PASS", "abs_delta_mae_m": "0.01", "p99_abs_diff_m": "0.02", "max_abs_diff_m": "0.03"},
        {"config_id": "cpk_Q3_sparse", "backend": "trt_accel", "is_formal": "1", "status": "FAIL", "abs_delta_mae_m": "0.8", "p99_abs_diff_m": "1.1", "max_abs_diff_m": "1.9", "precision_actual": "fp16"},
    ]
    lat_n09 = [
        {"power_mode": "15W", "round": 1, "backend": "cpu4", "config_id": "cpk_Q3_sparse", "protocol": "Q3", "mean_wall_ms": 10.0, "max_wall_ms": 12.0, "overrun_count": 0},
        {"power_mode": "15W", "round": 1, "backend": "gpu_static", "config_id": "cpk_Q3_sparse", "protocol": "Q3", "mean_wall_ms": 5.0, "max_wall_ms": 6.0, "overrun_count": 0},
        {"power_mode": "15W", "round": 1, "backend": "gpu_native", "config_id": "cpk_Q3_sparse", "protocol": "Q3", "mean_wall_ms": 6.0, "max_wall_ms": 7.0, "overrun_count": 0},
        {"power_mode": "15W", "round": 1, "backend": "trt_accel", "config_id": "cpk_Q3_sparse", "protocol": "Q3", "mean_wall_ms": 3.0, "max_wall_ms": 4.0, "overrun_count": 0},
    ]
    n09_fig3 = t11_plots.prepare_fidelity_thermal_data(fid_n09, [])
    fig3_by_bk = {s["backend"]: s for s in n09_fig3["primary_series"]}
    n09_gpu_pareto = [p["config_id"] for p in t11_plots.build_pareto_points(lat_n09, fp_rows, hist_mae, power_mode="15W", backend="gpu_fp32", fidelity_rows=fid_n09)]
    n09_cpu_pareto = [p["config_id"] for p in t11_plots.build_pareto_points(lat_n09, fp_rows, hist_mae, power_mode="15W", backend="cpu4", fidelity_rows=fid_n09)]
    ok_n09 = (
        "cpu_fp32" in fig3_by_bk and fig3_by_bk["cpu_fp32"]["failed"] is True
        and "gpu_static" in fig3_by_bk and fig3_by_bk["gpu_static"]["failed"] is True
        and "trt_fp32" in fig3_by_bk and fig3_by_bk["trt_fp32"]["failed"] is False
        and "trt_accel" in fig3_by_bk and fig3_by_bk["trt_accel"]["failed"] is True
        and n09_gpu_pareto == []
        and n09_cpu_pareto == []
    )
    n09_pc = {
        "fig3_series_failed": {k: v["failed"] for k, v in fig3_by_bk.items()},
        "gpu_fp32_pareto_no_fallback": n09_gpu_pareto,
        "cpu4_pareto_filtered": n09_cpu_pareto,
    }
    new_rows.append(
        _make_direct_api_row(
            "N09_f13c_fig3_plot_fidelity_filter",
            fault_class="15_atomic_hardening",
            variant="fig3_and_pareto_backend_mapping",
            description="Fig 3 preserves cpu_fp32 & gpu_static failure status without gpu_native fallback; Pareto excludes failed gpu_static",
            ok=ok_n09,
            actual_status="CAUGHT" if ok_n09 else "MISSED",
            actual_layer="SEMANTIC_CAUGHT" if ok_n09 else "MISSED_BLIND_SPOT",
            actual_error=json.dumps(n09_pc),
            post_check=n09_pc,
            evidence_dir=evidence_dir,
            suite_part="new_hardening",
        )
    )

    # ---- Part 4: Real-batch read-only audit + 5 Real-Batch Differential cases (RD1..RD5) ----
    real_findings_rows: list[dict[str, Any]] = []
    real_batch_sanity_ok = True
    real_batch_sanity_errors: list[str] = []
    if real_raw_dir is not None and real_raw_dir.is_dir():
        rd_root = work_dir / "real_diff"
        if rd_root.exists():
            shutil.rmtree(rd_root)
        rd_root.mkdir()
        real_base_out = rd_root / "real_base_out"
        eff_bundle = real_bundle_dir if (real_bundle_dir and real_bundle_dir.is_dir()) else None
        if eff_bundle is not None and not (eff_bundle / "bundle_manifest.json").is_file() and (eff_bundle / "bundle_audit" / "bundle_manifest.json").is_file():
            eff_bundle = eff_bundle / "bundle_audit"
        gdir = real_gates_dir if (real_gates_dir and real_gates_dir.is_dir()) else (
            eff_bundle.parent / "gates_evidence" if (eff_bundle is not None and (eff_bundle.parent / "gates_evidence").is_dir()) else None
        )
        w0_gate = (gdir / "wave0_gates_haiqin.json") if (gdir and (gdir / "wave0_gates_haiqin.json").is_file()) else None
        cl_gate = (gdir / "closing_gates_haiqin.json") if (gdir and (gdir / "closing_gates_haiqin.json").is_file()) else None
        real_base_sum = t11_sum.audit_topic11_results(
            raw_dir=real_raw_dir,
            output_dir=real_base_out,
            asset_plan=real_plan,
            bundle_dir=eff_bundle,
            gates_json=w0_gate,
            closing_gates_json=cl_gate,
            modes=("15W", "10W"),
            project_root=PROJECT_ROOT,
        )
        cov = real_base_sum.get("coverage", {})
        fb = (real_base_sum.get("signoff") or {}).get("failure_breakdown") or {}
        expected_checks = [
            ("r1_strict_original_spec_status", real_base_sum.get("r1_strict_original_spec_status"), "FAIL"),
            ("r2_engineering_status", real_base_sum.get("r2_engineering_status"), "PASS"),
            ("engineering_count", fb.get("engineering_count"), 0),
            ("total_valid_records", cov.get("total_valid_records"), 942),
            ("fp32_passed_vs_historical_csv", cov.get("fp32_passed_vs_historical_csv"), 80),
            ("fp32_failed_vs_historical_csv", cov.get("fp32_failed_vs_historical_csv"), 12),
            ("accel_passed_vs_jetson_gpu", cov.get("accel_passed_vs_jetson_gpu"), 24),
            ("probes_passed", cov.get("probes_passed"), 23),
            ("probes_failed", cov.get("probes_failed"), 1),
        ]
        for kname, got, want in expected_checks:
            if got != want:
                real_batch_sanity_ok = False
                real_batch_sanity_errors.append(f"{kname}: got={got!r} != expected={want!r}")
        baseline_fails = _normalize_finding_paths(
            list(real_base_sum["failures"]),
            raw_dir=real_raw_dir,
            bundle_dir=eff_bundle,
        )
        baseline_fails_set = set(baseline_fails)
        real_clean_label = f"real_R1_clean_control:status={real_base_sum['status']}(failures={len(baseline_fails)},eng={fb.get('engineering_count')})"

        for fmsg in sorted(baseline_fails_set):
            if "latency CV >= 0.10" in fmsg or "CHK-CV-STRICT" in fmsg:
                cat = "R1_SCIENTIFIC_FAIL_CPU4_CV"
            elif "CHK-FID-HIST-FAIL" in fmsg or "continuous FP32" in fmsg or "historical_csv" in fmsg:
                cat = "R1_SCIENTIFIC_FAIL_HISTORICAL_CSV_FIDELITY"
            elif "Missing reference score NPY" in fmsg:
                cat = "ENV_NO_BUNDLE_DIR_DISCRETE_NPY"
            else:
                cat = "ENGINEERING_CHECK_FAILURE"
            real_findings_rows.append({"category": cat, "r1_strict_status": real_base_sum.get("r1_strict_original_spec_status", real_base_sum["status"]), "r2_engineering_status": real_base_sum.get("r2_engineering_status", ""), "message": fmsg})
        real_findings_rows.insert(0, {
            "category": "SUMMARY_HEADER",
            "r1_strict_status": real_base_sum.get("r1_strict_original_spec_status", real_base_sum["status"]),
            "r2_engineering_status": real_base_sum.get("r2_engineering_status", ""),
            "message": json.dumps({
                "total_valid_records": cov.get("total_valid_records"),
                "fp32_passed_vs_historical_csv": cov.get("fp32_passed_vs_historical_csv"),
                "fp32_failed_vs_historical_csv": cov.get("fp32_failed_vs_historical_csv"),
                "accel_passed_vs_jetson_gpu": cov.get("accel_passed_vs_jetson_gpu"),
                "probes_passed": cov.get("probes_passed"),
                "probes_failed": cov.get("probes_failed"),
                "engineering_count": fb.get("engineering_count"),
                "scientific_cv_count": fb.get("scientific_cv_count"),
                "scientific_fidelity_count": fb.get("scientific_fidelity_count"),
                "failure_count": real_base_sum.get("failure_count"),
                "real_batch_sanity_ok": real_batch_sanity_ok,
            }),
        })

        real_stage = rd_root / "_real_stage"
        shutil.copytree(real_raw_dir, real_stage, symlinks=True)

        def run_rd(cid_case: str, variant: str, desc: str, mut_fn: Callable[[Path], None]) -> None:
            spec = REQUIRED_RULES[cid_case]
            clone_raw = rd_root / f"clone_{cid_case}"
            out_mut = rd_root / f"out_{cid_case}"
            _clone_tree_hardlink(real_stage, clone_raw)
            mut_fn(clone_raw)
            t0 = time.perf_counter()
            msum = t11_sum.audit_topic11_results(
                raw_dir=clone_raw,
                output_dir=out_mut,
                asset_plan=real_plan,
                bundle_dir=eff_bundle,
                gates_json=w0_gate,
                closing_gates_json=cl_gate,
                modes=("15W", "10W"),
                project_root=PROJECT_ROOT,
            )
            dt = round(time.perf_counter() - t0, 3)
            mut_fails = _normalize_finding_paths(
                list(msum["failures"]),
                raw_dir=clone_raw,
                bundle_dir=eff_bundle,
            )
            new_fails = sorted(set(mut_fails) - baseline_fails_set)
            unrel = _find_unrelated_findings(new_fails, base_info["all_config_ids"], spec.get("allowed_config_ids"))
            he, se = _classify_failures(new_fails)
            layer = (
                "MISSED_BLIND_SPOT"
                if not new_fails
                else ("HASH_AND_SEMANTIC_CAUGHT" if (he and se) else ("SEMANTIC_CAUGHT" if se else "HASH_ONLY_INTERCEPTED"))
            )
            act_st = "FAIL" if new_fails else "PASS"
            exact_ok, rule_results, eval_reasons = _evaluate_exact_match(
                cid_case,
                variant=variant,
                actual_status=act_st,
                actual_layer=layer,
                new_findings=new_fails,
                mutated_failures=mut_fails,
                unrelated_findings=unrel,
                hash_error_count=len(he),
                semantic_error_count=len(se),
                post_check={},
            )
            ev_path = evidence_dir / f"{cid_case}.json"
            _write_json(
                ev_path,
                {
                    "fault_id": spec["fault_id"],
                    "case_id": cid_case,
                    "suite_part": "real_batch_differential",
                    "clean_control": real_clean_label,
                    "actual_status": act_st,
                    "actual_layer": layer,
                    "exact_match": exact_ok,
                    "eval_reasons": eval_reasons,
                    "rule_results": rule_results,
                    "hash_error_count": len(he),
                    "semantic_error_count": len(se),
                    "new_findings": new_fails[:50],
                    "unrelated_findings": unrel[:20],
                },
            )
            matched_msgs = [rr["matched_msg"] for rr in rule_results if rr["matched"] and rr["matched_msg"]]
            actual_err_str = " | ".join(matched_msgs[:4]) if matched_msgs else (se[0] if se else (he[0] if he else ""))
            all_rows.append({
                "fault_id": spec["fault_id"],
                "case_id": cid_case,
                "suite_part": "real_batch_differential",
                "fault_class": "real_batch_diff",
                "variant": variant,
                "target_check_id": spec["target_check_id"],
                "target_config_id": spec["target_config_id"],
                "target_backend": spec["target_backend"],
                "target_record": spec["target_record"],
                "mutation_description": desc,
                "clean_control": real_clean_label,
                "expected_error": _format_expected_error(spec),
                "actual_error": actual_err_str if exact_ok else f"MISMATCH({'; '.join(eval_reasons)}) :: {actual_err_str}",
                "new_findings": json.dumps(new_fails[:20], ensure_ascii=False),
                "unrelated_findings": json.dumps(unrel[:10], ensure_ascii=False),
                "exact_match": exact_ok,
                "expected": "FAIL",
                "actual_status": act_st,
                "actual_layer": layer,
                "target_check_hit": exact_ok,
                "matched_check_id": spec["target_check_id"] if exact_ok else f"FAIL:{'; '.join(eval_reasons[:2])}",
                "hash_error_count": len(he),
                "semantic_error_count": len(se),
                "post_check_json": "{}",
                "evidence_path": f"case_evidence/{cid_case}.json",
                "elapsed_s": dt,
            })
            shutil.rmtree(clone_raw, ignore_errors=True)
            shutil.rmtree(out_mut, ignore_errors=True)

        def _rd1(r):
            p = r / "15W/records/latency/1_cpu4_cpk_Q3_sparse/attempt_1/per_window.csv"
            lines = p.read_text(encoding="utf-8").splitlines()
            _write_text(p, "\n".join([lines[0]] + list(reversed(lines[1:]))) + "\n")

        run_rd("RD1_real_lat_reverse_unsigned", "unsigned", "Reverse real latency CSV unsigned", _rd1)

        def _rd2(r):
            _rd1(r)
            _resign_attempt(r / "15W", "latency", 1, "cpu4", "cpk_Q3_sparse")
            _seal_results_manifest(r)

        run_rd("RD2_real_lat_reverse_resigned", "resigned", "Reverse real latency CSV resigned", _rd2)

        def _rd3(r):
            p = r / "15W/records/latency/1_cpu4_cpk_Q3_sparse/attempt_1/per_window.csv"
            rows = list(csv.DictReader(p.read_text(encoding="utf-8").splitlines()))
            cols = list(rows[0].keys())
            out_l = [",".join(cols)]
            for row in rows:
                row["pred_range_km"] = "999.999000000"
                out_l.append(",".join(row[c] for c in cols))
            _write_text(p, "\n".join(out_l) + "\n")
            _resign_attempt(r / "15W", "latency", 1, "cpu4", "cpk_Q3_sparse")
            _seal_results_manifest(r)

        run_rd("RD3_real_lat_tampered_pred_resigned", "resigned", "Tamper real latency pred=999.999 resigned", _rd3)

        def _rd4(r):
            att = r / "15W/records/power/1_trt_accel_cpk_Q3_sparse/attempt_1"
            meta = json.loads((att / "meta.json").read_text(encoding="utf-8"))
            s0, s1 = float(meta["steady_start_mono_s"]), float(meta["steady_stop_mono_s"])
            p = att / "sustained_ina3221.csv"
            lines = p.read_text(encoding="utf-8").splitlines()
            in_s = [(float(ln.split(",")[0]), ln) for ln in lines[1:] if ln.strip() and s0 - 1e-6 <= float(ln.split(",")[0]) <= s1 + 1e-6]
            _write_text(p, "\n".join([lines[0], in_s[0][1], in_s[-1][1]]) + "\n")
            _resign_attempt(r / "15W", "power", 1, "trt_accel", "cpk_Q3_sparse")
            _seal_results_manifest(r)

        run_rd("RD4_real_power_45s_blackout_resigned", "resigned", "45s blackout in real power INA resigned", _rd4)

        def _rd5(r):
            att = r / "15W/records/latency/1_trt_accel_cpk_Q3_sparse/attempt_1"
            meta = json.loads((att / "meta.json").read_text(encoding="utf-8"))
            meta["engine_sha256"] = None
            _write_json(att / "meta.json", meta)
            _resign_attempt(r / "15W", "latency", 1, "trt_accel", "cpk_Q3_sparse")
            _seal_results_manifest(r)

        run_rd("RD5_real_trt_null_engine_sha_resigned", "resigned", "Null engine_sha256 in real TRT latency resigned", _rd5)
        shutil.rmtree(rd_root, ignore_errors=True)

    shutil.rmtree(base_dir, ignore_errors=True)
    shutil.rmtree(base_out, ignore_errors=True)
    shutil.rmtree(base_nobundle_out, ignore_errors=True)

    for row in all_rows:
        hist = r1_hist_by_case.get(row["case_id"], {})
        row["historical_r1_layer"] = hist.get("interception_layer", "")
    for row in new_rows:
        row["historical_r1_layer"] = "NEW_R2_RECHECK_CASE"

    # Write fault_regression_68.csv
    with (out_dir / "fault_regression_68.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=CSV_FIELDNAMES)
        w.writeheader()
        for r in all_rows:
            w.writerow({c: r.get(c, "") for c in CSV_FIELDNAMES})

    # Write historical_blindspots_31.csv
    bs_rows = [r for r in all_rows if r["historical_r1_layer"] in ("MISSED_BLIND_SPOT", "BUG_CONFIRMED")]
    with (out_dir / "historical_blindspots_31.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=CSV_FIELDNAMES)
        w.writeheader()
        for r in bs_rows:
            w.writerow({c: r.get(c, "") for c in CSV_FIELDNAMES})

    # Write new_fault_regression.csv (N01..N09)
    with (out_dir / "new_fault_regression.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=CSV_FIELDNAMES)
        w.writeheader()
        for r in new_rows:
            w.writerow({c: r.get(c, "") for c in CSV_FIELDNAMES})

    # Write real_batch_findings.csv
    if real_findings_rows:
        with (out_dir / "real_batch_findings.csv").open("w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=["category", "r1_strict_status", "r2_engineering_status", "message"])
            w.writeheader()
            w.writerows(real_findings_rows)

    n_total = len(all_rows)
    n_exact = sum(1 for r in all_rows if r["exact_match"])
    n_missed = sum(1 for r in all_rows if r["actual_layer"] in ("MISSED_BLIND_SPOT", "NO_NEW_FINDING_VS_CLEAN_CONTROL"))
    n_unrel = sum(1 for r in all_rows + new_rows if json.loads(r.get("unrelated_findings", "[]")))
    bs_31 = [r for r in all_rows if r["historical_r1_layer"] == "MISSED_BLIND_SPOT"]
    bs_31_fixed = sum(1 for r in bs_31 if r["exact_match"] and r["actual_layer"] != "MISSED_BLIND_SPOT")
    n_new_total = len(new_rows)
    n_new_exact = sum(1 for r in new_rows if r["exact_match"])

    full_68_pass = (
        n_total == 68
        and n_exact == 68
        and n_missed == 0
        and n_unrel == 0
        and n_new_total == 9
        and n_new_exact == 9
        and len(bs_31) == 31
        and bs_31_fixed == 31
        and real_batch_sanity_ok
        and clean_no_bundle_fail_closed_ok
    )
    summary = {
        "generated_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "clean_baseline_status": base_summary["status"],
        "clean_baseline_failures": base_summary["failure_count"],
        "clean_no_bundle_status": base_nobundle_summary["status"],
        "clean_no_bundle_failures": base_nobundle_summary["failure_count"],
        "clean_no_bundle_fail_closed_ok": clean_no_bundle_fail_closed_ok,
        "total_cases": n_total,
        "exact_match_count": n_exact,
        "target_check_hit_count": n_exact,
        "unrelated_findings_case_count": n_unrel,
        "missed_blind_spots_remaining": n_missed,
        "historical_31_blindspots_total": len(bs_31),
        "historical_31_blindspots_closed": bs_31_fixed,
        "f14e_ulp_bug_fixed": any(r["case_id"] == "F14e_ulp_distance_signed_zero_bug" and r["exact_match"] for r in all_rows),
        "new_cases_total": n_new_total,
        "new_cases_exact_match_count": n_new_exact,
        "new_cases_failed": [r["case_id"] for r in new_rows if not r["exact_match"]],
        "real_batch_sanity_ok": real_batch_sanity_ok,
        "real_batch_sanity_errors": real_batch_sanity_errors,
        "failed_cases": [r["case_id"] for r in all_rows if not r["exact_match"]],
        "status": "PASS" if full_68_pass else "FAIL",
    }
    (out_dir / "fault_regression_68_summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return summary


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--work-dir", type=Path, required=True)
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--real-raw-dir", type=Path, default=None)
    ap.add_argument("--real-bundle-dir", type=Path, default=None)
    ap.add_argument("--real-gates-dir", type=Path, default=None)
    ap.add_argument("--r1-matrix-csv", type=Path, default=None)
    ap.add_argument(
        "--allow-stdlib-skip-f14e",
        action="store_true",
        help="Local Mac pure-stdlib dry-run only: marks F14e as SKIPPED_MISSING_NUMPY_SCIPY instead of ENV_MISSING_DEPS (never passes overall status).",
    )
    args = ap.parse_args()
    summary = run_full_68_suite(
        args.work_dir,
        args.out_dir,
        real_raw_dir=args.real_raw_dir,
        real_bundle_dir=args.real_bundle_dir,
        real_gates_dir=args.real_gates_dir,
        r1_matrix_csv=args.r1_matrix_csv,
        allow_stdlib_skip_f14e=args.allow_stdlib_skip_f14e,
    )
    print(json.dumps(summary, indent=2, ensure_ascii=False))
    return 0 if summary["status"] == "PASS" else 1


if __name__ == "__main__":
    raise SystemExit(main())
