"""LFDMFP integration configuration contracts; stdlib-only, run on haiqin."""
from __future__ import annotations

import copy
import json
from pathlib import Path
import unittest

from scripts.network_training.catalog import ARCHITECTURES, METHODS, SCM_ONLY_MODELS, resolve_selection
from scripts.remote_workflow import config, model_plan


PRESET = Path(__file__).resolve().parents[1] / "presets/full.toml"


class LfdIntegrationConfigurationTests(unittest.TestCase):
    def candidate(self, fields):
        candidate = copy.deepcopy(config.load_config(PRESET))
        candidate["mfp"] = fields
        return candidate

    def test_defaults_and_overrides_preserve_other_configuration_and_model_scope(self):
        original = config.load_config(PRESET)
        defaults = config.mfp_config(original)
        self.assertEqual({key: defaults[key] for key in (
            "lfd_integration_max_cell_m", "lfd_integration_rtol", "lfd_integration_max_refinements")},
            {"lfd_integration_max_cell_m": 2.0, "lfd_integration_rtol": 1e-5,
             "lfd_integration_max_refinements": 6})
        self.assertNotIn("mfp", original)
        for fields in ({}, {"lfd_integration_max_cell_m": .5, "lfd_integration_rtol": 2e-6,
                            "lfd_integration_max_refinements": 6},
                       {"lfd_integration_max_refinements": 2},
                       {"lfd_integration_max_refinements": 8}):
            candidate = self.candidate(fields)
            snapshot = copy.deepcopy(candidate)
            with self.subTest(fields=fields):
                self.assertEqual(config.validate_config(candidate), snapshot)
                effective = config.mfp_config(candidate)
                self.assertTrue(all(effective[key] == value for key, value in fields.items()))
                self.assertEqual(candidate["experiment"], original["experiment"])
        self.assertEqual(len(model_plan.model_plan("experiment")), 26)
        registered = [resolve_selection(method, architecture)
                      for method in METHODS for architecture in ARCHITECTURES
                      if method == "SCM" or architecture not in SCM_ONLY_MODELS]
        self.assertEqual(len(registered), 44)
        self.assertEqual(len({(item["method"], item["model"]) for item in registered}), 44)

    def test_invalid_integration_limits_and_boolean_values_are_rejected(self):
        invalid = {
            "lfd_integration_max_cell_m": (0, -1, True, False, "2.0", None, float("nan"), float("inf")),
            "lfd_integration_rtol": (0, -1e-5, 1, 2, True, False, "1e-5", None, float("nan"), float("inf")),
            "lfd_integration_max_refinements": (0, 1, 9, -1, 2.0, True, False, "4", None, float("nan"), float("inf")),
        }
        for field, values in invalid.items():
            for value in values:
                with self.subTest(field=field, value=value):
                    with self.assertRaisesRegex(ValueError, field):
                        config.validate_config(self.candidate({field: value}))

    def test_unknown_integration_fields_and_non_table_mfp_are_rejected(self):
        for fields in ({"lfd_integration_tolerance": 1e-5},
                       {"lfd_integration_max_refinements": 4, "unknown": True},
                       True, False, None, []):
            with self.subTest(fields=fields):
                with self.assertRaisesRegex(ValueError, r"\[mfp\] fields"):
                    config.validate_config(self.candidate(fields))


class Topic03ReviewConfigurationTests(unittest.TestCase):
    PRESETS_DIR = Path(__file__).resolve().parents[1] / "presets"
    REVIEW_DIR = PRESETS_DIR / "small_sample_generalization/review_20261110"
    SSG_PROTOCOLS = PRESETS_DIR / "small_sample_generalization/protocols"
    AB_PROTOCOLS = PRESETS_DIR / "academic_baselines/protocols"

    def test_optional_training_ablation_fields_accept_valid_and_reject_invalid_types(self):
        baseline = config.load_config(PRESET)
        for key in (
            "mtcl_lambda_cl",
            "conformer_striation_branch",
            "conformer_contrast_calibration",
            "conformer_hybrid_readout",
            "proto_bc_backbone",
            "proto_filter_mix",
            "proto_rnc_loss",
            "proto_local_residual",
            "cproto_striation_branch",
            "cproto_contrast_calibration",
            "cproto_memory_rnc",
            "cproto_multiscale_tangent",
            "bproto_radial_clean",
            "bproto_striation_product",
            "bproto_hybrid_ld_readout",
            "bproto_batch_renorm",
        ):
            self.assertNotIn(key, baseline["training"])

        for lambda_cl in (0, 0.0, 0.20, 1.5):
            for flag_val in (True, False):
                candidate = copy.deepcopy(baseline)
                candidate["training"].update(
                    mtcl_lambda_cl=lambda_cl,
                    conformer_striation_branch=flag_val,
                    conformer_contrast_calibration=flag_val,
                    conformer_hybrid_readout=flag_val,
                    proto_bc_backbone=flag_val,
                    proto_filter_mix=flag_val,
                    proto_rnc_loss=flag_val,
                    proto_local_residual=flag_val,
                    cproto_striation_branch=flag_val,
                    cproto_contrast_calibration=flag_val,
                    cproto_memory_rnc=flag_val,
                    cproto_multiscale_tangent=flag_val,
                    bproto_radial_clean=flag_val,
                    bproto_striation_product=flag_val,
                    bproto_hybrid_ld_readout=flag_val,
                    bproto_batch_renorm=flag_val,
                )
                snapshot = copy.deepcopy(candidate)
                with self.subTest(lambda_cl=lambda_cl, flag_val=flag_val):
                    self.assertEqual(config.validate_config(candidate), snapshot)

        for bad_lambda in (-0.1, -1, True, False, "0.2", None, float("nan"), float("inf"), float("-inf")):
            candidate = copy.deepcopy(baseline)
            candidate["training"]["mtcl_lambda_cl"] = bad_lambda
            with self.subTest(field="mtcl_lambda_cl", value=bad_lambda):
                with self.assertRaisesRegex(ValueError, r"training\.mtcl_lambda_cl"):
                    config.validate_config(candidate)

        for key in (
            "conformer_striation_branch",
            "conformer_contrast_calibration",
            "conformer_hybrid_readout",
            "proto_bc_backbone",
            "proto_filter_mix",
            "proto_rnc_loss",
            "proto_local_residual",
            "cproto_striation_branch",
            "cproto_contrast_calibration",
            "cproto_memory_rnc",
            "cproto_multiscale_tangent",
            "bproto_radial_clean",
            "bproto_striation_product",
            "bproto_hybrid_ld_readout",
            "bproto_batch_renorm",
        ):
            for bad_bool in ("no", "false", "true", 0, 1, 0.0, None, [], {}):
                candidate = copy.deepcopy(baseline)
                candidate["training"][key] = bad_bool
                with self.subTest(field=key, value=bad_bool):
                    with self.assertRaisesRegex(ValueError, rf"training\.{key} must be boolean"):
                        config.validate_config(candidate)

    def test_review_20261110_all_48_presets_validate_and_match_origin_generation_payload_bytes(self):
        all_tomls = sorted(self.REVIEW_DIR.rglob("*.toml"))
        self.assertEqual(len(all_tomls), 48)

        groups = {
            "grnn_periodic_blocked": (
                sorted((self.REVIEW_DIR / "grnn_periodic_blocked").glob("*.toml")),
                self.SSG_PROTOCOLS,
            ),
            "cl020_no_contrast": (
                sorted((self.REVIEW_DIR / "ablations/cl020_no_contrast").glob("*.toml")),
                self.AB_PROTOCOLS,
            ),
            "no_striation": (
                sorted((self.REVIEW_DIR / "ablations/no_striation").glob("*.toml")),
                self.AB_PROTOCOLS,
            ),
            "no_hybrid_readout": (
                sorted((self.REVIEW_DIR / "ablations/no_hybrid_readout").glob("*.toml")),
                self.AB_PROTOCOLS,
            ),
        }
        for group_name, (paths, origin_dir) in groups.items():
            self.assertEqual(len(paths), 12, f"Expected 12 TOMLs in {group_name}")
            for path in paths:
                origin_path = origin_dir / path.name
                self.assertTrue(origin_path.is_file(), f"Missing origin preset {origin_path}")
                with self.subTest(group=group_name, name=path.name):
                    review_cfg = config.load_config(path)
                    origin_cfg = config.load_config(origin_path)
                    self.assertEqual(review_cfg["dataset"]["manual_dataset_variant_tag"], "")
                    self.assertNotIn("supplemental_features", review_cfg["dataset"])
                    self.assertEqual(review_cfg["experiment"]["methods"], ["SCM"])

                    if group_name == "grnn_periodic_blocked":
                        self.assertEqual(review_cfg["experiment"]["networks"], ["GRNN"])
                        self.assertEqual(review_cfg["grnn"]["val_split_mode"], "periodic_blocked")
                        self.assertEqual(review_cfg["grnn"]["val_fraction"], 0.20)
                        self.assertEqual(review_cfg["grnn"]["val_gap_s"], review_cfg["training"]["val_gap_s"])
                        self.assertEqual(
                            review_cfg["grnn"]["reference_subsample_stride"],
                            origin_cfg["grnn"]["reference_subsample_stride"],
                        )
                    elif group_name == "cl020_no_contrast":
                        self.assertEqual(
                            review_cfg["experiment"]["networks"],
                            ["mtcl_Net", "complex_FreqConformer_LD"],
                        )
                        self.assertEqual(review_cfg["training"]["mtcl_lambda_cl"], 0.20)
                        self.assertIs(review_cfg["training"]["conformer_contrast_calibration"], False)
                    elif group_name == "no_striation":
                        self.assertEqual(review_cfg["experiment"]["networks"], ["complex_FreqConformer_LD"])
                        self.assertIs(review_cfg["training"]["conformer_striation_branch"], False)
                    elif group_name == "no_hybrid_readout":
                        self.assertEqual(review_cfg["experiment"]["networks"], ["complex_FreqConformer_LD"])
                        self.assertIs(review_cfg["training"]["conformer_hybrid_readout"], False)

                    for methods in (None, ("SCM",), ("RBD",), ("RBD", "SCM")):
                        review_bytes = json.dumps(
                            config.generation_payload(review_cfg, methods=methods),
                            sort_keys=True,
                            separators=(",", ":"),
                        ).encode("utf-8")
                        origin_bytes = json.dumps(
                            config.generation_payload(origin_cfg, methods=methods),
                            sort_keys=True,
                            separators=(",", ":"),
                        ).encode("utf-8")
                        self.assertEqual(review_bytes, origin_bytes)


if __name__ == "__main__":
    unittest.main()
