"""LFDMFP integration configuration contracts; stdlib-only, run on haiqin."""
from __future__ import annotations

import copy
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
        self.assertEqual(len(registered), 31)
        self.assertEqual(len({(item["method"], item["model"]) for item in registered}), 31)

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


if __name__ == "__main__":
    unittest.main()
