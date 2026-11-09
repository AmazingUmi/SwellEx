"""Explicit paper optimizer fields without mutating historical preset configs."""
from __future__ import annotations

import copy
from pathlib import Path
import unittest

from scripts.remote_workflow.config import load_config, validate_config


class TrainingOptimizerConfigurationTests(unittest.TestCase):
    def baseline(self):
        return load_config(Path(__file__).resolve().parents[1] / "presets/full.toml")

    def test_absent_choices_preserve_configuration_bytes_semantics(self):
        candidate = self.baseline()
        before = copy.deepcopy(candidate)
        self.assertNotIn("optimizer", candidate["training"])
        self.assertNotIn("lr_schedule", candidate["training"])
        self.assertNotIn("grad_clip_max_norm", candidate["training"])
        self.assertEqual(validate_config(candidate), before)

    def test_explicit_adam_constant_and_invalid_choices(self):
        for optimizer in ("adamw", "adam"):
            for schedule in ("cosine", "constant"):
                candidate = self.baseline()
                candidate["training"].update(optimizer=optimizer, lr_schedule=schedule)
                self.assertEqual(validate_config(candidate), candidate)
        for field in ("optimizer", "lr_schedule"):
            for value in (None, True, 1, [], "unknown", ""):
                candidate = self.baseline()
                candidate["training"][field] = value
                with self.subTest(field=field, value=value):
                    with self.assertRaisesRegex(ValueError, field):
                        validate_config(candidate)

    def test_grad_clip_must_be_finite_nonnegative_with_zero_disabled(self):
        for value in (0, 0.0, 2.5, 5):
            candidate = self.baseline()
            candidate["training"]["grad_clip_max_norm"] = value
            self.assertEqual(validate_config(candidate), candidate)
        for value in (None, True, -1, float("inf"), float("nan"), "0", []):
            candidate = self.baseline()
            candidate["training"]["grad_clip_max_norm"] = value
            with self.subTest(value=value), self.assertRaisesRegex(ValueError, "grad_clip_max_norm"):
                validate_config(candidate)


if __name__ == "__main__":
    unittest.main()
