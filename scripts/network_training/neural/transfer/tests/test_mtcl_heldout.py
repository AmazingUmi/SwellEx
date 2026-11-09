"""CUDA contracts for MTCL schedules and final independent S-head evaluation."""
from __future__ import annotations

import csv
from dataclasses import replace
import json
import math
import unittest

import torch

from scripts.network_training.neural.paper_models.configs import MtclPaperConfig
from scripts.network_training.neural.transfer import Partition, ScheduleSpec, StageData, train_stage
from scripts.network_training.neural.transfer.mtcl_heldout import evaluate_mtcl_heldout
from scripts.network_training.neural.transfer.tests import test_transfer as fixtures


class MtclHeldoutTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        if not torch.cuda.is_available():
            raise RuntimeError("MTCL transfer evaluation tests require haiqin CUDA.")

    def setUp(self):
        self.f = fixtures.TransferTests("test_refuses_signature_mismatch_and_partition_leakage_before_training")
        self.f.setUp()
        self.addCleanup(self.f.doCleanups)

    def test_schedule_is_per_stage_and_final_evaluation_preserves_physical_scale(self):
        f = self.f
        config = MtclPaperConfig(6, 3, range_neighborhood_km=.03, depth_neighborhood_m=25)
        source_data = StageData(f.standard, f.perturbed, Partition((0, 1), (0, 0)), Partition((4, 5), (4, 4)))
        source_config = replace(f._config("mtcl-source", config, stage="simulation_pretrain"),
                                scheduler=ScheduleSpec("StepLR", 1, .1))
        source_result = train_stage(data=source_data, config=source_config, output_dir=f.root / "source", warm_start=None)
        warm = f._warm(source_result, "mtcl-source", paired=True)
        target_config = replace(f._config("mtcl-target", config, stage="finetune"),
                                scheduler=ScheduleSpec("StepLR", 1, .9))
        target_result = train_stage(data=f.target, config=target_config, output_dir=f.root / "target", warm_start=warm)
        source, source_log = f._load(source_result)
        target, target_log = f._load(target_result)
        self.assertEqual([h["learning_rates"] for h in source_log["history"]], [[1e-3], [1e-4]])
        self.assertEqual(target_log["history"][0]["learning_rates"], [2e-4])
        self.assertAlmostEqual(target_log["history"][1]["learning_rates"][0], 1.8e-4)
        self.assertEqual(target["scheduler_state"]["last_epoch"], target_log["best_epoch"])
        self.assertEqual(target_log["optimizer_state_entries_at_start"], 0)
        for name in ("target_mean_km", "target_std_km"):
            self.assertEqual(target_log[name], source_log[name])
        for key in source["model_state"]:
            if key.startswith(("backbone.", "head_p.", "head_sps.")):
                self.assertTrue(torch.equal(source["model_state"][key], target["model_state"][key]))

        heldout = f._bank("heldout", None, [1.2, 1.7], 2040, time_offset=20)
        args = dict(source=warm, target_checkpoint=fixtures.artifact(target_result.checkpoint),
                    target_manifest=fixtures.artifact(target_result.manifest), heldout=heldout, device_index=0)
        result = evaluate_mtcl_heldout(**args, output_dir=f.root / "evaluation")
        report = json.loads(result.manifest.read_text())
        with result.predictions.open() as handle:
            rows = list(csv.DictReader(handle))
        self.assertEqual(report["target_head"], "S")
        self.assertEqual(report["metrics"]["samples"], 2)
        self.assertEqual(report["target_mean_km"], source_log["target_mean_km"])
        errors = [abs(float(row["pred_range_km"]) - float(row["true_range_km"])) for row in rows]
        self.assertAlmostEqual(report["metrics"]["mae_km"], math.fsum(errors) / 2, places=5)
        self.assertAlmostEqual(report["metrics"]["rmse_km"], math.sqrt(math.fsum(e*e for e in errors)/2), places=5)
        self.assertEqual([float(row["window_center_s"]) for row in rows], [20.5, 21.5])
        overlapping = f._bank("overlapping", None, [1.2, 1.7], 2041, time_offset=4)
        with self.assertRaisesRegex(ValueError, "overlaps"):
            evaluate_mtcl_heldout(**{**args, "heldout": overlapping}, output_dir=f.root / "rejected")
        self.assertFalse((f.root / "rejected").exists())
        altered = f.root / "altered.pt"
        altered.write_bytes(target_result.checkpoint.read_bytes() + b"changed")
        with self.assertRaisesRegex(ValueError, "checkpoint SHA256"):
            evaluate_mtcl_heldout(**{**args, "target_checkpoint": replace(args["target_checkpoint"], path=altered)},
                                  output_dir=f.root / "rejected")

    def test_invalid_schedule_rejected_before_new_output(self):
        f = self.f
        model = MtclPaperConfig(6, 3)
        config = f._config("bad-schedule", model, stage="simulation_pretrain")
        for schedule in (ScheduleSpec("unknown", 1, .1), ScheduleSpec("StepLR", 0, .1),
                         ScheduleSpec("StepLR", 1, float("nan")), ScheduleSpec("StepLR", 1, 0)):
            with self.subTest(schedule=schedule), self.assertRaisesRegex(ValueError, "Stage scheduler"):
                train_stage(data=f.source_ld, config=replace(config, scheduler=schedule),
                            output_dir=f.root / "invalid", warm_start=None)
            self.assertFalse((f.root / "invalid").exists())
