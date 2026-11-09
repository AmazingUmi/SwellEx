"""CUDA parity and resume-identity checks for explicit optimization choices."""
from __future__ import annotations

import copy
import unittest
from unittest.mock import patch

import torch

from scripts.network_training.neural.optimizers import (
    make_optimizer, make_scheduler, validate_resume_optimization,
)
from scripts.network_training.neural.training_utils import run_epoch


class OptimizationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        if not torch.cuda.is_available():
            raise RuntimeError("Optimizer parity checks require haiqin CUDA; no fallback")

    def test_historical_adamw_cosine_exact_parameter_moment_lr_parity(self):
        initial = torch.tensor([0.3, -0.7, 1.2], device="cuda")
        candidate = torch.nn.Parameter(initial.clone())
        reference = torch.nn.Parameter(initial.clone())
        actual = make_optimizer([candidate], name="adamw", lr=3e-4, weight_decay=1e-4)
        expected = torch.optim.AdamW([reference], lr=3e-4, weight_decay=1e-4)
        schedule = make_scheduler(actual, name="cosine", epochs=6)
        old_schedule = torch.optim.lr_scheduler.CosineAnnealingLR(expected, T_max=6)
        for step in range(6):
            for parameter, optimizer in ((candidate, actual), (reference, expected)):
                optimizer.zero_grad()
                (parameter.square().sum() + (step+1) * parameter.sum()).backward()
                optimizer.step()
            schedule.step()
            old_schedule.step()
            self.assertTrue(torch.equal(candidate, reference))
            self.assertEqual(actual.param_groups[0]["lr"], expected.param_groups[0]["lr"])
            for name in ("step", "exp_avg", "exp_avg_sq"):
                self.assertTrue(torch.equal(actual.state[candidate][name], expected.state[reference][name]))
        self.assertEqual(actual.param_groups[0]["lr"], 0.0)

    def test_adam_constant_matches_torch_and_restores_moments(self):
        parameter = torch.nn.Parameter(torch.tensor([0.5, -0.9], device="cuda"))
        reference = torch.nn.Parameter(parameter.detach().clone())
        actual = make_optimizer([parameter], name="adam", lr=1e-4, weight_decay=0.0)
        expected = torch.optim.Adam([reference], lr=1e-4, weight_decay=0.0)
        schedule = make_scheduler(actual, name="constant", epochs=3)
        for _ in range(3):
            for p, optimizer in ((parameter, actual), (reference, expected)):
                optimizer.zero_grad()
                p.square().sum().backward()
                optimizer.step()
            schedule.step()
            self.assertEqual(actual.param_groups[0]["lr"], 1e-4)
            self.assertTrue(torch.equal(parameter, reference))
        restored_parameter = torch.nn.Parameter(parameter.detach().clone())
        restored = make_optimizer([restored_parameter], name="adam", lr=1e-4, weight_decay=0.0)
        restored.load_state_dict(copy.deepcopy(actual.state_dict()))
        for p, optimizer in ((parameter, actual), (restored_parameter, restored)):
            optimizer.zero_grad()
            p.square().sum().backward()
            optimizer.step()
        self.assertTrue(torch.equal(parameter, restored_parameter))

    def test_resume_rejects_silent_algorithm_changes_and_supports_known_history(self):
        validate_resume_optimization({}, requested="adamw", requested_schedule="cosine")
        current = {"optimizer_name": "adam", "scheduler_name": "constant"}
        validate_resume_optimization(current, requested="adam", requested_schedule="constant")
        for checkpoint, optimizer, schedule in (
            ({}, "adam", "cosine"), ({}, "adamw", "constant"),
            (current, "adamw", "constant"), (current, "adam", "cosine"),
            ({"optimizer_name": "invented"}, "adamw", "cosine"),
        ):
            with self.subTest(checkpoint=checkpoint, optimizer=optimizer, schedule=schedule):
                with self.assertRaises(ValueError):
                    validate_resume_optimization(checkpoint, requested=optimizer, requested_schedule=schedule)

    def test_grad_clip_default_parity_and_zero_really_disables_clip(self):
        device = torch.device("cuda")
        initial = torch.nn.Linear(1, 1).to(device)
        with torch.no_grad():
            initial.weight.fill_(1.0)
            initial.bias.zero_()
        x = torch.tensor([[10.0], [20.0]], device=device)
        y = torch.tensor([[1.0], [2.0]], device=device)
        criterion = torch.nn.MSELoss()
        for maximum in (5.0, 0.0):
            model, reference = copy.deepcopy(initial), copy.deepcopy(initial)
            optimizer = torch.optim.SGD(model.parameters(), lr=0.1)
            reference_optimizer = torch.optim.SGD(reference.parameters(), lr=0.1)
            criterion(reference(x), y).backward()
            if maximum:
                torch.nn.utils.clip_grad_norm_(reference.parameters(), max_norm=5.0)
                run_epoch(model, [(x, y)], criterion, device, 0.0, 1.0, optimizer=optimizer)
            else:
                with patch("torch.nn.utils.clip_grad_norm_", side_effect=AssertionError("clip invoked")):
                    run_epoch(model, [(x, y)], criterion, device, 0.0, 1.0, optimizer=optimizer,
                              grad_clip_max_norm=0.0)
            reference_optimizer.step()
            for actual, expected in zip(model.parameters(), reference.parameters(), strict=True):
                torch.testing.assert_close(actual, expected, rtol=0, atol=0)

    def test_resume_clip_identity_with_legacy_and_unclipped_checkpoints(self):
        arguments = {"requested": "adamw", "requested_schedule": "cosine"}
        validate_resume_optimization({}, **arguments, requested_grad_clip=5.0)
        validate_resume_optimization({"grad_clip_max_norm": 0.0}, **arguments, requested_grad_clip=0.0)
        for checkpoint, requested in (({}, 0.0), ({"grad_clip_max_norm": 0.0}, 5.0)):
            with self.assertRaisesRegex(ValueError, "grad_clip_max_norm"):
                validate_resume_optimization(checkpoint, **arguments, requested_grad_clip=requested)


if __name__ == "__main__":
    unittest.main()
