"""Historical ACA structure and training-objective checks on haiqin CUDA."""

import unittest

import torch

from scripts.network_training.neural.paper_models.aca_author import (
    AcaAuthorConfig,
    AcaAuthorNet,
    _cross_stitch,
    _joint_gain,
)


class HistoricalAcaTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        if not torch.cuda.is_available():
            raise RuntimeError("Historical ACA validation requires haiqin CUDA.")
        cls.device = torch.device("cuda")

    def test_agc_combines_streams_at_each_time(self):
        mel = torch.zeros((1, 21, 75, 64), device=self.device)
        gcc = torch.zeros((1, 210, 75, 64), device=self.device)
        mel[:, :, 0] = 2.0
        gcc[:, :, 0] = 4.0
        mel[:, :, 1] = 10.0
        gcc[:, :, 1] = 1.0
        got_mel, got_gcc = _joint_gain(mel, gcc)
        # For any frame the two branches share a single gain, with 1:10 bin counts.
        energy = torch.tensor([(4.0 + 10 * 16.0) / 11, (100.0 + 10 * 1.0) / 11], device=self.device)
        gain = (0.8 + 0.2 / (energy + 1.0e-6)).reshape(1, 1, 2, 1)
        torch.testing.assert_close(got_mel[:, :, :2], mel[:, :, :2] * gain)
        torch.testing.assert_close(got_gcc[:, :, :2], gcc[:, :, :2] * gain)
        torch.testing.assert_close(got_mel[:, :, 2:], mel[:, :, 2:])
        torch.testing.assert_close(got_gcc[:, :, 2:], gcc[:, :, 2:])

    def test_cross_stitch_uses_updated_mel_for_gcc(self):
        mel = torch.tensor([[[1.0, 2.0]]], device=self.device)
        gcc = torch.tensor([[[10.0, 20.0]]], device=self.device)
        weights = torch.tensor([[[2.0, 3.0], [4.0, 5.0]], [[1.0, 2.0], [3.0, 4.0]]], device=self.device)
        got_mel, got_gcc = _cross_stitch(mel, gcc, weights, channel_axis=2)
        torch.testing.assert_close(got_mel, torch.tensor([[[32.0, 42.0]]], device=self.device))
        torch.testing.assert_close(got_gcc, torch.tensor([[[178.0, 206.0]]], device=self.device))

    def test_full_parameter_count_native_shapes_and_loss_backward(self):
        model = AcaAuthorNet(AcaAuthorConfig(231, 8)).to(self.device)
        self.assertEqual(sum(p.numel() for p in model.parameters()), 40_502_545)
        self.assertEqual([tuple(w.shape) for w in model.stitch], [(128, 2, 2), (256, 2, 2), (512, 2, 2), (512, 2, 2)])
        self.assertTrue(all(bool(torch.all((w >= 0.1) & (w <= 0.9))) for w in model.stitch))
        self.assertEqual(model.dropout.p, 0.05)
        for conformer in (model.mel_conformer, model.gcc_conformer):
            self.assertEqual(len(conformer.layers), 2)
            self.assertFalse(any(isinstance(m, torch.nn.Dropout) and m.p for m in conformer.modules()))

        with self.assertRaisesRegex(ValueError, "native"):
            model(torch.zeros(1, 2, 231, 8, device=self.device))
        features = {
            "log_mel": torch.randn(1, 21, 75, 64, device=self.device),
            "gcc_phat": torch.randn(1, 210, 75, 64, device=self.device),
        }
        with self.assertRaisesRegex(ValueError, "75,64"):
            model({**features, "log_mel": features["log_mel"].transpose(2, 3)})
        with self.assertRaisesRegex(ValueError, "stage"):
            AcaAuthorNet(AcaAuthorConfig(231, 8, stage="paper_transfer"))

        model.configure_training([1.0, 2.0], 1.5, 0.3)
        seen = []
        modules = [*model.mel_encoder, *model.gcc_encoder, model.mel_conformer, model.gcc_conformer]
        for module in modules:
            module.register_forward_hook(lambda _m, _inputs, output: seen.append(tuple(output.shape)))
        norm, aux = model.forward_with_aux(features)
        expected_stages = [(1, 64, 75, 64), (1, 128, 15, 16), (1, 256, 15, 4), (1, 512, 15, 2)]
        self.assertEqual(seen, [shape for shape in expected_stages for _ in range(2)] + [(1, 15, 512)] * 2)
        self.assertEqual(tuple(norm.shape), (1, 1))
        torch.testing.assert_close(norm * 0.3 + 1.5, aux["prediction_km"], atol=2e-7, rtol=1e-5)
        label_km = torch.tensor([[2.0]], device=self.device)
        loss = model.compute_loss(aux, torch.full_like(label_km, float("nan")), label_km)
        torch.testing.assert_close(loss, (aux["prediction_km"] - label_km).square().mean())
        loss.backward()
        for name, param in model.named_parameters():
            if name in ("fc.weight", "fc.bias"):
                self.assertIsNone(param.grad, name)
            else:
                self.assertIsNotNone(param.grad, name)
                self.assertTrue(bool(torch.isfinite(param.grad).all()), name)
        for weight in model.stitch:
            self.assertGreater(int(torch.count_nonzero(weight.grad)), 0)
