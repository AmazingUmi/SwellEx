import unittest

import torch
from torch import nn
from torch.nn.functional import cross_entropy

from scripts.network_training.neural.paper_models.niu2019 import (
    COARSE, EXPERT_ROLES, ROLES, Niu2019ClassAxes, Niu2019Geometry,
    build_classifier, route_predictions,
)


def distance_axis(low, high):
    return tuple(i / 10 for i in range(low * 10, high * 10 + 1))


PAPER_AXES = Niu2019ClassAxes(
    (1, 5, 10, 15, 20), tuple(distance_axis(*limits) for limits in ((1, 6), (4, 11), (9, 16), (14, 20))),
    tuple(range(2, 61, 2)),
)
GEOMETRY = Niu2019Geometry(frequency_bins=101, stem_stride=2, stage_strides=(1, 2, 2, 2))


class _ControlledClassifier(nn.Module):
    def __init__(self, classes, class_id=None):
        super().__init__()
        self.classes = classes
        self.class_id = class_id
        self.calls = []

    def forward(self, x):
        raw_ids = x[:, 0, 0].long()
        self.calls.append(raw_ids.tolist())
        ids = raw_ids if self.class_id is None else torch.full_like(raw_ids, self.class_id)
        return nn.functional.one_hot(ids, self.classes).to(x.dtype)


class Niu2019StructureTest(unittest.TestCase):
    def test_nine_full_independent_table_i_and_iii_networks(self):
        # Shape-only verification uses metadata tensors without any device arithmetic.
        with torch.device("meta"):
            models = [build_classifier(role, GEOMETRY, PAPER_AXES) for role in ROLES]
            dummy = torch.empty((2, 1, 101))
            outputs = [model(dummy) for model in models]
        widths = (4, 51, 30, 71, 30, 71, 30, 61, 30)
        self.assertEqual(tuple(out.shape[1] for out in outputs), widths)
        self.assertEqual(len({id(model.stem[0].weight) for model in models}), 9)
        self.assertEqual(len({id(model.stages[3][2].conv3.weight) for model in models}), 9)
        for model in models:
            self.assertEqual(model.stem[0].kernel_size, (7,))
            self.assertEqual(model.stem[0].out_channels, 64)
            self.assertEqual(tuple(map(len, model.stages)), (3, 4, 6, 3))
            self.assertEqual(tuple(stage[0].conv3.out_channels for stage in model.stages), (256, 512, 1024, 2048))
            self.assertEqual(tuple(stage[0].conv1.stride[0] for stage in model.stages), (1, 2, 2, 2))
            self.assertEqual(tuple(model.stages[-1][0].conv2.stride), (1,))
            self.assertFalse(any(isinstance(layer, (nn.MaxPool1d, nn.Conv2d)) for layer in model.modules()))
            self.assertEqual(sum(isinstance(layer, nn.Conv1d) for layer in model.modules()), 53)
            self.assertIsInstance(model.average_pool, nn.AdaptiveAvgPool1d)
            self.assertEqual(model.classifier.in_features, 2048)

    def test_swellex_201_bin_profile_retains_four_overlapping_experts(self):
        range_axes = tuple(tuple(index / 10 for index in range(low, high + 1))
                           for low, high in ((5, 30), (20, 55), (45, 80), (70, 100)))
        axes = Niu2019ClassAxes((.5, 2.5, 5, 7.5, 10), range_axes, PAPER_AXES.depth_m)
        geometry = Niu2019Geometry(201, GEOMETRY.stem_stride, GEOMETRY.stage_strides)
        with torch.device("meta"):
            spectrum = torch.empty((2, 1, 201))
            shapes = tuple(build_classifier(role, geometry, axes)(spectrum).shape[1] for role in ROLES)
        self.assertEqual(shapes, (4, 26, 30, 36, 30, 36, 30, 31, 30))
        self.assertEqual(set(range_axes[0]) & set(range_axes[1]), set(range_axes[1][:11]))

    def test_contract_rejects_contracted_hierarchy(self):
        with self.assertRaisesRegex(ValueError, "four coarse"):
            Niu2019ClassAxes((1, 5, 10), PAPER_AXES.fine_range_km, PAPER_AXES.depth_m)
        with self.assertRaisesRegex(ValueError, "entire coarse interval"):
            Niu2019ClassAxes(PAPER_AXES.coarse_range_edges_km, ((1, 4), *PAPER_AXES.fine_range_km[1:]),
                             PAPER_AXES.depth_m)
        with self.assertRaisesRegex(ValueError, "stride"):
            Niu2019Geometry(101, 0, (1, 2, 2, 2))
        with self.assertRaisesRegex(ValueError, "role"):
            build_classifier("depth_5", GEOMETRY, PAPER_AXES)


class Niu2019CudaTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        if not torch.cuda.is_available():
            raise RuntimeError("Niu2019 numeric validation requires CUDA.")
        cls.device = torch.device("cuda:0")

    def test_full_network_cross_entropy_gradients(self):
        torch.manual_seed(2026)
        model = build_classifier("range_2", GEOMETRY, PAPER_AXES).to(self.device)
        inputs = torch.rand(3, 1, 101, device=self.device)
        target = torch.tensor([0, 13, 70], device=self.device)
        logits = model(inputs)
        loss = cross_entropy(logits, target)
        self.assertTrue(torch.isfinite(loss))
        loss.backward()
        for parameter in (model.stem[0].weight, model.stages[-1][-1].conv3.weight, model.classifier.weight):
            self.assertTrue(torch.isfinite(parameter.grad).all())
            self.assertGreater(parameter.grad.abs().sum().item(), 0)
        model.eval()
        with torch.inference_mode():
            torch.testing.assert_close(model.probabilities(inputs).sum(dim=1), torch.ones(3, device=self.device))
        with self.assertRaisesRegex(ValueError, "magnitude"):
            model(inputs.squeeze(1))

    def test_coarse_boundaries_and_hard_route_preserve_original_batch_order(self):
        labels = torch.tensor([1, 4.99, 5, 10, 15, 20], device=self.device)
        self.assertEqual(PAPER_AXES.coarse_classes(labels).tolist(), [0, 0, 1, 2, 3, 3])
        with self.assertRaisesRegex(ValueError, "outside"):
            PAPER_AXES.coarse_classes(torch.tensor([20.01], device=self.device))
        widths = PAPER_AXES.class_counts()
        models = {COARSE: _ControlledClassifier(4).eval()}
        for branch, (range_role, depth_role) in enumerate(EXPERT_ROLES):
            models[range_role] = _ControlledClassifier(widths[range_role], branch).eval()
            models[depth_role] = _ControlledClassifier(widths[depth_role], branch + 1).eval()
        inputs = torch.zeros(5, 1, 101, device=self.device)
        inputs[:, 0, 0] = torch.tensor([3, 0, 1, 3, 0], device=self.device)
        result = route_predictions(inputs, models, PAPER_AXES)
        self.assertEqual(result.coarse_class.tolist(), [3, 0, 1, 3, 0])
        torch.testing.assert_close(result.range_km, inputs.new_tensor([14.3, 1, 4.1, 14.3, 1]))
        torch.testing.assert_close(result.depth_m, inputs.new_tensor([10, 4, 6, 10, 4]))
        self.assertEqual(models["range_4"].calls, [[3, 3]])
        self.assertEqual(models["depth_2"].calls, [[1]])
        self.assertEqual(models["range_3"].calls, [])
        self.assertEqual(models["depth_3"].calls, [])
        models[COARSE].train()
        with self.assertRaisesRegex(ValueError, "evaluation"):
            route_predictions(inputs, models, PAPER_AXES)
