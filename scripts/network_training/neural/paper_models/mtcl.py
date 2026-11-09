"""MTCL paper-core architecture and explicit single-domain ablation.

Zhao et al., Remote Sensing 2026, 18:1343: full Hermitian SCM, ResNet18,
two regression tasks and a shared Siamese task with Euclidean margin loss.
The default available measured-data run is a SAME-DOMAIN RANGE-ONLY ABLATION,
not the paper's standard/perturbed simulation pretraining or transfer result.
"""
from __future__ import annotations

from collections.abc import Mapping
import math

import torch
from torch import nn
import torch.nn.functional as F

from .common import full_scm_channels, require_transfer_provenance, unpack_features, validate_shape_config


def spatial_pair_labels(range_s, range_p, depth_s, depth_p, *, range_neighborhood_km, depth_neighborhood_m):
    """Paper spatial-neighborhood AND rule; never invent absent source depths."""
    if depth_s is None or depth_p is None:
        raise ValueError("Full MTCL spatial pairs require real or simulation-generated source-depth labels.")
    values = [torch.as_tensor(v).reshape(-1) for v in (range_s, range_p, depth_s, depth_p)]
    if len({v.numel() for v in values}) != 1 or any(not bool(torch.isfinite(v).all()) for v in values):
        raise ValueError("Spatial pair labels must be finite and aligned.")
    return ((values[0] - values[1]).abs() <= range_neighborhood_km) & ((values[2] - values[3]).abs() <= depth_neighborhood_m)


def margin_contrastive_loss(embedding_s, embedding_p, positive, *, margin=1.0):
    """Equation (6): mean(y D² + (1-y) relu(margin-D)²) / 2."""
    if embedding_s.shape != embedding_p.shape or embedding_s.ndim != 2:
        raise ValueError("Siamese embeddings must have matching [B,D] shapes.")
    y = positive.to(device=embedding_s.device, dtype=embedding_s.dtype).reshape(-1)
    if y.numel() != embedding_s.shape[0] or not bool(((y == 0) | (y == 1)).all()):
        raise ValueError("Positive-pair labels must be binary and aligned with embeddings.")
    distance = torch.linalg.vector_norm(embedding_s - embedding_p, dim=-1)
    return 0.5 * (y * distance.square() + (1-y) * F.relu(margin-distance).square()).mean()


class _TaskHead(nn.Module):
    def __init__(self, channels, hidden, dropout):
        super().__init__()
        self.layers = nn.Sequential(
            nn.Conv2d(512, channels, 3, padding=1), nn.ReLU(),
            nn.Conv2d(channels, channels, 3, padding=1), nn.ReLU(),
            nn.AdaptiveAvgPool2d(1), nn.Flatten(),
            nn.Linear(channels, hidden), nn.ReLU(), nn.Dropout(dropout), nn.Linear(hidden, 1),
        )

    def forward(self, x):
        return self.layers(x)


class MtclPaperNet(nn.Module):
    DATASET_INPUT_NORM: bool = False
    INPUT_KIND = "scm"
    PAPER_STATUS = "paper_core_single_domain_range_ablation_not_domain_transfer"

    def __init__(self, config):
        super().__init__()
        self.elements = validate_shape_config(config)
        self.input_freq_bins = config.input_freq_bins
        if config.task_channels < 1 or config.hidden_features < 1 or not 0 <= config.dropout < 1:
            raise ValueError("Invalid MTCL task-head configuration.")
        for name in ("contrastive_margin", "contrastive_weight", "range_neighborhood_km", "depth_neighborhood_m"):
            if not math.isfinite(getattr(config, name)) or getattr(config, name) <= 0:
                raise ValueError(f"{name} must be finite and positive.")
        if config.stage != "single_domain_range_ablation":
            raise ValueError("Construct MTCL in explicit single-domain ablation mode; use prepare_stage for source training/transfer.")
        # Never download ImageNet parameters or silently pretend they are acoustic pretraining.
        from torchvision.models import resnet18
        resnet = resnet18(weights=None)
        resnet.conv1 = nn.Conv2d(2*self.input_freq_bins, 64, 7, stride=2, padding=3, bias=False)
        self.backbone = nn.Sequential(*list(resnet.children())[:-2])
        self.head_s = _TaskHead(config.task_channels, config.hidden_features, config.dropout)
        self.head_p = _TaskHead(config.task_channels, config.hidden_features, config.dropout)
        self.head_sps = _TaskHead(config.task_channels, config.hidden_features, config.dropout)
        self.margin, self.cl_weight = float(config.contrastive_margin), float(config.contrastive_weight)
        self.range_neighborhood_km = float(config.range_neighborhood_km)
        self.depth_neighborhood_m = float(config.depth_neighborhood_m)
        self.stage, self.transfer_provenance = "single_domain_range_ablation", None
        self.register_buffer("target_mean_km", torch.tensor(0.0))
        self.register_buffer("target_std_km", torch.tensor(1.0))

    def configure_training(self, train_labels, y_mean, y_std, train_indices=None):
        del train_labels, train_indices
        if not (math.isfinite(y_mean) and math.isfinite(y_std) and y_std > 0):
            raise ValueError("Invalid training-only target normalization.")
        self.target_mean_km.fill_(float(y_mean))
        self.target_std_km.fill_(float(y_std))

    def prepare_stage(self, stage, provenance=None):
        if stage not in {"single_domain_range_ablation", "simulation_pretrain", "finetune"}:
            raise ValueError("Unknown MTCL stage.")
        if stage == "finetune":
            self.transfer_provenance = require_transfer_provenance(provenance)
        elif stage == "simulation_pretrain":
            required = ("standard_dataset_sha256", "perturbed_dataset_sha256", "environment_perturbation_manifest")
            if not isinstance(provenance, Mapping) or any(not provenance.get(k) for k in required):
                raise ValueError("MTCL source pretraining requires distinct traceable standard/perturbed simulation datasets.")
            if provenance["standard_dataset_sha256"] == provenance["perturbed_dataset_sha256"]:
                raise ValueError("The same dataset cannot be passed as both simulated environments.")
            self.transfer_provenance = dict(provenance)
        else:
            self.transfer_provenance = None
        self.stage = stage
        for parameter in self.backbone.parameters():
            parameter.requires_grad_(stage != "finetune")
        if stage == "finetune":
            self.backbone.eval()

    def train(self, mode=True):
        super().train(mode)
        if self.stage == "finetune":
            self.backbone.eval()  # Freeze running normalization statistics as well as weights.
        return self

    def _encode(self, x):
        return self.backbone(full_scm_channels(x, self.elements, self.input_freq_bins))

    def forward_pair(self, standard, perturbed):
        """Explicit two-domain core; caller must supply genuine paired domains/labels."""
        if standard.shape != perturbed.shape:
            raise ValueError("MTCL domain pair batches must have identical shapes.")
        encoded = self._encode(torch.cat((standard, perturbed), dim=0))
        a, b = encoded.chunk(2, dim=0)
        pred_s, pred_p = self.head_s(a), self.head_p(b)
        return pred_s, {"prediction_s": pred_s, "prediction_p": pred_p, "embedding_s": self.head_sps(a), "embedding_p": self.head_sps(b)}

    def forward_with_aux(self, x):
        if isinstance(x, Mapping) and "standard" in x and "perturbed" in x:
            pred, aux = self.forward_pair(x["standard"], x["perturbed"])
            needed = ("range_perturbed_km", "depth_standard_m", "depth_perturbed_m")
            if any(k not in x for k in needed):
                raise ValueError("Full MTCL pairs require second-domain range and both source depths.")
            aux.update({k: x[k] for k in needed})
            aux["paired_domains"] = True
            return pred, aux
        if self.stage == "simulation_pretrain":
            raise ValueError("Simulation-pretrain mode refuses unpaired single-domain inputs.")
        encoded = self._encode(unpack_features(x))
        pred = self.head_s(encoded)
        return pred, {"prediction_s": pred, "prediction_p": self.head_p(encoded), "embedding": self.head_sps(encoded)}

    def forward(self, x):
        # Prediction needs no sample pairing and never requires measured source depth.
        encoded = self._encode(unpack_features(x))
        return self.head_s(encoded)

    def _km(self, prediction):
        return prediction * self.target_std_km + self.target_mean_km

    def compute_pair_loss(self, aux, range_s, range_p, depth_s, depth_p):
        positive = spatial_pair_labels(range_s, range_p, depth_s, depth_p, range_neighborhood_km=self.range_neighborhood_km, depth_neighborhood_m=self.depth_neighborhood_m)
        regression = F.mse_loss(self._km(aux["prediction_s"]), range_s.reshape(-1, 1)) + F.mse_loss(self._km(aux["prediction_p"]), range_p.reshape(-1, 1))
        return regression + self.cl_weight * margin_contrastive_loss(aux["embedding_s"], aux["embedding_p"], positive, margin=self.margin)

    def compute_loss(self, aux, y_norm, y_km):
        del y_norm
        if aux.get("paired_domains", False):
            return self.compute_pair_loss(aux, y_km, aux["range_perturbed_km"], aux["depth_standard_m"], aux["depth_perturbed_m"])
        first = F.mse_loss(self._km(aux["prediction_s"]), y_km)
        if self.stage == "finetune":
            return first
        if self.stage != "single_domain_range_ablation":
            raise ValueError("Full source-stage MTCL loss requires explicit paired domains.")
        # Declared ablation: both heads see the measured source side; only range
        # defines pair neighborhoods. This does NOT supply environment invariance.
        regression = first + F.mse_loss(self._km(aux["prediction_p"]), y_km)
        u = aux["embedding"]
        if not self.training or u.shape[0] < 2:
            return regression
        row, col = torch.triu_indices(u.shape[0], u.shape[0], offset=1, device=u.device)
        near = (y_km.reshape(-1)[row] - y_km.reshape(-1)[col]).abs() <= self.range_neighborhood_km
        positive, negative = torch.where(near)[0], torch.where(~near)[0]
        count = min(positive.numel(), negative.numel())
        if count == 0:
            return regression  # Do not fabricate self-pairs when a class is absent.
        chosen = torch.cat((positive[torch.randperm(positive.numel(), device=u.device)[:count]], negative[torch.randperm(negative.numel(), device=u.device)[:count]]))
        contrastive = margin_contrastive_loss(u[row[chosen]], u[col[chosen]], near[chosen], margin=self.margin)
        return regression + self.cl_weight * contrastive

    def get_extra_state(self):
        return {"version": 1, "stage": self.stage, "transfer_provenance": self.transfer_provenance}

    def set_extra_state(self, state):
        if not isinstance(state, dict) or state.get("version") != 1:
            raise ValueError("Unsupported MTCL training-state checkpoint.")
        self.prepare_stage(state["stage"], state["transfer_provenance"])
