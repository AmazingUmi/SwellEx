"""Ge et al. 1D-CNN / Gaussian labels / conditional epoch label updates.

Original table-I widths and argmax readout are retained by default. Uniform
train-range classes, valid convolutions and optimizer settings are disclosed
adaptations. From-scratch runs are not LD-TL transfer-learning reproductions.
"""
from __future__ import annotations

from collections.abc import Mapping
import math

import torch
from torch import nn
import torch.nn.functional as F

from .common import require_transfer_provenance, unpack_features, validate_shape_config


class LabelDistributionCNN(nn.Module):
    DATASET_INPUT_NORM: bool = False
    INPUT_KIND = "scm_with_sample_id"
    PAPER_STATUS = "paper_cnn_and_ld_core_from_scratch_ablation_until_provenance_validated"

    def __init__(self, config):
        super().__init__()
        validate_shape_config(config)
        if config.num_classes < 2 or config.base_channels < 1 or config.hidden_features < 1 or not 0 <= config.dropout < 1:
            raise ValueError("Invalid LD architecture configuration.")
        if not math.isfinite(config.sigma_km) or config.sigma_km <= 0 or not 0 <= config.smoothing_alpha <= 1 or config.relative_margin < 0:
            raise ValueError("Invalid LD physical label-distribution parameters.")
        self.input_pairs, self.input_freq_bins = config.input_pairs, config.input_freq_bins
        self.num_classes, self.sigma_km = config.num_classes, float(config.sigma_km)
        self.alpha, self.relative_margin = float(config.smoothing_alpha), float(config.relative_margin)
        length = ((2 * config.input_pairs - 4) // 2 - 2) // 2
        if length < 1:
            raise ValueError("SCM sequence is too short for the table-I valid convolutions/pooling.")
        self.encoder = nn.Sequential(
            nn.Conv1d(config.input_freq_bins, config.base_channels, 5), nn.ReLU(), nn.MaxPool1d(2),
            nn.Conv1d(config.base_channels, config.base_channels, 3), nn.ReLU(), nn.MaxPool1d(2),
        )
        self.classifier = nn.Sequential(nn.Flatten(), nn.Linear(config.base_channels * length, config.hidden_features), nn.ReLU(), nn.Dropout(config.dropout), nn.Linear(config.hidden_features, config.num_classes))
        self.register_buffer("range_grid_km", torch.linspace(0.0, 1.0, config.num_classes))
        self.register_buffer("target_mean_km", torch.tensor(0.0))
        self.register_buffer("target_std_km", torch.tensor(1.0))
        self.register_buffer("target_configured", torch.tensor(False))
        self._label_state = None
        self.stage = "from_scratch_ablation"
        self.transfer_provenance = None
        if config.stage != "from_scratch_ablation":
            raise ValueError("Construct LD in from_scratch_ablation; activate transfer only with prepare_stage and verified provenance.")

    def prepare_stage(self, stage, provenance=None):
        if stage not in {"from_scratch_ablation", "simulation_pretrain", "finetune"}:
            raise ValueError("Unknown LD stage.")
        if stage == "finetune":
            self.transfer_provenance = require_transfer_provenance(provenance)
        elif stage == "simulation_pretrain":
            if not isinstance(provenance, Mapping) or not provenance.get("source_dataset_sha256") or provenance.get("source_domain") != "simulation":
                raise ValueError("Simulation pretraining requires a traceable simulation dataset.")
            self.transfer_provenance = dict(provenance)
        else:
            self.transfer_provenance = None
        self.stage = stage

    def configure_training(self, train_labels, y_mean, y_std, train_indices=None):
        y = torch.as_tensor(train_labels, dtype=torch.float32).detach().cpu().reshape(-1)
        if y.numel() < 2 or not bool(torch.isfinite(y).all()) or float(y.min()) < 0 or not float(y.max()) > float(y.min()):
            raise ValueError("LD requires finite nonnegative training ranges with nonzero span.")
        if not (math.isfinite(y_mean) and math.isfinite(y_std) and y_std > 0):
            raise ValueError("Invalid training-only target normalization.")
        ids = torch.arange(y.numel(), dtype=torch.long) if train_indices is None else torch.as_tensor(train_indices, dtype=torch.long).detach().cpu().reshape(-1)
        if ids.numel() != y.numel() or torch.unique(ids).numel() != ids.numel() or bool((ids < 0).any()):
            raise ValueError("LD requires one unique nonnegative sample id per training label.")
        order = torch.argsort(ids)
        ids, y = ids[order], y[order]
        if self.stage == "finetune":
            if not bool(self.target_configured):
                raise ValueError("LD finetuning requires the pretrained physical class grid.")
            grid = self.range_grid_km.detach().cpu().clone()
            if float(y.min()) < float(grid.min()) or float(y.max()) > float(grid.max()):
                raise ValueError("Finetuning labels exceed the pretrained class grid; an explicit class-head adaptation is required.")
        else:
            grid = torch.linspace(float(y.min()), float(y.max()), self.num_classes)
        self.range_grid_km.copy_(grid.to(self.range_grid_km))
        self.target_mean_km.fill_(float(y_mean))
        self.target_std_km.fill_(float(y_std))
        self.target_configured.fill_(True)
        targets = self._gaussian(y[:, None], grid[None, :])
        self._label_state = {"ids": ids, "labels_km": y, "targets": targets, "pending_sum": torch.zeros_like(targets), "pending_count": torch.zeros(y.numel(), dtype=torch.long), "epochs_updated": 0}

    def _gaussian(self, y, grid):
        return torch.softmax(-0.5 * ((y - grid) / self.sigma_km).square(), dim=-1)

    def _positions(self, ids):
        state = self._label_state
        if state is None:
            raise ValueError("LD training label state is missing; configure training or restore checkpoint.")
        ids = ids.detach().cpu().long().reshape(-1)
        pos = torch.searchsorted(state["ids"], ids)
        valid = pos < state["ids"].numel()
        if not bool(valid.all()) or not bool((state["ids"][pos] == ids).all()):
            raise ValueError("LD training batch contains sample ids outside the training partition.")
        return pos

    def forward_with_aux(self, x):
        features = unpack_features(x)
        if features.ndim != 4 or tuple(features.shape[1:]) != (2, self.input_pairs, self.input_freq_bins):
            raise ValueError("LD input must be packed SCM [B,2,P,F].")
        if not bool(self.target_configured):
            raise ValueError("LD range grid must be initialized from training labels or restored from a checkpoint.")
        # [real packed triangle, imaginary packed triangle] sequence; frequency channels.
        sequence = features.permute(0, 3, 1, 2).reshape(features.shape[0], self.input_freq_bins, 2*self.input_pairs)
        logits = self.classifier(self.encoder(sequence))
        pred_km = self.range_grid_km[logits.argmax(dim=-1)].unsqueeze(1)
        pred = (pred_km - self.target_mean_km) / self.target_std_km
        aux = {"logits": logits}
        if isinstance(x, Mapping) and "sample_id" in x:
            aux["sample_id"] = x["sample_id"]
        return pred, aux

    def forward(self, x):
        return self.forward_with_aux(x)[0]

    def compute_loss(self, aux, y_norm, y_km):
        del y_norm
        logits = aux["logits"]
        if self.stage == "simulation_pretrain":
            classes = (y_km.reshape(-1, 1) - self.range_grid_km.reshape(1, -1)).abs().argmin(dim=-1)
            return F.cross_entropy(logits, classes)
        if self.training:
            if "sample_id" not in aux:
                raise ValueError("LD epoch-updated targets require stable training sample_id inputs.")
            pos = self._positions(aux["sample_id"])
            state = self._label_state
            expected = state["labels_km"][pos].to(y_km)
            if not torch.allclose(expected, y_km.reshape(-1), rtol=1e-5, atol=1e-6):
                raise ValueError("LD sample IDs do not match training labels.")
            target = state["targets"][pos].to(logits)
            state["pending_sum"].index_add_(0, pos, logits.detach().softmax(dim=-1).cpu())
            state["pending_count"].index_add_(0, pos, torch.ones_like(pos))
        else:
            # Validation labels never enter persistent training target state.
            target = self._gaussian(y_km.reshape(-1, 1).to(logits), self.range_grid_km.reshape(1, -1).to(logits))
        return -(target * F.log_softmax(logits, dim=-1)).sum(dim=-1).mean()

    def on_epoch_end(self):
        state = self._label_state
        if state is None or self.stage == "simulation_pretrain":
            return {"updated_targets": 0}
        seen = state["pending_count"] > 0
        predictions = state["pending_sum"] / state["pending_count"].clamp_min(1).unsqueeze(1)
        estimated = self.range_grid_km.detach().cpu()[predictions.argmax(dim=-1)]
        eligible = seen & ((estimated - state["labels_km"]).abs() <= self.relative_margin * state["labels_km"].abs())
        state["targets"][eligible] = self.alpha * state["targets"][eligible] + (1.0-self.alpha) * predictions[eligible]
        state["targets"] /= state["targets"].sum(dim=-1, keepdim=True).clamp_min(1e-12)
        state["pending_sum"].zero_()
        state["pending_count"].zero_()
        state["epochs_updated"] += 1
        return {"updated_targets": int(eligible.sum()), "seen_targets": int(seen.sum())}

    def get_extra_state(self):
        return {"version": 1, "stage": self.stage, "transfer_provenance": self.transfer_provenance, "label_state": self._label_state}

    def set_extra_state(self, state):
        if not isinstance(state, dict) or state.get("version") != 1:
            raise ValueError("Unsupported LD training-state checkpoint.")
        self.stage, self.transfer_provenance = state["stage"], state["transfer_provenance"]
        labels = state["label_state"]
        self._label_state = None if labels is None else {k: v.detach().cpu() if torch.is_tensor(v) else v for k, v in labels.items()}
