"""Hard-bin sigmoid FNN following Niu et al. (JASA, 2017).

SCM inputs already contain the normalized, averaged upper-triangle complex
entries. They are flattened without compression or dataset normalization. RBD
uses the same tensor interface only as an explicitly separate input migration;
it is not the paper's SCM method.

The number of classes and the train-only physical range support are adaptations
to this project's shared protocol. Equal-width bin edges span the training
label minimum/maximum, and their midpoints are the predicted physical ranges.
Validation/test labels outside that support map to the nearest edge class for
CE evaluation; they never change the grid or target statistics. Regression
metrics still compare the actual, unclipped labels against the argmax readout.
"""
from __future__ import annotations

import math

import torch
from torch import nn
from torch.nn import functional as F


def _positive_integer(value, name: str, *, minimum: int = 1) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < minimum:
        raise ValueError(f"{name} must be an integer >= {minimum}, got {value!r}.")
    return value


class NiuFNNRange(nn.Module):
    """Single-hidden sigmoid classifier with a normalized argmax range readout."""

    DATASET_INPUT_NORM: bool = False

    def __init__(self, config) -> None:
        super().__init__()
        has_elements = hasattr(config, "input_elements")
        has_pairs = hasattr(config, "input_pairs")
        if has_elements == has_pairs:
            raise ValueError("NiuFNNRange requires exactly one of input_elements or input_pairs.")
        row_name = "input_elements" if has_elements else "input_pairs"
        self.input_rows = _positive_integer(getattr(config, row_name), row_name)
        self.input_freq_bins = _positive_integer(config.input_freq_bins, "input_freq_bins")
        self.num_classes = _positive_integer(getattr(config, "num_classes", 64), "num_classes", minimum=2)
        hidden_size = getattr(config, "hidden_size", None)
        if hidden_size is None:
            hidden_size = 128 if self.input_freq_bins == 1 else 1024
        self.hidden_size = _positive_integer(hidden_size, "hidden_size")
        dropout = getattr(config, "dropout", 0.5)
        if isinstance(dropout, bool) or not isinstance(dropout, (int, float)) or not math.isfinite(dropout) or not 0 <= dropout < 1:
            raise ValueError("dropout must be finite and in [0,1).")

        self.backbone = nn.Sequential(
            nn.Linear(2 * self.input_rows * self.input_freq_bins, self.hidden_size),
            nn.Sigmoid(),
            nn.Dropout(float(dropout)),
        )
        self.classifier = nn.Linear(self.hidden_size, self.num_classes)
        # Fixed buffer shapes permit strict state_dict loading before any data
        # is opened by prediction or resume. No validation/test fitting is needed.
        self.register_buffer("range_edges_km", torch.full((self.num_classes + 1,), float("nan")))
        self.register_buffer("range_centers_km", torch.full((self.num_classes,), float("nan")))
        self.register_buffer("target_mean_km", torch.tensor(float("nan")))
        self.register_buffer("target_std_km", torch.tensor(float("nan")))
        self.register_buffer("grid_initialized", torch.tensor(False))
        self.register_buffer("train_sample_count", torch.tensor(0, dtype=torch.int64))

    @torch.no_grad()
    def configure_training(self, train_labels, y_mean: float, y_std: float, train_indices=None) -> None:
        """Initialize once from the actual fitting subset, never from holdouts.

        ``train_labels`` must already be restricted to the training indices;
        optional indices describe that subset and are not applied a second time.
        The workflow checkpoint separately records the exact fitting indices.
        """
        if not self.training:
            raise RuntimeError("The Niu FNN grid can only be initialized during training setup.")
        if bool(self.grid_initialized):
            raise RuntimeError("The Niu FNN training grid is already initialized; restore it from checkpoint.")
        labels = torch.as_tensor(train_labels, dtype=self.range_edges_km.dtype, device=self.range_edges_km.device)
        if labels.ndim not in (1, 2) or (labels.ndim == 2 and labels.shape[1] != 1):
            raise ValueError("train_labels must have shape [sample] or [sample,1].")
        labels = labels.reshape(-1)
        if labels.numel() == 0 or not bool(torch.isfinite(labels).all()):
            raise ValueError("The Niu FNN grid requires nonempty finite training labels.")
        if not math.isfinite(y_mean) or not math.isfinite(y_std) or y_std <= 0:
            raise ValueError("Target statistics must be finite with positive std.")
        if train_indices is not None:
            indices = torch.as_tensor(train_indices)
            if indices.ndim != 1 or indices.numel() != labels.numel() or indices.dtype == torch.bool or indices.is_floating_point() or indices.is_complex():
                raise ValueError("train_indices must contain one integer index per training label.")
            if bool((indices < 0).any()) or indices.unique().numel() != indices.numel():
                raise ValueError("train_indices must be unique nonnegative indices.")
        lo, hi = labels.min(), labels.max()
        if not bool(hi > lo):
            raise ValueError("The Niu FNN equal-width range grid requires nonconstant training labels.")
        edges = torch.linspace(lo.item(), hi.item(), self.num_classes + 1,
                               dtype=self.range_edges_km.dtype, device=self.range_edges_km.device)
        if not bool((edges[1:] > edges[:-1]).all()):
            raise ValueError("Training range span is too small for distinct floating-point bin edges.")
        self.range_edges_km.copy_(edges)
        self.range_centers_km.copy_((edges[:-1] + edges[1:]) * 0.5)
        self.target_mean_km.fill_(y_mean)
        self.target_std_km.fill_(y_std)
        self.train_sample_count.fill_(labels.numel())
        self.grid_initialized.fill_(True)

    def _require_grid(self) -> None:
        if not bool(self.grid_initialized):
            raise RuntimeError("Initialize Niu FNN with training labels or load a configured checkpoint first.")

    def target_classes(self, y_km: torch.Tensor) -> torch.Tensor:
        """Nearest physical bin, clamped to the trained support (ties go lower)."""
        self._require_grid()
        if y_km.ndim not in (1, 2) or (y_km.ndim == 2 and y_km.shape[1] != 1):
            raise ValueError("Range labels must have shape [batch] or [batch,1].")
        labels = y_km.reshape(-1)
        if not bool(torch.isfinite(labels).all()):
            raise ValueError("Range labels must be finite.")
        return (labels[:, None] - self.range_centers_km[None, :]).abs().argmin(dim=1)

    def forward_with_aux(self, x: torch.Tensor) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        self._require_grid()
        if x.ndim != 4 or tuple(x.shape[1:]) != (2, self.input_rows, self.input_freq_bins):
            raise ValueError("Niu FNN input must have shape [batch,2,rows,frequency].")
        logits = self.classifier(self.backbone(x.flatten(start_dim=1)))
        # Argmax(logits) equals argmax(softmax(logits)); CE below includes the
        # numerically stable log-softmax. No expectation/regression head is used.
        pred_km = self.range_centers_km[logits.argmax(dim=1)].unsqueeze(1)
        pred_norm = (pred_km - self.target_mean_km) / self.target_std_km
        return pred_norm, {"logits": logits}

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.forward_with_aux(x)[0]

    def compute_loss(self, aux: dict[str, torch.Tensor], y_norm: torch.Tensor,
                     y_km: torch.Tensor) -> torch.Tensor:
        """Return the complete hard-label CE objective, with no regression term."""
        del y_norm
        targets = self.target_classes(y_km)
        logits = aux["logits"]
        if logits.ndim != 2 or logits.shape != (targets.numel(), self.num_classes):
            raise ValueError("Niu FNN logits must have shape [batch,num_classes].")
        return F.cross_entropy(logits, targets)
