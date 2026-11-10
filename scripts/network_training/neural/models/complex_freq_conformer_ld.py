"""Project dual-pathway complex residual Conformer (`complex_FreqConformer_LD`).

This project architecture combines several mechanisms; it is not a faithful
ACA-Net, MTCL-Net or LD-TL reproduction. Physical names describe design motivations,
not certified separation of normal modes or waveguide-invariant information:
1. Shared SCM/RBD indexing stems feed four complex residual stages. Stage 0 uses
   stride=(1,1); later stages use (2,2), (2,2), (1,2). Stage-0 features retain the
   input grid for a separate frequency-sequence branch.
2. The globally pooled magnitude path tracks running_contrast, the training mean
   of channel std/mean. Evaluation applies a bounded mean-preserving contrast
   calibration. Changes in this feature statistic do not establish a 1-degree
   array-tilt reversal, bow/stern effect or environmental cause.
3. The frequency branch uses centered/scaled log magnitudes, a moving-average
   detrended component, and cross-frequency conjugate products at offsets 1/2.
   Two position-encoding-free Conformer blocks and attention/mean pooling feed a
   zero-initialized residual gate. An auxiliary prediction supervises the branch
   independently of the initial gate; improved optimization remains testable.
4. A heuristic lag-coherence indicator mixes Gaussian expectation and linear
   readouts and scales some losses. Fixed single-Gaussian targets, within-batch
   exp(-abs(delta_range)/tau_r) KL regularization, and auxiliary regression are
   project objectives, not evidence of physical invariance or eliminated overfit.

Default `is_rbd` branch hyperparameters differ across feature routes:
- `SCM` (`is_rbd=False`): `kl_weight` is dynamically weighted in `auxiliary_loss` as
  `0.08 + 0.07 * coh_mean` (range `[0.08, 0.15]`), `lambda_cl = 0.20`, and linear
  readout mixing weight `w_lin = 0.08 * (1.0 - 0.75 * coh_ind)` (`2%–8%`).
- `RBD` (`is_rbd=True`): `kl_weight = 0.025`, `lambda_cl = 0.08`, and linear
  readout mixing weight `w_lin = 0.65 * (1.0 - 0.85 * coh_ind)` (up to `65%`
  scalar linear readout).

Three orthogonal ablation switches isolate coupled mechanisms while keeping
`(True, True, True)` bitwise identical to the historical default:
- `use_striation_branch`: enables/disables the Stage-0 frequency-sequence Conformer
  branch, gated fusion, and auxiliary `pred_striation` SmoothL1 loss.
- `use_contrast_calibration`: enables/disables training-time `running_contrast`
  EMA updates and evaluation-time contrast gain calibration (`h_modal = h_modal_raw`
  when `False`).
- `use_hybrid_readout`: enables/disables `linear_head` mixing and the `is_rbd`
  loss-weight asymmetry; when `False`, readout uses pure Gaussian LD expectation
  and both `RBD` and `SCM` share fixed `kl_weight = 0.15` and `lambda_cl = 0.20`.

Multiple structures, calibration and objectives vary together in historical defaults;
isolated causal claims require explicit single-factor ablations.
"""
from __future__ import annotations

import math

import torch
from torch import nn
import torch.nn.functional as F_nn

from .configs import RbdFreqConformerLdConfig, ScmFreqConformerLdConfig
from .heads import (
    GaussianLabelDistributionHead,
    RbdDualStreamStem,
    ScmDualStreamStem,
    complex_cat,
    make_compact_complex_stream,
    mtcl_contrastive_loss,
)


class StriationConformerBlock(nn.Module):
    """Position-encoding-free Macaron-FFN + MHSA + GroupNorm depthwise-separable Conv1d block."""

    def __init__(
        self,
        d_model: int,
        num_heads: int = 4,
        ffn_dim: int = 32,
        conv_kernel: int = 5,
        dropout: float = 0.15,
    ) -> None:
        super().__init__()
        if d_model < num_heads or d_model % num_heads != 0:
            raise ValueError(f"d_model={d_model} must be a positive multiple of num_heads={num_heads}.")
        if conv_kernel < 1 or conv_kernel % 2 == 0:
            raise ValueError(f"conv_kernel must be a positive odd integer, got {conv_kernel}.")

        self.ffn1_norm = nn.LayerNorm(d_model)
        self.ffn1 = nn.Sequential(
            nn.Linear(d_model, ffn_dim, bias=False),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(ffn_dim, d_model, bias=False),
            nn.Dropout(dropout),
        )

        self.mhsa_norm = nn.LayerNorm(d_model)
        self.mhsa = nn.MultiheadAttention(
            d_model,
            num_heads=num_heads,
            dropout=dropout,
            bias=False,
            batch_first=True,
        )
        self.attn_drop = nn.Dropout(dropout)

        self.conv_norm = nn.LayerNorm(d_model)
        self.conv_pw_in = nn.Conv1d(d_model, d_model, kernel_size=1, bias=False)
        self.conv_dw = nn.Conv1d(
            d_model,
            d_model,
            kernel_size=conv_kernel,
            padding=conv_kernel // 2,
            groups=d_model,
            bias=False,
        )
        self.conv_gn = nn.GroupNorm(num_heads, d_model)
        self.conv_act = nn.SiLU()
        self.conv_pw_out = nn.Conv1d(d_model, d_model, kernel_size=1, bias=False)
        self.conv_drop = nn.Dropout(dropout)

        self.ffn2_norm = nn.LayerNorm(d_model)
        self.ffn2 = nn.Sequential(
            nn.Linear(d_model, ffn_dim, bias=False),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(ffn_dim, d_model, bias=False),
            nn.Dropout(dropout),
        )
        self.final_norm = nn.LayerNorm(d_model)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x + 0.5 * self.ffn1(self.ffn1_norm(x))

        qkv = self.mhsa_norm(x)
        mhsa_out, _ = self.mhsa(qkv, qkv, qkv, need_weights=False)
        x = x + self.attn_drop(mhsa_out)

        conv_x = self.conv_norm(x).transpose(1, 2)
        conv_x = self.conv_pw_in(conv_x)
        conv_x = self.conv_act(self.conv_gn(self.conv_dw(conv_x)))
        conv_x = self.conv_drop(self.conv_pw_out(conv_x)).transpose(1, 2)
        x = x + conv_x

        x = x + 0.5 * self.ffn2(self.ffn2_norm(x))
        return self.final_norm(x)


class ComplexFreqConformerLD(nn.Module):
    """Project dual-path regressor with hybrid LD readout and distance KL (`[batch, 1]`)."""

    DATASET_INPUT_NORM: bool = False
    kl_weight: float = 0.15
    lambda_cl: float = 0.20
    tau_r: float = 0.08
    tau_f: float = 0.15
    gate_scale: float = 3.0
    max_gate: float = 0.25
    contrast_tau: float = 1.22
    contrast_alpha: float = 0.80
    contrast_max_gain: float = 1.80
    aux_striation_weight: float = 0.04
    token_dropout: float = 0.12
    num_heads: int = 4
    proj_dim: int = 64

    def __init__(self, config: RbdFreqConformerLdConfig | ScmFreqConformerLdConfig) -> None:
        super().__init__()
        c = config.base_channels
        if isinstance(c, bool) or not isinstance(c, int) or c < 1:
            raise ValueError(f"base_channels must be a positive integer, got {c!r}.")
        dropout = config.dropout
        if (
            isinstance(dropout, bool)
            or not isinstance(dropout, (int, float))
            or not math.isfinite(dropout)
            or not (0.0 <= float(dropout) < 1.0)
        ):
            raise ValueError(f"dropout must satisfy 0.0 <= dropout < 1.0, got {dropout!r}.")
        if hasattr(config, "input_freq_bins"):
            f_bins = config.input_freq_bins
            if isinstance(f_bins, bool) or not isinstance(f_bins, int) or f_bins < 1:
                raise ValueError(f"input_freq_bins must be a positive integer, got {f_bins!r}.")
        for flag_name in (
            "use_striation_branch",
            "use_contrast_calibration",
            "use_hybrid_readout",
        ):
            flag_val = getattr(config, flag_name, True)
            if type(flag_val) is not bool:
                raise ValueError(f"{flag_name} must be a bool, got {flag_val!r}.")
        self.use_striation_branch: bool = getattr(config, "use_striation_branch", True)
        self.use_contrast_calibration: bool = getattr(config, "use_contrast_calibration", True)
        self.use_hybrid_readout: bool = getattr(config, "use_hybrid_readout", True)

        if hasattr(config, "input_elements"):
            self.stem: RbdDualStreamStem | ScmDualStreamStem = RbdDualStreamStem(config.input_elements)
            self.is_rbd = True
        elif hasattr(config, "input_pairs"):
            self.stem = ScmDualStreamStem(config.input_pairs)
            self.is_rbd = False
        else:
            raise ValueError("ComplexFreqConformerLD config must declare input_elements or input_pairs.")

        dropout_val = float(dropout)
        if self.use_hybrid_readout:
            self.kl_weight = 0.025 if self.is_rbd else 0.15
            self.lambda_cl = 0.08 if self.is_rbd else 0.20
        else:
            self.kl_weight = 0.15
            self.lambda_cl = 0.20
        self.tau_r = 0.08
        self.tau_f = 0.15
        self.gate_scale = 3.0
        self.max_gate = 0.25
        self.contrast_tau = 1.22
        self.contrast_alpha = 0.80
        self.contrast_max_gain = 1.80
        self.aux_striation_weight = 0.04
        self.token_dropout = 0.12 if dropout_val > 0.0 else 0.0

        self.depth_backbone = make_compact_complex_stream(self.stem.depth_in_channels, c)
        self.lag_backbone = make_compact_complex_stream(self.stem.lag_in_channels, c)
        self.modal_pool = nn.AdaptiveAvgPool2d((1, 1))
        self.register_buffer("running_contrast", torch.tensor(0.45, dtype=torch.float32))

        c_early = 2 * max(1, c // 2)
        c4 = 4 * c
        d_model = max(4, ((3 * c + 3) // 4) * 4)
        ffn_dim = max(8, 2 * c)
        attn_hidden = max(4, c)

        if self.use_striation_branch:
            self.seq_proj: nn.Sequential | None = nn.Sequential(
                nn.Linear(7 * c_early, d_model, bias=False),
                nn.LayerNorm(d_model),
            )
            self.conformer: nn.Sequential | None = nn.Sequential(
                StriationConformerBlock(
                    d_model,
                    num_heads=self.num_heads,
                    ffn_dim=ffn_dim,
                    conv_kernel=5,
                    dropout=dropout_val,
                ),
                StriationConformerBlock(
                    d_model,
                    num_heads=self.num_heads,
                    ffn_dim=ffn_dim,
                    conv_kernel=5,
                    dropout=dropout_val,
                ),
            )
            self.attn_pool: nn.Sequential | None = nn.Sequential(
                nn.Linear(d_model, attn_hidden),
                nn.Tanh(),
                nn.Linear(attn_hidden, 1),
            )
            self.striation_out: nn.Sequential | None = nn.Sequential(
                nn.Linear(2 * d_model, c4, bias=False),
                nn.LayerNorm(c4),
                nn.GELU(),
                nn.Dropout(dropout_val),
            )
            self.striation_gate: nn.Parameter | None = nn.Parameter(torch.zeros(1))
        else:
            self.seq_proj = None
            self.conformer = None
            self.attn_pool = None
            self.striation_out = None
            self.striation_gate = None

        self.projector = nn.Sequential(
            nn.Linear(c4, c4),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout_val),
        )
        self.head = GaussianLabelDistributionHead(
            c4,
            num_anchors=64,
            anchor_min=-2.2,
            anchor_max=2.2,
            sigma=0.12,
        )
        self.linear_head: nn.Linear | None = nn.Linear(c4, 1) if self.use_hybrid_readout else None
        self.proj_head = nn.Sequential(
            nn.Linear(c4, c4),
            nn.GELU(),
            nn.Linear(c4, self.proj_dim),
        )

    @staticmethod
    def _broadband_coherence_indicator(x_lag: torch.Tensor) -> torch.Tensor:
        """Heuristic clamped `[0,1]` lag-coherence score, not a guaranteed dataset label."""
        b, _, e, f = x_lag.shape
        if f <= 1 or e <= 1:
            return x_lag.new_zeros((b, 1))
        lr = x_lag[:, 0, 1:, :]
        li = x_lag[:, 2, 1:, :]
        lp = lr.square().sum(dim=1) + li.square().sum(dim=1)
        coh_r = (lr[:, :, 1:] * lr[:, :, :-1] + li[:, :, 1:] * li[:, :, :-1]).sum(dim=1)
        coh_i = (li[:, :, 1:] * lr[:, :, :-1] - lr[:, :, 1:] * li[:, :, :-1]).sum(dim=1)
        adj_coh = torch.sqrt((coh_r.square() + coh_i.square()) / (lp[:, 1:] * lp[:, :-1] + 1.0e-8) + 1.0e-8)
        mean_coh = adj_coh.mean(dim=-1, keepdim=True)
        return torch.clamp((mean_coh - 0.34) / 0.10, min=0.0, max=1.0).detach()

    def _encode_striation(self, z_early: torch.Tensor) -> torch.Tensor:
        sr, si = z_early.chunk(2, dim=1)
        b, c_s, _, f = sr.shape

        log_mag = 0.5 * torch.log(sr.square() + si.square() + 1.0e-6)
        mu_ce = log_mag.mean(dim=(1, 2), keepdim=True)
        std_ce = torch.sqrt(log_mag.var(dim=(1, 2), correction=0, keepdim=True) + 1.0e-6)
        norm_ce = (log_mag - mu_ce) / std_ce
        mag_mean = norm_ce.mean(dim=2)
        mag_std = torch.sqrt(norm_ce.var(dim=2, correction=0) + 1.0e-8)
        mag_std = mag_std - mag_std.mean(dim=-1, keepdim=True)

        if f >= 7:
            smooth_trend = F_nn.avg_pool1d(
                F_nn.pad(mag_mean, (3, 3), mode="replicate"),
                kernel_size=7,
                stride=1,
            )
            mag_osc = mag_mean - smooth_trend
        else:
            mag_osc = mag_mean - mag_mean.mean(dim=-1, keepdim=True)

        power_e = sr.square().sum(dim=2) + si.square().sum(dim=2)
        diff_features: list[torch.Tensor] = []
        for delta in (1, 2):
            if f > delta:
                num_r = (sr[..., delta:] * sr[..., :-delta] + si[..., delta:] * si[..., :-delta]).sum(dim=2)
                num_i = (si[..., delta:] * sr[..., :-delta] - sr[..., delta:] * si[..., :-delta]).sum(dim=2)
                denom = torch.sqrt(power_e[..., delta:] * power_e[..., :-delta] + 1.0e-8)
                dr = F_nn.pad(num_r / denom, (0, delta), mode="replicate")
                di = F_nn.pad(num_i / denom, (0, delta), mode="replicate")
                dr = dr - dr.mean(dim=-1, keepdim=True)
                di = (di - di.mean(dim=-1, keepdim=True)).abs()
            else:
                dr = sr.new_zeros((b, c_s, f))
                di = sr.new_zeros((b, c_s, f))
            diff_features.extend([dr, di])

        spec_seq = torch.cat([mag_mean, mag_osc, mag_std, *diff_features], dim=1).transpose(1, 2)
        if self.training and self.token_dropout > 0.0 and f > 4:
            keep_prob = 1.0 - self.token_dropout
            mask = (
                torch.rand((b, f, 1), device=spec_seq.device, dtype=spec_seq.dtype) < keep_prob
            ).to(dtype=spec_seq.dtype)
            spec_seq = spec_seq * (mask / keep_prob)

        assert (
            self.seq_proj is not None
            and self.conformer is not None
            and self.attn_pool is not None
            and self.striation_out is not None
        )
        seq = self.conformer(self.seq_proj(spec_seq))
        weights = torch.softmax(self.attn_pool(seq), dim=1)
        pooled_seq = torch.cat([(weights * seq).sum(dim=1), seq.mean(dim=1)], dim=-1)
        return self.striation_out(pooled_seq)

    def _encode_pathways(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor | None, torch.Tensor]:
        x_depth, x_lag = self.stem(x)
        coh_ind = self._broadband_coherence_indicator(x_lag)

        z_d0 = self.depth_backbone[0](x_depth)
        z_l0 = self.lag_backbone[0](x_lag)

        z_d_late = self.depth_backbone[1:](z_d0)
        z_l_late = self.lag_backbone[1:](z_l0)
        z_late = complex_cat([z_d_late, z_l_late])
        zr_late, zi_late = z_late.chunk(2, dim=1)
        mag_late = torch.sqrt(zr_late.square() + zi_late.square() + 1.0e-8)
        h_modal_raw = self.modal_pool(mag_late).flatten(start_dim=1)

        if not self.use_contrast_calibration:
            h_modal = h_modal_raw
        elif self.training:
            with torch.no_grad():
                hm_tr = h_modal_raw.mean(dim=-1)
                hs_tr = h_modal_raw.std(dim=-1, correction=0)
                batch_r = (hs_tr / (hm_tr + 1.0e-6)).mean()
                self.running_contrast.lerp_(batch_r.to(dtype=self.running_contrast.dtype), 0.05)
            h_modal = h_modal_raw
        else:
            hm = h_modal_raw.mean(dim=-1, keepdim=True)
            hs = h_modal_raw.std(dim=-1, correction=0, keepdim=True) + 1.0e-6
            r_cur = hs / (hm + 1.0e-6)
            ratio = self.running_contrast.to(dtype=h_modal_raw.dtype) / r_cur
            gain = (1.0 + self.contrast_alpha * torch.relu(ratio - self.contrast_tau)).clamp(
                max=self.contrast_max_gain
            )
            h_modal = hm + gain * (h_modal_raw - hm)

        if not self.use_striation_branch:
            return h_modal, None, coh_ind

        z_early = complex_cat([z_d0, z_l0])
        h_striation = self._encode_striation(z_early)
        return h_modal, h_striation, coh_ind

    def _fuse(
        self,
        h_modal: torch.Tensor,
        h_striation: torch.Tensor | None,
        coh_ind: torch.Tensor,
    ) -> torch.Tensor:
        if not self.use_striation_branch or h_striation is None:
            return h_modal
        assert self.striation_gate is not None
        modal_std = torch.sqrt(h_modal.detach().var(dim=-1, correction=0, keepdim=True) + 1.0e-6)
        striation_centered = h_striation - h_striation.mean(dim=-1, keepdim=True)
        striation_unit = striation_centered * torch.rsqrt(
            striation_centered.square().mean(dim=-1, keepdim=True) + 1.0e-8
        )
        gate = self.max_gate * torch.tanh(self.gate_scale * self.striation_gate)
        eff_coh = 0.15 + 0.85 * coh_ind
        return h_modal + (gate * eff_coh) * modal_std * striation_unit

    def _readout(
        self,
        z_proj: torch.Tensor,
        coh_ind: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        pred_ld, logits = self.head.forward_with_logits(z_proj)
        if not self.use_hybrid_readout:
            return pred_ld, logits
        assert self.linear_head is not None
        pred_lin = self.linear_head(z_proj)
        if self.is_rbd:
            w_lin = 0.65 * (1.0 - 0.85 * coh_ind)
        else:
            w_lin = 0.08 * (1.0 - 0.75 * coh_ind)
        pred_norm = (1.0 - w_lin) * pred_ld + w_lin * pred_lin
        return pred_norm, logits

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h_modal, h_striation, coh_ind = self._encode_pathways(x)
        h_fused = self._fuse(h_modal, h_striation, coh_ind)
        pred_norm, _ = self._readout(self.projector(h_fused), coh_ind)
        return pred_norm

    def forward_with_aux(self, x: torch.Tensor) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        h_modal, h_striation, coh_ind = self._encode_pathways(x)
        h_fused = self._fuse(h_modal, h_striation, coh_ind)
        pred_norm, logits = self._readout(self.projector(h_fused), coh_ind)
        proj = F_nn.normalize(self.proj_head(h_fused), p=2.0, dim=-1, eps=1.0e-8)
        if not self.use_striation_branch or h_striation is None:
            return pred_norm, {
                "logits": logits,
                "proj": proj,
                "coh_ind": coh_ind,
            }

        modal_std = torch.sqrt(h_modal.detach().var(dim=-1, correction=0, keepdim=True) + 1.0e-6)
        striation_probe = h_modal.detach() + 0.25 * modal_std * h_striation
        pred_striation, _ = self._readout(self.projector(striation_probe), coh_ind)
        return pred_norm, {
            "logits": logits,
            "proj": proj,
            "pred_striation": pred_striation,
            "coh_ind": coh_ind,
        }

    def auxiliary_loss(
        self,
        aux: dict[str, torch.Tensor],
        y_norm: torch.Tensor,
        y_km: torch.Tensor,
    ) -> torch.Tensor:
        if not self.use_hybrid_readout or self.is_rbd:
            kl_eff = self.kl_weight
        else:
            coh_mean = float(aux["coh_ind"].mean().item()) if "coh_ind" in aux else 1.0
            kl_eff = 0.08 + 0.07 * coh_mean
        ld_loss = kl_eff * self.head.kl_loss(aux["logits"], y_norm)
        cl_loss = self.lambda_cl * mtcl_contrastive_loss(
            aux["proj"],
            y_km,
            tau_r=self.tau_r,
            tau_f=self.tau_f,
            training=self.training,
        )
        if not self.use_striation_branch:
            return ld_loss + cl_loss
        striation_loss = self.aux_striation_weight * F_nn.smooth_l1_loss(
            aux["pred_striation"],
            y_norm.reshape_as(aux["pred_striation"]),
            beta=0.5,
        )
        return ld_loss + cl_loss + striation_loss
