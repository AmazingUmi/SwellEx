# Trainable Model Architecture

The shared neural runtime (`scripts/network_training/neural/`) registers eight trainable neural families per route (`RBD` unprefixed; `SCM` prefixed with `scm_`) taking `[batch, 2, rows, frequency]` `(real, imag)` tensors (`GRNN` and physics-based `Bartlett_MFP` / `LFDMFP` stay outside trainable registries):

| Shell `--network` | Base registry name | `DATASET_INPUT_NORM` & structure |
|---|---|---|
| `complex_CNN` | `complex_cnn_range` | `True` (optional per-sample real/imag z-score, `correction=1`, floor `1e-6`); 4 two-kernel complex conv blocks (`c,2c,4c,4c`, strides `(1,2),(2,2),(2,2),(1,2)`, `c=16`, separate real/imag BatchNorm + `ComplexModReLU`), magnitude `AdaptiveAvgPool2d((1, 1))`, `Linear -> ReLU -> Dropout(0.15) -> Linear` (`125.2k` params) |
| `complex_FreqResNet` | `complex_freq_resnet_range` | `False` (raw physical complex input); dual-stream `[E, F]` coordinate stems (`SCM` unpacks `P = E*(E+1)//2` into `_complex_sqrt_compress` multi-baseline cross-spectra `{0,1,2,4,8}` + linear/sqrt Toeplitz lag interferogram `0..E-1`; `RBD` builds wavefield + multi-baseline cross-spectra `{1,2,4}` + Toeplitz lag interferogram); two 4-stage `ComplexMultiScaleResBlock` backbones (`strides (1,1),(2,2),(2,2),(1,2)`, `3x3 + 1x5 + 1x1` shortcut), magnitude `AdaptiveAvgPool2d((1, 1))`, scalar MLP head (`108.0k` / `107.8k` params) |
| `complex_FreqResNet_LD` | `complex_freq_resnet_ld_range` | `False`; dual-stream multi-scale complex residual encoder paired with shared `GaussianLabelDistributionHead` (`heads.py`: $K = 64$ anchors on `[-2.2, +2.2]`, soft Gaussian target $\sigma_{\text{LD}} = 0.12$, `KLDivLoss` auxiliary objective + probability-weighted expected range readout; `112.1k` / `111.9k` params) |
| `niu_Classifier` | `niu_classifier_range` | `False` (raw physical complex input); `complex_sqrt_compress` + flattened 3-layer feedforward classifier (`Linear -> LayerNorm -> GELU -> Dropout`, widths `128 -> 128 -> 64` at `c=16`) + `GaussianLabelDistributionHead` ($K = 64$, $\sigma_{\text{cls}} = 0.08$, $\lambda_{\text{KL}} = 0.15$; `1.35M` on `SCM F=22`, `3.87M` on `SCM F=64`, `149.8k` on `RBD F=22`) |
| `aca_ResConformer` | `aca_res_conformer_range` | `False`; real-valued log-power stream with learnable per-frequency AGC + GCC-PHAT soft-whitened real phase stream (`3` `Conv2d` residual blocks per stream), spatially pooled into `2` lightweight frequency-axis Conformer blocks (`Macaron FFN + 4-head MHSA + depthwise Conv1d`) and attention pooling (`156.4k`–`156.5k` params) |
| `mtcl_Net` | `mtcl_net_range` | `False`; dual-stream complex residual encoder with scalar regression head + 2-layer $\ell_2$-normalized projection head ($\mathbb{S}^{63}$) trained jointly with stateless batch-wise continuous position-aware contrastive KL loss ($\tau_r = 0.08\text{ km}$, $\tau_f = 0.15$, $\lambda_{\text{cl}} = 0.25$; `116.4k` / `116.1k` params) |
| `ResNet18` / `ResNet50` | `resnet18_range` / `resnet50_range` | `True` (optional per-sample real/imag z-score); `torchvision` ResNet (`weights=None`) with `Conv2d(2,64,3,stride=(1,2),padding=1)`, `maxpool=Identity`, and `Dropout(0.15) -> Linear(in_features, 1)` (`11.17M` / `23.50M` params) |

Complex convolution applies `(Wr + jWi)*(xr + jxi) = (Wr*xr - Wi*xi) + j(Wr*xi + Wi*xr)`. Training (`neural/training.py`, `neural/training_utils.py`) optimizes `SmoothL1Loss` (plus `model.auxiliary_loss(aux, y_norm, y_km)` when `forward_with_aux` is implemented) via AdamW with cosine LR decay and gradient norm clipping `clip_grad_norm_(max_norm=5.0)`. Physics-based `Bartlett_MFP` and `LFDMFP` (`scripts/network_training/mfp/`) solve normal-mode `.env` boundary-value problems without trainable parameters. Retired models (`real_CNN`, scalable/MoE, joint-input) live under [`archive/`](../../../archive/README.md).

## Regression Output Contract

All trainable models output normalized `[batch, 1]` predictions:

```text
y_norm = (y_range_km - train_mean_km) / train_std_km
pred_range_km = pred_norm * train_std_km + train_mean_km
```

Population mean and SD (`train_std_km` floored to `1.0` if `< 1e-6` or nonfinite) are fitted strictly on optimizer-training labels and persisted in checkpoints. Evaluation metrics (MAE, RMSE) are always reported in km.
