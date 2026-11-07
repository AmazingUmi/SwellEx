# Trainable Model Architecture

The shared neural runtime (`scripts/network_training/neural/`) registers four trainable neural families per route (`RBD` unprefixed; `SCM` prefixed with `scm_`) taking `[batch, 2, rows, frequency]` `(real, imag)` tensors (`GRNN` stays outside trainable registries):

| Shell `--network` | Base registry name | Input normalization & structure |
|---|---|---|
| `complex_CNN` | `complex_cnn_range` | Historical control (`MODEL_DATASET_INPUT_NORM = True`: optional per-sample real/imag z-score, `correction=1`, floor `1e-6`); 4 two-kernel complex conv blocks (`c,2c,4c,4c`, strides `(1,2),(2,2),(2,2),(1,2)`, `c=16`, separate real/imag BatchNorm + `ComplexModReLU`), magnitude `AdaptiveAvgPool2d((1, 1))`, `Linear -> ReLU -> Dropout(0.15) -> Linear` |
| `complex_FreqResNet` | `complex_freq_resnet_range` | Raw physical complex input (`MODEL_DATASET_INPUT_NORM = False`); dual-stream `[E, F]` physical coordinate stems (`SCM` inverts `P = E*(E+1)//2` into `_complex_sqrt_compress` vertical multi-baseline cross-spectra `{0,1,2,4,8}` + linear/sqrt Toeplitz spatial-lag interferogram `lag = 0..E-1`; `RBD` builds wavefield + `_complex_sqrt_compress` cross-spectra `{1,2,4}` + linear/sqrt Toeplitz lag interferogram); two 4-stage `ComplexMultiScaleResBlock` backbones (`max(1, c//2),c,2c,2c`, strides `(1,1),(2,2),(2,2),(1,2)`, `3x3 + 1x5 + 1x1` shortcut + separate real/imag BatchNorm + `ComplexModReLU`), concatenated magnitude `AdaptiveAvgPool2d((1, 1))`, `Linear(4c, 4c) -> ReLU -> Dropout(0.15) -> Linear(4c, 1)` |
| `ResNet18` / `ResNet50` | `resnet18_range` / `resnet50_range` | Optional per-sample real/imag z-score; `torchvision` ResNet (`weights=None`) with `Conv2d(2,64,3,stride=(1,2),padding=1)`, `maxpool=Identity`, and `Dropout(0.15) -> Linear(in_features, 1)` |

Complex convolution applies `(Wr + jWi)*(xr + jxi) = (Wr*xr - Wi*xi) + j(Wr*xi + Wi*xr)`. Training (`neural/training.py`) optimizes `SmoothL1Loss` via AdamW with cosine LR decay and gradient norm clipping `clip_grad_norm_(max_norm=5.0)`. Retired models (`real_CNN`, scalable/MoE, joint-input) live under [`archive/`](../../../archive/README.md).

## Regression Output Contract

All trainable models output normalized `[batch, 1]` predictions:

```text
y_norm = (y_range_km - train_mean_km) / train_std_km
pred_range_km = pred_norm * train_std_km + train_mean_km
```

Population mean and SD (`train_std_km` floored to `1.0` if `< 1e-6` or nonfinite) are fitted strictly on optimizer-training labels and persisted in checkpoints. Evaluation metrics (MAE, RMSE) are always reported in km.
