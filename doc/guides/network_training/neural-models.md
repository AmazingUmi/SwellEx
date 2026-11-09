# 模型架构与回归契约

`base_pack` 包含三大模型族（默认 13 种架构，`RBD` 与 `SCM` 双路合计 26 个模型槽位）：统一神经网络运行时（`scripts/network_training/neural/`）在每条特征路线（`RBD` 无前缀，`SCM` 带 `scm_` 前缀）下注册 10 种可训练神经架构，接收 `[batch, 2, rows, frequency]` 的 `(real, imag)` 张量；独立核回归 `GRNN`（`scripts/network_training/grnn/`）与基于物理简正波的匹配场评估器 `Bartlett_MFP` / `LFDMFP`（`scripts/network_training/mfp/`）则保持在可训练模型注册表之外，通过 `catalog.py:FAMILY_BY_ARCHITECTURE` 统一编排：

| Shell `--network` | 基础注册名 | `DATASET_INPUT_NORM` 与核心结构 |
|---|---|---|
| `complex_CNN` | `complex_cnn_range` | `True`（默认开启单样本实/虚部 z-score，`correction=1`，标准差下限 `1e-6`）；4 个双核复数卷积块（通道 `c,2c,4c,4c`，步幅 `(1,2),(2,2),(2,2),(1,2)`，`c=16`，实/虚部独立 BatchNorm + `ComplexModReLU`），模长 `AdaptiveAvgPool2d((1, 1))`，接 `Linear -> ReLU -> Dropout(0.15) -> Linear`（约 `125.2k` 参数） |
| `complex_FreqResNet` | `complex_freq_resnet_range` | `False`（保留原始物理复数输入）；双流 `[E, F]` 坐标前端（`SCM` 将 `P = E*(E+1)//2` 解包为 `_complex_sqrt_compress` 多基线互谱 `{0,1,2,4,8}` 流与线性/幅值平方根 Toeplitz 空间滞后干涉谱 `0..E-1` 流；`RBD` 构建复声场 + 多基线互谱 `{1,2,4}` 流与 Toeplitz 滞后干涉流），经两个 4 阶段 `ComplexMultiScaleResBlock` 主干（步幅 `(1,1),(2,2),(2,2),(1,2)`，并行 `3x3 + 1x5` 分支与 `1x1` 残差捷径）、模长全局平均池化与标量 MLP 回归头（`SCM` `108.0k` / `RBD` `107.8k` 参数） |
| `complex_FreqResNet_LD` | `complex_freq_resnet_ld_range` | `False`；借鉴 Ge et al. (*JASA*, 2022, 151(6), 4140–4149) `[31]` 标签分布学习思想，复用双流多尺度复数残差编码器，输出端替换为共享 `GaussianLabelDistributionHead`（`neural/models/heads.py`：归一化区间 `[-2.2, +2.2]` 上均匀划分 $K = 64$ 个距离锚点，高斯软标签标准差 $\sigma_{\text{LD}} = 0.12$，通过 `forward_with_aux` / `auxiliary_loss` 施加 `KLDivLoss` 辅助损失并输出概率加权期望距离；`112.1k` / `111.9k` 参数） |
| `niu_Classifier` | `niu_classifier_range` | `False`（保留原始物理复数输入）；复数幅值平方根压缩 `complex_sqrt_compress` + 展平的 3 层前馈分类主干（`Linear -> LayerNorm -> GELU -> Dropout`，`c=16` 时宽度 `128 -> 128 -> 64`）+ `GaussianLabelDistributionHead`（$K = 64$，$\sigma_{\text{cls}} = 0.08$，$\lambda_{\text{KL}} = 0.15$；`SCM F=22` 为 `1.35M`、`SCM F=64` 为 `3.87M`、`RBD F=22` 为 `149.8k` 参数） |
| `aca_ResConformer` | `aca_res_conformer_range` | `False`；本项目可学习逐频点增益门控、相对能量/相位派生实值双流（不是原文能量AGC、Log-Mel与GCC-PHAT原生输入）（每流 `3` 个 `Conv2d` 残差块），沿空间维池化后输入 `2` 层轻量级频率轴 Conformer 块（`Macaron FFN + 4-head MHSA + depthwise Conv1d`）与注意力池化回归头（`156.4k`–`156.5k` 参数） |
| `mtcl_Net` | `mtcl_net_range` | `False`；双流复数残差编码器同时连接标量回归头与 2 层 $\ell_2$ 归一化超球面投影头（$\mathbb{S}^{63}$），通过无状态 `forward_with_aux` / `auxiliary_loss` 与 `neural/models/heads.py:mtcl_contrastive_loss` 联合优化主回归损失与批次内连续距离感知对比 KL 损失（温度 $\tau_r = 0.08\text{ km}$，$\tau_f = 0.15$，权重 $\lambda_{\text{cl}} = 0.25$；`116.4k` / `116.1k` 参数） |
| `complex_FreqResNet_LD_MTCL` | `complex_freq_resnet_ld_mtcl_range` | `False`；Phase R2+ 双约束消融锚点，将双流多尺度复数残差编码器（`ScmDualStreamStem` / `RbdDualStreamStem` + `make_compact_complex_stream`）同时连接至 `GaussianLabelDistributionHead`（$K = 64$，$\sigma_{\text{LD}} = 0.12$，$\lambda_{\text{LD}} = 0.15$，源自 Ge et al. `[31]`）与 2 层 $\ell_2$ 归一化超球面对比投影头（$\mathbb{S}^{63}$），通过 `neural/models/heads.py` 中共享的 `mtcl_contrastive_loss`（$\tau_r = 0.08\text{ km}$，$\tau_f = 0.15$，$B \ge 4$ 时 $\lambda_{\text{cl}} = 0.20$）联合正则化；参数量与频点数 $F$ 无关：`SCM` `120.4k`（`120,448`）/ `RBD` `120.2k`（`120,208`） |
| `complex_FreqConformer_LD` | `complex_freq_conformer_ld_range` | `False`；Phase R2+ 模态-干涉条纹双通路融合架构，将双流复数残差流拆分为保留 100% 频率分辨率 $F$ 的前段（阶段 1–2）与后段（阶段 3–4，`h_modal`：训练期跟踪跨通道选择性缓冲区 `running_contrast`，评估期执行保均值跨 CPA 对比度恢复），并联斜率去偏保频条纹通路（`h_striation`：逐样本通道/空间中心化对数幅值 + 步长 $\delta \in \{1, 2\}$ 软白化跨频共轭互谱 + 2 层无位置编码 `StriationConformerBlock`［含 `kernel=5` 深度可分离 `Conv1d`］+ 注意力/均值拼接池化，经零初始化门控 `striation_gate = tanh(alpha)` 融合并施加直接辅助条纹监督 $\lambda_{\text{str}} = 0.04$），输出端采用结合 `GaussianLabelDistributionHead`（$K = 64$）、`linear_head` 与 `mtcl_contrastive_loss` 的滞后相干自适应混合读出头；参数量与 $F$ 无关：`SCM` `174.6k`（`174,627`）/ `RBD` `174.4k`（`174,387`） |
| `ResNet18` / `ResNet50` | `resnet18_range` / `resnet50_range` | `True`（默认开启单样本实/虚部 z-score）；基于 `torchvision` ResNet（`weights=None`），首层替换为 `Conv2d(2,64,3,stride=(1,2),padding=1)` 且 `maxpool=Identity`，输出头为 `Dropout(0.15) -> Linear(in_features, 1)`（`11.17M` / `23.50M` 参数） |

- **复数算子与静态归一化契约**：复数卷积遵循 $(W_r + jW_i)(x_r + jx_i) = (W_r x_r - W_i x_i) + j(W_r x_i + W_i x_r)$。每个神经模型类显式声明 `DATASET_INPUT_NORM: bool`，由 `neural/model.py` 通过 `ast` 静态解析以决定数据集是否执行单样本归一化。
- **训练目标与无状态辅助损失**：旧默认模型的训练循环（`neural/training.py`、`neural/training_utils.py`）使用 AdamW、余弦退火学习率与梯度范数裁剪 `clip_grad_norm_(max_norm=5.0)` 最小化主回归 `SmoothL1Loss`；若模型实现了无状态钩子 `forward_with_aux(x) -> (pred_norm, aux)` 与 `auxiliary_loss(aux, y_norm, y_km)`（如基于 Ge et al. `[31]` 的 LD 家族 `complex_FreqResNet_LD`、`niu_Classifier`、`complex_FreqResNet_LD_MTCL`、`complex_FreqConformer_LD` 以及复用 `heads.py:mtcl_contrastive_loss` 的 `mtcl_Net`），训练器自动累加辅助损失。
- **非迭代模型族与退役归档**：`GRNN`（见 [GRNN 方法说明](grnn-method.md)）与基于 `.env` 简正波边值问题求解的物理匹配场 `Bartlett_MFP` / `LFDMFP`（`scripts/network_training/mfp/`）均无梯度优化参数，通过 `build`/`predict` 运行。已退役模型（`ELM`、`real_CNN`、多尺度/MoE 及联合特征包）归档于 [`archive/`](../../../archive/README.md)。

## 回归输出契约

所有可训练神经模型均输出归一化后的 `[batch, 1]` 距离预测值：

```text
y_norm = (y_range_km - train_mean_km) / train_std_km
pred_range_km = pred_norm * train_std_km + train_mean_km
```

总体均值 `train_mean_km` 与总体标准差 `train_std_km`（若 `< 1e-6` 或非有限则回退为 `1.0`）严格仅在进入优化器的训练集标签上拟合，并随检查点持久化保存。验证集与测试集评估指标（MAE、RMSE、MAPE）始终还原至物理距离空间（km）计算并报告。

## 显式启用的论文核心模块

默认 `NEURAL_MODELS` 的10架构/20神经槽位保留。新增注册放在 `PAPER_NEURAL_MODELS`：`NiuFNN` 双路2槽，另三者仅SCM共3槽；全部目录为17种架构/31槽，其中神经25槽（RBD11、SCM14）。这些模块不覆盖旧注册名或历史结果，所有新模块均禁用普通数据集逐样本z-score。

| `--network` / 基础注册名 | 输入、完整目标与适配边界 |
|---|---|
| `NiuFNN` / `niu_fnn_range` | 原始实虚展平、单隐藏层Sigmoid（单频128、多频1024）、dropout0.5、64个训练距离等宽类别；纯CE与argmax类别中心。类别支持只从实际训练子集拟合，验证/测试不扩展；RBD为输入适配。旧 `niu_Classifier` 保留为压缩输入/GELU/高斯LD混合变体。 |
| `ACA_Paper` / `aca_paper_range` | SCM载体的原生音频Log-Mel/GCC-PHAT双特征，论文能量AGC、双分支ResNet/Conformer与可学习2×2混合，物理km空间MSE；层宽、混合位置、FFT/Mel/lag/四阵元子阵均披露为适配，不声称原40.5M网络精确复现或已完成域适配。 |
| `LD_Paper` / `ld_paper_range` | 上三角SCM实虚序列，128通道1D卷积、FC2048、165类别；物理40m高斯soft CE、条件epoch标签更新、argmax读出。类别位置在训练距离范围均匀放置；当前从头训练消融，未完成LD-TL仿真预训练/迁移。 |
| `MTCL_Paper` / `mtcl_paper_range` | Hermitian重建完整SCM，标准ResNet18、双测距分支与Siamese margin目标。当前 `single_domain_range_ablation` 为同域双MSE与距离配对；没有双域仿真/声源深度时，不解释为跨环境/深度对齐或完整迁移。 |

新模型的 `compute_loss` 替换普通SmoothL1目标；`configure_training` 只接收有效训练标签/索引，LD跨epoch状态随检查点恢复。输入形状、阶段来源核验与具体适配参数见[论文核心模块契约](../../../scripts/network_training/neural/paper_models/README.md)，旁路存储见[HDF5指南](../data_processing/hdf5-datasets-and-splits.md#可选原生特征旁路)。

旧 `mtcl_Net` 及LD+CL/Conformer共用的是本项目连续距离核KL：目标核为 `exp(-abs(Δr)/τr)`，不是论文Siamese margin，也不是高斯核。历史 `mtcl_Net` 权重0.25、LD+CL为0.20，不能据其结果声称严格2×2同权重损失消融。旧LD固定归一化锚点及辅助回归目标也不等于新 `LD_Paper`；原文审计见[神经方法一致性审计](../../report/02-paper-fidelity-audit-neural.md)。

LFDMFP采用同步原始复声压、Song2024式(3)(5)(11)及独立开放GL8全水柱积分，每快拍/频对独立计算标量成本后等权平均，按距离argmin；不同于旧Hadamard跨频SCM匹配。缺声压旁路、旧Hadamard或压力梯形v1参考库直接拒绝。v2对固定模态场的预积分算子进行两次连续细化门禁，辅助深度步长不控制积分精度；见[积分审计](../../report/02-lfdmfp-quadrature-audit.md)。RBD/SCM只是声压载体，深度辅助读出不构成对真实环境因果的验证。
