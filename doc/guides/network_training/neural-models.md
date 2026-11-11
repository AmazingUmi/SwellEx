# 模型架构与回归契约

`base_pack` 包含三大模型族（默认预设保持 13 种架构、`RBD` 与 `SCM` 双路合计 26 个模型槽位不变；连同显式启用的 `PAPER_NEURAL_MODELS` 5 架构 / 6 槽位、`TOPIC04_NEURAL_MODELS` 4 架构 / 8 槽位与 `TOPIC05_NEURAL_MODELS` 1 架构 / 2 槽位，全目录 `ARCHITECTURES` 共注册 23 种架构 / 42 个模型槽位，其中可训练神经网络 20 种架构 / 36 个槽位：`RBD` 16 个、`SCM` 20 个）：统一神经网络运行时（`scripts/network_training/neural/`）在每条特征路线（`RBD` 无前缀，`SCM` 带 `scm_` 前缀）下默认注册 10 种可训练神经架构，接收 `[batch, 2, rows, frequency]` 的 `(real, imag)` 张量；独立核回归 `GRNN`（`scripts/network_training/grnn/`）与基于物理简正波的匹配场评估器 `Bartlett_MFP` / `LFDMFP`（`scripts/network_training/mfp/`）则保持在可训练模型注册表之外，通过 `catalog.py:FAMILY_BY_ARCHITECTURE` 统一编排：

| Shell `--network` | 基础注册名 | `DATASET_INPUT_NORM` 与核心结构 |
|---|---|---|
| `complex_CNN` | `complex_cnn_range` | `True`（默认开启单样本实/虚部 z-score，`correction=1`，标准差下限 `1e-6`）；4 个双核复数卷积块（通道 `c,2c,4c,4c`，步幅 `(1,2),(2,2),(2,2),(1,2)`，`c=16`，实/虚部独立 BatchNorm + `ComplexModReLU`），模长 `AdaptiveAvgPool2d((1, 1))`，接 `Linear -> ReLU -> Dropout(0.15) -> Linear`（约 `125.2k` 参数） |
| `complex_FreqResNet` | `complex_freq_resnet_range` | `False`（保留原始物理复数输入）；双流 `[E, F]` 坐标前端（`SCM` 将 `P = E*(E+1)//2` 解包为 `_complex_sqrt_compress` 多基线互谱 `{0,1,2,4,8}` 流与线性/幅值平方根 Toeplitz 空间滞后干涉谱 `0..E-1` 流；`RBD` 构建复声场 + 多基线互谱 `{1,2,4}` 流与 Toeplitz 滞后干涉流），经两个 4 阶段 `ComplexMultiScaleResBlock` 主干（步幅 `(1,1),(2,2),(2,2),(1,2)`，并行 `3x3 + 1x5` 分支与 `1x1` 残差捷径）、模长全局平均池化与标量 MLP 回归头（`SCM` `108.0k` / `RBD` `107.8k` 参数） |
| `complex_FreqResNet_LD` | `complex_freq_resnet_ld_range` | `False`；借鉴 Ge et al. (*JASA*, 2022, 151(6), 4140–4149) `[31]` 标签分布学习思想，复用双流多尺度复数残差编码器，输出端替换为共享 `GaussianLabelDistributionHead`（`neural/models/heads.py`：归一化区间 `[-2.2, +2.2]` 上均匀划分 $K = 64$ 个距离锚点，高斯软标签标准差 $\sigma_{\text{LD}} = 0.12$，通过 `forward_with_aux` / `auxiliary_loss` 施加 `KLDivLoss` 辅助损失并输出概率加权期望距离；`112.1k` / `111.9k` 参数） |
| `niu_Classifier` | `niu_classifier_range` | `False`（保留原始物理复数输入）；复数幅值平方根压缩 `complex_sqrt_compress` + 展平的 3 层前馈分类主干（`Linear -> LayerNorm -> GELU -> Dropout`，`c=16` 时宽度 `128 -> 128 -> 64`）+ `GaussianLabelDistributionHead`（$K = 64$，$\sigma_{\text{cls}} = 0.08$，$\lambda_{\text{KL}} = 0.15$；`SCM F=22` 为 `1.35M`、`SCM F=64` 为 `3.87M`、`RBD F=22` 为 `149.8k` 参数） |
| `aca_ResConformer` | `aca_res_conformer_range` | `False`；本项目可学习逐频点增益门控、相对能量/相位派生实值双流（不是原文能量AGC、Log-Mel与GCC-PHAT原生输入）（每流 `3` 个 `Conv2d` 残差块），沿空间维池化后输入 `2` 层轻量级频率轴 Conformer 块（`Macaron FFN + 4-head MHSA + depthwise Conv1d`）与注意力池化回归头（`156.4k`–`156.5k` 参数） |
| `mtcl_Net` | `mtcl_net_range` | `False`；双流复数残差编码器同时连接标量回归头与 2 层 $\ell_2$ 归一化超球面投影头（$\mathbb{S}^{63}$），通过无状态 `forward_with_aux` / `auxiliary_loss` 与 `neural/models/heads.py:mtcl_contrastive_loss` 联合优化主回归损失与批次内连续距离感知对比 KL 损失（温度 $\tau_r = 0.08\text{ km}$，$\tau_f = 0.15$，权重 $\lambda_{\text{cl}} = 0.25$；`116.4k` / `116.1k` 参数） |
| `complex_FreqResNet_LD_MTCL` | `complex_freq_resnet_ld_mtcl_range` | `False`；Phase R2+ 双约束消融锚点，将双流多尺度复数残差编码器（`ScmDualStreamStem` / `RbdDualStreamStem` + `make_compact_complex_stream`）同时连接至 `GaussianLabelDistributionHead`（$K = 64$，$\sigma_{\text{LD}} = 0.12$，$\lambda_{\text{LD}} = 0.15$，源自 Ge et al. `[31]`）与 2 层 $\ell_2$ 归一化超球面对比投影头（$\mathbb{S}^{63}$），通过 `neural/models/heads.py` 中共享的 `mtcl_contrastive_loss`（$\tau_r = 0.08\text{ km}$，$\tau_f = 0.15$，$B \ge 4$ 时 $\lambda_{\text{cl}} = 0.20$）联合正则化；参数量与频点数 $F$ 无关：`SCM` `120.4k`（`120,448`）/ `RBD` `120.2k`（`120,208`） |
| `complex_FreqConformer_LD` | `complex_freq_conformer_ld_range` | `False`；Phase R2+ 模态-干涉条纹双通路融合架构，将双流复数残差流拆分为保留 100% 频率分辨率 $F$ 的前段（阶段 1–2）与后段（阶段 3–4，`h_modal`：训练期跟踪跨通道选择性缓冲区 `running_contrast`，评估期执行保均值跨 CPA 对比度恢复），并联斜率去偏保频条纹通路（`h_striation`：逐样本通道/空间中心化对数幅值 + 步长 $\delta \in \{1, 2\}$ 软白化跨频共轭互谱 + 2 层无位置编码 `StriationConformerBlock`［含 `kernel=5` 深度可分离 `Conv1d`］+ 注意力/均值拼接池化，经零初始化门控 `striation_gate = tanh(alpha)` 融合并施加直接辅助条纹监督 $\lambda_{\text{str}} = 0.04$），输出端采用结合 `GaussianLabelDistributionHead`（$K = 64$）、`linear_head` 与 `mtcl_contrastive_loss` 的滞后相干自适应混合读出头（默认 `SCM` 使用 `kl_weight = 0.08 + 0.07 * coh_mean`、`lambda_cl = 0.20`、`w_lin = 0.08 * (1 - 0.75 * coh_ind)`，`RBD` 使用 `kl_weight = 0.025`、`lambda_cl = 0.08`、`w_lin = 0.65 * (1 - 0.85 * coh_ind)`；支持 `use_{striation_branch,contrast_calibration,hybrid_readout}` 正交消融开关）；参数量与 $F$ 无关：`SCM` `174.6k`（`174,627`）/ `RBD` `174.4k`（`174,387`） |
| `ResNet18` / `ResNet50` | `resnet18_range` / `resnet50_range` | `True`（默认开启单样本实/虚部 z-score）；基于 `torchvision` ResNet（`weights=None`），首层替换为 `Conv2d(2,64,3,stride=(1,2),padding=1)` 且 `maxpool=Identity`，输出头为 `Dropout(0.15) -> Linear(in_features, 1)`（`11.17M` / `23.50M` 参数） |

- **复数算子与静态归一化契约**：复数卷积遵循 $(W_r + jW_i)(x_r + jx_i) = (W_r x_r - W_i x_i) + j(W_r x_i + W_i x_r)$。每个神经模型类显式声明 `DATASET_INPUT_NORM: bool`，由 `neural/model.py` 通过 `ast` 静态解析以决定数据集是否执行单样本归一化。
- **训练目标与无状态辅助损失**：旧默认模型的训练循环（`neural/training.py`、`neural/training_utils.py`）使用 AdamW、余弦退火学习率与梯度范数裁剪 `clip_grad_norm_(max_norm=5.0)` 最小化主回归 `SmoothL1Loss`；若模型实现了无状态钩子 `forward_with_aux(x) -> (pred_norm, aux)` 与 `auxiliary_loss(aux, y_norm, y_km)`（如基于 Ge et al. `[31]` 的 LD 家族 `complex_FreqResNet_LD`、`niu_Classifier`、`complex_FreqResNet_LD_MTCL`、`complex_FreqConformer_LD`、复用 `heads.py:mtcl_contrastive_loss` 的 `mtcl_Net`，以及专题 04 的 `audio_FilterMixNet`、`audio_SpecMAENet`），训练器自动累加辅助损失；若实现了 `compute_loss`（如论文核心模块、`audio_ProtoKernelNet` 与 `complex_ConformerProtoNet`），则由模型完整定义训练目标而不再叠加外部 `SmoothL1Loss`。
- **非迭代模型族与退役归档**：`GRNN`（见 [GRNN 方法说明](grnn-method.md)）与基于 `.env` 简正波边值问题求解的物理匹配场 `Bartlett_MFP` / `LFDMFP`（`scripts/network_training/mfp/`）均无梯度优化参数，通过 `build`/`predict` 运行。已退役模型（`ELM`、`real_CNN`、多尺度/MoE 及联合特征包）归档于 [`archive/`](../../../archive/README.md)。

## 回归输出契约

所有可训练神经模型均输出归一化后的 `[batch, 1]` 距离预测值：

```text
y_norm = (y_range_km - train_mean_km) / train_std_km
pred_range_km = pred_norm * train_std_km + train_mean_km
```

总体均值 `train_mean_km` 与总体标准差 `train_std_km`（若 `< 1e-6` 或非有限则回退为 `1.0`）严格仅在进入优化器的训练集标签上拟合，并随检查点持久化保存。验证集与测试集评估指标（MAE、RMSE、MAPE）始终还原至物理距离空间（km）计算并报告。

## 显式启用的论文核心模块

默认 `NEURAL_MODELS` 的 10 架构 / 20 神经槽位（配合 `GRNN` 与 `Bartlett_MFP` / `LFDMFP` 共 13 架构 / 26 槽位）保持不变。论文核心模块独立注册于 `PAPER_NEURAL_MODELS`：`NiuFNN` 双路 2 槽，`ACA_Paper`、`ACA_Author`、`LD_Paper`、`MTCL_Paper` 仅 `SCM` 共 4 槽（合计 5 架构 / 6 槽）；连同专题 04 的 `TOPIC04_NEURAL_MODELS`（4 架构双路 8 槽）与专题 05 的 `TOPIC05_NEURAL_MODELS`（`complex_ConformerProtoNet` 双路 2 槽），全目录 `ARCHITECTURES` 共注册 **23 种架构 / 42 个模型槽位**，其中可训练神经网络 **20 种架构 / 36 个模型槽位（`RBD` 16 个、`SCM` 20 个）**。这些模块不覆盖旧注册名或历史结果，所有显式启用模块均禁用普通数据集逐样本 z-score（`DATASET_INPUT_NORM = False`）。

| `--network` / 基础注册名 | 输入、完整目标与适配边界 |
|---|---|
| `NiuFNN` / `niu_fnn_range` | 原始实虚展平、单隐藏层Sigmoid（单频128、多频1024）、dropout0.5、64个训练距离等宽类别；纯CE与argmax类别中心。类别支持只从实际训练子集拟合，验证/测试不扩展；RBD为输入适配。旧 `niu_Classifier` 保留为压缩输入/GELU/高斯LD混合变体。 |
| `ACA_Paper` / `aca_paper_range` | SCM载体的原生音频Log-Mel/GCC-PHAT双特征，论文能量AGC、双分支ResNet/Conformer与可学习2×2混合，物理km空间MSE；层宽、混合位置、FFT/Mel/lag/四阵元子阵均披露为适配，不声称原40.5M网络精确复现或已完成域适配。 |
| `ACA_Author` / `aca_author_range` | 独立完整作者历史候选，40,502,545参数；原生21阵元/210对输入、联合AGC、原序列融合和Conformer0.3.2行为。必须请求 `/aca_author` 旁路，1 s/1500 Hz/单快拍/不去均值；不接受旧 `/aca` 或W9裁剪替代。模型/特征作者源码差分通过不等于定稿训练/迁移协议已复现。 |
| `LD_Paper` / `ld_paper_range` | 上三角SCM实虚序列，128通道1D卷积、FC2048、165类别；物理40m高斯soft CE、条件epoch标签更新、argmax读出。普通单阶段调用在训练距离范围放置类别，属于从头训练消融；独立 `paper-study` 已完成固定物理类别轴的仿真硬标签预训练→实测LD微调，结果及适配边界另报。 |
| `MTCL_Paper` / `mtcl_paper_range` | Hermitian重建完整SCM，标准ResNet18、双测距分支与Siamese margin目标。普通单阶段 `single_domain_range_ablation` 仅为同域双MSE与距离配对；独立 `paper-study` 已完成标准/扰动两环境物理仿真训练→实测S分支微调，使用明确披露的三个标量头重建方案。 |

新模型的 `compute_loss` 替换普通SmoothL1目标；`configure_training` 只接收有效训练标签/索引，LD跨epoch状态随检查点恢复。输入形状、阶段来源核验与具体适配参数见[论文核心模块契约](../../../scripts/network_training/neural/paper_models/README.md)，旁路存储见[HDF5指南](../data_processing/hdf5-datasets-and-splits.md#可选原生特征旁路)。

训练CLI支持显式 `--optimizer adam|adamw`、`--lr-schedule constant|cosine` 与 `--grad-clip-max-norm`，缺省维持AdamW/cosine/范数上限5。裁剪值0完全禁用裁剪。完整ACA工程预设采用Adam、lr1e-4、batch32、weight_decay=0、常数学习率和不裁剪；这是两轮工程验收，不是论文完整训练。优化器/调度/裁剪身份进入checkpoint及summary，续训不能静默切换；没有新字段的历史共享运行时checkpoint按已知AdamW/cosine/5识别。较早ACA两轮run仍采用5，保留其原始身份，不追溯改称无裁剪验证。

LD/MTCL另有[独立两阶段API](../../../scripts/network_training/neural/transfer/README.md)：读取真实仿真SCM库、显式标准/扰动配对，校验并加载源权重后创建目标新优化器；LD保留类别轴并重置目标训练标签，MTCL仅更新显式选择的S分支并冻结主干/BN、保留源头物理尺度。可选StepLR在每个阶段独立新建，学习率和调度状态写入历史/checkpoint；缺省不使用调度。公共 `paper-study` 按显式冻结计划运行LD、ACA与MTCL原生协议路线，并在全部拟合完成后打开物理隔离的留出文件。旧from-scratch/同域消融结果不改称迁移结果，完整证据与结果见[专题02第6节](../../report/02-academic-baselines-comparison-report.md#6-完整方法补齐独立运行与结果边界)。

Niu2019通过独立 `MAG/Niu2019` study读取单水听器连续宽带幅度谱，分别训练一个粗距离和四对细距离/深度一维ResNet50分类器，最终由预测粗类别路由。该路线不属于上述RBD/SCM回归矩阵，也不使用归一化标量回归输出契约；其仿真环境划分、原文分段归一化、完整九网结构及S5扫频适配见[宽带方法清单](../../report/02-academic-baselines-comparison-report.md#65-niu2019独立宽带路线的信号证据与冻结方案)。

旧 `mtcl_Net` 及LD+CL/Conformer共用的是本项目连续距离核KL：目标核为 `exp(-abs(Δr)/τr)`，不是论文Siamese margin，也不是高斯核。历史 `mtcl_Net` 默认权重为 `0.25`、LD+CL为 `0.20`；可通过显式配置 `--mtcl-lambda-cl 0.20` 补齐严格等权 `2×2` 损失消融。旧LD固定归一化锚点及辅助回归目标也不等于新 `LD_Paper`；原文审计见[神经方法一致性审计](../../report/02-academic-baselines-comparison-report.md#22-神经方法原文与共享组件逐项核对)。

LFDMFP采用同步原始复声压、Song2024式(3)(5)(11)及独立开放GL8全水柱积分，每快拍/频对独立计算标量成本后等权平均，按距离argmin；不同于旧Hadamard跨频SCM匹配。缺声压旁路、旧Hadamard或压力梯形v1参考库直接拒绝。v2对固定模态场的预积分算子进行两次连续细化门禁，辅助深度步长不控制积分精度；见[积分审计](../../report/02-academic-baselines-comparison-report.md#56-lfdmfp全水柱开放gl8算子与收敛证书)。RBD/SCM只是声压载体，深度辅助读出不构成对真实环境因果的验证。

## 显式启用的专题 04 小样本音频启发模块（TOPIC04_NEURAL_MODELS）

`catalog.py:TOPIC04_NEURAL_MODELS` 显式注册 4 种面向 `12.5%–50%` 稀疏训练体制的小样本音频启发神经架构，**全部同时支持 `RBD` 与 `SCM` 双路（共 8 个模型槽位）**。4 种模型均声明 `DATASET_INPUT_NORM = False`（始终禁用逐样本实/虚部 z-score 归一化，直接消费 `/X` 原始复数特征，无需额外 HDF5 旁路），且模型参数量均与输入频点数 $F$ 无关：

| Shell `--network` | `RBD` / `SCM` 注册名 | 参数量（`SCM` / `RBD`） | 核心结构、训练目标与正则机制 |
|---|---|---|---|
| `audio_FilterMixNet` | `audio_filter_mix_net_range` / `scm_audio_filter_mix_net_range` | `108.0k`（`108,033`）/ `107.8k`（`107,793`） | 保持 `complex_FreqResNet` 双流复残差推理主干与参数量不变；训练期引入无参数保相复数 FilterAugment（分段线性正增益包络 $g(f) > 0$，`prob=0.80`）、早期全频分辨率子频带对数幅值 Freq-MixStyle（`min(4, F)` 子频带，有界正缩放）以及通过 `forward_with_aux` / `auxiliary_loss` 施加的距离高斯核流形 C-Mixup（$\sigma_r = 0.18\text{ km}$，邻近门控 $\tau = 0.30\text{ km}$，权重 $\lambda_{\text{cmixup}} = 0.35$）。 |
| `audio_BCSubSpecNet` | `audio_bc_subspec_net_range` / `scm_audio_bc_subspec_net_range` | `94.0k`（`93,985`）/ `93.8k`（`93,825`） | 纯架构改进：结合无运行统计量的子频带组归一化 `ComplexSubSpectralNorm2d`（`torch.tensor_split(..., min(4, F'), dim=-1)`，兼容任意 $F \ge 1$ 含质数 `F=23`）与 2D 局部复卷积 + 1D 多膨胀率（`k=5, d=1` + `k=3, d=2`）频率条纹门控广播残差块 `BroadcastedComplexBlock`（步幅 `(1,1),(2,2),(2,1),(1,2)`），末端拼接空间均值后的全局频率均值与频率起伏标准差，由主回归 `SmoothL1Loss` 训练。 |
| `audio_SpecMAENet` | `audio_spec_mae_net_range` / `scm_audio_spec_mae_net_range` | 总计 `122.2k`（`122,237`）/ `122.0k`（`122,009`）；推理路径 `94.0k` / `93.8k` | 在 `audio_BCSubSpecNet` 洁净推理路径基础上，训练期通过 `forward_with_aux` / `auxiliary_loss` 对双流 `[E, F]` 同步施加约 `25%–30%` 频带+孔径块结构化掩码，替换为可学习 `depth_mask_token` / `lag_mask_token`，经共享早期复数编码器与轻量 2 层卷积解码器仅在掩码网格上重构逐样本 RMS 归一化的双流复波场（$\lambda_{\text{mae}} = 0.20$，零未标注样本泄漏）。 |
| `audio_ProtoKernelNet` | `audio_proto_kernel_net_range` / `scm_audio_proto_kernel_net_range` | 完整版 `73.7k`（`73,698`）/ `73.6k`（`73,634`）；`w/o LocalResidual` `65.1k`；`w/o BCBackbone` `120.8k` / `120.6k` | 融合保相 FilterAugment+MixStyle（`use_filter_mix`）、分式 `(3,1)+(1,3)` 2D+1D 广播子频带复数主干（`use_bc_backbone`，设为 `False` 时回退至 `make_compact_complex_stream`）、无尺度超参的 Rank-N-Contrast 连续序数流形损失（`use_rnc_loss`，$\tau_{\text{rnc}} = 0.20, \lambda_{\text{rnc}} = 0.15$）以及可微 Episodic Leave-One-Out Nadaraya-Watson 支持集原型核注意力 + 有界局部残差读出（`use_local_residual`，残差上界 `0.60`，核插值锚点辅助权重 `0.25`）。 |

- **`audio_ProtoKernelNet` 支持集原型持久化与完整目标契约**：通过 `configure_training` 仅登记实际训练子集 `ids` 与标签，前向传播携带 `sample_id` 执行训练期留一法（LOO）核注意力掩蔽；每轮训练结束在 `on_epoch_end()` 按指数移动平均（EMA，`0.30 * prev + 0.70 * avg`）同步单位超球面 $\mathbb{S}^{63}$ 上的支持集原型，并由 `get_extra_state` / `set_extra_state` 随检查点完整持久化（验证与测试阶段严格只读，零测试集泄漏）。该模型通过 `compute_loss` 定义完整训练目标（主回归 `SmoothL1` + 核锚点辅助项 + 可选 Rank-N-Contrast 项），不再额外叠加外部 `SmoothL1Loss`。
- **四组件正交消融开关**：`audio_ProtoKernelNet` 支持通过 CLI `--no-proto-{bc-backbone,filter-mix,rnc-loss,local-residual}` 或工作流 TOML `[training].proto_{bc_backbone,filter_mix,rnc_loss,local_residual}`（默认均为 `true`）独立开关四个核心模块；开关状态序列化写入检查点 `model_config` 并在续训与预测时强制核验。完整方法设计、消融矩阵与评测结论详见[专题04报告](../../report/04-audio-small-sample-methods-report.md)。

## 显式启用的专题 05 波导条纹-原型核融合模块（TOPIC05_NEURAL_MODELS）

`catalog.py:TOPIC05_NEURAL_MODELS` 显式注册波导条纹表征与全局支持集原型核回归融合架构 `complex_ConformerProtoNet`（基础注册名 `complex_conformer_proto_net_range`；`RBD` 无前缀为 `complex_conformer_proto_net_range`，`SCM` 带 `scm_` 前缀为 `scm_complex_conformer_proto_net_range`，支持双路共 2 个槽位，对应 `neural/models/complex_conformer_proto_net.py:ComplexConformerProtoNet` 与 `RbdComplexConformerProtoNetConfig` / `ScmComplexConformerProtoNetConfig`）：

| Shell `--network` | `RBD` / `SCM` 注册名 | 参数量（`SCM` / `RBD`） | 核心结构、对称契约与完整目标 |
|---|---|---|---|
| `complex_ConformerProtoNet` | `complex_conformer_proto_net_range` / `scm_complex_conformer_proto_net_range` | `Full`：`174,614` / `174,374`（与 `ComplexFreqConformerLD` 的 `174,627` / `174,387` 严格 1:1 等参数，偏差 `-13` 参数 / `-0.0074%`，且与频点数 $F$ 无关） | 除输入物理坐标前端 `_DualStreamStem`（`ScmDualStreamStem` vs. `RbdDualStreamStem`）外，`RBD` 与 `SCM` 双路前向、相干度门控与损失权重 **100% 对称**；共享训练期保相 FilterAugment + Freq-MixStyle、4 阶段 `ComplexBatchNorm2d` 多尺度复数残差流（`make_compact_complex_stream`）与 `Avg+Max` 双池化模长汇聚，并联 Stage-0 全频滞后干涉条纹 1 层 Macaron Conformer 分支（`conv_kernel=7`）与无 `LayerNorm` 相干度阻尼对比度校准，输出端结合相干度门控 4 尺度支持集核注意力（初始逆温度 `[4, 10, 20, 40]`）与一阶局部切向线性外推修正（`0.75 * tanh(<beta, z - z_ctx> / sqrt(d_model) + 0.15 * b0)`）。 |

- **原生数据契约与索引透传**：显式声明 `DATASET_INPUT_NORM = False`（禁用逐样本实/虚部 z-score 归一化，不修改 `/X` 且无需任何额外 HDF5 旁路），在 `neural/native_data.py:dataset_class_for_model` 中绑定 `IndexedRbdDataset` / `IndexedScmDataset`，仅向模型附加稳定全局整数 `sample_id`（`{"features": features, "sample_id": idx}`）以执行训练期留一法（LOO）核注意力屏蔽、样本-标签对齐核验与支持集原型同步。
- **完整训练目标与持久化契约**：通过 `compute_loss` 在物理距离空间（km，`beta=0.5`）完整定义训练目标 $\mathcal{L} = \operatorname{SmoothL1}(\hat{y}, y) + 0.20\,\operatorname{SmoothL1}(\hat{y}_{\text{NW}}, y) + 0.20\,\mathcal{L}_{\text{RnC/MemRnC}} + \lambda_{\text{aux}}\operatorname{SmoothL1}(\hat{y}_{\text{aux,NW}}, y)$（训练循环不再叠加外部 `SmoothL1Loss`）：其中启用 `use_striation_branch` 时连续原型条纹探针权重 $\lambda_{\text{aux}} = 0.04$（`aux_gamma = 16.0`），启用 `use_memory_rnc` 时结合训练步内已见槽位动量刷新（`0.50` EMA）与轮末确定性同步（`on_epoch_end()` `0.75 * prev + 0.25 * avg`）在当前批次与批外支持集记忆库上计算全局序数对比损失 $\mathcal{L}_{\text{MemRnC}}$（$\tau_{\text{rnc}} = 0.25$；关闭时回退至批内 $\mathcal{L}_{\text{RnC}}$）。`configure_training` 严格仅由实际训练子集标签与唯一 `train_indices` 初始化支持集缓冲，随 `state_dict` 与 `get_extra_state` / `set_extra_state`（`extra_state`）完整持久化恢复；验证与测试阶段严格只读冻结，实例上绝不留存任何 `_last*` 缓存张量。
- **四组件正交布尔开关与 `Bridge A` 退化对齐**：配置类提供 4 个默认全为 `True` 的正交布尔开关 `use_striation_branch`、`use_contrast_calibration`、`use_memory_rnc`、`use_multiscale_tangent`（对应 CLI `--no-cproto-{striation-branch,contrast-calibration,memory-rnc,multiscale-tangent}` 与工作流 `[training].cproto_*`，序列化写入检查点 `model_config` 并在续训/预测时强制核验）。当 4 个开关全部设为 `False` 时，模型退化对齐专题 04/05 诊断桥 `Bridge A`（紧凑复数残差主干 + 单尺度支持集核注意力有界局部残差 + 批内 `RnC`）；完整理论推导、四组件 LOO 消融、`2×2` 记忆析因与实测结论详见[专题05报告](../../report/05-waveguide-prototype-fusion-report.md)。
