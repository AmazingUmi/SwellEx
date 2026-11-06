# SwellEx-96 声源测距下一阶段技术演进路线图

> [!NOTE]
> **数据与仿真资产边界**：本地 `Origindata/` 已具备完整 `Event S5` 21 元 VLA 原始波形、实测声速剖面及 [`simulation/kraken/`](../../simulation/kraken/) 环境模板；`RangeEventS59` 目前仅有 GPS 距离真值文本而无 S59 原始声学波形 `.mat` 文件，故本路线聚焦 S5 正反双向跨 CPA 严苛评测与 KRAKEN 多水深仿真预训练迁移（后续若补充 S59 波形可直接接入）。

---

## 一、实测瓶颈分解与文献坐标对齐

### 1.1 跨航段测距误差的正交分解

前序 [92 组多快拍 `SCM` 独立实验](scm-multisnapshot-report.md)将跨 CPA 测试误差分解为 $\text{RMSE}^2 = \text{Debiased RMSE}^2 + \text{Bias}^2$，并通过对比 [`GrnnRegressor`](../../scripts/network_training/grnn/model.py#L21-L143) 与 [`ComplexRangeCNN`](../../scripts/network_training/neural/models/complex_cnn.py#L75-L100) 锁定两个正交改进维度：

1. **去偏表征维度（压降 `Debiased RMSE`）**：宽带 `mel-64` 下 `GRNN` 在 `before -> after` 取得 `82.5 m MAE / 71.7 m Debiased RMSE`（`W15`）及 `82.8 m MAE / 65.2 m Debiased RMSE`（`W9`，`W5` 去偏 `RMSE` 达 `57.2 m`），尽管部分受益于记忆全部 `800` 个连续参考窗（神经网络在 `val_gap_s = 15 s` 下为 `500` 个训练窗），仍清晰暴露出 [`ComplexRangeCNN`](../../scripts/network_training/neural/models/complex_cnn.py#L81-L100)（`W15: 100.6 m MAE / 88.4 m Debiased RMSE`）的结构损失：`231` 个列优先上三角阵元对直接做二维 `3×3` 卷积造成跨列孔径跳变并混算对角自功率与互谱相位，且 [`nn.AdaptiveAvgPool2d((1, 1))`](../../scripts/network_training/neural/models/complex_cnn.py#L87) 将全部孔径与 `64` 个频点坍缩为单一标量点并丢弃末端复相位。
2. **环境泛化维度（压降跨航段有符号 `Bias`）**：[`training.py`](../../scripts/network_training/neural/training.py#L199) 仅优化标量 `SmoothL1Loss`，在单侧单一地形-距离耦合轨迹上训练时，难以抵御跨 CPA 非对称三维陆架水深斜坡与微阵倾引起的系统偏移（`before -> after` 为 `-80 ~ -108 m`，`after -> before` 翻转为 `+70 ~ +111 m`）。

### 1.2 核心参考文献方法与代码根因映射

对照 [参考文献汇编](../papers_reference/README.md) 梳理的 35 篇代表作（`[1]`–`[35]`），将当前代码根因与文献高收益算子映射如下（工程落地细节见第二节对应阶段）：

**表 1：当前仓库测距瓶颈与代表性文献方法映射表**

| 待攻克瓶颈 | 当前代码根因 | 对应文献方法与实证收益（引自 [papers_reference](../papers_reference/README.md)） | 落地阶段 |
|---|---|---|---|
| **`SCM` 拓扑跳变与能量/相位混叠** | `231` 维列优先向量直接做 `3×3` 卷积，`(20,20)` 自功率与 `(1,21)` 全孔径互谱相邻混算 | **ACA-Net `[25]`**（Vo et al., 2025：对数能量与 GCC-PHAT 相位双流解耦 + 可学习 AGC，同域 `45.2 m` / 跨 CPA 零样本 `78 m` MAE） | `Phase R1` |
| **末端 `(1,1)` 池化抹平干涉条纹斜率** | [`complex_cnn.py#L87`](../../scripts/network_training/neural/models/complex_cnn.py#L87) `AdaptiveAvgPool2d((1, 1))` 擦除频点位置与孔径尺度 | **ADCRN `[27]`**（Yang et al., *JASA* 2025：深度复残差较实值网络提升 `12%`）、**Yao et al. `[33]`**（SCM ResNet-UNet）、**Yan et al. `[34]`**（频域 Transformer） | `Phase R1` |
| **高频绝对相位对水深失配敏感** | 网络直接拟合单侧水深下的高频互谱绝对相位 | **LFDMFP `[21]`**（Song et al., 2024：线性差频声场 $R(f+\Delta f)R^*(f)$ 降频抗失配，实测相对误差 `1.9%–2.2%`） | `Phase R1` |
| **标量回归易过拟合单侧环境偏置** | [`training.py#L199`](../../scripts/network_training/neural/training.py#L199) 仅优化标量 `SmoothL1Loss` | **Niu et al. `[2]`**（分类优于标量回归）、**LD-TL `[31]`**（Ge et al., *JASA* 2022：高斯软标签微调 `RMSE 36 m`）、**MTCL-Net `[35]`**（位置对比学习） | `Phase R2` |
| **跨 CPA 陆架水深斜坡与几何失配** | 单侧实测数据仅含单一水深-距离轨迹耦合 | **波导不变量 `[8, 11, 18]`**（$\Delta r / r \approx \beta \Delta f / f - \gamma \Delta D / D$）+ **多环境 KRAKEN 预训练 `[7, 24, 30, 31]`** | `Phase R2–R3` |

---

## 二、四阶段递进技术演进方案

整体路线遵循单变量受控原则，严格遵守 [AGENTS.md](../../AGENTS.md) 三层导入隔离契约，在 `haiqin` 上统一以 **3 种子 `{2026, 2027, 2028}` + 正反双向跨 CPA + `periodic_blocked`（恒定 `val_gap_s = 15.0 s`）** 作为验收标尺。

```mermaid
flowchart LR
    R0["Phase R0\n全特征公平基线拉齐"] --> R1["Phase R1\n物理结构化复残差网络"] --> R2["Phase R2\n软标签对比与波导不变量增广"] --> R3["Phase R3\nKRAKEN 多水深预训练迁移"]
```

### 2.1 Phase R0：全特征公平基线拉齐与恒定隔离带校准

历史单种子 `RBD + complex_CNN`（`72.6 m MAE / 98.7 m RMSE`，见 [project-progress.md](../project-progress.md)）基于旧版 `boxcar + full_record + normalize_input=true + random` 设定，且前序 92 组 `SCM` 扫描采用 `val_gap_s = T_eff` 使训练窗数在 `640 -> 500` 间变化。在修改模型前，先以完全一致的样本量与预处理拉齐 `RBD` 与 `SCM` 基准（24 组独立运行）：

1. **预设与样本量统一**：锁定 `BestPrep`（`fft_window = "hann"`、`signal_centering = "per_window"`、`normalize_input = false`），并跨所有尺度统一固定 `val_split_mode = "periodic_blocked"`、`val_fraction = 0.2`、**`val_gap_s = 15.0`**（使 `S1` 与 `W9/W15` 恒定对齐 `500` 训练窗 / `160` 验证窗）。
2. **补齐 `RBD` 正反双向对照**：在窄带 `deep+shallow S1 (1s)` 与宽带 `mel-64 S1 (1s) / W9 (9s)` 上完成 `train_before` 与 `train_after` 的 `RBD` / `SCM` 3 种子 `complex_CNN` 及 `GRNN` 锚点评测。
3. **阶段准出判据**：建立无样本量混杂的 `RBD` 与 `SCM` 双向基线坐标，要求后续新结构在两路输入上同步获益。

### 2.2 Phase R1：物理结构化复数网络升级

目标是在零跨侧先验下，将宽带 `mel-64 (W9)` 的 `before -> after` 神经网络误差由 `132.4 m RMSE / 101.9 m MAE` 推进至 `< 100 m RMSE / < 82 m MAE`，并将 `after -> before` 压入 `< 100 m RMSE`。遵循 [extension-guide.md](../guides/network_training/extension-guide.md) 在 `scripts/network_training/neural/models/` 下增量注册新模型（保持 HDF5 契约与 `[batch, 1]` 归一化输出不变）：

1. **`SCM` 内部无损拓扑重排与能量-相位双流解耦（借鉴 `ACA-Net [25]`）**：
   - 输入为 `SCM`（`input_pairs = 231`）时，在 `forward()` 首层用静态索引张量将 `[B, 2, 231, F]` 无损重排为对角自功率谱流 $\log(\hat{R}_{ii}(f) + \epsilon) \in \mathbb{R}^{B \times 1 \times 21 \times F}$（接可学习逐频带 AGC）与幅度去偏的 **`21 × 21` 空间复相干矩阵** $\tilde{C}_{ij}(f) = \hat{R}_{ij}(f) / \sqrt{\hat{R}_{ii}(f)\hat{R}_{jj}(f) + \epsilon}$，消除列优先展平的跨孔径跳变；输入为 `RBD`（`input_elements = 21`）时直接对齐 `[B, 2, 21, F]` 深度-频率复波束流。
2. **保相深度复数残差主干与频率轴保留（借鉴 `ADCRN [27]` 与 `[33]`）**：
   - 用带恒等跳跃的 `ComplexResBlock` 替换无残差 `ComplexConvBlock`；仅沿空间维下采样，**移除频率维 `(1, 1)` 全局平均池化**（`mel-64` 保留 `16` 或 `32` 个有序频点节点，窄带 `22` 频点全保留）。
3. **跨频差频共轭与 1D 频域自注意力头（借鉴 `LFDMFP [21]` 与 `[34]`）**：
   - 在保留频率轴的复特征 $Z(f) \in \mathbb{C}^{B \times C \times F'}$ 上并联多步长复共轭差频分支 $D_{\delta}(f) = Z(f + \delta) \odot Z^*(f)$（$\delta \in \{1, 2, 4\}$），叠加频率位置编码与轻量 1D 自注意力池化输出 `[batch, 1]`。
4. **分步消融**：按 `基线 complex_CNN` -> `+ 移除(1,1)池化保留频轴` -> `+ SCM 21×21 能量/复相干重排` -> `+ 差频共轭与频域注意力` 逐步验证 3 种子正反双向净增益。

### 2.3 Phase R2：软标签对比正则与波导不变量频谱伸缩

目标是在不接触测试侧数据的前提下削减跨 CPA `±70–110 m` 系统偏差 `Bias`，冲击双向 **`MAE < 75 m / RMSE < 95 m`**：

1. **高斯软标签分布期望回归（对标 `LD-TL [31]` 与 `[2]`）**：回归头在归一化距离轴输出 $K = 64$ 个锚点 $\{a_k\}$ 的概率 $p_k = \operatorname{softmax}(z_k)$ 并返回期望 $\hat{y} = \sum_k p_k a_k$（输出仍为 `[batch, 1]`），联合优化期望 `SmoothL1Loss` 与高斯软标签 $\mathcal{N}(y, \sigma_{\text{LD}}^2)$ 的 `KLDivLoss`。
2. **批内连续距离对比正则（对标 `MTCL-Net [35]`）**：约束倒数第二层特征余弦距离与真实物理距离差 $|r_i - r_j|$ 单调一致，抑制浅海干涉周期性旁瓣跳变。
3. **基于稠密频谱的波导不变量频率伸缩增广（对标 `[8, 18]`）**：当前 `mel-64` 存储的是间隔 `8–17 Hz` 的离散 `1 Hz` DFT 切片（在 `700 Hz` 以下梅尔刻度近似线性，直接对稀疏切片插值会混叠非相邻复相位）；因此需在 `data_processing` 生成阶段对完整 `1 Hz` 稠密 FFT 谱实施比例重采样 $f' = (1 + \eta) f$（$\eta \in [-0.05, +0.05]$）后再抽取目标频点（或新增真梅尔三角滤波器组积分能量特征），在物理层面模拟 $\Delta D / D \approx \pm 7\%$ 的水深斜坡摄动。
4. **双时间孔径自适应门控（对标 `[26]`）**：融合短窗 `S1`（高速远场抗运动模糊）与长窗 `W9`（宽带协方差收敛）的互补优势。

### 2.4 Phase R3：多水深物理声场预训练与迁移

面向单航段无法在信息论上彻底解耦 $(r, D)$ 耦合的边界（对标 `[7, 24, 30, 31, 32]`）：

1. **多水深合成 HDF5 预训练库**：基于 [`simulation/kraken/input_kraken.env`](../../simulation/kraken/input_kraken.env) 与实测声速剖面，在 `haiqin` 上扫描水深 $D \in [175, 225]\text{ m}$、声源深度 $z_s \in [9, 60]\text{ m}$、沉积层声速摄动 $\pm 30\text{ m/s}$ 及阵列微倾角 $\pm 1.5^\circ$，导出符合 [`input_contract.py`](../../scripts/data_processing/input_contract.py) 契约的合成 `SCM` / `RBD` HDF5。
2. **两级迁移验证**：分别评测“多水深仿真预训练 -> S5 单侧微调 -> 跨侧盲测”对跨 CPA 斜坡偏置的消除能力，以及对标 `Ocean PINN [32]` / `JSEA-c [26]` 的零实测标签跨环境泛化下界。

---

## 三、实验纪律与防退化护栏

1. **严格隔离带验证选模**：所有超参数与早停检查点仅允许由 `periodic_blocked`（恒定 `val_gap_s = 15.0 s`）产生；`full_interleaved` 仅作文献内插对照，严禁用于选模。
2. **正反双向与多种子硬性验收**：任何新模型或新正则必须在 `{2026, 2027, 2028}` 3 种子均值上同时报告 `before -> after` 与 `after -> before` 的 `RMSE`、`Debiased RMSE`、`Bias`、`MAE` 及 `Near / Mid / Far` 三区指标。
3. **三层隔离与基线零破坏**：每组实验独立 TOML 配置、独立落盘 `output/data/<run_id>/`；保持 `complex_CNN`、`ResNet18`、`ResNet50` 与 `GRNN` 现有实现不变，新模型通过 [`catalog.py`](../../scripts/network_training/catalog.py) 与 [`neural/model.py`](../../scripts/network_training/neural/model.py) 增量注册，并在每次代码改动后先通过远端 `./scripts/run.sh base_pack validate --suite quick`。
