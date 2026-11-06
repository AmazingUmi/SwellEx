# SwellEx-96 声源测距下一阶段技术演进路线图

> [!IMPORTANT]
> **路线制定依据与数据环境边界**
> - **实测诊断依据**：前序 [92 组多快拍 `SCM` 独立实验](scm-multisnapshot-report.md)已将跨 CPA 测试误差正交分解为 $\text{RMSE}^2 = \text{Debiased RMSE}^2 + \text{Bias}^2$，锁定两大核心矛盾：（1）表征与末端池化损失限制了 `Debiased RMSE`；（2）单侧水深监督训练下的陆架水深斜坡失配主导了跨侧有符号 `Bias`（`before -> after` 为 `-80 ~ -108 m`，`after -> before` 镜像翻转为 `+70 ~ +111 m`）。
> - **数据与仿真资产边界**：本地 `Origindata/` 已具备完整 `Event S5` 21 元 VLA 原始波形、实测声速剖面及 [`simulation/kraken/`](../../simulation/kraken/) 环境模板；`RangeEventS59` 目前仅有 GPS 距离真值文本而无 S59 原始声学波形 `.mat` 文件，故本路线聚焦 S5 正反双向跨 CPA 严苛评测与 KRAKEN 多水深仿真预训练迁移（后续若补充 S59 波形可直接接入）。

---

## 一、实测瓶颈分解与文献坐标对齐

### 1.1 跨航段测距误差的正交分解

前序实验通过对比无参核回归 [`GRNN`](../../scripts/network_training/grnn/main.py) 与 [`ComplexRangeCNN`](../../scripts/network_training/neural/models/complex_cnn.py#L75-L100) 明确了以下两个正交改进维度：

1. **去偏表征维度（压降 `Debiased RMSE`）**：宽带 `mel-64 (W9/W15)` 下 `GRNN` 达到 `82.5 m MAE / 57.2 m Debiased RMSE`，反超现行 `ComplexRangeCNN`（`100.6 m MAE / 88.4 m Debiased RMSE`）。源码核查证实：[`complex_cnn.py`](../../scripts/network_training/neural/models/complex_cnn.py#L81-L100) 将 `231` 个按列优先展平的上三角阵元对直接做二维 `3×3` 卷积（跨列孔径跳变且混算实对角线自功率与复非对角线相位），并在第 87 行通过 `nn.AdaptiveAvgPool2d((1, 1))` 将全部阵元孔径与 `64` 个频带压缩为单个标量点且丢弃末端复相位。
2. **环境泛化维度（压降跨航段有符号 `Bias`）**：[`training.py`](../../scripts/network_training/neural/training.py#L199) 仅优化标量 `SmoothL1Loss`，在单侧单一水深-距离耦合轨迹上训练时难以自发解耦陆架水深变化 $\Delta D$ 与声源距离变化 $\Delta r$。

### 1.2 核心参考文献方法与代码根因映射

对照 [参考文献汇编](../papers_reference/README.md) 梳理的 35 篇代表作（`[1]`–`[35]`）与五条技术路线，将当前代码瓶颈与文献已验证的高收益算子映射如下：

**表 1：当前仓库测距瓶颈与代表性文献方法映射表**

| 待攻克瓶颈 | 当前代码根因 | 对应文献方法与实证收益（引自 [papers_reference](../papers_reference/README.md)） | 可落地的本仓库工程转化 |
|---|---|---|---|
| **`SCM` 空间拓扑断裂与能量/相位混叠** | `231` 维列优先向量直接做 `3×3` 卷积，`(20,20)` 自功率与 `(1,21)` 全孔径互谱相邻混算 | **ACA-Net `[25]`**（Vo et al., 2025：对数能量与 GCC-PHAT 相位双流解耦 + 可学习 AGC，同域 `45.2 m` / 跨 CPA 零样本 `78 m` MAE） | 模型内部按 `input_pairs=231` 无损重排为 **`21` 维对角线对数能量流 + `21×21` 阵元间距滞后归一化复相干流**（不改动 HDF5 契约） |
| **末端 `(1,1)` 池化抹平干涉条纹斜率** | [`complex_cnn.py#L87`](../../scripts/network_training/neural/models/complex_cnn.py#L87) `AdaptiveAvgPool2d((1, 1))` 完全擦除频点位置与孔径尺度 | **ADCRN `[27]`**（Yang et al., *JASA* 2025：深度复残差较实值网络提升 `12%`）、**Yao et al. `[33]`**（2026：SCM ResNet-UNet 保留空频尺度）、**Yan et al. `[34]`**（*JASA* 2026：频域/波束 Transformer） | 引入**保相复数残差块 + 频率轴分辨率保留 + 轻量 1D 频域位置编码自注意力头** |
| **高频绝对相位对水深失配高度敏感** | 网络直接记忆单侧水深下的高频互谱绝对相位 | **LFDMFP `[21]`**（Song et al., 2024：线性差频声场 $R(f+\Delta f)R^*(f)$ 降频抗失配，实测相对误差 `1.9%–2.2%`） | 在频域保留特征层显式构造**多步长跨频点复共轭差频分支** $Z(f+\Delta f)\odot Z^*(f)$，提取低频包络波数差 |
| **标量回归易死记训练侧水深绝对偏置** | [`training.py#L199`](../../scripts/network_training/neural/training.py#L199) 仅优化标量 `SmoothL1Loss` | **Niu et al. `[2]`**（分类显著优于标量回归）、**LD-TL `[31]`**（Ge et al., *JASA* 2022：高斯软标签分布，微调 `RMSE 36 m`）、**MTCL-Net `[35]`**（Zhao et al., 2026：多任务位置对比学习） | **高斯软标签分布期望读出头**（仍输出 `[batch,1]` 兼容契约）+ 批内**连续距离对比辅助损失** $\mathcal{L}_{\text{cont}}$ |
| **南北侧陆架水深斜坡（`~215 m <-> ~185 m`）系统性偏差** | 单侧实测数据仅含单一水深-距离轨迹耦合 | **波导不变量 `[8, 11, 18]`**（$\Delta r / r \approx \beta \Delta f / f - \gamma \Delta D / D$）+ **多环境 KRAKEN 预训练 `[7, 24, 30, 31]`** | 短期：训练期 **`mel-64` 对数频轴微伸缩增广**模拟水深摄动；中期：基于 [`simulation/kraken/`](../../simulation/kraken/) 生成**多水深合成 HDF5 预训练库** |

---

## 二、四阶段递进技术演进方案

整体路线遵循**“拉齐公平基线 -> 攻克网络空间与频率瓶颈 -> 引入软标签与波导不变量正则 -> 接入多水深物理仿真预训练”**的单变量受控原则。所有阶段严格遵守 [AGENTS.md](../../AGENTS.md) 三层隔离契约，并在 `haiqin` 上以 **3 种子 `{2026, 2027, 2028}` + 正反双向跨 CPA（`before -> after` 与 `after -> before`）+ `periodic_blocked`（`val_gap_s = 15 s`）** 作为统一验收标尺。

```mermaid
flowchart TD
    R0["Phase R0：全特征公平基线拉齐 (短期·无代码侵入)\n切换预设至 BestPrep + periodic_blocked\n补齐 RBD vs SCM (S1 窄带 & W9 mel-64) 正反向 3 种子基准"]
    R1["Phase R1：物理结构化复数网络升级 (核心突破·压降 Debiased RMSE)\n新增频域保留复残差网络 (对标 ADCRN[27] / ACA-Net[25] / LFDMFP[21])\n1. SCM 231→对角能量+阵元滞后复相干双流解耦\n2. 移除 (1,1) 池化，保留频率轴 + 跨频差频共轭注意力"]
    R2["Phase R2：正则化目标与波导不变量增广 (核心突破·压降跨侧 Bias)\n对标 LD-TL[31] + MTCL-Net[35] + 波导不变量[8,18]\n1. 高斯软标签分布期望回归头 + 连续距离对比损失\n2. mel-64 频轴微伸缩增广 + S1/W9 双孔径自适应门控"]
    R3["Phase R3：多水深 KRAKEN 物理预训练迁移 (中期上限探索)\n对标 [7, 24, 30, 31, 32] + simulation/kraken/\n生成 D∈[175,225]m 多海底合成 HDF5 预训练 → S5 单侧微调"]

    R0 --> R1 --> R2 --> R3
```

### 2.1 第一阶段：全特征公平基线拉齐与预设升级

在 [project-progress.md](../project-progress.md) 中，历史单种子 `RBD + complex_CNN` 曾取得 `72.6 m MAE / 98.7 m RMSE`，但当时处于 `boxcar + full_record + normalize_input=true + random 验证` 旧设定，且未测试宽带 `mel-64 W9` 与 `after -> before` 反向泛化。在修改网络结构前，首先在 `Phase R0` 用同一把标尺拉齐 `RBD` 与 `SCM`（预计 24 组独立运行）：

1. **配置预设对齐**：将基准预设对齐至已验证的 `BestPrep`：`fft_window = "hann"`、`signal_centering = "per_window"`、`normalize_input = false`、`val_split_mode = "periodic_blocked"`、`val_fraction = 0.2`、`val_gap_s = 15.0`。
2. **补齐 `RBD` 多种子对照矩阵**：在 `deep+shallow S1 (1s)` 与 `mel-64 S1 (1s) / W9 (9s)` 上完成 `train_before` 与 `train_after` 正反双向 `complex_CNN`（3 种子）及 `GRNN` 锚点测试。
3. **阶段准出判据**：确立 `RBD` 与 `SCM` 在窄带单快拍、宽带多快拍两个体制下的真实 3 种子基线坐标，要求后续新网络同时在 `RBD` 与 `SCM` 两路输入上取得一致增益。

### 2.2 第二阶段：物理结构化复数网络升级

`Phase R1` 目标是在不引入任何跨侧先验的前提下，将宽带 `mel-64 (W9)` 上神经网络的 `before -> after` 误差从当前的 `132.4 m RMSE / 101.9 m MAE` 推进至全面超越 `GRNN`（`< 100 m RMSE / < 82 m MAE`），并将 `after -> before` 误差压入 `< 100 m RMSE`。按照 [extension-guide.md](../guides/network_training/extension-guide.md) 规范，在 `scripts/network_training/neural/models/` 下新增增量架构（保持 `RBD`/`SCM` 共享注册、返回归一化 `[batch, 1]`、不改动 HDF5 存储格式）：

1. **算子一：`SCM` 内部无损拓扑重排与能量-相位双流解耦（借鉴 `ACA-Net [25]`）**
   - 当输入为 `SCM`（`input_pairs = 231 = 21 × 22 / 2`）时，在模型 `forward()` 首层通过静态索引张量将 `[B, 2, 231, F]` 无损重排为两路物理对齐特征：
     - **对角能量流**：提取 $i = j$ 的 21 个阵元自功率谱 $\log(\hat{R}_{ii}(f) + \epsilon) \in \mathbb{R}^{B \times 1 \times 21 \times F}$，接可学习逐频带增益控制（AGC）；
     - **空间滞后复相干流**：对 $i \le j$ 实施幅度去偏（复数版 PHAT 归一化 $\tilde{C}_{ij}(f) = \hat{R}_{ij}(f) / \sqrt{\hat{R}_{ii}(f)\hat{R}_{jj}(f) + \epsilon}$），并映射到 **`21 × 21` 完整厄米矩阵或按阵元滞后排列的规则二维网格**，彻底消除列优先展平造成的跨孔径跳变。
   - 当输入为 `RBD`（`input_elements = 21`）时，自然对齐 `[B, 2, 21, F]` 深度-频率复波束幅度与相位流。
2. **算子二：保相深度复数残差主干与频率轴分辨率保留（借鉴 `ADCRN [27]` 与 `[33]`）**
   - 用带恒等跳跃连接的 **`ComplexResBlock`** 替换现行无残差的串行 `ComplexConvBlock`；
   - 仅沿空间轴做步长下采样提取多尺度垂直孔径模态特征，**移除频率轴 `(1, 1)` 全局平均池化**（对 `mel-64` 保留 `16` 或 `32` 个有序频带节点；对 `22` 频点窄带保留全部 `22` 个频点节点）。
3. **算子三：跨频差频共轭特征与 1D 频域自注意力聚合头（借鉴 `LFDMFP [21]` 与 `[34]`）**
   - 在保留频率轴的复特征图 $Z(f) \in \mathbb{C}^{B \times C \times F'}$ 上，并联一路**多步长复共轭差频乘积** $D_{\delta}(f) = Z(f + \delta) \odot Z^*(f)$（$\delta \in \{1, 2, 4\}$ 个频带步长），显式提取对海底与水深相位失配鲁棒的差频包络；
   - 叠加频率位置编码与轻量 **1D 频域自注意力编码器**，最终经注意力加权池化输出 `[batch, 1]`。
4. **分步消融设计**：按 `基线 complex_CNN` -> `+ 仅移除(1,1)池化保留频轴` -> `+ SCM 21×21 能量/复相干重排` -> `+ 差频共轭与频域注意力` 逐步叠加，每步均以 3 种子正反双向验证量化净增益。

### 2.3 第三阶段：软标签正则化与波导不变量增广

`Phase R2` 目标是在不接触测试侧任何数据的前提下，削减跨 CPA 水深斜坡引起的 `±70–100 m` 系统性偏差 `Bias`，冲击正反双向跨 CPA **`MAE < 75 m / RMSE < 95 m`**。所有改动封装于 `scripts/network_training/neural/` 训练管线与 TOML `[training]` 配置段内：

1. **高斯软标签分布期望回归（对标 `LD-TL [31]` 与 `Niu et al. [2]`）**：回归头在归一化距离区间输出 $K = 64$ 个锚点 $\{a_k\}$ 的概率分布 $p_k = \operatorname{softmax}(z_k)$，前向返回数学期望 $\hat{y} = \sum_{k=1}^{K} p_k a_k$（外部输出契约仍为 `[batch, 1]`）；训练损失联合优化期望 `SmoothL1Loss` 与锚点高斯软标签分布 $\mathcal{N}(y, \sigma_{\text{LD}}^2)$ 的 `KLDivLoss`。
2. **批内连续距离对比正则（对标 `MTCL-Net [35]`）**：对倒数第二层特征向量施加轻量距离排序对比项，约束特征空间余弦距离与真实物理距离差 $|r_i - r_j|$ 单调一致，抑制因浅海干涉周期性引起的旁瓣跳变。
3. **基于波导不变量的 `mel-64` 频轴微伸缩数据增广（对标 `[8, 18]` Chuprov $\beta \approx 1$）**：S5 南北两侧水深变化约 $\Delta D / D \approx \pm 7\%$，在波导不变量近似下水深摄动引起的干涉条纹频移等价于线性频率轴比例缩放 $f' = (1 + \eta) f$（对应 `mel-64` 沿频率维做亚像素插值微平移）；训练期施加 `±5%` 随机频轴伸缩，迫使网络对陆架水深斜坡具备局部不变性。
4. **双时间孔径自适应门控探索（对标 `[26]`）**：结合短窗 `S1` 抗高速运动模糊与长窗 `W9` 稳宽带协方差的互补优势，评估基于互谱纯度 $\operatorname{Tr}(\hat{\mathbf{R}}^2)$ 的双尺度自适应门控融合。

### 2.4 第四阶段：多水深物理声场预训练与迁移

`Phase R3` 面向跨环境泛化上限探索（对标 `[7, 24, 30, 31, 32]`）：单一海试航段仅含固定 $D(r)$ 水深轨迹，从信息论上难以彻底解耦 $(r, D)$ 耦合；引入多水深物理声场仿真预训练可从根源注入环境不变性：

1. **多水深合成 HDF5 预训练库构建**：基于 [`simulation/kraken/input_kraken.env`](../../simulation/kraken/input_kraken.env) 与实测声速剖面，在 `haiqin` 上参数化扫描水深 $D \in [175, 225]\text{ m}$、声源深度 $z_s \in [9, 60]\text{ m}$、沉积层声速摄动 $\pm 30\text{ m/s}$ 及多信噪比阵列复声压场，直接导出符合 [`input_contract.py`](../../scripts/data_processing/input_contract.py) 契约的合成 `SCM` / `RBD` HDF5 数据集。
2. **两级迁移验证**：
   - **纯仿真预训练 -> S5 单侧微调 -> 跨侧盲测**：检验物理多水深先验能否消除 `before <-> after` 的 `±90 m` 斜坡偏置；
   - **纯仿真零实测标签跨环境盲测**：对标 `Ocean PINN [32]`（`79 m`）与 `JSEA-c [26]`，评估复数架构在零实测距离标签场景下的泛化下界。

---

## 三、实验纪律与防退化护栏

### 3.1 验证隔离与双向多种子验收准则

1. **禁止使用交错验证选模**：一切超参数与早停检查点仅允许由 `periodic_blocked`（`val_gap_s = 15.0 s`）产生；`full_interleaved` 仅允许作为文献对照附表，不参与模型优劣评判。
2. **正反双向与多种子硬性验收**：任何新模型或新损失声称有效，必须在 `{2026, 2027, 2028}` 3 种子均值上同时汇报 `before -> after` 与 `after -> before`，且完整拆解 `Total RMSE`、`Debiased RMSE`、`Signed Bias`、`MAE` 及 `Near / Mid / Far` 三区指标。

### 3.2 模块边界与增量模型注册规范

1. **独立配置与三层契约隔离**：每组对照独立一份 TOML 配置文件、独立产出 `output/data/<run_id>/`；严格保持 `data_processing`、`network_training`、`remote_workflow` 三层导入隔离，每次代码改动须先通过远端 `./scripts/run.sh base_pack validate --suite quick`。
2. **现有基线模型零破坏**：保留现有 `complex_CNN`、`ResNet18`、`ResNet50` 与 `GRNN` 实现不变，新结构通过 [`catalog.py`](../../scripts/network_training/catalog.py) 与 [`neural/model.py`](../../scripts/network_training/neural/model.py) 以增量模型族注册，确保历史基线与新模型可同场公平对比。
