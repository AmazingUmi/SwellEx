# 论文手稿神经网络结构图说明 (`doc/manuscript/figure/`)

本目录存放论文手稿使用的 `ComplexBridgeProtoNet`（注册名 [`complex_BridgeProtoNet`](../../../scripts/network_training/neural/models/complex_bridge_proto_net.py)）纯矢量神经网络结构图（`.svg`），与当前仓库源码实现严格逐层对齐。对应模型实现位于 [`complex_bridge_proto_net.py`](../../../scripts/network_training/neural/models/complex_bridge_proto_net.py) 与共享前端/输出头 [`heads.py`](../../../scripts/network_training/neural/models/heads.py)，实测结果与正交消融见[专题 06 报告](../../report/06-bridge-proto-sota-report.md)，文献出处见[架构参考论文索引](../../papers_reference/architecture_papers/README.md)。

> [!NOTE]
> **架构说明边界**：图件按 `ComplexBridgeProtoNet` 在 `base_channels = 16`、`num_heads = 4`、`proj_dim = 64`、`d_str = 48`、`dropout = 0.15` 下的全机制开启配置（`Full SOTA: (T, T, T, T)`）绘制；四项布尔开关全部置 `False` 时，模型在参数量与计算图上严格退化回 `Bridge A`（`SCM: 120,834` / `RBD: 120,594` 参数）。

---

## 一、图件清单与预览

| 图件文件 | 画布尺寸 (`viewBox`) | 手稿定位 | 关键源码位置 |
|---|---|---|---|
| [01_complex_bridge_proto_net_overall.svg](01_complex_bridge_proto_net_overall.svg) | `1980 × 1060` | **图 1：总体神经网络结构图**（五阶段端到端拓扑、3D 特征体块演化与双路径读出电路） | [`ComplexBridgeProtoNet`](../../../scripts/network_training/neural/models/complex_bridge_proto_net.py#L353-L1072) |
| [02_complex_bridge_proto_net_modules.svg](02_complex_bridge_proto_net_modules.svg) | `1980 × 1240` | **图 2：核心子模块层间结构详图 `(a)–(d)`**（复卷积蝶形、BatchRenorm、Conformer、前端条纹算子与核注意门控） | [`heads.py`](../../../scripts/network_training/neural/models/heads.py#L80-L400)、[`complex_bridge_proto_net.py`](../../../scripts/network_training/neural/models/complex_bridge_proto_net.py#L122-L350) |

### 图 1：`ComplexBridgeProtoNet` 总体神经网络结构图

![ComplexBridgeProtoNet 总体神经网络结构图](01_complex_bridge_proto_net_overall.svg)

### 图 2：`ComplexBridgeProtoNet` 核心子模块层间结构详图 `(a)–(d)`

![ComplexBridgeProtoNet 核心子模块层间结构详图 (a)-(d)](02_complex_bridge_proto_net_modules.svg)

---

## 二、图 1（`01_complex_bridge_proto_net_overall.svg`）五阶段拓扑与张量契约

1. **① 输入与双流物理前端（对应图 2(c)）**：
   - **输入张量**：复数频域声压特征 `X`（`SCM: [B, 2, 231, F]` 或 `RBD: [B, 2, 21, F]`，`DATASET_INPUT_NORM = False`）及样本唯一整型标识 `sample_id [B]`。
   - **零参数双流拓扑重排**：[`ScmDualStreamStem`](../../../scripts/network_training/neural/models/heads.py#L176-L231) / [`RbdDualStreamStem`](../../../scripts/network_training/neural/models/heads.py#L234-L283) 并行构建深度–频率流 `x_depth [B, 10/8, 21, F]`（`SCM` 5 复通道 / `RBD` 4 复通道，全网络参数仅在 `depth_backbone[0]` 输入通道相差 `+240`：Full 配置 `SCM 168,084` vs `RBD 167,844`）与 Toeplitz 空间滞后流 `x_lag [B, 4, 21, F]`（`2` 复通道：线性通道 + 平方根压缩通道）。
   - **相干指示向量与保相频响增广**：`_coherence_indicators(x_lag)`（`no_grad`）提取 3 维信号质量指示 `c_ind = [log_energy, spatial_coh, freq_coh] ∈ R^{B×3}`；训练期由 [`_PhasePreservingFilterMix`](../../../scripts/network_training/neural/models/complex_bridge_proto_net.py#L55-L120) 施加纯实值正包络缩放 `g(f) ∈ [0.35, 2.85]`，并在增广前分出绿色虚线 `Clean Pass (no_grad + _preserve_norm_stats())` 用于维护无增广支持集记忆库。

2. **② 双流四阶段复数残差编码器（对应图 2(a)）**：
   - `depth_backbone` 与 `lag_backbone` 采用相同拓扑但独立权重（`base_channels = 16`），各自串联 4 级 `_BridgeComplexResBlock`：
     - Stage 1 `s=(1,1)` → `[B, 16, 21, F]`（`8` 复通道，`z_d0` / `z_l0`，保持 `100%` 阵元与频点分辨率）；
     - Stage 2 `s=(2,2)` → `[B, 32, 11, ⌈F/2⌉]`（`16` 复通道）；
     - Stage 3 `s=(2,2)` → `[B, 64, 6, ⌈F/4⌉]`（`32` 复通道）；
     - Stage 4 `s=(1,2)` → `[B, 64, 6, ⌈F/8⌉]`（`32` 复通道，`z_d4` / `z_l4`）。

3. **③ Stage-1 波导条纹 Conformer 分支（对应图 2(b)）**：
   - 直接从 Stage-1 满频分辨率特征按复信道拼接 `z_early = complex_cat([z_d0, z_l0]) [B, 32, 21, F]`（`16` 复通道）。
   - 经 `7` 组条纹统计与跨频共轭互谱特征提取后重构为无位置编码序列 `[B, F, 112]` → `Linear(112→48, bias=False) + LayerNorm(48)` → `_StriationConformerBlock`（`d=48, H=4, ffn=64, conv_kernel=5`）→ `0.5 · (AttnPool + MeanPool_F)` → `Linear(48→48) + L2Norm` → 单位超球面嵌入 `z_str ∈ S^{47}`（`[B, 48]`）。

4. **④ 模态汇聚 · 径向能量 · 方向投影头**：
   - `complex_cat([z_d4, z_l4]) [B, 128, 6, ⌈F/8⌉]` 取复模长 `|z|` 并经 `AdaptiveAvgPool2d(1,1)` 得 64 维表征 `h_raw [B, 64]`。
   - **上路径向坐标**：对数均方根 `u = 0.5 ln(mean(h_raw²) + 1e-8)` 经运行均值方差标准化并裁剪至 `[-4, 4]`，输出径向能量标量 `e_q [B, 1]`。
   - **中下路对比度校准与方向投影**：推理期按 `c_ind` 门控幂律对比度增益 `g_i ∈ [0.80, 1.45]` 校准得 `h_cal [B, 64]`，经 `LayerNorm(64) → Linear(64→64) → SiLU → Linear(64→64) → L2Norm` 投影至单位超球面 `z_dir ∈ S^{63}`（`[B, 64]`）。

5. **⑤ 支持集原型核注意力 · 有界残差 · 混合高斯 LD 门控（对应图 2(d)）**：
   - **支持集记忆库**：维护 `M` 个训练样本槽位 `(S_z [M,64], S_e [M,1], S_str [M,48], S_y [M,1])`；训练期按批内与 75% 有效记忆拼接并启用 LOO 掩码，每个 epoch 结束按 EMA 更新；推理期只读冻结 `M = N_train`。
   - **原型核与有界局部残差读出**：由方向余弦相似、径向能量惩罚与 `c_ind` 门控条纹相似三项 logits 经 `Softmax_M` 生成注意力权重 `w [B, M]`，计算基估计 `y_nw = w @ S_y`；同时将 `[h_cal, z_dir − z_ctx, Δe]`（`129-D`）送入 `Residual MLP (129→64→1)` 与 `0.60·tanh` 有界修正得 `y_proto = y_nw + δ_norm`。
   - **混合 `Gaussian LD` 与 `5-D` 置信度门控融合**：`[h_cal, z_str]`（`112-D`）经样本密度 `ρ_sup(N_train)`（`≥480` 时为 `1.0`，`≤85` 时为 `0.0`）直通梯度缩放后送入 `LN → Linear(112→64) → SiLU → Dropout → Linear(64→64) → Softmax`，生成 `K = 64` 均匀锚点（`[-2.2, +2.2], σ=0.12`）概率分布 `p_ld` 与期望预测 `y_ld`；最终由 `[s_max, 1−H_norm, c_ind]`（`5-D`）经 `ld_gate` 输出 `w_ld ∈ [0, 0.70·ρ_sup]` 加权混合 `(1−w_ld)·y_proto + w_ld·y_ld`，经反归一化输出物理测距 `r̂ (km)`。

---

## 三、图 2（`02_complex_bridge_proto_net_modules.svg`）四象限细节 `(a)–(d)`

- **象限 `(a)` — `_BridgeComplexResBlock`、`ComplexConv2d` 与 `_ComplexBatchRenorm2d`**：展示 `3×3` 局部支路、`1×5` 宽带频域支路与 `1×1`/恒等捷径的 `1/√3` 等幅融合与保相 `ComplexModReLU`；右半部分拆解 `ComplexConv2d` 的四路实卷积交叉蝶形结构（`y_r = W_r x_r − W_i x_i`, `y_i = W_r x_i + W_i x_r`）以及对实/虚部分别施加 200 步渐进预热（`r_max: 1.0→1.5, d_max: 0.0→0.5`）的批重归一化回路。
- **象限 `(b)` — `_StriationConformerBlock` 与双池化投影头**：按 Macaron 结构展示 `½FFN1 → 4-Head MHSA（无位置编码，bias=False）→ Depthwise-Separable Conv1d (k=5, GroupNorm G=4, SiLU) → ½FFN2 → Final LN` 四段残差电路，以及并行 `AttnPool (48→16→1)` 与 `MeanPool_F` 的等权聚合投影。
- **象限 `(c)` — `DualStreamStem` 与 Stage-1 七组波导条纹算子**：以 `21×21` 上三角厄米特矩阵高亮 `d ∈ {0, 1, 2, 4, 8}` 对角带与 `l = 0..20` Toeplitz 滞后平均流程；下半部分拆解 `z_early [32, 21, F]` 分出的 5 条算子通道（`Mean_E` `16` + 去趋势 `AvgPool(k=7)` `16` + `Std_E` `16` + 频差 `δ=1` 互谱 `32` + 频差 `δ=2` 互谱 `32` = `112-D`）。
- **象限 `(d)` — 原型核 `Q-K-V` 注意力与 `ρ_sup` 混合高斯门控电路**：完整呈现三因子核 `Q-K` 打分、`LOO Mask`、`Softmax_M`、残差 `MLP`、`GaussianLabelDistributionHead` `K=64` 柱状分布以及 `5-D` 置信门控乘法混合器。

---

## 四、配色图例约定与 LaTeX 插入建议

### 4.1 神经层语义配色（两图统一）

| 视觉元素 / 颜色 | 对应算子类别 | 典型层示例 |
|---|---|---|
| 蓝色层块 / 3D 体块 | 复/实卷积与空间滤波 | `ComplexConv2d`、`PWConv`、`DWConv1d`、`Depth-Freq` 体块 |
| 青色层块 / 3D 体块 | 归一化算子 | `_ComplexBatchRenorm2d`、`LayerNorm`、`GroupNorm`、`Lag-Freq` 体块 |
| 琥珀色层块 | 非线性激活与门控缩放 | `ComplexModReLU`、`SiLU`、`Tanh`、`0.6·tanh`、`FilterMix`、`PowerLaw`、`ld_gate` |
| 紫色层块 | 线性投影与全连接 MLP | `Linear`、`½FFN`、`EmbedMLP`、`Residual MLP`、`LD MLP` |
| 玫红色层块 / 2D 网格 | 注意力、核相似与记忆库 | `4H-MHSA`、`Kernel Attention`、`Softmax`、`AttnPool`、`Support Memory` |
| 翠绿色层块 | 物理索引、池化与几何范数 | `Depth Slicer`、`Lag Toeplitz`、`AvgPool`、`MeanPool`、`L2Norm`、`ComplexSqrt` |

### 4.2 在 `../texfile/` LaTeX 手稿中使用矢量 PDF

`.svg` 可直接作为矢量母版转为无损矢量 `.pdf`（建议置于本地编译目录后通过 `\includegraphics` 引用，避免手工截图损失矢量精度）：

```bash
# 使用 librsvg 无损转出矢量 PDF（推荐）
rsvg-convert -f pdf -o 01_complex_bridge_proto_net_overall.pdf 01_complex_bridge_proto_net_overall.svg
rsvg-convert -f pdf -o 02_complex_bridge_proto_net_modules.pdf 02_complex_bridge_proto_net_modules.svg
```
