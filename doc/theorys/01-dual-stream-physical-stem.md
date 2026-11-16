# 01. 双流物理坐标前端与物理相干指示向量理论说明

> **适用范围**：[`ComplexBridgeProtoNet`](../../scripts/network_training/neural/models/complex_bridge_proto_net.py)（注册名 `complex_BridgeProtoNet`）及其共享前序基座（`complex_FreqResNet`、`complex_FreqConformer_LD`、`audio_ProtoKernelNet` `Bridge A`、`complex_ConformerProtoNet`）  
> **核心源码锚点**：[`heads.py`](../../scripts/network_training/neural/models/heads.py#L16-L284)、[`complex_bridge_proto_net.py`](../../scripts/network_training/neural/models/complex_bridge_proto_net.py#L713-L748)、[`input_contract.py`](../../scripts/data_processing/input_contract.py#L7-L98)、[`configs.py`](../../scripts/network_training/neural/models/configs.py#L271-L292)

---

## 1. 设计动机与水声物理背景

### 1.1 原始阵列观测与 `RBD` / `SCM` 输入契约

在 SwellEx-96 浅海垂直线列阵（VLA，$E=21$ 个阵元，按阵元索引 $1 \dots E$ 对应严格递增的接收深度 $z_1 < z_2 < \dots < z_E$）被动声源测距任务中，接收阵元在频点 $f$ 上的单快拍频域复声压矢量可建模为（Niu, Reeves, & Gerstoft, *JASA* 2017, Section II.A, p. 1177, Eq. (1)）：

$$\mathbf{p}(f) = S(f)\mathbf{g}(f, r, z_s) + \boldsymbol{\epsilon}(f) \in \mathbb{C}^{E}$$

其中 $S(f)$ 为未知声源复谱，$\mathbf{g}(f, r, z_s)$ 为浅海波导格林函数矢量，$\boldsymbol{\epsilon}(f)$ 为加性环境噪声。为消除未知源谱幅度 $|S(f)|$ 的干扰，Niu et al. (2017, Section II.A, p. 1177, Eq. (2)–(3)) 对单快拍复声压执行单位 $\ell_2$ 归一化并构建多快拍平均归一化样本协方差矩阵（Sample Covariance Matrix, SCM）：

$$\tilde{\mathbf{p}}_s(f) = \frac{\mathbf{p}_s(f)}{\|\mathbf{p}_s(f)\|_2} = \frac{\mathbf{p}_s(f)}{\sqrt{\sum_{l=1}^{E} |p_{s,l}(f)|^2}}, \qquad \mathbf{C}(f) = \frac{1}{N_s}\sum_{s=1}^{N_s} \tilde{\mathbf{p}}_s(f)\tilde{\mathbf{p}}_s^H(f) \in \mathbb{C}^{E \times E}$$

该形式在高信噪比下通过 $S(f)S^*(f) = |S(f)|^2$ 抵消了未知源相位，使观测量主要受波导格林函数空间干涉结构支配。本项目通过 [`input_contract.py`](../../scripts/data_processing/input_contract.py#L7-L92) 严格规定两类复数输入路由：

| 输入路由 | HDF5 `/X` 形状 | 网络输入张量形状 | 物理定义与轴语义 |
| :--- | :--- | :--- | :--- |
| **`RBD`** | `[S, E, F, 2]` | `[B, 2, E, F]` | Bartlett 波束形成等效格林函数复声压估计（通道 `0` 实部、`1` 虚部）；$E=21$ 阵元按深度严格递增；非直流有效频点列近似满足单位 $\ell_2$ 范数 |
| **`SCM`** | `[S, P, F, 2]` | `[B, 2, P, F]` | $N_s$ 快拍平均归一化 SCM 的对角线与上三角阵元对（$1 \le i \le j \le E$），总行数 $P = \frac{E(E+1)}{2} = 231$，按 **1-based 列主序**打包存储 |

在频域维度上，SwellEx-96 `S5` 标准评测象限包含窄带多频集合（`Q1/Q2/Q5`，`F = 22` 个离散导频点）与宽带连续谱（`Q3/Q4`，`F = 64` 个 `mel-64` 频点）。

### 1.2 为什么需要双流物理坐标前端（替代直接对打包 `/X` 卷积）

若如早期基线 `ComplexRangeCNN`（[`complex_cnn.py`](../../scripts/network_training/neural/models/complex_cnn.py)）般直接将三维复张量 `[B, 2, S, F]` 送入二维卷积，同时配合数据集级实/虚独立 z-score 标准化，会引发三项根本性物理失配：

1. **打包上三角阵元对的二维空间非局域性与折返伪影**：在 `SCM` 路线中，行维长度 $P=231$ 是按列主序展开的上三角矩阵线性索引：
   $$(1,1),\; (1,2),(2,2),\; (1,3),(2,3),(3,3),\; \dots$$
   相邻行索引在“列底 $(j, j)$”跃迁至“下一列顶 $(1, j+1)$”时，其物理水听器位置发生从最深阵元到最浅阵元的剧烈跳变。二维卷积核跨越行边界时会将毫无局部几何邻接关系的阵元对混叠在一起。
2. **标量输入归一化破坏复相位角与 Hermitian 结构**：`ComplexBridgeProtoNet.DATASET_INPUT_NORM = False`（[`complex_bridge_proto_net.py`](../../scripts/network_training/neural/models/complex_bridge_proto_net.py#L356)）显式禁止实部与虚部各自的标量零均值单位方差变换，避免非等方差偏移扭曲跨阵元相位差 $\arg(C_{ij})$ 及互谱矩阵的 Hermitian 正半定性。
3. **单一坐标表征难以兼顾深度模形与垂直波数干涉**：垂直线列阵上的简正波声场展开为 $p(z_i, f) \approx \sum_m A_m \psi_m(z_i) e^{j k_{rm} r}$。其中：
   - **绝对深度轴 $(z_i, f)$** 直接反映各阶简正波深度模态函数 $\psi_m(z_i)$ 的空间采样包络；
   - **空间滞后轴 $(\Delta z_l, f)$**（Toeplitz 自相关滞后平均）则提取跨阵元相位差 $\Delta k_{z, mn} \Delta z_l$，对单水听器噪声及阵元局部零点具有平移平滑鲁棒性。

为此，[`ScmDualStreamStem`](../../scripts/network_training/neural/models/heads.py#L176-L232) 与 [`RbdDualStreamStem`](../../scripts/network_training/neural/models/heads.py#L234-L283) 在零可训练参数的条件下，将原始 `SCM` / `RBD` 张量精确重映射为规则二维物理网格 `[E, F]` 上的**深度–频率流 `x_depth`** 与 **Toeplitz 空间滞后流 `x_lag`**。

---

## 2. 上三角互谱映射与 Toeplitz 索引表构造

### 2.1 阵元数反演与列主序对称查找表

对于 `SCM` 输入，$P$ 与阵元数 $E$ 满足三角形数关系 $P = \frac{E(E+1)}{2}$。[`elements_from_pairs`](../../scripts/network_training/neural/models/heads.py#L16-L26) 通过整数精确判别式反演阵元数：

$$\Delta = 1 + 8P, \qquad E = \frac{\sqrt{1 + 8P} - 1}{2} \quad (\text{校验 } \lfloor\sqrt{\Delta}\rfloor^2 = \Delta \text{ 且 } \sqrt{\Delta}-1 \text{ 为偶数})$$

当 $P=231$ 时，$\Delta = 1849 = 43^2$，精确还原 $E=21$。

随后，[`build_pair_map`](../../scripts/network_training/neural/models/heads.py#L29-L38) 构造 0-based 对称查找表 $\mathbf{M} \in \{0, \dots, P-1\}^{E \times E}$：按列 `col` $= 0, \dots, E-1$、行 `row` $= 0, \dots, \text{col}$ 递增分配索引：

$$M[\text{row}, \text{col}] = M[\text{col}, \text{row}] = \frac{\text{col}(\text{col}+1)}{2} + \text{row}, \qquad 0 \le \text{row} \le \text{col} < E$$

> **共轭符号不变性说明**：对称表同时填充 $M[\text{row}, \text{col}]$ 与 $M[\text{col}, \text{row}]$，而互谱矩阵满足 Hermitian 共轭对称 $C_{ji} = C_{ij}^*$。在 [`ScmDualStreamStem`](../../scripts/network_training/neural/models/heads.py#L187-L228) 中，全部索引均严格满足上三角条件 $\text{row} \le \text{col}$（即 `offset_pair_idx` 取 `(row, row + offset)`、`lag_pair_idx` 取 `(row, row + lag)`），因此直接提取存储的上三角复数值 $C_{m, m+d}$ 无需对虚部取负共轭。

### 2.2 Toeplitz 空间滞后索引与无偏平均权重表

[`build_lag_tables`](../../scripts/network_training/neural/models/heads.py#L41-L53) 为空间滞后 $l \in \{0, 1, \dots, E-1\}$（以阵元间距为单位，对应垂直深度差 $\Delta z_l \approx l \cdot \Delta z$）构造固定长度的矢量化聚合表：

- 有效阵元对数量：$V_l = E - l$，对应的第 $m$ 个起始阵元索引为 `lag_i[l, m] = m`，终止阵元索引为 `lag_j[l, m] = m + l`（$m = 0, \dots, V_l - 1$）；
- 权重矩阵 `lag_weights`（形状 `[1, E, E, 1]`）：

$$w_{l, m} = \begin{cases} \dfrac{1}{E - l}, & 0 \le m < E - l, \\[6pt] 0, & E - l \le m < E. \end{cases}$$

无效尾槽位（$m \ge E - l$）的 `lag_i` / `lag_j` 默认填 `0`，但在加权求和时乘以 $w_{l, m} = 0$ 被精确置零。采用 $1/(E-l)$ 的**无偏滞后平均**（unbiased Toeplitz averaging）消除了不同滞后阶数下有效采样对数量 $E-l$ 线性衰减造成的幅度斜坡偏差。

---

## 3. 保相平方根压缩 `complex_sqrt_compress`

[`complex_sqrt_compress`](../../scripts/network_training/neural/models/heads.py#L67-L71) 对输入复分量 $(z_r, z_i)$ 执行平滑且严格保相的非线性动态范围压缩：

$$|z|_\varepsilon = \sqrt{z_r^2 + z_i^2 + \varepsilon_1}, \qquad \varepsilon_1 = 1.0 \times 10^{-8}$$

$$s(z) = \bigl(|z|_\varepsilon + \varepsilon_2\bigr)^{-1/2}, \qquad \varepsilon_2 = 1.0 \times 10^{-6}$$

$$\mathcal{S}(z_r + j z_i) = \tilde{z}_r + j \tilde{z}_i = s(z)\, z_r + j\, s(z)\, z_i$$

其关键数学与物理性质如下：

1. **严格的相位保持性（Phase Preservation）**：乘性因子 $s(z) > 0$ 为纯正实标量函数，因此输出复数与输入复数的辐角满足：
   $$\arg(\tilde{z}_r + j \tilde{z}_i) = \arg(z_r + j z_i)$$
   零相位畸变。
2. **量纲对齐与动态范围压缩**：在 $|z| \gg 10^{-6}$ 区域，输出模长满足 $|\mathcal{S}(z)| = \frac{|z|}{\sqrt{|z|}} = \sqrt{|z|}$。由于互谱元素 $C_{ij} \propto p_i p_j^*$ 具有**声压平方量纲**，平方根压缩将其映射回与 `RBD` 复声压 $p_i$ 一致的**线性声压幅值尺度**，避免高能量模态或自功率对角线在卷积核内过度淹没次强跨阵元干涉纹理。
3. **对 `0/0` 奇异与低信噪比噪声放大的规避**：与同文件辅助函数 [`soft_whiten_phase`](../../scripts/network_training/neural/models/heads.py#L74-L77)（$z / \sqrt{|z|^2 + \varepsilon}$，直接将全部模长拉平至单位圆导致低能量纯噪声频点被等权放大）不同，`complex_sqrt_compress` 在保留幅度相对排序与 $1/\sqrt{r}$ 能量梯度的同时，利用 $\varepsilon_1, \varepsilon_2$ 保证在零点处梯度光滑有界。

---

## 4. `ScmDualStreamStem` 与 `RbdDualStreamStem` 逐层形式化与维度表

### 4.1 尺度恢复归一化因子

由于数据生成阶段对 `SCM` 单快拍声压按 $\|\tilde{\mathbf{p}}\|_2 = 1$ 归一化（单阵元平均功率为 $1/E$，交叉项量级为 $1/E$），而 `RBD` 在每个非直流有效频点列上亦满足 $\|\mathbf{p}\|_2 \approx 1$（单阵元幅值量级为 $1/\sqrt{E}$），两类前端在进入双流构建前首先执行阵元数 $E$ 的尺度恢复，使输入特征保持 $O(1)$ 物理幅值量级（$E=21$ 时 `SCM` 缩放 `21.0`，`RBD` 缩放 $\sqrt{21} \approx 4.5826$）：

- `ScmDualStreamStem`（[`heads.py#L205-L207`](../../scripts/network_training/neural/models/heads.py#L205-L207)）：$x_r^{\text{sc}} = E \cdot x[:, 0],\quad x_i^{\text{sc}} = E \cdot x[:, 1]$；
- `RbdDualStreamStem`（[`heads.py#L255-L257`](../../scripts/network_training/neural/models/heads.py#L255-L257)）：$x_{s,r} = \sqrt{E} \cdot x[:, 0],\quad x_{s,i} = \sqrt{E} \cdot x[:, 1]$。

### 4.2 双流数学构造对比

#### （1）`ScmDualStreamStem`（`heads.py#L176-L232`）

- **多基线深度–频率流 `x_depth`（`depth_offsets = (0, 1, 2, 4, 8)`，`depth_in_channels = 5`）**：
  对每一基线偏移 $d \in \{0, 1, 2, 4, 8\}$（若 $d < E$），抽取 $C_{m, m+d}(f)$（$m = 0, \dots, E-1-d$），经 `complex_sqrt_compress` 后在行末（底部）零填充 $d$ 行对齐至 $[B, E, F]$（若 $d \ge E$ 则全零占位）：
  $$\bigl[x_{\text{depth}}\bigr]_{b, k, m, f} = \begin{cases} \mathcal{S}\!\bigl(E \cdot C_{m, m+d_k}[b, f]\bigr), & m < E - d_k, \\ 0, & m \ge E - d_k, \end{cases} \qquad d_k \in \{0, 1, 2, 4, 8\}$$
  物理上，$d=0$ 对应深度自功率剖面（反映垂直模态强度分布），而 $d \in \{1, 2, 4, 8\}$ 覆盖从单倍阵元间距至 $8$ 倍间距（约 45 m 孔径子跨度，对 $E=21$）的多尺度垂直孔径互谱相位梯度。实部与虚部分别堆叠为 `x_depth` $\in \mathbb{R}^{B \times 10 \times E \times F}$。

- **Toeplitz 空间滞后流 `x_lag`（`lag_in_channels = 2`）**：
  对空间滞后 $l = 0, \dots, E-1$，聚合全部同滞后阵元对：
  $$L_{b, l, f} = \frac{1}{E - l}\sum_{m=0}^{E-1-l} E \cdot C_{m, m+l}[b, f] = L_{r, b, l, f} + j L_{i, b, l, f}$$
  $$\bigl(\tilde{L}_{r, b, l, f},\; \tilde{L}_{i, b, l, f}\bigr) = \mathcal{S}\bigl(L_{r, b, l, f},\; L_{i, b, l, f}\bigr)$$
  最终以通道顺序 `[lag_r, lag_sr, lag_i, lag_si]` 拼接（`heads.py#L230`），形成 `x_lag` $\in \mathbb{R}^{B \times 4 \times E \times F}$（即 2 个复通道：**线性二次互谱尺度 + 保相平方根声压尺度**）。

#### （2）`RbdDualStreamStem`（`heads.py#L234-L283`）

- **波束声压 + 多基线互谱深度流 `x_depth`（`depth_offsets = (1, 2, 4)`，`depth_in_channels = 4`）**：
  - 复通道 `0` 直接保留尺度恢复后的复声压波场 $z_{m}(f) = x_{s,r}[m, f] + j x_{s,i}[m, f]$（相比 `SCM` 丢失绝对全局相位，`RBD` 的波束复声压直接保留沿深度的复数模态振型符号与相位）；
  - 复通道 `1..3` 对偏移 $d \in \{1, 2, 4\}$ 计算共轭互谱乘积并执行压缩与底部零填充：
    $$z_{m}(f)\, z_{m+d}^*(f) = (r_1 r_2 + i_1 i_2) + j (i_1 r_2 - r_1 i_2)$$
    再经 $\mathcal{S}(\cdot)$ 压缩并在行末零填充 $d$ 行，堆叠为 `x_depth` $\in \mathbb{R}^{B \times 8 \times E \times F}$。

- **Toeplitz 空间滞后流 `x_lag`（`lag_in_channels = 2`）**：
  利用 `lag_i_flat, lag_j_flat` 与 `lag_weights` 计算全阵列共轭滞后均值：
  $$L_{b, l, f} = \frac{1}{E - l}\sum_{m=0}^{E-1-l} \bigl(\sqrt{E}\, p_{b, m, f}\bigr)\bigl(\sqrt{E}\, p_{b, m+l, f}\bigr)^* = \frac{1}{E-l}\sum_{m=0}^{E-1-l} E \cdot p_{b, m, f}\, p_{b, m+l, f}^*$$
  同样经 $\mathcal{S}(\cdot)$ 压缩后以 `[lag_r, lag_sr, lag_i, lag_si]` 堆叠为 `x_lag` $\in \mathbb{R}^{B \times 4 \times E \times F}$。在单快拍、无独立随机阵元噪声差异下，`RbdDualStreamStem` 与 `ScmDualStreamStem` 的 `x_lag` 具有**完全同构的数学定义**。

### 4.3 符号、张量维度与可训练参数汇总表

以 SwellEx-96 基准 $E=21, P=231$（`F=22` 窄带或 `F=64` 宽带）为例：

| 组件 / 张量符号 | 源码位置 | 张量形状 | 通道语义（Channel-Split 顺序） | 可训练参数量 / 缓冲区 |
| :--- | :--- | :--- | :--- | :--- |
| `SCM` 输入 `x` | `input_contract.py#L79-L88` | `[B, 2, 231, F]` | `[Re, Im]`（1-based 列主序 $i \le j$） | — |
| `RBD` 输入 `x` | `input_contract.py#L76-L78` | `[B, 2, 21, F]` | `[Re, Im]`（波束形成等效复声压） | — |
| `ScmDualStreamStem.x_depth` | `heads.py#L209-L226` | `[B, 10, 21, F]` | `5` 复通道：偏移 `(0,1,2,4,8)` 压缩互谱（`[Re_0..4, Im_0..4]`） | **`0`**（非持久索引缓冲 `offset_pair_idx_*`） |
| `RbdDualStreamStem.x_depth` | `heads.py#L259-L273` | `[B, 8, 21, F]` | `4` 复通道：波束声压 + 偏移 `(1,2,4)` 压缩互谱（`[Re_0..3, Im_0..3]`） | **`0`** |
| `Scm/RbdDualStreamStem.x_lag` | `heads.py#L227-L231, L275-L283` | `[B, 4, 21, F]` | `2` 复通道：`[lag_r, lag_sr, lag_i, lag_si]`（线性 + 平方根滞后流） | **`0`**（非持久缓冲 `lag_*`, `lag_weights`） |

> **源码勘误对照注记**：[专题 06 报告第 3.2 节](../../doc/report/06-bridge-proto-sota-report.md#L125) 文字简述中曾将 `lag_in` 误记为 `3`；经逐行核对 [`heads.py#L181, L230, L239, L282`](../../scripts/network_training/neural/models/heads.py#L181) 与 [`diagnostics.json`](../../output/data/topic06-bridge-sota-summary/diagnostics.json#L114-L135) 精确参数账本（`lag_backbone` Stage 1 参数量为 `584`，总计 `51,544`），确认两路前端的真实滞后输入复通道数均为 **`lag_in_channels = 2`**（4 个实通道），且 `SCM`（`168,084`）与 `RBD`（`167,844`）全网唯一 `240` 个参数差仅源于 `depth_in_channels` 的 `5` vs `4`。

---

## 5. 3 维物理相干指示向量 `_coherence_indicators`

在 [`ComplexBridgeProtoNet._encode_features`](../../scripts/network_training/neural/models/complex_bridge_proto_net.py#L899-L903) 中，前端输出的滞后流经训练期 `_PhasePreservingFilterMix` 增广（或干净通路直接使用原始 `x_lag_raw`）后，送入静态无梯度方法 [`_coherence_indicators`](../../scripts/network_training/neural/models/complex_bridge_proto_net.py#L713-L748)，计算三维物理相干指示向量 $c_{\text{ind}} \in \mathbb{R}^{B \times 3}$。

### 5.1 逐维精确数学定义

算法仅读取 `x_lag` 的第 0 复通道（即未压缩的线性空间滞后互谱 `lr = x_lag[:, 0]`, `li = x_lag[:, 2]`，形状均为 `[B, E, F]`），全程在 `with torch.no_grad():` 下执行并 `.detach()`：

1. **维度 0 — 有界宽带对数总功率 `log_energy`（`L721-L722`）**：
   $$\bar{P}_b = \frac{1}{E F}\sum_{l=0}^{E-1}\sum_{f=0}^{F-1}\bigl(\operatorname{lr}_{b, l, f}^2 + \operatorname{li}_{b, l, f}^2\bigr)$$
   $$c_{\text{ind}}[b, 0] = \tanh\!\Bigl(0.25\,\ln\bigl(\bar{P}_b + 1.0\times 10^{-6}\bigr)\Bigr) \in (-1, 1)$$
   用 $\tanh(0.25\ln(\cdot))$ 将跨越数个数量级的对数能量平稳映射至 $[-1, 1]$ 有界区间，既反映样本总体幅度/增广尺度变化，又防止极端异常功率触发下游 sigmoid 门控饱和。

2. **维度 1 — 跨阵元空间滞后相对相干度 `spatial_coh`（`L724-L729`）**：
   当 $E > 1$ 时，取零滞后（$l=0$，阵元自功率均值）与非零滞后（$l=1, \dots, E-1$）的平滑幅值：
   $$A_{b, l, f} = \sqrt{\operatorname{lr}_{b, l, f}^2 + \operatorname{li}_{b, l, f}^2 + 1.0\times 10^{-12}}$$
   $$c_{\text{ind}}[b, 1] = \frac{1}{(E-1)F}\sum_{l=1}^{E-1}\sum_{f=0}^{F-1}\operatorname{clip}\!\left(\frac{A_{b, l, f}}{A_{b, 0, f} + 1.0\times 10^{-8}},\, 0.0,\, 1.0\right) \in [0, 1]$$
   当 $E \le 1$ 时置 `0.0`。物理含义：空间不相关白噪声仅在零滞后 $l=0$ 上叠加正偏置，使 $A_{b,0,f}$ 升高而对 $l \ge 1$ 互相关贡献均值趋零；高信噪比定向波导简正波场在长垂直滞后下仍保持接近于 $1$ 的幅值比，因此 `spatial_coh` 越接近 $1$ 代表阵列空间相干性越强。

3. **维度 2 — 相邻频点共轭相位相干度 `freq_coh`（`L731-L745`）**：
   当 $F > 1$ 时，提取不含零滞后的子滞后向量（若 $E > 1$ 则取 $l \in \{1, \dots, E-1\}$ 以剔除对角自功率噪声偏置；若 $E=1$ 则取 $l=0$），计算相邻频点 $(f-1, f)$ 沿空间滞后轴的归一化 Hermitian 内积模长：
   $$P_{b, f} = \sum_{l}\bigl(\operatorname{lr}_{b, l, f}^2 + \operatorname{li}_{b, l, f}^2\bigr)$$
   $$\text{coh\_r}_{b, f} = \sum_{l}\bigl(\operatorname{lr}_{b, l, f}\operatorname{lr}_{b, l, f-1} + \operatorname{li}_{b, l, f}\operatorname{li}_{b, l, f-1}\bigr), \quad \text{coh\_i}_{b, f} = \sum_{l}\bigl(\operatorname{li}_{b, l, f}\operatorname{lr}_{b, l, f-1} - \operatorname{lr}_{b, l, f}\operatorname{li}_{b, l, f-1}\bigr)$$
   $$c_{\text{ind}}[b, 2] = \frac{1}{F-1}\sum_{f=1}^{F-1}\operatorname{clip}\!\left(\frac{\sqrt{\text{coh\_r}_{b,f}^2 + \text{coh\_i}_{b,f}^2 + 1.0\times 10^{-12}}}{\sqrt{P_{b,f}\, P_{b,f-1} + 1.0\times 10^{-12}} + 1.0\times 10^{-8}},\, 0.0,\, 1.0\right) \in [0, 1]$$
   当 $F \le 1$ 时置 `0.0`。物理上度量相邻频点间空间滞后波阵面的复相干连续性：若频点间无连续频带结构或被随机噪声主导，`freq_coh` 显著下降；而在密集宽带 `mel-64` 频谱或高信噪比干涉条纹区，`freq_coh` 显著更高。

### 5.2 下游自适应物理门控接口

作为停止梯度的观测先验，$c_{\text{ind}}$ 在 `ComplexBridgeProtoNet` 中同时调节四项下游决策门控（参数量极低但决定不同信噪比/频带工况下的权衡）：

| 下游模块 | 源码位置 | 消费表达式 | 物理调节语义 |
| :--- | :--- | :--- | :--- |
| **径向核惩罚门控** (`use_radial_clean`) | `complex_bridge_proto_net.py#L469-L471, L995` | $\gamma_{\text{rad}} = 2\,\sigma(\text{radial\_gate}(c_{\text{ind}}))$ | 根据样本功率与相干度自适应分配径向声压差惩罚权重（初始偏置 `-1.5`，初值 $\gamma_{\text{rad}} \approx 0.365$） |
| **对比度校准阻尼** (`use_striation_product`) | `complex_bridge_proto_net.py#L539-L540, L849-L856` | $\eta = 1 - 0.4\,\sigma(c_{\text{ind}}[0.5, 2.5, 3.0]^\top - 2.2)$ | 当空间/频率相干度极高时适度阻尼评估期对比度拉伸，防止高相干样本过拟合畸变 |
| **条纹乘积核门控** (`use_striation_product`) | `complex_bridge_proto_net.py#L496-L498, L1009` | $\psi = \sigma(\text{psi\_gate}(c_{\text{ind}}))$ | 动态调制条纹原型对数核在总对数似然中的叠加比例（初始偏置 `-0.5`，初值 $\psi \approx 0.378$） |
| **混合 LD 置信门控** (`use_hybrid_ld_readout`) | `complex_bridge_proto_net.py#L525-L527, L1068-L1069` | $w_{\text{ld}} = 0.70\,\rho_{\text{sup}}\,\sigma(\text{ld\_gate}([s_{\max}, 1-H_{\text{norm}}, c_{\text{ind}}]))$ | 联合最大原型相似度、核注意力锐度与信号相干质量动态分配高斯桶读出权重 |

---

## 6. 与参考文献的对照及工程适配边界

| 文献 / 基准 | 原文精确对应 | 本项目工程适配与差异 |
| :--- | :--- | :--- |
| **Niu, Reeves, & Gerstoft (2017)**, *JASA* 142(3), 1176–1188 | **Section II.A, p. 1177, Eqs. (1)–(3)**：单快拍 $\ell_2$ 归一化声压外积构造多快拍 SCM；提取对角线与上三角矩阵实虚部展平为实向量输入 FNN/SVM/RF（**Section IV.B, p. 1183** 多频直接拼接为 $L(L+1)N_f$ 维向量） | 本项目前端继承其“单位范数多快拍 SCM 上三角实虚存储”契约，但**摒弃了破坏空间结构的全展平向量连接**，通过 `ScmDualStreamStem` 还原至二维 `[E, F]` 多基线物理网格与 Toeplitz 空间滞后网格，同时新增 `RbdDualStreamStem` 实现双路由全对称接口 |
| **ComplexRangeCNN 历史基线**（[`complex_cnn.py`](../../scripts/network_training/neural/models/complex_cnn.py)） | 直接对 `[B, 2, P, F]` 执行 `3×3` 卷积并依赖实/虚独立数据集标准化 | `DualStreamStem` + `DATASET_INPUT_NORM = False` 彻底消除了列主序上三角矩阵的换行空间折返伪影与标量 z-score 相位扭曲 |
| **科学边界声明** | — | 双流物理坐标系重排与 `spatial_coh` / `freq_coh` 指示器反映的是水声阵元空间–频率结构先验，**不构成未经跨海区/跨事件实验认证的物理不变量证明**（见[项目架构论文索引](../papers_reference/architecture_papers/README.md#L5-L6)） |

---

## 7. 规范参考文献

1. **Niu, H., Reeves, E., & Gerstoft, P. (2017).** Source localization in an ocean waveguide using supervised machine learning. *The Journal of the Acoustical Society of America (JASA)*, 142(3), 1176–1188. DOI: `10.1121/1.5000165`.（本地 PDF：[Source localization in an ocean waveguide using supervised machine learning.pdf](../papers_reference/architecture_papers/Source%20localization%20in%20an%20ocean%20waveguide%20using%20supervised%20machine%20learning.pdf)；主要参照 Section II.A, p. 1177, Eqs. (1)–(3) 及 Section IV.B, p. 1183）。
2. **SwellEx 工程契约与实证报告**：[`scripts/data_processing/input_contract.py`](../../scripts/data_processing/input_contract.py)、[`doc/guides/data_processing/hdf5-datasets-and-splits.md`](../guides/data_processing/hdf5-datasets-and-splits.md)、[`doc/report/06-bridge-proto-sota-report.md`](../report/06-bridge-proto-sota-report.md)。
