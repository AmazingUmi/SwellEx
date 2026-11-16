# 02. 复值多尺度残差主干网络理论说明

> **适用范围**：[`ComplexBridgeProtoNet`](../../scripts/network_training/neural/models/complex_bridge_proto_net.py) 及其双流复残差干流（`_make_bridge_complex_stream` / `make_compact_complex_stream`）  
> **核心源码锚点**：[`heads.py#L56-L174`](../../scripts/network_training/neural/models/heads.py#L56-L174) / [`#L286-L295`](../../scripts/network_training/neural/models/heads.py#L286-L295)、[`complex_bridge_proto_net.py#L203-L272`](../../scripts/network_training/neural/models/complex_bridge_proto_net.py#L203-L272) / [`#L444-L450`](../../scripts/network_training/neural/models/complex_bridge_proto_net.py#L444-L450) / [`#L750-L753`](../../scripts/network_training/neural/models/complex_bridge_proto_net.py#L750-L753) / [`#L822-L830`](../../scripts/network_training/neural/models/complex_bridge_proto_net.py#L822-L830)

---

## 1. 设计动机与数学背景

经双流物理坐标前端输出的深度–频率流 `x_depth`（`SCM`: `[B, 10, E, F]`；`RBD`: `[B, 8, E, F]`）与空间滞后流 `x_lag`（`[B, 4, E, F]`）均为严格保持水声复相干结构的复数张量。在浅海波导中，第 $m$ 阶与第 $n$ 阶简正波干涉导致的水平波数拍频 $\Delta k_{mn} = k_{rm} - k_{rn}$ 同时编码在复波场的**相位梯度**与**幅度条纹**中。主干特征提取器必须同时满足四项核心设计约束：

1. **复域耦合计算与严密相位保真**：避免将实部与虚部过早拆散为无代数约束的普通实卷积或独立 ReLU 截断（否则会破坏复数乘积的旋转不变性与相位连续性）；
2. **多尺度各向异性感受野**：既需要正方形 `3×3` 核捕捉阵元/滞后–频率交叉局部纹理，又需要沿频率轴延展的 `1×5` 条纹卷积核直接跨越多个频点追踪宽带声强干涉条纹；
3. **跨残差分支等方差合并与受控感受野**：防止多分支残差逐级相加导致的方差指数膨胀，并使空间有效感受野严格小于垂直线列阵阵元数 $E=21$，防止零填充边界记忆绝对通道下标；
4. **全局平移不变与能量尺度保留**：在干流末端通过逐像素模长提取与 `AdaptiveAvgPool2d((1, 1))` 实现对跨 CPA 频移的平移不变聚合，同时保留反映柱面扩展 $1/\sqrt{r}$ 规律的样本间总能量幅值。

---

## 2. 复张量通道约定与核心复值算子

### 2.1 Channel-Split 复张量表示与 `complex_cat`

遵循 Trabelsi et al. (2018, Section 3.1, p. 4) 与 Arjovsky, Shah, & Bengio (2016, Section 4.1, pp. 3–4) 在实数自动微分框架中模拟复运算的标准范式，本仓库将复张量 $Z = Z_r + j Z_i \in \mathbb{C}^{B \times C \times H \times W}$ 存储为沿通道维（`dim=1`）对半分割的四维实张量：

$$X = [Z_r,\, Z_i] \in \mathbb{R}^{B \times 2C \times H \times W}, \qquad Z_r = X[:, :C], \quad Z_i = X[:, C:]$$

当拼接多个复张量 $\{Z^{(1)}, \dots, Z^{(m)}\}$ 时，必须使用 [`complex_cat`](../../scripts/network_training/neural/models/heads.py#L56-L64)：先对每个张量执行 `chunk(2, dim=1)` 分离实虚部，再按 `[Re_1..Re_m, Im_1..Im_m]` 拼接，从而严格维护前一半通道全为实部、后一半通道全为虚部的不变量。

### 2.2 复值二维卷积 `ComplexConv2d`

[`ComplexConv2d`](../../scripts/network_training/neural/models/heads.py#L80-L92) 用一对实值 `nn.Conv2d(C_in, C_out, ...)` 实例表示复卷积核 $W = W_r + j W_i \in \mathbb{C}^{C_{\text{out}} \times C_{\text{in}} \times k_h \times k_w}$。依据复数乘法分配律（Trabelsi et al., 2018, Section 3.2, p. 4, Eqs. (1)–(2)；Arjovsky et al., 2016, Section 4.1, p. 4, Eq. (7)）：

$$W * Z = (W_r * Z_r - W_i * Z_i) + j(W_r * Z_i + W_i * Z_r)$$

对应的实数分块矩阵运算为：

$$\begin{bmatrix} \operatorname{Re}(W * Z) \\ \operatorname{Im}(W * Z) \end{bmatrix} = \begin{bmatrix} W_r & -W_i \\ W_i & W_r \end{bmatrix} * \begin{bmatrix} Z_r \\ Z_i \end{bmatrix}$$

- **参数效率与计算代价**：在 `bias=False` 时，`ComplexConv2d(C_in, C_out, k_h, k_w)` 含 $2 C_{\text{in}} C_{\text{out}} k_h k_w$ 个实数权重参数——恰为同等输入输出实通道数 $2C_{\text{in}} \to 2C_{\text{out}}$ 普通实卷积（$4 C_{\text{in}} C_{\text{out}} k_h k_w$）的 **50%**；前向计算则调用 4 次实卷积（Trabelsi et al., 2018, Section 6.4, p. 17）。
- **与原文初始化策略的差异**：Trabelsi et al. (2018, Section 3.6, pp. 6–7, Eqs. (8)–(10)) 推导了基于瑞利（Rayleigh）分布模长与均匀相位的复权重初始化准则（以及基于半酉矩阵的去相关变体）；本项目因每个卷积分支均紧接复批归一化或复批重归一化以显式重定标特征方差，工程实现上直接复用 PyTorch `nn.Conv2d` 默认 Kaiming 均匀初始化，从而简化无额外约束检查的跨设备可复现性。

### 2.3 保相复激活 `ComplexModReLU`

[`ComplexModReLU`](../../scripts/network_training/neural/models/heads.py#L108-L119) 为每个复通道分配 1 个可学习实偏置 $b_c \in \mathbb{R}$（全零初始化，`shape = [1, C, 1, 1]`），前向激活定义为：

$$|z|_\varepsilon = \sqrt{z_r^2 + z_i^2 + \varepsilon}, \qquad \varepsilon = 1.0 \times 10^{-8}$$

$$\operatorname{ComplexModReLU}(z)_c = \frac{\operatorname{ReLU}\bigl(|z|_\varepsilon + b_c\bigr)}{|z|_\varepsilon + \varepsilon}\, (z_r + j z_i)$$

#### 理论溯源、可微性与复激活选型对比

1. **原文定义与动机（Arjovsky et al., 2016, Section 4.2, p. 4, Eq. (8)）**：Arjovsky 等人在构造酉演化 RNN 时提出 $\sigma_{\text{modReLU}}(z) = \sigma_{\text{ReLU}}(|z|+b)\frac{z}{|z|}$。原文明确指出，直接对复数的实部与虚部分别施加 ReLU 会粗暴改变相位角（*"brutally impacts the phase of a complex number"*），而保留相位对于跨越长步长/多层次存储结构信息至关重要。
2. **非全纯性与实数链式法则可微性（Trabelsi et al., 2018, Section 3.3, p. 4; Section 3.4.1, p. 5, Eq. (3); Appendix Section 6.2–6.3, pp. 16–17, Eqs. (11)–(14)）**：$\operatorname{modReLU}$ 不满足 Cauchy–Riemann 方程（Eqs. (11)–(12)），因而不具备复平面全纯性（holomorphism）；但在实值损失函数 $L$ 下，按 $\mathbb{R}^2 \to \mathbb{R}^2$ 广义复链式法则（Eqs. (13)–(14)）对实部与虚部分别求偏导完全良定义且与 PyTorch 自动微分原生兼容。
3. **为何水声网络放弃 `CReLU` 而采用 `ComplexModReLU`**：Trabelsi et al. (2018, Section 4.1, pp. 8–9, Table 1; Section 6.7, p. 19, Figure 6) 在 CIFAR-10/100 与 SVHN* 图像分类实验上报告 `CReLU`（Eq. (4)）优于 `modReLU` 和 `zReLU`（Eq. (5)），并指出原因可能是前馈图像分类网络需要丢弃部分相位信息以实现四象限符号判别。**然而在 SwellEx-96 被动声纳复互谱与波束声场中，阵元间复相位角本身直接承载了简正波垂直与水平波数干涉相移**。`ComplexModReLU` 在 $|z|_\varepsilon + b_c > 0$ 区域仅用正实比例因子缩放模长、**严格保持复相位 $\theta_z$ 不变**；当学得 $b_c < 0$ 时，在原点周围形成半径 $|b_c|$ 的低幅度噪声死区（Trabelsi et al., 2018, Figure 6c, p. 19），从而实现非相干背景噪声门控与相位保真的统一。
4. **数值工程微调**：源码在平方根内部及分母上均添加 $\varepsilon = 10^{-8}$，消除了 $z \to 0$ 时 $\sqrt{z_r^2+z_i^2}$ 的不可微奇异与除零风险。

---

## 3. 多尺度复残差块 `_BridgeComplexResBlock`

[`_BridgeComplexResBlock`](../../scripts/network_training/neural/models/complex_bridge_proto_net.py#L203-L256)（及其退化固定批归一化原型 [`ComplexMultiScaleResBlock`](../../scripts/network_training/neural/models/heads.py#L122-L173)）采用**三分支并行拓扑 + 等方差合并 + `ComplexModReLU`** 结构：

$$\mathcal{B}_{\text{local}}(X) = \operatorname{Norm}\bigl(\operatorname{ComplexConv2d}_{3\times 3,\, s,\, p=(1,1)}(X)\bigr)$$

$$\mathcal{B}_{\text{freq}}(X) = \operatorname{Norm}\bigl(\operatorname{ComplexConv2d}_{1\times 5,\, s,\, p=(0,2)}(X)\bigr)$$

$$\mathcal{B}_{\text{shortcut}}(X) = \begin{cases} \operatorname{Norm}\bigl(\operatorname{ComplexConv2d}_{1\times 1,\, s,\, p=(0,0)}(X)\bigr), & s \ne (1,1) \text{ 或 } C_{\text{in}} \ne C_{\text{out}}, \\ X, & s = (1,1) \text{ 且 } C_{\text{in}} = C_{\text{out}}. \end{cases}$$

$$Y = \operatorname{ComplexModReLU}\!\left(\frac{\mathcal{B}_{\text{local}}(X) + \mathcal{B}_{\text{freq}}(X) + \mathcal{B}_{\text{shortcut}}(X)}{\sqrt{3}}\right)$$

### 3.1 关键设计细节与数学性质

1. **各向同性与纯频轴双核协同**：`local_branch`（`3×3`）联合提取相邻水听器（或滞后阶）与相邻频点的局部耦合特征；`freq_branch`（`1×5`）在零空间跨越（空间核高 `1`）下沿频率轴延展，等价于宽带波导干涉条纹一维频域滤波器，专门对准 $\mathrm{d}I/\mathrm{d}f$ 频率周期调制结构。
2. **任意整数空间/频点尺寸下的三分支严格对齐**：对于任意输入网格尺寸 $(H, W)$ 与下采样步幅 $s = (s_h, s_w) \in \{(1,1), (2,2), (1,2)\}$，三个分支在 `padding` 配合下的输出尺寸严格相等（无裁剪或补零错位风险）：
   - 当 $s_h = 2$ 时，高度输出均为 $\lfloor (H + 2 - 3)/2 \rfloor + 1 = \lfloor (H - 1)/2 \rfloor + 1 = \lceil H/2 \rceil$（`3×3` `p=1`、`1×5` `p=0`、`1×1` `p=0` 完全一致）；
   - 当 $s_w = 2$ 时，宽度输出均为 $\lfloor (W + 4 - 5)/2 \rfloor + 1 = \lfloor (W - 1)/2 \rfloor + 1 = \lceil W/2 \rceil$（`3×3` `p=1`、`1×5` `p=2`、`1×1` `p=0` 完全一致）。
3. **`1/sqrt(3)` 等方差缩放原理（`L206, L255`）**：由于三分支末端均经归一化层输出近似零均值、单位方差的复特征，若不加缩放直接相加，假设分支间近似不相关，输出方差将变为 $3\sigma^2$；连续经过 4 个残差阶段后方差将按 $3^4 = 81$ 倍放大，从而使激活值大幅偏离 `ComplexModReLU` 的零中心偏置工作区。乘以 `inv_sqrt3` $= 1/\sqrt{3} \approx 0.57735$ 保证合并张量方差维持在 $\operatorname{Var}\!\bigl(\frac{1}{\sqrt{3}}\sum_{k=1}^3 Z_k\bigr) \approx \frac{1}{3}(3\sigma^2) = \sigma^2$。
4. **归一化接口切换（`use_batch_renorm`）**：当 `use_batch_renorm = True` 时，三个分支的 `Norm` 层为 `_ComplexBatchRenorm2d(out_channels)`（[`complex_bridge_proto_net.py#L190-L200`](../../scripts/network_training/neural/models/complex_bridge_proto_net.py#L190-L200)）；当置 `False` 时，切换为 `ComplexBatchNorm2d(out_channels)`（[`heads.py#L95-L105`](../../scripts/network_training/neural/models/heads.py#L95-L105)），此时与 [`ComplexMultiScaleResBlock`](../../scripts/network_training/neural/models/heads.py#L122-L173) 逐位同构。两者可训练参数量严格相等（均仅含实/虚仿射参数 `weight` 与 `bias`，共 $4 C_{\text{out}}$ 个参数），区别仅在于批统计量重归一化逻辑（详见[理论文档 04](04-batch-renormalization-and-clean-stats.md)）。这亦不同于 Trabelsi et al. (2018, Section 3.5, pp. 5–6, Eqs. (6)–(7)) 需计算 $2\times 2$ 实虚协方差逆平方根矩阵 $V^{-1/2}$ 的复批归一化——在小批量（如 `bs=16` 或 `12.5%` 仅 7 窗的尾批）下，实虚独立批重归一化完全避免了 $2\times 2$ 样本协方差矩阵接近奇异引起的 `NaN` 风险。

---

## 4. 四阶段通道金字塔与全局模态向量提取

### 4.1 四阶段拓扑与渐进式步幅配置

[`_make_bridge_complex_stream`](../../scripts/network_training/neural/models/complex_bridge_proto_net.py#L259-L272)（与 [`make_compact_complex_stream`](../../scripts/network_training/neural/models/heads.py#L286-L295) 同构）为 `depth_backbone` 与 `lag_backbone` 各自构建由 4 个 `_BridgeComplexResBlock` 组成的紧凑金字塔（默认基通道数 `base_channels = c = 16`）：

- 通道递增序列：$C_{\text{in}} \to h_1 = \max(1, \lfloor c/2 \rfloor) = 8 \to h_2 = c = 16 \to h_3 = 2c = 32 \to h_3 = 32$；
- 步幅降采样序列：`(1, 1) -> (2, 2) -> (2, 2) -> (1, 2)`。

| 阶段 | 输入复通道 $\to$ 输出复通道 | 步幅 $(s_h, s_w)$ | 空间维演进 ($E=21$) | 频点维演进 ($F=22 / 64$) | `SCM depth` 参数量 | `RBD depth` 参数量 | `lag` 参数量 (`SCM`/`RBD`) | 关键结构功能 |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| **Stage 1** | `C_in -> 8` | `(1, 1)` | `21 -> 21` | `22 -> 22` / `64 -> 64` | `1,304` (`C_in=5`) | `1,064` (`C_in=4`) | `584` (`C_in=2`) | **100% 保留原始阵元/滞后与频率分辨率**；输出 `z_d0, z_l0` 供给条纹分支 |
| **Stage 2** | `8 -> 16` | `(2, 2)` | `21 -> 11` | `22 -> 11` / `64 -> 32` | `4,048` | `4,048` | `4,048` | 首次空间–频率联合降采样，通道倍增至 `16` |
| **Stage 3** | `16 -> 32` | `(2, 2)` | `11 -> 6` | `11 -> 6` / `32 -> 16` | `15,776` | `15,776` | `15,776` | 二次空间–频率降采样，通道倍增至 `32` |
| **Stage 4** | `32 -> 32` | `(1, 2)` | `6 -> 6` | `6 -> 3` / `16 -> 8` | `31,136` | `31,136` | `31,136` | 保持空间深度/滞后分辨率 `6` 不变，仅频轴再折半 |
| **合计** | `C_in -> 32` | 总步幅 `(4, 8)` | `21 -> 6` | `22 -> 3` / `64 -> 8` | **`52,264`** | **`52,024`** | **`51,544`** | 双流主干总计：`SCM` **`103,808`** / `RBD` **`103,568`**（差 `240`） |

> **参数量精确校验**：Stage 1 的参数差 `1,304 - 1,064 = 240` 恰好等于 `1` 个输入复通道经 `3×3`、`1×5` 与 `1×1` 三个无偏置复卷积映射到 `8` 个输出复通道的增量：$2 \times 8 \times (9 + 5 + 1) = 240$。全网 `ComplexBridgeProtoNet (Full)` 总参数量为 `168,084`（`SCM`）/ `167,844`（`RBD`），主干双流占总参数约 `61.76%`（见 [`diagnostics.json`](../../output/data/topic06-bridge-sota-summary/diagnostics.json#L114-L135)）。

### 4.2 理论感受野边界检验

设单阶段卷积核最大半跨度为 $\Delta_r = \frac{k - 1}{2}$（每层 `local_branch` 空间跨度 $k_h=3 \Rightarrow \Delta_{r,h}=1$；`freq_branch` 频轴跨度 $k_w=5 \Rightarrow \Delta_{r,w}=2$），第 $t$ 阶段累积输入步幅为 $S_t = \prod_{i < t} s_i$：

- **空间（深度 / 滞后）轴**：累计步幅 $S_{1..4} = (1, 1, 2, 4)$，总理论感受野为：
  $$\mathrm{RF}_h = 1 + 2\sum_{t=1}^4 \Delta_{r,h} S_t = 1 + 2(1 + 1 + 2 + 4) = 17 < E = 21$$
  空间有效感受野严格小于阵元总数 `21`，有效防止边界卷积核通过零填充轮廓死记硬背绝对阵元编号。
- **频率轴**：累计步幅 $S_{1..4} = (1, 1, 2, 4)$（因 Stage 4 的步幅 `2` 作用于输出端），总理论感受野为：
  $$\mathrm{RF}_w = 1 + 2\sum_{t=1}^4 \Delta_{r,w} S_t = 1 + 4(1 + 1 + 2 + 4) = 33$$
  对窄带 `F=22` 覆盖全频带跨频干涉关系，对宽带 `mel-64`（`F=64`）覆盖约半频带连续条纹片段。

### 4.3 双流合并与 `AdaptiveAvgPool2d((1, 1))` 非负模态向量提取

在 [`ComplexBridgeProtoNet._encode_stream_pass`](../../scripts/network_training/neural/models/complex_bridge_proto_net.py#L822-L829) 中，两路末端复特征图并行通过：

1. **多流复通道拼接（`L825`）**：
   $$Z_{\text{complex}} = \operatorname{complex\_cat}\bigl([Z_{d,\text{final}},\, Z_{l,\text{final}}]\bigr) \in \mathbb{R}^{B \times 128 \times 6 \times F_4}$$
   即 $4c = 64$ 个复通道（前 64 实通道、后 64 虚通道）。
2. **逐点复模长解调（`L826-L827`）**：
   $$M_{b, c, u, v} = \sqrt{Z_{r, b, c, u, v}^2 + Z_{i, b, c, u, v}^2 + 1.0 \times 10^{-8}} \in \mathbb{R}_{>0}^{B \times 64 \times 6 \times F_4}$$
3. **全局平均池化（`L828`）**：
   $$h_{\text{raw}} = \operatorname{Flatten}\Bigl(\operatorname{AdaptiveAvgPool2d}\bigl((1, 1)\bigr)(M)\Bigr) \in \mathbb{R}_{>0}^{B \times 64}$$

**关键设计机理**：
- **先求模长后全局池化（避免复相消干涉）**：不同于 Trabelsi et al. (2018, Section 4.1, p. 9) 在实数分类头前直接全局池化或展平线性映射，波导不同深度与频点处的局部复相位可能呈周期性正负振荡；先计算复模长 $M$ 再执行 `AdaptiveAvgPool2d((1, 1))`，保证了正交相位特征在空间–频率聚集时不会被代数抵消，同时获得了对跨 CPA 地形频移与多普勒/航向频谱倾斜的平移不变性。
- **保留样本间 $1/\sqrt{r}$ 能量尺度**：因全主干除归一化层外均为齐次缩放与相位旋转，最终非负模态向量 $h_{\text{raw}}$ 的整体幅值保留了与原始传播能量相对应的相对幅度尺度，使 [`ComplexBridgeProtoNet`](../../scripts/network_training/neural/models/complex_bridge_proto_net.py#L829) 得以紧随其后提取标量对数声压级径向坐标 $u = \frac{1}{2}\ln(\operatorname{mean}(h_{\text{raw}}^2) + 10^{-8})$（详见[理论文档 06](06-prototype-kernel-radial-and-rnc-loss.md)）与通道对比度系数 $v_{\text{cur}}$（详见[理论文档 05](05-striation-conformer-and-contrast-calibration.md)）。

---

## 5. 与参考文献的对照及工程适配总结

| 机制组件 | 参考论文精确位置与原型设计 | 本项目架构适配与关键差异 |
| :--- | :--- | :--- |
| **复值二维卷积** (`ComplexConv2d`) | **Trabelsi et al. (2018)**, *ICLR*：Section 3.1–3.2 (p. 4, Eqs. (1)–(2))；Section 6.4 (p. 17) | 100% 沿用实/虚通道分割复卷积规则；以独立批重归一化 + PyTorch 默认初始化替代原文 Section 3.6 的瑞利/半酉复初始化 |
| **复值残差网络** (`_BridgeComplexResBlock` & 4-stage 流) | **Trabelsi et al. (2018)**, *ICLR*：Section 3.7 (pp. 7–8, Figure 1b, p. 15) 3 阶段 `3×3` 残差网；**Yang et al. (2025, `ADCRN`)** *JASA* 158(4), 3017–3035（**未附本地 PDF**，付费出版物，仅作水声复残差先行实践背景参照） | 从原文单尺度 `3×3` 演进为双流 `3×3 + 1×5 + 1×1` 三分支多尺度复残差，新增 **`1/sqrt(3)` 等方差缩放**，且 4 阶段通道配置 `8->16->32->32` 保持紧凑总容（`~103.8k` 双流参数）以适配小样本监督密度 |
| **复激活函数** (`ComplexModReLU`) | **Arjovsky, Shah, & Bengio (2016)**, *ICML*：Section 4.2 (p. 4, Eq. (8))；**Trabelsi et al. (2018)**：Section 3.3–3.4.1 (pp. 4–5, Eq. (3))、Section 6.2–6.3 (pp. 16–17) | 原文在 RNN 中引入以防复状态相位破坏，而 Trabelsi 在图像分类中改用 `CReLU`；本项目因水声波导干涉相位敏感性坚持采用保相 `ComplexModReLU`，并在根号内和分母上加入 $10^{-8}$ 数值稳健常数 |
| **独立通道批归一化 / 重归一化** | **Trabelsi et al. (2018)**：Section 3.5 (pp. 5–6, Eqs. (6)–(7)) $2\times 2$ 复协方差白化 vs `NCBN` (Table 2, p. 8; Section 6.6, p. 18) | 项目采用实/虚独立批归一化/批重归一化（含 `200` 步渐进预热），规避了小样本 `bs=16` 或极小尾批下 $2\times 2$ 样本协方差矩阵求逆的病态风险 |

---

## 6. 规范参考文献

1. **Trabelsi, C., Bilaniuk, O., Zhang, Y., Serdyuk, D., Subramanian, S., Santos, J. F., Mehri, S., Rostamzadeh, N., Bengio, Y., & Pal, C. J. (2018).** Deep complex networks. *International Conference on Learning Representations (ICLR 2018)* (`arXiv:1705.09792v4`).（本地 PDF：[Deep Complex Networks.pdf](../papers_reference/architecture_papers/Deep%20Complex%20Networks.pdf)；主要参照 Section 3.1–3.7, pp. 4–8, Eqs. (1)–(10); Section 4.1, pp. 8–9, Tables 1–2; Section 6.2–6.7, pp. 15–19, Eqs. (11)–(14)）。
2. **Arjovsky, M., Shah, A., & Bengio, Y. (2016).** Unitary evolution recurrent neural networks. *Proceedings of the 33rd International Conference on Machine Learning (ICML 2016)*, JMLR: W&CP Vol. 48 (`arXiv:1511.06464v4`).（本地 PDF：[Unitary Evolution Recurrent Neural Networks.pdf](../papers_reference/architecture_papers/Unitary%20Evolution%20Recurrent%20Neural%20Networks.pdf)；主要参照 Section 4.1–4.2, pp. 3–4, Eqs. (7)–(8)）。
3. **Yang, L., Wu, Z., Jiang, L., & Duan, Y. (2025).** Underwater source localization via active deep complex residual network in a shallow-water waveguide. *The Journal of the Acoustical Society of America (JASA)*, 158(4), 3017–3035. DOI: `10.1121/10.0039579`.（**未附本地 PDF**，付费出版物，仅作水声复残差先行实践背景参照）。
4. **SwellEx 源码与专题报告**：[`scripts/network_training/neural/models/heads.py`](../../scripts/network_training/neural/models/heads.py)、[`scripts/network_training/neural/models/complex_bridge_proto_net.py`](../../scripts/network_training/neural/models/complex_bridge_proto_net.py)、[`output/data/topic06-bridge-sota-summary/diagnostics.json`](../../output/data/topic06-bridge-sota-summary/diagnostics.json)、[`doc/report/06-bridge-proto-sota-report.md`](../report/06-bridge-proto-sota-report.md)。
