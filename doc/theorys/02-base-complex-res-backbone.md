# 02. 多尺度复值残差编码器（MCRE）

> **论文写作速查卡（Multiscale Complex Residual Encoder, MCRE）**
>
> | 维度 | 核心内容 |
> | :--- | :--- |
> | **规范中英术语** | 多尺度复值残差编码器（*Multiscale Complex Residual Encoder*, **MCRE**）；所属基座 **`CPK-Base`**，在 **`CPK-Net`** 与 **`CPK-Base`** 间 100% 共享 |
> | **一句话核心机制** | 采用实虚通道分割复值二维卷积、保相模长修正激活（`ModReLU`）与三分支（$3\times 3 + 1\times 5 + 1\times 1$）$1/\sqrt{3}$ 等方差多尺度复残差金字塔，独立编码深度流与空间滞后流，并在末端先逐点解调复模长再全局平均池化，输出保留由柱面扩展信噪比衰减（$\mathrm{SNR}(r) \propto r^{-1}$）调制的非对角相干互谱与空间相干模态激活能量尺度的 64 维非负模态幅值向量 $\mathbf{h}$ |
> | **关键参数与实证速查** | 基础复通道 $C=16$，四阶段通道金字塔 `8 -> 16 -> 32 -> 32`，步幅 `(1,1) -> (2,2) -> (2,2) -> (1,2)`；双流主干总参数量 **`103,808`（`SCM`）/ `103,568`（`RBD`）**，占 `CPK-Net` 全网（`168,084` / `167,844`）约 **`61.76%`**；唯一 `240` 参数差精确满足 $2\times 8\times (9+5+1)=240$；复卷积参数量为同等实卷积的 **`50%`**；理论感受野 $\mathrm{RF}_h = 17 < M = 21$、$\mathrm{RF}_w = 33$；与 `SC-BRN`（实虚解耦批重归一化）零额外参数无缝衔接；相对逐样本组归一化一维主干，`MCRE` 在 `CPK-Base` 下使 `SCM Q1–Q4` 于 `100% / 12.5%` 分别降错 `-5.15 m` / `-6.91 m` |
> | **审稿边界红线** | ① 在水声复波场中采用保相 `ModReLU` 而非图像分类常见的 `CReLU`，理由在于跨阵元复相位直接承载简正波波数干涉信息；② 采用实虚独立归一化/重归一化替代 $2\times 2$ 复协方差白化，系工程上规避极小批量下协方差矩阵奇异的稳健折中，不假定实部与虚部完全统计独立；③ 纯 `MCRE` 配合标准复批归一化在极稀疏小批量（`bs=16`）下存在统计噪声回退，须由 `SC-BRN` 闭环修复 |

```mermaid
flowchart TD
    XD["深度-频率流 X_dep (C_d x M x F)"] --> D1["深度干流 Stage 1: C_d -> 8, 步幅 (1,1), 网格 21 x F"]
    XL["Toeplitz 空间滞后流 X_lag (C_l=2 x M x F)"] --> L1["滞后干流 Stage 1: 2 -> 8, 步幅 (1,1), 网格 21 x F"]
    D1 --> Z1["首阶段全频复特征拼接 Z^(1) (16 复通道, 21 x F) -> 供给 CIPK"]
    L1 --> Z1
    D1 --> D2["深度干流 Stage 2-4: 8 -> 16 -> 32 -> 32, 步幅 (2,2),(2,2),(1,2)"]
    L1 --> L2["滞后干流 Stage 2-4: 8 -> 16 -> 32 -> 32, 步幅 (2,2),(2,2),(1,2)"]
    subgraph Block["单级多尺度复残差块 (归一化层无缝切换标准复批归一化 / SC-BRN)"]
        direction LR
        B1["局部核 3x3 复卷积 + 归一化"] --> SUM["等方差合并: (B_local + B_freq + B_shortcut) / sqrt(3)"]
        B2["频轴核 1x5 复卷积 + 归一化"] --> SUM
        B3["1x1 复卷积或恒等捷径"] --> SUM
        SUM --> ACT["保相 ModReLU 激活"]
    end
    D2 --> CAT["双流末端复通道拼接 (64 复通道, 6 x F_4)"]
    L2 --> CAT
    CAT --> MOD["逐点复模长解调 |Z| = sqrt(Re^2 + Im^2 + eps)"]
    MOD --> GAP["二维全局平均池化 -> 非负模态幅值向量 h (64 维)"]
    GAP --> OUT["输出至方向超球面映射 z、URK 径向坐标 u 与 CIPK 对比度校准"]
```

---

## 1. 设计动机与水声物理/统计直觉

经双流深度–空间滞后前端构造的深度流 $\mathbf{X}_{\mathrm{dep}}$（`SCM`: $C_d=5$；`RBD`: $C_d=4$）与空间滞后流 $\mathbf{X}_{\mathrm{lag}}$（$C_l=2$）均为严格保持水声复相干结构的二维物理场张量。在浅海波导中，第 $m$ 阶与第 $n$ 阶简正波干涉形成的水平波数拍频 $\Delta k_{mn} = k_{rm} - k_{rn}$ 同时编码在复波场的**相位梯度**与**跨频幅度条纹**中。作为 `CPK-Base` 与 `CPK-Net` 的共享核心特征提取器，多尺度复值残差编码器（**MCRE**）围绕四项物理与统计原则构建：

1. **复域代数耦合与严密相位保真**：避免将实部与虚部过早拆散为无复乘法约束的普通实值卷积或独立实数 ReLU 截断，以维护波导复波场的旋转协变性与跨阵元相位连续性。
2. **各向异性多尺度感受野协同**：同时并行部署局部 $3\times 3$ 复卷积核（捕捉相邻阵元/滞后阶与相邻频点的局部耦合纹理）与沿频率轴延展的 $1\times 5$ 纯频轴复卷积核（在零空间跨越下直接追踪宽带波导干涉条纹的频率调制 $\mathrm{d}I/\mathrm{d}f$）。
3. **跨分支方差守恒与受控空间感受野**：对三分支残差施以 $1/\sqrt{3}$ 缩放，避免四级残差堆叠引发的方差指数膨胀；同时将垂直空间轴总理论感受野严格约束在阵元总数 $M=21$ 以内，防止边界卷积核借助零填充轮廓死记硬背绝对阵元编号。
4. **平移不变解调与相干模态激活能量尺度保留**：在干流末端先逐点计算复模长、再执行二维全局平均池化，一方面消除周期振荡复相位在空间–频率聚合时的代数相消干涉，获得对跨最接近点（CPA）频移的平移不变性；另一方面借助批归一化/重归一化保留由柱面扩展信噪比衰减（$\mathrm{SNR}(r) \propto r^{-1}$）调制的跨样本非对角相干互谱与空间相干模态激活能量尺度，为下游方向嵌入、径向幅值核（`URK`）与对比度校准（`CIPK`）提供无损幅值信息。

---

## 2. 数学形式化与理论性质分析

### 2.1 实虚分割复张量表示与复拼接不变量

遵循 Deep Complex Networks（Trabelsi et al., 2018, Section 3.1, p. 4）与 Unitary Evolution RNN（Arjovsky, Shah, & Bengio, 2016, Section 4.1, pp. 3–4）在实数自动微分体系中表达复运算的标准范式，任意 $C$ 通道二维复特征图 $\mathbf{Z} = \mathbf{Z}_r + \mathrm{j}\,\mathbf{Z}_i \in \mathbb{C}^{B \times C \times H \times W}$ 均沿通道维对半存储为实虚分割张量：

$$\mathbf{U} = \bigl[\mathbf{Z}_r,\; \mathbf{Z}_i\bigr] \in \mathbb{R}^{B \times 2C \times H \times W}.$$

当沿通道维拼接多个复张量 $\{\mathbf{Z}^{(1)}, \dots, \mathbf{Z}^{(K)}\}$ 时，必须先分离各张量的实部与虚部，再按 $\bigl[\mathbf{Z}^{(1)}_r, \dots, \mathbf{Z}^{(K)}_r,\; \mathbf{Z}^{(1)}_i, \dots, \mathbf{Z}^{(K)}_i\bigr]$ 的顺序重组，从而在全网任意位置严格维持“前半通道全实部、后半通道全虚部”的结构不变量。

### 2.2 复值二维卷积算子与 `50%` 参数效率

设复卷积核为 $\mathbf{W} = \mathbf{W}_r + \mathrm{j}\,\mathbf{W}_i \in \mathbb{C}^{C_{\mathrm{out}} \times C_{\mathrm{in}} \times k_h \times k_w}$。依据复数乘法分配律（Trabelsi et al., 2018, Section 3.2, p. 4, Eqs. (1)–(2)；Arjovsky et al., 2016, Section 4.1, p. 4, Eq. (7)），二维复卷积定义为：

$$\mathbf{W} * \mathbf{Z} = (\mathbf{W}_r * \mathbf{Z}_r - \mathbf{W}_i * \mathbf{Z}_i) + \mathrm{j}\,(\mathbf{W}_r * \mathbf{Z}_i + \mathbf{W}_i * \mathbf{Z}_r),$$

其等价实数分块线性算子形式为：

$$\begin{bmatrix} \operatorname{Re}(\mathbf{W} * \mathbf{Z}) \\ \operatorname{Im}(\mathbf{W} * \mathbf{Z}) \end{bmatrix} = \begin{bmatrix} \mathbf{W}_r & -\mathbf{W}_i \\ \mathbf{W}_i & \mathbf{W}_r \end{bmatrix} * \begin{bmatrix} \mathbf{Z}_r \\ \mathbf{Z}_i \end{bmatrix}.$$

- **`50%` 参数效率**：在无偏置配置下，从 $C_{\mathrm{in}}$ 到 $C_{\mathrm{out}}$ 个复通道的复卷积包含 $2 C_{\mathrm{in}} C_{\mathrm{out}} k_h k_w$ 个实数权重参数，恰好为同等实通道规模（$2C_{\mathrm{in}} \to 2C_{\mathrm{out}}$）普通二维实卷积（$4 C_{\mathrm{in}} C_{\mathrm{out}} k_h k_w$）的 **`50%`**，同时前向调用 4 次实卷积完成复域相位–幅度耦合（Trabelsi et al., 2018, Section 6.4, p. 17）。
- **权重初始化与方差重定标**：不同于 Trabelsi et al. (2018, Section 3.6, pp. 6–7, Eqs. (8)–(10)) 依赖瑞利（Rayleigh）模长与半酉约束的复初始化，本编码器中每个复卷积分支均紧接复归一化层以显式重定标特征方差，因此直接采用标准 Kaiming 均匀初始化即可确保跨随机种子的稳健收敛。

### 2.3 保相模长修正激活（`ModReLU`）与水声相位保真优势

对第 $c$ 个复通道分配唯一可学习实偏置 $b_c \in \mathbb{R}$（全零初始化），保相模长修正激活定义为（Arjovsky et al., 2016, Section 4.2, p. 4, Eq. (8)）：

$$|z|_{\varepsilon} = \sqrt{z_r^2 + z_i^2 + \varepsilon}, \qquad \varepsilon = 1.0 \times 10^{-8},$$

$$\operatorname{ModReLU}(z)_c = \frac{\operatorname{ReLU}\bigl(|z|_{\varepsilon} + b_c\bigr)}{|z|_{\varepsilon} + \varepsilon}\,(z_r + \mathrm{j}\,z_i).$$

该激活函数在水声复网络中具备三项核心理论性质：

1. **广义实链式法则可微性与数值奇异规避**：如 Trabelsi et al. (2018, Section 3.3–3.4.1, pp. 4–5, Eq. (3); Appendix Section 6.2–6.3, pp. 16–17, Eqs. (11)–(14)) 所证，$\operatorname{ModReLU}$ 不满足 Cauchy–Riemann 方程，因而不具备复变函数全纯性；但在实值损失函数下，按 $\mathbb{R}^2 \to \mathbb{R}^2$ 广义 Wirtinger / 实偏导链式法则完全良定义。在平方根内与分母同时加入 $\varepsilon = 10^{-8}$，消除了 $z \to 0$ 时的梯度奇异与除零风险。
2. **相对 `CReLU` 的水声相位保真优势**：Arjovsky et al. (2016, p. 4) 指出，对实虚部分别施加 ReLU（即 `CReLU`）会粗暴改变复数相位角（*"brutally impacts the phase of a complex number"*）。尽管 Trabelsi et al. (2018, Section 4.1, pp. 8–9, Table 1; Section 6.7, p. 19, Fig. 6) 在自然图像分类上发现 `CReLU` 优于 `ModReLU`——其根源在于自然图像分类允许丢弃部分相位信息以换取象限符号判别——但在浅海被动声纳复互谱与波束声场中，**复相位角本身直接编码了简正波垂直与水平波数干涉相移**。
3. **非相干噪声死区门控**：在 $|z|_{\varepsilon} + b_c > 0$ 的有效激活区，$\operatorname{ModReLU}$ 仅乘以严格正实标量，**保持复相位角 $\arg(z)$ 绝对零畸变**；当训练学得负偏置 $b_c < 0$ 时，原点周围形成半径 $|b_c|$ 的低幅死区（Trabelsi et al., 2018, Fig. 6c, p. 19），在保留相干主信号相位的同时自动截断低能量随机背景噪声。

### 2.4 三分支多尺度复残差块：方差守恒与任意尺寸对齐定理

单级多尺度复残差块采用**三分支并行拓扑 + $1/\sqrt{3}$ 等方差合并 + `ModReLU`** 结构。给定输入复张量 $\mathbf{Z}$、步幅 $\mathbf{s} = (s_h, s_w)$ 与输入/输出复通道 $(C_{\mathrm{in}}, C_{\mathrm{out}})$：

$$\mathcal{B}_{\mathrm{local}}(\mathbf{Z}) = \operatorname{Norm}\!\bigl(\operatorname{CConv}_{3\times 3,\,\mathbf{s},\,p=(1,1)}(\mathbf{Z})\bigr),$$

$$\mathcal{B}_{\mathrm{freq}}(\mathbf{Z}) = \operatorname{Norm}\!\bigl(\operatorname{CConv}_{1\times 5,\,\mathbf{s},\,p=(0,2)}(\mathbf{Z})\bigr),$$

$$\mathcal{B}_{\mathrm{shortcut}}(\mathbf{Z}) = \begin{cases} \operatorname{Norm}\!\bigl(\operatorname{CConv}_{1\times 1,\,\mathbf{s},\,p=(0,0)}(\mathbf{Z})\bigr), & \mathbf{s} \ne (1,1)\ \text{或}\ C_{\mathrm{in}} \ne C_{\mathrm{out}}, \\ \mathbf{Z}, & \mathbf{s} = (1,1)\ \text{且}\ C_{\mathrm{in}} = C_{\mathrm{out}}, \end{cases}$$

$$\mathbf{Z}_{\mathrm{out}} = \operatorname{ModReLU}\!\left(\frac{\mathcal{B}_{\mathrm{local}}(\mathbf{Z}) + \mathcal{B}_{\mathrm{freq}}(\mathbf{Z}) + \mathcal{B}_{\mathrm{shortcut}}(\mathbf{Z})}{\sqrt{3}}\right).$$

**定理 2.1（三分支 $1/\sqrt{3}$ 方差守恒）**：设三个并行残差分支经归一化后输出近似零均值、各同方差 $\sigma^2$ 且彼此弱相关的复特征 $\mathbf{U}_1, \mathbf{U}_2, \mathbf{U}_3$。若直接叠加而不施加缩放，单级输出方差为 $3\sigma^2$，连续通过 4 级残差金字塔后方差将按 $3^4 = 81$ 倍急剧膨胀，使输入幅值严重偏离 `ModReLU` 的零中心偏置工作区。引入归一化因子 $1/\sqrt{3}$ 后，单级合并方差满足：

$$\operatorname{Var}\!\left(\frac{\mathbf{U}_1 + \mathbf{U}_2 + \mathbf{U}_3}{\sqrt{3}}\right) = \frac{1}{3}\sum_{k=1}^{3}\operatorname{Var}(\mathbf{U}_k) + \frac{2}{3}\sum_{1 \le i < j \le 3}\operatorname{Cov}(\mathbf{U}_i, \mathbf{U}_j) \approx \sigma^2,$$

从而在全 4 级深度上维持近似恒定的幅值统计尺度。

**定理 2.2（任意整数输入尺寸下的三分支严格输出对齐）**：对任意正整数网格尺寸 $(H, W) \in \mathbb{Z}_{>0}^2$ 与步幅 $\mathbf{s} = (s_h, s_w) \in \{(1,1), (2,2), (1,2)\}$，三个卷积分支的输出空间–频率尺寸严格相等：
- 当 $s_h = 1$ 时，$3\times 3$（$p_h=1$）、$1\times 5$（$p_h=0$）与 $1\times 1$（$p_h=0$）的高度输出均为 $H$；当 $s_h = 2$ 时，三者高度输出依次为 $\lfloor (H + 2 - 3)/2 \rfloor + 1$、$\lfloor (H - 1)/2 \rfloor + 1$、$\lfloor (H - 1)/2 \rfloor + 1$，恒同等于 $\lceil H/2 \rceil$。
- 当 $s_w = 1$ 时，三者宽度输出均为 $W$；当 $s_w = 2$ 时，三者宽度输出依次为 $\lfloor (W + 2 - 3)/2 \rfloor + 1$、$\lfloor (W + 4 - 5)/2 \rfloor + 1$、$\lfloor (W - 1)/2 \rfloor + 1$，恒同等于 $\lceil W/2 \rceil$。

因此，无论面对奇数阵元 $M=21$ 还是偶数/质数频点数 $F \in \{22, 23, 64\}$，三分支残差相加均无需裁剪或额外补零对齐。

**与 `SC-BRN` 的零额外参数归一化接口**：上述算子中的归一化层 $\operatorname{Norm}(\cdot)$ 在 `CPK-Base` 中采用实虚解耦标准二维批归一化，在完整 `CPK-Net` 中无缝切换为实虚解耦批重归一化（**`SC-BRN`**）。两种归一化层均仅包含实部与虚部各自的仿射缩放和平移参数（每层 $4 C_{\mathrm{out}}$ 个可训练参数），**参数量严格相等（差值为 `0`）**；两者均放弃了 Trabelsi et al. (2018, Section 3.5, pp. 5–6, Eqs. (6)–(7)) 中需对 $2\times 2$ 实虚协方差矩阵求逆平方根 $\mathbf{V}^{-1/2}$ 的复白化方案，从而在极稀疏小批量或极小尾批（如仅 7–17 个训练窗）条件下彻底杜绝协方差矩阵近奇异引发的数值发散。

### 2.5 四阶段通道金字塔与精确参数账本

以基础复通道 $C = 16$ 为基准，深度干流与滞后干流各自堆叠 4 个多尺度复残差块，复通道序列遵循 $C_{\mathrm{in}} \to \max(1, \lfloor C/2 \rfloor) = 8 \to C = 16 \to 2C = 32 \to 2C = 32$，步幅序列锁定为 $(1,1) \to (2,2) \to (2,2) \to (1,2)$（表 2-1）。

| 阶段 | 复通道演进 | 步幅 $(s_h, s_w)$ | 空间维演进 ($M=21$) | 频点维演进 ($F=22 / 64$) | `SCM` 深度流参数 | `RBD` 深度流参数 | 滞后流参数（双路同） | 核心结构职能 |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| **Stage 1** | $C_{\mathrm{in}} \to 8$ | $(1, 1)$ | `21 -> 21` | `22 -> 22` / `64 -> 64` | `1,304` ($C_d=5$) | `1,064` ($C_d=4$) | `584` ($C_l=2$) | 100% 保留原始阵元/滞后与频率分辨率；双流拼接输出首阶段全频复特征 $\mathbf{Z}^{(1)} \in \mathbb{C}^{16 \times M \times F}$ 供给 `CIPK` |
| **Stage 2** | `8 -> 16` | $(2, 2)$ | `21 -> 11` | `22 -> 11` / `64 -> 32` | `4,048` | `4,048` | `4,048` | 首次空间–频率联合降采样，复通道倍增至 `16` |
| **Stage 3** | `16 -> 32` | $(2, 2)$ | `11 -> 6` | `11 -> 6` / `32 -> 16` | `15,776` | `15,776` | `15,776` | 二次空间–频率联合降采样，复通道倍增至 `32` |
| **Stage 4** | `32 -> 32` | $(1, 2)$ | `6 -> 6` | `6 -> 3` / `16 -> 8` | `31,136` | `31,136` | `31,136` | 维持垂直空间分辨率 `6` 不变，仅沿频率轴再折半 |
| **合计** | $C_{\mathrm{in}} \to 32$ | 总步幅 `(4, 8)` | `21 -> 6` | `22 -> 3` / `64 -> 8` | **`52,264`** | **`52,024`** | **`51,544`** | 双流总计 **`103,808`（`SCM`） / `103,568`（`RBD`）**，差值 **`240`** |

**双路由唯一 `240` 参数差精确校验**：深度干流 Stage 1 的参数差 `1,304 - 1,064 = 240` 精确对应 `1` 个额外输入复通道经三个无偏置复卷积核（$3\times 3$、$1\times 5$、$1\times 1$）映射到 `8` 个输出复通道的实数权重增量：

$$\Delta \Theta = 2 \times 8 \times (3\times 3 + 1\times 5 + 1\times 1) = 16 \times 15 = 240.$$

在完整 `CPK-Net`（`168,084` `SCM` / `167,844` `RBD`）中，双流 `MCRE` 占全网可训练参数的 **`61.76%`**；在四开关全关的基座 `CPK-Base`（`120,834` `SCM` / `120,594` `RBD`）中占 **`85.91%`**。且 `MCRE` 在 Stage 1 之后与全部下游分支均保持 100% `RBD`/`SCM` 双路对称。

### 2.6 理论感受野边界推导

设每级最大卷积核半跨度为 $\Delta_{r} = (k-1)/2$（空间轴由 $3\times 3$ 主导，$k_h=3 \Rightarrow \Delta_{r,h}=1$；频率轴由 $1\times 5$ 主导，$k_w=5 \Rightarrow \Delta_{r,w}=2$），第 $t \in \{1,2,3,4\}$ 级输入端累积步幅为 $S_t = \prod_{i=1}^{t-1} s_i$：

- **垂直空间（深度/滞后）轴**：各阶段输入累积步幅 $S_{1..4} = (1, 1, 2, 4)$，总理论感受野为：
  $$\mathrm{RF}_h = 1 + 2\sum_{t=1}^{4} \Delta_{r,h}\,S_t = 1 + 2(1 + 1 + 2 + 4) = 17 < M = 21.$$
  空间有效感受野严格小于阵元数 $M=21$，有效防止深层神经元通过阵列上下零填充边界死记绝对阵元下标。
- **频率轴**：由于 Stage 4 的频率下采样步幅 $2$ 作用于该级输出端，各阶段输入累积步幅同样为 $S_{1..4} = (1, 1, 2, 4)$，总理论感受野为：
  $$\mathrm{RF}_w = 1 + 2\sum_{t=1}^{4} \Delta_{r,w}\,S_t = 1 + 4(1 + 1 + 2 + 4) = 33.$$
  在窄带 $F=22$ 上可覆盖全频带跨频干涉组合，在宽带 $F=64$ 上覆盖约半频带连续干涉条纹片段（更高阶的全频跨距条纹斜率则交由从 Stage 1 引出 $\mathbf{Z}^{(1)}$ 的 `CIPK` 协同捕获）。

### 2.7 双流末端复模长解调与全局平均池化

设深度干流与滞后干流 Stage 4 的末端复特征图分别为 $\mathbf{Z}_{\mathrm{dep}}^{(4)}, \mathbf{Z}_{\mathrm{lag}}^{(4)} \in \mathbb{C}^{B \times 32 \times 6 \times F_4}$。双流按复通道拼接为 $\mathbf{Z}^{(4)} \in \mathbb{C}^{B \times 64 \times 6 \times F_4}$（即 $4C = 64$ 个复通道），随后顺序执行逐点复模长解调与二维全局平均池化：

$$A_{b,c,u,v} = \sqrt{\bigl(\operatorname{Re} Z^{(4)}_{b,c,u,v}\bigr)^2 + \bigl(\operatorname{Im} Z^{(4)}_{b,c,u,v}\bigr)^2 + 10^{-8}} \in \mathbb{R}_{>0}^{B \times 64 \times 6 \times F_4},$$

$$h_{b,c} = \frac{1}{6 F_4}\sum_{u=1}^{6}\sum_{v=1}^{F_4} A_{b,c,u,v}, \qquad \mathbf{h}_b = [h_{b,1}, \dots, h_{b,64}]^\top \in \mathbb{R}_{>0}^{64}.$$

**双项关键设计机理**：
1. **先求模长后全局池化，避免复相消干涉**：浅海波导不同深度和频点处的局部复特征往往呈周期性正负振荡；若直接对复数实虚部执行全局平均池化，正反相位的有效响应将在空间–频率维相互抵消。先解调非负模长 $A_{b,c,u,v}$ 再全局平均，既避免了相消干涉，又实现了对跨 CPA 地形与多普勒频移的平移不变聚合。
2. **保留跨样本非对角相干互谱与空间相干模态激活能量尺度**：如[理论文档 01](01-base-dual-stream-stem.md) §1.1 所述，单快拍单位 $\ell_2$ 归一化虽已除掉绝对声压的 $1/\sqrt{r}$ 幅值并锁定零滞后对角迹恒为 $1$，但全部非对角互谱模长与空间相干模态滤波器的有效激活幅值仍随 $\frac{\mathrm{SNR}(r)}{1+\mathrm{SNR}(r)}$（$\mathrm{SNR}(r) \propto r^{-1}$）呈距离单调衰减。与逐样本归一化（如实例归一化或组归一化）抹平样本间相干能量尺度不同，基于批归一化/重归一化的 `MCRE` 在 $\mathbf{h}_b$ 的整体范数与通道离散度中完整保留了由柱面扩展信噪比衰减调制的非对角相干互谱与空间相干模态激活能量尺度。由此下游可直接从 $\mathbf{h}_b$ 提取标量对数均方根径向幅值 $u_b = \frac{1}{2}\ln\bigl(\frac{1}{64}\|\mathbf{h}_b\|_2^2 + 10^{-8}\bigr)$（支撑 `URK`）与通道变异系数（支撑 `CIPK` 评估期幂律对比度校准）。

---

## 3. 实证机理验证与适用边界

### 3.1 保留跨样本相干模态激活能量尺度的决定性实证（专题 04 / 05）

在专题 04 的 120 槽四组件 LOO 消融与专题 05 的跨密度闭环对比中，保持后续原型核读出、保相增广（`PP-SEA`）与排序对比正则完全不变，仅将基于逐样本组归一化的一维频轴广播编码器（`73.7k` 参数）替换为本文二维 `MCRE`（`120.8k` 参数，即构成 `CPK-Base`）：
- **全密度一致降错**：在 `SCM Q1–Q4`（`bs=64`）上，`100%` 满样本 MAE 从 `94.97 ± 5.81 m` 降至 **`89.81 ± 4.92 m`**（`-5.15 ± 4.90 m`），`12.5%` 极稀疏 MAE 从 `98.63 ± 11.00 m` 降至 **`91.72 ± 8.78 m`**（`-6.91 ± 8.87 m`，`12.5% vs 100%` 退化斜率仅 **`+0.76 ± 1.02 m/halving`**）；
- **跨 CPA 最难象限 `Q2` 跃升**：在窄带跨 CPA 反向象限 `Q2` 上，二维 `MCRE` 在 `100% / 50% / 25% / 12.5%` 四档密度上较逐样本组归一化一维主干分别一致降错 **`-13.27 / -9.63 / -7.28 / -18.65 m`**。这一对照从反面证明：逐样本组归一化虽能压缩参数，但抹平了由柱面扩展信噪比衰减（$\mathrm{SNR}(r) \propto r^{-1}$）调制的跨样本非对角相干互谱与空间相干模态激活能量尺度；而 `MCRE` 与非参数原型核结合后，既完整释放了二维复卷积在窄带导频上的相位精细分辨力，又打破了此前纯参数化复残差模型（如带标量头或高斯分布头的复残差基线在 `12.5%` 退化至 `157–202 m`）的稀疏坍塌困局。

### 3.2 容量压缩与小批量统计边界（专题 06 / 08 / 09）

1. **紧凑容量下的跨密度领跑**：在专题 09 统一 `bs=16` 全密度基准对齐中，以 `~103.8k` `MCRE` 为核心主干的 `CPK-Net`（全网仅 `168.1k` 参数）在 `SCM Q1–Q4` 四档密度取得 `80.17 / 80.55 / 86.72 / 92.05 m`，以 **`9.7×–180×`** 的参数量压缩全面超越 `1.63M–30.34M` 级领域大型神经基线（`MTCL`、`Niu-FNN`、`LD 1D-CNN`、`ACA` 停留在 `110.75–214.72 m`）。
2. **标准复批归一化的小批退化边界与 `SC-BRN` 闭环**：当 `MCRE` 处于 `CPK-Base` 配置（使用标准实虚独立批归一化）时，在 `12.5%` 极稀疏下将批大小从 `64` 降至 `16` 会导致 `SCM Q1–Q4` 误差反常上升 **`+4.94 ± 4.40 m`**（`91.72 -> 96.65 m`），根源在于小批量均值与方差估计噪声扰动了由批归一化所维系的跨样本相干模态激活能量尺度。专题 06 与专题 08 的对称消融证实，仅通过零额外参数将 `MCRE` 内部归一化层切换为 **`SC-BRN`**，即可在 `bs=16` 下全密度一致减误 **`-2.75 ± 2.01 m`（`100%`）、`-2.77 ± 2.72 m`（`25%`）与 `-2.93 ± 1.16 m`（`12.5%`）**，并在临界样本区 `Q4@25%` 形成 `-8.47 ± 4.12 m` 的超加和协同增益。

---

## 4. 与既有文献的本质差异对照

| 机制组件 | 既有代表性文献与原型设计 | `CPK-Base` / `CPK-Net` 中 `MCRE` 的本质演进 |
| :--- | :--- | :--- |
| **复值二维卷积** | **Trabelsi et al. (2018)**（*ICLR*, Sec. 3.1–3.2, Eqs. (1)–(2); Sec. 3.6, Eqs. (8)–(10)）：实虚通道分割复卷积 + 瑞利/半酉复初始化 | 沿用 `50%` 参数效率的实虚通道分割复卷积规则；借助分支末端归一化层显式重定标方差，采用标准初始化确保跨种子稳健复现 |
| **复值残差拓扑** | **Trabelsi et al. (2018)**（Sec. 3.7, Fig. 1b, p. 15）：3 阶段单尺度 $3\times 3$ 复残差网；**Yang et al. (2025)**（*JASA* 158(4), 3017–3035，未附本地 PDF）：水声主动深度复残差网络先行实践 | 演进为双流并行的 $3\times 3 + 1\times 5 + 1\times 1$ 三分支多尺度复残差金字塔，引入 **$1/\sqrt{3}$ 方差守恒合并**、四阶段紧凑通道配置（`8->16->32->32`，`~103.8k`）与 $\mathrm{RF}_h = 17 < M$ 受控感受野 |
| **复激活函数** | **Arjovsky et al. (2016)**（*ICML*, Sec. 4.2, Eq. (8)）在酉 RNN 中提出 `ModReLU`；**Trabelsi et al. (2018)**（Table 1, pp. 8–9）在图像分类中改用 `CReLU` | 针对水声波导干涉相位敏感性坚持采用保相 `ModReLU`（加 $\varepsilon=10^{-8}$ 稳健常数），同时实现相位零畸变与低幅非相干噪声死区抑制 |
| **复归一化与末端池化** | **Trabelsi et al. (2018)**（Sec. 3.5, Eqs. (6)–(7); Sec. 4.1, p. 9）：$2\times 2$ 协方差白化复批归一化 + 实数展平/直接池化 | 采用零额外参数可切换至 `SC-BRN` 的实虚解耦归一化规避小批奇异，并在末端**先求逐点复模长再全局平均池化**，杜绝复相消干涉并完整保留由柱面扩展信噪比衰减（$\mathrm{SNR}(r) \propto r^{-1}$）调制的非对角相干互谱与空间相干模态激活能量尺度 |

---

## 5. 规范参考文献

1. **Trabelsi, C., Bilaniuk, O., Zhang, Y., Serdyuk, D., Subramanian, S., Santos, J. F., Mehri, S., Rostamzadeh, N., Bengio, Y., & Pal, C. J. (2018).** Deep complex networks. *International Conference on Learning Representations (ICLR 2018)* (`arXiv:1705.09792v4`).（本地 PDF：[Deep Complex Networks.pdf](../papers_reference/architecture_papers/Deep%20Complex%20Networks.pdf)；主要参照 Section 3.1–3.7, pp. 4–8, Eqs. (1)–(10); Section 4.1, pp. 8–9, Tables 1–2; Section 6.2–6.7, pp. 15–19, Eqs. (11)–(14)）。
2. **Arjovsky, M., Shah, A., & Bengio, Y. (2016).** Unitary evolution recurrent neural networks. *Proceedings of the 33rd International Conference on Machine Learning (ICML 2016)*, JMLR: W&CP Vol. 48 (`arXiv:1511.06464v4`).（本地 PDF：[Unitary Evolution Recurrent Neural Networks.pdf](../papers_reference/architecture_papers/Unitary%20Evolution%20Recurrent%20Neural%20Networks.pdf)；主要参照 Section 4.1–4.2, pp. 3–4, Eqs. (7)–(8)）。
3. **Yang, L., Wu, Z., Jiang, L., & Duan, Y. (2025).** Underwater source localization via active deep complex residual network in a shallow-water waveguide. *The Journal of the Acoustical Society of America (JASA)*, 158(4), 3017–3035. DOI: `10.1121/10.0039579`.（**未附本地 PDF**，付费出版物，仅作水声复残差先行实践背景参照）。

实现源码、变量名与审计账本映射见 [工程实现与审计溯源总表](traceability.md)。
