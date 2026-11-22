# 02. 多尺度复值残差编码器（MCRE）

> **论文写作速查卡（Multiscale Complex Residual Encoder, MCRE）**
>
> | 维度 | 核心内容 |
> | :--- | :--- |
> | **规范中英术语** | 多尺度复值残差编码器（*Multiscale Complex Residual Encoder*, **MCRE**）；所属基座 **`CPK-Base`**，在 **`CPK-Net`** 与 **`CPK-Base`** 间 100% 共享 |
> | **一句话核心机制** | 采用实虚通道分割复值二维卷积、保相模长修正激活（`ModReLU`）与三分支（$3\times 3 + 1\times 5 + 1\times 1$）$1/\sqrt{3}$ 缩放多尺度复残差金字塔，独立编码深度流与空间滞后流，并在末端先逐点解调复模长再全局平均池化，输出保留归一化互谱相对幅值与学习后的特征幅值尺度的 64 维非负特征幅值向量 $\mathbf{h}$ |
> | **关键参数与实证速查** | 基础复通道 $C=16$，四阶段通道金字塔 `8 -> 16 -> 32 -> 32`，步幅 `(1,1) -> (2,2) -> (2,2) -> (1,2)`；双流主干总参数量 **`103,808`（`SCM`）/ `103,568`（`RBD`）**，占 `CPK-Net` 全网（`168,084` / `167,844`）约 **`61.76%`**；唯一 `240` 参数差精确满足 $2\times 8\times (9+5+1)=240$；复卷积参数量为同等实卷积的 **`50%`**；卷积路径前端网格名义感受野 $\mathrm{RF}_h = 17$、$\mathrm{RF}_w = 33$；与 `SC-BRN`（实虚解耦批重归一化）零额外参数无缝衔接；历史架构演进对照中，将早期一维主干（`73,698` 参数）整体替换为二维 `MCRE` 基座（`120,834` 参数，同步变动维度、拓扑、归一化与容量）使 `SCM Q1–Q4` 在 `100% / 12.5%` 分别降错 `-5.15 m` / `-6.91 m` |
> | **审稿边界红线** | ① 无偏置复卷积对全局相位旋转等变、`ModReLU` 在非零激活区保持相位，但**实虚独立仿射的 BN/BRN 一般会破坏整个骨干的严格全局复旋转等变性**；② 零填充与步幅下采样不支持严格平移等变，全局平均池化仅对其输入特征图位置置换不变，**不能证明多普勒频移不变性**；③ $\mathrm{RF}_h = 17$ 仅为前端网格上卷积路径的名义空间感受野，不代表原始阵元的完整依赖范围；④ 实虚独立归一化/重归一化系规避极小批量 $2\times 2$ 复协方差奇异的稳健折中，纯 `MCRE` 配合标准复批归一化在极稀疏小批量（`bs=16`）下存在统计噪声回退，需由 `SC-BRN` 缓解 |

```mermaid
flowchart TD
    XD["深度-频率流 X_dep (C_d x M x F)"] --> D1["深度干流 Stage 1: C_d -> 8, 步幅 (1,1), 网格 21 x F"]
    XL["空间滞后流 X_lag (C_l=2 x M x F)"] --> L1["滞后干流 Stage 1: 2 -> 8, 步幅 (1,1), 网格 21 x F"]
    D1 --> Z1["首阶段全频复特征拼接 Z^(1) (16 复通道, 21 x F) -> 供给 CIPK"]
    L1 --> Z1
    D1 --> D2["深度干流 Stage 2-4: 8 -> 16 -> 32 -> 32, 步幅 (2,2),(2,2),(1,2)"]
    L1 --> L2["滞后干流 Stage 2-4: 8 -> 16 -> 32 -> 32, 步幅 (2,2),(2,2),(1,2)"]
    subgraph Block["单级多尺度复残差块 (归一化层无缝切换标准复批归一化 / SC-BRN)"]
        direction LR
        B1["局部核 3x3 复卷积 + 归一化"] --> SUM["1/sqrt(3) 尺度合并: (B_local + B_freq + B_shortcut) / sqrt(3)"]
        B2["频轴核 1x5 复卷积 + 归一化"] --> SUM
        B3["1x1 复卷积或恒等捷径"] --> SUM
        SUM --> ACT["保相 ModReLU 激活"]
    end
    D2 --> CAT["双流末端复通道拼接 (64 复通道, 6 x F_4)"]
    L2 --> CAT
    CAT --> MOD["逐点复模长解调 |Z| = sqrt(Re^2 + Im^2 + eps)"]
    MOD --> GAP["二维全局平均池化 -> 非负特征幅值向量 h (64 维)"]
    GAP --> OUT["输出至方向超球面映射 z、URK 径向坐标 u 与 CIPK 对比度校准"]
```

---

## 1. 设计动机与水声物理/统计直觉

经双流深度–空间滞后前端构造的深度流 $\mathbf{X}_{\mathrm{dep}}$（`SCM`: $C_d=5$；`RBD`: $C_d=4$）与空间滞后流 $\mathbf{X}_{\mathrm{lag}}$（$C_l=2$）均为保持水声复相干结构的二维网格张量。在浅海波导中，第 $m$ 阶与第 $n$ 阶简正波干涉形成的水平波数拍频 $\Delta k_{mn} = k_{rm} - k_{rn}$ 同时编码在复波场的**相位梯度**与**跨频幅度条纹**中。作为 `CPK-Base` 与 `CPK-Net` 的共享核心特征提取器，多尺度复值残差编码器（**MCRE**）围绕四项设计与统计考量构建：

1. **复域代数耦合与逐算子相位保真**：以复值卷积替代无复乘法约束的普通实值卷积，并以保相 `ModReLU` 替代实虚独立截断的 `CReLU`。其中无偏置复卷积对全局相位旋转等变，`ModReLU` 在非零激活区保持复相位角；但须明确，引入实虚独立仿射参数的批归一化（BN）或批重归一化（BRN）一般会**破坏整个骨干的严格全局复旋转等变性**，该设计系在相位耦合与极小批量数值稳健性之间的工程权衡。
2. **各向异性多尺度卷积核协同**：并行部署局部 $3\times 3$ 复卷积核（捕捉相邻阵元/索引滞后阶与相邻频点的局部耦合纹理）与沿频率轴延展的 $1\times 5$ 纯频轴复卷积核（在零空间跨越下直接追踪跨频幅度与相位调制）。
3. **三分支 $1/\sqrt{3}$ 尺度校正与紧凑卷积路径感受野**：在三分支残差相加时乘以 $1/\sqrt{3}$，在理想弱相关同方差分支假设下维持单级合并尺度；同时通过四阶段步幅配置使卷积路径在前端网格上的名义空间感受野保持为 $\mathrm{RF}_h = 17$（详见 §2.4、§2.6 对理想条件与完整依赖范围的边界说明）。
4. **先解调复模长再全局池化，保留学习后的特征幅值尺度**：在干流末端先逐点计算复模长、再执行二维全局平均池化，避免周期振荡复相位在空间–频率求和时的代数相消干涉（需要指出，零填充与步幅下采样不支持严格平移等变，全局平均池化仅对其输入特征图位置置换不变，并不能证明多普勒频移不变性）；另一方面，与抹平样本间幅值差异的逐样本归一化不同，基于批归一化/重归一化的 `MCRE` 在 $\mathbf{h}$ 中保留了跨样本的相对幅值与学习后的特征幅值尺度，为下游方向嵌入、径向幅值核（`URK`）与对比度校准（`CIPK`）提供特征幅值信息。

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

### 2.3 保相模长修正激活（`ModReLU`）与水声相位保真特性

对第 $c$ 个复通道分配唯一可学习实偏置 $b_c \in \mathbb{R}$（全零初始化），正则化保相模长修正激活定义为（在 Arjovsky et al., 2016, Section 4.2, p. 4, Eq. (8) 基础上加入数值稳定项 $\varepsilon$）：

$$|z|_{\varepsilon} = \sqrt{z_r^2 + z_i^2 + \varepsilon}, \qquad \varepsilon = 1.0 \times 10^{-8},$$

$$\operatorname{ModReLU}(z)_c = \frac{\operatorname{ReLU}\bigl(|z|_{\varepsilon} + b_c\bigr)}{|z|_{\varepsilon} + \varepsilon}\,(z_r + \mathrm{j}\,z_i).$$

该激活函数在水声复网络中具备三项核心理论与数值性质：

1. **正则化可微性边界**：如 Trabelsi et al. (2018, Section 3.3–3.4.1, pp. 4–5, Eq. (3); Appendix Section 6.2–6.3, pp. 16–17, Eqs. (11)–(14)) 所证，$\operatorname{ModReLU}$ 不满足 Cauchy–Riemann 方程，因而不具备复变函数全纯性，但在实值损失函数下可按 $\mathbb{R}^2 \to \mathbb{R}^2$ 广义实链式法则求次梯度。在平方根内与分母同时加入 $\varepsilon = 10^{-8}$，**消除了原点 $z=0$ 处的除零与模长求导奇异**；但在 ReLU 开关边界 $|z|_{\varepsilon} + b_c = 0$ 处**仍存在分段不可微性**。
2. **相对 `CReLU` 的水声相位保真优势**：Arjovsky et al. (2016, p. 4) 指出，对实虚部分别施加 ReLU（即 `CReLU`）会粗暴改变复数相位角（*"brutally impacts the phase of a complex number"*）。尽管 Trabelsi et al. (2018, Section 4.1, pp. 8–9, Table 1; Section 6.7, p. 19, Fig. 6) 在自然图像分类上发现 `CReLU` 优于 `ModReLU`，但在浅海被动声纳复互谱与波束声场中，复相位角直接编码跨阵元波数干涉相移；在 $|z|_{\varepsilon} + b_c > 0$ 的非零激活区，$\operatorname{ModReLU}$ 仅乘以严格正实标量，**保持复相位角 $\arg(z)$ 零畸变**。
3. **正则化死区条件与低幅门控边界**：由 $|z|_{\varepsilon} + b_c \le 0 \iff \sqrt{|z|^2 + \varepsilon} \le -b_c$ 可知，正则化 $\operatorname{ModReLU}$ **仅当 $b_c < -\sqrt{\varepsilon}$**（即 $b_c < -10^{-4}$）时才在原点周围形成正半径死区，其精确边界半径为 $\sqrt{b_c^2 - \varepsilon}$（而非 $|b_c|$）；在初始值 $b_c = 0$ 处，因 $|z|_{\varepsilon} \ge \sqrt{\varepsilon} > 0$，**不存在死区**。此外，低模长本身并不足以唯一识别非相干噪声（相消干涉谷点同样呈现低模长），故该机制应准确理解为可学习的低幅阈值门控。

### 2.4 三分支多尺度复残差块：$1/\sqrt{3}$ 尺度合并与任意尺寸对齐定理

单级多尺度复残差块采用**三分支并行拓扑 + $1/\sqrt{3}$ 尺度合并 + `ModReLU`** 结构。给定输入复张量 $\mathbf{Z}$、步幅 $\mathbf{s} = (s_h, s_w)$ 与输入/输出复通道 $(C_{\mathrm{in}}, C_{\mathrm{out}})$：

$$\mathcal{B}_{\mathrm{local}}(\mathbf{Z}) = \operatorname{Norm}\!\bigl(\operatorname{CConv}_{3\times 3,\,\mathbf{s},\,p=(1,1)}(\mathbf{Z})\bigr),$$

$$\mathcal{B}_{\mathrm{freq}}(\mathbf{Z}) = \operatorname{Norm}\!\bigl(\operatorname{CConv}_{1\times 5,\,\mathbf{s},\,p=(0,2)}(\mathbf{Z})\bigr),$$

$$\mathcal{B}_{\mathrm{shortcut}}(\mathbf{Z}) = \begin{cases} \operatorname{Norm}\!\bigl(\operatorname{CConv}_{1\times 1,\,\mathbf{s},\,p=(0,0)}(\mathbf{Z})\bigr), & \mathbf{s} \ne (1,1)\ \text{或}\ C_{\mathrm{in}} \ne C_{\mathrm{out}}, \\ \mathbf{Z}, & \mathbf{s} = (1,1)\ \text{且}\ C_{\mathrm{in}} = C_{\mathrm{out}}, \end{cases}$$

$$\mathbf{Z}_{\mathrm{out}} = \operatorname{ModReLU}\!\left(\frac{\mathcal{B}_{\mathrm{local}}(\mathbf{Z}) + \mathcal{B}_{\mathrm{freq}}(\mathbf{Z}) + \mathcal{B}_{\mathrm{shortcut}}(\mathbf{Z})}{\sqrt{3}}\right).$$

**性质 2.1（三分支 $1/\sqrt{3}$ 尺度校正的理想化条件）**：在理想化假设下，若三个并行残差分支的输出 $\mathbf{U}_1, \mathbf{U}_2, \mathbf{U}_3$ 近似满足等方差 $\sigma^2$ 且彼此低相关，则引入缩放因子 $1/\sqrt{3}$ 可使单级合并输出的方差维持在与单分支相近的量级：

$$\operatorname{Var}\!\left(\frac{\mathbf{U}_1 + \mathbf{U}_2 + \mathbf{U}_3}{\sqrt{3}}\right) = \frac{1}{3}\sum_{k=1}^{3}\operatorname{Var}(\mathbf{U}_k) + \frac{2}{3}\sum_{1 \le i < j \le 3}\operatorname{Cov}(\mathbf{U}_i, \mathbf{U}_j) \approx \sigma^2.$$

需要明确的是，该结论仅在“分支近似等方差且低相关”的理想化条件下成立；在实际网络中，三个分支共享同一输入且串联了归一化层、恒等捷径与非线性激活，跨多级传播时方差不会按固定常数倍连乘，因此 $1/\sqrt{3}$ 应理解为单级合并尺度的工程校正而非跨 4 级严格方差守恒定理。

**定理 2.2（任意整数输入尺寸下的三分支严格输出对齐）**：对任意正整数网格尺寸 $(H, W) \in \mathbb{Z}_{>0}^2$ 与步幅 $\mathbf{s} = (s_h, s_w) \in \{(1,1), (2,2), (1,2)\}$，三个卷积分支的输出空间–频率尺寸严格相等：
- 当 $s_h = 1$ 时，$3\times 3$（$p_h=1$）、$1\times 5$（$p_h=0$）与 $1\times 1$（$p_h=0$）的高度输出均为 $H$；当 $s_h = 2$ 时，三者高度输出依次为 $\lfloor (H + 2 - 3)/2 \rfloor + 1$、$\lfloor (H - 1)/2 \rfloor + 1$、$\lfloor (H - 1)/2 \rfloor + 1$，恒同等于 $\lceil H/2 \rceil$。
- 当 $s_w = 1$ 时，三者宽度输出均为 $W$；当 $s_w = 2$ 时，三者宽度输出依次为 $\lfloor (W + 2 - 3)/2 \rfloor + 1$、$\lfloor (W + 4 - 5)/2 \rfloor + 1$、$\lfloor (W - 1)/2 \rfloor + 1$，恒同等于 $\lceil W/2 \rceil$。

因此，无论面对奇数阵元 $M=21$ 还是偶数/质数频点数 $F \in \{22, 23, 64\}$，三分支残差相加均无需裁剪或额外补零对齐。

**与 `SC-BRN` 的零额外参数归一化接口及等变性说明**：上述算子中的归一化层 $\operatorname{Norm}(\cdot)$ 在 `CPK-Base` 中采用实虚解耦标准二维批归一化，在完整 `CPK-Net` 中无缝切换为实虚解耦批重归一化（**`SC-BRN`**）。两种归一化层均仅包含实部与虚部各自的仿射缩放和平移参数（每层 $4 C_{\mathrm{out}}$ 个可训练参数），**参数量严格相等（差值为 `0`）**；两者均放弃了 Trabelsi et al. (2018, Section 3.5, pp. 5–6, Eqs. (6)–(7)) 中需对 $2\times 2$ 实虚协方差矩阵求逆平方根 $\mathbf{V}^{-1/2}$ 的复白化方案，以规避极稀疏小批量或极小尾批下的协方差矩阵近奇异风险。同时须明确：尽管无偏置复卷积对全局相位旋转等变、`ModReLU` 在非零激活区保持相位，但上述实虚独立仿射的 BN/BRN 层一般会**破坏整个骨干的严格全局复旋转等变性**。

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

在完整 `CPK-Net`（`168,084` `SCM` / `167,844` `RBD`）中，双流 `MCRE` 占全网可训练参数的 **`61.76%`（`SCM`）/ `61.70%`（`RBD`）**；在四开关全关的基座 `CPK-Base`（`120,834` `SCM` / `120,594` `RBD`）中占 **`85.91%`（`SCM`）/ `85.88%`（`RBD`）**。且 `MCRE` 在 Stage 1 之后与全部下游分支均保持 100% `RBD`/`SCM` 双路对称。

### 2.6 卷积路径前端网格名义感受野推导与解释边界

设每级最大卷积核半跨度为 $\Delta_{r} = (k-1)/2$（空间轴由 $3\times 3$ 主导，$k_h=3 \Rightarrow \Delta_{r,h}=1$；频率轴由 $1\times 5$ 主导，$k_w=5 \Rightarrow \Delta_{r,w}=2$），第 $t \in \{1,2,3,4\}$ 级输入端累积步幅为 $S_t = \prod_{i=1}^{t-1} s_i$：

- **垂直空间（深度/索引滞后）轴**：各阶段输入累积步幅 $S_{1..4} = (1, 1, 2, 4)$，卷积路径在前端网格上的名义空间感受野为：
  $$\mathrm{RF}_h = 1 + 2\sum_{t=1}^{4} \Delta_{r,h}\,S_t = 1 + 2(1 + 1 + 2 + 4) = 17.$$
- **频率轴**：由于 Stage 4 的频率下采样步幅 $2$ 作用于该级输出端，各阶段输入累积步幅同样为 $S_{1..4} = (1, 1, 2, 4)$，卷积路径在前端网格上的名义频轴感受野为：
  $$\mathrm{RF}_w = 1 + 2\sum_{t=1}^{4} \Delta_{r,w}\,S_t = 1 + 4(1 + 1 + 2 + 4) = 33.$$
  在 $F=22$ 上覆盖全部离散频点索引，在 $F=64$ 上覆盖约半数频点索引（更宽跨度的跨频共轭统计由从 Stage 1 引出 $\mathbf{Z}^{(1)}$ 的 `CIPK` 协同提供）。

**名义感受野的解释边界**：$\mathrm{RF}_h = 17$ 仅刻画**卷积路径在前端 $[M, F]$ 网格上的名义空间感受野**，而**不能用于断言网络对原始水听器的完整依赖范围，也不能保证避开零填充边界效应**，原因包括：① 滞后流 $\mathbf{X}_{\mathrm{lag}}$ 在进入卷积前已在前端对跨阵元对完成全局对角平均；② 训练期的批归一化/批重归一化跨整个空频网格与批次聚合统计量；③ 编码器末端执行二维全局平均池化，最终表征整合了全部空间与频率位置。

### 2.7 双流末端复模长解调与全局平均池化

设深度干流与滞后干流 Stage 4 的末端复特征图分别为 $\mathbf{Z}_{\mathrm{dep}}^{(4)}, \mathbf{Z}_{\mathrm{lag}}^{(4)} \in \mathbb{C}^{B \times 32 \times 6 \times F_4}$。双流按复通道拼接为 $\mathbf{Z}^{(4)} \in \mathbb{C}^{B \times 64 \times 6 \times F_4}$（即 $4C = 64$ 个复通道），随后顺序执行逐点复模长解调与二维全局平均池化：

$$A_{b,c,u,v} = \sqrt{\bigl(\operatorname{Re} Z^{(4)}_{b,c,u,v}\bigr)^2 + \bigl(\operatorname{Im} Z^{(4)}_{b,c,u,v}\bigr)^2 + 10^{-8}} \in \mathbb{R}_{>0}^{B \times 64 \times 6 \times F_4},$$

$$h_{b,c} = \frac{1}{6 F_4}\sum_{u=1}^{6}\sum_{v=1}^{F_4} A_{b,c,u,v}, \qquad \mathbf{h}_b = [h_{b,1}, \dots, h_{b,64}]^\top \in \mathbb{R}_{>0}^{64}.$$

**双项关键设计机理与性质边界**：
1. **先求模长后全局池化，避免复相消干涉**：局部复特征在不同空间与频点位置往往呈正负交替振荡；若直接对复数实虚部执行全局平均池化，正反相位的响应将在空间–频率维相互抵消。先解调非负模长 $A_{b,c,u,v}$ 再全局平均，可避免此类代数相消干涉。同时须明确：**零填充与步幅下采样不支持精确输入平移等变，而二维全局平均池化仅对其输入特征图 $(6 \times F_4)$ 的位置置换不变，并不能由此证明多普勒频移不变性**。
2. **保留归一化互谱相对幅值与学习后的特征幅值尺度**：与逐样本归一化（如实例归一化或组归一化）抹平样本间幅值差异不同，基于批归一化/重归一化的 `MCRE` 在 $\mathbf{h}_b$ 的整体范数与通道离散度中保留了跨样本的相对幅值与学习后的特征幅值尺度（且未对其施加距离单调的柱面扩展约束）。下游由此直接从 $\mathbf{h}_b$ 提取标量对数均方根径向特征 $u_b = \frac{1}{2}\ln\bigl(\frac{1}{64}\|\mathbf{h}_b\|_2^2 + 10^{-8}\bigr)$（支撑 `URK`）与通道变异系数（支撑 `CIPK` 评估期幂律对比度校准）。

---

## 3. 实证机理验证与适用边界

### 3.1 历史主干替换的架构演进依据（专题 04 / 05）

在专题 04 与专题 05 的跨密度架构演进对照中，将早期一维频轴广播原型核编码器（采用逐样本组归一化，`73,698` 参数）整体替换为本文二维双流 `MCRE` 基座（`120,834` 参数，即 `CPK-Base`）：
- **全密度误差下降**：在 `SCM Q1–Q4`（`bs=64`）上，`100%` 满样本 MAE 从 `94.97 ± 5.81 m` 降至 **`89.81 ± 4.92 m`**（`-5.15 ± 4.90 m`），`12.5%` 极稀疏 MAE 从 `98.63 ± 11.00 m` 降至 **`91.72 ± 8.78 m`**（`-6.91 ± 8.87 m`，`12.5% vs 100%` 退化斜率仅 **`+0.76 ± 1.02 m/halving`**）；
- **跨 CPA 最难象限 `Q2` 改善**：在窄带跨 CPA 反向象限 `Q2` 上，`MCRE` 基座在 `100% / 50% / 25% / 12.5%` 四档密度上较早期一维主干分别降错 **`-13.27 / -9.63 / -7.28 / -18.65 m`**。

**归因边界声明**：由于上述历史对照**整体更换了整个主干**——同时改变了 `1D -> 2D` 卷积结构、网络拓扑、归一化方式（组归一化切换为批归一化）以及可训练参数量（`73,698 -> 120,834`）——因此该误差改善**不能单独归因于保留某种特定声学幅值**，而应明确定位为采用二维双流 `MCRE` 主干的**架构演进依据**。

### 3.2 容量压缩与小批量统计边界（专题 06 / 08 / 09）

1. **紧凑容量下的跨密度领跑**：在专题 09 统一 `bs=16` 全密度基准对齐中，以 `~103.8k` `MCRE` 为核心主干的 `CPK-Net`（全网仅 `168.1k` 参数）在 `SCM Q1–Q4` 四档密度取得 `80.17 / 80.55 / 86.72 / 92.05 m`，以 **`9.7×–180×`** 的参数量压缩超越 `1.63M–30.34M` 级领域大型神经基线（`MTCL`、`Niu-FNN`、`LD 1D-CNN`、`ACA` 停留在 `110.75–214.72 m`）。
2. **标准复批归一化的小批退化边界与 `SC-BRN` 缓解**：当 `MCRE` 处于 `CPK-Base` 配置（使用标准实虚独立批归一化）时，在 `12.5%` 极稀疏下将批大小从 `64` 降至 `16` 会导致 `SCM Q1–Q4` 误差反常上升 **`+4.94 ± 4.40 m`**（`91.72 -> 96.65 m`），反映出小批量均值与方差估计噪声对批归一化学习特征幅值尺度的扰动。专题 06 与专题 08 的对称消融证实，仅通过零额外参数将 `MCRE` 内部归一化层切换为 **`SC-BRN`**，即可在 `bs=16` 下于已做对称消融的三档密度上使 `SCM Q1–Q4` 宏平均减误 **`-2.75 ± 2.01 m`（`100%`）、`-2.77 ± 2.72 m`（`25%`）与 `-2.93 ± 1.16 m`（`12.5%`）**，并在 `Q4@25%` 形成 `-8.47 ± 4.12 m` 的交互增益（详见[理论文档 08](08-module-batch-renorm.md)）。

---

## 4. 与既有文献的本质差异对照

| 机制组件 | 既有代表性文献与原型设计 | `CPK-Base` / `CPK-Net` 中 `MCRE` 的本质演进 |
| :--- | :--- | :--- |
| **复值二维卷积** | **Trabelsi et al. (2018)**（*ICLR*, Sec. 3.1–3.2, Eqs. (1)–(2); Sec. 3.6, Eqs. (8)–(10)）：实虚通道分割复卷积 + 瑞利/半酉复初始化 | 沿用 `50%` 参数效率的实虚通道分割复卷积规则；借助分支末端归一化层重定标方差，采用标准初始化确保跨种子复现 |
| **复值残差拓扑** | **Trabelsi et al. (2018)**（Sec. 3.7, Fig. 1b, p. 15）：3 阶段单尺度 $3\times 3$ 复残差网；**Yang et al. (2025)**（*JASA* 158(4), 3017–3035，未附本地 PDF）：水声主动深度复残差网络先行实践 | 演进为双流并行的 $3\times 3 + 1\times 5 + 1\times 1$ 三分支多尺度复残差金字塔，引入 **$1/\sqrt{3}$ 三分支尺度合并**、四阶段紧凑通道配置（`8->16->32->32`，`~103.8k`）与卷积路径前端网格名义感受野 $\mathrm{RF}_h = 17$ |
| **复激活函数** | **Arjovsky et al. (2016)**（*ICML*, Sec. 4.2, Eq. (8)）在酉 RNN 中提出 `ModReLU`；**Trabelsi et al. (2018)**（Table 1, pp. 8–9）在图像分类中改用 `CReLU` | 针对水声复特征相位敏感性采用正则化保相 `ModReLU`（$\varepsilon=10^{-8}$ 消除原点奇异），在非零激活区保持相位零畸变，并在 $b_c < -\sqrt{\varepsilon}$ 时提供边界半径 $\sqrt{b_c^2-\varepsilon}$ 的可学习低幅阈值门控 |
| **复归一化与末端池化** | **Trabelsi et al. (2018)**（Sec. 3.5, Eqs. (6)–(7); Sec. 4.1, p. 9）：$2\times 2$ 协方差白化复批归一化 + 实数展平/直接池化 | 采用零额外参数可切换至 `SC-BRN` 的实虚解耦归一化规避小批奇异（代价是打破严格全局复旋转等变性），并在末端**先求逐点复模长再全局平均池化**，避免复相消干涉并保留跨样本相对幅值与学习后的特征幅值尺度 |

---

## 5. 规范参考文献

1. **Trabelsi, C., Bilaniuk, O., Zhang, Y., Serdyuk, D., Subramanian, S., Santos, J. F., Mehri, S., Rostamzadeh, N., Bengio, Y., & Pal, C. J. (2018).** Deep complex networks. *International Conference on Learning Representations (ICLR 2018)* (`arXiv:1705.09792v4`).（本地 PDF：[Deep Complex Networks.pdf](../papers_reference/architecture_papers/Deep%20Complex%20Networks.pdf)；主要参照 Section 3.1–3.7, pp. 4–8, Eqs. (1)–(10); Section 4.1, pp. 8–9, Tables 1–2; Section 6.2–6.7, pp. 15–19, Eqs. (11)–(14)）。
2. **Arjovsky, M., Shah, A., & Bengio, Y. (2016).** Unitary evolution recurrent neural networks. *Proceedings of the 33rd International Conference on Machine Learning (ICML 2016)*, JMLR: W&CP Vol. 48 (`arXiv:1511.06464v4`).（本地 PDF：[Unitary Evolution Recurrent Neural Networks.pdf](../papers_reference/architecture_papers/Unitary%20Evolution%20Recurrent%20Neural%20Networks.pdf)；主要参照 Section 4.1–4.2, pp. 3–4, Eqs. (7)–(8)）。
3. **Yang, L., Wu, Z., Jiang, L., & Duan, Y. (2025).** Underwater source localization via active deep complex residual network in a shallow-water waveguide. *The Journal of the Acoustical Society of America (JASA)*, 158(4), 3017–3035. DOI: `10.1121/10.0039579`.（**未附本地 PDF**，付费出版物，仅作水声复残差先行实践背景参照）。

实现源码、变量名与审计账本映射见 [工程实现与审计溯源总表](traceability.md)。
