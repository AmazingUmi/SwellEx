# 03. 保相频带包络混合增广原理（`_PhasePreservingFilterMix`）

> **对应源码模块**：[`_PhasePreservingFilterMix`](../../scripts/network_training/neural/models/complex_bridge_proto_net.py#L55-L120)（以及同构基座 [`audio_proto_kernel_net.py`](../../scripts/network_training/neural/models/audio_proto_kernel_net.py#L55-L120)、先行工程原型 [`audio_filter_mix_net.py`](../../scripts/network_training/neural/models/audio_filter_mix_net.py#L108-L181)）
> **前置输入**：[`RbdDualStreamStem` / `ScmDualStreamStem`](../../scripts/network_training/neural/models/heads.py#L176-L284) 输出的双流复张量 $(X_{\text{depth}}, X_{\text{lag}})$
> **实证支撑**：[专题四报告](../../doc/report/04-audio-small-sample-methods-report.md#5-phase-2aaudio_protokernelnet-四组件-loo-消融诊断)、[专题五报告](../../doc/report/05-waveguide-prototype-fusion-report.md#51-120-槽四组件-leave-one-out-正交消融与假说-h2-裁决) 与 [专题六报告](../../doc/report/06-bridge-proto-sota-report.md#32-四个正交增量模块的精确数学定义)

---

## 1. 问题动机：水声相干性约束下的跨航段谱级正则化

在浅海垂直线列阵（VLA）被动声源测距任务（SwellEx-96 `S5` 跨 CPA 泛化协议）中，监督训练样本在稀疏抽稀后（如 `12.5%` 仅 `61–81` 个训练时间窗）极易过拟合单一航段的声源谱级轮廓、海况背景噪声起伏或窄带/宽带信道频率响应；与此同时，深度水声模型还必须严格满足**物理相干性约束**：

1. **传统图像增广与频域硬掩蔽的物理破坏性**：计算机视觉中的翻转、裁剪或旋转会破坏 VLA 垂直孔径的深度–模态空间秩序；而在语音与音频事件检测中常用的频域掩蔽（SpecAugment Frequency Masking；参见 Nam et al., *ICASSP* 2022, Sec. 2, p. 2 对其“粗暴移除频带信息”的批判）会直接抹除特定频点上的简正波相长/相消干涉脊谷，从而切断波导干涉条纹斜率 $\mathrm{d}\omega / \mathrm{d}r = (\omega / r)\beta_{mn}$ 的频域连续采样。
2. **水声通道涨落与距离编码的物理分离**：在浅海波导中，环境表面风浪散射、拖船辐射谱级随工况的缓变倾斜以及接收机/预处理频响偏差，主要表现为**随频率平滑缓变的实值谱包络乘性调制**；而声源距离与深度的核心判别线索则编码在**同一频率 bin 内跨阵元复声压（或互谱矩阵元素）之间的相对相位差** $\Delta\phi_{ij}(f) = \arg\bigl(p_i(f) p_j^*(f)\bigr)$ 与跨频局部干涉相干结构中。
3. **非对称相位扰动与原型流形污染风险**：任何对实部与虚部施加不同增益、或沿空间阵元维独立随机缩放的操作都会人为扭曲复声压矢量方向与互谱矩阵厄米相位结构，破坏后续 `ComplexConv2d` 与 `ComplexModReLU` 的复数相干耦合；此外，[专题五报告 §5.1](../../doc/report/05-waveguide-prototype-fusion-report.md#51-120-槽四组件-leave-one-out-正交消融与假说-h2-裁决) 通过 `120` 槽 LOO 消融证实，若将带有随机增广扰动的训练态特征直接写入支持集原型库，会导致跨象限 MAE 严重恶化（`Q1–Q5` 恶化 `+14.49 m`，`Q3` 恶化 `+39.16 m`）。

为此，[`ComplexBridgeProtoNet`](../../scripts/network_training/neural/models/complex_bridge_proto_net.py#L894-L930) 将基于音频声学增广思想重构的**零参数、无梯度**模块 [`_PhasePreservingFilterMix`](../../scripts/network_training/neural/models/complex_bridge_proto_net.py#L55-L120) 严格置于**双流物理前端之后、仅作用于训练期查询通路（Query Path）**：通过“4 节点分段线性 FilterAugment 谱倾斜 + 对数包络 Freq-MixStyle 统计混合 + `[0.35, 2.85]` 实值正增益限幅”，在严格保证**水声复场零相位畸变**的前提下模拟平滑信道滤波器与谱风格扰动，同时使启用 `use_radial_clean` 时的干净支持集刷新通路完全绕过该增广。

---

## 2. 学术渊源与原文精准对照

`_PhasePreservingFilterMix` 并非对单一外部论文的 1:1 复现，而是将三篇音频与领域泛化核心文献的数学思想针对水声复数双流张量进行结构重构的工程融合。表 2-1 给出各文献核验后的精确章节、页码、公式锚点与本项目适配差异。

| 原始文献 | 原文精确理论锚点（已核验本地 PDF） | 原文任务与输入假设 | 本项目水声复场适配与关键差异 |
| :--- | :--- | :--- | :--- |
| **FilterAugment**<br>Nam, Kim, & Park (*ICASSP* 2022, `arXiv:2110.03282v4`) | - **动机**：Sec. 3.1 (p. 2)，以随机频带滤波近似吸收/反射/散射导致的声学环境频响差异，弱化而非删除频带能量；<br>- **Linear Type 算法**：Sec. 3.2 (pp. 2–3，共 5 步，原文无编号公式；图示见 Fig. 1(c) 与 Fig. 2(b), p. 3)：随机抽取 $n$ 个频带与 $n-1$ 个边界构成 $n+1$ 个边界点，抽取 $n+1$ 个 dB 权重，在频带内**线性插值**后**加性叠加**到对数梅尔谱（log-Mel spectrogram）；<br>- **原文最优超参**：Sec. 4.2 (p. 4)，SED 任务取 `dB range = (-6, 6)`、`band number range = (3, 6)`、`minimum bandwidth = 6`；SV 任务取 `(-1.5, 1.5)`。 | 实值对数梅尔时频谱（log-Mel），对数域加法等价于线性谱乘法；随机划分非均匀带宽边界。 | 1. 固定等距 `n_knots = min(F, 4)` 锚点与**零均值中心化**（保证整体 dB 均值漂移为 0），适配 `F=22, 23, 64` 多种频率网格（含质数频点数及 `F=1` 退化边界）；<br>2. 将 dB 曲线映射为**实值正振幅增益** $10^{d/20}$ 并**乘性共享**施加于 $(X_{\text{depth}}, X_{\text{lag}})$ 双流全部复通道与阵元/滞后行，严格保持复相位与跨阵元相位差。 |
| **MixStyle**<br>Zhou, Yang, Qiao, & Xiang (*ICLR* 2021, `arXiv:2104.02008v1`) | - **IN 背景**：Sec. 2.1, **Eqs. (1)–(3)** (p. 3) 定义实例级空间均值 $\mu(x)_{b,c}$ 与标准差 $\sigma(x)_{b,c}$；**Eq. (4)** (p. 3) 为 AdaIN；<br>- **MixStyle 核心公式**：Sec. 2.2 (p. 3) 及 Appendix A.1 **Algorithm 1** (p. 13)，在无域标签时取 $\tilde{x} = \operatorname{Shuffle}(x)$（Fig. 2(b), p. 3），混合统计量 **Eq. (5)** $\gamma_{\text{mix}} = \lambda\sigma(x) + (1-\lambda)\sigma(\tilde{x})$、**Eq. (6)** $\beta_{\text{mix}} = \lambda\mu(x) + (1-\lambda)\mu(\tilde{x})$、**Eq. (7)** $\operatorname{MixStyle}(x) = \gamma_{\text{mix}}\frac{x-\mu(x)}{\sigma(x)} + \beta_{\text{mix}}$；<br>- **默认配置**：$\lambda \sim \operatorname{Beta}(\alpha,\alpha)$（$\alpha=0.1$），激活概率 $p=0.5$，梯度在 $\mu(\cdot),\sigma(\cdot)$ 处阻断（`detach()`）。 | 图像 2D CNN 隐层特征 $x \in \mathbb{R}^{B \times C \times H \times W}$；混合**通道维**空间统计量以合成新视觉风格；直接在特征张量上执行仿射替换。 | 1. 在水声双流中**不对复特征实/虚部做仿射减均值加偏移**（否则直接破坏复向量相位与 $1/\sqrt{r}$ 基准），而是先抽取**单维对数 RMS 谱包络** $\ell(f)$，在包络对数域做统计混合并转化为正实数乘性尺度因子 $\exp(\Delta\ell(f))$；<br>2. 采用连续均匀分布 $\lambda \sim \mathcal{U}(0, 0.35)$ 替代对称 $\operatorname{Beta}(0.1, 0.1)$，控制最大混合比例 $\le 0.35$，避免极端大比例风格翻转掩盖物理距离信号。 |
| **Freq-MixStyle / RFN**<br>Kim, Yang, Kim, Park, Lee, & Chang (*Interspeech* 2022, `arXiv:2206.12513v1`) | - **维数互信息分析**：Sec. 2.1–2.2 (pp. 1–2, Fig. 1–2) 证明在音频 2D CNN ($x \in \mathbb{R}^{N \times C \times F \times T}$) 中，**频域统计量** $s^{(F)} = \operatorname{concat}(\mu^{(F)}, \sigma^{(F)})$ 比通道统计量 $s^{(C)}$ 承载更多域信息 $I(s, d)$，同时也承载任务信息 $I(s, y)$；<br>- **IFN 与 RFN**：Sec. 3 **Eq. (1)** (p. 2) 定义逐频实例归一化 $S_i = \{k \mid k_N = i_N, k_F = i_F\}$；**Eq. (2)** (p. 3) 定义 $\operatorname{RFN}(x) = \lambda \operatorname{LN}(x) + (1-\lambda)\operatorname{IFN}(x)$；<br>- **Freq-MixStyle**：Sec. 4.3 及 **Table 2** (pp. 3–4) 明确提出将 MixStyle 从通道维改为混合**频域统计量**（`Freq-MixStyle` 将 BC-ResNet-8 总体精度从通道版 MixStyle 的 `66.2%` 提升至 `71.3%`，未见域从 `57.6%` 提升至 `67.7%`）。 | 包含时间轴 $T$ 的实值对数梅尔时频谱，按频率 bin 跨 $(C, T)$ 统计或跨实例混合频域统计量。 | 本项目的 `SCM`/`RBD` 张量在预处理阶段已聚合快拍时间窗，双流张量维度为 `[B, 2C_s, E, F]`（无独立时间轴 $T$）。若按 IFN 对单频点跨 $(C_s, E)$ 统计并替换，会直接扭曲该频点上跨水听器孔径的模态振型激发比；因此本项目改为先沿 $(C_s, E)$ 汇聚出逐频对数 RMS 包络 $\ell_b(f) \in \mathbb{R}^F$，再沿**频率轴 $F$** 统计全局谱包络均值 $\mu_b$ 与谱起伏标准差 $\sigma_b$ 并做批内混合，从而在不干扰孔径空间模态分布的前提下扰动全局谱级与谱对比度。 |

---

## 3. 完整数学推导与源码逐行锚定

设经 [`RbdDualStreamStem` / `ScmDualStreamStem`](../../scripts/network_training/neural/models/heads.py#L176-L284) 构造后的未增广双流复张量为：

$$
X_{\text{depth}} \in \mathbb{R}^{B \times 2C_d \times E \times F}, \qquad X_{\text{lag}} \in \mathbb{R}^{B \times 2C_l \times E \times F},
$$

其中 `SCM` 路线 $C_d = 5$（偏移 $\delta_{\text{off}} \in \{0,1,2,4,8\}$），`RBD` 路线 $C_d = 4$（主波场加 $\delta_{\text{off}} \in \{1,2,4\}$），两条路线均满足 $C_l = 2$（原始 Toeplitz 空间滞后流加保相平方根压缩流）；空间行数 $E=21$，频点数 $F \in \{22, 23, 64\}$；通道维前一半为实部、后一半为虚部。

[`_PhasePreservingFilterMix.forward`](../../scripts/network_training/neural/models/complex_bridge_proto_net.py#L80-L119) 在非训练态（`not self.training`）下严格退化为恒等映射（第 `85–86` 行）；在训练态下，全部增益构造过程置于 `with torch.no_grad():` 上下文中执行（第 `90` 行），不向随机采样或批统计量回传梯度。

### 3.1 4 节点分段线性 FilterAugment 谱倾斜（第 `91–104` 行）

固定常量 `db_range = 3.5`（第 `58` 行）。对每条频率轴长度 $F$ 分两种情形构造批次独立、通道–空间共享的对数滤波曲线 $d_{\text{curve}} \in \mathbb{R}^{B \times 1 \times 1 \times F}$：

1. **常规多频点情形（$F \ge 2$，第 `91–99` 行）**：取节点数 $K = \min(F, 4)$（本项目标准工况 $F \in \{22, 23, 64\}$ 下恒有 $K = 4$），独立采样节点 dB 权重并执行零均值中心化：

$$
d_{0,b,k} \stackrel{\text{i.i.d.}}{\sim} \mathcal{U}(-3.5,\, 3.5), \qquad \tilde{d}_{b,k} = d_{0,b,k} - \frac{1}{K}\sum_{m=1}^{K} d_{0,b,m}, \qquad k = 1, \dots, K.
$$

由极值界可知，当某一节点取 $+3.5$、其余 $K-1$ 个节点取 $-3.5$ 时，中心化节点绝对值达到理论上限：

$$
|\tilde{d}_{b,k}| \le \frac{K-1}{K}\cdot 2 \cdot 3.5 = \begin{cases} 5.25\text{ dB}, & K = 4, \\ 3.50\text{ dB}, & K = 2. \end{cases}
$$

随后利用对齐角点的线性插值 `F.interpolate(db_knots, size=F, mode="linear", align_corners=True)` 生成 $K$ 节点（3 段线性）平滑连续滤波曲线 $d_{\text{curve}}(b, f)$（经 `unsqueeze(2)` 广播至 `[B, 1, 1, F]`），并转换为线性振幅增益：

$$
g_{\text{FA}}(b, f) = \exp\!\left(d_{\text{curve}}(b, f)\cdot \frac{\ln 10}{20}\right) = 10^{d_{\text{curve}}(b, f)/20}.
$$

在标准 4 节点工况下，$g_{\text{FA}}(b, f)$ 的理论值域为 $\bigl[10^{-5.25/20},\, 10^{+5.25/20}\bigr] \approx [0.5464,\, 1.8302]$。中心化步骤确保单样本滤波曲线在节点处的平均对数增益精确为 $0\text{ dB}$，主要改变**频带相对斜率**而非无约束整体平移声级。

2. **单频点退化边界情形（$F = 1$，第 `100–103` 行）**：为兼容极小输入单元测试（如 `F=1`），直接采样标量分贝偏置 $d_{\text{curve}}(b, 1) \sim \mathcal{U}(-3.0, 3.0)$，对应 $g_{\text{FA}}(b, 1) \in [10^{-3/20}, 10^{3/20}] \approx [0.7079,\, 1.4125]$。

该 $g_{\text{FA}} \in \mathbb{R}_{>0}^{B \times 1 \times 1 \times F}$ 由 `x_depth` 与 `x_lag` 两条物理流**共同使用**（第 `113–114` 行）。

### 3.2 对数包络 Freq-MixStyle 统计混合（第 `64–78`、`106–117` 行）

当批大小 $B \ge 2$ 时，生成批次随机排列 $\pi \sim \operatorname{Uniform}(\mathfrak{S}_B)$（`torch.randperm(b)`，第 `107` 行）与样本级混合系数（`max_mix_lam = 0.35`，第 `59`、`108–110` 行）：

$$
\lambda_b \stackrel{\text{i.i.d.}}{\sim} \mathcal{U}(0.0,\, 0.35), \qquad b = 1, \dots, B.
$$

对给定复流张量 $S \in \{X_{\text{depth}}, X_{\text{lag}}\}$（记为 $S = [S^{(r)}, S^{(i)}] \in \mathbb{R}^{B \times 2C_s \times E \times F}$，由 `stream.chunk(2, dim=1)` 拆分实虚部，第 `70` 行），静态方法 [`_mix_envelope_gain`](../../scripts/network_training/neural/models/complex_bridge_proto_net.py#L65-L78) 按以下四步计算包络混合增益：

1. **提取单样本逐频对数 RMS 振幅包络（第 `71` 行）**：沿通道维 $C_s$ 与空间维 $E$ 求均方模长并取半对数：

$$
\ell_b(f) = \frac{1}{2}\ln\!\left(\frac{1}{C_s E}\sum_{c=1}^{C_s}\sum_{e=1}^{E} \Bigl(\bigl(S^{(r)}_{b,c,e,f}\bigr)^2 + \bigl(S^{(i)}_{b,c,e,f}\bigr)^2\Bigr) + 10^{-6}\right) \in \mathbb{R}^{B \times 1 \times 1 \times F}.
$$

2. **沿频率轴计算包络一、二阶统计量并标准化（第 `72–74` 行）**：使用总体方差（`correction=0`）统计每个样本的频谱对数均值与对数起伏标准差：

$$
\mu_b = \frac{1}{F}\sum_{f=1}^{F} \ell_b(f), \qquad \sigma_b = \sqrt{\frac{1}{F}\sum_{f=1}^{F} \bigl(\ell_b(f) - \mu_b\bigr)^2 + 10^{-6}}, \qquad \hat{\ell}_b(f) = \frac{\ell_b(f) - \mu_b}{\sigma_b}.
$$

（注：当 $F = 1$ 时，$\ell_b(1) - \mu_b = 0$，$\sigma_b = 10^{-3}$，$\hat{\ell}_b(1) = 0$，分母恒正无奇异。）

3. **与供体样本 $\pi(b)$ 凸混合包络统计量（第 `75–76` 行）**：

$$
\mu_{\text{mix}, b} = (1 - \lambda_b)\mu_b + \lambda_b \mu_{\pi(b)}, \qquad \sigma_{\text{mix}, b} = (1 - \lambda_b)\sigma_b + \lambda_b \sigma_{\pi(b)}.
$$

4. **重构包络差值、对数限幅与指数映射（第 `60`、`77–78` 行）**：取 `max_delta_log = 0.80`，计算混合前后对数包络增量并转换为正乘性增益：

$$
\Delta\ell_b(f) = \operatorname{clip}\!\Bigl(\hat{\ell}_b(f)\sigma_{\text{mix}, b} + \mu_{\text{mix}, b} - \ell_b(f),\; -0.80,\; +0.80\Bigr),
$$

$$
g_{\text{Mix}, b}(f) = \exp\!\bigl(\Delta\ell_b(f)\bigr) \in \bigl[e^{-0.80},\, e^{+0.80}\bigr] \approx [0.4493,\, 2.2255].
$$

双流之间**共享同一对批内配对索引 $\pi$ 与混合比 $\lambda$**，但各自独立计算对数包络与 `mix_d` / `mix_l`（第 `111–112` 行），以适配 `x_depth`（多基线互谱/波场）与 `x_lag`（Toeplitz 空间滞后）不同的通道数与幅值量纲。当 $B < 2$（单样本微批）时，直接跳过包络统计混合（等价于 $g_{\text{Mix}} \equiv 1$，第 `115–117` 行）。

### 3.3 联合增益限幅 `[0.35, 2.85]` 与双流乘法作用（第 `61–62`、`113–119` 行）

将平滑滤波增益与对数包络混合增益相乘，并施以全局实值正增益双边硬限幅（`min_gain = 0.35`、`max_gain = 2.85`，第 `61–62`、`113–117` 行）：

$$
g_{\text{d}}(b, f) = \operatorname{clip}\!\Bigl(g_{\text{FA}}(b, f)\cdot g_{\text{Mix,d}}(b, f),\; 0.35,\; 2.85\Bigr),
$$

$$
g_{\text{l}}(b, f) = \operatorname{clip}\!\Bigl(g_{\text{FA}}(b, f)\cdot g_{\text{Mix,l}}(b, f),\; 0.35,\; 2.85\Bigr),
$$

$$
X_{\text{depth}}^{\text{aug}} = X_{\text{depth}} \odot g_{\text{d}}, \qquad X_{\text{lag}}^{\text{aug}} = X_{\text{lag}} \odot g_{\text{l}}.
$$

**`[0.35, 2.85]` 限幅边界的数值理据**：
- **防止极端乘积放大/塌缩**：未限幅前，$g_{\text{FA}} \cdot g_{\text{Mix}}$ 的最坏联合边界可达 $[0.5464 \times 0.4493,\, 1.8302 \times 2.2255] \approx [0.2455,\, 4.0732]$（约 $[-12.2\text{ dB}, +12.2\text{ dB}]$）。若不加限幅，极端低增益会令局部模态激活跌落至 `ComplexModReLU` 的死区阈值 $-b_c$ 以下，而极端高增益则会向 `_ComplexBatchRenorm2d` 注入长尾方差脉冲。
- **对数/分贝空间近似严格对称**：注意到 $0.35 \times 2.85 = 0.9975 \approx 1.0$，在分贝域下：

$$
20\log_{10}(0.35) \approx -9.12\text{ dB}, \qquad 20\log_{10}(2.85) \approx +9.10\text{ dB},
$$

即限幅区间在物理能量对数尺度上关于 $0\text{ dB}$ 近似完美对称（约 $\pm 9.1\text{ dB}$），从而既保留了足够的谱倾斜与包络扰动自由度，又不破坏训练态批统计期望的无偏性。

---

## 4. 水声复场零相位畸变与系统不变性证明

**定理 4.1（单通道相位与跨阵元互谱相位差严格不变性）**：设在样本 $b$ 与频点 $f$ 处，任意物理流（`x_depth` 或 `x_lag`）在第 $c$ 个复通道、第 $e$ 个空间行处的复数为 $z_{b,c,e,f} = r_{b,c,e,f} + j\,i_{b,c,e,f} = |z_{b,c,e,f}|\,e^{j\theta_{b,c,e,f}}$，其中 $|z_{b,c,e,f}| > 0$。由于增广因子 $g(b, f) \in [0.35, 2.85] \subset \mathbb{R}_{>0}$ 为**严格正实数**且**在通道维 $c$ 与空间维 $e$ 上广播共享**，增广后复数 $z'_{b,c,e,f} = g(b, f)\,z_{b,c,e,f}$ 满足：

1. **单元素复幅角严格零畸变**：

$$
\arg\bigl(z'_{b,c,e,f}\bigr) = \operatorname{atan2}\!\Bigl(g(b,f)\,i_{b,c,e,f},\; g(b,f)\,r_{b,c,e,f}\Bigr) = \operatorname{atan2}\!\Bigl(i_{b,c,e,f},\; r_{b,c,e,f}\Bigr) = \theta_{b,c,e,f}.
$$

2. **任意跨阵元/跨通道互谱相位差严格零畸变**：对同一频点 $f$ 下任意两个空间行（或偏移通道）$(c_1, e_1)$ 与 $(c_2, e_2)$：

$$
\arg\!\Bigl(z'_{b,c_1,e_1,f}\,\bigl(z'_{b,c_2,e_2,f}\bigr)^*\Bigr) = \arg\!\Bigl(g(b,f)^2\,z_{b,c_1,e_1,f}\,z_{b,c_2,e_2,f}^*\Bigr) = \theta_{b,c_1,e_1,f} - \theta_{b,c_2,e_2,f}.
$$

3. **空间相干度指示量单频点精准抵消**：考察 [`_coherence_indicators`](../../scripts/network_training/neural/models/complex_bridge_proto_net.py#L714-L748) 从增广后滞后流 $X_{\text{lag}}^{\text{aug}}$ 提取的三维物理相干指示向量 $c_{\text{ind}} = [\text{log\_energy},\ \text{spatial\_coh},\ \text{freq\_coh}]$（第 `899` 行）：
   - `spatial_coh`（第 `724–727` 行）定义为滞后行 $e \ge 1$ 与零滞后自谱行 $e = 0$ 的模长比值均值；由于 $g_{\text{l}}(b, f)$ 与滞后阶数 $e$ 无关，分子分母同频点增益严格相消（忽略 `1e-8` 分母数值项）：

   $$
   \frac{\bigl|g_{\text{l}}(b,f)\,x_{\text{lag}, e, f}\bigr|}{\bigl|g_{\text{l}}(b,f)\,x_{\text{lag}, 0, f}\bigr|} = \frac{|x_{\text{lag}, e, f}|}{|x_{\text{lag}, 0, f}|} \quad (\text{单频点空间相干度不变}).
   $$

   - `log_energy`（第 `721–722` 行）与 `freq_coh`（第 `731–743` 行，涉及相邻频点 $f$ 与 $f-1$ 的交叉项）则会感知全局谱级调制与平滑频域增益比 $g_{\text{l}}(b, f) / g_{\text{l}}(b, f-1)$，从而在训练期使与 $c_{\text{ind}}$ 相连的 `radial_gate`、`psi_gate` 和 `ld_gate` 同步接受谱倾斜环境正则化。

4. **与干净支持集记忆库的严格隔离契约**：在 [`ComplexBridgeProtoNet._encode_features`](../../scripts/network_training/neural/models/complex_bridge_proto_net.py#L894-L940) 中，当 `use_radial_clean=True` 且处于 `self.training` 时，`filter_mix` **仅作用于训练查询流** `(x_depth_q, x_lag_q)`，而支持集原型累积（`z_dir_clean`, `e_clean`, `z_str_clean`）及径向对数声压统计量 `(running_u_mean, running_u_std)` 严格在 `with torch.no_grad(), self._preserve_norm_stats():` 下基于**未经过 `filter_mix` 的原始双流 `(x_depth_raw, x_lag_raw)`** 计算。这一设计彻底避免了增广包络偏置污染非参数原型库与径向能量基准（详情参见[文档 04](04-batch-renormalization-and-clean-stats.md)）。

---

## 5. 架构演进对比、消融结论与适用边界

### 5.1 本项目三代谱增广实现参数对照

| 演化阶段与所属模型 | 作用位置 | FilterAugment 参数 | Freq-MixStyle 参数 | 触发概率与限幅 |
| :--- | :--- | :--- | :--- | :--- |
| **初代**：[`AudioFilterMixNet`](../../scripts/network_training/neural/models/audio_filter_mix_net.py#L48-L54,L108-L181)（专题 04） | FilterAug 在 Stem 后；MixStyle 在 `early` 阶段后 | `max_knots=5`, `max_db_log=0.45`（自然对数域）, `prob=0.80` | `num_subbands=4`, `alpha=0.30` ($\operatorname{Beta}(0.3,0.3)$), `prob=0.50`, `clamp=[-1.50, 1.50]` | 两阶段概率门控；另附隐空间 C-Mixup（`lambda=0.35`） |
| **统一干级**：[`AudioProtoKernelNet`](../../scripts/network_training/neural/models/audio_proto_kernel_net.py#L55-L120) & [`ComplexBridgeProtoNet`](../../scripts/network_training/neural/models/complex_bridge_proto_net.py#L55-L120)（专题 04/06） | 均在 Stem 之后、骨干之前的 `_PhasePreservingFilterMix` | `n_knots=min(F, 4)`, `db_range=3.5`（分贝域，零均值中心化） | 全局对数 RMS 包络跨频统计混合，`lam ~ U(0, 0.35)`, `max_delta_log=0.80` | 训练期 query 通路 `100%` 激活；联合增益硬限幅 `[0.35, 2.85]` |

### 5.2 实证消融与工程定位摘要

- **专题四 LOO 消融（[`04-audio-small-sample-methods-report.md` §5.1–5.2](../../doc/report/04-audio-small-sample-methods-report.md#51-核心机理发现)）**：在 `audio_ProtoKernelNet`（含 `proto_filter_mix` 显式消融开关）上的 `120` 槽 LOO 实验中，移除 `FilterMix` 在宽带反向满样本 `Q4 @ 100%` 使 MAE 恶化 `+1.85 ± 3.77 m`，在波束域极稀疏 `Q5 @ 12.5%` 造成超额退化 $\Delta\Delta\text{MAE} = +2.79 \pm 12.03\text{ m}$（RMSE 恶化 `+4.15 m`）；而在已被 `RnCLoss` 与原型核充分正则化的 `Q1–Q3` 上整体保持中性至温和正收益（`SCM Q1–Q4 @ 100%` `+0.37 ± 2.22 m`）。
- **在 `ComplexBridgeProtoNet` 中的定位**：[`ComplexBridgeProtoNet`](../../scripts/network_training/neural/models/complex_bridge_proto_net.py#L443) 继承了该经过验证的零参数干级正则器作为查询侧固定物理增广（不额外占用专题 06 的四项正交消融开关预算），并在开启 `use_radial_clean` 时通过 `_preserve_norm_stats()` 干净前向通路将其对支持集记忆库与径向声压基准的潜在偏移完全隔离。

---

## 6. 参考文献

1. **Nam, H., Kim, S.-H., & Park, Y.-H.** (2022). FilterAugment: An acoustic environmental data augmentation method. *Proc. IEEE Int. Conf. Acoust., Speech Signal Process. (ICASSP)*, `arXiv:2110.03282v4`（本地 PDF：[`FilterAugment An Acoustic Environmental Data Augmentation Method.pdf`](../papers_reference/architecture_papers/FilterAugment%20An%20Acoustic%20Environmental%20Data%20Augmentation%20Method.pdf)，Sec. 2–3, pp. 2–3; Sec. 4.2, p. 4）.
2. **Zhou, K., Yang, Y., Qiao, Y., & Xiang, T.** (2021). Domain generalization with MixStyle. *International Conference on Learning Representations (ICLR)*, `arXiv:2104.02008v1`（本地 PDF：[`Domain Generalization with MixStyle.pdf`](../papers_reference/architecture_papers/Domain%20Generalization%20with%20MixStyle.pdf)，Sec. 2.1–2.2, Eqs. (1)–(7), pp. 2–3; Algorithm 1, p. 13）.
3. **Kim, B., Yang, S., Kim, J., Park, H., Lee, J., & Chang, S.** (2022). Domain generalization with relaxed instance frequency-wise normalization for multi-device acoustic scene classification. *Proc. Interspeech*, `arXiv:2206.12513v1`（本地 PDF：[`Domain Generalization with Relaxed Instance Frequency-wise Normalization for Multi-device Acoustic Scene Classification.pdf`](../papers_reference/architecture_papers/Domain%20Generalization%20with%20Relaxed%20Instance%20Frequency-wise%20Normalization%20for%20Multi-device%20Acoustic%20Scene%20Classification.pdf)，Sec. 2–3, Eqs. (1)–(2), pp. 1–3; Sec. 4.3 & Table 2, pp. 3–4）.
