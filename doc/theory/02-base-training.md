# 02. `CPK-Base` 训练机制

> **定位**：本文定义 `CPK-Base` 的四项训练机制。它们决定如何训练和更新原型，不增加前向模块。五个前向模块见 [01 架构模块](01-base-architecture.md)，完整 `CPK-Net` 的七项目标与开关联动见 [07](07-net-objective-and-switches.md)，对照设计见[架构消融任务书](../experiments/ablation/architecture/README.md)。

| 机制 | 一句话说明 | 关键参数 | 评估时 | 章节 |
| :--- | :--- | :--- | :--- | :---: |
| 保相频谱包络增广（*Phase-Preserving Spectral Envelope Augmentation*, **PP-SEA**） | 对双流特征施加平滑的正实频率增益，不改变非零元素相位 | 节点抽样 $\pm3.5\text{ dB}$；混合比 $\mathcal U(0,0.35)$，对数增量限幅 $\pm0.80$；联合限幅 $[0.35,2.85]$ | 关闭 | §1 |
| 原型记忆库更新 | 轮内累积嵌入，轮末按球面 EMA 同步 | $\alpha_{\mathrm{ema}}=0.30$（启用 `URK` 时为 `0.50`） | 冻结，只读 | §2 |
| 支持集构造与自匹配屏蔽 | 当前批次与抽取的批外原型共同匹配，并屏蔽查询自身 | 批外有效原型抽样 `75%` | 查询全部有效原型，不屏蔽 | §3 |
| 联合训练目标 | 主损失、核回归损失和批内连续排序对比（*Rank-N-Contrast*, `RnC`） | 权重 `1`、`0.25`、`0.15`；$\tau=0.20$，$B\ge3$ | 不参与 | §4 |

**审稿边界红线**

1. `PP-SEA` 作用于**归一化后的特征域**，属于**保相特征幅值增广**，不等价于在原始声压上乘以信道传递函数。
2. 节点中心化只约束 4 个锚点自身均值为零，不保证插值后全频格零均值，联合混合与硬限幅也不保证零期望。
3. 只有启用 `URK` 后，原型库更新才与增广隔离，`CPK-Base` 不具备这一隔离。
4. `RnC` 是批内排序监督，不能套用原文的严格有序分离定理，见 §4.1。

训练时各机制的关系如下。

```mermaid
flowchart TD
    H["末端非负模态幅值向量 h (64 维; 开启 CIPK 评估态为校准向量 h_tilde)"] --> PROJ["超球面投影与 L2 归一化 -> 单位方向嵌入 z in S^63"]
    PROJ --> RNC["批内无带宽连续排序对比监督 L_RnC (tau=0.20, B >= 3, 鼓励近标签样本高相似度)"]
    PROJ --> SPLIT{"训练态 vs 评估态"}
    SPLIT -- "训练态: 混合情景支持集" --> MIX["S = 当前批可微支持 || 批外有效历史非空时无放回子采样 max(1, round(0.75 K)) + 有异 ID 时自匹配屏蔽"]
    SPLIT -- "评估态: 严格只读查询" --> READ["只读查询全部已同步有效训练支持原型 M (零测试泄漏, 单样本置换不变)"]
    MEM["情景原型记忆库 M (仅限训练分区, 同轮静止)"] -. "历史冻结原型" .-> MIX
    MEM -. "只读已同步有效原型" .-> READ
    MIX --> KERNEL["方向余弦原型核 Softmax 权重 w_ij (逆温度 gamma_dir in [2, 50])"]
    READ --> KERNEL
    KERNEL --> NW["零阶核加权插值 r_tilde_nw = sum_j w_ij * r_tilde_j 与加权欧氏平均上下文 z_ctx"]
    NW --> RES["学习得到的有界局部残差 delta = 0.60 * tanh(f_res([h, z - z_ctx])) -> 原型预测 r_tilde_proto = r_tilde_nw + delta"]
    H --> RES
    RES --> LOSS["水平距离代理 km 空间协同目标: SmoothL1(r_hat, r) + 0.25*SmoothL1(r_hat_nw, r) + 0.15*L_RnC"]
    PROJ -. "轮内无梯度延迟累积, 轮末球面 EMA 同步 (alpha_ema=0.30; URK 为 0.50)" .-> MEM
```

---

## 1. 保相频谱包络增广（PP-SEA）

```mermaid
flowchart TD
    IN["双流前端归一化后复张量: 深度流 X_dep, 滞后流 X_lag"] --> MODE{"运行模式与通路分流"}
    MODE -- "评估态 或 URK 无增广原型通路" --> BYPASS["严格恒等透传 (零扰动, 保护原型流形与无增广学习特征径向幅值基准)"]
    MODE -- "训练前向 (无梯度增益构造)" --> FA["4 节点中心化分段线性 FilterAugment: 采样 U(-3.5, 3.5) dB -> 节点中心化 -> 线性插值 -> g_FA (双流共享)"]
    MODE -- "训练前向 (批大小 B >= 2)" --> MIX["频轴对数 RMS 包络 Freq-MixStyle: 共享随机置换 pi 与混合比 lambda ~ U(0, 0.35), 双流独立求包络均值/标准差混合 -> 限幅 +-0.80 -> g_Mix,dep 与 g_Mix,lag"]
    FA --> CLAMP["双流联合增益硬限幅 [0.35, 2.85] (近似互为倒数的限幅端点)"]
    MIX --> CLAMP
    CLAMP --> MUL["沿通道与阵元轴广播乘性缩放: X_dep_aug = g_dep,b * X_dep, X_lag_aug = g_lag,b * X_lag"]
    MUL --> OUT["送入 MCRE 查询编码 (非零元素相位与同频跨阵元相位差零畸变)"]
```

### 1.1 设计动机

在 SwellEx-96 `S5` 跨最接近点（CPA）航段泛化任务中（监督标签为基于拖船轨迹的水平距离代理），当训练样本沿时间轴抽稀至 `12.5%`（每象限仅余 `61–81` 个有效训练窗）时，深度网络极易过拟合单一训练航段的声源辐射谱级轮廓、海况背景噪声起伏或局部频响斜率。然而，将常规数据增广迁移至水声复数阵列特征时，必须面对三项关键约束：

1. **视觉几何增广与频域硬掩蔽的结构破坏性**：图像领域的随机翻转、裁剪或旋转会破坏垂直线列阵沿水深的简正波模态次序；而音频事件检测中广泛采用的频域硬掩蔽（SpecAugment Frequency Masking；参见 Nam, Kim, & Park, *ICASSP* 2022, Sec. 2, p. 2 对其“粗暴移除频带信息”的评述）会直接挖空特定频点上的相长/相消干涉采样点，切断跨频干涉纹理的连续性。
2. **保相特征幅值增广与原始物理传递函数的边界区分**：在浅海波导观测中，环境与发射/接收链路的缓变谱级起伏启发了沿频率轴施加平滑正实幅值调制的设计直觉；但须明确，`PP-SEA` 实际作用于**归一化后的双流特征域**，属于**保相特征幅值增广**，并不严格物理等价于在原始声压上乘以某信道传递函数，原因有三：① 将同一正实增益 $g$ 同时乘在线性滞后通道 $L$ 与平方根压缩通道 $\mathcal{S}(L)$ 上，一般满足 $g\,\mathcal{S}(L) \ne \mathcal{S}(gL)$；② 深度流与滞后流的 `Freq-MixStyle` 增益（$g_{\mathrm{Mix,dep}}$ 与 $g_{\mathrm{Mix,lag}}$）相互独立，二者通常不等；③ 若在数据生成阶段的原始声压前施加同频公共标量增益，则会在逐频单位 $\ell_2$ 归一化中被直接抵消至数值保护下限量级。
3. **复相位保护、阵元幅度剖面与原型流形隔离**：对复特征实部与虚部施加不等缩放会直接破坏复数辐角及互谱的 Hermitian 对称性；而若对不同阵元施加独立的正实对角加权矩阵 $\mathbf{D}$，虽然合同变换 $\mathbf{D}\mathbf{C}\mathbf{D}^{\mathrm{H}}$ **仍然保持**互谱矩阵的 Hermitian 对称性、半正定性以及全部非零非对角元素的复相位角，但它会改变**阵元间的幅度加权（即沿深度的模态幅值剖面）**。因此，`PP-SEA` 令正实增益在同一频点沿通道维与空间维完全共享，从而同时保持单元素相位、同频跨阵元相位差与阵元间相对幅值剖面。开启 **`URK`** 时，记忆库刷新改走无增广通路；`CPK-Base` 则直接用增广后的嵌入更新原型。

为此，保相频谱包络增广（**PP-SEA**）作为零参数、无梯度特征域增广模块紧接于双流深度–空间滞后前端之后，仅在训练前向中激活：通过“4 节点中心化分段线性谱倾斜 + 频轴对数均方根包络统计混合 + 近似互为倒数限幅端点的正实硬限幅”，在严格保持非零复元素相位零畸变的同时合成平滑特征幅值扰动。

设双流前端输出的原始未增广双流复张量为 $\mathbf{X}_{\mathrm{dep}} \in \mathbb{C}^{B \times C_d \times M \times F}$（`SCM`: $C_d=5$；`RBD`: $C_d=4$）与 $\mathbf{X}_{\mathrm{lag}} \in \mathbb{C}^{B \times C_l \times M \times F}$（双路均为 $C_l=2$），其中 $M=21$，$F \in \{22, 64\}$。在评估态下，`PP-SEA` 严格退化为恒等映射；在训练态下，全部增广增益均在阻断梯度回传的条件下构造，不向随机采样或批包络统计量回传任何梯度。

### 1.2 4 节点中心化分段线性 FilterAugment 谱倾斜

设定原始分贝抽样半宽 $\Delta_{\mathrm{dB}} = 3.5\text{ dB}$，对每条频率轴长度为 $F$ 的输入构造批次独立、通道与空间阵元共享的平滑滤波曲线 $d_{\mathrm{curve}}(b, f)$：

1. **常规多频点情形（$F \ge 2$）**：取等距锚点数 $K = \min(F, 4)$（本项目标准窄带与宽带工况下恒有 $K=4$），独立抽取节点分贝权重并执行**节点中心化（knot centering）**：
   $$d_{0,b,k} \stackrel{\mathrm{i.i.d.}}{\sim} \mathcal{U}(-3.5,\, +3.5), \qquad \tilde{d}_{b,k} = d_{0,b,k} - \frac{1}{K}\sum_{m=1}^{K} d_{0,b,m}, \qquad k = 1, \dots, K.$$
   **极值界分析**：当单一节点取 $+3.5\text{ dB}$ 而其余 $K-1$ 个节点取 $-3.5\text{ dB}$ 时，中心化节点达到理论绝对值上限：
   $$\bigl|\tilde{d}_{b,k}\bigr| \le \frac{K-1}{K}\cdot 2\Delta_{\mathrm{dB}} = \begin{cases} 5.25\text{ dB}, & K = 4, \\ 3.50\text{ dB}, & K = 2. \end{cases}$$
   随后对 $\{\tilde{d}_{b,k}\}_{k=1}^{K}$ 沿频率轴执行端点对齐的分段线性插值（$K=4$ 时构成 3 段连续线性折线），得到平滑分贝滤波曲线 $d_{\mathrm{curve}}(b, f)$，并映射为严格正实线性振幅增益：
   $$g_{\mathrm{FA}}(b, f) = \exp\!\left(d_{\mathrm{curve}}(b, f)\cdot \frac{\ln 10}{20}\right) = 10^{d_{\mathrm{curve}}(b, f)/20}.$$
   在标准 $K=4$ 工况下，$g_{\mathrm{FA}}(b, f)$ 的理论值域为 $\bigl[10^{-5.25/20},\, 10^{+5.25/20}\bigr] \approx [0.5464,\, 1.8302]$。需要说明的是，**节点中心化仅令 4 个锚点自身的均值为零，并不能保证离散线性插值后全频格的均值严格为零**（因连续区间上两端锚点的梯形积分权重为内部锚点的一半，而在离散 $64$ 格点端点对齐插值下 4 个锚点的有效权重为 $(11/64,\, 21/64,\, 21/64,\, 11/64)$，两端权重近似为内部的一半；例如 4 个中心化节点 $[3, -1, -1, -1]\text{ dB}$ 在 $64$ 个均匀频点索引上线性插值后全频格均值精确为 $-20/64 = -0.3125\text{ dB}$）。
2. **单频点退化边界情形（$F = 1$）**：当仅含单频点时，直接采样标量分贝偏置 $d_{\mathrm{curve}}(b, 1) \sim \mathcal{U}(-3.0, +3.0)$，对应 $g_{\mathrm{FA}}(b, 1) \in [0.7079, 1.4125]$。

滤波增益 $g_{\mathrm{FA}}(b, f) \in \mathbb{R}_{>0}$ 由深度流 $\mathbf{X}_{\mathrm{dep}}$ 与空间滞后流 $\mathbf{X}_{\mathrm{lag}}$ **共同使用**，以维持双流间的谱倾斜趋势一致。

### 1.3 频轴对数均方根包络 Freq-MixStyle 统计混合

当小批大小 $B \ge 2$ 时，抽取批次随机置换 $\pi \sim \operatorname{Uniform}(\mathfrak{S}_B)$ 及样本级连续均匀混合比：

$$\lambda_b \stackrel{\mathrm{i.i.d.}}{\sim} \mathcal{U}(0.0,\, 0.35), \qquad b = 1, \dots, B.$$

对任意复流张量 $\mathbf{S} \in \{\mathbf{X}_{\mathrm{dep}}, \mathbf{X}_{\mathrm{lag}}\}$（复通道数为 $C_s \in \{C_d, C_l\}$，实虚部分别记为 $S^{(r)}, S^{(i)}$），按四步构造频轴对数包络混合增益：

1. **提取单样本逐频对数均方根（RMS）振幅包络**：沿复通道维 $C_s$ 与空间阵元/滞后维 $M$ 聚合均方模长并取半对数：
   $$\ell_b(f) = \frac{1}{2}\ln\!\left(\frac{1}{C_s M}\sum_{c=1}^{C_s}\sum_{m=1}^{M}\Bigl(\bigl(S^{(r)}_{b,c,m,f}\bigr)^2 + \bigl(S^{(i)}_{b,c,m,f}\bigr)^2\Bigr) + 10^{-6}\right), \qquad f = 1, \dots, F.$$
2. **沿频率轴计算一、二阶总体统计量并标准化**：
   $$\mu_b = \frac{1}{F}\sum_{f=1}^{F}\ell_b(f), \qquad \sigma_b = \sqrt{\frac{1}{F}\sum_{f=1}^{F}\bigl(\ell_b(f) - \mu_b\bigr)^2 + 10^{-6}}, \qquad \hat{\ell}_b(f) = \frac{\ell_b(f) - \mu_b}{\sigma_b}.$$
   （在 $F=1$ 退化情形下，$\ell_b(1)-\mu_b=0$ 且 $\sigma_b = 10^{-3}$，分母恒正无奇异。）
3. **与供体样本 $\pi(b)$ 凸混合频谱包络统计量**：
   $$\mu_{\mathrm{mix},b} = (1 - \lambda_b)\,\mu_b + \lambda_b\,\mu_{\pi(b)}, \qquad \sigma_{\mathrm{mix},b} = (1 - \lambda_b)\,\sigma_b + \lambda_b\,\sigma_{\pi(b)}.$$
4. **重构对数包络增量、双边限幅与指数映射**：施加对数限幅 $\Delta_{\max} = 0.80$ 并还原为正实乘性增益：
   $$\Delta\ell_b(f) = \operatorname{clip}\!\Bigl(\hat{\ell}_b(f)\,\sigma_{\mathrm{mix},b} + \mu_{\mathrm{mix},b} - \ell_b(f),\; -0.80,\; +0.80\Bigr),$$
   $$g_{\mathrm{Mix},b}(f) = \exp\!\bigl(\Delta\ell_b(f)\bigr) \in \bigl[e^{-0.80},\, e^{+0.80}\bigr] \approx [0.4493,\, 2.2255].$$

深度流与滞后流**共享同一对批内配对置换 $\pi$ 与混合比 $\lambda$**，但各自独立计算对数 RMS 包络与增益 $g_{\mathrm{Mix,dep},b}(f),\, g_{\mathrm{Mix,lag},b}(f)$，以适应多基线深度流与空间滞后流各自不同的通道数与幅值动态范围。当 $B < 2$（单样本微批）时，跳过包络混合（等价于 $g_{\mathrm{Mix}} \equiv 1$）。

### 1.4 联合正实增益限幅 $[0.35, 2.85]$ 与双流乘性作用

将分段线性谱倾斜增益与对数包络混合增益相乘，并施加全局双边硬限幅 $[0.35, 2.85]$ 后广播乘性作用于双流复张量：

$$g_{\mathrm{dep},b}(f) = \operatorname{clip}\!\Bigl(g_{\mathrm{FA}}(b, f)\cdot g_{\mathrm{Mix,dep},b}(f),\; 0.35,\; 2.85\Bigr),$$

$$g_{\mathrm{lag},b}(f) = \operatorname{clip}\!\Bigl(g_{\mathrm{FA}}(b, f)\cdot g_{\mathrm{Mix,lag},b}(f),\; 0.35,\; 2.85\Bigr),$$

$$\mathbf{X}_{\mathrm{dep}}^{\mathrm{aug}}[b, c, m, f] = g_{\mathrm{dep},b}(f)\,\mathbf{X}_{\mathrm{dep}}[b, c, m, f], \qquad \mathbf{X}_{\mathrm{lag}}^{\mathrm{aug}}[b, c, m, f] = g_{\mathrm{lag},b}(f)\,\mathbf{X}_{\mathrm{lag}}[b, c, m, f].$$

**限幅区间 $[0.35, 2.85]$ 的双重数值理据**：
1. **防范极端乘积塌缩与方差脉冲**：未限幅前，联合乘积 $g_{\mathrm{FA}}\cdot g_{\mathrm{Mix}}$ 的最坏理论区间可达 $[0.5464\times 0.4493,\, 1.8302\times 2.2255] \approx [0.2455,\, 4.0732]$（约 $\pm 12.2\text{ dB}$）。过低增益会将局部特征压至极小幅值，而过高增益则会向批归一化/重归一化层注入长尾方差脉冲。
2. **近似互为倒数的限幅端点**：注意到 $0.35 \times 2.85 = 0.9975 \approx 1.0$，在分贝域下：
   $$20\log_{10}(0.35) \approx -9.12\text{ dB}, \qquad 20\log_{10}(2.85) \approx +9.10\text{ dB}.$$
   两个限幅端点近似互为倒数（对数域边界约 $\pm 9.1\text{ dB}$）；但须说明，由于联合乘积混合与非对称截断的共同作用，节点中心化叠加该限幅并不保证增广后对数增益或能量的期望严格为零。

### 1.5 相位保真与原型生成条件

**定理 1.1（非零复元素相位与同频跨阵元相位差零畸变）**：设样本 $b$ 在频点 $f$、复通道 $c$ 与空间行 $m$ 处的非零复数为 $z_{b,c,m,f} = |z_{b,c,m,f}|\,e^{\mathrm{j}\theta_{b,c,m,f}}$。因任一复流的增益因子 $g_b(f) \in \{g_{\mathrm{dep},b}(f),\, g_{\mathrm{lag},b}(f)\} \subset [0.35, 2.85] \subset \mathbb{R}_{>0}$ 为**严格正实标量**且**在通道维 $c$ 与空间维 $m$ 上完全广播共享**，增广后复数 $z'_{b,c,m,f} = g_b(f)\,z_{b,c,m,f}$ 满足：
1. **单元素复辐角不变**：
   $$\arg\bigl(z'_{b,c,m,f}\bigr) = \operatorname{atan2}\!\Bigl(g_b(f)\operatorname{Im} z_{b,c,m,f},\; g_b(f)\operatorname{Re} z_{b,c,m,f}\Bigr) = \theta_{b,c,m,f}.$$
2. **同频任意跨阵元/跨通道互谱相位差不变**：对同一频点 $f$ 下任意两个空间或基线位置 $(c_1, m_1)$ 与 $(c_2, m_2)$：
   $$\arg\!\Bigl(z'_{b,c_1,m_1,f}\,\bigl(z'_{b,c_2,m_2,f}\bigr)^*\Bigr) = \arg\!\Bigl(g_b(f)^2\,z_{b,c_1,m_1,f}\,z_{b,c_2,m_2,f}^*\Bigr) = \theta_{b,c_1,m_1,f} - \theta_{b,c_2,m_2,f}.$$

**性质 1.2（增广与原型记忆库的关系）**：在 `CPK-Base` 中，同一次增广前向的嵌入既作查询和批内支持，也在轮末写入记忆库，因此**原型带有增广扰动，而评估查询没有**。关闭 `PP-SEA` 会同时改变训练正则化和原型的生成条件，消融结果应解释为两者的联合影响。在 `CPK-Net` 中启用 **`URK`** 后，`PP-SEA` 被限定于**训练查询通路**，而写入支持集记忆库 $\mathcal{M}$ 的原型表征 $(\mathbf{z}^{\mathrm{sup}}, e^{\mathrm{sup}}, \mathbf{s}^{\mathrm{sup}})$ 以及径向对数均方根幅值的滑动统计量 $(\mu_u, \sigma_u)$ 均在无梯度与归一化统计保护下，基于未经 `PP-SEA` 扰动的原始双流 $(\mathbf{X}_{\mathrm{dep}}, \mathbf{X}_{\mathrm{lag}})$ 提取（共享主干权重与查询侧运行统计仍受增广训练影响）。

增广对相干描述符的影响只涉及扩展机制，见 [07](07-net-objective-and-switches.md) §2.6。

---

## 2. 原型记忆库更新

### 2.1 记忆库结构与零泄漏契约

设有效训练子集包含 $N_{\mathrm{tr}} \ge 2$ 个互异样本身份索引 $\{id_1, \dots, id_{N_{\mathrm{tr}}}\}$ 及其对应**基于拖船轨迹的水平距离代理**标签 $r_j \in \mathbb{R}_{>0}$（单位：km，由拖船与垂直线列阵经纬度地表距离按分析窗中心插值得到，而非包含水下声源与阵元深度的三维物理斜距）。仅基于训练子集计算距离均值 $\mu_r$ 与**总体标准差** $\sigma_r$（`ddof=0`，以区别于多随机种子实验指标报告所用的样本标准差 `ddof=1`），定义标准化距离坐标：

$$\tilde{r}_j = \frac{r_j - \mu_r}{\sigma_r}, \qquad j = 1, \dots, N_{\mathrm{tr}}.$$

支持集情景原型记忆库 $\mathcal{M}$ 严格按训练分区样本身份升序建立固定槽位：

$$\mathcal{M} = \Bigl\{\bigl(\mathbf{z}_j^{\mathrm{sup}},\; \tilde{r}_j,\; v_j\bigr)\Bigr\}_{j=1}^{N_{\mathrm{tr}}}, \qquad \mathbf{z}_j^{\mathrm{sup}} \in \mathbb{S}^{63},\quad v_j \in \{0, 1\},$$

其中 $v_j$ 为原型有效性标记（初始化全为 $0$，在对应训练样本首次完成轮末同步后置 $1$）。（注：当在完整 `CPK-Net` 中分别启用扩展机制 **`URK`** 与 **`CIPK`** 时，记忆库槽位扩展为 $\mathcal{M} = \{(\mathbf{z}_j^{\mathrm{sup}}, e_j^{\mathrm{sup}}, \mathbf{s}_j^{\mathrm{sup}}, \tilde{r}_j, v_j)\}_{j=1}^{N_{\mathrm{tr}}}$，同步记录标准化径向对数幅值坐标 $e_j^{\mathrm{sup}} \in [-4, 4]$ 与单位跨频干涉嵌入 $\mathbf{s}_j^{\mathrm{sup}} \in \mathbb{S}^{47}$。）

原型槽位数等于拟合样本数，不计入可训练参数，但会随标签数增加推理存储。

**零泄漏双门禁契约**：训练期每一步前向与损失计算均强制核验两项不变量：① 当前批次全部样本身份均严格归属于训练分区索引集合；② 批次距离代理标签与记忆库对应槽位记录的 $r_j$ 在浮点容差内逐样本完全一致。任何验证集或测试集样本在任何阶段均无权进入记忆库槽位或触发同步写入。

### 2.2 轮内累积与轮末球面 EMA 同步

**支持集零泄漏与同轮几何平稳性**：情景查询必须从契约与实现上杜绝验证/测试窗混入支持集；同时，若在训练步内实时覆盖记忆库，同轮不同批次将面对持续漂移的非平稳支持几何，引发检索振荡。

1. **轮内静止与延迟累积（Epoch-Consistent Memory）**：在单个训练轮次的全部小批更新中，已同步原型 $\{\mathbf{z}_j^{\mathrm{sup}}\}$ 始终保持冻结静止，使同轮各批次面对一致的支持集几何。各批次仅将阻断梯度的单位嵌入 $\operatorname{sg}(\mathbf{z}_i)$ 按样本槽位累加至轮内临时求和缓冲 $\mathbf{A}_j \leftarrow \mathbf{A}_j + \operatorname{sg}(\mathbf{z}_i)$ 与计数缓冲 $n_j \leftarrow n_j + 1$。
2. **轮末球面指数移动平均同步**：每轮结束后，对本轮全部观测样本（$n_j > 0$）计算轮内平均方向向量并重投影至单位超球面：
   $$\bar{\mathbf{z}}_j = \operatorname{L2Norm}\!\left(\frac{\mathbf{A}_j}{n_j}\right) \in \mathbb{S}^{63}.$$
   设历史原型保留系数为 $\alpha_{\mathrm{ema}} \in (0, 1)$（在 `CPK-Base` 中取 $\alpha_{\mathrm{ema}} = 0.30$；在完整 `CPK-Net` 开启 **`URK`** 无增广原型同步后提升至 $\alpha_{\mathrm{ema}} = 0.50$ 以进一步平滑跨轮方差）：
   - 若该槽位尚未初始化（$v_j = 0$），直接赋值为 $\mathbf{z}_j^{\mathrm{sup,new}} = \bar{\mathbf{z}}_j$ 并置 $v_j = 1$（不与零向量做 EMA 混合）；
   - 若已有效（$v_j = 1$），执行球面线性混合后再归一化：
     $$\mathbf{z}_j^{\mathrm{sup,new}} = \operatorname{L2Norm}\!\Bigl(\alpha_{\mathrm{ema}}\,\mathbf{z}_j^{\mathrm{sup,old}} + (1 - \alpha_{\mathrm{ema}})\,\bar{\mathbf{z}}_j\Bigr) \in \mathbb{S}^{63}.$$

**原型与评估查询的生成条件不同**：在 `CPK-Base` 中，原型来自增广后的训练前向，使用批统计量，并跨越一轮内的多次参数更新；评估查询不增广，使用滑动统计量和当前参数。`URK` 针对的就是这一差异。

同步完毕后立即清空轮内全部临时累积缓冲。完整记忆库状态随模型检查点持久化保存，确保续训与推理恢复时几何状态一致。

### 2.3 评估期只读与置换不变性

**定理 2.1（评估期严格只读、单样本置换不变性与批切分无关性）**：在验证与测试评估态下，模型严格仅以记忆库中全部**已同步的有效训练槽位** $\mathcal{M}_{\mathrm{val}} = \{j \mid v_j = 1\}$ 作为只读支持集——既不将同批其他测试样本混入支持集，也不施加样本身份屏蔽，且绝不向轮内缓冲写入任何状态。因此，对任意测试查询序列 $\{\mathbf{X}_i\}_{i=1}^{N_{\mathrm{te}}}$，每个测试样本的输出 $\hat{r}_i$ 仅是其自身输入 $\mathbf{X}_i$ 与固定训练集记忆库 $\mathcal{M}_{\mathrm{val}}$ 的确定性函数，满足**单样本置换不变性**与**评估批切分无关性**。

---

## 3. 支持集构造与自匹配屏蔽

### 3.1 训练期混合支持集

在训练阶段，遵循 Matching Networks 的情景训练对齐原则（Vinyals et al., 2016, Sec. 2.2, Eq. (2), p. 4），当前小批 $B$ 个样本先直接置于支持集前端（保留端到端可微梯度）：

$$S_{\mathrm{batch}} = \Bigl\{\bigl(\mathbf{z}_i,\; \tilde{r}_i,\; id_i\bigr)\Bigr\}_{i=1}^{B}.$$

当历史轮次已同步出有效原型时，提取所有**不在当前批次内**的有效历史原型槽位集合 $\mathcal{M}_{\mathrm{out}} = \{m \mid v_m = 1 \wedge m \notin \mathcal{I}_{\mathrm{batch}}\}$。为控制大样本查询复杂度（Vinyals et al., 2016, Sec. 5, p. 8）并注入情景结构随机正则化，**仅在 $\mathcal{M}_{\mathrm{out}}$ 非空时**按固定比例 $q_{\mathrm{sub}} = 0.75$ 从 $\mathcal{M}_{\mathrm{out}}$ 中**无放回随机子采样** $K_{\mathrm{mem}} = \max\bigl(1,\, \operatorname{round}(0.75\,|\mathcal{M}_{\mathrm{out}}|)\bigr)$ 个冻结历史原型构成 $S_{\mathrm{mem}}$（当 $\mathcal{M}_{\mathrm{out}}$ 为空时不执行采样，$S_{\mathrm{mem}} = \emptyset$），记忆库原型不传递梯度。两者拼接形成当步混合支持集：

$$S = S_{\mathrm{batch}} \;\Vert\; S_{\mathrm{mem}}, \qquad |S| = B + K_{\mathrm{mem}}.$$

**两种支持来源**：批内支持是本次前向的实时嵌入，梯度同时流经查询和支持样本；批外支持是上一轮末同步的原型，只有查询一侧得到梯度。首轮记忆库为空，仅有批内支持。评估时全部支持都来自记忆库。

### 3.2 自匹配屏蔽

**自匹配屏蔽（Self-Match Masking）**：由于当前批样本同时作为查询与支持集前端成员出现，若允许样本 $i$ 匹配自身槽位，因 $\langle\mathbf{z}_i, \mathbf{z}_i\rangle = 1$ 达到余弦上界，Softmax 注意力将坍缩为 $w_{ii} \to 1$，使模型退化为恒等自复制器。因此，定义身份匹配矩阵 $m_{ij} = \mathbb{I}(id_i = id_j^{\mathrm{sup}})$ 与异 ID 候选存在指示 $a_i = \bigvee_{j=1}^{|S|} (\neg m_{ij})$，构造有效屏蔽掩码：

$$M_{ij}^{\mathrm{self}} = m_{ij} \wedge a_i.$$

**仅当支持集中至少存在一个异 ID 候选（$a_i = 1$）时**，在计算核归一化权重前将 $M_{ij}^{\mathrm{self}} = 1$ 位置的对数核得分置为 $-\infty$，迫使每个训练样本依赖其他训练样本预测自身距离；若出现所有候选均与查询同 ID 的极端单身份退化情形（$a_i = 0$），则自动保留单身份回退、不屏蔽自身，避免全 $-\infty$ 导致的数值奇异。

该屏蔽是训练机制，与[留一法机制消融](../experiments/ablation/leave-one-out/README.md)无关。它只按样本身份判断，长窗配置下时间重叠的相邻窗仍可互相匹配，其影响尚未测量。

---

## 4. 联合训练目标

### 4.1 无需设定物理核带宽的批内连续排序监督（`RnC`）

**无带宽超参的连续嵌入排序监督需求**：当样本从 `100%` 抽稀至 `12.5%` 时，相邻训练锚点的距离间距扩大数倍。依赖固定物理距离核带宽（如固定 $\tau_r = 0.08\text{ km}$）或硬矩形距离阈值的对比损失容易出现正样本枯竭；嵌入空间需要一种**无需设定物理核带宽的批内排序监督**，持续鼓励标签距离更近的样本获得更高的嵌入相似度，缓解稀疏特征流形碎片化（Zha et al., 2023, Fig. 1, pp. 1–2）。

为在跨密度抽稀条件下持续塑造有序嵌入几何，对批内单位嵌入 $\{\mathbf{z}_i\}_{i=1}^{B}$ 与停止梯度的水平距离代理标签 $\{r_i\}_{i=1}^{B}$ 施加批内连续排序对比损失（Rank-N-Contrast, `RnC`; Zha et al., 2023）。当小批大小 $B < 3$ 时（无法构成至少一对有序距离三元组比较），该项恒为零；当 $B \ge 3$ 时，定义标签距离差 $d_{ik} = |r_i - r_k|$、固定温度缩放余弦相似度 $s_{ij} = \langle\mathbf{z}_i, \mathbf{z}_j\rangle / \tau$（默认温度 $\tau = 0.20$）及排位不近于正样本候选 $j$ 的分母集合（固定距离容差 $10^{-6}\text{ km}$）：

$$\mathcal{S}_{i,j} = \Bigl\{k \in \{1, \dots, B\}\setminus\{i\} \;\Big|\; d_{ik} \ge d_{ij} - 10^{-6}\Bigr\},$$

批内 `RnC` 损失定义为全部 $B(B-1)$ 个有序样本对的平均负对数似然：

$$\mathcal{L}_{\mathrm{RnC}}(\mathbf{z}, r) = \frac{1}{B(B-1)}\sum_{i=1}^{B}\sum_{\substack{j=1 \\ j \neq i}}^{B}\left[\operatorname{logsumexp}_{k \in \mathcal{S}_{i,j}}\bigl(s_{ik}\bigr) - s_{ij}\right] = \frac{1}{B(B-1)}\sum_{i=1}^{B}\sum_{\substack{j=1 \\ j \neq i}}^{B} -\ln\frac{\exp\bigl(\langle\mathbf{z}_i, \mathbf{z}_j\rangle / \tau\bigr)}{\sum_{k \in \mathcal{S}_{i,j}}\exp\bigl(\langle\mathbf{z}_i, \mathbf{z}_k\rangle / \tau\bigr)}.$$

**理论前提与在 `CPK-Net` 中的适用边界**：Zha et al. (2023, Sec. 4, Def. 1 & Thms. 1–3, pp. 4–5; App. A–B, pp. 14–17) 证明了 $\mathcal{L}_{\mathrm{RnC}}$ 存在由相等标签重数决定的下界 $L^\star$，且在损失充分逼近 $L^\star + \epsilon$ 的前提下可推出 $\delta_{\mathrm{ord}}$-有序分离性质（对任意 $d_{ij} < d_{ik}$ 有 $s_{ij} > s_{ik} + 1/\delta_{\mathrm{ord}}$）。但该严格分离定理**不能直接套用于 `CPK-Net` 的当前实现**：
1. 在单位超球面 $\mathbb{S}^{63}$ 上采用固定温度 $\tau = 0.20$ 的余弦相似度时，得分严格有界于 $s_{ij} \in [-5, +5]$（任意两对得分差最大不超过 $10$），因此只要批内存在互异的标签距离，对任何 $\delta_{\mathrm{ord}} \le 0.1$ 均不可能在代数上满足 $s_{ij} - s_{ik} > 1/\delta_{\mathrm{ord}} \ge 10$；
2. 本文采用**批内单视图**形式、固定 $10^{-6}\text{ km}$ 距离容差，并将 $\mathcal{L}_{\mathrm{RnC}}$ 嵌入含回归损失的多项联合目标中协同优化；同时，不同抽稀密度下的小批采样会改变实际参与批内排序比较的样本对分布。

因此，在 `CPK-Base` / `CPK-Net` 中，应将 $\mathcal{L}_{\mathrm{RnC}}$ 精确界定为**无需设定物理核带宽的批内排序监督，用于鼓励标签距离更近的样本获得更高的嵌入相似度**：由于 $\mathcal{S}_{i,j}$ 仅依赖序关系 $d_{ik} \ge d_{ij} - 10^{-6}$，不含物理距离核带宽超参，在 `100% -> 12.5%` 抽稀引起相邻样本间距放大时仍无需手动重调核带宽。

### 4.2 基座联合目标

最终，`CPK-Base` 在水平距离代理（km）空间直接构建端到端联合训练目标（`SmoothL1` 阈值 $\beta_{\mathrm{hub}} = 0.5\text{ km}$）：

$$\mathcal{L}_{\mathrm{base}} = \operatorname{SmoothL1}_{0.5}(\hat{r},\, r) + 0.25\,\operatorname{SmoothL1}_{0.5}(\hat{r}_{\mathrm{nw}},\, r) + 0.15\,\mathcal{L}_{\mathrm{RnC}}(\mathbf{z},\, r).$$

其中 `0.25` 权重的纯核锚点监督 $\operatorname{SmoothL1}_{0.5}(\hat{r}_{\mathrm{nw}}, r)$ 直接监督核插值，设计意图是避免残差头取代原型检索，实际作用有待[架构消融](../experiments/ablation/architecture/README.md)检验；`0.15` 权重的 $\mathcal{L}_{\mathrm{RnC}}$ 则与方向原型核共享同构的单位球面余弦度量，实现嵌入排序几何与核逆温度 $\gamma_{\mathrm{dir}}$ 的单阶段协同优化。（在完整 `CPK-Net` 中，该目标进一步叠加 `CIPK` 跨频锚点/排序项与 `GHLD` 密度加权 KL/SmoothL1 项。）

关闭局部残差会连带取消核回归损失，见 [07](07-net-objective-and-switches.md) §2.4。默认训练配置见同篇 §2.5。

---

## 5. 历史证据与适用边界

> 以下结论来自 SWellEx-96 `S5` 单一事件、固定划分和固定验证集（`140` 或 `160` 窗）的历史协议，每组 3 个随机种子。数值以所链报告为准，不能直接当作新协议下的结论。

### 5.1 PP-SEA

1. **尚无 `CPK-Base` 上的直接证据**。专题 04 在早期一维频轴主干上关闭该增广，`SCM Q1–Q4` 的平均变化小于种子间波动，方向也随标签密度改变。见[专题 04 报告](../report/04-audio-small-sample-methods-report.md) §5。
2. **步内写库的对照不属于增广消融**。专题 05 同时移除步内写库和跨批对比后误差下降，说明不宜在训练步内更新原型，但不能说明增广本身的作用。见[专题 05 报告](../report/05-waveguide-prototype-fusion-report.md) §5.1。
3. **两种操作共用一个开关**。随机频率增益与包络混合尚未分别检验。`PP-SEA` 对 `CPK-Base` 的作用由[架构消融](../experiments/ablation/architecture/README.md)检验。
4. **不等于物理信道变化**。`PP-SEA` 不改变简正波的色散关系，也不等价于原始声压的信道传递函数，不能替代针对声速剖面或海底参数变化的物理域迁移。

### 5.2 原型更新、支持集与 `RnC`

以下实验使用早期主干或早期融合架构，**不能作为 `CPK-Base` 各机制的贡献**。

1. **`RnC`**　专题 04 在 12.5% 标签下移除 `RnC` 后误差明显上升，100% 标签下变化小于种子间波动。见[专题 04 报告](../report/04-audio-small-sample-methods-report.md) §5。
2. **轮末同步**　专题 05 同时移除步内写库和跨批对比后误差下降，因此当前设计采用轮末同步和批内 `RnC`。两项改动的贡献未分开。见[专题 05 报告](../report/05-waveguide-prototype-fusion-report.md) §5.1。
3. **批外支持与核回归损失**　均无历史对照，由[架构消融](../experiments/ablation/architecture/README.md)检验。

---

## 6. 与既有文献的本质差异对照

### 6.1 PP-SEA

| 原始文献 | 原文精确理论锚点（已核验 PDF 原文） | 原文任务与输入假设 | `PP-SEA` 的水声复场重构与本质差异 |
| :--- | :--- | :--- | :--- |
| **FilterAugment**<br>Nam, Kim, & Park (*ICASSP* 2022) | Sec. 3.1–3.2 (pp. 2–3, Fig. 1(c) & Fig. 2(b))：随机抽取 $n$ 个频带与 $n+1$ 个边界点分贝权重，线性插值后加性叠加于对数梅尔谱；Sec. 4.2 (p. 4)：SED 取 `(-6, 6) dB`，SV 取 `(-1.5, 1.5) dB` | 实值对数梅尔时频谱（对数域加法等价线性谱乘法）；随机非均匀带宽划分 | ① 采用等距 $K=\min(F,4)$ 节点与**节点中心化**（约束 4 个锚点自身平均分贝偏置为零，而非保证离散插值全频格严格零均值），兼容 $F=22, 64$ 乃至 $F=1$ 边界；<br>② 映射为正实振幅增益 $10^{d/20}$ 并**乘性共享**施加于归一化后的双流复特征全部通道与阵元行，实现非零元素零相位畸变 |
| **MixStyle**<br>Zhou, Yang, Qiao, & Xiang (*ICLR* 2021) | Sec. 2.1–2.2, **Eqs. (1)–(7)** (p. 3) 及 App. A.1 **Algorithm 1** (p. 13)：对无域标签批次随机置换 $\tilde{x}=\operatorname{Shuffle}(x)$，在**通道维**混合空间均值与标准差并直接对特征执行仿射替换（$\lambda\sim\operatorname{Beta}(0.1,0.1)$，$p=0.5$） | 图像 2D CNN 实值隐层特征，直接仿射减均值加偏移以合成视觉风格 | ① **避免对复特征实虚部直接做仿射减均值加偏移**（否则破坏复相位角与跨样本相对幅值基准），改为先抽取一维对数 RMS 谱包络并在包络域混合后还原为正实乘性增益；<br>② 以 $\lambda\sim\mathcal{U}(0, 0.35)$ 替代对称 Beta 分布，将最大包络混合比例约束在 `35%` 以内 |
| **Freq-MixStyle / RFN**<br>Kim et al. (*Interspeech* 2022) | Sec. 2.1–2.2 (pp. 1–2, Fig. 1–2) 互信息分析表明频域统计量比通道统计量携带更丰富域信息；Sec. 3 **Eqs. (1)–(2)** (pp. 2–3) 提出逐频实例归一化 IFN/RFN；Sec. 4.3 & **Table 2** (pp. 3–4) 中，无 MixStyle 的原基线（Baseline）未见设备精度为 **`62.0%`**，普通通道维 `MixStyle` 降至 **`57.6%`**，而 **`Freq-MixStyle`** 升至 **`67.7%`**（相对原基线提升 `+5.7` 个百分点，相对普通通道维 `MixStyle` 提升 `+10.1` 个百分点） | 含独立时间轴 $T$ 的实值对数梅尔时频谱，按单频点跨 $(C, T)$ 统计并混合 | 水声 `SCM`/`RBD` 张量在预处理阶段已聚合快拍时间窗（无独立时间轴 $T$），若按单频点沿阵元轴分别加权会改变阵元间的深度模态幅值剖面；因此 `PP-SEA` 改为先跨 $(C_s, M)$ 提取逐频对数 RMS 包络 $\ell_b(f)$，再沿**频率轴 $F$** 统计全局谱均值与谱对比度并做批内混合，同时保护非零复元素相位与阵元间相对幅值剖面 |

### 6.2 连续排序对比监督

| 对比维度 | 既有代表性文献原型 | `CPK-Base` / `CPK-Net` 原型记忆库与批内 `RnC` 的本质演进 |
| :--- | :--- | :--- |
| **连续对比监督形式** | **Zhao et al. (2026)**（*Remote Sensing*, `MTCL-Net`, Sec. 2.3, Eqs. (5)–(6), pp. 6–7; Sec. 3.2.3, pp. 16–18）：仿真源域采用**二维矩形近邻阈值（距离 `30 m` 与深度 `25 m` 两个维度）** + Siamese margin 损失（区别于本地专题 09 的单域纯距离适应版 `80 m`）；早期软核对比依赖固定物理带宽 $\tau_r = 0.08\text{ km}$ | 借鉴 **Zha et al. (2023)**（*NeurIPS*, Sec. 3, Eqs. (1)–(3), pp. 3–4）的连续排序对比形式，仅依赖水平距离代理的序关系 $d_{ik} \ge d_{ij} - 10^{-6}$，不含物理距离核带宽超参，在 `100% -> 12.5%` 抽稀下无需重调物理核带宽 |
| **对比相似度度量与联合训练设计** | **Zha et al. (2023)**（Sec. 5, p. 6；NeurIPS 2023 正式版与所核验的 `arXiv:2210.01189v2` PDF 均为 `Table 6(b)/(c), p. 9` 与 `App. G.3 Table 10, p. 21`，arXiv LaTeXML HTML 版编号为 `Table 5(b)/(c)` 与 `Table 9`）：主实验默认选择负 $L_2$ 距离、双视图与“预训练冻结 + 线性探测”两阶段范式，但**原文已系统评估过**单阶段联合训练（`regularization`，AgeDB MAE `6.42`）、余弦相似度（`cosine`，MAE `6.51`）与单视图（`One-view`，Table 10 / HTML Table 9） | 实质差异不在于首次尝试单阶段、余弦相似度或单视图，而在于将单位超球面余弦 `RnC`（$\tau=0.20$）与**双支路单位球面原型核匹配（主方向 $\mathbb{S}^{63}$ + 跨频 $\mathbb{S}^{47}$）、轮末同步情景原型记忆库以及混合标签分布读出（`GHLD`）**进行一体化联合设计 |

原型检索与读出的文献对照见 [01](01-base-architecture.md) §7.3。

---

## 7. 规范参考文献

1. **Nam, H., Kim, S.-H., & Park, Y.-H. (2022).** FilterAugment: An acoustic environmental data augmentation method. *Proceedings of the IEEE International Conference on Acoustics, Speech and Signal Processing (ICASSP 2022)* (`arXiv:2110.03282v4`).（Zotero：[FilterAugment An Acoustic Environmental Data Augmentation Method](zotero://select/library/items/N5KVN4M2)；主要参照 Section 2–3, pp. 2–3, Fig. 1(c), Fig. 2(b); Section 4.2, p. 4）。
2. **Zhou, K., Yang, Y., Qiao, Y., & Xiang, T. (2021).** Domain generalization with MixStyle. *International Conference on Learning Representations (ICLR 2021)* (`arXiv:2104.02008v1`).（Zotero：[Domain Generalization with MixStyle](zotero://select/library/items/CLPSUYKT)；主要参照 Section 2.1–2.2, pp. 2–3, Eqs. (1)–(7), Fig. 2(b); Appendix A.1, Algorithm 1, p. 13）。
3. **Kim, B., Yang, S., Kim, J., Park, H., Lee, J., & Chang, S. (2022).** Domain generalization with relaxed instance frequency-wise normalization for multi-device acoustic scene classification. *Proceedings of Interspeech 2022* (`arXiv:2206.12513v1`).（Zotero：[Domain Generalization with Relaxed Instance Frequency-wise Normalization for Multi-device Acoustic Scene Classification](zotero://select/library/items/JC3DZMEW)；主要参照 Section 2–3, pp. 1–3, Eqs. (1)–(2); Section 4.3 & Table 2, pp. 3–4）。
4. **Zha, K., Cao, P., Son, J., Yang, Y., & Katabi, D. (2023).** Rank-N-Contrast: Learning continuous representations for regression. *Advances in Neural Information Processing Systems (NeurIPS 2023)* (`arXiv:2210.01189v2`).（Zotero：[Rank-N-Contrast Learning Continuous Representations for Regression](zotero://select/library/items/KKRI5W8Y)；主要参照 Section 3, Eqs. (1)–(3), pp. 3–4; Section 4, Definition 1 & Theorems 1–3, pp. 4–5; Section 5.2–5.3 & Table 6(b)/(c), pp. 8–9; Appendix A–B, pp. 14–17; Appendix G.3 Table 10, p. 21［上述表号在 NeurIPS 2023 正式版与所核验的 `arXiv:2210.01189v2` PDF 中一致；arXiv LaTeXML HTML 版中对应编号为 Table 5(b)/(c) 与 Table 9］）。
5. **Vinyals, O., Blundell, C., Lillicrap, T., Kavukcuoglu, K., & Wierstra, D. (2016).** Matching networks for one shot learning. *Advances in Neural Information Processing Systems (NeurIPS 2016)* (`arXiv:1606.04080v2`).（Zotero：[Matching Networks for One Shot Learning](zotero://select/library/items/BHGNDHRQ)；主要参照 Section 2.1, Eq. (1), p. 3; Section 2.1.1–2.2, Eq. (2), pp. 3–4; Section 5, p. 8）。
6. **Zhao, J., Qin, Z., Ma, B., Lan, W., Liu, B., & Pang, S. (2026).** MTCL-Net: A multi-task contrastive learning network for underwater acoustic source ranging. *Remote Sensing*, 18(9), 1343. DOI: `10.3390/rs18091343`.（Zotero：[MTCL-Net A multi-task contrastive learning network for underwater acoustic source ranging](zotero://select/library/items/3L83PWT3)；主要参照 Section 2.1–2.4, Eqs. (5)–(9), pp. 3–8; Section 3.2.2, p. 13; Section 3.2.3, pp. 16–18［仿真源域矩形近邻包含距离 `30 m` 与深度 `25 m` 两维］）。

实现源码、变量名与审计账本映射见 [源码与数据溯源表](traceability.md)。
