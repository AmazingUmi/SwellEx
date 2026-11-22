# 03. 保相频谱包络增广（PP-SEA）

> **论文写作速查卡（Phase-Preserving Spectral Envelope Augmentation, PP-SEA）**
>
> | 维度 | 核心内容 |
> | :--- | :--- |
> | **规范中英术语** | 保相频谱包络增广（*Phase-Preserving Spectral Envelope Augmentation*, **PP-SEA**）；所属基座 **`CPK-Base`**，在 **`CPK-Net`** 的训练查询通路中 100% 共享，并在启用 **`URK`** 时与支持集原型记忆库刷新通路严格隔离 |
> | **一句话核心机制** | 在零参数、无梯度前提下，串联“4 节点零均值分段线性 FilterAugment 谱倾斜 + 频轴对数均方根包络 Freq-MixStyle 统计混合 + 联合正实增益对数对称限幅 $[0.35, 2.85]$”，沿通道维与空间阵元维广播乘性施加于双流复张量，在**严格保证水声复场零相位畸变**条件下模拟跨航段声学信道谱级起伏 |
> | **关键参数与实证速查** | 锚点数 $K=\min(F,4)$，原始分贝抽样 $\pm 3.5\text{ dB}$（中心化后 $K=4$ 理论极值 $\pm 5.25\text{ dB}$，增益 $[0.5464, 1.8302]$）；包络混合比 $\lambda \sim \mathcal{U}(0, 0.35)$，对数增量限幅 $\pm 0.80$（增益 $[0.4493, 2.2255]$）；联合正实增益硬限幅 $[0.35, 2.85]$（$0.35\times 2.85 = 0.9975 \approx 1$，约 $\pm 9.1\text{ dB}$）；专题 04 LOO 消融中剥离该增广在 `Q4 @ 100%` 恶化 **`+1.85 ± 3.77 m`**、在 `Q5 @ 12.5%` 造成超额退化 $\Delta\Delta\mathrm{MAE} = +2.79 \pm 12.03\text{ m}$（RMSE `+4.15 m`）；专题 05 120 槽消融证实将增广特征直接写入原型库会使 `Q1–Q5` 恶化 **`+14.49 ± 2.76 m`**（`Q3` `+39.16 ± 3.02 m`），确立了查询/原型通路隔离的必要性 |
> | **审稿边界红线** | ① `PP-SEA` 并非语音对数梅尔谱 FilterAugment 或通道维 MixStyle 的直接搬运，而是在水声复波场中重构为**严格正实、空间共享的乘性增益**，杜绝复相位破坏与跨阵元模态振型畸变；② 在已受原型核与排序对比强正则化的窄带象限呈中性至温和正收益，其核心价值体现于宽带与波束稀疏泛化；③ 开启 `URK` 后必须仅作用于查询通路、彻底隔离于支持集原型与跨样本相干能量径向基准之外 |

```mermaid
flowchart TD
    IN["双流前端原始复张量: 深度流 X_dep, 滞后流 X_lag"] --> MODE{"运行模式与通路分流"}
    MODE -- "评估态 或 URK 无增广原型通路" --> BYPASS["严格恒等透传 (零扰动, 保护原型流形与跨样本相干能量径向基准)"]
    MODE -- "训练查询通路 (无梯度增益构造)" --> FA["4 节点零均值分段线性 FilterAugment: 采样 U(-3.5, 3.5) dB -> 去均值 -> 线性插值 -> g_FA (双流共享)"]
    MODE -- "训练查询通路 (批大小 B >= 2)" --> MIX["频轴对数 RMS 包络 Freq-MixStyle: 共享随机置换 pi 与混合比 lambda ~ U(0, 0.35), 双流独立求包络均值/标准差混合 -> 限幅 +-0.80 -> g_Mix,dep 与 g_Mix,lag"]
    FA --> CLAMP["双流联合增益硬限幅 [0.35, 2.85] (对数域近似对称 +-9.1 dB)"]
    MIX --> CLAMP
    CLAMP --> MUL["沿通道与阵元轴广播乘性缩放: X_dep_aug = g_dep,b * X_dep, X_lag_aug = g_lag,b * X_lag"]
    MUL --> OUT["送入 MCRE 查询编码与三维描述符 c_ind 提取 (单元素相位与跨阵元相位差严格零畸变)"]
```

---

## 1. 设计动机与水声物理/统计直觉

在 SwellEx-96 `S5` 跨最接近点（CPA）被动测距任务中，当训练样本沿时间轴抽稀至 `12.5%`（每象限仅余 `61–81` 个有效训练窗）时，深度网络极易过拟合单一训练航段的声源辐射谱级轮廓、海况背景噪声起伏或局部频响斜率。然而，将常规数据增广迁移至水声复数阵列特征时，必须面对三项严格的物理约束：

1. **视觉几何增广与频域硬掩蔽的物理破坏性**：图像领域的随机翻转、裁剪或旋转会彻底破坏垂直线列阵沿水深的简正波模态次序；而音频事件检测中广泛采用的频域硬掩蔽（SpecAugment Frequency Masking；参见 Nam, Kim, & Park, *ICASSP* 2022, Sec. 2, p. 2 对其“粗暴移除频带信息”的评述）会直接挖空特定频点上的简正波相长/相消干涉脊谷，切断波导干涉条纹斜率 $\mathrm{d}\omega/\mathrm{d}r = (\omega/r)\beta_{mn}$ 的频域连续采样。
2. **环境谱包络涨落与距离编码相位的物理可分性**：在浅海波导传播中，风浪海面散射、拖船工况引起的辐射谱级缓变倾斜以及接收链路频响偏差，主要体现为**随频率平滑缓变的实值正包络乘性调制**；相反，承载声源距离的核心判别信息编码在**同一频点内跨阵元复声压（或互谱矩阵元素）的相对相位差** $\Delta\phi_{pq}(f) = \arg\bigl(p_p(f)\,p_q^*(f)\bigr)$ 与相邻频点间的局部波阵面相干结构中。
3. **非对称复扰动与原型流形污染风险**：任何对实部与虚部施加不同缩放、或沿阵元维独立随机加权的扰动都会直接破坏复向量辐角与互谱 Hermitian 结构；更重要的是，若将经强谱级增广扰动后的特征直接写入非参数支持集原型库，会导致支持原型偏离真实无偏波场分布并污染跨样本距离检索几何。

为此，保相频谱包络增广（**PP-SEA**）作为零参数、无梯度模块紧接于双流深度–空间滞后前端之后，仅在训练期查询通路中激活：通过“4 节点零均值分段线性谱倾斜 + 频轴对数均方根包络统计混合 + 对数近似对称正实限幅”，在保证水声复场严格零相位畸变的同时合成平滑信道频响扰动，并在开启 **`URK`** 时由无增广原型通路将其对支持集记忆库的影响完全隔离。

---

## 2. 数学形式化与理论性质分析

设双流前端输出的原始未增广双流复张量为 $\mathbf{X}_{\mathrm{dep}} \in \mathbb{C}^{B \times C_d \times M \times F}$（`SCM`: $C_d=5$；`RBD`: $C_d=4$）与 $\mathbf{X}_{\mathrm{lag}} \in \mathbb{C}^{B \times C_l \times M \times F}$（双路均为 $C_l=2$），其中 $M=21$，$F \in \{22, 64\}$。在评估态下，`PP-SEA` 严格退化为恒等映射；在训练态下，全部增广增益均在阻断梯度回传的条件下构造，不向随机采样或批包络统计量回传任何梯度。

### 2.1 4 节点零均值分段线性 FilterAugment 谱倾斜

设定原始分贝抽样半宽 $\Delta_{\mathrm{dB}} = 3.5\text{ dB}$，对每条频率轴长度为 $F$ 的输入构造批次独立、通道与空间阵元共享的平滑滤波曲线 $d_{\mathrm{curve}}(b, f)$：

1. **常规多频点情形（$F \ge 2$）**：取等距锚点数 $K = \min(F, 4)$（本项目标准窄带与宽带工况下恒有 $K=4$），独立抽取节点分贝权重并执行零均值中心化：
   $$d_{0,b,k} \stackrel{\mathrm{i.i.d.}}{\sim} \mathcal{U}(-3.5,\, +3.5), \qquad \tilde{d}_{b,k} = d_{0,b,k} - \frac{1}{K}\sum_{m=1}^{K} d_{0,b,m}, \qquad k = 1, \dots, K.$$
   **极值界分析**：当单一节点取 $+3.5\text{ dB}$ 而其余 $K-1$ 个节点取 $-3.5\text{ dB}$ 时，中心化节点达到理论绝对值上限：
   $$\bigl|\tilde{d}_{b,k}\bigr| \le \frac{K-1}{K}\cdot 2\Delta_{\mathrm{dB}} = \begin{cases} 5.25\text{ dB}, & K = 4, \\ 3.50\text{ dB}, & K = 2. \end{cases}$$
   随后对 $\{\tilde{d}_{b,k}\}_{k=1}^{K}$ 沿频率轴执行端点对齐的分段线性插值（$K=4$ 时构成 3 段连续线性折线），得到平滑分贝滤波曲线 $d_{\mathrm{curve}}(b, f)$，并映射为严格正实线性振幅增益：
   $$g_{\mathrm{FA}}(b, f) = \exp\!\left(d_{\mathrm{curve}}(b, f)\cdot \frac{\ln 10}{20}\right) = 10^{d_{\mathrm{curve}}(b, f)/20}.$$
   在标准 $K=4$ 工况下，$g_{\mathrm{FA}}(b, f)$ 的理论值域为 $\bigl[10^{-5.25/20},\, 10^{+5.25/20}\bigr] \approx [0.5464,\, 1.8302]$。零均值中心化保证各节点平均对数增益精确为 $0\text{ dB}$，使该算子专注于模拟**频带相对斜率起伏**，避免无约束的整体声压级漂移。
2. **单频点退化边界情形（$F = 1$）**：当仅含单频点时，直接采样标量分贝偏置 $d_{\mathrm{curve}}(b, 1) \sim \mathcal{U}(-3.0, +3.0)$，对应 $g_{\mathrm{FA}}(b, 1) \in [0.7079, 1.4125]$。

滤波增益 $g_{\mathrm{FA}}(b, f) \in \mathbb{R}_{>0}$ 由深度流 $\mathbf{X}_{\mathrm{dep}}$ 与空间滞后流 $\mathbf{X}_{\mathrm{lag}}$ **共同使用**，以维持双流间的频谱斜率一致性。

### 2.2 频轴对数均方根包络 Freq-MixStyle 统计混合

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

深度流与滞后流**共享同一对批内配对置换 $\pi$ 与混合比 $\lambda$**，但各自独立计算对数 RMS 包络与增益 $g_{\mathrm{Mix,dep},b}(f),\, g_{\mathrm{Mix,lag},b}(f)$，以尊重多基线互谱与 Toeplitz 空间滞后之间不同的通道数与幅值动态范围。当 $B < 2$（单样本微批）时，跳过包络混合（等价于 $g_{\mathrm{Mix}} \equiv 1$）。

### 2.3 联合正实增益对称限幅 $[0.35, 2.85]$ 与双流乘性作用

将分段线性谱倾斜增益与对数包络混合增益相乘，并施加全局双边硬限幅 $[0.35, 2.85]$ 后广播乘性作用于双流复张量：

$$g_{\mathrm{dep},b}(f) = \operatorname{clip}\!\Bigl(g_{\mathrm{FA}}(b, f)\cdot g_{\mathrm{Mix,dep},b}(f),\; 0.35,\; 2.85\Bigr),$$

$$g_{\mathrm{lag},b}(f) = \operatorname{clip}\!\Bigl(g_{\mathrm{FA}}(b, f)\cdot g_{\mathrm{Mix,lag},b}(f),\; 0.35,\; 2.85\Bigr),$$

$$\mathbf{X}_{\mathrm{dep}}^{\mathrm{aug}}[b, c, m, f] = g_{\mathrm{dep},b}(f)\,\mathbf{X}_{\mathrm{dep}}[b, c, m, f], \qquad \mathbf{X}_{\mathrm{lag}}^{\mathrm{aug}}[b, c, m, f] = g_{\mathrm{lag},b}(f)\,\mathbf{X}_{\mathrm{lag}}[b, c, m, f].$$

**限幅区间 $[0.35, 2.85]$ 的双重数值理据**：
1. **防范极端乘积塌缩与方差脉冲**：未限幅前，联合乘积 $g_{\mathrm{FA}}\cdot g_{\mathrm{Mix}}$ 的最坏理论区间可达 $[0.5464\times 0.4493,\, 1.8302\times 2.2255] \approx [0.2455,\, 4.0732]$（约 $\pm 12.2\text{ dB}$）。过低增益会将局部有效模态压入 `MCRE` 中 `ModReLU` 的低幅死区，而过高增益则会向批归一化/重归一化层注入长尾方差脉冲。
2. **分贝/对数域近似严格对称**：注意到 $0.35 \times 2.85 = 0.9975 \approx 1.0$，在分贝域下：
   $$20\log_{10}(0.35) \approx -9.12\text{ dB}, \qquad 20\log_{10}(2.85) \approx +9.10\text{ dB}.$$
   区间关于 $0\text{ dB}$ 近似完美对称（约 $\pm 9.1\text{ dB}$），从而在不偏移训练批期望对数能量的前提下保留了充分的信道谱倾斜扰动自由度。

### 2.4 水声复场零相位畸变与系统不变性定理

**定理 2.1（单元素相位与跨阵元互谱相位差严格零畸变）**：设样本 $b$ 在频点 $f$、复通道 $c$ 与空间行 $m$ 处的非零复数为 $z_{b,c,m,f} = |z_{b,c,m,f}|\,e^{\mathrm{j}\theta_{b,c,m,f}}$。因任一复流的增益因子 $g_b(f) \in \{g_{\mathrm{dep},b}(f),\, g_{\mathrm{lag},b}(f)\} \subset [0.35, 2.85] \subset \mathbb{R}_{>0}$ 为**严格正实标量**且**在通道维 $c$ 与空间维 $m$ 上完全广播共享**，增广后复数 $z'_{b,c,m,f} = g_b(f)\,z_{b,c,m,f}$ 满足：
1. **单元素复辐角绝对不变**：
   $$\arg\bigl(z'_{b,c,m,f}\bigr) = \operatorname{atan2}\!\Bigl(g_b(f)\operatorname{Im} z_{b,c,m,f},\; g_b(f)\operatorname{Re} z_{b,c,m,f}\Bigr) = \theta_{b,c,m,f}.$$
2. **任意跨阵元/跨通道互谱相位差绝对不变**：对同一频点 $f$ 下任意两个空间或基线位置 $(c_1, m_1)$ 与 $(c_2, m_2)$：
   $$\arg\!\Bigl(z'_{b,c_1,m_1,f}\,\bigl(z'_{b,c_2,m_2,f}\bigr)^*\Bigr) = \arg\!\Bigl(g_b(f)^2\,z_{b,c_1,m_1,f}\,z_{b,c_2,m_2,f}^*\Bigr) = \theta_{b,c_1,m_1,f} - \theta_{b,c_2,m_2,f}.$$

**定理 2.2（空间相干描述符 $c_{\mathrm{spat}}$ 的单频点精确抵消性）**：考察从增广后滞后流 $\mathbf{X}_{\mathrm{lag}}^{\mathrm{aug}}$ 提取的三维无参相干描述符 $\mathbf{c}_{\mathrm{ind}} = [c_{\mathrm{eng}}, c_{\mathrm{spat}}, c_{\mathrm{freq}}]^\top$：
- 对于跨阵元空间滞后相干度 $c_{\mathrm{spat}}$，因 $g_{\mathrm{lag},b}(f)$ 与空间滞后阶数 $l$ 无关，分子与分母同频点增益严格相消（忽略根号内 $10^{-12}$ 与分母 $10^{-8}$ 数值保护常数）：
  $$\frac{\bigl|g_{\mathrm{lag},b}(f)\,L_{b,l,f}\bigr|}{\bigl|g_{\mathrm{lag},b}(f)\,L_{b,0,f}\bigr|} = \frac{|L_{b,l,f}|}{|L_{b,0,f}|}, \qquad l = 1, \dots, M-1.$$
  因此，$c_{\mathrm{spat}}$ 在单频点上对 `PP-SEA` 近似严格不变。
- 对于 $c_{\mathrm{eng}}$ 与 $c_{\mathrm{freq}}$（涉及总功率与相邻频点增益比 $g_{\mathrm{lag},b}(f)/g_{\mathrm{lag},b}(f-1)$），二者自然感知到合法的全局声级调制与平滑频谱斜率，从而在训练期使消费 $\mathbf{c}_{\mathrm{ind}}$ 的下游自适应门控（`URK`、`CIPK`、`GHLD`）同步接受信道谱倾斜正则化。

**性质 2.3（与无增广支持集原型记忆库的严格隔离契约）**：在仅启用基座 `CPK-Base` 时，查询表征经 `PP-SEA` 增广训练并在轮末平滑同步；当在完整 `CPK-Net` 中启用 **`URK`** 后，`PP-SEA` 被严格限定于**训练查询通路**，而写入支持集记忆库 $\mathcal{M}$ 的原型表征 $(\mathbf{z}^{\mathrm{sup}}, e^{\mathrm{sup}}, \mathbf{s}^{\mathrm{sup}})$ 以及径向对数均方根幅值的滑动统计量 $(\mu_u, \sigma_u)$ 均在冻结批归一化统计量的无梯度保护下，完全基于未经 `PP-SEA` 扰动的原始双流 $(\mathbf{X}_{\mathrm{dep}}, \mathbf{X}_{\mathrm{lag}})$ 提取。

---

## 3. 实证机理验证与适用边界

### 3.1 专题 04 消融验证与专题 05 脏原型冲刷教训

1. **查询侧保相增广在宽带与波束极稀疏区的正收益（专题 04 120 槽 LOO 消融）**：在原型核系列架构的四组件留一消融中，关闭 `PP-SEA` 在宽带反向满样本 `Q4 @ 100%` 使测试 MAE 恶化 **`+1.85 ± 3.77 m`**，在波束域极稀疏 `Q5 @ 12.5%` 造成超额稀疏退化 $\Delta\Delta\mathrm{MAE} = +2.79 \pm 12.03\text{ m}$（RMSE 恶化 **`+4.15 m`**）；而在已被排序对比损失与原型核强正则化的窄带象限 `Q1–Q3` 上整体保持中性至温和正收益（`SCM Q1–Q4 @ 100%` 均值 `+0.37 ± 2.22 m`）。
2. **增广特征污染原型记忆库的反面证伪（专题 05 120 槽 LOO 消融）**：专题 05 曾尝试在训练步内直接将经谱包络增广后的特征以步内动量写入支持集原型库，并接入跨批对比。120 槽受控消融证实，这一“增广脏原型冲刷”是造成全局回退的首要干扰源——剥离后全五象限 `Q1–Q5 @ 100%` MAE 骤降 **`-14.49 ± 2.76 m`**（正向宽带 `Q3` 狂降 **`-39.16 ± 3.02 m`**），`12.5%` 亦大幅改善 **`-8.10 ± 1.71 m`**。该实证直接确立了 `CPK-Net` 的隔离架构：查询侧坚持使用 `PP-SEA` 增强泛化，而支持集记忆库则通过轮末同步与 `URK` 无增广通路保持流形纯净。

### 3.2 本体系内两代保相谱增广的参数演进与适用边界

| 演化阶段 | 作用位置 | FilterAugment 机制 | Freq-MixStyle 机制 | 触发概率与限幅边界 |
| :--- | :--- | :--- | :--- | :--- |
| **初代实验原型**（专题 04 独立增广对照模型） | 前端后接谱倾斜；浅层编码后接子带风格混合 | 最多 5 节点，自然对数域上限 `0.45`，概率 `0.80` | 4 子带统计混合，$\lambda\sim\operatorname{Beta}(0.3,0.3)$，概率 `0.50`，对数限幅 `[-1.50, 1.50]` | 两阶段概率门控；另附加隐空间特征混合 |
| **统一干级 `PP-SEA`**（`CPK-Base` & `CPK-Net`） | 统一前置在双流前端之后、编码器之前的查询通路 | 固定 $K=\min(F,4)$ 节点，$\pm 3.5\text{ dB}$ 抽样并零均值中心化 | 全局频轴对数 RMS 包络混合，$\lambda\sim\mathcal{U}(0, 0.35)$，对数增量限幅 `±0.80` | 训练查询通路 `100%` 激活；联合增益对称硬限幅 **`[0.35, 2.85]`** |

**适用边界声明**：`PP-SEA` 通过无标签频谱包络扰动模拟同波导内的缓变信道与源谱级差异，对单事件跨 CPA 泛化提供稳健正则化；但其并不改变简正波水平波数色散关系本身，故无法替代跨海区声速剖面或海底参数变化所需的物理域迁移。

---

## 4. 与既有文献的本质差异对照

| 原始文献 | 原文精确理论锚点（已核验本地 PDF） | 原文任务与输入假设 | `PP-SEA` 的水声复场重构与本质差异 |
| :--- | :--- | :--- | :--- |
| **FilterAugment**<br>Nam, Kim, & Park (*ICASSP* 2022) | Sec. 3.1–3.2 (pp. 2–3, Fig. 1(c) & Fig. 2(b))：随机抽取 $n$ 个频带与 $n+1$ 个边界点分贝权重，线性插值后加性叠加于对数梅尔谱；Sec. 4.2 (p. 4)：SED 取 `(-6, 6) dB`，SV 取 `(-1.5, 1.5) dB` | 实值对数梅尔时频谱（对数域加法等价线性谱乘法）；随机非均匀带宽划分 | ① 采用等距 $K=\min(F,4)$ 节点与**零均值中心化**（消除全局声级净漂移），兼容 $F=22, 64$ 乃至 $F=1$ 边界；<br>② 映射为正实振幅增益 $10^{d/20}$ 并**乘性共享**施加于双流复张量全部通道与阵元行，实现水声复场零相位畸变 |
| **MixStyle**<br>Zhou, Yang, Qiao, & Xiang (*ICLR* 2021) | Sec. 2.1–2.2, **Eqs. (1)–(7)** (p. 3) 及 App. A.1 **Algorithm 1** (p. 13)：对无域标签批次随机置换 $\tilde{x}=\operatorname{Shuffle}(x)$，在**通道维**混合空间均值与标准差并直接对特征执行仿射替换（$\lambda\sim\operatorname{Beta}(0.1,0.1)$，$p=0.5$） | 图像 2D CNN 实值隐层特征，直接仿射减均值加偏移以合成视觉风格 | ① **严禁对复特征实虚部做仿射减均值加偏移**（否则破坏相位角与由柱面扩展信噪比衰减调制的跨样本相干能量基准），改为先抽取一维对数 RMS 谱包络并在包络域混合后还原为正实乘性增益；<br>② 以 $\lambda\sim\mathcal{U}(0, 0.35)$ 替代对称 Beta 分布，将最大风格替换率约束在 `35%` 以内，防止淹没真实距离信息 |
| **Freq-MixStyle / RFN**<br>Kim et al. (*Interspeech* 2022) | Sec. 2.1–2.2 (pp. 1–2, Fig. 1–2) 互信息分析证明频域统计量比通道统计量携带更丰富域信息；Sec. 3 **Eqs. (1)–(2)** (pp. 2–3) 提出逐频实例归一化 IFN/RFN；Sec. 4.3 & **Table 2** (pp. 3–4) 验证 Freq-MixStyle 将未见域精度由 `57.6%` 提升至 `67.7%` | 含独立时间轴 $T$ 的实值对数梅尔时频谱，按单频点跨 $(C, T)$ 统计并混合 | 水声 `SCM`/`RBD` 张量在预处理阶段已聚合快拍时间窗（无独立时间轴 $T$），若按单频点跨阵元轴归一化会扭曲空间模态振型激发比；因此 `PP-SEA` 改为先跨 $(C_s, M)$ 提取逐频对数 RMS 包络 $\ell_b(f)$，再沿**频率轴 $F$** 统计全局谱均值与谱对比度并做批内混合，保护孔径空间模态结构完整无损 |

---

## 5. 规范参考文献

1. **Nam, H., Kim, S.-H., & Park, Y.-H. (2022).** FilterAugment: An acoustic environmental data augmentation method. *Proceedings of the IEEE International Conference on Acoustics, Speech and Signal Processing (ICASSP 2022)* (`arXiv:2110.03282v4`).（本地 PDF：[FilterAugment An Acoustic Environmental Data Augmentation Method.pdf](../papers_reference/architecture_papers/FilterAugment%20An%20Acoustic%20Environmental%20Data%20Augmentation%20Method.pdf)；主要参照 Section 2–3, pp. 2–3, Fig. 1(c), Fig. 2(b); Section 4.2, p. 4）。
2. **Zhou, K., Yang, Y., Qiao, Y., & Xiang, T. (2021).** Domain generalization with MixStyle. *International Conference on Learning Representations (ICLR 2021)* (`arXiv:2104.02008v1`).（本地 PDF：[Domain Generalization with MixStyle.pdf](../papers_reference/architecture_papers/Domain%20Generalization%20with%20MixStyle.pdf)；主要参照 Section 2.1–2.2, pp. 2–3, Eqs. (1)–(7), Fig. 2(b); Appendix A.1, Algorithm 1, p. 13）。
3. **Kim, B., Yang, S., Kim, J., Park, H., Lee, J., & Chang, S. (2022).** Domain generalization with relaxed instance frequency-wise normalization for multi-device acoustic scene classification. *Proceedings of Interspeech 2022* (`arXiv:2206.12513v1`).（本地 PDF：[Domain Generalization with Relaxed Instance Frequency-wise Normalization for Multi-device Acoustic Scene Classification.pdf](../papers_reference/architecture_papers/Domain%20Generalization%20with%20Relaxed%20Instance%20Frequency-wise%20Normalization%20for%20Multi-device%20Acoustic%20Scene%20Classification.pdf)；主要参照 Section 2–3, pp. 1–3, Eqs. (1)–(2); Section 4.3 & Table 2, pp. 3–4）。

实现源码、变量名与审计账本映射见 [工程实现与审计溯源总表](traceability.md)。
