# 03. 保相频谱包络增广（PP-SEA）

> **论文写作速查卡（Phase-Preserving Spectral Envelope Augmentation, PP-SEA）**
>
> | 维度 | 核心内容 |
> | :--- | :--- |
> | **规范中英术语** | 保相频谱包络增广（*Phase-Preserving Spectral Envelope Augmentation*, **PP-SEA**）；所属基座 **`CPK-Base`**，在 **`CPK-Net`** 的训练查询通路中 100% 共享，并在启用 **`URK`** 时与支持集原型记忆库刷新通路严格隔离 |
> | **一句话核心机制** | 在零参数、无梯度前提下，串联“4 节点中心化分段线性 FilterAugment 谱倾斜 + 频轴对数均方根包络 Freq-MixStyle 统计混合 + 近似互为倒数的联合正实增益限幅 $[0.35, 2.85]$”，沿通道维与空间阵元维广播乘性施加于归一化后的双流复特征张量，作为**保相特征幅值增广**在**严格保持非零复元素相位零畸变**的前提下引入平滑频响幅值扰动 |
> | **关键参数与实证速查** | 锚点数 $K=\min(F,4)$，原始分贝抽样 $\pm 3.5\text{ dB}$（节点中心化后 $K=4$ 理论极值 $\pm 5.25\text{ dB}$，增益 $[0.5464, 1.8302]$）；包络混合比 $\lambda \sim \mathcal{U}(0, 0.35)$，对数增量限幅 $\pm 0.80$（增益 $[0.4493, 2.2255]$）；联合正实增益硬限幅 $[0.35, 2.85]$（近似互为倒数的限幅端点 $0.35\times 2.85 = 0.9975 \approx 1$，约 $-9.12\text{ dB}$ 至 $+9.10\text{ dB}$）；**架构演进依据**：专题 04 在早期一维频轴组归一化原型核基线上的 LOO 消融中，剥离该增广在 `Q4 @ 100%` 恶化 **`+1.85 ± 3.77 m`**、在 `Q5 @ 12.5%` 造成超额退化 $\Delta\Delta\mathrm{MAE} = +2.79 \pm 12.03\text{ m}$（RMSE `+4.15 m`）；专题 05 120 槽消融中同时移除步内写库与跨批对比使 `Q1–Q5 @ 100%` 改善 **`-14.49 ± 2.76 m`**（`Q3` `-39.16 ± 3.02 m`），为查询/原型通路隔离提供了架构演进依据 |
> | **审稿边界红线** | ① `PP-SEA` 作用于**归一化后的特征域**，属于受平滑谱包络起伏启发的**保相特征幅值增广**，而非严格物理等价于原始声压输入前的信道传递函数乘法；② 节点中心化仅约束 4 个锚点自身均值为零，不保证离散插值全频格严格零均值，联合混合与硬限幅亦不保证零期望；③ 忽略数值保护常数时，$c_{\mathrm{spat}}$ 与 $c_{\mathrm{freq}}$ 均对逐频正实增益近似不变，仅 $c_{\mathrm{eng}}$ 随增益变化，且全零多滞后/多频点张量受保护项影响可得 $c_{\mathrm{spat}}\approx 0.9901$ 或 $c_{\mathrm{freq}}\approx 0.9901$；④ 开启 `URK` 后仅作用于查询通路，与支持集原型库刷新通路隔离 |

```mermaid
flowchart TD
    IN["双流前端归一化后复张量: 深度流 X_dep, 滞后流 X_lag"] --> MODE{"运行模式与通路分流"}
    MODE -- "评估态 或 URK 无增广原型通路" --> BYPASS["严格恒等透传 (零扰动, 保护原型流形与无增广学习特征径向幅值基准)"]
    MODE -- "训练查询通路 (无梯度增益构造)" --> FA["4 节点中心化分段线性 FilterAugment: 采样 U(-3.5, 3.5) dB -> 节点中心化 -> 线性插值 -> g_FA (双流共享)"]
    MODE -- "训练查询通路 (批大小 B >= 2)" --> MIX["频轴对数 RMS 包络 Freq-MixStyle: 共享随机置换 pi 与混合比 lambda ~ U(0, 0.35), 双流独立求包络均值/标准差混合 -> 限幅 +-0.80 -> g_Mix,dep 与 g_Mix,lag"]
    FA --> CLAMP["双流联合增益硬限幅 [0.35, 2.85] (近似互为倒数的限幅端点)"]
    MIX --> CLAMP
    CLAMP --> MUL["沿通道与阵元轴广播乘性缩放: X_dep_aug = g_dep,b * X_dep, X_lag_aug = g_lag,b * X_lag"]
    MUL --> OUT["送入 MCRE 查询编码与三维描述符 c_ind 提取 (非零元素相位与同频跨阵元相位差零畸变)"]
```

---

## 1. 设计动机与水声物理/统计直觉

在 SwellEx-96 `S5` 跨最接近点（CPA）航段泛化任务中（监督标签为基于拖船轨迹的水平距离代理），当训练样本沿时间轴抽稀至 `12.5%`（每象限仅余 `61–81` 个有效训练窗）时，深度网络极易过拟合单一训练航段的声源辐射谱级轮廓、海况背景噪声起伏或局部频响斜率。然而，将常规数据增广迁移至水声复数阵列特征时，必须面对三项关键约束：

1. **视觉几何增广与频域硬掩蔽的结构破坏性**：图像领域的随机翻转、裁剪或旋转会破坏垂直线列阵沿水深的简正波模态次序；而音频事件检测中广泛采用的频域硬掩蔽（SpecAugment Frequency Masking；参见 Nam, Kim, & Park, *ICASSP* 2022, Sec. 2, p. 2 对其“粗暴移除频带信息”的评述）会直接挖空特定频点上的相长/相消干涉采样点，切断跨频干涉纹理的连续性。
2. **保相特征幅值增广与原始物理传递函数的边界区分**：在浅海波导观测中，环境与发射/接收链路的缓变谱级起伏启发了沿频率轴施加平滑正实幅值调制的设计直觉；但须明确，`PP-SEA` 实际作用于**归一化后的双流特征域**，属于**保相特征幅值增广**，并不严格物理等价于在原始声压上乘以某信道传递函数，原因有三：① 将同一正实增益 $g$ 同时乘在线性滞后通道 $L$ 与平方根压缩通道 $\mathcal{S}(L)$ 上，一般满足 $g\,\mathcal{S}(L) \ne \mathcal{S}(gL)$；② 深度流与滞后流的 `Freq-MixStyle` 增益（$g_{\mathrm{Mix,dep}}$ 与 $g_{\mathrm{Mix,lag}}$）相互独立，二者通常不等；③ 若在数据生成阶段的原始声压前施加同频公共标量增益，则会在逐频单位 $\ell_2$ 归一化中被直接抵消至数值保护下限量级。
3. **复相位保护、阵元幅度剖面与原型流形隔离**：对复特征实部与虚部施加不等缩放会直接破坏复数辐角及互谱的 Hermitian 对称性；而若对不同阵元施加独立的正实对角加权矩阵 $\mathbf{D}$，虽然合同变换 $\mathbf{D}\mathbf{C}\mathbf{D}^{\mathrm{H}}$ **仍然保持**互谱矩阵的 Hermitian 对称性、半正定性以及全部非零非对角元素的复相位角，但它会改变**阵元间的幅度加权（即沿深度的模态幅值剖面）**。因此，`PP-SEA` 令正实增益在同一频点沿通道维与空间维完全共享，从而同时保持单元素相位、同频跨阵元相位差与阵元间相对幅值剖面；此外，在开启 **`URK`** 时，增广仅作用于训练查询通路，与支持集原型记忆库刷新通路严格隔离。

为此，保相频谱包络增广（**PP-SEA**）作为零参数、无梯度特征域增广模块紧接于双流深度–空间滞后前端之后，仅在训练期查询通路中激活：通过“4 节点中心化分段线性谱倾斜 + 频轴对数均方根包络统计混合 + 近似互为倒数限幅端点的正实硬限幅”，在严格保持非零复元素相位零畸变的同时合成平滑特征幅值扰动。

---

## 2. 数学形式化与理论性质分析

设双流前端输出的原始未增广双流复张量为 $\mathbf{X}_{\mathrm{dep}} \in \mathbb{C}^{B \times C_d \times M \times F}$（`SCM`: $C_d=5$；`RBD`: $C_d=4$）与 $\mathbf{X}_{\mathrm{lag}} \in \mathbb{C}^{B \times C_l \times M \times F}$（双路均为 $C_l=2$），其中 $M=21$，$F \in \{22, 64\}$。在评估态下，`PP-SEA` 严格退化为恒等映射；在训练态下，全部增广增益均在阻断梯度回传的条件下构造，不向随机采样或批包络统计量回传任何梯度。

### 2.1 4 节点中心化分段线性 FilterAugment 谱倾斜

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

深度流与滞后流**共享同一对批内配对置换 $\pi$ 与混合比 $\lambda$**，但各自独立计算对数 RMS 包络与增益 $g_{\mathrm{Mix,dep},b}(f),\, g_{\mathrm{Mix,lag},b}(f)$，以适应多基线深度流与空间滞后流各自不同的通道数与幅值动态范围。当 $B < 2$（单样本微批）时，跳过包络混合（等价于 $g_{\mathrm{Mix}} \equiv 1$）。

### 2.3 联合正实增益限幅 $[0.35, 2.85]$ 与双流乘性作用

将分段线性谱倾斜增益与对数包络混合增益相乘，并施加全局双边硬限幅 $[0.35, 2.85]$ 后广播乘性作用于双流复张量：

$$g_{\mathrm{dep},b}(f) = \operatorname{clip}\!\Bigl(g_{\mathrm{FA}}(b, f)\cdot g_{\mathrm{Mix,dep},b}(f),\; 0.35,\; 2.85\Bigr),$$

$$g_{\mathrm{lag},b}(f) = \operatorname{clip}\!\Bigl(g_{\mathrm{FA}}(b, f)\cdot g_{\mathrm{Mix,lag},b}(f),\; 0.35,\; 2.85\Bigr),$$

$$\mathbf{X}_{\mathrm{dep}}^{\mathrm{aug}}[b, c, m, f] = g_{\mathrm{dep},b}(f)\,\mathbf{X}_{\mathrm{dep}}[b, c, m, f], \qquad \mathbf{X}_{\mathrm{lag}}^{\mathrm{aug}}[b, c, m, f] = g_{\mathrm{lag},b}(f)\,\mathbf{X}_{\mathrm{lag}}[b, c, m, f].$$

**限幅区间 $[0.35, 2.85]$ 的双重数值理据**：
1. **防范极端乘积塌缩与方差脉冲**：未限幅前，联合乘积 $g_{\mathrm{FA}}\cdot g_{\mathrm{Mix}}$ 的最坏理论区间可达 $[0.5464\times 0.4493,\, 1.8302\times 2.2255] \approx [0.2455,\, 4.0732]$（约 $\pm 12.2\text{ dB}$）。过低增益会将局部特征压至极小幅值，而过高增益则会向批归一化/重归一化层注入长尾方差脉冲。
2. **近似互为倒数的限幅端点**：注意到 $0.35 \times 2.85 = 0.9975 \approx 1.0$，在分贝域下：
   $$20\log_{10}(0.35) \approx -9.12\text{ dB}, \qquad 20\log_{10}(2.85) \approx +9.10\text{ dB}.$$
   两个限幅端点近似互为倒数（对数域边界约 $\pm 9.1\text{ dB}$）；但须说明，由于联合乘积混合与非对称截断的共同作用，节点中心化叠加该限幅并不保证增广后对数增益或能量的期望严格为零。

### 2.4 复特征相位保真与相干描述符交互性质

**定理 2.1（非零复元素相位与同频跨阵元相位差零畸变）**：设样本 $b$ 在频点 $f$、复通道 $c$ 与空间行 $m$ 处的非零复数为 $z_{b,c,m,f} = |z_{b,c,m,f}|\,e^{\mathrm{j}\theta_{b,c,m,f}}$。因任一复流的增益因子 $g_b(f) \in \{g_{\mathrm{dep},b}(f),\, g_{\mathrm{lag},b}(f)\} \subset [0.35, 2.85] \subset \mathbb{R}_{>0}$ 为**严格正实标量**且**在通道维 $c$ 与空间维 $m$ 上完全广播共享**，增广后复数 $z'_{b,c,m,f} = g_b(f)\,z_{b,c,m,f}$ 满足：
1. **单元素复辐角不变**：
   $$\arg\bigl(z'_{b,c,m,f}\bigr) = \operatorname{atan2}\!\Bigl(g_b(f)\operatorname{Im} z_{b,c,m,f},\; g_b(f)\operatorname{Re} z_{b,c,m,f}\Bigr) = \theta_{b,c,m,f}.$$
2. **同频任意跨阵元/跨通道互谱相位差不变**：对同一频点 $f$ 下任意两个空间或基线位置 $(c_1, m_1)$ 与 $(c_2, m_2)$：
   $$\arg\!\Bigl(z'_{b,c_1,m_1,f}\,\bigl(z'_{b,c_2,m_2,f}\bigr)^*\Bigr) = \arg\!\Bigl(g_b(f)^2\,z_{b,c_1,m_1,f}\,z_{b,c_2,m_2,f}^*\Bigr) = \theta_{b,c_1,m_1,f} - \theta_{b,c_2,m_2,f}.$$

**定理 2.2（无参描述符 $\mathbf{c}_{\mathrm{ind}}$ 对逐频正实增益的相消与响应性质）**：考察从增广后滞后流 $\mathbf{X}_{\mathrm{lag}}^{\mathrm{aug}}$ 第 `0` 复通道 $L'_{b,l,f} = g_{\mathrm{lag},b}(f)\,L_{b,l,f}$ 提取的三维无参描述符 $\mathbf{c}_{\mathrm{ind}} = [c_{\mathrm{eng}}, c_{\mathrm{spat}}, c_{\mathrm{freq}}]^\top$（忽略数值保护常数 $10^{-12}$ 与 $10^{-8}$）：
1. **$c_{\mathrm{spat}}$ 同频增益相消**：因 $g_{\mathrm{lag},b}(f) > 0$ 与滞后阶数 $l$ 无关，分子与分母同频增益严格相消：
   $$\frac{\bigl|g_{\mathrm{lag},b}(f)\,L_{b,l,f}\bigr|}{\bigl|g_{\mathrm{lag},b}(f)\,L_{b,0,f}\bigr|} = \frac{|L_{b,l,f}|}{|L_{b,0,f}|}, \qquad l = 1, \dots, M-1.$$
2. **$c_{\mathrm{freq}}$ 相邻频点增益乘积同样相消**：在 $c_{\mathrm{freq}}$ 的定义中，相邻频点跨非零滞后的 Hermitian 内积模长与分母功率几何平均同时乘以正实因子 $g_{\mathrm{lag},b}(f)\,g_{\mathrm{lag},b}(f-1)$，从而精确相消：
   $$\frac{\Bigl|\sum_{l\in\mathcal{L}} \bigl(g_{\mathrm{lag},b}(f)\,L_{b,l,f}\bigr)\bigl(g_{\mathrm{lag},b}(f-1)\,L_{b,l,f-1}\bigr)^*\Bigr|}{\sqrt{\Bigl(\sum_{l\in\mathcal{L}} g_{\mathrm{lag},b}(f)^2|L_{b,l,f}|^2\Bigr)\Bigl(\sum_{l\in\mathcal{L}} g_{\mathrm{lag},b}(f-1)^2|L_{b,l,f-1}|^2\Bigr)}} = \frac{\bigl|\sum_{l\in\mathcal{L}} L_{b,l,f}\,L_{b,l,f-1}^*\bigr|}{\sqrt{P_{b,f}\,P_{b,f-1}}}.$$
   因此，在忽略数值保护项时，$c_{\mathrm{spat}}$ 与 $c_{\mathrm{freq}}$ 均对 `PP-SEA` 的逐频正实增益近似不变；**不应将 $c_{\mathrm{freq}}$ 解释为对增广谱斜率的主动感知**。
3. **$c_{\mathrm{eng}}$ 随谱增益变化**：由于 $\bar{P}'_b = \frac{1}{MF}\sum_{l,f} g_{\mathrm{lag},b}(f)^2 |L_{b,l,f}|^2$ 直接受逐频增益加权，$c_{\mathrm{eng}}$ 会随 `PP-SEA` 谱增益发生改变，从而仅通过能量维度向消费 $\mathbf{c}_{\mathrm{ind}}$ 的下游门控引入增广扰动。
4. **数值保护下限退化提醒**：当输入滞后张量全为零且存在多个空间滞后（$M>1$）或多个频点（$F>1$）时，数值保护项将产生 $\sqrt{10^{-12}} / (\sqrt{10^{-12}} + 10^{-8}) \approx 0.9901$，使 $c_{\mathrm{spat}} \approx 0.9901$ 或 $c_{\mathrm{freq}} \approx 0.9901$。因此，较高的 $c_{\mathrm{spat}}$ 或 $c_{\mathrm{freq}}$ 数值必须结合信号幅值（$c_{\mathrm{eng}}$）与输入条件共同解读。

**性质 2.3（与无增广支持集原型记忆库的隔离契约）**：在仅启用基座 `CPK-Base` 时，查询表征经 `PP-SEA` 增广训练并在轮末平滑同步；当在完整 `CPK-Net` 中启用 **`URK`** 后，`PP-SEA` 被限定于**训练查询通路**，而写入支持集记忆库 $\mathcal{M}$ 的原型表征 $(\mathbf{z}^{\mathrm{sup}}, e^{\mathrm{sup}}, \mathbf{s}^{\mathrm{sup}})$ 以及径向对数均方根幅值的滑动统计量 $(\mu_u, \sigma_u)$ 均在无梯度与归一化统计保护下，基于未经 `PP-SEA` 扰动的原始双流 $(\mathbf{X}_{\mathrm{dep}}, \mathbf{X}_{\mathrm{lag}})$ 提取（共享主干权重与查询侧运行统计仍受增广训练影响）。

---

## 3. 实证机理验证与适用边界

### 3.1 架构演进依据：专题 04 历史消融与专题 05 联合对比（非 `CPK-Net` 直接消融）

1. **早期一维频轴组归一化原型核基线上的增广 LOO 消融（专题 04 120 槽）**：在专题 04 早期一维频轴组归一化原型核基线的四组件留一消融中，关闭保相谱增广在宽带反向满样本 `Q4 @ 100%` 使测试 MAE 恶化 **`+1.85 ± 3.77 m`**，在波束域极稀疏 `Q5 @ 12.5%` 造成超额稀疏退化 $\Delta\Delta\mathrm{MAE} = +2.79 \pm 12.03\text{ m}$（RMSE 恶化 **`+4.15 m`**），而在 `SCM Q1–Q4 @ 100%` 均值为 `+0.37 ± 2.22 m`（`12.5%` 为 `-1.90 ± 5.19 m`）。需要明确的是，**该组结果测自旧版一维原型核架构，而非对最终 `CPK-Net` 直接剥离 `PP-SEA` 的消融**，此处定位为在原型核体系中保留查询侧保相特征幅值增广的**架构演进依据**。
2. **记忆库步内写库与跨批对比的联合移除对照（专题 05 120 槽）**：专题 05 的早期波导条纹–原型核架构曾尝试在训练步内将增广特征直接动量写入支持集原型库并叠加跨批对比；120 槽配对消融中，**同时移除步内写库与跨批对比**使 `Q1–Q5 @ 100%` 测试 MAE 显著下降 **`-14.49 ± 2.76 m`**（`Q3` 下降 **`-39.16 ± 3.02 m`**），`12.5%` 亦改善 **`-8.10 ± 1.71 m`**。该指标衡量的是两项机制的联合改动，作为**架构演进依据**直接确立了 `CPK-Net` 的隔离设计：查询侧保留 `PP-SEA` 增广，而支持集记忆库通过轮末同步与 `URK` 无增广通路避免增广输入直接写入原型库。

### 3.2 本体系内两代保相特征幅值增广的参数演进与适用边界

| 演化阶段 | 作用位置 | FilterAugment 机制 | Freq-MixStyle 机制 | 触发概率与限幅边界 |
| :--- | :--- | :--- | :--- | :--- |
| **初代实验原型**（专题 04 独立增广对照模型） | 前端后接谱倾斜；浅层编码后接子带风格混合 | 最多 5 节点，自然对数域上限 `0.45`，概率 `0.80` | 4 子带统计混合，$\lambda\sim\operatorname{Beta}(0.3,0.3)$，概率 `0.50`，对数限幅 `[-1.50, 1.50]` | 两阶段概率门控；另附加隐空间特征混合 |
| **统一干级 `PP-SEA`**（`CPK-Base` & `CPK-Net`） | 统一前置在双流前端之后、编码器之前的查询通路 | 固定 $K=\min(F,4)$ 节点，$\pm 3.5\text{ dB}$ 抽样并做节点中心化 | 全局频轴对数 RMS 包络混合，$\lambda\sim\mathcal{U}(0, 0.35)$，对数增量限幅 `±0.80` | 训练查询通路 `100%` 激活；联合增益近似互为倒数硬限幅 **`[0.35, 2.85]`** |

**适用边界声明**：`PP-SEA` 作为归一化后的**保相特征幅值增广**，在单事件跨 CPA 航段泛化中提供平滑幅值正则化；但它不改变简正波水平波数色散关系本身，也不等价于原始物理声压通道传递函数变换，无法替代跨海区声速剖面或海底参数变化所需的物理域迁移。

---

## 4. 与既有文献的本质差异对照

| 原始文献 | 原文精确理论锚点（已核验本地 PDF） | 原文任务与输入假设 | `PP-SEA` 的水声复场重构与本质差异 |
| :--- | :--- | :--- | :--- |
| **FilterAugment**<br>Nam, Kim, & Park (*ICASSP* 2022) | Sec. 3.1–3.2 (pp. 2–3, Fig. 1(c) & Fig. 2(b))：随机抽取 $n$ 个频带与 $n+1$ 个边界点分贝权重，线性插值后加性叠加于对数梅尔谱；Sec. 4.2 (p. 4)：SED 取 `(-6, 6) dB`，SV 取 `(-1.5, 1.5) dB` | 实值对数梅尔时频谱（对数域加法等价线性谱乘法）；随机非均匀带宽划分 | ① 采用等距 $K=\min(F,4)$ 节点与**节点中心化**（约束 4 个锚点自身平均分贝偏置为零，而非保证离散插值全频格严格零均值），兼容 $F=22, 64$ 乃至 $F=1$ 边界；<br>② 映射为正实振幅增益 $10^{d/20}$ 并**乘性共享**施加于归一化后的双流复特征全部通道与阵元行，实现非零元素零相位畸变 |
| **MixStyle**<br>Zhou, Yang, Qiao, & Xiang (*ICLR* 2021) | Sec. 2.1–2.2, **Eqs. (1)–(7)** (p. 3) 及 App. A.1 **Algorithm 1** (p. 13)：对无域标签批次随机置换 $\tilde{x}=\operatorname{Shuffle}(x)$，在**通道维**混合空间均值与标准差并直接对特征执行仿射替换（$\lambda\sim\operatorname{Beta}(0.1,0.1)$，$p=0.5$） | 图像 2D CNN 实值隐层特征，直接仿射减均值加偏移以合成视觉风格 | ① **避免对复特征实虚部直接做仿射减均值加偏移**（否则破坏复相位角与跨样本相对幅值基准），改为先抽取一维对数 RMS 谱包络并在包络域混合后还原为正实乘性增益；<br>② 以 $\lambda\sim\mathcal{U}(0, 0.35)$ 替代对称 Beta 分布，将最大包络混合比例约束在 `35%` 以内 |
| **Freq-MixStyle / RFN**<br>Kim et al. (*Interspeech* 2022) | Sec. 2.1–2.2 (pp. 1–2, Fig. 1–2) 互信息分析表明频域统计量比通道统计量携带更丰富域信息；Sec. 3 **Eqs. (1)–(2)** (pp. 2–3) 提出逐频实例归一化 IFN/RFN；Sec. 4.3 & **Table 2** (pp. 3–4) 中，无 MixStyle 的原基线（Baseline）未见设备精度为 **`62.0%`**，普通通道维 `MixStyle` 降至 **`57.6%`**，而 **`Freq-MixStyle`** 升至 **`67.7%`**（相对原基线提升 `+5.7` 个百分点，相对普通通道维 `MixStyle` 提升 `+10.1` 个百分点） | 含独立时间轴 $T$ 的实值对数梅尔时频谱，按单频点跨 $(C, T)$ 统计并混合 | 水声 `SCM`/`RBD` 张量在预处理阶段已聚合快拍时间窗（无独立时间轴 $T$），若按单频点沿阵元轴分别加权会改变阵元间的深度模态幅值剖面；因此 `PP-SEA` 改为先跨 $(C_s, M)$ 提取逐频对数 RMS 包络 $\ell_b(f)$，再沿**频率轴 $F$** 统计全局谱均值与谱对比度并做批内混合，同时保护非零复元素相位与阵元间相对幅值剖面 |

---

## 5. 规范参考文献

1. **Nam, H., Kim, S.-H., & Park, Y.-H. (2022).** FilterAugment: An acoustic environmental data augmentation method. *Proceedings of the IEEE International Conference on Acoustics, Speech and Signal Processing (ICASSP 2022)* (`arXiv:2110.03282v4`).（本地 PDF：[FilterAugment An Acoustic Environmental Data Augmentation Method.pdf](../papers_reference/architecture_papers/FilterAugment%20An%20Acoustic%20Environmental%20Data%20Augmentation%20Method.pdf)；主要参照 Section 2–3, pp. 2–3, Fig. 1(c), Fig. 2(b); Section 4.2, p. 4）。
2. **Zhou, K., Yang, Y., Qiao, Y., & Xiang, T. (2021).** Domain generalization with MixStyle. *International Conference on Learning Representations (ICLR 2021)* (`arXiv:2104.02008v1`).（本地 PDF：[Domain Generalization with MixStyle.pdf](../papers_reference/architecture_papers/Domain%20Generalization%20with%20MixStyle.pdf)；主要参照 Section 2.1–2.2, pp. 2–3, Eqs. (1)–(7), Fig. 2(b); Appendix A.1, Algorithm 1, p. 13）。
3. **Kim, B., Yang, S., Kim, J., Park, H., Lee, J., & Chang, S. (2022).** Domain generalization with relaxed instance frequency-wise normalization for multi-device acoustic scene classification. *Proceedings of Interspeech 2022* (`arXiv:2206.12513v1`).（本地 PDF：[Domain Generalization with Relaxed Instance Frequency-wise Normalization for Multi-device Acoustic Scene Classification.pdf](../papers_reference/architecture_papers/Domain%20Generalization%20with%20Relaxed%20Instance%20Frequency-wise%20Normalization%20for%20Multi-device%20Acoustic%20Scene%20Classification.pdf)；主要参照 Section 2–3, pp. 1–3, Eqs. (1)–(2); Section 4.3 & Table 2, pp. 3–4）。

实现源码、变量名与审计账本映射见 [工程实现与审计溯源总表](traceability.md)。
