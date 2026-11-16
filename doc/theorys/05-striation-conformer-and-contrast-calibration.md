# 05. 相干度保护幂律对比度校准、Stage-1 条纹 Conformer 与对数空间正交乘积核

> **对应源码模块**：[`scripts/network_training/neural/models/complex_bridge_proto_net.py`](../../scripts/network_training/neural/models/complex_bridge_proto_net.py)（[`_StriationConformerBlock`](../../scripts/network_training/neural/models/complex_bridge_proto_net.py#L275-L350)、[`_coherence_indicators`](../../scripts/network_training/neural/models/complex_bridge_proto_net.py#L714-L747)、[`_encode_striation`](../../scripts/network_training/neural/models/complex_bridge_proto_net.py#L755-L807)、[`_encode_stream_pass`](../../scripts/network_training/neural/models/complex_bridge_proto_net.py#L814-L870)、[`_query_support_readout`](../../scripts/network_training/neural/models/complex_bridge_proto_net.py#L970-L1071)）与 [`scripts/network_training/neural/models/configs.py`](../../scripts/network_training/neural/models/configs.py#L271-L292)
> **消融开关**：`use_striation_product`（配置/CLI 开关名 `bproto_striation_product`，默认 `True`）
> **实证基准参照**：[`doc/report/06-bridge-proto-sota-report.md`](../report/06-bridge-proto-sota-report.md)、[`output/data/topic06-bridge-sota-summary/bproto_ablation.md`](../../output/data/topic06-bridge-sota-summary/bproto_ablation.md)、[`output/data/topic06-bridge-sota-summary/diagnostics.json`](../../output/data/topic06-bridge-sota-summary/diagnostics.json)

---

## 1. 设计动机与水声物理背景

### 1.1 跨 CPA 测距中的两大模态表征缺口

在 SwellEx-96 垂直线列阵（VLA）被动声源测距任务中，[`ComplexBridgeProtoNet`](../../scripts/network_training/neural/models/complex_bridge_proto_net.py#L353) 以小样本原型核基座 `Bridge A`（[`AudioProtoKernelNet`](../../scripts/network_training/neural/models/audio_proto_kernel_net.py) 关闭 `use_bc_backbone`，`120,834` `SCM` / `120,594` `RBD` 参数）为起点。虽然 `Bridge A` 在极稀疏区（`12.5%`）展现出极强的抗坍缩稳健性，但在 `100%` 满样本与宽带象限（`Q3`、`Q4`）上显著落后于参数化旗舰 [`ComplexFreqConformerLD`](../../scripts/network_training/neural/models/complex_freq_conformer_ld.py)（`SCM Q1–Q4`: `89.81 m` vs `84.22 m`；宽带反向 `Q4`: `78.47 m` vs `62.42 m`）。其根本原因来自以下两重机制失配：

1. **末段全局池化擦除宽带波导干涉条纹几何**：
   在浅海波导中，第 $m, n$ 号简正波叠加产生的 $(r, \omega)$ 声强干涉条纹满足经典的波导不变量（Waveguide Invariant, $\beta$）色散律（Jang & Meyer, 2023, Sec. II.B, Eq. (4), p. 3）：
   $$\frac{f_0}{f_1} = \left(\frac{r_0}{r_1}\right)^{\beta}, \qquad \frac{\mathrm{d}\omega}{\mathrm{d}r} = \beta\frac{\omega}{r}$$
   对应在固定观测窗的频率轴上，相邻频点 $f$ 与 $f+\delta$ 之间的复声压共轭互相关相位随距离 $r$ 与简正波群慢度差 $\Delta s_{g,mn} = \mathrm{d}(\Delta k_{mn})/\mathrm{d}\omega$ 呈近似线性旋转，形成蕴含绝对距离尺度的频域条纹周期与斜率。`Bridge A` 的四阶段复残差干流经过三轮频率下采样（步幅分别为 `(1,1) -> (2,2) -> (2,2) -> (1,2)`，频率轴总压缩 $8\times$）及末端 [`AdaptiveAvgPool2d((1, 1))`](../../scripts/network_training/neural/models/complex_bridge_proto_net.py#L450)，将细粒度宽带干涉纹理压缩为无频率维度的 `64` 维平均模态向量 $h_{\text{raw}}$，丢失了跨频带相位旋转与高阶差频信息。
2. **跨 CPA 航段分布转换引发通道对比度失配与 `LayerNorm` 对线性校准的代数抵消**：
   在跨最接近点（CPA）训练—测试切分（`before_cpa <-> after_cpa`）下，受源—阵相对运动多普勒频移（Vo et al., 2025, Sec. V.B, Eq. (8), p. 239）、海况起伏及海底缓坡非均匀性影响，测试样本的通道幅值离散度（变异系数）常偏离训练集分布。专题三（`ComplexFreqConformerLD`）与专题五（`ComplexConformerProtoNet`）均尝试用评估期线性缩放调整通道对比度，但若投影头前端存在 `LayerNorm`（如 `Bridge A` 的 `embed_proj` 首层 `nn.LayerNorm(64)`），**任何线性仿射对比度拉伸在代数上都会被 `LayerNorm` 严格抵消**，使校准在嵌入空间完全失效。

### 1.2 从专题五“加法融合失败”到专题六“对数空间正交乘积核”的跃迁

专题五 [`ComplexConformerProtoNet`](../../scripts/network_training/neural/models/complex_conformer_proto_net.py) 曾尝试直接把 Stage-0 滞后流 Conformer 输出通过线性门控加到主干嵌入上（`h_fused = u_modal + alpha * str_proj(h_str)`），并使用单层无 `LayerNorm` 线性投影与跨步内 `Memory-RnC`，结果在宽带正向 `Q3 @ 100%` 发生严重崩塌（`133.94 ± 4.75 m`，较 `Bridge A` 的 `77.30 m` 恶化 `+56.64 m`）。

专题六在 `use_striation_product` 分支中采取了四项根本性的重构：
1. **抗 `LayerNorm` 抵消的幂律对比度校准**：用非负保持的归一化幂律变换取代线性仿射缩放，使校准后的通道分布形态真正穿过 `embed_proj` 首层的 `LayerNorm(64)`。
2. **Stage-1 全频复特征输入**：从双流复残差首块输出 `z_early = complex_cat([z_d0, z_l0])`（`stride=(1,1)`，`16` 复通道、100% 原始频率分辨率 $F$）而非原始浅层 `x_lag`（仅 `2` 复通道）或干流末端（$F/8$ 分辨率）提取 7 组干涉统计序列。
3. **无位置编码、用 `GroupNorm` 替代 `BatchNorm` 的 1 层轻量化 `_StriationConformerBlock`**：杜绝 `BatchNorm1d` 在小批/尾批下的运行统计污染，并避免绝对位置编码对频点坐标过拟合。
4. **对数空间正交条纹乘积核 + 独立锚点监督**：主干方向核 $z_{\text{dir}}$ 与条纹方向核 $z_{\text{str}}$ 分别在各自单位超球面 $\mathbb{S}^{63}$ 与 $\mathbb{S}^{47}$ 上独立做 $\ell_2$ 归一化与 `RnC` 约束，仅在核注意力对数 logits 层按相干度门控 $\psi(c_{\text{ind}})$ 正交相加（等价于概率空间的乘积核），实现主干梯度与条纹梯度的完全解耦。

---

## 2. 物理相干指示向量与评估期幂律对比度校准

### 2.1 三维无梯度物理相干指示向量 `_coherence_indicators`

在进入主干编码之前，[`_coherence_indicators`](../../scripts/network_training/neural/models/complex_bridge_proto_net.py#L714-L747) 纯粹从前端 `ScmDualStreamStem` / `RbdDualStreamStem` 输出的 Toeplitz 空间滞后流 `x_lag` $\in \mathbb{R}^{B \times 4 \times E \times F}$ 中提取停止梯度的三维物理状态描述符 $c_{\text{ind}} \in \mathbb{R}^{B \times 3}$。记 `x_lag` 的未压缩实部通道 `lr = x_lag[:, 0]` 与未压缩虚部通道 `li = x_lag[:, 2]`（两者形状均为 $[B, E, F]$，其中第 $0$ 行为零滞后自相关 / 平均阵元功率，第 $1 \dots E-1$ 行为空间滞后 $\Delta e \ge 1$ 的 Toeplitz 平均互谱；见 [`heads.py#L230`](../../scripts/network_training/neural/models/heads.py#L230) 与 [`heads.py#L282`](../../scripts/network_training/neural/models/heads.py#L282)）：

1. **有界宽带对数总功率（`log_energy`）**：
   $$\bar{P}_i = \frac{1}{EF}\sum_{e=0}^{E-1}\sum_{f=0}^{F-1}\bigl(l_{r,i,e,f}^2 + l_{i,i,e,f}^2\bigr), \qquad c_{\text{ind},i,0} = \tanh\!\Bigl(0.25\,\ln\bigl(\bar{P}_i + 10^{-6}\bigr)\Bigr) \in (-1, 1)$$
2. **跨阵元空间相干度（`spatial_coh`）**：当 $E > 1$ 时，计算非零空间滞后层（$e \ge 1$）与零滞后参考功率幅值（$e = 0$）之比并截断平均（若 $E = 1$ 则置 `0`）：
   $$c_{\text{ind},i,1} = \frac{1}{(E-1)F}\sum_{e=1}^{E-1}\sum_{f=0}^{F-1} \operatorname{clip}\!\left(\frac{\sqrt{l_{r,i,e,f}^2 + l_{i,i,e,f}^2 + 10^{-12}}}{\sqrt{l_{r,i,0,f}^2 + l_{i,i,0,f}^2 + 10^{-12}} + 10^{-8}},\; 0.0,\; 1.0\right) \in [0, 1]$$
3. **相邻频点复相位相干度（`freq_coh`）**：当 $F > 1$ 时，在非零滞后子集 `lr_sub = lr[:, 1:, :]`（若 $E=1$ 则用全行）上计算相邻频点沿空间滞后维的复内积归一化模长并在频率维取平均（若 $F = 1$ 则置 `0`）：
   $$c_{\text{ind},i,2} = \frac{1}{F-1}\sum_{f=0}^{F-2} \operatorname{clip}\!\left(\frac{\left|\sum_{e} \tilde{l}_{i,e,f+1}\,\tilde{l}^*_{i,e,f}\right|_{\epsilon_{12}}}{\sqrt{\bigl(\sum_e |\tilde{l}_{i,e,f+1}|^2\bigr)\bigl(\sum_e |\tilde{l}_{i,e,f}|^2\bigr) + 10^{-12}} + 10^{-8}},\; 0.0,\; 1.0\right) \in [0, 1]$$
   其中 $|z|_{\epsilon_{12}} = \sqrt{(\operatorname{Re} z)^2 + (\operatorname{Im} z)^2 + 10^{-12}}$。全过程包裹于 `with torch.no_grad():` 并执行 `.detach()`（[`L716, L747`](../../scripts/network_training/neural/models/complex_bridge_proto_net.py#L716-L747)），确保 $c_{\text{ind}}$ 仅作为环境相干态的条件门控观测，不向前端传递额外反向梯度。

### 2.2 `LayerNorm` 尺度与仿射对比度不变性的代数抵消证明

**命题 1（线性缩放与线性对比度拉伸被 `LayerNorm` 代数抵消）**：
设末端空间均值池化后的非负模态幅值向量为 $h \in \mathbb{R}_{\ge 0}^{D}$（本项目默认 $D = 4C = 64$），其通道均值与样本内有偏（总体）标准差分别为 $\mu_h = \frac{1}{D}\sum_{d=1}^D h_d$ 与 $\sigma_h = \sqrt{\frac{1}{D}\sum_{d=1}^D (h_d - \mu_h)^2}$。设 `embed_proj[0]` 为标准层归一化 $\operatorname{LN}(x)_d = \gamma_d \frac{x_d - \mu(x)}{\sqrt{\sigma(x)^2 + \varepsilon_{\text{LN}}}} + \beta_d$（其中 $\varepsilon_{\text{LN}} = 10^{-5}$）。

- **情形 A（输入/特征线性增益，如 `ACA-Net` AGC, Vo et al. 2025, Sec. II.B, Eq. (2), p. 238）**：若对特征施加任意正标量增益 $h' = \alpha h$（$\alpha > 0$），则 $\mu(h') = \alpha \mu_h$，$\sigma(h') = \alpha \sigma_h$，于是：
  $$\frac{h'_d - \mu(h')}{\sqrt{\sigma(h')^2 + \varepsilon_{\text{LN}}}} = \frac{\alpha(h_d - \mu_h)}{\sqrt{\alpha^2 \sigma_h^2 + \varepsilon_{\text{LN}}}} = \frac{h_d - \mu_h}{\sqrt{\sigma_h^2 + \varepsilon_{\text{LN}}/\alpha^2}} \xrightarrow{\sigma_h^2 \gg \varepsilon_{\text{LN}}} \frac{h_d - \mu_h}{\sigma_h}$$
  除极微小 $\varepsilon_{\text{LN}}$ 扰动外，线性增益 $\alpha$ 被完全消去。
- **情形 B（零均值中心仿射对比度拉伸，如专题五 `ComplexConformerProtoNet` `L604` 在无 `LayerNorm` 下的公式）**：若执行中心保持的线性对比度校准 $h'_d = \mu_h + g\,(h_d - \mu_h)$（且假设截断 $\operatorname{ReLU}(h'_d)$ 未激活或忽略截断边界），则直接有：
  $$\mu(h') = \frac{1}{D}\sum_{d=1}^D \bigl[\mu_h + g(h_d - \mu_h)\bigr] = \mu_h, \qquad \sigma(h') = \sqrt{\frac{1}{D}\sum_{d=1}^D g^2 (h_d - \mu_h)^2} = g\,\sigma_h$$
  代入 `LayerNorm`（忽略 $\varepsilon_{\text{LN}} \ll \sigma^2$）立得：
  $$\frac{h'_d - \mu(h')}{\sigma(h')} = \frac{g\,(h_d - \mu_h)}{g\,\sigma_h} \equiv \frac{h_d - \mu_h}{\sigma_h}$$
  **结论**：在以 `LayerNorm(64)` 作为首层的 `Bridge A` 投影头 [`embed_proj`](../../scripts/network_training/neural/models/complex_bridge_proto_net.py#L451-L456) 之前，任何中心仿射对比度增益 $g$ 都会在代数上被精确抵消为 $1$，这也是为什么专题五必须拆除 `LayerNorm` 才能使线性对比度校准生效，但拆除 `LayerNorm` 又削弱了多通道优化稳定性。

### 2.3 非线性幂律对比度校准及非抵消性证明

为在不破坏 `Bridge A` 原生 `embed_proj`（含首层 `LayerNorm(64)`）退化等价性的前提下使评估期对比度校准真实穿透 `LayerNorm`，[`_encode_stream_pass`](../../scripts/network_training/neural/models/complex_bridge_proto_net.py#L835-L864) 在评估期引入**相干度阻尼非线性幂律对比度校准**。

1. **训练期变异系数跟踪**（[`L835-L847`](../../scripts/network_training/neural/models/complex_bridge_proto_net.py#L835-L847)）：
   对 $h_{\text{raw}} \in \mathbb{R}_{\ge 0}^{B \times 4C}$ 计算每个样本跨通道均值 $\mu_{h,i}$、零自由度（`correction=0`）标准差 $\sigma_{h,i} = \sqrt{\operatorname{Var}_d(h_{\text{raw},i}) + 10^{-12}}$ 与通道变异系数（Coefficient of Variation）：
   $$v_{\text{cur},i} = \frac{\sigma_{h,i}}{\mu_{h,i} + 10^{-5}}$$
   训练期（`self.training == True`）保持 $h_{\text{cal}} \equiv h_{\text{raw}}$ 不变（不扰动反向梯度）；仅当不是无增广干净记忆通路（`not is_clean_pass`）时，以动量 `contrast_momentum = 0.05` 更新缓冲 `running_cv`（初值 `0.60`，[`L537`](../../scripts/network_training/neural/models/complex_bridge_proto_net.py#L537)）并置 `contrast_ready = True`：
   $$v_{\text{run}} \leftarrow (1 - 0.05)\,v_{\text{run}} + 0.05\,\overline{v}_{\text{cur}}$$
2. **评估期相干度阻尼幂律校准**（`not self.training and bool(self.contrast_ready)`，[`L848-L864`](../../scripts/network_training/neural/models/complex_bridge_proto_net.py#L848-L864)）：
   首先通过固定物理缓冲区 `eta_weight = [0.5, 2.5, 3.0]` 与 `eta_bias = -2.2`（[`L539-L540`](../../scripts/network_training/neural/models/complex_bridge_proto_net.py#L539-L540)）计算相干度阻尼系数 $\eta_i \in (0.60, 1.0)$：
   $$\eta_{\text{logit},i} = c_{\text{ind},i}\begin{bmatrix}0.5 \\ 2.5 \\ 3.0\end{bmatrix} - 2.2, \qquad \eta_i = 1.0 - 0.40\,\sigma(\eta_{\text{logit},i})$$
   物理含义为：当输入时空相干度与能量都很高时（$c_{\text{ind},i}$ 各分量偏大，$\sigma(\eta_{\text{logit},i}) \to 1$），阻尼因子 $\eta_i \to 0.60$ 保护原有高信噪比模态动态范围不被过度篡改；当声场受多径/噪声干扰导致相干度下降时，$\eta_i \to 1.0$ 充分激活校准。随后计算幂律指数 $g_i$ 与校准模态向量 $h_{\text{cal},i}$：
   $$r_i = \operatorname{clip}\!\left(\frac{\max(v_{\text{run}}, 10^{-5})}{v_{\text{cur},i} + 10^{-5}},\; 0.25,\; 4.0\right), \qquad g_i = \operatorname{clip}\!\Bigl(r_i^{\,0.65\,\eta_i},\; 0.80,\; 1.45\Bigr)$$
   $$h_{\text{cal},i,d} = \mu_{h,i}\left(\frac{h_{\text{raw},i,d} + 10^{-6}}{\mu_{h,i} + 10^{-6}}\right)^{g_i}$$
   （若 `contrast_ready == False`，直接回退 $h_{\text{cal}} = h_{\text{raw}}$）。

**命题 2（幂律对比度校准穿透 `LayerNorm` 的非线性机理证明）**：
记相对均值比 $u_d = (h_{\text{raw},i,d} + \epsilon_0)/(\mu_{h,i} + \epsilon_0) > 0$，令 $\delta_d = u_d - 1$。在 $u_d = 1$ 附近对 $u_d^{g_i} = (1 + \delta_d)^{g_i}$ 做二阶泰勒展开：
$$h_{\text{cal},i,d} = \mu_{h,i}(1 + \delta_d)^{g_i} = \mu_{h,i}\left[1 + g_i \delta_d + \frac{g_i(g_i - 1)}{2}\delta_d^2 + O(\delta_d^3)\right]$$
当 $g_i \neq 1$ 时：
1. **一阶项** $g_i \mu_{h,i}\delta_d = g_i(h_{\text{raw},i,d} - \mu_{h,i})$ 沿期望方向缩放对比度（$v_{\text{cur}} < v_{\text{run}} \implies g_i > 1$ 拉伸对比度，$v_{\text{cur}} > v_{\text{run}} \implies g_i < 1$ 抑制离群尖峰）；
2. **二阶及高阶非对称项** $\frac{g_i(g_i-1)}{2}\mu_{h,i}\delta_d^2$ 实质性地改变了向量各分量的**偏度（Skewness）与相对峰值/谷值比**——当 $g_i > 1$ 时凸函数 $u \mapsto u^{g_i}$ 对强主导简正波模态通道施加超线性放大、对弱噪声基底通道压低；当 $g_i < 1$ 时凹函数压缩强峰值通道、抬升次主导模态相对占比。由于 `LayerNorm` 仅对向量的**一阶矩（均值）与二阶矩（方差）**做线性仿射标准化，它无法逆转 $u \mapsto u^{g_i}$ 所改变的三阶及更高阶形状分布！单测 [`test_eval_invariances_power_law_contrast_and_checkpoint_roundtrip`](../../scripts/network_training/neural/tests/test_complex_bridge_proto_net.py#L524-L540) 亦直接验证：在冻结权重下改变 `running_cv`（`0.05 -> 2.50`）会导致 `h_cal`、经过 `LayerNorm` 后的归一化嵌入 `z_dir` 以及最终预测输出均产生显著非零差异（`max |z_high - z_low| > 1e-3`），证明幂律校准不会被 `LayerNorm` 代数抵消。此外，由于 $h_{\text{raw}} \ge 0$，幂律变换天然保证 $h_{\text{cal}} \ge 0$，无需像专题五那样外加 $\operatorname{ReLU}$ 截断即可维持幅值特征非负性。

---

## 3. Stage-1 全频分辨率 7 组跨频干涉统计

### 3.1 特征来源与多通道复滤波优势

在 [`_run_stream`](../../scripts/network_training/neural/models/complex_bridge_proto_net.py#L750-L753) 中，双流骨干（`depth_backbone` 与 `lag_backbone`）各自包含 4 个 [`_BridgeComplexResBlock`](../../scripts/network_training/neural/models/complex_bridge_proto_net.py#L203-L256)。首块 `backbone[0]` 的步幅为 `stride = (1, 1)`，输出通道数 `h1 = max(1, base_channels // 2)`（默认 `base_channels = 16` 时 `h1 = 8`），完全保留了空间网格与 **100% 原始频率分辨率 $F$**。

[`_encode_stream_pass`](../../scripts/network_training/neural/models/complex_bridge_proto_net.py#L866-L867) 将两路首块复特征沿实虚分离格式拼接（[`complex_cat`](../../scripts/network_training/neural/models/heads.py#L56-L64)）：
$$z_{\text{early}} = \operatorname{complex\_cat}([z_{d,0},\, z_{l,0}]) \in \mathbb{R}^{B \times 2 c_{\text{early}} \times E \times F}$$
其中 $c_{\text{early}} = 2 h_1 = 2 \max(1, \lfloor c/2 \rfloor) = 16$（`base_channels = 16` 时），$z_{\text{early}}$ 共含 $16$ 个复通道（$32$ 个实通道）。与直接读取未经过卷积的 `x_lag`（仅 $2$ 复通道）的专题五相比，Stage-1 `z_early` 同时融合了 `(depth, freq)` 与 `(lag, freq)` 经过并行 `3×3` + `1×5` 复卷积滤波与 `ComplexModReLU` 去噪后的高维特征（`16` 复通道 vs `2` 复通道），又不损失频轴分辨率（与 [`ComplexFreqConformerLD`](../../scripts/network_training/neural/models/complex_freq_conformer_ld.py#L300) 中的 Stage-1 思路一脉相承，但通过 `ComplexBatchRenorm2d` 消除了小批统计漂移）。

### 3.2 七组跨阵元干涉与共轭差频统计的精确数学定义

[`_encode_striation`](../../scripts/network_training/neural/models/complex_bridge_proto_net.py#L755-L807) 将 `z_early` 拆分为实部 $S_r \in \mathbb{R}^{B \times c_s \times E \times F}$ 与虚部 $S_i \in \mathbb{R}^{B \times c_s \times E \times F}$（记 $c_s = c_{\text{early}} = 16$，复张量 $Z = S_r + j S_i$），在每个频点 $f \in \{0, \dots, F-1\}$ 上构造以下 **7 组共 `7 × c_early = 112` 维**统计量：

1. **通道–空间联合标准化对数幅值**（[`L759-L762`](../../scripts/network_training/neural/models/complex_bridge_proto_net.py#L759-L762)）：
   $$L_{b,k,e,f} = \frac{1}{2}\ln\!\bigl(S_{r,b,k,e,f}^2 + S_{i,b,k,e,f}^2 + 10^{-6}\bigr)$$
   在每个样本、每个频点切片上沿 `(channel, spatial)` 两维（`dim=(1, 2)`，即 `correction=0`）独立标准化，从而消除源绝对声级与单频谱总增益，仅保留跨通道与跨阵元的相对模态干涉深度分布：
   $$\widetilde{L}_{b,k,e,f} = \frac{L_{b,k,e,f} - \mu_{ce}(b,f)}{\sqrt{\sigma^2_{ce}(b,f) + 10^{-6}}}$$
2. **特征组 1 — 空间平均对数幅值谱 `mag_mean`** $\in \mathbb{R}^{B \times c_s \times F}$（[`L763`](../../scripts/network_training/neural/models/complex_bridge_proto_net.py#L763)）：
   $$M_{b,k,f} = \frac{1}{E}\sum_{e=0}^{E-1} \widetilde{L}_{b,k,e,f}$$
   表征各复通道随频率变化的平均模态强度包络。
3. **特征组 2 — 7 点去趋势高频条纹振荡 `mag_osc`** $\in \mathbb{R}^{B \times c_s \times F}$（[`L767-L775`](../../scripts/network_training/neural/models/complex_bridge_proto_net.py#L767-L775)）：
   当 $F \ge 7$ 时，沿频率轴做双侧 `3` 格边界复制填充（`F.pad(..., (3,3), mode="replicate")`）并施以窗宽 $7$、步幅 $1$ 的均值池化得到低频缓变基线 $\bar{M}_{b,k,f}$，相减提取高通条纹振荡分量（若 $F < 7$ 则退化为全频段去均值）：
   $$O_{b,k,f} = \begin{cases} M_{b,k,f} - \frac{1}{7}\sum_{u=-3}^{3} M_{b,k,\operatorname{clip}(f+u,0,F-1)}, & F \ge 7 \\ M_{b,k,f} - \frac{1}{F}\sum_{u=0}^{F-1} M_{b,k,u}, & F < 7 \end{cases}$$
4. **特征组 3 — 中心化空间模态离散度 `mag_std`** $\in \mathbb{R}^{B \times c_s \times F}$（[`L764-L765`](../../scripts/network_training/neural/models/complex_bridge_proto_net.py#L764-L765)）：
   $$D^{\text{raw}}_{b,k,f} = \sqrt{\frac{1}{E}\sum_{e=0}^{E-1}\bigl(\widetilde{L}_{b,k,e,f} - M_{b,k,f}\bigr)^2 + 10^{-8}}, \qquad D_{b,k,f} = D^{\text{raw}}_{b,k,f} - \frac{1}{F}\sum_{u=0}^{F-1} D^{\text{raw}}_{b,k,u}$$
   刻画每个频点上垂直阵元深度剖面的驻波节/腹起伏剧烈程度。
5. **特征组 4–7 — 双频移步长 $\delta \in \{1, 2\}$ 空间归一化跨频共轭互谱实/虚部 `dr_1, di_1, dr_2, di_2`** $\in \mathbb{R}^{B \times c_s \times F}$（[`L777-L795`](../../scripts/network_training/neural/models/complex_bridge_proto_net.py#L777-L795)）：
   对每个频率滞后步长 $\delta \in \{1, 2\}$，当 $F > \delta$ 时，先计算逐频点沿空间维的总功率 $P_{b,k,f} = \sum_{e=0}^{E-1}\bigl(S_{r,b,k,e,f}^2 + S_{i,b,k,e,f}^2\bigr)$，再对所有 $f \in \{0, \dots, F-\delta-1\}$ 计算复通道内的空间共轭互谱归一化余弦/正弦分量（对应复内积 $\langle Z(f+\delta), Z(f) \rangle_E = \sum_e Z(f+\delta)\,Z^*(f)$）：
   $$\widetilde{d}_{r,\delta}(b,k,f) = \frac{\sum_{e=0}^{E-1}\bigl(S_{r,b,k,e,f+\delta} S_{r,b,k,e,f} + S_{i,b,k,e,f+\delta} S_{i,b,k,e,f}\bigr)}{\sqrt{P_{b,k,f+\delta} P_{b,k,f} + 10^{-8}}}$$
   $$\widetilde{d}_{i,\delta}(b,k,f) = \frac{\sum_{e=0}^{E-1}\bigl(S_{i,b,k,e,f+\delta} S_{r,b,k,e,f} - S_{r,b,k,e,f+\delta} S_{i,b,k,e,f}\bigr)}{\sqrt{P_{b,k,f+\delta} P_{b,k,f} + 10^{-8}}}$$
   右侧通过 `F.pad(..., (0, delta), mode="replicate")` 将长度补齐为 $F$，随后做频域中心化（及对虚部取中心化绝对值，使超前/滞后方向对称且抑制全局零频相位漂移）：
   $$d_{r,\delta} = \widehat{d}_{r,\delta} - \frac{1}{F}\sum_{u=0}^{F-1} \widehat{d}_{r,\delta}(u), \qquad d_{i,\delta} = \left|\widehat{d}_{i,\delta} - \frac{1}{F}\sum_{u=0}^{F-1} \widehat{d}_{i,\delta}(u)\right|$$
   （若 $F \le \delta$，则 $d_{r,\delta}, d_{i,\delta}$ 置为全零张量以兼容 $F=1$ 极端退化网格，见 [`test_complex_bridge_proto_net.py#L364-L386`](../../scripts/network_training/neural/tests/test_complex_bridge_proto_net.py#L364-L386)）。最后沿通道拼接并转置为频率序列：
   $$\text{spec\_seq} = \bigl[M,\ O,\ D,\ d_{r,1},\ d_{i,1},\ d_{r,2},\ d_{i,2}\bigr]^\top \in \mathbb{R}^{B \times F \times 7 c_{\text{early}}}$$
   （`base_channels = 16` 时为 $[B, F, 112]$）。

> [!NOTE]
> **共轭差频统计与浅海物理互谱测距的联系**：
> Jang & Meyer (2023, Sec. II.A, Eq. (1), p. 2) 及所引 Rakotonarivo & Kuperman (2012, `未附本地 PDF`) 利用不同时间快拍间声压共轭乘积 $\operatorname{Re}\{p_{n,1} p_{n,2}^*\} \propto \cos[4\pi f \dot{r}_n t_\Delta / v_p]$ 提取径向速度，并在同 paper Sec. II.B Eq. (7)–(8) (p. 4) 对去均值、归一化后的跨频强度做互相关匹配以估计距离 $r_n$。本模块把“共轭互乘 + 频域去均值/归一化”移至同一个时间窗内的跨频率滞后 $\delta \in \{1, 2\}$ 上：因为相邻频点复波导传递函数 $G(r, f+\delta) G^*(r, f) \approx \sum_{m,n} A_m A_n^* \exp\bigl(j[(k_m(f+\delta)-k_n(f))r]\bigr)$ 的实虚振荡角频率直接由模态群慢度与真实距离 $r$ 共同决定，从而把**隐含于复相位中的绝对测距信息显式编码为纯实值序列 Token**。

---

## 4. 无位置编码 `_StriationConformerBlock` 与注意力池化

### 4.1 逐层架构与张量维度流

对频率序列 $\text{spec\_seq} \in \mathbb{R}^{B \times F \times 7 c_{\text{early}}}$，条纹分支首先计算模型宽度：
$$d_{\text{str}} = \max\!\left(4,\; 4\left\lceil \frac{3c}{4} \right\rceil\right) = \max\!\left(4,\; \frac{3c + 3}{4}\Big|_{\text{int}} \times 4\right)$$
当默认 $c = 16$ 时，$d_{\text{str}} = 48$，4 头注意力每头维度 $d_{\text{head}} = 12$，前馈隐层维度 $\text{ffn\_dim} = \max(8, 4c) = 64$，池化隐层维度 $\text{attn\_hidden} = \max(4, c) = 16$，卷积核大小 $k = 5$，丢弃率 $p_{\text{conf}} = \min(0.1, \text{dropout})$（[`L438, L476-L488`](../../scripts/network_training/neural/models/complex_bridge_proto_net.py#L438-L488)）。表 1 给出整条纹分支每一层的精确张量形状、激活函数与可训练参数量（`base_channels = 16`）：

| 模块名称 | 源码锚点 | 子层算子序列 | 输出形状（默认 `c=16`） | 参数量 |
| :--- | :--- | :--- | :---: | ---: |
| `seq_proj` | [`L479-L482`](../../scripts/network_training/neural/models/complex_bridge_proto_net.py#L479-L482) | `Linear(112, 48, bias=False) -> LayerNorm(48)` | $[B, F, 48]$ | `5,472` |
| `conformer.ffn1` | [`L292-L299, L337`](../../scripts/network_training/neural/models/complex_bridge_proto_net.py#L292-L299) | `x + 0.5 * Dropout(Linear(64,48)(Dropout(SiLU(Linear(48,64)(LN(x))))))`（无偏置） | $[B, F, 48]$ | `6,240` |
| `conformer.mhsa` | [`L301-L309`](../../scripts/network_training/neural/models/complex_bridge_proto_net.py#L301-L309) / [`L339-L341`](../../scripts/network_training/neural/models/complex_bridge_proto_net.py#L339-L341) | `x + Dropout(MHA(LN(x), num_heads=4, bias=False))`（无位置编码） | $[B, F, 48]$ | `9,312` |
| `conformer.conv` | [`L311-L324`](../../scripts/network_training/neural/models/complex_bridge_proto_net.py#L311-L324) / [`L343-L347`](../../scripts/network_training/neural/models/complex_bridge_proto_net.py#L343-L347) | `LN -> T -> PWConv1d(48,48) -> DWConv1d(48, k=5, pad=2, g=48) -> GN(4,48) -> SiLU -> PWConv1d(48,48) -> Dropout -> T + x` | $[B, F, 48]$ | `5,040` |
| `conformer.ffn2` + `final_norm` | [`L326-L334`](../../scripts/network_training/neural/models/complex_bridge_proto_net.py#L326-L334) / [`L349-L350`](../../scripts/network_training/neural/models/complex_bridge_proto_net.py#L349-L350) | `LN(x + 0.5 * FFN2(LN(x)))` | $[B, F, 48]$ | `6,336` |
| `attn_pool` + 均值混合 | [`L490-L494, L805-L806`](../../scripts/network_training/neural/models/complex_bridge_proto_net.py#L490-L494) | `0.5 * (Softmax_F(Linear(16,1)(Tanh(Linear(48,16)(seq))))^T seq + Mean_F(seq))` | $[B, 48]$ | `801` |
| `str_proj` + $\ell_2$ 归一化 | [`L495, L807`](../../scripts/network_training/neural/models/complex_bridge_proto_net.py#L495) | `L2Normalize(Linear(48, 48)(h_str), eps=1e-8)` | $[B, 48]\ (\mathbb{S}^{47})$ | `2,352` |
| `psi_gate` + `logit_str_scale` | [`L496-L501`](../../scripts/network_training/neural/models/complex_bridge_proto_net.py#L496-L501) | `Linear(3, 1)`（零权/`b=-0.5`）+ 标量 `Parameter(log(10.0))` | $[B, 1]$ / `()` | `5` |
| **条纹模块自身小计** | — | — | — | **`35,558`** |

> [!NOTE]
> **与 `bproto_wo_striation_product` 总参数差值（`38,726`）的精确核对**：
> 表 1 显示条纹模块自身占 **`35,558`** 个参数；另外，当启用 `use_striation_product = True` 时，混合标签分布读出头（`use_hybrid_ld_readout = True`）的输入特征拼接为 $f_{\text{raw}} = [h_{\text{cal}}, z_{\text{str}}] \in \mathbb{R}^{B \times (64+48)}$，使 `ld_feat_norm`（`128 -> 224`，`+96`）与 `ld_mlp[0]`（`64x64 -> 112x64`，`+3,072`）共多出 **`+3,168`** 个参数。两者之和 $35,558 + 3,168 = \mathbf{38,726}$，与 [`diagnostics.json`](../../output/data/topic06-bridge-sota-summary/diagnostics.json) 实测的 `168,084 - 129,358 = 38,726`（`SCM`）及 `167,844 - 129,118 = 38,726`（`RBD`）逐个参数完全一致。

### 4.2 与 Conformer 原论文（Gulati et al., 2020）的关键工程差异对照

| 架构维度 | Gulati et al. (2020) 原论文 Conformer | 本项目 `_StriationConformerBlock` 适配 | 水声物理与小样本统计动因 |
| :--- | :--- | :--- | :--- |
| **位置编码（MHSA）** | Transformer-XL 相对正弦位置编码（Sec. 2.1, Fig. 3, p. 2） | **无位置编码**标准多头自注意力（[`L302-L308`](../../scripts/network_training/neural/models/complex_bridge_proto_net.py#L302-L308)） | 窄带 `22` 导频频率与宽带 `64` mel 频率网格本身作为局部卷积的有序索引；去掉绝对/相对序列位置嵌入可避免 `S5` 航段频偏多普勒变化下的位置索引过拟合 |
| **前端下采样** | 卷积子采样（`10 ms -> 40 ms` rate，Sec. 2, Fig. 1, p. 1–2） | **无下采样**，在 Stage-1 全频分辨率 $F$ 提取 `7` 组干涉统计后直接投影 | 保留完整 $\delta \in \{1, 2\}$ 差频干涉条纹周期分辨率 |
| **卷积模块结构** | `LN -> PWConv(2x) -> GLU -> 1D-DWConv(k=32) -> BatchNorm -> Swish -> PWConv`（Sec. 2.2, Fig. 2, p. 2 & Sec. 3.4.5, p. 4） | `LN -> PWConv(1x) -> DWConv(k=5) -> GroupNorm(4, 48) -> SiLU -> PWConv(1x)`（[`L311-L324`](../../scripts/network_training/neural/models/complex_bridge_proto_net.py#L311-L324)） | ① 去掉 `2x` 扩展与 GLU 门控以严控小样本参数容量；② `k=5` 聚焦局域相邻 `5` 个频带的色散斜率导数；③ **用 `GroupNorm(num_heads=4, d_str=48)` 替代 `BatchNorm1d`**，彻底阻断小批/尾批统计量漂移进入条纹支路 |
| **FFN 扩展倍率** | 扩展比 $4\times$（Sec. 2.3, Fig. 4, p. 3），偏置默认开启 | 扩展比 `64/48 = 4/3`（`ffn_dim = 4*c`），全部线性层/卷积层 **`bias=False`**（[`L294-L332`](../../scripts/network_training/neural/models/complex_bridge_proto_net.py#L294-L332)） | 抑制过参数化并保持尺度归一特性 |
| **网络深度** | $16 \sim 17$ 层 Conformer Block（Table 1, p. 3） | **单层（`1` 层）** `_StriationConformerBlock` | 避免与主干竞争参数预算（`35.6k` vs `120.8k` 基座）及稀疏密度下深度注意力过拟合 |
| **保留相同的核心设计** | Macaron-Net 双半步残差 `0.5 * FFN` 夹心 + `MHSA` 后接 `Conv` + 末端 `LayerNorm`（Sec. 2.4, Eq. (1), p. 2） | **完全保留**（[`L337-L350`](../../scripts/network_training/neural/models/complex_bridge_proto_net.py#L337-L350)），`SiLU` 即 $\beta=1$ 的 Swish | Gulati et al. (2020) Table 3–5（p. 4）已证实 `MHSA -> Conv` 串行与半步 Macaron FFN 显著优于单 FFN 与并行支路 |

---

## 5. 对数空间正交条纹乘积核与 `use_striation_product` 开关分析

### 5.1 对数空间相加 $\iff$ 概率空间乘积核的严格推导

在 [`_query_support_readout`](../../scripts/network_training/neural/models/complex_bridge_proto_net.py#L989-L1025) 中，设查询样本 $i$ 的主干方向嵌入与条纹方向嵌入分别为 $z_{\text{dir},i} \in \mathbb{S}^{63}$ 和 $z_{\text{str},i} \in \mathbb{S}^{47}$，支持集第 $j$ 个原型对应存储 $(s_{z,j}, s_{e,j}, s_{\text{str},j}, s_{y,j})$（其中训练集采用留一法自匹配屏蔽 `effective_mask`，验证/测试集屏蔽为空）。定义两个独立的可学习对数逆温度尺度参数与一个相干度门控函数：
- **主干方向核逆温度**：$\gamma_{\text{dir}} = \exp\bigl(\operatorname{clip}(\text{logit\_scale},\ \ln 2.0,\ \ln 50.0)\bigr) \in [2.0, 50.0]$（初值 `12.0`，[`L457, L990`](../../scripts/network_training/neural/models/complex_bridge_proto_net.py#L457)）；
- **条纹方向核逆温度**：$\gamma_{\text{str}} = \exp\bigl(\operatorname{clip}(\text{logit\_str\_scale},\ \ln 2.0,\ \ln 40.0)\bigr) \in [2.0, 40.0]$（初值 `10.0`，[`L499-L501, L1006-L1008`](../../scripts/network_training/neural/models/complex_bridge_proto_net.py#L499-L501)）；
- **相干度条件门控**：$\psi_i = \psi(c_{\text{ind},i}) = \sigma\bigl(\text{psi\_gate}(c_{\text{ind},i})\bigr) \in (0, 1)$（`Linear(3, 1)` 零权重、偏置 `-0.5`，初始 $\psi_0 = \sigma(-0.5) \approx 0.3775$，[`L496-L498, L1009`](../../scripts/network_training/neural/models/complex_bridge_proto_net.py#L496-L498)）。

查询 $i$ 与原型 $j$ 的融合核 logits 为（包含可选径向惩罚项，见[第 06 篇](06-prototype-kernel-radial-and-rnc-loss.md)）：
$$\ell_{ij} = \gamma_{\text{dir}}\langle z_{\text{dir},i}, s_{z,j}\rangle - \mathbf{1}_{\text{rad}}\,\gamma_{\text{rad}}(c_{\text{ind},i})\,\min\!\bigl((e_i - s_{e,j})^2,\, 4.0\bigr) + \mathbf{1}_{\text{str}}\,\psi_i\,\gamma_{\text{str}}\langle z_{\text{str},i}, s_{\text{str},j}\rangle$$

将各分量分别定义为单位球面上的 von Mises–Fisher（或高斯等效）非归一化核密度：
$$K_{\text{dir}}(i, j) = \exp\!\bigl(\gamma_{\text{dir}}\langle z_{\text{dir},i}, s_{z,j}\rangle\bigr), \quad K_{\text{rad}}(i, j) = \exp\!\Bigl(-\gamma_{\text{rad}}(c_{\text{ind},i})\min\bigl((e_i - s_{e,j})^2, 4.0\bigr)\Bigr), \quad K_{\text{str}}(i, j) = \exp\!\bigl(\gamma_{\text{str}}\langle z_{\text{str},i}, s_{\text{str},j}\rangle\bigr)$$
则经沿支持集 $j$ 的 `softmax` 归一化后，核注意力权重 $w_{ij}$ 严格满足**加权概率乘积核（Product of Experts Kernel）**恒等式：
$$w_{ij} = \frac{\exp(\ell_{ij})}{\sum_{m \notin \mathcal{M}_i} \exp(\ell_{im})} = \frac{K_{\text{dir}}(i,j)\,K_{\text{rad}}(i,j)^{\mathbf{1}_{\text{rad}}}\,K_{\text{str}}(i,j)^{\mathbf{1}_{\text{str}}\psi_i}}{\sum_{m \notin \mathcal{M}_i} K_{\text{dir}}(i,m)\,K_{\text{rad}}(i,m)^{\mathbf{1}_{\text{rad}}}\,K_{\text{str}}(i,m)^{\mathbf{1}_{\text{str}}\psi_i}}$$

**几何与优化优势分析**：
1. **乘法交集约束而非加法掩蔽**：加法特征融合（专题五 $z \propto u_{\text{modal}} + \alpha \text{str\_proj}(h_{\text{str}})$）一旦条纹投影存在方差漂移就会直接旋转主干方向向量 $z$，破坏 `Bridge A` 主干相似度结构；而概率乘积核下，原型 $j$ 只有**同时**在主干模态域 $K_{\text{dir}}$、径向声压域 $K_{\text{rad}}$ 与宽带条纹域 $K_{\text{str}}$ 上均与查询样本一致时才能获得高权重（逻辑“软交集”）。
2. **相干度退化时的安全回退**：当样本频域干涉清晰时，$\psi_i$ 上升并使条纹专家锐化距离匹配（消除简正波多解模糊）；当窄带或低相干样本无法形成可靠条纹时，网络可学习令 $\psi_i \to 0$，此时 $K_{\text{str}}^{\psi_i} \to 1$，核注意力平滑退化为纯主干–径向核，**从结构上根除了专题五 `Q3` 正向宽带的过校准崩塌**。
3. **独立的条纹锚点与连续排序对比监督**（[`L1013-L1017, L1302-L1310`](../../scripts/network_training/neural/models/complex_bridge_proto_net.py#L1013-L1017)）：
   在融合核之外，条纹支路同时计算纯条纹 Nadaraya–Watson 插值 $\hat{y}_{\text{str,nw},i} = \sum_j \operatorname{softmax}_j(\gamma_{\text{str}}\langle z_{\text{str},i}, s_{\text{str},j}\rangle)\,s_{y,j}$，并在总损失中施加物理空间 `SmoothL1` 监督（权重 `str_nw_weight = 0.04`）与条纹批内 `RnC` 损失（权重 `str_rnc_weight = 0.05`，温度 `0.20`），迫使 $z_{\text{str}}$ 自身独立具备连续距离保序性与预测辨别力，而不是寄生在主干梯度上。

### 5.2 `use_striation_product` 开关的消融行为与适用边界

当 `use_striation_product = False` 时（[`L475-L508, L831-L833, L999-L1020, L1302-L1310`](../../scripts/network_training/neural/models/complex_bridge_proto_net.py#L475-L508)）：
- 不实例化 `seq_proj`、`conformer`、`attn_pool`、`str_proj`、`psi_gate`、`logit_str_scale`（减省 `35,558` 参数；若 `use_hybrid_ld_readout=True`，`ld_in_dim` 从 `112` 缩减至 `64`，共省 `38,726` 参数）；
- 禁用评估期幂律对比度校准（$h_{\text{cal}} \equiv h_{\text{raw}}$）；
- 移除支持集 `str_embeds` 刷新与条纹两项辅助损失（`0.04 * SmoothL1(y_str_nw)` 与 `0.05 * RnC(z_str)`）。

根据 [`06-bridge-proto-sota-report.md`](../report/06-bridge-proto-sota-report.md#51-h3-检验四组件-leave-one-out-正交消融100-vs-125bs64) 与 [`bproto_ablation.md`](../../output/data/topic06-bridge-sota-summary/bproto_ablation.md) 在 `bs=64` 下的实证 Leave-One-Out 消融结果（表 2）：

| 评测范围 / 象限 | 密度 (`stride`) | `Full` MAE (`m`) | `w/o StriationProduct` MAE (`m`) | $\Delta\text{MAE}_{\text{vs Full}}$ (`m`)（`> 0` 为正向贡献） | 机理归因结论 |
| :--- | :---: | :---: | :---: | :---: | :--- |
| **`SCM Q1–Q4`** | `100%` (`s=1`) | `82.76 ± 1.88` | `93.03 ± 1.73` | **`+10.27 ± 0.49`** | **全模型第一大核心增益引擎** |
| **`All Q1–Q5`** | `100%` (`s=1`) | `85.99 ± 2.17` | `94.76 ± 1.53` | **`+8.76 ± 0.91`** | 跨 5 象限全量全面正向增益 |
| `Q4`（宽带 `mel-64` 反向） | `100%` (`s=1`) | `54.87 ± 6.95` | `77.73 ± 2.15` | **`+22.87 ± 8.73`** | 剥离后直接跌回 `Bridge A`（`78.47 m`）水平 |
| `Q3`（宽带 `mel-64` 正向） | `100%` (`s=1`) | `73.04 ± 2.95` | `88.74 ± 1.30` | **`+15.70 ± 4.00`** | 宽带正向不仅零回退，反贡献 `-15.70 m` 净降错 |
| `Q1`（窄带 `SCM` 正向） | `100%` (`s=1`) | `91.81 ± 2.61` | `97.06 ± 0.78` | **`+5.26 ± 2.53`** | 稀疏 22 导频仍有效辅助正向匹配 |
| **`SCM Q1–Q4`** | `12.5%` (`s=8`) | `93.05 ± 6.40` | `97.07 ± 7.73` | **`+4.02 ± 2.06`** | 在仅 `61–81` 窗下仍稳健贡献 `Q3`（`+10.34 m`）与 `Q4`（`+7.43 m`） |
| `Q5`（`RBD` 窄带 `12.5%`） | `12.5%` (`s=8`) | `114.00 ± 8.03` | `105.57 ± 6.83` | **`-8.42 ± 5.14`**（边界） | **诚实边界披露**：在波束域 `21` 阵元×`22` 离散窄带频点、`N=81` 极低样本下，`35.6k` 条纹 Conformer 参数发生轻微过参数化，剥离后即恢复至 `Bridge A` 水平（`105.17 m`） |

---

## 6. 参考文献

1. **Gulati, A., Qin, J., Chiu, C.-C., Parmar, N., Zhang, Y., Yu, J., Han, W., Wang, S., Zhang, Z., Wu, Y., & Pang, R. (2020).** Conformer: Convolution-augmented transformer for speech recognition. *Proc. Interspeech 2020* (`arXiv:2005.08100v1`). 本地 PDF：[Conformer Convolution-augmented Transformer for Speech Recognition.pdf](../papers_reference/architecture_papers/Conformer%20Convolution-augmented%20Transformer%20for%20Speech%20Recognition.pdf)（重点核对 Section 2, Fig. 1–4, Eq. (1), p. 1–3；Table 1, p. 3；Ablation Sec. 3.4 & Tables 3–7, p. 3–4）。
2. **Vo, Q. T., Woods, J., Chowdhury, P., & Han, D. K. (2025).** Adaptive control attention network for underwater acoustic localization and domain adaptation. *Proc. 33rd European Signal Processing Conference (EUSIPCO 2025)*, pp. 236–240 (`arXiv:2506.17409`). 本地 PDF：[Adaptive control attention network for underwater acoustic localization and domain adaptation.pdf](../papers_reference/architecture_papers/Adaptive%20control%20attention%20network%20for%20underwater%20acoustic%20localization%20and%20domain%20adaptation.pdf)（重点核对 Section II.A–B, Fig. 1, Eq. (1)–(2), p. 237–238；Section V.B, Eq. (8), p. 239；Table I, p. 238）。
3. **Jang, J., & Meyer, F. (2023).** Navigation in shallow water using passive acoustic ranging. *Proc. 26th International Conference on Information Fusion (FUSION 2023)*, pp. 1–8 (`arXiv:2306.06426v1`). 本地 PDF：[Navigation in shallow water using passive acoustic ranging.pdf](../papers_reference/architecture_papers/Navigation%20in%20shallow%20water%20using%20passive%20acoustic%20ranging.pdf)（重点核对 Section II.A, Eq. (1)–(2), p. 2–3；Section II.B, Fig. 2, Eq. (4), (6)–(9), p. 3–4；Section IV.B, Fig. 6, p. 6–7）。
4. **Rakotonarivo, S. T., & Kuperman, W. A. (2012).** Model-independent range localization of a moving source in shallow water. *J. Acoust. Soc. Am.*, 132(4), 2218–2223.（**未附本地 PDF**，其连续快拍差分理论由 Jang & Meyer (2023) `[6]` Sec. II.A 综述引用）。
5. **Yan, Z., Zhang, X., Luo, Z., Shen, T., Li, X., Tang, J., & Li, Z. (2026).** Fusing line spectrum enhancement, physics-informed features, and data-driven models: Underwater weak acoustic source ranging using deep learning. *J. Acoust. Soc. Am.*, 160(2), 1314–1327. DOI: `10.1121/10.0044566`（**未附本地 PDF**）。
