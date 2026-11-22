# 06. 机制 ② `CIPK`：跨频干涉乘积核（含评估期幂律对比度校准）

> ### 论文写作速查卡（机制 ②）
> - **规范中英术语**：**`CIPK`**（*Cross-Frequency Interference Product Kernel*，**跨频干涉乘积核**，内嵌评估期相干阻尼非线性幂律对比度校准）；隶属总体架构 **`CPK-Net`**（*Complex Prototype-Kernel Network*，复值原型核网络），以 **`CPK-Base`** 为退化锚点。
> - **一句话核心机制**：在主干侧以**相干阻尼非线性幂律校准**穿透层归一化（LayerNorm）的线性仿射不变性以缓解跨 CPA 对比度漂移；在支路侧从**全频分辨率（下采样前）双流复特征**提取 7 组跨频共轭干涉统计，经单层无位置编码轻量化 Macaron Conformer 编码为单位跨频嵌入 $\mathbf{s} \in \mathbb{S}^{47}$，并通过**对数空间正交专家乘积核**与主干方向核解耦耦合。
> - **参数增量与核心实证数值**：
>   - **参数增量**：`CIPK` 支路自身 **`+35,558`** 个可训练参数；启用机制 ③ `GHLD` 时伴随头输入由 64 维扩至 112 维联动增加 **`+3,168`** 参数，整网剥离总差值 **`38,726`**（`SCM`: `168,084 - 129,358`；`RBD`: `167,844 - 129,118`）。
>   - **四重白盒实证闭环（专题 06–09）**：
>     1. **对称 LOO 消融**：`bs=64 @ 100%` 下 `SCM Q1–Q4` 净贡献 **`+10.27 ± 0.49 m`**（全网第一大核心增益引擎，`Q4 +22.87 m`、`Q3 +15.70 m`）；`bs=16` 下收益高度聚焦宽带多快拍场景（`Q4 @ 100% +13.83 m`、`Q4 @ 12.5% +8.80 m`、`Q3 @ 12.5% +6.69 m`）。
>     2. **平衡 `bs=16`（各层 $n=24$）纯跨频核独立读出探针**：单靠纯跨频核读出 $\hat{r}_{\mathrm{cf,nw}}$ 在 `f64 s9 SCM` 上即达 **`59.27 ± 6.90 m`**（`Q4 @ 100%` **`52.93 m`**、`Q3 @ 12.5%` **`54.34 m`**），大幅领先 `f64 s1`（`96.73–101.42 m`）、`f64 s9 RBD`（`114.68 m`）及全窄带 `f22`（`134.65–150.29 m`）；同航段无混杂 `s9 vs s1` 降错 **`-20.54 ~ -51.52 m`**（$\Delta c_{\mathrm{freq}} = +0.1479$）；跨通道变异系数滑动均值 $v_{\mathrm{run}}$ 随抽稀平滑回落，驱动幂律增益 $g_{\mathrm{cal},i}$ 由 `1.16–1.29` 回调至 `1.06–1.14`。
>     3. **逐支持槽乘积核因子分解（5 查询 $\times$ 480 支持槽）**：方向核与跨频乘积项在真值距离邻域同相叠加成陡峭单峰，径向惩罚压低远端旁瓣，逆参与比有效支持度收敛至 **$N_{\mathrm{eff}} = 56.5\text{–}93.0 / 480$**（代表性 Near/Mid/Far 查询为 `72.0–85.1 / 480`）。
>     4. **窄带极稀疏过参数化边界**：在 `Q5 @ 12.5%`（$F=22$、单快拍 `RBD`、$N_{\mathrm{tr}}=81$）下剥离 `CIPK` 反而改善 **`-8.42 ± 5.14 m`**（`bs=64`）与 **`-1.50 ± 6.12 m`**（`bs=16`）。
> - **审稿边界红线（必守）**：
>   1. 严格区分**宽带连续干涉条纹（`Q3/Q4`，64 梅尔频点 + `17×1s` 非相干样本协方差平均）**与**窄带离散单频跨频相干（`Q1/Q2/Q5`，22 离散导频）**的物理差异，**严禁在窄带场景宣称存在连续波导干涉条纹**；
>   2. 严格区分 `SCM` 多快拍非相干协方差平均（`17×1s`）与 `RBD` 相干长窗 FFT（`9s`）在移动声源下的相反物理相位行为，不可将窗长笼统视为普通超参数。

```mermaid
flowchart TD
    Dual["双流复残差干流 (X_dep, X_lag)"] --> Early["全频分辨率 (下采样前) 双流拼接复特征 Z^(1) in C^(16 x M x F)"]
    Dual --> EndPool["干流末端模长全局池化 -> 原始模态幅值 h in R_+^64"]

    Cind["无参三维相干描述符 c_ind = [c_eng, c_spat, c_freq]^T"] --> Eta["相干阻尼因子 eta_i in (0.60, 1.0)"]
    EndPool --> CV["通道变异系数 v_cur,i 与训练滑动均值 v_run (动量 0.05)"]
    CV --> PowerLaw["评估期非线性幂律校准 h_tilde = mu_h * ((h+eps)/(mu_h+eps))^g_cal,i"]
    Eta --> PowerLaw
    PowerLaw --> DirProj["含 LayerNorm(64) 投影头 + L2 归一化 -> z in S^63"]

    Early --> Stats["7 组 112 维跨频共轭干涉统计 [M, O, D, d_r1, d_i1, d_r2, d_i2] in R^(F x 112)"]
    Stats --> SeqProj["线性投影 + LayerNorm -> R^(F x 48)"]
    SeqProj --> Conf["单层无位置编码 Macaron Conformer (d_cf=48, 4头, FFN=64, k=5, GroupNorm(4,48))"]
    Conf --> MixPool["50% 注意力池化 + 50% 均值池化 -> 投影 + L2 归一化 -> s in S^47"]

    Cind --> PsiGate["相干条件门控 psi(c_ind) = sigmoid(w_psi^T c_ind + b_psi) in (0, 1)"]
    DirProj --> ProdKernel["对数空间正交乘积核: gamma_dir <z_i, z_j^sup> - URK + psi_i * gamma_cf <s_i, s_j^sup>"]
    MixPool --> ProdKernel
    PsiGate --> ProdKernel
    Mem["支持集记忆库 M = {(z_j^sup, e_j^sup, s_j^sup, r_tilde_j)}"] --> ProdKernel

    MixPool --> PureCF["独立纯跨频核读出 r_tilde_cf,nw (锚点 SmoothL1 权重 0.04) + 跨频 RnC (权重 0.05)"]
    Mem --> PureCF
    ProdKernel --> AttnOut["Softmax 融合权重 w_ij = K_dir * K_rad * K_cf^psi / Z -> 核插值与残差读出"]
```

---

## 1. 设计动机与水声物理/统计直觉

### 1.1 宽带波导干涉色散与干流下采样信息损失

在浅海水平分层或缓变波导中，多号简正波相干叠加在距离–频率 $(r, \omega)$ 平面上形成具有确定斜率的声强干涉条纹，其局域色散几何由经典的波导不变量 $\beta$ 刻画（Jang & Meyer, 2023, Sec. II.B, Eq. (4), p. 3）：

$$
\frac{f_0}{f_1} = \left(\frac{r_0}{r_1}\right)^{\beta}, \qquad \frac{\mathrm{d}\omega}{\mathrm{d}r} = \beta\frac{\omega}{r}
$$

在固定观测时间窗的频域切片上，相邻频点 $f$ 与 $f + \ell_f$（跨频步长 $\ell_f \in \{1, 2\}$）的复声场传递函数共轭乘积 $G(r, f+\ell_f)\,G^*(r, f) \approx \sum_{m,n} A_m A_n^* \exp\!\bigl(\mathrm{j}[k_m(f+\ell_f) - k_n(f)]r\bigr)$ 的实虚振荡角频率直接受简正波群慢度差与声源绝对距离 $r$ 联合调制。然而，退化基座 `CPK-Base` 的四阶段复残差干流沿频率轴历经三轮步幅为 $2$ 的下采样（总压缩率 $8\times$）并在末端执行全局空频均值池化，将细粒度的跨频相位旋转与高频条纹振荡压缩为无频率维度的 `64` 维平均模态幅值向量 $\mathbf{h}$，导致其在宽带多快拍象限（`Q3/Q4`）上显著落后于参数化频域 Conformer 架构（如 `Q4 @ 100%` 存在超过 `16 m` 的精度缺口）。

> [!IMPORTANT]
> **宽带连续条纹 vs 窄带离散跨频相干的物理区隔**：上述连续干涉条纹几何严格依赖于**密集频格覆盖与平稳协方差估计**——在本研究的 `Q3/Q4` 宽带场景（`64` 个连续梅尔频点 + `17×1s` 非相干样本协方差平均 `SCM`）中，相邻频点构成连续的干涉条纹采样；而在 `Q1/Q2/Q5` 窄带场景（`22` 个离散单频导频，相邻频点间距不均且缺乏连续带内色散轨迹）中，跨频共轭统计捕捉的是**离散单频间的跨频相干关联**而非连续干涉条纹。后续 §3.2 的白盒探针实证亦在数量级上清晰印证了这一物理分野。

### 1.2 跨 CPA 通道对比度漂移与层归一化抵消陷阱

在跨 CPA（接近航段与远离航段互为训练–测试）场景中，受相对运动多普勒频移（Vo et al., 2025, Sec. V.B, Eq. (8), p. 239）、声道时空微扰与航向不对称性影响，测试样本末端池化模态向量 $\mathbf{h}_i \in \mathbb{R}_{>0}^{64}$ 的跨通道变异系数（通道幅值离散度）常相对训练分布发生偏移。直觉上可在评估期引入线性增益或中心仿射对比度拉伸来对齐通道离散度；但如下文命题 1 所证，只要嵌入投影头前端包含标准层归一化（LayerNorm）——而层归一化对维持深层复干流到超球面映射的优化稳定性至关重要——**任何线性标量增益或中心仿射对比度拉伸都会在代数上被层归一化精确抵消**。

### 1.3 从特征空间加法融合失效到对数空间正交专家乘积核

早期将频域 Conformer 特征与原型核主干直接做线性加法融合（$\mathbf{h}_{\mathrm{fused}} = \mathbf{h}_{\mathrm{main}} + \alpha\mathbf{W}\mathbf{h}_{\mathrm{cf}}$）并拆除投影头层归一化的尝试，在宽带正向 `Q3 @ 100%` 上引发了严重的精度崩塌（较 `CPK-Base` 恶化超过 `+56 m`）。其统计根源在于：加法耦合下，一旦跨频支路在跨航段分布漂移下出现方差膨胀，其投影向量会直接旋转主干特征方向，破坏本已收敛的 `CPK-Base` 球面邻域几何。

为此，`CIPK` 确立了四项正交设计原则：（1）以**相干阻尼非线性幂律校准**取代线性缩放，使其在保留层归一化的同时真实调制高阶通道形态；（2）从**全频分辨率（下采样前）双流复特征**提取 `7` 组跨频共轭干涉统计，避免浅层高噪声与深层频域坍缩；（3）构造**单层无位置编码、以组归一化替代批归一化**的轻量化 Macaron Conformer，彻底阻断小批统计漂移与频率坐标索引过拟合；（4）在核注意力对数空间以相干条件门控 $\psi(\mathbf{c}_{\mathrm{ind}})$ 实现**概率专家乘积核（Product of Experts）**，辅以独立跨频锚点与排序对比监督，确保跨频支路与主干方向流形梯度解耦、低相干时平滑安全退化。

---

## 2. 数学形式化与理论性质分析

### 2.1 无参数三维相干描述符与层归一化代数抵消证明

`CIPK` 直接复用由双流前端 Toeplitz 空间滞后流第 `0` 复通道——即未压缩线性空间滞后互谱 $L_{b,l,f}$——提取的无梯度三维物理相干描述符 $\mathbf{c}_{\mathrm{ind},i} = [c_{\mathrm{eng},i},\, c_{\mathrm{spat},i},\, c_{\mathrm{freq},i}]^\top \in \mathbb{R}^3$（标准三式定义、数值保护常数及 $M=1$ / $F=1$ 退化边界详见 [分册 01 §2.5](01-base-dual-stream-stem.md)）。其中，有界宽带对数总功率 $c_{\mathrm{eng},i} \in (-1, 1)$、跨阵元空间滞后相对相干度 $c_{\mathrm{spat},i} \in [0, 1]$ 与相邻频点共轭相位相干度 $c_{\mathrm{freq},i} \in [0, 1]$ 全程阻断梯度回传，在 `CIPK` 中分别作为评估期对比度校准阻尼因子 $\eta_i$（§2.2）与跨频专家乘积核门控 $\psi(\mathbf{c}_{\mathrm{ind},i})$（§2.5）的统一物理观测先验输入。

---

**命题 1（线性缩放与中心仿射对比度拉伸被层归一化 `LayerNorm` 代数抵消）**
设干流末端池化模态幅值向量为 $\mathbf{h} \in \mathbb{R}_{>0}^{D}$（默认 $D = 4C = 64$），其跨通道均值与总体标准差分别为 $\mu_h = \frac{1}{D}\sum_{d=1}^D h_d$ 与 $\sigma_h = \sqrt{\frac{1}{D}\sum_{d=1}^D (h_d - \mu_h)^2}$。设嵌入投影头首层为标准层归一化：

$$
\operatorname{LN}(\mathbf{x})_d = \gamma_d\frac{x_d - \mu(\mathbf{x})}{\sqrt{\sigma(\mathbf{x})^2 + \varepsilon_{\mathrm{LN}}}} + \beta_d, \qquad \varepsilon_{\mathrm{LN}} = 10^{-5}
$$

1. **情形 A（正标量线性增益 $\mathbf{h}' = \alpha\mathbf{h},\ \alpha > 0$，如自适应增益控制 AGC）**：直接有 $\mu(\mathbf{h}') = \alpha\mu_h$、$\sigma(\mathbf{h}') = \alpha\sigma_h$，代入标准化分子分母得：

   $$
   \frac{h'_d - \mu(\mathbf{h}')}{\sqrt{\sigma(\mathbf{h}')^2 + \varepsilon_{\mathrm{LN}}}} = \frac{\alpha(h_d - \mu_h)}{\sqrt{\alpha^2\sigma_h^2 + \varepsilon_{\mathrm{LN}}}} = \frac{h_d - \mu_h}{\sqrt{\sigma_h^2 + \varepsilon_{\mathrm{LN}}/\alpha^2}} \xrightarrow{\sigma_h^2 \gg \varepsilon_{\mathrm{LN}}} \frac{h_d - \mu_h}{\sigma_h}
   $$

   除微不足道的数值稳定项 $\varepsilon_{\mathrm{LN}}$ 外，线性增益 $\alpha$ 被严格消去。
2. **情形 B（均值保持中心仿射对比度拉伸 $h'_d = \mu_h + g(h_d - \mu_h),\ g > 0$）**：在未触发截断的内部域上，线性运算满足：

   $$
   \mu(\mathbf{h}') = \frac{1}{D}\sum_{d=1}^D\bigl[\mu_h + g(h_d - \mu_h)\bigr] = \mu_h, \qquad \sigma(\mathbf{h}') = \sqrt{\frac{1}{D}\sum_{d=1}^D g^2(h_d - \mu_h)^2} = g\sigma_h
   $$

   代入层归一化（$\sigma_h^2 \gg \varepsilon_{\mathrm{LN}}$）立得：

   $$
   \frac{h'_d - \mu(\mathbf{h}')}{\sigma(\mathbf{h}')} = \frac{g(h_d - \mu_h)}{g\sigma_h} \equiv \frac{h_d - \mu_h}{\sigma_h}
   $$

   故任何线性对比度拉伸因子 $g$ 都在嵌入投影头入口被精确抵消为 $1$，无法对单位超球面嵌入 $\mathbf{z} \in \mathbb{S}^{63}$ 产生实质调节。 $\blacksquare$

---

### 2.2 评估期相干阻尼非线性幂律校准与非抵消性证明

为在不拆除投影头 `LayerNorm(64)`（从而保持与退化基座 `CPK-Base` 的结构同构与优化稳定性）的前提下实现跨 CPA 对比度对齐，`CIPK` 在训练期跟踪模态变异系数分布、在评估期执行相干阻尼非线性幂律校准：

1. **训练期变异系数滑动跟踪**：对每个查询样本计算跨通道变异系数 $v_{\mathrm{cur},i} = \sigma_{h,i} / (\mu_{h,i} + 10^{-5})$，其中 $\sigma_{h,i} = \sqrt{\frac{1}{64}\sum_{d=1}^{64}(h_{i,d} - \mu_{h,i})^2 + 10^{-12}}$。训练期严格保持 $\tilde{\mathbf{h}}_i \equiv \mathbf{h}_i$（不向主干引入非平稳评估算子梯度），且仅在增广查询通路上以动量 `0.05` 更新标量滑动参考均值 $v_{\mathrm{run}}$（初值 `0.60`；无增广干净通路严禁写入）：

   $$
   v_{\mathrm{run}} \leftarrow (1 - 0.05)\,v_{\mathrm{run}} + 0.05\,\left(\frac{1}{B}\sum_{i=1}^B v_{\mathrm{cur},i}\right)
   $$

2. **评估期相干阻尼幂律变换**：当模型处于评估态且已完成训练期跟踪后，首先基于三维物理相干描述符计算固定权重的相干阻尼系数 $\eta_i \in (0.60, 1.0)$：

   $$
   \eta_i = 1 - 0.40\,\sigma\!\left([0.5,\; 2.5,\; 3.0]\,\mathbf{c}_{\mathrm{ind},i} - 2.2\right)
   $$

   物理含义清晰：当样本能量与时空频相干度均高（高信噪比、条纹清晰）时，$\eta_i \to 0.60$ 温和阻尼校准幅度以保护原始动态范围；当多径/噪声干扰导致相干度下降时，$\eta_i \to 1.0$ 充分激活校准。随后计算有界幂律指数 $g_{\mathrm{cal},i}$ 与校准模态幅值向量 $\tilde{\mathbf{h}}_i \in \mathbb{R}_{>0}^{64}$：

   $$
   \rho_i = \operatorname{clip}\!\left(\frac{\max(v_{\mathrm{run}}, 10^{-5})}{v_{\mathrm{cur},i} + 10^{-5}},\; 0.25,\; 4.0\right), \qquad g_{\mathrm{cal},i} = \operatorname{clip}\!\left(\rho_i^{\,0.65\,\eta_i},\; 0.80,\; 1.45\right)
   $$

   $$
   \tilde{h}_{i,d} = \mu_{h,i}\left(\frac{h_{i,d} + 10^{-6}}{\mu_{h,i} + 10^{-6}}\right)^{g_{\mathrm{cal},i}}, \qquad d = 1, \dots, 64
   $$

---

**命题 2（非线性幂律校准穿透 `LayerNorm` 的二阶高阶矩机理证明）**
记无量纲相对均值比 $u_d = (h_{i,d} + 10^{-6}) / (\mu_{h,i} + 10^{-6}) > 0$，令通道相对偏差 $\xi_d = u_d - 1$。在 $u_d = 1$（即 $\xi_d = 0$）邻域对幂函数 $(1 + \xi_d)^{g_{\mathrm{cal},i}}$ 做二阶泰勒展开：

$$
\tilde{h}_{i,d} = \mu_{h,i}\,(1 + \xi_d)^{g_{\mathrm{cal},i}} = \mu_{h,i}\left[1 + g_{\mathrm{cal},i}\,\xi_d + \frac{g_{\mathrm{cal},i}(g_{\mathrm{cal},i} - 1)}{2}\,\xi_d^2 + O(\xi_d^3)\right]
$$

当 $g_{\mathrm{cal},i} \neq 1$ 时，其对通道分布产生两层独立作用：
1. **一阶线性项** $g_{\mathrm{cal},i}\mu_{h,i}\xi_d \approx g_{\mathrm{cal},i}(h_{i,d} - \mu_{h,i})$ 决定对比度调节方向（测试对比度偏低 $v_{\mathrm{cur},i} < v_{\mathrm{run}} \implies g_{\mathrm{cal},i} > 1$；测试对比度偏高 $v_{\mathrm{cur},i} > v_{\mathrm{run}} \implies g_{\mathrm{cal},i} < 1$）；
2. **二阶及高阶非对称项** $\frac{g_{\mathrm{cal},i}(g_{\mathrm{cal},i} - 1)}{2}\mu_{h,i}\xi_d^2$ 实质改变了向量分量分布的**三阶偏度（Skewness）与强/弱模态峰谷比**：当 $g_{\mathrm{cal},i} > 1$ 时，严格凸映射 $u_d \mapsto u_d^{g_{\mathrm{cal},i}}$ 对强主导简正波通道施加超线性放大、对弱噪声基底通道压低；当 $g_{\mathrm{cal},i} < 1$ 时，严格凹映射压缩异常尖峰通道、抬升次主导模态相对占比。

因层归一化 $\operatorname{LN}(\cdot)$ 属于仿射标准化算子，仅对向量的**一阶矩（均值）与二阶矩（方差）**做线性变换，在代数上无法逆转 $u_d \mapsto u_d^{g_{\mathrm{cal},i}}$ 引入的三阶及以上形状畸变；因此校准后的归一化输出 $\operatorname{LN}(\tilde{\mathbf{h}}_i)$ 及最终球面嵌入 $\mathbf{z}_i \in \mathbb{S}^{63}$ 对 $g_{\mathrm{cal},i} \neq 1$ 严格保持非平凡敏感性。此外，因 $\mathbf{h}_i \in \mathbb{R}_{>0}^{64}$，幂律变换天然保正且光滑可微，无需额外非负截断。 $\blacksquare$

---

### 2.3 全频分辨率（下采样前）7 组跨频共轭干涉统计

在双流复残差干流的**首阶段（步幅 `(1, 1)`，执行任何频域/空域下采样之前）**，将深度流与滞后流的首块复特征沿实虚通道拼接，得到全频分辨率复特征张量：

$$
\mathbf{Z}^{(1)} = \mathbf{S}_r + \mathrm{j}\,\mathbf{S}_i \in \mathbb{C}^{C_s \times M \times F}
$$

其中默认基础宽度 $C = 16$ 时 $C_s = 16$（含 `8` 个深度流复通道与 `8` 个滞后流复通道），空间维保持完整阵元数 $M = 21$，频率维保留 **100% 原始频率分辨率 $F \in \{22, 64\}$**。相比直接读取未经复卷积去噪的浅层原始滞后输入（仅 2 复通道），$\mathbf{Z}^{(1)}$ 已融合并行 `3×3` 与 `1×5` 复卷积滤波与保相激活，同时完全避开了后续三轮频率下采样对跨频干涉细节的抹除。

对 $\mathbf{Z}^{(1)}$ 在每个频点 $f \in \{0,\dots,F-1\}$ 构造 **7 组共 $7 C_s = 112$ 维**纯实值跨频干涉统计量：

1. **通道–阵元联合标准化对数幅值**：首先计算逐元素对数幅值 $L_{k,m,f} = \frac{1}{2}\ln(S_{r,k,m,f}^2 + S_{i,k,m,f}^2 + 10^{-6})$，并在每个样本 $b$、每个频点切片 $f$ 上沿（通道，空间）两维 $(k, m)$ 联合标准化——减均值后除以沿（通道，空间）两维的正则化总体标准差 $\sqrt{\sigma_{ce}^2(b,f) + 10^{-6}}$（稳定项 $10^{-6}$ 位于根号内方差项上），得 $\widetilde{L}_{k,m,f}$。此步消除单频总增益与绝对幅值尺度，聚焦跨通道与跨深度的相对模态干涉分布。
2. **组 1 — 空间平均对数幅值谱 $M_{k,f}$**：
   $$
   M_{k,f} = \frac{1}{M}\sum_{m=0}^{M-1}\widetilde{L}_{k,m,f}
   $$
   刻画各复滤波通道随频率变化的平均模态强度包络。
3. **组 2 — 7 点去趋势高频振荡谱 $O_{k,f}$**：当 $F \ge 7$ 时，沿频率轴双侧复制填充 3 格并施以窗宽 7 的滑动均值低通滤波，取高频残差（$F < 7$ 时退化为全频段去均值）：
   $$
   O_{k,f} = \begin{cases} M_{k,f} - \dfrac{1}{7}\sum_{u=-3}^{3} M_{k,\operatorname{clip}(f+u, 0, F-1)}, & F \ge 7 \\[6pt] M_{k,f} - \dfrac{1}{F}\sum_{u=0}^{F-1} M_{k,u}, & F < 7 \end{cases}
   $$
   剥离缓变谱斜率，凸显频域周期性干涉起伏。
4. **组 3 — 频域中心化空间模态离散度 $D_{k,f}$**：
   $$
   D_{k,f}^{\mathrm{raw}} = \sqrt{\frac{1}{M}\sum_{m=0}^{M-1}\left(\widetilde{L}_{k,m,f} - M_{k,f}\right)^2 + 10^{-8}}, \qquad D_{k,f} = D_{k,f}^{\mathrm{raw}} - \frac{1}{F}\sum_{u=0}^{F-1} D_{k,u}^{\mathrm{raw}}
   $$
   度量每个频点上垂直线列阵深度剖面的简正波驻波节/腹起伏强度。
5. **组 4–7 — 双频移步长 $\ell_f \in \{1, 2\}$ 的空间归一化跨频共轭互谱实/虚部 $d_{r,1}, d_{i,1}, d_{r,2}, d_{i,2}$**：
   记逐频点沿空间维总功率 $P_{k,f} = \sum_{m=0}^{M-1}(S_{r,k,m,f}^2 + S_{i,k,m,f}^2)$。当 $F > \ell_f$ 时，对所有 $f \in \{0,\dots,F-\ell_f-1\}$ 计算复通道内跨阵元共轭互谱 $\sum_{m=0}^{M-1} Z^{(1)}_{k,m,f+\ell_f}\,(Z^{(1)}_{k,m,f})^*$ 的归一化实部与虚部：
   $$
   \tilde{d}_{r,\ell_f}(k, f) = \frac{\sum_{m=0}^{M-1}\bigl(S_{r,k,m,f+\ell_f} S_{r,k,m,f} + S_{i,k,m,f+\ell_f} S_{i,k,m,f}\bigr)}{\sqrt{P_{k,f+\ell_f} P_{k,f} + 10^{-8}}}
   $$
   $$
   \tilde{d}_{i,\ell_f}(k, f) = \frac{\sum_{m=0}^{M-1}\bigl(S_{i,k,m,f+\ell_f} S_{r,k,m,f} - S_{r,k,m,f+\ell_f} S_{i,k,m,f}\bigr)}{\sqrt{P_{k,f+\ell_f} P_{k,f} + 10^{-8}}}
   $$
   在频率右端复制填充 $\ell_f$ 格补齐长度 $F$（记 $\hat{d}_{r,\ell_f}, \hat{d}_{i,\ell_f}$）后执行频域去均值，并对虚部取去均值后的绝对值以保持频移超前/滞后符号对称性并抑制全局零频相位漂移：
   $$
   d_{r,\ell_f}(k, f) = \hat{d}_{r,\ell_f}(k, f) - \frac{1}{F}\sum_{u=0}^{F-1}\hat{d}_{r,\ell_f}(k, u), \qquad d_{i,\ell_f}(k, f) = \left|\hat{d}_{i,\ell_f}(k, f) - \frac{1}{F}\sum_{u=0}^{F-1}\hat{d}_{i,\ell_f}(k, u)\right|
   $$
   （若极端退化网格满足 $F \le \ell_f$，对应分量安全置零）。将 7 组特征沿通道拼接并转置，得到频率序列输入 $\mathbf{U} = [M, O, D, d_{r,1}, d_{i,1}, d_{r,2}, d_{i,2}]^\top \in \mathbb{R}^{F \times 112}$。

### 2.4 单层无位置编码轻量化 Macaron Conformer 与混合池化

为在严控小样本参数容量的前提下同时捕获**局域相邻频带色散斜率**与**全局跨频带条纹周期相关性**，序列 $\mathbf{U} \in \mathbb{R}^{F \times 112}$ 经无偏置线性投影与层归一化映射至模型宽度 $d_{\mathrm{cf}} = 48$（一般形式 $d_{\mathrm{cf}} = \max(4, 4\lceil 3C/4 \rceil)$），随后通过 **1 层轻量化 Macaron Conformer**：

$$
\begin{aligned}
\mathbf{H}_1 &= \mathbf{H}_0 + \tfrac{1}{2}\,\operatorname{FFN}_1(\operatorname{LN}(\mathbf{H}_0)), \\
\mathbf{H}_2 &= \mathbf{H}_1 + \operatorname{MHSA}_{\text{no-PE}}(\operatorname{LN}(\mathbf{H}_1)), \\
\mathbf{H}_3 &= \mathbf{H}_2 + \operatorname{ConvMod}_{\mathrm{GN}}(\operatorname{LN}(\mathbf{H}_2)), \\
\mathbf{H}_4 &= \operatorname{LN}\!\left(\mathbf{H}_3 + \tfrac{1}{2}\,\operatorname{FFN}_2(\operatorname{LN}(\mathbf{H}_3))\right)
\end{aligned}
$$

针对水声小样本测距的四项关键适配如下：
1. **移除位置编码（MHSA 无偏置、4 头、每头 12 维）**：频轴局域顺序已由深度可分离一维卷积隐式编码，移除绝对/相对序列位置嵌入可避免在移动声源多普勒频偏或不同频格配置下对绝对频点索引过拟合；
2. **窄扩展半步 Macaron 前馈（隐层 `64`，扩展比 $4/3$，全无偏置，`SiLU` 激活）**：大幅压缩标准 Conformer $4\times$ 扩展的参数冗余，保持双半步残差平滑优化特性；
3. **组归一化替代批归一化的局域卷积模块**：采用“逐点一维卷积（$48 \to 48$）$\to$ 深度可分离一维卷积（核宽 $k=5$，双侧零填充 $2$）$\to$ 组归一化 `GroupNorm(4, 48)` $\to$ `SiLU` 激活 $\to$ 逐点一维卷积（$48 \to 48$）”（核宽 $k=5$ 聚焦局域 5 频点的条纹导数，去掉 $2\times$ GLU 门控），并**以逐样本 4 组组归一化彻底替代一维批归一化**，杜绝小批与尾批统计漂移侵入跨频支路；
4. **注意力–均值 50%/50% 混合池化与单位球面投影**：通过单隐层（16 维 `tanh`）注意力权重 $\boldsymbol{\alpha} \in \Delta^{F-1}$ 构造 $\mathbf{h}_{\mathrm{cf}} = \frac{1}{2}\bigl(\sum_{f=1}^F \alpha_f \mathbf{H}_{4,f} + \frac{1}{F}\sum_{f=1}^F \mathbf{H}_{4,f}\bigr)$，经线性投影与 $\ell_2$ 归一化输出单位跨频干涉嵌入 $\mathbf{s}_i \in \mathbb{S}^{47}$。

**参数量精确核算（默认 $C = 16$）**：序列投影 `5,472` + 半步 $\operatorname{FFN}_1$ `6,240` + 4 头自注意力 `9,312` + 深度可分离卷积模块 `5,040` + 半步 $\operatorname{FFN}_2$ 与末端层归一化 `6,336` + 注意力池化 `801` + 球面投影 `2,352` + 相干门控与对数核尺度 `4 + 1 = 5` = **`35,558`** 个可训练参数；当与机制 ③ `GHLD` 协同启用时，伴随分布读出头输入拼接 $[\tilde{\mathbf{h}}_i, \mathbf{s}_i] \in \mathbb{R}^{112}$（相对 64 维扩维 48 维），使 `GHLD` 首层层归一化与全连接联动多出 $96 + 3,072 = \mathbf{3,168}$ 参数，故完整网络剥离 `CIPK` 的总参数差值精确为 $35,558 + 3,168 = \mathbf{38,726}$。

### 2.5 对数空间正交乘积核推导与独立双锚点监督

设主干方向核逆温度 $\gamma_{\mathrm{dir}} \in [2, 50]$（初值 `12.0`）、跨频干涉核逆温度 $\gamma_{\mathrm{cf}} \in [2, 40]$（初值 `10.0`），并由三维无梯度相干描述符构造相干条件门控：

$$
\psi(\mathbf{c}_{\mathrm{ind},i}) = \sigma\!\left(\mathbf{w}_{\psi}^\top \mathbf{c}_{\mathrm{ind},i} + b_{\psi}\right) \in (0, 1)
$$

初始化 $\mathbf{w}_{\psi} = \mathbf{0}$、$b_{\psi} = -0.5$（初值 $\psi_0 = \sigma(-0.5) \approx 0.3775$）。在评估态全量有效支持集 $j \in \{1,\dots,N_{\mathrm{tr}}\}$ 上（训练态则作用于 [分册 04 §2.2](04-base-prototype-memory-rnc.md) 定义的混合支持集 $S_{\mathrm{batch}} \Vert S_{\mathrm{mem}}$，并施加留一法自匹配屏蔽），查询 $i$ 与支持原型 $j$ 的融合对数核得分为：

$$
\ell_{ij} = \gamma_{\mathrm{dir}}\langle\mathbf{z}_i, \mathbf{z}_j^{\mathrm{sup}}\rangle - \mathbf{1}_{\mathrm{URK}}\,\gamma_{\mathrm{rad}}(\mathbf{c}_{\mathrm{ind},i})\,\min\!\left((e_i - e_j^{\mathrm{sup}})^2,\; 4.0\right) + \mathbf{1}_{\mathrm{CIPK}}\,\psi(\mathbf{c}_{\mathrm{ind},i})\,\gamma_{\mathrm{cf}}\langle\mathbf{s}_i, \mathbf{s}_j^{\mathrm{sup}}\rangle
$$

定义三个位于正交表征流形上的非归一化指数核因子：

$$
K_{\mathrm{dir}}(i,j) = \exp\!\left(\gamma_{\mathrm{dir}}\langle\mathbf{z}_i, \mathbf{z}_j^{\mathrm{sup}}\rangle\right), \quad K_{\mathrm{rad}}(i,j) = \exp\!\left(-\gamma_{\mathrm{rad}}(\mathbf{c}_{\mathrm{ind},i})\min((e_i - e_j^{\mathrm{sup}})^2, 4)\right), \quad K_{\mathrm{cf}}(i,j) = \exp\!\left(\gamma_{\mathrm{cf}}\langle\mathbf{s}_i, \mathbf{s}_j^{\mathrm{sup}}\rangle\right)
$$

经留一法自匹配屏蔽（评估态作用于全量有效支持集 $\{1,\dots,N_{\mathrm{tr}}\}$ 且 $\mathcal{I}_i = \emptyset$；训练态作用于 [分册 04 §2.2](04-base-prototype-memory-rnc.md) 定义的混合支持集 $S_{\mathrm{batch}} \Vert S_{\mathrm{mem}}$ 并屏蔽自身匹配槽位 $\mathcal{I}_i$）与 softmax 归一化，最终核注意力权重严格等价于**加权专家乘积核（Product of Experts Kernel）**：

$$
w_{ij} = \frac{\exp(\ell_{ij})}{\sum_{m \notin \mathcal{I}_i}\exp(\ell_{im})} = \frac{K_{\mathrm{dir}}(i,j)\,K_{\mathrm{rad}}(i,j)^{\mathbf{1}_{\mathrm{URK}}}\,K_{\mathrm{cf}}(i,j)^{\mathbf{1}_{\mathrm{CIPK}}\,\psi(\mathbf{c}_{\mathrm{ind},i})}}{\sum_{m \notin \mathcal{I}_i} K_{\mathrm{dir}}(i,m)\,K_{\mathrm{rad}}(i,m)^{\mathbf{1}_{\mathrm{URK}}}\,K_{\mathrm{cf}}(i,m)^{\mathbf{1}_{\mathrm{CIPK}}\,\psi(\mathbf{c}_{\mathrm{ind},i})}}
$$

**乘积核的三大理论优势**：
1. **逻辑软交集而非方向覆盖**：唯有同时在主干模态球面 $\mathbb{S}^{63}$、径向幅值轴 $[-4, 4]$ 与跨频干涉球面 $\mathbb{S}^{47}$ 上一致的支持原型才能获得高峰权重，从而利用跨频色散周期消去主干方向核的简正波多解旁瓣，同时彻底避免加法融合旋转主干方向向量；
2. **低相干安全退化**：当输入缺乏清晰跨频干涉时，门控可自适应压缩 $\psi(\mathbf{c}_{\mathrm{ind},i}) \to 0$，使 $K_{\mathrm{cf}}^{\psi} \to 1$，融合核无损退化为纯主干–径向核；
3. **独立跨频锚点与保序监督（防止支路寄生）**：为确保 $\mathbf{s}_i$ 自身具备独立测距分辨力而非寄生在主干梯度上，`CIPK` 单独计算纯跨频核 Nadaraya–Watson 读出：

   $$
   \hat{\tilde{r}}_{\mathrm{cf,nw},i} = \sum_{j \notin \mathcal{I}_i} \frac{\exp(\gamma_{\mathrm{cf}}\langle\mathbf{s}_i, \mathbf{s}_j^{\mathrm{sup}}\rangle)}{\sum_{m \notin \mathcal{I}_i}\exp(\gamma_{\mathrm{cf}}\langle\mathbf{s}_i, \mathbf{s}_m^{\mathrm{sup}}\rangle)}\,\tilde{r}_j, \qquad \hat{r}_{\mathrm{cf,nw},i} = \sigma_r\,\hat{\tilde{r}}_{\mathrm{cf,nw},i} + \mu_r
   $$

   并在总训练目标中叠加物理千米空间 SmoothL1 锚点损失（拐点阈值 $\beta_{\mathrm{hub}} = 0.5\text{ km}$，权重 **`0.04`**）与跨频球面 $\mathbb{S}^{47}$ 批内无尺度连续排序对比损失（RnC，温度 $\tau = 0.20$，权重 **`0.05`**）。

---

## 3. 白盒机理验证与适用边界（专题 06–09 全闭环）

### 3.1 第一重实证：跨批量对称 LOO 消融（专题 06 & 专题 08）

下表汇总 `CPK-Net` 在 `bs=64` 与 `bs=16` 下剥离 `CIPK` 的对称消融结果（$\Delta_{\mathrm{LOO}} = \mathrm{MAE}(\text{w/o CIPK}) - \mathrm{MAE}(\text{Full})$，正值代表 `CIPK` 的净降错贡献）：

| 评测范围 / 象限 | 密度 | `CPK-Net` (`bs=64`) | `w/o CIPK` (`bs=64`) | $\Delta_{\mathrm{LOO}}$ (`bs=64`) | `CPK-Net` (`bs=16`) | `w/o CIPK` (`bs=16`) | $\Delta_{\mathrm{LOO}}$ (`bs=16`) | 物理工况解读 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| **`SCM Q1–Q4`** | `100%` | `82.76 ± 1.88` | `93.03 ± 1.73` | **`+10.27 ± 0.49`** | `80.17 ± 0.66` | `82.47 ± 4.65` | `+2.30 ± 4.47` | `bs=64` 全网第一大核心增益引擎 |
| **`All Q1–Q5`** | `100%` | `85.99 ± 2.17` | `94.76 ± 1.53` | **`+8.76 ± 0.91`** | `83.22 ± 1.12` | `84.75 ± 3.74` | `+1.53 ± 2.79` | 跨 5 象限正向收益 |
| **`Q4`**（宽带反向 SCM） | `100%` | `54.87 ± 6.95` | `77.73 ± 2.15` | **`+22.87 ± 8.73`** | `53.10 ± 3.51` | `66.92 ± 13.17` | **`+13.83 ± 13.27`** | **双批量最大单象限净降错** |
| **`Q3`**（宽带正向 SCM） | `100%` | `73.04 ± 2.95` | `88.74 ± 1.30` | **`+15.70 ± 4.00`** | `70.17 ± 1.49` | `70.59 ± 3.55` | `+0.42 ± 3.80` | 根除早期加法融合 `Q3` 崩塌 |
| `Q1`（窄带正向 SCM） | `100%` | `91.81 ± 2.61` | `97.06 ± 0.78` | `+5.26 ± 2.53` | `90.51 ± 3.97` | `89.09 ± 3.81` | `-1.42 ± 0.33` | 窄带高步数下趋于中性 |
| `Q2`（窄带反向 SCM） | `100%` | `111.33 ± 3.36` | `108.59 ± 6.46` | `-2.74 ± 3.39` | `106.91 ± 2.68` | `103.29 ± 5.12` | `-3.62 ± 5.97` | 窄带无连续条纹，呈轻度冗余 |
| **`SCM Q1–Q4`** | `12.5%` | `93.05 ± 6.40` | `97.07 ± 7.73` | **`+4.02 ± 2.06`** | `92.05 ± 2.88` | `93.42 ± 5.55` | `+1.37 ± 2.95` | 极稀疏区仍保持正向净收益 |
| **`Q3`**（宽带正向 SCM） | `12.5%` | `80.91 ± 3.31` | `91.25 ± 9.43` | **`+10.34 ± 7.78`** | `79.38 ± 2.65` | `86.06 ± 2.84` | **`+6.69 ± 4.50`** | 宽带稀疏区双批量强增益 |
| **`Q4`**（宽带反向 SCM） | `12.5%` | `78.89 ± 18.27` | `86.32 ± 18.12` | **`+7.43 ± 0.16`** | `73.51 ± 6.47` | `82.31 ± 10.17` | **`+8.80 ± 3.71`** | 宽带稀疏区双批量强增益 |
| **`Q5`**（窄带正向 RBD） | `12.5%` | `114.00 ± 8.03` | `105.57 ± 6.83` | **`-8.42 ± 5.14`** | `111.73 ± 7.58` | `110.23 ± 4.55` | **`-1.50 ± 6.12`** | **窄带极稀疏过参数化边界** |

消融模式高度聚焦物理本质：`CIPK` 在宽带连续条纹象限（`Q3`、`Q4`）上无论密集（`100%`）还是极稀疏（`12.5%`）、无论 `bs=64` 还是 `bs=16` 均贡献显著正向降错（`+6.69` 至 `+22.87 m`）；而在离散 22 频点窄带象限（`Q1/Q2/Q5`）上则随批大小收敛趋于中性至轻微过拟合。

### 3.2 第二重实证：全物理矩阵纯跨频核独立读出、幂律增益回调与无混杂 `s9 vs s1` 检验（专题 07 & 专题 08）

为排除批大小混杂并彻底解耦“宽带扩展（`f22 -> f64`）”与“窗长/多快拍平均（`s1 -> s9`）”的物理作用，在专题 07–08 完整平衡的 `4×2×4×2` 物理矩阵（全部 8 个物理层级均严格锁定 `bs=16`、`Full CPK-Net`、各层 `2 方向 × 4 密度 × 3 种子 = 24` 轮）上提取 `CIPK` 内部白盒探针：

| 物理层级 / 典型子条件（`bs=16`, 完整 `CPK-Net`） | 轮数 $n$ | 整网 MAE (m) | 纯跨频核读出 $\|\hat{r}_{\mathrm{cf,nw}} - r\|$ (m) | 融合核读出 $\|\hat{r}_{\mathrm{nw}} - r\|$ (m) | 内部白盒统计（$\psi$ / $v_{\mathrm{cur},i}$ / $v_{\mathrm{run}}$ / $\eta_i$ / $g_{\mathrm{cal},i}$ / $c_{\mathrm{freq}}$ / $c_{\mathrm{spat}}$） |
| :--- | :---: | :---: | :---: | :---: | :--- |
| **`f64 s9 SCM`（宽带 `17×1s` 非相干平均）** | `24` | **`68.14 ± 9.57`** | **`59.27 ± 6.90`** | `69.69 ± 9.32` | $\psi=0.3856$, $v_{\mathrm{cur}}=0.1931$, $v_{\mathrm{run}}=0.2543$, $\eta=0.8135$, **$g_{\mathrm{cal}}=1.1581$**, **$c_{\mathrm{freq}}=0.5382$**, $c_{\mathrm{spat}}=0.2673$ |
| `f64 s1 SCM`（宽带 `1s` 单快拍） | `24` | `103.56 ± 22.48` | `96.73 ± 13.56` | `104.30 ± 22.11` | $\psi=0.3851$, $v_{\mathrm{cur}}=0.1888$, $v_{\mathrm{run}}=0.2093$, $\eta=0.8054$, $g_{\mathrm{cal}}=1.0789$, $c_{\mathrm{freq}}=0.3902$, $c_{\mathrm{spat}}=0.4415$ |
| `f64 s1 RBD`（宽带 `1s` 波束域） | `24` | `102.82 ± 24.60` | `101.42 ± 15.59` | `104.04 ± 24.23` | $\psi=0.3850$, $v_{\mathrm{cur}}=0.1805$, $v_{\mathrm{run}}=0.2025$, $\eta=0.8054$, $g_{\mathrm{cal}}=1.0867$, $c_{\mathrm{freq}}=0.3902$, $c_{\mathrm{spat}}=0.4415$ |
| `f64 s9 RBD`（宽带 `9s` 相干长窗 FFT） | `24` | `138.02 ± 35.27` | `114.68 ± 21.67` | `140.61 ± 35.08` | $\psi=0.3845$, $v_{\mathrm{cur}}=0.1686$, $v_{\mathrm{run}}=0.1882$, $\eta=0.8053$, $g_{\mathrm{cal}}=1.0920$, $c_{\mathrm{freq}}=0.3930$, $c_{\mathrm{spat}}=0.4389$ |
| `f22 s1 SCM`（窄带 `1s` 单快拍） | `24` | `101.61 ± 10.61` | `134.65 ± 13.10` | `101.83 ± 10.15` | $\psi=0.3837$, $v_{\mathrm{cur}}=0.2569$, $v_{\mathrm{run}}=0.3290$, $\eta=0.8161$, $g_{\mathrm{cal}}=1.1395$, $c_{\mathrm{freq}}=0.3236$, $c_{\mathrm{spat}}=0.4743$ |
| `f22 s9 SCM`（窄带 `17×1s` 非相干平均） | `24` | `105.63 ± 6.01` | `135.40 ± 12.61` | `106.55 ± 5.14` | $\psi=0.3887$, $v_{\mathrm{cur}}=0.2600$, $v_{\mathrm{run}}=0.3643$, $\eta=0.8250$, $g_{\mathrm{cal}}=1.1877$, $c_{\mathrm{freq}}=0.3324$, $c_{\mathrm{spat}}=0.4354$ |
| `f22 s1 RBD`（窄带 `1s` 波束域） | `24` | `113.34 ± 14.95` | `140.05 ± 20.79` | `113.91 ± 13.61` | $\psi=0.3853$, $v_{\mathrm{cur}}=0.2430$, $v_{\mathrm{run}}=0.3138$, $\eta=0.8161$, $g_{\mathrm{cal}}=1.1452$, $c_{\mathrm{freq}}=0.3236$, $c_{\mathrm{spat}}=0.4743$ |
| `f22 s9 RBD`（窄带 `9s` 相干长窗 FFT） | `24` | `131.75 ± 12.04` | `150.29 ± 12.32` | `130.65 ± 10.60` | $\psi=0.3822$, $v_{\mathrm{cur}}=0.2276$, $v_{\mathrm{run}}=0.2742$, $\eta=0.8081$, $g_{\mathrm{cal}}=1.1089$, $c_{\mathrm{freq}}=0.3649$, $c_{\mathrm{spat}}=0.4580$ |
| ↳ `Q4 @ 100%`（`f64 s9 after SCM`） | `3` | `53.10 ± 3.51` | **`52.93 ± 0.91`** | `57.82 ± 8.04` | $v_{\mathrm{run}}=0.3462$, $g_{\mathrm{cal}}=1.2896$（纯跨频核即具 `~53 m` 独立解析力） |
| ↳ `Q3 @ 12.5%`（`f64 s9 before SCM`） | `3` | `79.38 ± 2.65` | **`54.34 ± 9.60`** | `79.20 ± 1.95` | $v_{\mathrm{run}}=0.1743$, $g_{\mathrm{cal}}=1.0783$（极稀疏下纯跨频核仍稳守 `54.34 m`） |

该白盒探针从三个维度确立了不可辩驳的物理证据：
1. **宽带连续条纹的独有涌现效应**：唯有在 `f64 s9 SCM`（宽带 64 频格叠加 `17×1s` 非相干协方差统计平均）条件下，单靠纯跨频核独立读出 $\hat{r}_{\mathrm{cf,nw}}$ 即录得 **`59.27 ± 6.90 m`**（其中 `Q4 @ 100%` 达 `52.93 ± 0.91 m`、`Q3 @ 12.5%` 在仅 `71` 窗下仍保持 `54.34 ± 9.60 m`），同时五因子方差分析证实宽带 `f64` 将系统边界偏置能量占比 $\mathrm{Bias}^2/\mathrm{RMSE}^2$ 由窄带的 `57.70%` 骤降至 `10.68%`（占总方差 `74.79%`，$\eta_p^2 = 0.962$）。一旦缺少多快拍平均（`f64 s1`: `96.73–101.42 m`）、改用 `9s` 相干长窗 FFT 遭受移动声源相位展宽（`f64 s9 RBD`: `114.68 m`），或退回 22 个离散单频窄带（`f22`: `134.65–150.29 m`），纯跨频核误差骤增 `37–91 m`。
2. **同航段无混杂 `s9 vs s1` 因果检定（排除 $\rho_{\mathrm{sup}}$ 门控混杂）**：在保持同一对评估航段不变且严格匹配 $\Delta\rho_{\mathrm{sup}} = 0$ 的两端锚点（`100%` 与 `12.5%`）以及中间密度（`50%` 与 `25%`）上，`f64 SCM` 从 `1s` 单快拍升级至 `17×1s` 非相干平均全线大幅降错 **`-20.54 ± 3.91 m`**（`100%`）、`-24.92 ± 4.47 m`（`50%`）、`-44.72 ± 2.06 m`（`25%`）与 **`-51.52 ± 5.05 m`**（`12.5%`），同时无参数输入频域相干度恒定跃升 **$\Delta c_{\mathrm{freq}} = +0.1479$**（瞬态空间噪声相关性下降 $\Delta c_{\mathrm{spat}} = -0.1742$）；反照同航段 `f64 RBD`（`9s` 相干长窗 FFT）四档全线恶化 **`+27.71` 至 `+45.78 m`**（$\Delta c_{\mathrm{freq}}$ 仅 `+0.0028`）。跨航段精确匹配 $\Delta\rho_{\mathrm{sup}} = 0$ 检验（`50%` 与 `25%`）亦给出同向保守下界（`-14.08 m` / `-40.70 m` vs `RBD +44.11 / +39.13 m`）。
3. **评估期幂律对比度校准的跨密度自稳回调**：随着训练样本由 `100%` 抽稀至 `12.5%`，跨通道变异系数训练滑动均值 $v_{\mathrm{run}}$ 平滑下降（例如 `Q4 @ 100%` `0.3462` 回落至 `Q3 @ 12.5%` `0.1743`），自动驱动幂律增益 $g_{\mathrm{cal},i}$ 从 **`1.16–1.29`** 温和回调至 **`1.06–1.14`**，有效避免稀疏场景下因噪声波动引发的特征幅值过度拉伸。

### 3.3 第三重实证：逐支持槽乘积核因子分解（专题 09）

在 `Q4 @ 100%, bs=16`（测试集 `800` 窗、支持集 `480` 槽，整体 MAE `53.1 m`）代表性检查点上，按排序后真值距离分位数 `[0.05, 0.25, 0.50, 0.75, 0.95]` 确定性选取 5 个跨越 Near / Mid / Far 的测试查询窗，执行零侵入逐支持槽因子分解（float32 因子累加重构误差 `0.00e+00`，softmax 权重重建误差 `2.67e-09`）：

| 代表查询 | 距离分区 | 真值距离 $r$ (km) | 预测距离 $\hat{r}$ (km) | 误差 (m) | $\hat{r}_{\mathrm{nw}}$ / $\hat{r}_{\mathrm{proto}}$ / $\hat{r}_{\mathrm{ld}}$ (km) | $\psi(\mathbf{c}_{\mathrm{ind}})$ | $\gamma_{\mathrm{rad}}(\mathbf{c}_{\mathrm{ind}})$ | 有效支持度 $N_{\mathrm{eff}}$ (`/ 480`) |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `#759` | Near | `0.9178` | `0.9434` | `+25.6` | `0.9536 / 0.9435 / 0.9432` | `0.3851` | `0.3532` | **`80.0`** |
| `#599` | Near | `1.0401` | `1.1481` | `+108.0` | `1.1488 / 1.1502 / 1.1418` | `0.3851` | `0.3531` | **`93.0`** |
| `#399` | Mid | `1.3372` | `1.3584` | `+21.2` | `1.3554 / 1.3708 / 1.3214` | `0.3849` | `0.3535` | **`72.0`** |
| `#200` | Far | `1.7166` | `1.6939` | `-22.6` | `1.6652 / 1.6830 / 1.7264` | `0.3849` | `0.3536` | **`85.1`** |
| `#40` | Far | `2.0517` | `1.9963` | `-55.4` | `1.9718 / 1.9919 / 2.0096` | `0.3846` | `0.3539` | **`56.5`** |

沿排序支持距离轴剖析 480 个支持槽的逐因子贡献可见：主干方向核得分 $\gamma_{\mathrm{dir}}\langle\mathbf{z}_i,\mathbf{z}_j^{\mathrm{sup}}\rangle$ 与全频跨频干涉乘积项 $\psi_i\gamma_{\mathrm{cf}}\langle\mathbf{s}_i,\mathbf{s}_j^{\mathrm{sup}}\rangle$ 在真实声源距离邻域**同相叠加形成陡峭单峰**，负径向惩罚项 $-\gamma_{\mathrm{rad}}\min((e_i - e_j^{\mathrm{sup}})^2, 4)$ 进一步压低异距离远端旁瓣，使归一化核注意力按逆参与比（Inverse Participation Ratio）$N_{\mathrm{eff}} = (\sum_{j=1}^{480} w_j^2)^{-1}$ 精准收敛至 **`56.5–93.0 / 480`**（三个典型 Near `#759` / Mid `#399` / Far `#200` 查询为 **`72.0–85.1 / 480`**，仅占支持集 15%–18%），直观验证了专家乘积核的“软交集”锐化机理。

### 3.4 诚实边界披露：窄带极稀疏场景下的过参数化风险

`CIPK` 的物理有效性高度依赖于输入频谱具备连续跨频干涉信息。在窄带离散 22 频点、单快拍波束域 `RBD` 的极稀疏象限 `Q5 @ 12.5%`（仅 `81` 个训练窗）下，离散导频无法构成连续条纹，而 `CIPK` 引入的 `35,558` 个可训练参数相对极小样本量发生轻微过参数化——剥离 `CIPK` 后，`bs=64` 误差由 `114.00 ± 8.03 m` 显著回落 **`-8.42 ± 5.14 m`** 至 `105.57 ± 6.83 m`（恢复至 `CPK-Base` 的 `105.17 m`），`bs=16` 亦降低 **`-1.50 ± 6.12 m`** 至 `110.23 ± 4.55 m`。类似地，在窄带反向 `Q2`（`bs=16`: `100% -3.62 m`、`12.5% -4.93 m`）上 `CIPK` 亦呈现轻度冗余。因此，若目标工程任务严格限定于稀疏窄带单频导频且标注极度匮乏，关闭 `CIPK`（或采用更紧凑的低秩跨频投影）是更审慎的配置策略。

---

## 4. 与既有文献的本质差异对照与规范参考文献

| 对比维度 | Conformer 原论文（Gulati et al., 2020） | 水声条纹与自适应控制（Jang & Meyer, 2023; Vo et al., 2025; Yan et al., 2026） | 本文机制 ② **`CIPK`** |
| :--- | :--- | :--- | :--- |
| **前端输入与分辨率** | 梅尔声谱经 $4\times$ 卷积子采样（10 ms $\to$ 40 ms）后送入编码器 | Jang & Meyer 基于声强图做无模型条纹互相关；Vo et al. 采用 Log-Mel/GCC-PHAT 与输入 AGC；Yan et al. 融合线谱增强与 Transformer | 从**全频分辨率（下采样前）双流复特征 $\mathbf{Z}^{(1)} \in \mathbb{C}^{16 \times M \times F}$** 提取 7 组 112 维含双频移 $\ell_f \in \{1, 2\}$ 共轭互谱统计，零频域下采样 |
| **归一化、卷积与位置编码** | 16–17 层、$4\times$ FFN、Transformer-XL 相对位置编码、卷积核 $k=32$ + GLU + **BatchNorm** | 标准批归一化或层归一化，未针对小批尾批漂移与 `LayerNorm` 线性抵消问题做专门数学防护 | **单层轻量化无位置编码** Macaron Conformer（$4/3\times$ 无偏置 FFN、$k=5$、**`GroupNorm(4, 48)` 替代 BatchNorm**），阻断小批统计污染与频点索引过拟合 |
| **对比度/增益校准机理** | 无跨航段评估期对比度校准 | Vo et al. 采用输入级自适应线性增益控制（AGC），在后端含 `LayerNorm` 时易被线性抵消 | **评估期相干阻尼非线性幂律校准**（命题 2 证明借二阶以上高阶矩调制穿透 `LayerNorm`），且随支持集抽稀自适应回调增益 |
| **多支路融合范式** | 单序列端到端编码输出 | 特征拼接或加法融合进入参数化回归/分类头 | **对数空间正交专家乘积核**（$K_{\mathrm{dir}} K_{\mathrm{rad}} K_{\mathrm{cf}}^{\psi}$）+ 独立纯跨频锚点与球面 RnC 监督，梯度解耦且低相干可安全退化 |

### 规范参考文献

1. **Gulati, A., Qin, J., Chiu, C.-C., Parmar, N., Zhang, Y., Yu, J., Han, W., Wang, S., Zhang, Z., Wu, Y., & Pang, R. (2020).** Conformer: Convolution-augmented transformer for speech recognition. *Proc. Interspeech 2020*, `arXiv:2005.08100v1`. 本地 PDF：[Conformer Convolution-augmented Transformer for Speech Recognition.pdf](../papers_reference/architecture_papers/Conformer%20Convolution-augmented%20Transformer%20for%20Speech%20Recognition.pdf)（重点核对 Section 2, Fig. 1–4, Eq. (1), pp. 1–3；Table 1, p. 3；Ablation Sec. 3.4 & Tables 3–7, pp. 3–4）.
2. **Jang, J., & Meyer, F. (2023).** Navigation in shallow water using passive acoustic ranging. *Proc. 26th International Conference on Information Fusion (FUSION 2023)*, pp. 1–8, `arXiv:2306.06426v1`. 本地 PDF：[Navigation in shallow water using passive acoustic ranging.pdf](../papers_reference/architecture_papers/Navigation%20in%20shallow%20water%20using%20passive%20acoustic%20ranging.pdf)（重点核对 Section II.A, Eq. (1)–(2), pp. 2–3；Section II.B 波导不变量与跨频强度互相关, Fig. 2, Eq. (4), (6)–(9), pp. 3–4；Section IV.B, Fig. 6, pp. 6–7）.
3. **Vo, Q. T., Woods, J., Chowdhury, P., & Han, D. K. (2025).** Adaptive control attention network for underwater acoustic localization and domain adaptation. *Proc. 33rd European Signal Processing Conference (EUSIPCO 2025)*, pp. 236–240, `arXiv:2506.17409`. 本地 PDF：[Adaptive control attention network for underwater acoustic localization and domain adaptation.pdf](../papers_reference/architecture_papers/Adaptive%20control%20attention%20network%20for%20underwater%20acoustic%20localization%20and%20domain%20adaptation.pdf)（重点核对 Section II.A–B 自适应增益控制, Fig. 1, Eq. (1)–(2), pp. 237–238；Section V.B 多普勒频移分析, Eq. (8), p. 239；Table I, p. 238）.
4. **Zha, K., Cao, P., Son, J., Yang, Y., & Katabi, D. (2023).** Rank-N-Contrast: Learning continuous representations for regression. *Advances in Neural Information Processing Systems (NeurIPS 2023)*, `arXiv:2210.01189v2`. 本地 PDF：[Rank-N-Contrast Learning Continuous Representations for Regression.pdf](../papers_reference/architecture_papers/Rank-N-Contrast%20Learning%20Continuous%20Representations%20for%20Regression.pdf)（重点核对 Section 3, Eq. (1)–(3), pp. 3–4；Section 4, Theorems 1–3, pp. 4–5）.
5. **Rakotonarivo, S. T., & Kuperman, W. A. (2012).** Model-independent range localization of a moving source in shallow water. *J. Acoust. Soc. Am.*, 132(4), 2218–2223.（未附本地 PDF，其无模型声场差分原理经 Jang & Meyer, 2023 Sec. II.A 综述核验）.
6. **Yan, Z., Zhang, X., Luo, Z., Shen, T., Li, X., Tang, J., & Li, Z. (2026).** Fusing line spectrum enhancement, physics-informed features, and data-driven models: Underwater weak acoustic source ranging using deep learning. *J. Acoust. Soc. Am.*, 160(2), 1314–1327. DOI: `10.1121/10.0044566`（未附本地 PDF）.

---

实现源码、变量名与审计账本映射见 [工程实现与审计溯源总表](traceability.md)。
