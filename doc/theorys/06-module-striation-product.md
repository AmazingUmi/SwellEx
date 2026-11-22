# 06. 机制 ② `CIPK`：跨频干涉乘积核（含评估期幂律对比度校准）

> ### 论文写作速查卡（机制 ②）
> - **规范中英术语**：**`CIPK`**（*Cross-Frequency Interference Product Kernel*，**跨频干涉乘积核**，内嵌评估期相干阻尼非线性幂律对比度校准）；隶属总体架构 **`CPK-Net`**（*Complex Prototype-Kernel Network*，复值原型核网络），以 **`CPK-Base`** 为退化锚点。
> - **一句话核心机制**：在主干侧保留层归一化（LayerNorm）的同时，引入评估期**相干阻尼非线性幂律校准**以提供可调节相对对比度；在支路侧从**全频分辨率（下采样前）双流复特征**按频点索引步长 $\ell_f \in \{1, 2\}$ 提取 7 组跨频共轭统计，经单层无位置编码轻量化 Macaron Conformer 编码为单位跨频嵌入 $\mathbf{s} \in \mathbb{S}^{47}$，并在对数空间以**加权乘积核**与主干方向核协同融合。
> - **参数增量与核心实证数值**：
>   - **参数增量**：`CIPK` 支路自身 **`+35,558`** 个可训练参数；启用机制 ③ `GHLD` 时伴随头输入由 64 维扩至 112 维联动增加 **`+3,168`** 参数（结构交叉项），整网剥离总差值 **`38,726`**（`SCM`: `168,084 - 129,358`；`RBD`: `167,844 - 129,118`）。
>   - **四重白盒实证闭环（专题 06–09）**：
>     1. **对称 LOO 消融**：`bs=64 @ 100%` 下 `SCM Q1–Q4` 净贡献 **`+10.27 ± 0.49 m`**（`Q4 +22.87 m`、`Q3 +15.70 m`）；`bs=16` 下收益集中于部分宽带多快拍组合（`Q4 @ 100% +13.83 m`、`Q4 @ 12.5% +8.80 m`、`Q3 @ 12.5% +6.69 m`），而 **`Q3 @ 100%, bs=16` 仅 `+0.42 ± 3.80 m`**。
>     2. **平衡 `bs=16`（各层 $n=24$）纯跨频核独立读出与跨窗对照**：单靠纯跨频核读出 $\hat{r}_{\mathrm{cf,nw}}$ 在 `f64 s9 SCM` 上即达 **`59.27 ± 6.90 m`**（`Q4 @ 100%` **`52.93 m`**、`Q3 @ 12.5%` **`54.34 m`**），低于 `f64 s1`（`96.73–101.42 m`）、`f64 s9 RBD`（`114.68 m`）及 `f22`（`134.65–150.29 m`）；在已比对的 `s9 vs s1` 配置中，宽频段多快拍 `SCM` 的 MAE 降低（同航段两端匹配 $\Delta\rho_{\mathrm{sup}}=0$ 为 `-20.54` / `-51.52 m`，中间档 `50% / 25%` 宏平均 $\Delta\rho_{\mathrm{sup}}=-0.0828 / -0.0825$ 为 `-24.92` / `-44.72 m`），长窗 `RBD` 的 MAE 升高（`+27.71 ~ +45.78 m`），并伴随相干描述符变化；幂律指数 $g_{\mathrm{cal},i}$ 在象限与密度间变化（`1.16–1.29` 至 `1.06–1.14`），但缺少单独剥离幂律的对照实验。
>     3. **单检查点 5 查询逐支持槽因子分解（5 查询 $\times$ 480 支持槽）**：在 `Q4 @ 100%, bs=16` 单个检查点的 5 个查询上可视化了三个未归一化匹配因子的对数叠加形态，有效支持度收敛至 **$N_{\mathrm{eff}} = 56.5\text{–}93.0 / 480$**（代表性 Near/Mid/Far 查询为 `72.0–85.1 / 480`）。
>     4. **窄带极稀疏过参数化边界**：在 `Q5 @ 12.5%`（$F=22$、单快拍 `RBD`、$N_{\mathrm{tr}}=81$ 个训练窗）下剥离 `CIPK` 反而改善 **`-8.42 ± 5.14 m`**（`bs=64`）与 **`-1.50 ± 6.12 m`**（`bs=16`）。
> - **审稿边界红线（必守）**：
>   1. `f64` 是由 Mel 目标频率吸附得到的 **64 个离散 FFT 频点**，`f22` 是 **22 个离散导频集合**，二者对比反映的是**选频配置的联合效应**（选点方式、频点数、频点位置与覆盖频带共同变化），不能单独归因于带宽；`CIPK` 跨频步长 $\ell_f \in \{1, 2\}$ 为**频点索引步长**（对应物理频差随频点位置而变），且模型对学习到的阵列特征计算跨频共轭统计，**并未直接估计波导不变量 $\beta$ 或物理条纹斜率**；
>   2. 严格区分 `SCM` 多快拍平均（`17×1s`）与 `RBD` 长窗相干 FFT（`9s`）的同时，须如实披露 `s9 vs s1` 同航段仅 `100% / 12.5%` 两端精确匹配 $\rho_{\mathrm{sup}}$（且仍伴随验证隔离带、训练窗数、更新步数与 `11/64` FFT 频格重合度变化），且 $c_{\mathrm{spat}}$ 下降仅反映所定义幅值比下降、不能单独表明瞬态噪声减少。

```mermaid
flowchart TD
    Dual["双流复残差干流 (X_dep, X_lag)"] --> Early["全频分辨率 (下采样前) 双流拼接复特征 Z^(1) in C^(16 x M x F) (与主干共享首阶段编码器)"]
    Dual --> EndPool["干流末端模长全局池化 -> 原始模态幅值 h in R_+^64"]

    Cind["无参三维相干描述符 c_ind = [c_eng, c_spat, c_freq]^T"] --> Eta["相干阻尼因子 eta_i in (0.60, 1.0)"]
    EndPool --> CV["通道变异系数 v_cur,i 与训练滑动均值 v_run (动量 0.05)"]
    CV --> PowerLaw["评估期非线性幂律校准 h_tilde = mu_h * ((h+eps)/(mu_h+eps))^g_cal,i (可调节相对对比度)"]
    Eta --> PowerLaw
    PowerLaw --> DirProj["含 LayerNorm(64) 投影头 + L2 归一化 -> z in S^63"]

    Early --> Stats["7 组 112 维跨频共轭统计 (频点索引步长 l_f in {1, 2}) -> R^(F x 112)"]
    Stats --> SeqProj["线性投影 + LayerNorm -> R^(F x 48)"]
    SeqProj --> Conf["单层无位置编码 Macaron Conformer (d_cf=48, 4头, FFN=64, k=5, GroupNorm(4,48))"]
    Conf --> MixPool["50% 注意力池化 + 50% 均值池化 -> 投影 + L2 归一化 -> s in S^47"]

    Cind --> PsiGate["相干条件门控 psi(c_ind) = sigmoid(w_psi^T c_ind + b_psi) in (0, 1)"]
    DirProj --> ProdKernel["对数空间加权乘积核: gamma_dir <z_i, z_j^sup> - URK + psi_i * gamma_cf <s_i, s_j^sup>"]
    MixPool --> ProdKernel
    PsiGate --> ProdKernel
    Mem["支持集记忆库 M = {(z_j^sup, e_j^sup, s_j^sup, r_tilde_j, v_j)}"] --> ProdKernel

    MixPool --> PureCF["独立纯跨频核读出 r_tilde_cf,nw (锚点 SmoothL1 权重 0.04) + 跨频 RnC (权重 0.05)"]
    Mem --> PureCF
    ProdKernel --> AttnOut["Softmax 融合权重 w_ij = K_dir * K_rad * K_cf^psi / Z (未归一化匹配因子乘积) -> 核插值与残差读出"]
```

---

## 1. 设计动机与水声物理/统计直觉

### 1.1 宽带波导干涉动机、频格边界与干流下采样信息损失

在浅海水平分层或缓变波导中，多号简正波相干叠加在距离–频率 $(r, \omega)$ 平面上形成声强干涉条纹，其局域色散关系常由波导不变量 $\beta$ 刻画（Jang & Meyer, 2023, Sec. II.B, Eq. (4), p. 3）：

$$
\frac{f_0}{f_1} = \left(\frac{r_0}{r_1}\right)^{\beta}, \qquad \frac{\mathrm{d}\omega}{\mathrm{d}r} = \beta\frac{\omega}{r}
$$

需要明确该物理图景与网络算子的对应边界：Jang & Meyer (2023, Sec. II.B) 借助**单水听器声强谱图**讨论宽带条纹与波导不变量（同时也讨论了线谱声源），而本模块的 `CIPK` 支路是对**学习得到的多阵元复残差干流首阶段特征 $\mathbf{Z}^{(1)}$** 按**频点索引步长 $\ell_f \in \{1, 2\}$**（对应物理频差随频点位置而变）计算跨频共轭统计量。因此，波导干涉色散是 `CIPK` 的**物理设计动机**，但须明确：**`CIPK` 并未直接估计波导不变量 $\beta$ 或物理条纹斜率**。

从网络信息流角度看，退化基座 `CPK-Base` 的四阶段复残差干流沿频率轴历经三轮步幅为 $2$ 的下采样（总压缩率 $8\times$）并在末端执行全局空频均值池化，将细粒度的跨频相位与幅值差异压缩为无频率维度的 `64` 维平均向量 $\mathbf{h}$，导致其在宽带多快拍象限（`Q3/Q4`）上显著落后于参数化频域 Conformer 架构（如 `Q4 @ 100%` 存在超过 `16 m` 的精度缺口）。因此，`CIPK` 在频率下采样之前引出独立跨频编码支路以保留全频分辨率信息。

> [!IMPORTANT]
> **选频配置差异与频点索引步长边界**：本研究中的 `f64` 并非等间隔连续谱，而是由 Mel 目标频率吸附得到的 **64 个离散 FFT 频点**；`f22` 则是 **22 个离散导频集合**。因此，`f64` 与 `f22` 两组对照共同改变了**选点方式、频点数、频点位置与覆盖频带**，统计分析（包括五因子方差分析）中识别的是**选频配置的联合效应**，而非单独的带宽效应。同时，`CIPK` 的跨频步长 $\ell_f \in \{1, 2\}$ 是**频点索引差**而非恒定物理频差，在非均匀频格上的物理频差随频点位置而变化。

### 1.2 跨 CPA 通道对比度漂移与层归一化近似抵消条件

在同事件跨 CPA 航段泛化（接近航段与远离航段互为训练–测试）场景中，受相对运动多普勒频移（Vo et al., 2025, Sec. V.B, Eq. (8), p. 239）、声道微扰与航向差异影响，测试样本末端池化模态向量 $\mathbf{h}_i \in \mathbb{R}_{>0}^{64}$ 的跨通道变异系数（通道幅值离散度）常相对训练分布发生偏移。直觉上可在评估期引入正标量增益或中心仿射对比度拉伸来对齐通道离散度；但如下文命题 1 所示，当嵌入投影头前端包含标准层归一化（LayerNorm）且缩放前后的通道方差均远大于数值稳定项 $\varepsilon_{\mathrm{LN}}$ 时，**正标量缩放与中心仿射对比度拉伸会被层归一化近似抵消**。

### 1.3 从特征空间加法融合失效到对数空间加权乘积核

早期将频域 Conformer 特征与原型核主干直接做线性加法融合（$\mathbf{h}_{\mathrm{fused}} = \mathbf{h}_{\mathrm{main}} + \alpha\mathbf{W}\mathbf{h}_{\mathrm{cf}}$）并拆除投影头层归一化的尝试，在宽带正向 `Q3 @ 100%` 上引发了严重的精度崩塌（较 `CPK-Base` 恶化超过 `+56 m`）。其统计根源在于：加法耦合下，跨频支路输出的尺度或方向扰动会直接旋转主干特征向量，破坏 `CPK-Base` 的超球面邻域检索结构。

为此，`CIPK` 确立了四项设计原则：（1）以**评估期相干阻尼非线性幂律校准**取代线性缩放，在保留层归一化的同时提供可调节相对对比度的非线性变换；（2）从**全频分辨率（下采样前）双流复特征**按频点索引步长 $\ell_f \in \{1, 2\}$ 提取 `7` 组跨频共轭统计，避开后续三轮频率下采样；（3）构造**单层无位置编码、以组归一化替代批归一化**的轻量化 Macaron Conformer，降低小批统计漂移与频率索引过拟合风险；（4）在核注意力对数空间以相干条件门控 $\psi(\mathbf{c}_{\mathrm{ind}})$ 实现**加权乘积核**，辅以独立跨频锚点与排序对比监督。需要同时说明：主干方向支路与跨频支路**共享首阶段复残差编码器**（损失共同作用于共享参数，并非梯度正交或严格解耦），且门控 $\psi \to 0$ 仅弱化融合核中的跨频对数项，评估期幂律校准与 `GHLD` 的跨频特征输入仍保持生效（详见 §2.5）。

---

## 2. 数学形式化与理论性质分析

### 2.1 无参数三维相干描述符与层归一化近似抵消条件分析

`CIPK` 直接复用由双流前端按阵元索引滞后对角平均流第 `0` 复通道——即未压缩线性空间滞后互谱 $L_{b,l,f}$——提取的无梯度三维相干描述符 $\mathbf{c}_{\mathrm{ind},i} = [c_{\mathrm{eng},i},\, c_{\mathrm{spat},i},\, c_{\mathrm{freq},i}]^\top \in \mathbb{R}^3$（标准三式定义、数值保护常数、高保护值边界及 $M=1$ / $F=1$ 退化详见 [分册 01 §2.5](01-base-dual-stream-stem.md)）。其中，有界宽带对数总功率 $c_{\mathrm{eng},i} \in (-1, 1)$、跨阵元空间滞后相对幅值比 $c_{\mathrm{spat},i} \in [0, 1]$ 与相邻频点共轭相位相干度 $c_{\mathrm{freq},i} \in [0, 1]$ 全程阻断梯度回传，在 `CIPK` 中分别作为评估期对比度校准阻尼因子 $\eta_i$（§2.2）与跨频乘积核门控 $\psi(\mathbf{c}_{\mathrm{ind},i})$（§2.5）的先验输入。

---

**命题 1（带数值保护项 $\varepsilon_{\mathrm{LN}} > 0$ 时线性缩放与中心仿射拉伸在 `LayerNorm` 下的近似抵消条件）**
设干流末端池化模态幅值向量为 $\mathbf{h} \in \mathbb{R}_{>0}^{D}$（默认 $D = 4C = 64$），其跨通道均值与总体标准差分别为 $\mu_h = \frac{1}{D}\sum_{d=1}^D h_d$ 与 $\sigma_h = \sqrt{\frac{1}{D}\sum_{d=1}^D (h_d - \mu_h)^2}$。设嵌入投影头首层为标准层归一化：

$$
\operatorname{LN}(\mathbf{x})_d = \gamma_d\frac{x_d - \mu(\mathbf{x})}{\sqrt{\sigma(\mathbf{x})^2 + \varepsilon_{\mathrm{LN}}}} + \beta_d, \qquad \varepsilon_{\mathrm{LN}} = 10^{-5}
$$

1. **情形 A（正标量线性增益 $\mathbf{h}' = \alpha\mathbf{h},\ \alpha > 0$，如线性自动增益控制 AGC）**：有 $\mu(\mathbf{h}') = \alpha\mu_h$、$\sigma(\mathbf{h}') = \alpha\sigma_h$，代入标准化分子分母得：

   $$
   \frac{h'_d - \mu(\mathbf{h}')}{\sqrt{\sigma(\mathbf{h}')^2 + \varepsilon_{\mathrm{LN}}}} = \frac{\alpha(h_d - \mu_h)}{\sqrt{\alpha^2\sigma_h^2 + \varepsilon_{\mathrm{LN}}}} = \frac{h_d - \mu_h}{\sqrt{\sigma_h^2 + \varepsilon_{\mathrm{LN}}/\alpha^2}}
   $$

   当且仅当缩放前后的通道方差均满足 **$\sigma_h^2 \gg \varepsilon_{\mathrm{LN}}$ 且 $\alpha^2\sigma_h^2 \gg \varepsilon_{\mathrm{LN}}$** 时，上式近似等于 $(h_d - \mu_h)/\sigma_h$，即正标量增益 $\alpha$ 在该条件下被**近似抵消**（若 $\sigma_h^2$ 或 $\alpha^2\sigma_h^2$ 与 $\varepsilon_{\mathrm{LN}}$ 同量级，则抵消不成立）。
2. **情形 B（均值保持中心仿射对比度拉伸 $h'_d = \mu_h + g(h_d - \mu_h),\ g > 0$）**：在未触发非负截断的域内，$\mu(\mathbf{h}') = \mu_h$、$\sigma(\mathbf{h}') = g\sigma_h$，代入层归一化得：

   $$
   \frac{h'_d - \mu(\mathbf{h}')}{\sqrt{\sigma(\mathbf{h}')^2 + \varepsilon_{\mathrm{LN}}}} = \frac{g(h_d - \mu_h)}{\sqrt{g^2\sigma_h^2 + \varepsilon_{\mathrm{LN}}}} = \frac{h_d - \mu_h}{\sqrt{\sigma_h^2 + \varepsilon_{\mathrm{LN}}/g^2}}
   $$

   同理，当且仅当 **$\sigma_h^2 \gg \varepsilon_{\mathrm{LN}}$ 且 $g^2\sigma_h^2 \gg \varepsilon_{\mathrm{LN}}$** 时，中心仿射拉伸因子 $g$ 被层归一化**近似抵消**，难以有效调节归一化后的通道分布。 $\blacksquare$

---

### 2.2 评估期相干阻尼非线性幂律校准：相对对比度调节与数学边界

为在不拆除投影头 `LayerNorm(64)`（从而保持与退化基座 `CPK-Base` 的结构同构与优化稳定性）的前提下提供可调节相对对比度，`CIPK` 在训练期跟踪模态变异系数分布、在评估期执行相干阻尼非线性幂律校准：

1. **训练期变异系数滑动跟踪**：对每个查询样本计算跨通道变异系数 $v_{\mathrm{cur},i} = \sigma_{h,i} / (\mu_{h,i} + 10^{-5})$，其中 $\sigma_{h,i} = \sqrt{\frac{1}{64}\sum_{d=1}^{64}(h_{i,d} - \mu_{h,i})^2 + 10^{-12}}$。训练期严格保持 $\tilde{\mathbf{h}}_i \equiv \mathbf{h}_i$（不向主干引入非平稳评估算子梯度），且仅在增广查询通路上以动量 `0.05` 更新标量滑动参考均值 $v_{\mathrm{run}}$（初值 `0.60`；无增广干净通路严禁写入）：

   $$
   v_{\mathrm{run}} \leftarrow (1 - 0.05)\,v_{\mathrm{run}} + 0.05\,\left(\frac{1}{B}\sum_{i=1}^B v_{\mathrm{cur},i}\right)
   $$

2. **评估期相干阻尼幂律变换**：当模型处于评估态且已完成训练期跟踪后，首先基于三维相干描述符计算固定权重的相干阻尼系数 $\eta_i \in (0.60, 1.0)$：

   $$
   \eta_i = 1 - 0.40\,\sigma\!\left([0.5,\; 2.5,\; 3.0]\,\mathbf{c}_{\mathrm{ind},i} - 2.2\right)
   $$

   当描述符综合得分较高时，$\eta_i \to 0.60$ 以温和阻尼校准幅度；当描述符得分偏低时，$\eta_i \to 1.0$ 以增强校准幅度。随后计算有界幂律指数 $g_{\mathrm{cal},i}$ 与校准模态幅值向量 $\tilde{\mathbf{h}}_i \in \mathbb{R}_{>0}^{64}$：

   $$
   \rho_i = \operatorname{clip}\!\left(\frac{\max(v_{\mathrm{run}}, 10^{-5})}{v_{\mathrm{cur},i} + 10^{-5}},\; 0.25,\; 4.0\right), \qquad g_{\mathrm{cal},i} = \operatorname{clip}\!\left(\rho_i^{\,0.65\,\eta_i},\; 0.80,\; 1.45\right)
   $$

   $$
   \tilde{h}_{i,d} = \mu_{h,i}\left(\frac{h_{i,d} + 10^{-6}}{\mu_{h,i} + 10^{-6}}\right)^{g_{\mathrm{cal},i}}, \qquad d = 1, \dots, 64
   $$

---

**命题 2（非线性幂律校准调节相对对比度的作用与边界）**
记无量纲相对均值比 $u_d = (h_{i,d} + 10^{-6}) / (\mu_{h,i} + 10^{-6}) > 0$，令通道相对偏差 $\xi_d = u_d - 1$。在 $u_d = 1$（即 $\xi_d = 0$）邻域对幂函数 $(1 + \xi_d)^{g_{\mathrm{cal},i}}$ 做二阶泰勒展开：

$$
\tilde{h}_{i,d} = \mu_{h,i}\,(1 + \xi_d)^{g_{\mathrm{cal},i}} = \mu_{h,i}\left[1 + g_{\mathrm{cal},i}\,\xi_d + \frac{g_{\mathrm{cal},i}(g_{\mathrm{cal},i} - 1)}{2}\,\xi_d^2 + O(\xi_d^3)\right]
$$

当 $g_{\mathrm{cal},i} \neq 1$ 且通道幅值互不完全相等时，非线性映射 $u_d \mapsto u_d^{g_{\mathrm{cal},i}}$ 提供了**可调节相对对比度**的通道形态变换：
1. **一阶方向项** $g_{\mathrm{cal},i}\mu_{h,i}\xi_d \approx g_{\mathrm{cal},i}(h_{i,d} - \mu_{h,i})$ 对应对比度调节方向（测试变异系数偏低 $v_{\mathrm{cur},i} < v_{\mathrm{run}} \implies g_{\mathrm{cal},i} > 1$；偏高 $v_{\mathrm{cur},i} > v_{\mathrm{run}} \implies g_{\mathrm{cal},i} < 1$）；
2. **二阶及高阶非对称项** $\frac{g_{\mathrm{cal},i}(g_{\mathrm{cal},i} - 1)}{2}\mu_{h,i}\xi_d^2$ 改变了非退化通道分布的相对形状与强/弱通道峰谷比（$g_{\mathrm{cal},i} > 1$ 为凸映射、放大相对强通道与弱通道之比；$g_{\mathrm{cal},i} < 1$ 为凹映射、压缩强峰相对占比），且天然保正、光滑可微。

**严格边界条件**：不能据此断言对任意输入或任意下游投影层均“严格保持非平凡敏感性”——① 若通道取等值（$h_{i,1} = \dots = h_{i,64}$，即 $\xi_d \equiv 0$），幂律变换再经 `LayerNorm` 后对任意 $g_{\mathrm{cal},i}$ 仍产生**完全相同的输出**；② 即便 $\operatorname{LN}(\tilde{\mathbf{h}}_i)$ 的通道形态发生改变，后续线性投影与非线性激活也不存在对每一种轮廓变化均保持敏感的代数保证。此外，现有实验尚未设置仅剥离评估期幂律校准的单独消融对照，因此其独立精度贡献尚待后续专项验证。 $\blacksquare$

---

### 2.3 全频分辨率（下采样前）7 组跨频共轭干涉统计

在双流复残差干流的**首阶段（步幅 `(1, 1)`，执行任何频域/空域下采样之前）**，将深度流与滞后流的首块复特征沿实虚通道拼接，得到全频分辨率复特征张量：

$$
\mathbf{Z}^{(1)} = \mathbf{S}_r + \mathrm{j}\,\mathbf{S}_i \in \mathbb{C}^{C_s \times M \times F}
$$

其中默认基础宽度 $C = 16$ 时 $C_s = 16$（含 `8` 个深度流复通道与 `8` 个滞后流复通道），空间维保持完整阵元数 $M = 21$，频率维保留 **100% 原始频点网格 $F \in \{22, 64\}$**。由于 $\mathbf{Z}^{(1)}$ 直接引自主干首阶段，主干方向支路与跨频支路**共享首阶段编码器参数**。相比直接读取未经复卷积处理的浅层输入，$\mathbf{Z}^{(1)}$ 已融合并行 `3×3` 与 `1×5` 复卷积与保相激活，同时避开了后续三轮频率下采样。

对 $\mathbf{Z}^{(1)}$ 在每个频点索引 $f \in \{0,\dots,F-1\}$ 构造 **7 组共 $7 C_s = 112$ 维**纯实值跨频统计量：

1. **通道–阵元联合标准化对数幅值**：首先计算逐元素对数幅值 $L_{k,m,f} = \frac{1}{2}\ln(S_{r,k,m,f}^2 + S_{i,k,m,f}^2 + 10^{-6})$，并在每个样本 $b$、每个频点切片 $f$ 上沿（通道，空间）两维 $(k, m)$ 联合标准化——减均值后除以沿（通道，空间）两维的正则化总体标准差 $\sqrt{\sigma_{ce}^2(b,f) + 10^{-6}}$（稳定项 $10^{-6}$ 位于根号内方差项上），得 $\widetilde{L}_{k,m,f}$。此步消除单频总增益与绝对幅值尺度，聚焦跨通道与跨阵元的相对分布。
2. **组 1 — 空间平均对数幅值谱 $M_{k,f}$**：
   $$
   M_{k,f} = \frac{1}{M}\sum_{m=0}^{M-1}\widetilde{L}_{k,m,f}
   $$
   刻画各复滤波通道随频点索引变化的平均幅值包络。
3. **组 2 — 7 点去趋势高频振荡谱 $O_{k,f}$**：当 $F \ge 7$ 时，沿频点索引轴双侧复制填充 3 格并施以窗宽 7 的滑动均值低通滤波，取高频残差（$F < 7$ 时退化为全频段去均值）：
   $$
   O_{k,f} = \begin{cases} M_{k,f} - \dfrac{1}{7}\sum_{u=-3}^{3} M_{k,\operatorname{clip}(f+u, 0, F-1)}, & F \ge 7 \\[6pt] M_{k,f} - \dfrac{1}{F}\sum_{u=0}^{F-1} M_{k,u}, & F < 7 \end{cases}
   $$
   剥离缓变包络趋势，凸显频点索引轴上的局部振荡起伏。
4. **组 3 — 频域中心化空间模态离散度 $D_{k,f}$**：
   $$
   D_{k,f}^{\mathrm{raw}} = \sqrt{\frac{1}{M}\sum_{m=0}^{M-1}\left(\widetilde{L}_{k,m,f} - M_{k,f}\right)^2 + 10^{-8}}, \qquad D_{k,f} = D_{k,f}^{\mathrm{raw}} - \frac{1}{F}\sum_{u=0}^{F-1} D_{k,u}^{\mathrm{raw}}
   $$
   度量每个频点上阵元维度幅值分布的离散起伏强度。
5. **组 4–7 — 双频点索引步长 $\ell_f \in \{1, 2\}$ 的空间归一化跨频共轭互谱实/虚部 $d_{r,1}, d_{i,1}, d_{r,2}, d_{i,2}$**：
   此处 $\ell_f \in \{1, 2\}$ 为**离散频点索引步长**（在 Mel 吸附的 `f64` 频格或 `f22` 离散导频格上，对应的物理频差 $\Delta f(f, \ell_f)$ 随频点索引位置 $f$ 而变）。记逐频点沿空间维总功率 $P_{k,f} = \sum_{m=0}^{M-1}(S_{r,k,m,f}^2 + S_{i,k,m,f}^2)$。当 $F > \ell_f$ 时，对所有 $f \in \{0,\dots,F-\ell_f-1\}$ 计算复通道内跨阵元共轭互谱 $\sum_{m=0}^{M-1} Z^{(1)}_{k,m,f+\ell_f}\,(Z^{(1)}_{k,m,f})^*$ 的归一化实部与虚部：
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

为在严控小样本参数容量的前提下同时捕获**局域相邻频点间的跨频变化模式**与**全局跨频相关性**，序列 $\mathbf{U} \in \mathbb{R}^{F \times 112}$ 经无偏置线性投影与层归一化映射至模型宽度 $d_{\mathrm{cf}} = 48$（一般形式 $d_{\mathrm{cf}} = \max(4, 4\lceil 3C/4 \rceil)$），随后通过 **1 层轻量化 Macaron Conformer**：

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
3. **组归一化替代批归一化的局域卷积模块**：采用“逐点一维卷积（$48 \to 48$）$\to$ 深度一维卷积（核宽 $k=5$，双侧零填充 $2$）$\to$ 组归一化 `GroupNorm(4, 48)` $\to$ `SiLU` 激活 $\to$ 逐点一维卷积（$48 \to 48$）”（三层合构深度可分离一维卷积块，核宽 $k=5$ 聚焦局域 5 个相邻频点索引的变化特征，去掉 $2\times$ GLU 门控），并**以逐样本 4 组组归一化替代一维批归一化**，降低小批与尾批统计漂移对跨频支路的影响；
4. **注意力–均值 50%/50% 混合池化与单位球面投影**：通过单隐层（16 维 `tanh`）注意力权重 $\boldsymbol{\alpha} \in \Delta^{F-1}$ 构造 $\mathbf{h}_{\mathrm{cf}} = \frac{1}{2}\bigl(\sum_{f=1}^F \alpha_f \mathbf{H}_{4,f} + \frac{1}{F}\sum_{f=1}^F \mathbf{H}_{4,f}\bigr)$，经线性投影与 $\ell_2$ 归一化输出单位跨频干涉嵌入 $\mathbf{s}_i \in \mathbb{S}^{47}$。

**参数量精确核算（默认 $C = 16$）**：序列投影 `5,472` + 半步 $\operatorname{FFN}_1$ `6,240` + 4 头自注意力 `9,312` + 深度可分离卷积模块 `5,040` + 半步 $\operatorname{FFN}_2$ 与末端层归一化 `6,336` + 注意力池化 `801` + 球面投影 `2,352` + 相干门控与对数核尺度 `4 + 1 = 5` = **`35,558`** 个可训练参数；当与机制 ③ `GHLD` 协同启用时，伴随分布读出头输入拼接 $[\tilde{\mathbf{h}}_i, \mathbf{s}_i] \in \mathbb{R}^{112}$（相对 64 维扩维 48 维），使 `GHLD` 首层层归一化与全连接联动多出 $96 + 3,072 = \mathbf{3,168}$ 参数，故完整网络剥离 `CIPK` 的总参数差值精确为 $35,558 + 3,168 = \mathbf{38,726}$。

### 2.5 对数空间加权乘积核形式、耦合边界与独立双锚点监督

设主干方向核逆温度 $\gamma_{\mathrm{dir}} \in [2, 50]$（初值 `12.0`）、跨频核逆温度 $\gamma_{\mathrm{cf}} \in [2, 40]$（初值 `10.0`），并由三维无梯度相干描述符构造相干条件门控：

$$
\psi(\mathbf{c}_{\mathrm{ind},i}) = \sigma\!\left(\mathbf{w}_{\psi}^\top \mathbf{c}_{\mathrm{ind},i} + b_{\psi}\right) \in (0, 1)
$$

初始化 $\mathbf{w}_{\psi} = \mathbf{0}$、$b_{\psi} = -0.5$（初值 $\psi_0 = \sigma(-0.5) \approx 0.3775$）。在评估态全量已同步有效支持集 $j \in \mathcal{M}_{\mathrm{val}}$ 上（训练态则作用于 [分册 04 §2.2](04-base-prototype-memory-rnc.md) 定义的混合支持集 $S_{\mathrm{batch}} \Vert S_{\mathrm{mem}}$，并在存在异 ID 候选时施加留一法自匹配屏蔽），查询 $i$ 与支持原型 $j$ 的融合对数核得分为：

$$
\ell_{ij} = \gamma_{\mathrm{dir}}\langle\mathbf{z}_i, \mathbf{z}_j^{\mathrm{sup}}\rangle - \mathbf{1}_{\mathrm{URK}}\,\gamma_{\mathrm{rad}}(\mathbf{c}_{\mathrm{ind},i})\,\min\!\left((e_i - e_j^{\mathrm{sup}})^2,\; 4.0\right) + \mathbf{1}_{\mathrm{CIPK}}\,\psi(\mathbf{c}_{\mathrm{ind},i})\,\gamma_{\mathrm{cf}}\langle\mathbf{s}_i, \mathbf{s}_j^{\mathrm{sup}}\rangle
$$

定义三个表征支路对应的**未归一化指数匹配因子**：

$$
K_{\mathrm{dir}}(i,j) = \exp\!\left(\gamma_{\mathrm{dir}}\langle\mathbf{z}_i, \mathbf{z}_j^{\mathrm{sup}}\rangle\right), \quad K_{\mathrm{rad}}(i,j) = \exp\!\left(-\gamma_{\mathrm{rad}}(\mathbf{c}_{\mathrm{ind},i})\min((e_i - e_j^{\mathrm{sup}})^2, 4)\right), \quad K_{\mathrm{cf}}(i,j) = \exp\!\left(\gamma_{\mathrm{cf}}\langle\mathbf{s}_i, \mathbf{s}_j^{\mathrm{sup}}\rangle\right)
$$

经留一法自匹配屏蔽（评估态作用于全部已同步有效支持槽且 $\mathcal{I}_i = \emptyset$；训练态作用于 [分册 04 §2.2](04-base-prototype-memory-rnc.md) 定义的混合支持集，且仅在存在异 ID 候选时屏蔽自身槽位 $\mathcal{I}_i$）与 softmax 归一化，最终核注意力权重写成加权乘积核形式：

$$
w_{ij} = \frac{\exp(\ell_{ij})}{\sum_{m \notin \mathcal{I}_i}\exp(\ell_{im})} = \frac{K_{\mathrm{dir}}(i,j)\,K_{\mathrm{rad}}(i,j)^{\mathbf{1}_{\mathrm{URK}}}\,K_{\mathrm{cf}}(i,j)^{\mathbf{1}_{\mathrm{CIPK}}\,\psi(\mathbf{c}_{\mathrm{ind},i})}}{\sum_{m \notin \mathcal{I}_i} K_{\mathrm{dir}}(i,m)\,K_{\mathrm{rad}}(i,m)^{\mathbf{1}_{\mathrm{URK}}}\,K_{\mathrm{cf}}(i,m)^{\mathbf{1}_{\mathrm{CIPK}}\,\psi(\mathbf{c}_{\mathrm{ind},i})}}
$$

**乘积核的作用机理与必须严守的耦合边界**：
1. **加性对数得分的可补偿性（非严格逻辑与）**：在对数空间将三项得分相加虽避免了特征空间加法融合直接旋转主干嵌入 $\mathbf{z}_i$ 的问题，但**加性对数得分（乘积因子）之间可以相互补偿**——获得较高最终支持权重 $w_{ij}$ 并不严格要求三个因子同时处于高位（某一因子的强高分可抵消另一因子的中等得分）。
2. **共享首阶段编码器与开关联动（非梯度正交或严格解耦）**：主干方向支路与跨频支路**共享双流复残差干流的首阶段编码器**（两者均基于 $\mathbf{Z}^{(1)}$ 向下游演化），因此全部损失项的反向梯度都会共同更新共享编码器参数，二者**并非梯度正交或严格解耦**。此外，虽然 `URK`、`CIPK`、`GHLD`、`SC-BRN` 四项机制均可独立开关，但它们之间存在明确的结构与训练交互（例如同时启用 `CIPK` 与 `GHLD` 时产生的 `+3,168` 参数结构交叉项）。
3. **门控 $\psi \to 0$ 的实际作用范围与无强制归零约束**：当 $\psi(\mathbf{c}_{\mathrm{ind},i}) \to 0$ 时，**仅弱化融合核中的跨频对数得分项**（使 $K_{\mathrm{cf}}^{\psi} \to 1$），而**评估期幂律对比度校准与机制 ③ `GHLD` 的跨频特征拼接输入 $[\tilde{\mathbf{h}}_i, \mathbf{s}_i]$ 依然保持激活**；同时，可学习门控 $\psi(\mathbf{c}_{\mathrm{ind},i}) = \sigma(\mathbf{w}_{\psi}^\top \mathbf{c}_{\mathrm{ind},i} + b_{\psi})$ 在结构上没有任何强制其在低相干输入下趋近于 $0$ 的约束（§3.2 探针亦显示跨 `f64`/`f22` 全部层级的实测 $\psi$ 均稳定在 `0.382–0.389`）。
4. **独立跨频锚点与排序监督**：为促使跨频嵌入 $\mathbf{s}_i$ 自身具备独立测距分辨力，`CIPK` 单独计算纯跨频核 Nadaraya–Watson 读出：

   $$
   \hat{\tilde{r}}_{\mathrm{cf,nw},i} = \sum_{j \notin \mathcal{I}_i} \frac{\exp(\gamma_{\mathrm{cf}}\langle\mathbf{s}_i, \mathbf{s}_j^{\mathrm{sup}}\rangle)}{\sum_{m \notin \mathcal{I}_i}\exp(\gamma_{\mathrm{cf}}\langle\mathbf{s}_i, \mathbf{s}_m^{\mathrm{sup}}\rangle)}\,\tilde{r}_j, \qquad \hat{r}_{\mathrm{cf,nw},i} = \sigma_r\,\hat{\tilde{r}}_{\mathrm{cf,nw},i} + \mu_r
   $$

   并在总训练目标中叠加水平距离代理（km）空间 SmoothL1 锚点损失（拐点阈值 $\beta_{\mathrm{hub}} = 0.5\text{ km}$，权重 **`0.04`**）与跨频球面 $\mathbb{S}^{47}$ 批内无带宽排序对比监督（RnC，温度 $\tau = 0.20$，权重 **`0.05`**）。

---

## 3. 白盒机理验证与适用边界（专题 06–09 全闭环）

### 3.1 第一重实证：跨批量对称 LOO 消融（专题 06 & 专题 08）

下表汇总 `CPK-Net` 在 `bs=64` 与 `bs=16` 下剥离 `CIPK` 的对称消融结果（$\Delta_{\mathrm{LOO}} = \mathrm{MAE}(\text{w/o CIPK}) - \mathrm{MAE}(\text{Full})$，正值代表 `CIPK` 的净降错贡献；测距标签为基于拖船轨迹的水平距离代理）：

| 评测范围 / 象限 | 密度 | `CPK-Net` (`bs=64`) | `w/o CIPK` (`bs=64`) | $\Delta_{\mathrm{LOO}}$ (`bs=64`) | `CPK-Net` (`bs=16`) | `w/o CIPK` (`bs=16`) | $\Delta_{\mathrm{LOO}}$ (`bs=16`) | 工况观测解读 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| **`SCM Q1–Q4`** | `100%` | `82.76 ± 1.88` | `93.03 ± 1.73` | **`+10.27 ± 0.49`** | `80.17 ± 0.66` | `82.47 ± 4.65` | `+2.30 ± 4.47` | `bs=64` 显著正向，`bs=16` 均值正向 |
| **`All Q1–Q5`** | `100%` | `85.99 ± 2.17` | `94.76 ± 1.53` | **`+8.76 ± 0.91`** | `83.22 ± 1.12` | `84.75 ± 3.74` | `+1.53 ± 2.79` | 跨 5 象限均值正向 |
| **`Q4`**（宽带反向 SCM） | `100%` | `54.87 ± 6.95` | `77.73 ± 2.15` | **`+22.87 ± 8.73`** | `53.10 ± 3.51` | `66.92 ± 13.17` | **`+13.83 ± 13.27`** | **双批量最大单象限均值降错** |
| **`Q3`**（宽带正向 SCM） | `100%` | `73.04 ± 2.95` | `88.74 ± 1.30` | **`+15.70 ± 4.00`** | `70.17 ± 1.49` | `70.59 ± 3.55` | **`+0.42 ± 3.80`** | `bs=64` 强增益，但 **`bs=16` 仅 `+0.42 ± 3.80 m`** |
| `Q1`（窄带正向 SCM） | `100%` | `91.81 ± 2.61` | `97.06 ± 0.78` | `+5.26 ± 2.53` | `90.51 ± 3.97` | `89.09 ± 3.81` | `-1.42 ± 0.33` | 窄带 `bs=16` 下略负 |
| `Q2`（窄带反向 SCM） | `100%` | `111.33 ± 3.36` | `108.59 ± 6.46` | `-2.74 ± 3.39` | `106.91 ± 2.68` | `103.29 ± 5.12` | `-3.62 ± 5.97` | 窄带离散导频呈轻度冗余 |
| **`SCM Q1–Q4`** | `12.5%` | `93.05 ± 6.40` | `97.07 ± 7.73` | **`+4.02 ± 2.06`** | `92.05 ± 2.88` | `93.42 ± 5.55` | `+1.37 ± 2.95` | 极稀疏区均值保持正向 |
| **`Q3`**（宽带正向 SCM） | `12.5%` | `80.91 ± 3.31` | `91.25 ± 9.43` | **`+10.34 ± 7.78`** | `79.38 ± 2.65` | `86.06 ± 2.84` | **`+6.69 ± 4.50`** | 宽带稀疏区双批量正向增益 |
| **`Q4`**（宽带反向 SCM） | `12.5%` | `78.89 ± 18.27` | `86.32 ± 18.12` | **`+7.43 ± 0.16`** | `73.51 ± 6.47` | `82.31 ± 10.17` | **`+8.80 ± 3.71`** | 宽带稀疏区双批量正向增益 |
| **`Q5`**（窄带正向 RBD） | `12.5%` | `114.00 ± 8.03` | `105.57 ± 6.83` | **`-8.42 ± 5.14`** | `111.73 ± 7.58` | `110.23 ± 4.55` | **`-1.50 ± 6.12`** | **窄带极稀疏过参数化边界** |

消融模式呈现出清晰的工况分化与幅值边界：`CIPK` 在宽带 64 频多快拍象限（`Q3`、`Q4`）的 8 个“象限 $\times$ 密度 $\times$ 批大小”组合中，有 7 个录得 **`+6.69` 至 `+22.87 m`** 的明显正向均值降错，但 **`Q3 @ 100%, bs=16` 的 LOO 差值仅为 `+0.42 ± 3.80 m`**（统计上接近中性），因此不能概括为宽带两象限所有组合均改善 `6.69–22.87 m`；而在 22 频点离散导频窄带象限（`Q1/Q2/Q5`）上，`CIPK` 随批大小减小趋于中性甚至出现过参数化负效应。

### 3.2 第二重实证：全物理矩阵纯跨频核独立读出、幂律指数变化与跨窗配置比对（专题 07 & 专题 08）

在专题 07–08 平衡的 `4×2×4×2` 实验矩阵（全部 8 个配置层级均锁定 `bs=16`、`Full CPK-Net`、各层 `2 方向 × 4 密度 × 3 种子 = 24` 轮）上提取 `CIPK` 内部白盒探针：

| 配置层级 / 典型子条件（`bs=16`, 完整 `CPK-Net`） | 轮数 $n$ | 整网 MAE (m) | 纯跨频核读出 $\|\hat{r}_{\mathrm{cf,nw}} - r\|$ (m) | 融合核读出 $\|\hat{r}_{\mathrm{nw}} - r\|$ (m) | 内部白盒统计（$\psi$ / $v_{\mathrm{cur},i}$ / $v_{\mathrm{run}}$ / $\eta_i$ / $g_{\mathrm{cal},i}$ / $c_{\mathrm{freq}}$ / $c_{\mathrm{spat}}$） |
| :--- | :---: | :---: | :---: | :---: | :--- |
| **`f64 s9 SCM`（64 频 `17×1s` 非相干平均）** | `24` | **`68.14 ± 9.57`** | **`59.27 ± 6.90`** | `69.69 ± 9.32` | $\psi=0.3856$, $v_{\mathrm{cur}}=0.1931$, $v_{\mathrm{run}}=0.2543$, $\eta=0.8135$, **$g_{\mathrm{cal}}=1.1581$**, **$c_{\mathrm{freq}}=0.5382$**, $c_{\mathrm{spat}}=0.2673$ |
| `f64 s1 SCM`（64 频 `1s` 单快拍） | `24` | `103.56 ± 22.48` | `96.73 ± 13.56` | `104.30 ± 22.11` | $\psi=0.3851$, $v_{\mathrm{cur}}=0.1888$, $v_{\mathrm{run}}=0.2093$, $\eta=0.8054$, $g_{\mathrm{cal}}=1.0789$, $c_{\mathrm{freq}}=0.3902$, $c_{\mathrm{spat}}=0.4415$ |
| `f64 s1 RBD`（64 频 `1s` 波束域） | `24` | `102.82 ± 24.60` | `101.42 ± 15.59` | `104.04 ± 24.23` | $\psi=0.3850$, $v_{\mathrm{cur}}=0.1805$, $v_{\mathrm{run}}=0.2025$, $\eta=0.8054$, $g_{\mathrm{cal}}=1.0867$, $c_{\mathrm{freq}}=0.3902$, $c_{\mathrm{spat}}=0.4415$ |
| `f64 s9 RBD`（64 频 `9s` 相干长窗 FFT） | `24` | `138.02 ± 35.27` | `114.68 ± 21.67` | `140.61 ± 35.08` | $\psi=0.3845$, $v_{\mathrm{cur}}=0.1686$, $v_{\mathrm{run}}=0.1882$, $\eta=0.8053$, $g_{\mathrm{cal}}=1.0920$, $c_{\mathrm{freq}}=0.3930$, $c_{\mathrm{spat}}=0.4389$ |
| `f22 s1 SCM`（22 频 `1s` 单快拍） | `24` | `101.61 ± 10.61` | `134.65 ± 13.10` | `101.83 ± 10.15` | $\psi=0.3837$, $v_{\mathrm{cur}}=0.2569$, $v_{\mathrm{run}}=0.3290$, $\eta=0.8161$, $g_{\mathrm{cal}}=1.1395$, $c_{\mathrm{freq}}=0.3236$, $c_{\mathrm{spat}}=0.4743$ |
| `f22 s9 SCM`（22 频 `17×1s` 非相干平均） | `24` | `105.63 ± 6.01` | `135.40 ± 12.61` | `106.55 ± 5.14` | $\psi=0.3887$, $v_{\mathrm{cur}}=0.2600$, $v_{\mathrm{run}}=0.3643$, $\eta=0.8250$, $g_{\mathrm{cal}}=1.1877$, $c_{\mathrm{freq}}=0.3324$, $c_{\mathrm{spat}}=0.4354$ |
| `f22 s1 RBD`（22 频 `1s` 波束域） | `24` | `113.34 ± 14.95` | `140.05 ± 20.79` | `113.91 ± 13.61` | $\psi=0.3853$, $v_{\mathrm{cur}}=0.2430$, $v_{\mathrm{run}}=0.3138$, $\eta=0.8161$, $g_{\mathrm{cal}}=1.1452$, $c_{\mathrm{freq}}=0.3236$, $c_{\mathrm{spat}}=0.4743$ |
| `f22 s9 RBD`（22 频 `9s` 相干长窗 FFT） | `24` | `131.75 ± 12.04` | `150.29 ± 12.32` | `130.65 ± 10.60` | $\psi=0.3822$, $v_{\mathrm{cur}}=0.2276$, $v_{\mathrm{run}}=0.2742$, $\eta=0.8081$, $g_{\mathrm{cal}}=1.1089$, $c_{\mathrm{freq}}=0.3649$, $c_{\mathrm{spat}}=0.4580$ |
| ↳ `Q4 @ 100%`（`f64 s9 after SCM`） | `3` | `53.10 ± 3.51` | **`52.93 ± 0.91`** | `57.82 ± 8.04` | $v_{\mathrm{run}}=0.3462$, $g_{\mathrm{cal}}=1.2896$（纯跨频核即达 `~53 m`） |
| ↳ `Q3 @ 12.5%`（`f64 s9 before SCM`） | `3` | `79.38 ± 2.65` | **`54.34 ± 9.60`** | `79.20 ± 1.95` | $v_{\mathrm{run}}=0.1743$, $g_{\mathrm{cal}}=1.0783$（最稀疏档 `71` 训练窗下纯跨频核保持 `54.34 m`） |

白盒探针给出三项受控观测结论及其准确限定范围：
1. **`f64 s9 SCM` 上纯跨频核的突出读出表现与选频配置联合效应**：在 `f64 s9 SCM`（Mel 吸附 64 频格叠加 `17×1s` 非相干样本协方差平均）条件下，单靠纯跨频核独立读出 $\hat{r}_{\mathrm{cf,nw}}$ 即达 **`59.27 ± 6.90 m`**（其中 `Q4 @ 100%` 为 `52.93 ± 0.91 m`、`Q3 @ 12.5%` 在仅 `71` 个训练窗［验证仍用 `140` 窗］下保持 `54.34 ± 9.60 m`）；同时五因子方差分析显示，切换 `f22 -> f64` 这一**选频配置联合因子**将系统边界偏置能量占比 $\mathrm{Bias}^2/\mathrm{RMSE}^2$ 由 `57.70%` 降至 `10.68%`（占总方差 `74.79%`，$\eta_p^2 = 0.962$）。在缺少多快拍平均（`f64 s1`: `96.73–101.42 m`）、使用 `9s` 相干长窗 FFT（`f64 s9 RBD`: `114.68 m`）或退回 22 频离散导频（`f22`: `134.65–150.29 m`）的配置下，纯跨频核读出误差升高 `37–91 m`。
2. **跨窗长配置比对（`s9 vs s1`）的实际匹配范围与耦合因素**：在已比对的配置中，**宽频段多快拍 `SCM` 的 MAE 降低，长窗 `RBD` 的 MAE 升高，并伴随相干描述符变化**。具体匹配口径必须如实区分：
   - **同航段对比**：仅在 `100%` 与 `12.5%` 两端严格满足 $\Delta\rho_{\mathrm{sup}} = 0$（`f64 SCM` 变化 **`-20.54 ± 3.91 m`** 与 **`-51.52 ± 5.05 m`**）；而在中间两档（`50%` 与 `25%`）的专题 08 `f64 SCM` 双航段等权宏平均中，支持密度先验差值并非零，实际为 **$\Delta\rho_{\mathrm{sup}} = -0.0828$（`50%`）与 $-0.0825$（`25%`）**（对应 MAE 变化 `-24.92 ± 4.47 m` 与 `-44.72 ± 2.06 m`；同航段 `f64 RBD` 四档 MAE 均升高 `+27.71` 至 `+45.78 m`）；
   - **中间档跨航段精确匹配**：专题 08 对 `50% / 25%` 另设了跨航段精确匹配 $\Delta\rho_{\mathrm{sup}} = 0$ 对照（`SCM -14.08 / -40.70 m` vs `RBD +44.11 / +39.13 m`），但该配对同时更换了测试航段；
   - **端点匹配下的其他同步变化与描述符边界**：即便在精确匹配 $\Delta\rho_{\mathrm{sup}} = 0$ 的 `100% / 12.5%` 两端，切换至 `s9` 依然同步改变了**验证隔离带宽度、可用训练窗数（满密度下每个方向少 `80` 个训练窗）、优化更新步数以及 FFT 频格（`f64 s9` 上 `SCM` 与 `RBD` 仅重合 `11/64` 个 FFT 频点）**。此外，`f64 SCM` 从 `s1` 到 `s9` 伴随 $\Delta c_{\mathrm{freq}} = +0.1479$ 与 $\Delta c_{\mathrm{spat}} = -0.1742$（`f64 RBD` 的 $\Delta c_{\mathrm{freq}}$ 仅 `+0.0028`），其中 **$c_{\mathrm{spat}}$ 下降仅反映所定义的空间滞后幅值比下降，不能单独表明瞬态噪声减少**。
3. **评估期幂律指数的跨象限/密度变化与消融缺口**：随着训练配置变化与抽稀（例如 `Q4 @ 100%` $v_{\mathrm{run}} = 0.3462$ 至 `Q3 @ 12.5%` $v_{\mathrm{run}} = 0.1743$），实测幂律指数 $g_{\mathrm{cal},i}$ 在象限与密度间由 **`1.16–1.29`** 变化至 **`1.06–1.14`**。需明确指出，当前实验矩阵**缺少仅开关评估期幂律校准的单独因果对照**，该变化记录的是已训模型的内部行为特征，而非独立幂律消融的因果增益证据。

### 3.3 第三重实证：单检查点 5 查询的逐支持槽因子分解可视化（专题 09）

在 `Q4 @ 100%, bs=16`（测试集 `800` 窗、支持集 `480` 槽，整体 MAE `53.1 m`）**单个代表性检查点**上，按排序后距离代理标签分位数 `[0.05, 0.25, 0.50, 0.75, 0.95]` 确定性选取 **5 个**跨越 Near / Mid / Far 的测试查询窗，执行零侵入逐支持槽因子分解（同一输入批上单精度浮点因子累加重构误差 `0.00e+00`，softmax 权重重建误差 `2.67e-09`）：

| 代表查询 | 距离分区 | 水平距离代理标签 $r$ (km) | 预测距离 $\hat{r}$ (km) | 误差 (m) | $\hat{r}_{\mathrm{nw}}$ / $\hat{r}_{\mathrm{proto}}$ / $\hat{r}_{\mathrm{ld}}$ (km) | $\psi(\mathbf{c}_{\mathrm{ind}})$ | $\gamma_{\mathrm{rad}}(\mathbf{c}_{\mathrm{ind}})$ | 有效支持度 $N_{\mathrm{eff}}$ (`/ 480`) |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `#759` | Near | `0.9178` | `0.9434` | `+25.6` | `0.9536 / 0.9435 / 0.9432` | `0.3851` | `0.3532` | **`80.0`** |
| `#599` | Near | `1.0401` | `1.1481` | `+108.0` | `1.1488 / 1.1502 / 1.1418` | `0.3851` | `0.3531` | **`93.0`** |
| `#399` | Mid | `1.3372` | `1.3584` | `+21.2` | `1.3554 / 1.3708 / 1.3214` | `0.3849` | `0.3535` | **`72.0`** |
| `#200` | Far | `1.7166` | `1.6939` | `-22.6` | `1.6652 / 1.6830 / 1.7264` | `0.3849` | `0.3536` | **`85.1`** |
| `#40` | Far | `2.0517` | `1.9963` | `-55.4` | `1.9718 / 1.9919 / 2.0096` | `0.3846` | `0.3539` | **`56.5`** |

沿排序支持距离轴可视化这 **5 个查询**在 480 个支持槽上的逐因子贡献可见：主干方向对数得分 $\gamma_{\mathrm{dir}}\langle\mathbf{z}_i,\mathbf{z}_j^{\mathrm{sup}}\rangle$ 与跨频对数项 $\psi_i\gamma_{\mathrm{cf}}\langle\mathbf{s}_i,\mathbf{s}_j^{\mathrm{sup}}\rangle$ 在标签距离邻域呈现叠加峰，负径向惩罚项 $-\gamma_{\mathrm{rad}}\min((e_i - e_j^{\mathrm{sup}})^2, 4)$ 对部分远端槽位施加额外衰减，归一化权重按逆参与比 $N_{\mathrm{eff}} = (\sum_{j=1}^{480} w_j^2)^{-1}$ 落于 **`56.5–93.0 / 480`**（Near `#759` / Mid `#399` / Far `#200` 为 **`72.0–85.1 / 480`**）。须明确该分解来自**单个检查点的 5 个查询**，用以支撑这 5 个查询上的权重结构可视化，而非跨全矩阵检查点的普适统计证明。

### 3.4 诚实边界披露：窄带极稀疏场景下的过参数化风险

`CIPK` 的收益高度依赖于输入选频配置与样本量。在 22 频点离散导频、单快拍波束域 `RBD` 的极稀疏象限 `Q5 @ 12.5%`（仅 `81` 个训练窗，验证选模仍用 `160` 窗）下，`CIPK` 引入的 `35,558` 个可训练参数相对极小样本量显现过参数化风险——剥离 `CIPK` 后，`bs=64` 误差由 `114.00 ± 8.03 m` 回落 **`-8.42 ± 5.14 m`** 至 `105.57 ± 6.83 m`（接近 `CPK-Base` 的 `105.17 m`），`bs=16` 亦降低 **`-1.50 ± 6.12 m`** 至 `110.23 ± 4.55 m`。类似地，在窄带反向 `Q2`（`bs=16`: `100% -3.62 m`、`12.5% -4.93 m`）上 `CIPK` 亦呈现轻度冗余。因此，若目标任务严格限定于稀疏窄带离散导频且标注匮乏，关闭 `CIPK`（或采用更紧凑的低秩跨频投影）是更审慎的配置策略。

---

## 4. 与既有文献的本质差异对照与规范参考文献

| 对比维度 | Conformer 原论文（Gulati et al., 2020） | 水声条纹与自适应控制（Jang & Meyer, 2023; Vo et al., 2025; Yan et al., 2026） | 本文机制 ② **`CIPK`** |
| :--- | :--- | :--- | :--- |
| **前端输入与分辨率** | 梅尔声谱经 $4\times$ 卷积子采样（10 ms $\to$ 40 ms）后送入编码器 | Jang & Meyer 基于单水听器声强谱图讨论条纹与波导不变量（亦讨论线谱声源）；Vo et al. 采用 Log-Mel/GCC-PHAT 与输入 AGC；Yan et al. 融合线谱增强与 Transformer | 从**全频分辨率（下采样前）双流复特征 $\mathbf{Z}^{(1)} \in \mathbb{C}^{16 \times M \times F}$** 按频点索引步长 $\ell_f \in \{1, 2\}$ 提取 7 组 112 维跨频共轭统计（以波导干涉为设计动机，不直接估计 $\beta$ 或物理条纹斜率） |
| **归一化、卷积与位置编码** | 16–17 层、$4\times$ FFN、Transformer-XL 相对位置编码、卷积核 $k=32$ + GLU + **BatchNorm** | 标准批归一化或层归一化，未针对小批统计漂移做专门防护 | **单层轻量化无位置编码** Macaron Conformer（$4/3\times$ 无偏置 FFN、$k=5$、**`GroupNorm(4, 48)` 替代 BatchNorm**），降低小批统计漂移与频点索引过拟合风险 |
| **对比度/增益校准机理** | 无跨航段评估期对比度校准 | Vo et al. 采用输入级自适应线性增益控制（AGC），在后端含 `LayerNorm` 且方差远大于 $\varepsilon_{\mathrm{LN}}$ 时易被近似抵消 | **评估期相干阻尼非线性幂律校准**（提供可调节相对对比度；但等值通道经变换与 `LayerNorm` 后仍输出相同，且尚缺单独剥离幂律的对照实验） |
| **多支路融合范式** | 单序列端到端编码输出 | 特征拼接或加法融合进入参数化回归/分类头 | **对数空间加权乘积核**（$K_{\mathrm{dir}} K_{\mathrm{rad}} K_{\mathrm{cf}}^{\psi}$，因子在对数空间可相互补偿）+ 独立纯跨频锚点与球面 RnC 监督（两支路共享首阶段编码器、并非梯度正交；$\psi \to 0$ 仅弱化融合核跨频项） |

### 规范参考文献

1. **Gulati, A., Qin, J., Chiu, C.-C., Parmar, N., Zhang, Y., Yu, J., Han, W., Wang, S., Zhang, Z., Wu, Y., & Pang, R. (2020).** Conformer: Convolution-augmented transformer for speech recognition. *Proc. Interspeech 2020*, `arXiv:2005.08100v1`. 本地 PDF：[Conformer Convolution-augmented Transformer for Speech Recognition.pdf](../papers_reference/architecture_papers/Conformer%20Convolution-augmented%20Transformer%20for%20Speech%20Recognition.pdf)（重点核对 Section 2, Fig. 1–4, Eq. (1), pp. 1–3；Table 1, p. 3；Ablation Sec. 3.4 & Tables 3–7, pp. 3–4）.
2. **Jang, J., & Meyer, F. (2023).** Navigation in shallow water using passive acoustic ranging. *Proc. 26th International Conference on Information Fusion (FUSION 2023)*, pp. 1–8, `arXiv:2306.06426v1`. 本地 PDF：[Navigation in shallow water using passive acoustic ranging.pdf](../papers_reference/architecture_papers/Navigation%20in%20shallow%20water%20using%20passive%20acoustic%20ranging.pdf)（重点核对 Section II.A, Eq. (1)–(2), pp. 2–3；Section II.B 单水听器声强谱图中的波导不变量、跨频强度互相关及线谱声源讨论, Fig. 2, Eq. (4), (6)–(9), pp. 3–4；Section IV.B, Fig. 6, pp. 6–7）.
3. **Vo, Q. T., Woods, J., Chowdhury, P., & Han, D. K. (2025).** Adaptive control attention network for underwater acoustic localization and domain adaptation. *Proc. 33rd European Signal Processing Conference (EUSIPCO 2025)*, pp. 236–240, `arXiv:2506.17409`. 本地 PDF：[Adaptive control attention network for underwater acoustic localization and domain adaptation.pdf](../papers_reference/architecture_papers/Adaptive%20control%20attention%20network%20for%20underwater%20acoustic%20localization%20and%20domain%20adaptation.pdf)（重点核对 Section II.A–B 自适应增益控制, Fig. 1, Eq. (1)–(2), pp. 237–238；Section V.B 多普勒频移分析, Eq. (8), p. 239；Table I, p. 238）.
4. **Zha, K., Cao, P., Son, J., Yang, Y., & Katabi, D. (2023).** Rank-N-Contrast: Learning continuous representations for regression. *Advances in Neural Information Processing Systems (NeurIPS 2023)*, `arXiv:2210.01189v2`. 本地 PDF：[Rank-N-Contrast Learning Continuous Representations for Regression.pdf](../papers_reference/architecture_papers/Rank-N-Contrast%20Learning%20Continuous%20Representations%20for%20Regression.pdf)（重点核对 Section 3, Eq. (1)–(3), pp. 3–4；Section 4, Theorems 1–3, pp. 4–5）.
5. **Rakotonarivo, S. T., & Kuperman, W. A. (2012).** Model-independent range localization of a moving source in shallow water. *J. Acoust. Soc. Am.*, 132(4), 2218–2223.（未附本地 PDF，其无模型声场差分原理经 Jang & Meyer, 2023 Sec. II.A 综述核验）.
6. **Yan, Z., Zhang, X., Luo, Z., Shen, T., Li, X., Tang, J., & Li, Z. (2026).** Fusing line spectrum enhancement, physics-informed features, and data-driven models: Underwater weak acoustic source ranging using deep learning. *J. Acoust. Soc. Am.*, 160(2), 1314–1327. DOI: `10.1121/10.0044574`（未附本地 PDF）.

---

实现源码、变量名与审计账本映射见 [工程实现与审计溯源总表](traceability.md)。
