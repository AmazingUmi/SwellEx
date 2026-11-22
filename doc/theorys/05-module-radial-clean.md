# 05. 机制 ① `URK`：无增广原型同步与径向幅值核

> ### 论文写作速查卡（机制 ①）
> - **规范中英术语**：**`URK`**（*Unaugmented-Prototype Radial-Norm Kernel*，**无增广原型同步与径向幅值核**）；隶属总体架构 **`CPK-Net`**（*Complex Prototype-Kernel Network*，复值原型核网络），以 **`CPK-Base`** 为退化锚点。
> - **一句话核心机制**：在训练期以**统计隔离双前向**同步无增广干净支持集原型（轮末指数滑动平均保留率 $\alpha_{\mathrm{ema}} = 0.50$），并在单位超球面方向核之外补齐**相干条件门控的截断平方径向幅值核**与**有界局部径向残差通道**，以微弱参数开销恢复超球面投影抹除的跨样本特征能量尺度。
> - **参数增量与核心实证数值**：
>   - **参数增量**：全网仅 **`+70`** 个可训练参数（`SCM`: `168,014 -> 168,084`；`RBD`: `167,774 -> 167,844`）。
>   - **对称 LOO 消融（$\Delta = \mathrm{MAE}_{\mathrm{w/o\,URK}} - \mathrm{MAE}_{\mathrm{Full}}$，正值为正向贡献）**：`100%` 密集支持下稳定有益（`Q1 @ 100%`：`bs=64` **`+3.69 ± 3.32 m`**、`bs=16` **`+1.95 ± 3.70 m`**；`SCM Q1–Q4 bs=16` **`+0.94 ± 0.63 m`**）；`12.5%` 极稀疏支持下显现过约束（剥离 `URK` 后 `SCM Q1–Q4` 在 `bs=16` 降至 **`89.05 ± 4.12 m`**［`-3.00 ± 1.41 m`］，在 `bs=64` 降至 **`90.44 ± 5.76 m`**［`-2.61 ± 1.34 m`］）。
>   - **522 检查点白盒探针定位**：在跨 CPA 反向宽带 `Q4` 的 `[2, 3] km` 远场段，跨航段系统性声级不对称导致径向偏移 $\Delta e_{\mathrm{nn}} \approx -3.06 \sim -3.14$ 在 `100%` 密度下即已潜伏；在 `12.5%`（$N_{\mathrm{tr}}=61$ 且 $w_{\mathrm{ld}}=0$）下邻域径向惩罚饱和至 **`1.422 / 1.415`**（逼近截断上限 $4\gamma_{\mathrm{rad}}$）排斥稀缺真近邻，使 `bs=64` 在 `[2, 3] km` 恶化 **`+23.47 ± 9.12 m`**（`bs=16` 缓解至统计不显著的 **`+5.09 ± 11.44 m`**），与同向窄带 `Q1` 的温和惩罚（`0.379–0.421`）形成鲜明对比。
> - **审稿边界红线（必守）**：
>   1. 标量径向幅值 $u_i$ 是**复残差干流池化特征向量的无校准对数均方根幅值（log-RMS feature norm）**——物理上承载的是受浅海柱面扩展信噪比衰减（$\mathrm{SNR}(r) \propto r^{-1}$）调制的归一化非对角互谱模长与空间相干模态激活能量尺度（随 $\frac{\mathrm{SNR}(r)}{1+\mathrm{SNR}(r)}$ 单调衰减），**严禁表述为未归一化的绝对声压幅值或经过水听器灵敏度绝对校准的物理声压级（SPL, dB re $1\,\mu\mathrm{Pa}$）**；
>   2. 必须如实报告 `URK` 在密集区有益、跨 CPA 极稀疏区存在声级偏移过约束的双刃剑特性，不得隐匿 `12.5%` 消融反转现象。

```mermaid
flowchart TD
    In["原始双流物理表征 (X_dep, X_lag)"] --> Aug["训练期保相频带包络增广 (增益限幅 [0.35, 2.85])"]
    In -. "训练期无梯度 + 统计隔离冻结 (保持训练态批统计, 回滚滑动均值/方差/步数)" .-> CleanEnc["无增广干净编码通路"]

    CleanEnc --> UClean["提取无校准对数 RMS 特征幅值 u_clean (仅此通路更新 mu_u, sigma_u, 动量 0.05)"]
    UClean --> EClean["标准化有界径向基准 e_clean in [-4, 4]"]
    CleanEnc --> ZClean["干净方向/跨频原型 (z_clean, s_clean)"]
    ZClean -. "轮内延迟累积 + 轮末 EMA (alpha = 0.50)" .-> Mem["支持集原型记忆库 M = {(z_j^sup, e_j^sup, s_j^sup, r_tilde_j)}"]
    EClean -. "轮内延迟累积 + 轮末 EMA (alpha = 0.50)" .-> Mem

    Aug --> QEnc["带梯度查询编码通路 (正常更新批归一化与步数 +1)"]
    QEnc --> QFeat["查询特征: 校准模态幅值 h_tilde, 单位方向嵌入 z in S^63, 增广径向坐标 e_i in [-4, 4]"]
    Aug --> Cind["无参三维相干描述符 c_ind = [c_eng, c_spat, c_freq]^T"]

    Cind --> RadGate["相干条件径向门控 gamma_rad(c_ind) = 2 * sigmoid(w_rad^T c_ind + b_rad) in (0, 2)"]
    QFeat --> Kernel["对数空间乘积核: gamma_dir * <z_i, z_j^sup> - gamma_rad * min((e_i - e_j^sup)^2, 4) + CIPK"]
    RadGate --> Kernel
    Mem --> Kernel
    EClean -. "训练批内实时支持集采用干净径向基准" .-> Kernel

    Kernel --> Softmax["留一法屏蔽 + Softmax 核权重 w_ij"]
    Softmax --> Ctx["上下文聚合: r_tilde_nw, z_ctx, e_ctx = sum_j w_ij e_j^sup"]
    Ctx --> DeltaE["截断局部径向残差 Delta_e = clip(e_i - e_ctx, -2.5, 2.5)"]
    QFeat --> ResHead["有界局部残差头 (129 维输入 -> 0.60 * tanh) -> r_tilde_proto"]
    DeltaE --> ResHead
```

---

## 1. 设计动机与水声物理/统计直觉

### 1.1 超球面投影引发的柱面扩展信噪比–相干能量标尺丢失

在浅海波导远场近似下，垂直线列阵（VLA）接收到的声场强度在忽略局部干涉起伏的一阶包络意义上服从柱面扩展与吸收衰减规律：

$$
I(r) \propto \frac{e^{-2\alpha_{\mathrm{att}} r}}{r}\left|\sum_{m} A_m(z_s, z_r)\,e^{\mathrm{j} k_{rm} r}\right|^2
$$

尽管输入前端的单快拍单位 $\ell_2$ 归一化（[分册 01 §1.1](01-base-dual-stream-stem.md)）已显式除掉未知源级与绝对声压幅值（使 `SCM` 零滞后对角迹恒满足 $\operatorname{tr}(\mathbf{C}(f)) \equiv 1$、`RBD` 频列范数恒归一化），但对含加性环境噪声 $\boldsymbol{\epsilon}_s(f)$（噪声方差 $\sigma_\epsilon^2$）的阵元接收快拍 $\mathbf{p}_s(f) = S_s(f)\mathbf{g}(f,r) + \boldsymbol{\epsilon}_s(f)$，阵元域信噪比仍随柱面扩展与吸收近似满足 $\mathrm{SNR}(r) \propto \|\mathbf{g}(f,r)\|_2^2 / \sigma_\epsilon^2 \propto r^{-1}e^{-2\alpha_{\mathrm{att}} r}$。经单快拍单位 $\ell_2$ 归一化后，期望样本协方差矩阵近似分解为：

$$
\mathbb{E}[\mathbf{C}(f)] \approx \frac{\mathrm{SNR}(r)}{1 + \mathrm{SNR}(r)}\,\hat{\mathbf{g}}(f,r)\hat{\mathbf{g}}^{\mathrm{H}}(f,r) + \frac{1}{1 + \mathrm{SNR}(r)}\,\frac{1}{M}\mathbf{I}_M
$$

由此可见，**尽管单位 $\ell_2$ 归一化除掉了绝对声压幅值，但受柱面扩展信噪比衰减（$\mathrm{SNR}(r) \propto r^{-1}$）调制的非对角互谱模长（空间滞后 $l \ge 1$）与空间相干模态激活能量仍随 $\frac{\mathrm{SNR}(r)}{1+\mathrm{SNR}(r)}$ 呈距离单调衰减**。虽然多简正波相干叠加产生的垂直模态干涉结构（即阵元深度与频域上的相对相位与幅度比）是实现无源测距的核心判据，但池化特征的跨样本对数均方根幅值 $u_i$ 所承载的**相干模态激活能量标尺**同样携带关于声源远近的粗粒度单调线索——尤其在窄带离散单频场景（$F = 22$）下，简正波干涉图样在特定距离间隔上容易出现周期性伪模糊峰，全局相干能量标尺有助于抑制跨周期的远近跳变误判。同时，因该衰减因子直接取决于 $\mathrm{SNR}(r) \propto \|\mathbf{g}(f,r)\|_2^2/\sigma_\epsilon^2$，跨 CPA 航段的背景噪声级 $\sigma_\epsilon^2$ 漂移或声源辐射方向性变化会直接造成 $u_i$ 的系统性跨航段偏移，这从水声物理层面预先解释了为何在 `Q4 @ 12.5%` 极稀疏工况下会诱发径向核饱和失配（见 §3.2）。

然而，在退化基座 `CPK-Base` 的原型核检索框架中，复残差干流末端池化得到的非负模态幅值向量 $\mathbf{h}_i \in \mathbb{R}_{>0}^{64}$ 须经含层归一化（LayerNorm）的非线性投影与 $\ell_2$ 单位超球面归一化，映射为单位方向嵌入 $\mathbf{z}_i \in \mathbb{S}^{63}$。这一几何操作对控制方向余弦核的数值尺度与保证排序对比流形的紧致性至关重要，但它在代数上彻底消去了 $\mathbf{h}_i$ 的欧氏模长（即跨样本相干能量幅度坐标），使得两个特征方向相近、但相干能量尺度差异悬殊的观测窗在单位球面上难以区分。

> [!IMPORTANT]
> **物理边界与科学严谨性声明**：本文构造的标量径向坐标 $u_i$ 是**复残差干流池化特征向量 $\mathbf{h}_i \in \mathbb{R}_{>0}^{64}$ 的无校准对数均方根幅值（log-RMS feature norm）**。它在物理机理上承载的是**受浅海柱面扩展信噪比衰减（$\mathrm{SNR}(r) \propto r^{-1}$）调制的非对角互谱模长与空间相干模态激活能量尺度**（随 $\frac{\mathrm{SNR}(r)}{1+\mathrm{SNR}(r)}$ 单调衰减），用于重新捕获被超球面归一化抹除的跨样本特征能量维度；由于输入特征已完成单快拍单位 $\ell_2$ 归一化，且经过前端无参数非线性压缩与四阶段复残差卷积映射，它**并非未归一化的绝对声压幅值，更非经过水听器接收灵敏度、前置放大增益与声源辐射级绝对校准的物理声压级（SPL, dB re $1\,\mu\mathrm{Pa}$）**。也正因如此，当跨 CPA 航段存在背景噪声级 $\sigma_\epsilon^2$ 漂移或拖船辐射方向性差异时，$\mathrm{SNR}(r)$ 发生非距离相关的系统性偏移，进而使 $u_i$ 同步承载这些非距离因素引起的偏移并在 `Q4 @ 12.5%` 导致径向核饱和失配（见 §3.2 白盒探针分析）。

### 1.2 频谱包络增广对支持集原型记忆库的污染与双前向统计冲突

为增强小样本跨最接近点（CPA）泛化能力，`CPK-Net` 在训练期查询通路对前端双流复张量 $(\mathbf{X}_{\mathrm{dep}}, \mathbf{X}_{\mathrm{lag}})$ 施加了保相频带包络混合增广（分段随机频带增益 $\pm 3.5\text{ dB}$ 叠加跨样本对数均方根频谱包络混合，联合实值正增益限幅于 $[0.35, 2.85]$）。这一增广在查询侧有效抑制了模型对单一航段频谱包络的过拟合，却给非参数支持集原型记忆库 $\mathcal{M}$ 带来双重隐患：

1. **增广原型冲刷记忆库几何**：若直接将经过大幅度包络扰动的查询特征写入支持集记忆库，不仅会在轮末指数滑动平均（EMA）中引入系统性方向抖动，更会直接把随机的 $[0.35, 2.85]$ 增益波动混入支持集径向基准坐标 $e_j^{\mathrm{sup}}$，彻底淹没由真实距离变化驱动的温和特征幅值梯度；
2. **朴素双前向破坏归一化统计契约**：若为获取干净原型而简单地对未增广原始流增加一次常规前向，则会触发两类统计冲突：
   - 若在训练态下直接执行两次前向，骨干网络中 24 个复值批归一化/批重归一化层（48 个实值通道实例）的滑动均值、滑动方差及步数计数器会在每个优化步被更新两次，使机制 ④ `SC-BRN` 的 200 步线性预热周期被人为腰斩，并使模块行为与 `URK` 开关产生非正交耦合；同时机制 ② `CIPK` 的跨通道变异系数滑动均值也会被无增广统计二次刷写；
   - 若为避免更新缓冲区而临时将骨干切换至评估态来提取干净原型，则在训练早期（尤其是前 200 步滑动统计尚未收敛时）干净通路会强制采用尚未收敛的全局滑动统计归一化，而同一步的查询通路仍采用当前小批统计 $(\boldsymbol{\mu}_B, \boldsymbol{\sigma}_B)$ 归一化，人为制造支持原型与查询特征之间的系统性尺度错位。

`URK` 通过**训练态批统计一致 + 缓冲区快照冻结回滚**的统计隔离双前向设计，配以**极坐标流形上的截断高斯径向核**与**有界局部径向残差通道**，以仅 `+70` 个可训练参数的极低代价一次性化解了上述三项矛盾。

---

## 2. 数学形式化与理论性质分析

### 2.1 统计隔离双前向与无增广支持集同步

设单批次包含 $B$ 个训练观测窗，经双流物理坐标前端映射为未增广原始双流张量 $(\mathbf{X}_{\mathrm{dep}}^{\mathrm{raw}}, \mathbf{X}_{\mathrm{lag}}^{\mathrm{raw}})$，并经保相频带包络混合增广生成查询双流 $(\mathbf{X}_{\mathrm{dep}}^{\mathrm{aug}}, \mathbf{X}_{\mathrm{lag}}^{\mathrm{aug}})$。在训练期开启 `URK` 时，编码器按严格顺序执行两次分工明确的前向传播：

1. **无增广干净支持通路（无梯度 + 统计隔离）**：
   设骨干中全部实/虚归一化层的运行状态集合为 $\Theta_{\mathrm{stat}} = \{(\boldsymbol{\mu}_{\mathrm{run}}^{(\ell)}, (\boldsymbol{\sigma}_{\mathrm{run}}^{(\ell)})^2, t^{(\ell)})\}_{\ell=1}^{48}$。进入干净通路前，首先冻结全部归一化统计更新标志并保存 $\Theta_{\mathrm{stat}}$ 的精确快照；随后**保持骨干处于训练态**（确保干净通路与同一步查询通路共享完全一致的批内统计量计算模式与 `SC-BRN` 预热截断界），在无梯度模式下输入 $(\mathbf{X}_{\mathrm{dep}}^{\mathrm{raw}}, \mathbf{X}_{\mathrm{lag}}^{\mathrm{raw}})$ 计算干净表征：

   $$
   \bigl(\mathbf{z}_i^{\mathrm{clean}},\; u_i^{\mathrm{clean}},\; \mathbf{s}_i^{\mathrm{clean}}\bigr) = \mathcal{F}_{\mathrm{enc}}^{\mathrm{clean}}\!\left(\mathbf{X}_{\mathrm{dep},i}^{\mathrm{raw}},\; \mathbf{X}_{\mathrm{lag},i}^{\mathrm{raw}}\right)
   $$

   此通路严禁更新机制 ② `CIPK` 的跨通道变异系数滑动均值 $v_{\mathrm{run}}$，仅允许更新 `URK` 自身的径向基准统计 $(\mu_u, \sigma_u)$；离开通路时无条件将 $\Theta_{\mathrm{stat}}$ 恢复至进入前快照。
2. **增广查询通路（带梯度 + 正常统计演进）**：
   以增广双流 $(\mathbf{X}_{\mathrm{dep}}^{\mathrm{aug}}, \mathbf{X}_{\mathrm{lag}}^{\mathrm{aug}})$ 执行常规带梯度前向，产出查询侧校准模态幅值 $\tilde{\mathbf{h}}_i$、单位方向嵌入 $\mathbf{z}_i \in \mathbb{S}^{63}$、增广径向幅值 $u_i^{\mathrm{aug}}$ 与跨频嵌入 $\mathbf{s}_i \in \mathbb{S}^{47}$，并正常推进全部归一化层运行统计与步数计数器（每步精确递增 $t \leftarrow t + 1$）以及 $v_{\mathrm{run}}$。

**支持集记忆库同步与批内非对称鲁棒构造**：
- **轮末 EMA 同步（持久化记忆库 $\mathcal{M}$）**：训练轮内仅按训练样本唯一索引 $j \in \{1,\dots,N_{\mathrm{tr}}\}$ 延迟累积无增广干净表征 $(\mathbf{z}_j^{\mathrm{clean}}, e_j^{\mathrm{clean}}, \mathbf{s}_j^{\mathrm{clean}})$，轮内保持历史记忆库静止以维护跨批次几何平稳性；每轮结束后以本轮观测均值 $(\bar{\mathbf{z}}_j, \bar{e}_j, \bar{\mathbf{s}}_j)$ 更新记忆库——**首轮原型未初始化时直接赋值** $\mathbf{z}_j^{\mathrm{sup}} \leftarrow \bar{\mathbf{z}}_j$、$e_j^{\mathrm{sup}} \leftarrow \bar{e}_j$（与 $\mathbf{s}_j^{\mathrm{sup}} \leftarrow \bar{\mathbf{s}}_j$），**自次轮起执行球面混合再归一化与标量线性 EMA 更新**：

  $$
  \mathbf{z}_j^{\mathrm{sup,new}} = \frac{\alpha_{\mathrm{ema}}\,\mathbf{z}_j^{\mathrm{sup,old}} + (1-\alpha_{\mathrm{ema}})\,\bar{\mathbf{z}}_j}{\left\|\alpha_{\mathrm{ema}}\,\mathbf{z}_j^{\mathrm{sup,old}} + (1-\alpha_{\mathrm{ema}})\,\bar{\mathbf{z}}_j\right\|_2}, \qquad e_j^{\mathrm{sup,new}} = \operatorname{clip}\!\left(\alpha_{\mathrm{ema}}\,e_j^{\mathrm{sup,old}} + (1-\alpha_{\mathrm{ema}})\,\bar{e}_j,\; -4.0,\; 4.0\right)
  $$

  当启用 `URK` 时，由于无增广干净原型的单轮随机方差显著低于增广特征，旧原型保留系数由退化基座 `CPK-Base` 的 $\alpha_{\mathrm{ema}} = 0.30$ 提升至 **$\alpha_{\mathrm{ema}} = 0.50$**，进一步平抑支持集原型轨迹的跨轮抖动。评估期记忆库严格只读，不读取同批测试样本信息、不更新任何统计量，满足严格的单样本置换不变性与批切分无关性。
- **训练批内支持–查询非对称径向设计**：在每个训练步的混合支持集（当前批 $B$ 个实时样本与历史记忆库中无放回 75% 子采样的冻结原型拼接，辅以留一法自匹配屏蔽）中，当前批样本作为支持原型时，方向嵌入与跨频嵌入采用带梯度的查询通路表征 $(\mathbf{z}_j, \mathbf{s}_j)$ 以保持批内情景端到端可微性，但**支持侧径向坐标显式替换为无增广干净基准 $e_j^{\mathrm{clean}}$**，而**查询侧径向坐标保留增广后的 $e_i^{\mathrm{aug}}$**。这种非对称设计具有双重统计意义：（a）避免增广增益污染支持集的参考能量标尺；（b）在查询侧引入合法的包络幅值扰动，迫使径向门控与局部残差头学会对真实海洋环境中的合理谱包络波动保持稳健。

### 2.2 无校准对数均方根幅值 $u_i$ 与干净统计标准化坐标 $e_i$

记复残差干流末端双流拼接并逐点取模后经全局二维均值池化得到的非负模态幅值向量为 $\mathbf{h}_i \in \mathbb{R}_{>0}^{4C}$（默认 $C = 16$，$4C = 64$）。定义标量无校准对数均方根特征幅值（log-RMS feature norm）：

$$
u_i = \frac{1}{2}\ln\!\left(\frac{1}{64}\sum_{d=1}^{64} h_{i,d}^2 + 10^{-8}\right)
$$

在训练期无增广干净通路上，维护标量运行均值 $\mu_u$ 与运行标准差 $\sigma_u$（初值分别为 $0$ 与 $1$）：
- 首个训练批直接以批内干净均值 $\mu_{u,B} = \frac{1}{B}\sum_{i=1}^{B} u_i^{\mathrm{clean}}$ 初始化 $\mu_u$；当 $B > 1$ 时以带下界保护的总体标准差 $\sigma_{u,B} = \max\!\left(\sqrt{\frac{1}{B}\sum_{i=1}^B (u_i^{\mathrm{clean}} - \mu_{u,B})^2 + 10^{-6}},\; 10^{-3}\right)$ 初始化 $\sigma_u$；
- 后续所有训练批均以动量 $\beta_u = 0.05$ 在干净通路上单向平滑更新：

  $$
  \mu_u \leftarrow (1 - 0.05)\,\mu_u + 0.05\,\mu_{u,B}, \qquad \sigma_u \leftarrow (1 - 0.05)\,\sigma_u + 0.05\,\sigma_{u,B}\quad (B > 1)
  $$

对任意查询或支持样本（训练或评估期），标准化有界径向坐标定义为：

$$
e_i = \operatorname{clip}\!\left(\frac{u_i - \mu_u}{\sigma_u + 10^{-4}},\; -4.0,\; 4.0\right) \in [-4, 4]
$$

裁剪区间 $[-4, 4]$ 覆盖均值上下 4 倍标准差的正常水声能量动态范围，同时防止偶发强瞬态干扰（如近场船舶噪声脉冲）在后续平方核项中产生数值溢出。

### 2.3 相干条件径向门控与指数族乘积高斯核解释

依托前端滞后流 $\mathbf{X}_{\mathrm{lag}}$ 提取的无梯度三维物理相干描述符 $\mathbf{c}_{\mathrm{ind},i} = [c_{\mathrm{eng},i}, c_{\mathrm{spat},i}, c_{\mathrm{freq},i}]^\top \in \mathbb{R}^3$（分别表示有界宽带对数总能量、跨阵元空间相干度与相邻频点相位相干度），`URK` 通过单层线性门控输出非负、有界的条件径向惩罚权重：

$$
\gamma_{\mathrm{rad}}(\mathbf{c}_{\mathrm{ind},i}) = 2\,\sigma\!\left(\mathbf{w}_{\mathrm{rad}}^\top \mathbf{c}_{\mathrm{ind},i} + b_{\mathrm{rad}}\right) \in (0, 2)
$$

门控参数采用**保守温和初始化**：$\mathbf{w}_{\mathrm{rad}} = \mathbf{0} \in \mathbb{R}^3$，$b_{\mathrm{rad}} = -1.5$，对应初始权重 $\gamma_{\mathrm{rad},0} = 2\sigma(-1.5) \approx 0.3649$。这样模型在训练起点近似忠实于方向流形检索，仅随反向梯度在必要时上调或下调径向约束强度。

查询样本 $i$ 与支持原型 $j$ 之间的径向核对数惩罚项定义为：

$$
\ell_{ij}^{\mathrm{rad}} = -\gamma_{\mathrm{rad}}(\mathbf{c}_{\mathrm{ind},i})\,\min\!\left(\left(e_i - e_j^{\mathrm{sup}}\right)^2,\; 4.0\right)
$$

将其叠加到主干方向核对数得分 $\gamma_{\mathrm{dir}}\langle\mathbf{z}_i, \mathbf{z}_j^{\mathrm{sup}}\rangle$（以及可选机制 ② 跨频干涉项）后经 softmax 归一化，得到核注意力权重：

$$
w_{ij} \propto K_{\mathrm{dir}}(i, j)\cdot K_{\mathrm{rad}}(i, j)\cdot K_{\mathrm{cf}}(i, j)^{\mathbf{1}_{\mathrm{CIPK}}\psi(\mathbf{c}_{\mathrm{ind},i})}
$$

其中

$$
K_{\mathrm{dir}}(i, j) = \exp\!\left(\gamma_{\mathrm{dir}}\langle\mathbf{z}_i, \mathbf{z}_j^{\mathrm{sup}}\rangle\right), \qquad K_{\mathrm{rad}}(i, j) = \exp\!\left(-\gamma_{\mathrm{rad}}(\mathbf{c}_{\mathrm{ind},i})\,\min\!\left((e_i - e_j^{\mathrm{sup}})^2,\; 4.0\right)\right)
$$

**理论几何性质（极坐标局部正则 Bregman 散度与有界鲁棒截断乘积核）**：
1. **球面–径向正交分解**：因 $\|\mathbf{z}_i\|_2 = \|\mathbf{z}_j^{\mathrm{sup}}\|_2 = 1$，方向内积严格满足 $\langle\mathbf{z}_i, \mathbf{z}_j^{\mathrm{sup}}\rangle = 1 - \frac{1}{2}\|\mathbf{z}_i - \mathbf{z}_j^{\mathrm{sup}}\|_2^2$，故 $K_{\mathrm{dir}}(i, j)$ 对应单位超球面 $\mathbb{S}^{63}$ 上的 von Mises–Fisher 指数族密度；而 $K_{\mathrm{rad}}(i, j)$ 的截断二次惩罚 $\min\!\bigl((e_i - e_j^{\mathrm{sup}})^2, 4.0\bigr)$ **在未饱和主工作区 $|e_i - e_j^{\mathrm{sup}}| \le 2$ 内局部对应一维平方欧氏 Bregman 散度（即方差为 $(2\gamma_{\mathrm{rad}})^{-1}$ 的一维高斯指数族密度因子），在 $|e_i - e_j^{\mathrm{sup}}| > 2$ 处施加有界鲁棒截断（此时函数不再全局凸，以防极端离群值导致梯度锁死）**。两者相乘在直积流形 $\mathbb{S}^{63} \times [-4, 4]$ 的未饱和主工作区内对应基于正则 Bregman 散度的软混合密度估计（cf. Snell et al., 2017, Sec. 2.3, Eq. (3)–(6)），并在大偏移离群区提供有界鲁棒保护。
2. **截断安全阀的有界性**：将 $(e_i - e_j^{\mathrm{sup}})^2$ 截断于上界 $4.0$（对应 $|e_i - e_j^{\mathrm{sup}}| \ge 2.0$ 即两倍训练标准差以外），确保任意一对查询–原型之间的径向对数惩罚严格有界于 $[0, 4\gamma_{\mathrm{rad}}(\mathbf{c}_{\mathrm{ind},i})] \subset [0, 8)$。当 $|e_i - e_j^{\mathrm{sup}}| > 2$ 时，关于 $e_i$ 的惩罚梯度自然归零，既避免了跨航段离群声级导致对数权重趋于 $-\infty$ 引发梯度锁死，也使方向核与跨频核在极端声级偏移下保留纠偏余地。但正如 §3.2 所证实的，当支持集极度稀疏时，即便截断在 $\approx 1.42$ logit 上界，仍足以将稀缺真近邻的相对权重压缩约 $e^{-1.42} \approx 0.24\times$，成为稀疏过约束的数学根源。

### 2.4 有界局部径向残差通道与参数增量精确核对

纯 Nadaraya–Watson 核回归 $\hat{\tilde{r}}_{\mathrm{nw},i} = \sum_j w_{ij}\tilde{r}_j$ 的输出严格落于支持集标签的凸包 $[\min_j \tilde{r}_j, \max_j \tilde{r}_j]$ 内部，在航迹近场与远场端点天然存在单侧支撑导致的向心收缩偏置。`URK` 将核注意力加权聚合的上下文径向基准 $e_{\mathrm{ctx},i} = \sum_j w_{ij} e_j^{\mathrm{sup}}$ 与查询径向坐标 $e_i$ 相减并裁剪，构造局部径向残差标量：

$$
\Delta e_i = \operatorname{clip}\!\left(e_i - e_{\mathrm{ctx},i},\; -2.5,\; 2.5\right) \in [-2.5, 2.5]
$$

将其与校准模态幅值向量 $\tilde{\mathbf{h}}_i \in \mathbb{R}^{64}$ 及方向残差 $\mathbf{z}_i - \mathbf{z}_{\mathrm{ctx},i} \in \mathbb{R}^{64}$（$\mathbf{z}_{\mathrm{ctx},i} = \sum_j w_{ij}\mathbf{z}_j^{\mathrm{sup}}$）拼接为 129 维特征向量输入有界局部残差头（依次经 129 维层归一化、`129 -> 64` 线性映射、`SiLU` 激活、失活率 $0.15$ 的随机失活与 `64 -> 1` 线性映射），经双曲正切限幅叠加至核插值输出：

$$
\hat{\tilde{r}}_{\mathrm{proto},i} = \hat{\tilde{r}}_{\mathrm{nw},i} + 0.60\,\tanh\!\left(f_{\mathrm{res}}\!\left([\tilde{\mathbf{h}}_i,\; \mathbf{z}_i - \mathbf{z}_{\mathrm{ctx},i},\; \Delta e_i]\right)\right)
$$

当查询样本位于支持集最远端之外（或最远支持邻域外侧）时，若其径向特征幅值低于邻域质心（$\Delta e_i < 0$），局部残差头即可获得与距离外推方向一致的显式标量信号，同时 $0.60\sigma_r$ 的双曲正切硬界保证外推永不发散。

**参数增量精确核算**：启用 `URK` 仅新增两处极轻量级参数——相干条件径向门控线性层（$3 \times 1 + 1 = 4$）以及局部残差头输入维度由 $128 \to 129$ 引起的首层层归一化增量（$+2$）与首层全连接增量（$1 \times 64 = +64$），**总参数增量精确为 `+70`**（仅占完整 `CPK-Net` `168,084` 参数的 $0.042\%$）。

---

## 3. 白盒机理验证与适用边界（专题 06–09 全闭环）

### 3.1 `bs=16` 与 `bs=64` 对称 LOO 正交消融：跨批量一致的密度分化

在 SwellEx-96 Event S5 跨 CPA 基准的五个代表性象限（`Q1`/`Q2`: 窄带 22 频 `1s` SCM 正/反向；`Q3`/`Q4`: 宽带 64 频 `17×1s` SCM 正/反向；`Q5`: 窄带 22 频 `1s` RBD 正向；均为 3 随机种子均值 $\pm$ 无偏标准差）上，对 `URK` 实施 `bs=16` 与 `bs=64` 完全对称的留一法剥离消融（$\Delta_{\mathrm{LOO}} = \mathrm{MAE}(\text{w/o URK}) - \mathrm{MAE}(\text{Full})$，正值表示 `URK` 降低误差，负值表示剥离 `URK` 更优）：

| 评测范围 / 象限 | 密度 | `CPK-Net` (`bs=16`) | `w/o URK` (`bs=16`) | $\Delta_{\mathrm{LOO}}$ (`bs=16`) | `CPK-Net` (`bs=64`) | `w/o URK` (`bs=64`) | $\Delta_{\mathrm{LOO}}$ (`bs=64`) | 机理判定 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| **`SCM Q1–Q4`** | `100%` | `80.17 ± 0.66` | `81.12 ± 0.11` | **`+0.94 ± 0.63`** | `82.76 ± 1.88` | `82.52 ± 1.46` | `-0.24 ± 2.79` | 密集支持小批正向微益 |
| **`All Q1–Q5`** | `100%` | `83.22 ± 1.12` | `83.97 ± 0.45` | `+0.75 ± 0.72` | `85.99 ± 2.17` | `86.02 ± 1.69` | `+0.03 ± 2.26` | 密集支持中性偏益 |
| `Q1`（窄带正向 SCM） | `100%` | `90.51 ± 3.97` | `92.47 ± 1.47` | **`+1.95 ± 3.70`** | `91.81 ± 2.61` | `95.50 ± 1.96` | **`+3.69 ± 3.32`** | **同向稳定声级显著受益** |
| `Q2`（窄带反向 SCM） | `100%` | `106.91 ± 2.68` | `108.00 ± 2.55` | `+1.09 ± 0.54` | `111.33 ± 3.36` | `110.42 ± 1.34` | `-0.91 ± 4.69` | `bs=16` 下稳定正向 |
| `Q4`（宽带反向 SCM） | `100%` | `53.10 ± 3.51` | `54.27 ± 1.19` | `+1.18 ± 2.56` | `54.87 ± 6.95` | `53.71 ± 3.87` | `-1.15 ± 8.77` | 密集支持下未显现危害 |
| `Q5`（窄带正向 RBD） | `100%` | `95.39 ± 4.08` | `95.37 ± 2.32` | `-0.02 ± 2.59` | `98.93 ± 6.03` | `100.01 ± 2.90` | `+1.08 ± 3.19` | 密集正向微益至中性 |
| **`SCM Q1–Q4`** | `12.5%` | `92.05 ± 2.88` | **`89.05 ± 4.12`** | **`-3.00 ± 1.41`** | `93.05 ± 6.40` | **`90.44 ± 5.76`** | **`-2.61 ± 1.34`** | **极稀疏跨批量一致过约束** |
| **`All Q1–Q5`** | `12.5%` | `95.99 ± 3.35` | **`94.05 ± 3.77`** | **`-1.94 ± 1.14`** | `97.24 ± 6.66` | **`94.66 ± 5.26`** | **`-2.58 ± 1.41`** | 同向复现稀疏过约束 |
| `Q3`（宽带正向 SCM） | `12.5%` | `79.38 ± 2.65` | `71.31 ± 6.77` | `-8.07 ± 9.39` | `80.91 ± 3.31` | `79.10 ± 7.74` | `-1.80 ± 6.27` | 稀疏支持下排斥近邻 |
| `Q4`（宽带反向 SCM） | `12.5%` | `73.51 ± 6.47` | `70.54 ± 7.88` | **`-2.97 ± 5.33`** | `78.89 ± 18.27` | **`69.52 ± 11.81`** | **`-9.36 ± 6.48`** | **跨 CPA 声级不对称过约束核心** |

对称消融揭示了一个高度一致、不受批大小假象混淆的规律：**`URK` 在 `100%` 密集支持域整体正向有益（尤其在窄带单频正向 `Q1` 上双批量均降错 `1.95–3.69 m`），但在 `12.5%` 极稀疏支持域（仅 `61–81` 个训练窗）跨批量一致发生过约束（剥离后 `SCM Q1–Q4` 分别进一步改善至 `89.05 m`［`bs=16`］与 `90.44 m`［`bs=64`］）**。

### 3.2 522 检查点纯推理白盒探针：跨 CPA 声级不对称的完整因果链

为从机理层面定位 `URK` 在 `100%` 与 `12.5%` 发生方向反转的真正原因，在零重训前提下对跨专题全部 `522` 个已训检查点执行纯推理白盒探针（验证预测比特级一致、且测试查询窗与训练支持记忆窗零源航段重叠）。定义逐对误差变化 $\Delta\mathrm{MAE}_{\mathrm{URK}} = \mathrm{MAE}(\text{Full}) - \mathrm{MAE}(\text{w/o URK})$（负值表示启用 `URK` 改善，正值表示恶化），并直接观测每个测试样本与真实距离最近邻支持原型之间的径向坐标差 $\Delta e_{\mathrm{nn}} = e_i - e_{\mathrm{nn}}^{\mathrm{sup}}$，以及施加在真实距离 $\pm 100\text{ m}$ 邻域内支持原型与最近邻支持原型上的二次径向惩罚值 $\mathcal{P}_{\mathrm{rad},\pm 100\mathrm{m}}$ 与 $\mathcal{P}_{\mathrm{rad,nn}}$：

| 对比组 | 总体 $\Delta\mathrm{MAE}_{\mathrm{URK}}$ | 总体 $\Delta e_{\mathrm{nn}}$ | 总体 $\mathcal{P}_{\mathrm{rad},\pm 100\mathrm{m}}$ | 关键距离区间 | 该区间 $\Delta\mathrm{MAE}_{\mathrm{URK}}$ | 该区间 $\Delta e_{\mathrm{nn}}$ | 该区间 $\mathcal{P}_{\mathrm{rad},\pm 100\mathrm{m}}$（$\mathcal{P}_{\mathrm{rad,nn}}$） |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `Q4 @ 100% bs=64` | `+1.15 ± 8.77 m` | `-2.249 ± 0.399` | `1.102 ± 0.117` | `[2, 3] km` | `-0.56 ± 24.36 m` | **`-3.061 ± 0.389`** | `1.366 ± 0.042` (`1.368`) |
| `Q4 @ 100% bs=16` | `-1.18 ± 2.56 m` | `-2.259 ± 0.512` | `1.022 ± 0.145` | `[2, 3] km` | `-13.20 ± 22.96 m` | **`-3.142 ± 0.589`** | `1.268 ± 0.058` (`1.278`) |
| `Q4 @ 12.5% bs=64` | `+9.36 ± 6.48 m` | `-2.146 ± 0.318` | `1.114 ± 0.090` | `[2, 3] km` | **`+23.47 ± 9.12 m`** | **`-3.091 ± 0.312`** | **`1.422 ± 0.037`** (`1.419`) |
| `Q4 @ 12.5% bs=16` | `+2.97 ± 5.33 m` | `-2.050 ± 0.256` | `1.065 ± 0.070` | `[2, 3] km` | **`+5.09 ± 11.44 m`** | **`-2.986 ± 0.207`** | **`1.415 ± 0.007`** (`1.411`) |
| `Q1 @ 100% bs=64` | **`-3.69 ± 3.32 m`** | `-0.289 ± 0.057` | `0.401 ± 0.022` | `[1, 2) km` | **`-6.44 ± 3.93 m`** | `-0.199 ± 0.057` | `0.387 ± 0.025` (`0.352`) |
| `Q1 @ 100% bs=16` | **`-1.95 ± 3.70 m`** | `-0.412 ± 0.169` | `0.379 ± 0.108` | `[1, 2) km` | `-2.88 ± 3.17 m` | `-0.311 ± 0.211` | `0.353 ± 0.123` (`0.330`) |
| `Q1 @ 12.5% bs=64 / 16` | `-0.53 / +1.55 m` | `+0.197 / +0.047` | `0.398 / 0.421` | — | — | — | — |

白盒探针完整闭合了“**跨 CPA 声级不对称 $\times$ 支持集稀疏度**”的二阶交互因果链：
1. **稳定同向工况下的正面抑噪作用（`Q1`）**：在同向窄带 `Q1` 上，无论 `100%` 还是 `12.5%`，测试查询与真实近邻支持原型之间的特征幅值高度对齐（$|\Delta e_{\mathrm{nn}}| \le 0.41$），邻域径向惩罚保持在温和水平（$\mathcal{P}_{\mathrm{rad},\pm 100\mathrm{m}} \approx 0.379\text{–}0.421$）。这种适度的二次径向约束滤除了方向偶然相似但幅值悬殊的异距离伪近邻，在 `Q1 @ 100%` 带来 `-1.95` 至 `-3.69 m` 的整体降错（`[1, 2) km` 中远段高达 `-6.44 ± 3.93 m`）。
2. **跨 CPA 声级与信噪比不对称的潜伏期（`Q4 @ 100%`）**：在 `Q4`（远离航段训练、接近航段测试）的 `[2, 3] km` 远场区间，受拖船辐射方向性（船艏/船艉声级非对称）、水深微坡变化与背景噪声级 $\sigma_\epsilon^2$ 漂移引起的跨航段 $\mathrm{SNR}(r)$ 偏移共同影响，**早在 `100%` 密集支持下即已存在剧烈的径向偏移 $\Delta e_{\mathrm{nn}} = -3.061$（`bs=64`）/ $-3.142$（`bs=16`）**，对应 $\mathcal{P}_{\mathrm{rad},\pm 100\mathrm{m}} = 1.366 / 1.268$。但在 `100%` 下，一方面训练支持集多达 `480` 个原型（真距离邻域样本密集，方向核与跨频核同相峰足够尖锐），另一方面机制 ③ `GHLD` 处于激活状态（$w_{\mathrm{ld}} \approx 0.25$）提供独立参数化兜底，因此该偏移未引发精度恶化（反在 `bs=16` 录得 `-13.20 ± 22.96 m` 均值收益）。
3. **稀疏孤立条件下的近邻错杀（`Q4 @ 12.5%`）**：当训练支持集抽稀至仅 `61` 个观测窗且机制 ③ `GHLD` 因 $\rho_{\mathrm{sup}} = 0$ 自动关闭（$w_{\mathrm{ld}} = 0$）时，`[2, 3] km` 区间仅存寥寥数个真实同距离支持原型。此时 $\Delta e_{\mathrm{nn}} \approx -3.0$ 触发截断上限（$(e_i - e_j^{\mathrm{sup}})^2 = 4.0$），邻域径向惩罚饱和至 **`1.422 ± 0.037`**（`bs=64`）与 **`1.415 ± 0.007`**（`bs=16`），等效将真实近邻的核权重压低至无惩罚时的约 $e^{-1.42} \approx 24\%$，而部分非真近邻却因幅值偶然接近查询样本而逃过惩罚，导致 `bs=64` 在 `[2, 3] km` 区间恶化 **`+23.47 ± 9.12 m`**；采用 `bs=16` 配合机制 ④ `SC-BRN` 使方向与跨频核更充分收敛后，该恶化被大幅缓解至统计不显著的 **`+5.09 ± 11.44 m`**。
4. **密集工况下的协同旁瓣压制（专题 09 逐槽因子验证）**：在 `Q4 @ 100%, bs=16`（480 支持槽）的 5 个代表性跨区查询（Near/Mid/Far）逐支持槽乘积核因子分解中，实测 $\gamma_{\mathrm{rad}} \in [0.3531, 0.3539]$（平稳贴近初始温和先验 `0.3649`），在真值距离邻域外有效压低了方向核与跨频核的远端伪旁瓣，协同将有效支持度聚焦至 $N_{\mathrm{eff}} = 56.5\text{–}93.0 / 480$。

### 3.3 适用边界与未来演进方向

综合上述闭环实证，可明确 `URK` 的工程适用边界与三种理论改进方向：
- **适用边界**：`URK` 在训练–测试声源辐射特性相对一致、或支持集密度较高（$\ge 50\%$）的工况下具有极佳的性价比（`+70` 参数即带来窄带抑噪与远端旁瓣压制）；但在**跨航向/跨辐射级偏移且支持集极度稀疏（$N_{\mathrm{tr}} < 100$）**的工况下，固定非零的二次径向惩罚存在近邻错杀风险。
- **未来理论改进方向**：
  1. **样本量自适应径向门控退火**：借鉴机制 ③ `GHLD` 的支持集密度先验 $\rho_{\mathrm{sup}} \in [0, 1]$，将径向惩罚权重修正为 $\tilde{\gamma}_{\mathrm{rad}} = \rho_{\mathrm{sup}}^{\kappa}\,\gamma_{\mathrm{rad}}(\mathbf{c}_{\mathrm{ind}})$（$\kappa > 0$），在极稀疏支持集下自动收缩径向约束、避免错杀稀缺真近邻；
  2. **航段级无监督去均值对齐**：在支持连续观测流的部署场景下，对测试航段（或滑动时间窗）的特征对数均方根幅值 $u_i$ 执行在线分位数或均值对齐，剥离由声源辐射方向性/环境背景噪声差异导致的加性常数偏移，仅保留航段内的相对扩展梯度；
  3. **重尾鲁棒径向核替换**：用对大偏移呈现对数渐近增长的 Cauchy/Student-$t$ 径向核 $-\gamma_{\mathrm{rad}}\ln\bigl(1 + (e_i - e_j^{\mathrm{sup}})^2 / \nu\bigr)$ 替代截断平方核，在保持近邻灵敏度的同时显著柔化跨 CPA 偏移区间的权重压制斜率。

---

## 4. 与既有文献的本质差异对照与规范参考文献

| 对比维度 | 经典非参数度量学习（Vinyals et al., 2016; Snell et al., 2017） | 连续回归对比表征（Zha et al., 2023; Zhao et al., 2026） | 本文机制 ① **`URK`** |
| :--- | :--- | :--- | :--- |
| **嵌入空间几何** | 纯欧氏空间或单一单位超球面余弦空间（方向与幅值混叠或完全舍弃幅值） | Zha et al. 主用负欧氏距离；Zhao et al. 使用欧氏度量配合离散阈值 | **极坐标直积流形 $\mathbb{S}^{63} \times [-4, 4]$**：方向余弦核与截断高斯径向幅值核在指数空间正交相乘，兼顾球面紧致性与能量扩展单调性 |
| **增广下的原型同步机制** | 情景式小样本分类直接以前向样本作为支持集，无跨轮增广–干净分离与归一化统计冲突处理 | 无持久化非参数支持记忆库，仅在批内或双视图上计算对比损失 | **训练态一致的统计隔离双前向**：保持批统计模式一致并冻结/回滚 48 个实/虚归一化运行状态，轮末以 $\alpha_{\mathrm{ema}} = 0.50$ 同步干净原型，批内实行“支持干净、查询增广”非对称鲁棒耦合 |
| **边界收缩修正** | Nadaraya–Watson 凸组合严格受限于支持集标签凸包，无显式局部残差补偿 | 依赖末端全连接回归头外推，极稀疏下易向均值塌缩或剧烈震荡 | 结合上下文径向残差 $\Delta e_i \in [-2.5, 2.5]$ 与 $0.60\tanh(\cdot)$ 有界局部残差头，在零发散安全阀内提供一阶外推指向 |
| **物理局限透明度** | 面向视觉类别分类，不涉及声学辐射级跨航段偏移 | 未拆解无校准特征幅值在跨 CPA 极稀疏下的近邻排斥机理 | 通过 522 检查点白盒探针显式揭示跨 CPA 远场声级偏移与稀疏度交互的近邻错杀机理，严守“无校准特征范数 $\neq$ 物理 SPL”边界 |

### 规范参考文献

1. **Snell, J., Swersky, K., & Zemel, R. (2017).** Prototypical networks for few-shot learning. *Advances in Neural Information Processing Systems (NeurIPS)*, `arXiv:1703.05175v2`. 本地 PDF：[Prototypical Networks for Few-shot Learning.pdf](../papers_reference/architecture_papers/Prototypical%20Networks%20for%20Few-shot%20Learning.pdf)（重点核对 Section 2.2, Eq. (1)–(2), p. 2；Section 2.3 正则 Bregman 散度与指数族密度对应分析, Eq. (3)–(6), p. 3；Section 2.4, Eq. (7)–(8), p. 4）.
2. **Vinyals, O., Blundell, C., Lillicrap, T., Kavukcuoglu, K., & Wierstra, D. (2016).** Matching networks for one shot learning. *Advances in Neural Information Processing Systems (NeurIPS)*, `arXiv:1606.04080v2`. 本地 PDF：[Matching Networks for One Shot Learning.pdf](../papers_reference/architecture_papers/Matching%20Networks%20for%20One%20Shot%20Learning.pdf)（重点核对 Section 2.1, Eq. (1), p. 3；Section 2.1.1–2.2 情景支持–查询训练原则, Eq. (2), pp. 3–4；Section 5 支持集扩展讨论, p. 8）.
3. **Ioffe, S. (2017).** Batch renormalization: Towards reducing minibatch dependence in batch-normalized models. *Advances in Neural Information Processing Systems (NeurIPS)*, `arXiv:1702.03275v2`. 本地 PDF：[Batch Renormalization Towards Reducing Minibatch Dependence in Batch-Normalized Models.pdf](../papers_reference/architecture_papers/Batch%20Renormalization%20Towards%20Reducing%20Minibatch%20Dependence%20in%20Batch-Normalized%20Models.pdf)（重点核对 Section 2–3 训练–推理统计失配与预热调度机理, Algorithm 1, pp. 2–4；说明双前向统计隔离对保持 200 步预热节奏的必要性）.
4. **Zha, K., Cao, P., Son, J., Yang, Y., & Katabi, D. (2023).** Rank-N-Contrast: Learning continuous representations for regression. *Advances in Neural Information Processing Systems (NeurIPS 2023)*, `arXiv:2210.01189v2`. 本地 PDF：[Rank-N-Contrast Learning Continuous Representations for Regression.pdf](../papers_reference/architecture_papers/Rank-N-Contrast%20Learning%20Continuous%20Representations%20for%20Regression.pdf)（重点核对 Section 3, Eq. (1)–(3), pp. 3–4；Section 4, Definition 1 & Theorems 1–3, pp. 4–5）.
5. **Zhao, J., Qin, Z., Ma, B., Lan, W., Liu, B., & Pang, S. (2026).** MTCL-Net: A multi-task contrastive learning network for underwater acoustic source ranging. *Remote Sensing*, 18(9), 1343. DOI: `10.3390/rs18091343`. 本地 PDF：[MTCL-Net A multi-task contrastive learning network for underwater acoustic source ranging.pdf](../papers_reference/architecture_papers/MTCL-Net%20A%20multi-task%20contrastive%20learning%20network%20for%20underwater%20acoustic%20source%20ranging.pdf)（重点核对 Section 3.2.2 距离边界单侧相邻样本支持缺失分析, p. 13）.
6. **Nadaraya, E. A. (1964).** On estimating regression. *Theory of Probability and Its Applications*, 9(1), 141–142.（未附本地 PDF）.
7. **Watson, G. S. (1964).** Smooth regression analysis. *Sankhyā: The Indian Journal of Statistics, Series A*, 26(4), 359–372.（未附本地 PDF）.

---

实现源码、变量名与审计账本映射见 [工程实现与审计溯源总表](traceability.md)。
