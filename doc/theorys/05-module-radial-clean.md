# 05. 机制 ① `URK`：无增广原型同步与径向幅值核

> ### 论文写作速查卡（机制 ①）
> - **规范中英术语**：**`URK`**（*Unaugmented-Prototype Radial-Norm Kernel*，**无增广原型同步与径向幅值惩罚**）；隶属总体架构 **`CPK-Net`**（*Complex Prototype-Kernel Network*，复值原型核网络），以 **`CPK-Base`** 为退化锚点。
> - **一句话核心机制**：在训练期以**统计隔离双前向**避免将当前步谱增广输入直接写入支持集原型（轮末指数滑动平均保留率 $\alpha_{\mathrm{ema}} = 0.50$），并在单位超球面方向核之外补齐**相干条件门控的查询条件化截断平方径向惩罚**与**有界局部径向残差通道**，以微弱参数开销保留超球面投影舍弃的跨样本学习特征幅值尺度。
> - **参数增量与核心实证数值**：
>   - **参数增量**：全网仅 **`+70`** 个可训练参数（`SCM`: `168,014 -> 168,084`；`RBD`: `167,774 -> 167,844`）。
>   - **对称 LOO 消融（$\Delta = \mathrm{MAE}_{\mathrm{w/o\,URK}} - \mathrm{MAE}_{\mathrm{Full}}$，正值为正向贡献）**：`100%` 满密度下**不支持跨批量稳定受益**——`Q1 @ 100%` 仅呈局部均值改善趋势（`bs=64` **`+3.69 ± 3.32 m`**、`bs=16` **`+1.95 ± 3.70 m`**），而 `SCM Q1–Q4, bs=64, 100%` 宏平均 LOO 为 **`-0.24 ± 2.79 m`**（`bs=16` 为 `+0.94 ± 0.63 m`）；`12.5%` 极稀疏档（仅 `61–81` 个训练窗，验证选模仍用 `140` 或 `160` 窗）下跨批量一致显现过约束（剥离 `URK` 后 `SCM Q1–Q4` 在 `bs=16` 降至 **`89.05 ± 4.12 m`**［`-3.00 ± 1.41 m`］，在 `bs=64` 降至 **`90.44 ± 5.76 m`**［`-2.61 ± 1.34 m`］）。
>   - **522 检查点（`252 Full + 270 消融`，专题 06–08）白盒探针观测**：在反向宽带 `Q4` 的 `[2, 3] km` 远距段，探针观测到学习特征径向偏移 $\Delta e_{\mathrm{nn}} \approx -3.06 \sim -3.14$ 在 `100%` 密度下即已存在；在 `12.5%`（$N_{\mathrm{tr}}=61$ 且 $w_{\mathrm{ld}}=0$）下，**`±100 m` 邻域均值惩罚（$\mathcal{P}_{\mathrm{rad},\pm 100\mathrm{m}}$）**升至 **`1.422 / 1.415`**（对应**最近原型惩罚 $\mathcal{P}_{\mathrm{rad,nn}}$** 为 **`1.419 / 1.411`**，逼近截断上限 $4\gamma_{\mathrm{rad}}$），并伴随 `[2, 3] km` 远距误差在 `bs=64` 恶化 **`+23.47 ± 9.12 m`**（`bs=16` 为统计不显著的 **`+5.09 ± 11.44 m`**），与正向窄带 `Q1` 的温和邻域惩罚（`0.379–0.421`）形成对比。探针未分别测量或干预投射器方向性、水深或背景噪声，不能据此证明拖船艏艉辐射是偏移成因。
> - **审稿边界红线（必守）**：
>   1. 标量径向幅值 $u_i$ 是**非线性复残差编码器池化特征向量的无校准对数均方根幅值（log-RMS）**，现有实现**未施加任何距离单调性约束**，也绝非未归一化绝对声压或校准声压级（SPL, dB re $1\,\mu\mathrm{Pa}$）；柱面扩展并不保证经逐快拍归一化后的非对角互谱或深层特征幅值随距离单调衰减，“相对幅值与径向匹配提供辅助线索”须定位为**设计假说**并结合探针观测报告；
>   2. 必须如实报告 `SCM Q1–Q4, bs=64, 100%`（`-0.24 ± 2.79 m`）不支持满密度跨批量稳定受益、`12.5%` 跨批量一致存在过约束，且 `Q4` 探针仅确立“学习特征径向偏移—邻域惩罚上升—远距误差升高”的观测关联，未证实具体声源或水文物理成因。

```mermaid
flowchart TD
    In["原始双流物理表征 (X_dep, X_lag)"] --> Aug["训练期保相特征幅值增广 (增益限幅 [0.35, 2.85])"]
    In -. "训练态无梯度 (BRN 冻结统计, 标准 BN 暂更新后恢复, CIPK Dropout 照常执行)" .-> CleanEnc["无增广干净编码通路"]

    CleanEnc --> UClean["提取无校准对数 RMS 特征幅值 u_clean (仅此通路更新 mu_u, sigma_u, 动量 0.05)"]
    UClean --> EClean["标准化有界径向基准 e_clean in [-4, 4]"]
    CleanEnc --> ZClean["干净方向/跨频原型 (z_clean, s_clean)"]
    ZClean -. "轮内延迟累积; 首次有效槽直接写入重归一化均值, 后续轮末 EMA (alpha = 0.50)" .-> Mem["支持集原型记忆库 M = {(z_j^sup, e_j^sup, s_j^sup, r_tilde_j, v_j)}"]
    EClean -. "轮内延迟累积; 首次有效槽直接写入标量均值, 后续轮末 EMA (alpha = 0.50)" .-> Mem

    Aug --> QEnc["带梯度查询编码通路 (正常更新批归一化统计与步数; 共享主干权重仍受增广训练塑形)"]
    QEnc --> QFeat["查询特征: 校准模态幅值 h_tilde, 单位方向嵌入 z in S^63, 增广径向坐标 e_i in [-4, 4]"]
    Aug --> Cind["无参三维相干描述符 c_ind = [c_eng, c_spat, c_freq]^T"]

    Cind --> RadGate["查询条件化径向门控 gamma_rad(c_ind) = 2 * sigmoid(w_rad^T c_ind + b_rad) in (0, 2)"]
    QFeat --> Kernel["对数空间未归一化匹配因子融合: gamma_dir * <z_i, z_j^sup> - gamma_rad * min((e_i - e_j^sup)^2, 4) + CIPK"]
    RadGate --> Kernel
    Mem --> Kernel
    EClean -. "训练批内实时支持集采用干净径向基准" .-> Kernel

    Kernel --> Softmax["存在异 ID 时 LOO 屏蔽 + Softmax 核权重 w_ij"]
    Softmax --> Ctx["上下文聚合: r_tilde_nw, z_ctx, e_ctx = sum_j w_ij e_j^sup"]
    Ctx --> DeltaE["截断局部径向残差 Delta_e = clip(e_i - e_ctx, -2.5, 2.5)"]
    QFeat --> ResHead["有界局部残差头 (129 维输入 -> 0.60 * tanh) -> 原型分支 r_tilde_proto"]
    DeltaE --> ResHead
```

---

## 1. 设计动机与水声物理/统计直觉

### 1.1 超球面投影引发的特征幅值尺度丢失与径向匹配设计假说

在退化基座 `CPK-Base` 的原型核检索框架中，复残差编码器末端池化得到的非负特征向量 $\mathbf{h}_i \in \mathbb{R}_{>0}^{64}$ 须经含层归一化（LayerNorm）的非线性投影与 $\ell_2$ 单位超球面归一化，映射为单位方向嵌入 $\mathbf{z}_i \in \mathbb{S}^{63}$。这一操作有利于统一方向余弦相似度尺度，但在代数上完全消去了 $\mathbf{h}_i$ 的欧氏模长（跨样本特征幅值尺度），使两个方向接近但整体激活幅值差异较大的观测窗在单位超球面上无法仅凭方向区分。

需要特别澄清物理传播规律与归一化特征幅值之间的边界：**不能由理想浅海柱面扩展（$\mathrm{SNR}(r) \propto r^{-1}e^{-2\alpha_{\mathrm{att}} r}$）推导出经逐快拍归一化后的非对角互谱模长或深层编码特征幅值必然随距离单调衰减**。原因有三：
1. **导向矢量外积调制可抵消或反转 SNR 包络下降**：即便在理想白噪声协方差近似下，非对角互谱元素仍含随距离变化的单位导向矢量外积项 $\hat{g}_p(f,r)\hat{g}_q^*(f,r)$。以二阵元为例，若近处单位导向矢量为 $(1, 0)^\top$、远处变为 $(1, 1)^\top/\sqrt{2}$，则互谱模长可在 SNR 下降时反而由零变为非零；
2. **逐快拍归一化期望不可普遍因子化**：输入前端的 `SCM` 先做逐频逐快拍单位 $\ell_2$ 归一化再求时间平均（`RBD` 复谱亦做单位范数归一化），其期望一般不能等价改写为未归一化协方差期望除以期望总功率；
3. **多类非距离因素混杂**：声源辐射级与方向性、背景噪声级起伏、简正波多模干涉以及地声环境变化均会共同影响归一化互谱及后续非线性网络的特征幅值。

此外，`URK` 实际读取的是**非线性复残差编码器池化特征 $\mathbf{h}_i$ 的对数均方根幅值（log-RMS）**，现有实现**未对其施加任何距离单调性约束**。因此，本文将“**相对特征幅值与径向匹配可为方向原型核提供辅助测距线索**（例如在窄带多解区间抑制方向偶然相近、幅值差异悬殊的远近错配）”明确定位为一项**设计假说**，并以 §3 中的跨批量消融与白盒探针实测结果作为检验依据，而非将其表述为柱面扩展定律的必然推论。

> [!IMPORTANT]
> **物理边界与科学严谨性声明**：本文构造的标量径向坐标 $u_i$ 是**非线性复残差编码器池化特征向量 $\mathbf{h}_i \in \mathbb{R}_{>0}^{64}$ 的无校准对数均方根幅值（log-RMS）**，实现中未施加距离单调性约束；它**并非未归一化的绝对声压幅值，更非经过水听器灵敏度、前置放大增益与声源辐射级校准的物理声压级（SPL, dB re $1\,\mu\mathrm{Pa}$）**。正因为学习得到的特征幅值会同时受航段差异、背景噪声、多径干涉与训练样本分布等多重因素影响，跨 CPA 航段泛化时 $u_i$ 也可能出现与距离不对齐的系统性偏移，并在极稀疏支持集下诱发近邻径向惩罚饱和（见 §3.2 白盒探针观测）。

### 1.2 频谱包络增广对支持集原型记忆库的污染与双前向统计冲突

为提升同事件跨 CPA 航段泛化能力，`CPK-Net` 在训练期查询通路对前端双流复张量 $(\mathbf{X}_{\mathrm{dep}}, \mathbf{X}_{\mathrm{lag}})$ 施加了保相特征幅值增广（分段随机频带增益 $\pm 3.5\text{ dB}$ 叠加跨样本对数均方根包络混合，联合实值正增益限幅于 $[0.35, 2.85]$）。这一增广有助于缓解查询侧对单一航段频谱包络的过拟合，却给支持集原型记忆库 $\mathcal{M}$ 带来双重隐患：

1. **增广输入直接冲刷记忆库几何**：若直接将经过大幅度包络扰动的查询特征写入支持集记忆库，不仅会在轮末指数滑动平均（EMA）中引入方向抖动，更会直接把随机的 $[0.35, 2.85]$ 增益波动混入支持集径向基准坐标 $e_j^{\mathrm{sup}}$，淹没编码器学得的与距离相关的温和特征幅值差异；
2. **朴素双前向引发归一化统计冲突**：若为获取无增广原型而简单地对未增广原始流增加一次常规前向，则会触发两类统计冲突：
   - 若在训练态下不做隔离地执行两次前向，骨干网络中 24 个复值批归一化/批重归一化层（48 个实值通道实例）的滑动均值、滑动方差及步数计数器会在每个优化步被更新两次，使机制 ④ `SC-BRN` 的 200 步线性预热周期被人为腰斩，并使 `CIPK` 的跨通道变异系数滑动均值 $v_{\mathrm{run}}$ 被无增广统计二次刷写；
   - 若为避免更新缓冲区而临时将骨干切换至评估态来提取干净原型，则在训练早期（尤其是前 200 步滑动统计尚未收敛时）干净通路会强制采用尚未收敛的全局滑动统计归一化，而同一步的查询通路仍采用当前小批统计 $(\boldsymbol{\mu}_B, \boldsymbol{\sigma}_B)$ 归一化，人为制造支持原型与查询特征之间的尺度错位。

`URK` 通过**训练态批统计一致 + 统计隔离保护**的双前向设计，配以**查询条件化的截断平方径向惩罚**与**有界局部径向残差通道**，以 `+70` 个可训练参数的轻量开销应对上述矛盾。

---

## 2. 数学形式化与理论性质分析

### 2.1 统计隔离双前向与无增广支持集同步

设单批次包含 $B$ 个训练观测窗，经双流物理坐标前端映射为未增广原始双流张量 $(\mathbf{X}_{\mathrm{dep}}^{\mathrm{raw}}, \mathbf{X}_{\mathrm{lag}}^{\mathrm{raw}})$，并经保相特征幅值增广生成查询双流 $(\mathbf{X}_{\mathrm{dep}}^{\mathrm{aug}}, \mathbf{X}_{\mathrm{lag}}^{\mathrm{aug}})$。在训练期开启 `URK` 时，编码器按严格顺序执行两次分工明确的前向传播（须明确：额外无增广前向的作用是**避免将当前步经过谱增广的输入直接写入支持集记忆库**，而**共享主干权重与查询侧归一化运行统计依然受增广训练塑形**）：

1. **无增广干净支持通路（无梯度 + 保持训练态的统计隔离）**：
   该通路在**保持网络处于训练态的无梯度上下文**中执行，使批统计计算模式与同一步查询通路保持一致；具体统计隔离策略按归一化层类型区分：
   - 对 `SC-BRN` 层，开启运行统计冻结标志以阻止其更新滑动均值、滑动方差与预热步数计数器（同时注明：`SC-BRN` 在 $B < 2$ 的单样本回退分支下本身也不更新步数跟踪计数）；
   - 对标准批归一化层（例如关闭 `SC-BRN` 时），在进入前保存其运行均值、运行方差与跟踪步数快照，前向过程中允许其按训练态暂时更新，离开该通路时再无条件恢复至进入前快照；
   - 因骨干保持训练态，机制 ② `CIPK` 内部的训练期 `Dropout` 在此通路中仍会执行并消耗随机数；
   - 此通路严禁更新 `CIPK` 的跨通道变异系数滑动均值 $v_{\mathrm{run}}$，仅允许更新 `URK` 自身的径向基准统计 $(\mu_u, \sigma_u)$。

   在无梯度模式下输入 $(\mathbf{X}_{\mathrm{dep}}^{\mathrm{raw}}, \mathbf{X}_{\mathrm{lag}}^{\mathrm{raw}})$ 计算无增广表征：

   $$
   \bigl(\mathbf{z}_i^{\mathrm{clean}},\; u_i^{\mathrm{clean}},\; \mathbf{s}_i^{\mathrm{clean}}\bigr) = \mathcal{F}_{\mathrm{enc}}^{\mathrm{clean}}\!\left(\mathbf{X}_{\mathrm{dep},i}^{\mathrm{raw}},\; \mathbf{X}_{\mathrm{lag},i}^{\mathrm{raw}}\right)
   $$

2. **增广查询通路（带梯度 + 正常统计演进）**：
   以增广双流 $(\mathbf{X}_{\mathrm{dep}}^{\mathrm{aug}}, \mathbf{X}_{\mathrm{lag}}^{\mathrm{aug}})$ 执行常规带梯度前向，产出查询侧校准模态幅值 $\tilde{\mathbf{h}}_i$、单位方向嵌入 $\mathbf{z}_i \in \mathbb{S}^{63}$、增广径向幅值 $u_i^{\mathrm{aug}}$ 与跨频嵌入 $\mathbf{s}_i \in \mathbb{S}^{47}$，并正常推进全部归一化层运行统计与步数计数器以及 $v_{\mathrm{run}}$。

**支持集记忆库同步与批内非对称鲁棒构造**：
- **轮末同步与首次有效槽直接初始化（持久化记忆库 $\mathcal{M}$）**：训练轮内仅按训练样本唯一索引 $j \in \{1,\dots,N_{\mathrm{tr}}\}$ 延迟累积无增广表征 $(\mathbf{z}_j^{\mathrm{clean}}, e_j^{\mathrm{clean}}, \mathbf{s}_j^{\mathrm{clean}})$，轮内保持历史记忆库静止以维护跨批次几何平稳性；每轮结束后汇总本轮观测样本：
  - **首次初始化有效槽位（$v_j = 0 \to 1$）**：方向槽与跨频槽直接写入**重新 $\ell_2$ 归一化后的轮内观测均值** $\mathbf{z}_j^{\mathrm{sup}} \leftarrow \bar{\mathbf{z}}_j = \operatorname{L2Norm}(\frac{1}{n_j}\sum \mathbf{z}_j^{\mathrm{clean}})$、$\mathbf{s}_j^{\mathrm{sup}} \leftarrow \bar{\mathbf{s}}_j$，径向槽直接写入裁剪于 $[-4.0, 4.0]$ 内的**标量轮内观测均值** $e_j^{\mathrm{sup}} \leftarrow \bar{e}_j$（**不与零向量或零标量做 EMA 混合**）；
  - **自次轮已有效槽位起（$v_j = 1$）**：执行球面线性混合再归一化与标量线性 EMA 更新：

  $$
  \mathbf{z}_j^{\mathrm{sup,new}} = \frac{\alpha_{\mathrm{ema}}\,\mathbf{z}_j^{\mathrm{sup,old}} + (1-\alpha_{\mathrm{ema}})\,\bar{\mathbf{z}}_j}{\left\|\alpha_{\mathrm{ema}}\,\mathbf{z}_j^{\mathrm{sup,old}} + (1-\alpha_{\mathrm{ema}})\,\bar{\mathbf{z}}_j\right\|_2}, \qquad e_j^{\mathrm{sup,new}} = \operatorname{clip}\!\left(\alpha_{\mathrm{ema}}\,e_j^{\mathrm{sup,old}} + (1-\alpha_{\mathrm{ema}})\,\bar{e}_j,\; -4.0,\; 4.0\right)
  $$

  当启用 `URK` 时，由于无增广原型的单轮随机方差低于增广特征，旧原型保留系数由退化基座 `CPK-Base` 的 $\alpha_{\mathrm{ema}} = 0.30$ 提升至 **$\alpha_{\mathrm{ema}} = 0.50$**，进一步平抑支持集原型轨迹的跨轮抖动。评估期记忆库严格只读，仅读取全部已同步有效训练槽，不读取同批测试样本信息、不更新任何统计量，满足单样本置换不变性与评估批切分无关性。
- **训练批内支持–查询非对称径向设计**：在每个训练步的混合支持集（当前批 $B$ 个实时样本与批外有效历史记忆库非空时按 $\max(1, \operatorname{round}(0.75\,K))$ 无放回子采样的冻结原型拼接，存在异 ID 候选时施加留一法自匹配屏蔽）中，当前批样本作为支持原型时，方向嵌入与跨频嵌入采用带梯度的查询通路表征 $(\mathbf{z}_j, \mathbf{s}_j)$ 以保持批内情景端到端可微性，但**支持侧径向坐标显式替换为无增广干净基准 $e_j^{\mathrm{clean}}$**，而**查询侧径向坐标保留增广后的 $e_i^{\mathrm{aug}}$**。这种非对称设计避免增广增益直接污染支持侧径向基准，同时在查询侧保留合法包络幅值扰动。

### 2.2 无校准对数均方根幅值 $u_i$ 与干净统计标准化坐标 $e_i$

记复残差干流末端双流拼接并逐点取模后经全局二维均值池化得到的非负特征向量为 $\mathbf{h}_i \in \mathbb{R}_{>0}^{4C}$（默认 $C = 16$，$4C = 64$）。定义标量无校准对数均方根特征幅值（log-RMS feature norm）：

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

裁剪区间 $[-4, 4]$ 覆盖均值上下 4 倍标准差的动态范围，同时防止偶发强瞬态干扰在后续平方惩罚项中产生数值溢出。

### 2.3 相干条件径向门控与查询条件化截断平方惩罚

依托前端滞后流 $\mathbf{X}_{\mathrm{lag}}$ 提取的无梯度三维相干描述符 $\mathbf{c}_{\mathrm{ind},i} = [c_{\mathrm{eng},i}, c_{\mathrm{spat},i}, c_{\mathrm{freq},i}]^\top \in \mathbb{R}^3$（分别表示有界宽带对数总能量、跨阵元空间滞后相对幅值比与相邻频点相位相干度），`URK` 通过单层线性门控输出非负、有界的查询条件化径向惩罚系数：

$$
\gamma_{\mathrm{rad}}(\mathbf{c}_{\mathrm{ind},i}) = 2\,\sigma\!\left(\mathbf{w}_{\mathrm{rad}}^\top \mathbf{c}_{\mathrm{ind},i} + b_{\mathrm{rad}}\right) \in (0, 2)
$$

门控参数采用**保守温和初始化**：$\mathbf{w}_{\mathrm{rad}} = \mathbf{0} \in \mathbb{R}^3$，$b_{\mathrm{rad}} = -1.5$，对应初始系数 $\gamma_{\mathrm{rad},0} = 2\sigma(-1.5) \approx 0.3649$。这样模型在训练起点接近纯方向流形检索，再随反向梯度调节径向惩罚强度。

查询样本 $i$ 与支持原型 $j$ 之间的径向对数惩罚项定义为**查询条件化的截断平方惩罚**：

$$
\ell_{ij}^{\mathrm{rad}} = -\gamma_{\mathrm{rad}}(\mathbf{c}_{\mathrm{ind},i})\,\min\!\left(\left(e_i - e_j^{\mathrm{sup}}\right)^2,\; 4.0\right)
$$

将其叠加到主干方向对数得分 $\gamma_{\mathrm{dir}}\langle\mathbf{z}_i, \mathbf{z}_j^{\mathrm{sup}}\rangle$（以及可选机制 ② 跨频干涉项）后经 softmax 归一化，得到核注意力权重：

$$
w_{ij} \propto K_{\mathrm{dir}}(i, j)\cdot K_{\mathrm{rad}}(i, j)\cdot K_{\mathrm{cf}}(i, j)^{\mathbf{1}_{\mathrm{CIPK}}\psi(\mathbf{c}_{\mathrm{ind},i})}
$$

其中乘积各项为**未归一化匹配因子**：

$$
K_{\mathrm{dir}}(i, j) = \exp\!\left(\gamma_{\mathrm{dir}}\langle\mathbf{z}_i, \mathbf{z}_j^{\mathrm{sup}}\rangle\right), \qquad K_{\mathrm{rad}}(i, j) = \exp\!\left(-\gamma_{\mathrm{rad}}(\mathbf{c}_{\mathrm{ind},i})\,\min\!\left((e_i - e_j^{\mathrm{sup}})^2,\; 4.0\right)\right)
$$

**几何形态与截断性质**：
1. **查询条件化截断平方惩罚的局部类高斯形态**：由于系数 $\gamma_{\mathrm{rad}}(\mathbf{c}_{\mathrm{ind},i})$ 显式依赖于查询 $i$ 的描述符 $\mathbf{c}_{\mathrm{ind},i}$，$\ell_{ij}^{\mathrm{rad}}$ 是非对称的查询条件化惩罚项而非标准对称 Mercer 核。在截断阈值 $4.0$ 以内的未饱和区（$|e_i - e_j^{\mathrm{sup}}| \le 2.0$），其形态类比一维高斯形状或平方欧氏散度（可与单位球面 $\mathbb{S}^{63}$ 上对应 $\langle\mathbf{z}_i, \mathbf{z}_j^{\mathrm{sup}}\rangle = 1 - \frac{1}{2}\|\mathbf{z}_i - \mathbf{z}_j^{\mathrm{sup}}\|_2^2$ 的 $K_{\mathrm{dir}}$ 组合成未归一化匹配因子，cf. Snell et al., 2017, Sec. 2.3）；在 $|e_i - e_j^{\mathrm{sup}}| > 2.0$ 处则截断为**常数尾部** $-4\gamma_{\mathrm{rad}}(\mathbf{c}_{\mathrm{ind},i})$（函数不再全局凸）。
2. **截断上界与单个未归一化因子的压缩幅度**：将 $(e_i - e_j^{\mathrm{sup}})^2$ 截断于 $4.0$ 确保任意查询–原型对的径向惩罚严格有界于 $[0, 4\gamma_{\mathrm{rad}}(\mathbf{c}_{\mathrm{ind},i})] \subset [0, 8)$，且在 $|e_i - e_j^{\mathrm{sup}}| > 2$ 时关于 $e_i$ 的梯度为零，避免极端偏移导致对数得分趋于 $-\infty$。然而当截断区惩罚达到约 `1.42` 时，仅就该单个未归一化匹配因子 $K_{\mathrm{rad}}(i, j)$ 而言，其乘数已降至 $\exp(-1.42) \approx 0.24$；需注意这仅是单个未归一化因子的缩放倍数，最终的 softmax 权重 $w_{ij}$ 还取决于对全部支持槽求和后的归一化分母（当支持槽极度稀疏且部分非真近邻未触发截断惩罚时，真近邻在分母竞争中的相对占比会被显著压低，见 §3.2）。

### 2.4 有界局部径向残差通道与参数增量精确核对

纯 Nadaraya–Watson 核回归 $\hat{\tilde{r}}_{\mathrm{nw},i} = \sum_j w_{ij}\tilde{r}_j$ 的输出代数上严格落于有效支持集标签凸包 $[\min_j \tilde{r}_j, \max_j \tilde{r}_j]$ 内部，在航迹近端与远端易出现单侧支撑引起的向心收缩偏置。`URK` 将核注意力加权聚合的上下文径向均值 $e_{\mathrm{ctx},i} = \sum_j w_{ij} e_j^{\mathrm{sup}}$ 与查询径向坐标 $e_i$ 相减并裁剪，构造局部径向残差标量：

$$
\Delta e_i = \operatorname{clip}\!\left(e_i - e_{\mathrm{ctx},i},\; -2.5,\; 2.5\right) \in [-2.5, 2.5]
$$

将其与校准模态幅值向量 $\tilde{\mathbf{h}}_i \in \mathbb{R}^{64}$ 及欧氏方向差分 $\mathbf{z}_i - \mathbf{z}_{\mathrm{ctx},i} \in \mathbb{R}^{64}$（$\mathbf{z}_{\mathrm{ctx},i} = \sum_j w_{ij}\mathbf{z}_j^{\mathrm{sup}}$）拼接为 129 维特征向量输入学习得到的有界局部残差头（依次经 129 维层归一化、`129 -> 64` 线性映射、`SiLU` 激活、失活率 $0.15$ 的随机失活与 `64 -> 1` 线性映射），经双曲正切限幅叠加至核插值输出：

$$
\hat{\tilde{r}}_{\mathrm{proto},i} = \hat{\tilde{r}}_{\mathrm{nw},i} + 0.60\,\tanh\!\left(f_{\mathrm{res}}\!\left([\tilde{\mathbf{h}}_i,\; \mathbf{z}_i - \mathbf{z}_{\mathrm{ctx},i},\; \Delta e_i]\right)\right)
$$

该通道为局部残差 MLP 提供了关于查询与支持上下文相对幅值差异的显式标量特征；$0.60\sigma_r$ 的双曲正切上界将原型分支 $\hat{r}_{\mathrm{proto},i}$ 的残差幅值严格限制在 $[r_{\min} - 0.60\sigma_r,\, r_{\max} + 0.60\sigma_r]$（启用 `GHLD` 后，最终预测还需与 $\hat{r}_{\mathrm{ld}} \in [\mu_r - 2.2\sigma_r,\, \mu_r + 2.2\sigma_r]$ 做凸组合，见 [分册 04 §3.3](04-base-prototype-memory-rnc.md)）。

**参数增量精确核算**：启用 `URK` 仅新增两处极轻量级参数——查询条件化径向门控线性层（$3 \times 1 + 1 = 4$）以及局部残差头输入维度由 $128 \to 129$ 引起的首层层归一化增量（$+2$）与首层全连接增量（$1 \times 64 = +64$），**总参数增量精确为 `+70`**（仅占完整 `CPK-Net` `168,084` 参数的 $0.042\%$）。

---

## 3. 白盒机理验证与适用边界（专题 06–09 全闭环）

### 3.1 `bs=16` 与 `bs=64` 对称 LOO 正交消融：局部均值趋势与极稀疏过约束

在 SWellEx-96 Event S5 同事件跨 CPA 距离重叠基准（测距标签为基于拖船轨迹的水平距离代理；`12.5%` 对应 `61–81` 个训练窗，验证选模仍用 `140` 或 `160` 窗）的五个代表性象限（`Q1`/`Q2`: 窄带 22 频 `1s` SCM 正/反向；`Q3`/`Q4`: 宽带 64 频 `17×1s` SCM 正/反向；`Q5`: 窄带 22 频 `1s` RBD 正向；均为 3 随机种子均值 $\pm$ 无偏标准差）上，对 `URK` 实施 `bs=16` 与 `bs=64` 完全对称的留一法剥离消融（$\Delta_{\mathrm{LOO}} = \mathrm{MAE}(\text{w/o URK}) - \mathrm{MAE}(\text{Full})$，正值表示 `URK` 降低误差，负值表示剥离 `URK` 更优）：

| 评测范围 / 象限 | 密度 | `CPK-Net` (`bs=16`) | `w/o URK` (`bs=16`) | $\Delta_{\mathrm{LOO}}$ (`bs=16`) | `CPK-Net` (`bs=64`) | `w/o URK` (`bs=64`) | $\Delta_{\mathrm{LOO}}$ (`bs=64`) | 观测判定 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| **`SCM Q1–Q4`** | `100%` | `80.17 ± 0.66` | `81.12 ± 0.11` | **`+0.94 ± 0.63`** | `82.76 ± 1.88` | `82.52 ± 1.46` | **`-0.24 ± 2.79`** | `bs=16` 微益，`bs=64` 略负，不支持跨批量满密度稳定受益 |
| **`All Q1–Q5`** | `100%` | `83.22 ± 1.12` | `83.97 ± 0.45` | `+0.75 ± 0.72` | `85.99 ± 2.17` | `86.02 ± 1.69` | `+0.03 ± 2.26` | 密集支持下跨批量总体接近中性 |
| `Q1`（窄带正向 SCM） | `100%` | `90.51 ± 3.97` | `92.47 ± 1.47` | **`+1.95 ± 3.70`** | `91.81 ± 2.61` | `95.50 ± 1.96` | **`+3.69 ± 3.32`** | **局部均值改善趋势**（种子方差较大） |
| `Q2`（窄带反向 SCM） | `100%` | `106.91 ± 2.68` | `108.00 ± 2.55` | `+1.09 ± 0.54` | `111.33 ± 3.36` | `110.42 ± 1.34` | `-0.91 ± 4.69` | `bs=16` 微益，`bs=64` 略负 |
| `Q4`（宽带反向 SCM） | `100%` | `53.10 ± 3.51` | `54.27 ± 1.19` | `+1.18 ± 2.56` | `54.87 ± 6.95` | `53.71 ± 3.87` | `-1.15 ± 8.77` | 密集支持下双批量均值方向分化、方差较大 |
| `Q5`（窄带正向 RBD） | `100%` | `95.39 ± 4.08` | `95.37 ± 2.32` | `-0.02 ± 2.59` | `98.93 ± 6.03` | `100.01 ± 2.90` | `+1.08 ± 3.19` | 密集支持下接近中性 |
| **`SCM Q1–Q4`** | `12.5%` | `92.05 ± 2.88` | **`89.05 ± 4.12`** | **`-3.00 ± 1.41`** | `93.05 ± 6.40` | **`90.44 ± 5.76`** | **`-2.61 ± 1.34`** | **极稀疏跨批量一致过约束** |
| **`All Q1–Q5`** | `12.5%` | `95.99 ± 3.35` | **`94.05 ± 3.77`** | **`-1.94 ± 1.14`** | `97.24 ± 6.66` | **`94.66 ± 5.26`** | **`-2.58 ± 1.41`** | 同向复现稀疏过约束 |
| `Q3`（宽带正向 SCM） | `12.5%` | `79.38 ± 2.65` | `71.31 ± 6.77` | `-8.07 ± 9.39` | `80.91 ± 3.31` | `79.10 ± 7.74` | `-1.80 ± 6.27` | 稀疏支持下均值恶化 |
| `Q4`（宽带反向 SCM） | `12.5%` | `73.51 ± 6.47` | `70.54 ± 7.88` | **`-2.97 ± 5.33`** | `78.89 ± 18.27` | **`69.52 ± 11.81`** | **`-9.36 ± 6.48`** | **反向宽带极稀疏过约束核心** |

对称消融揭示了清晰的证据边界：**在 `100%` 满密度下，虽然窄带正向 `Q1 @ 100%` 呈现 `+1.95 m`（`bs=16`）至 `+3.69 m`（`bs=64`）的局部均值改善趋势，但 `SCM Q1–Q4, bs=64, 100%` 宏平均 LOO 为 `-0.24 ± 2.79 m`（`bs=16` 为 `+0.94 ± 0.63 m`），不足以支持“满密度跨批量稳定受益”的论断；而在 `12.5%` 极稀疏支持域（仅 `61–81` 个训练窗）下，跨批量一致出现过约束（剥离 `URK` 后 `SCM Q1–Q4` 在 `bs=16` 改善至 `89.05 ± 4.12 m`，在 `bs=64` 改善至 `90.44 ± 5.76 m`）**。

### 3.2 522 检查点纯推理白盒探针：学习特征径向偏移与稀疏近邻排斥观测

为定位 `URK` 在 `Q4 @ 12.5%` 恶化的内部表征机制，在零重训前提下对来自专题 06–08 的全部 **`522` 个已训检查点（`252` 个 Full + `270` 个消融）** 执行纯推理白盒探针（同一输入批上探针重建输出与模型直接前向的最大绝对差为 `0.00e+00`，且测试窗与有效支持槽之间的源航段编号重叠数恒为 `0`）。定义逐对误差变化 $\Delta\mathrm{MAE}_{\mathrm{URK}} = \mathrm{MAE}(\text{Full}) - \mathrm{MAE}(\text{w/o URK})$（负值表示启用 `URK` 改善，正值表示恶化），直接观测每个测试样本与距离代理标签最近邻支持原型之间的径向坐标差 $\Delta e_{\mathrm{nn}} = e_i - e_{\mathrm{nn}}^{\mathrm{sup}}$，以及施加在标签 `±100 m` 邻域内支持原型上的平均径向惩罚 $\mathcal{P}_{\mathrm{rad},\pm 100\mathrm{m}}$ 与施加在最近支持原型上的径向惩罚 $\mathcal{P}_{\mathrm{rad,nn}}$：

| 对比组 | 总体 $\Delta\mathrm{MAE}_{\mathrm{URK}}$ | 总体 $\Delta e_{\mathrm{nn}}$ | 总体 $\mathcal{P}_{\mathrm{rad},\pm 100\mathrm{m}}$ | 关键距离区间 | 该区间 $\Delta\mathrm{MAE}_{\mathrm{URK}}$ | 该区间 $\Delta e_{\mathrm{nn}}$ | 该区间 $\mathcal{P}_{\mathrm{rad},\pm 100\mathrm{m}}$（最近原型 $\mathcal{P}_{\mathrm{rad,nn}}$） |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `Q4 @ 100% bs=64` | `+1.15 ± 8.77 m` | `-2.249 ± 0.399` | `1.102 ± 0.117` | `[2, 3] km` | `-0.56 ± 24.36 m` | **`-3.061 ± 0.389`** | `1.366 ± 0.042` (`1.368`) |
| `Q4 @ 100% bs=16` | `-1.18 ± 2.56 m` | `-2.259 ± 0.512` | `1.022 ± 0.145` | `[2, 3] km` | `-13.20 ± 22.96 m` | **`-3.142 ± 0.589`** | `1.268 ± 0.058` (`1.278`) |
| `Q4 @ 12.5% bs=64` | `+9.36 ± 6.48 m` | `-2.146 ± 0.318` | `1.114 ± 0.090` | `[2, 3] km` | **`+23.47 ± 9.12 m`** | **`-3.091 ± 0.312`** | **`1.422 ± 0.037`** (`1.419`) |
| `Q4 @ 12.5% bs=16` | `+2.97 ± 5.33 m` | `-2.050 ± 0.256` | `1.065 ± 0.070` | `[2, 3] km` | **`+5.09 ± 11.44 m`** | **`-2.986 ± 0.207`** | **`1.415 ± 0.007`** (`1.411`) |
| `Q1 @ 100% bs=64` | **`-3.69 ± 3.32 m`** | `-0.289 ± 0.057` | `0.401 ± 0.022` | `[1, 2) km` | **`-6.44 ± 3.93 m`** | `-0.199 ± 0.057` | `0.387 ± 0.025` (`0.352`) |
| `Q1 @ 100% bs=16` | **`-1.95 ± 3.70 m`** | `-0.412 ± 0.169` | `0.379 ± 0.108` | `[1, 2) km` | `-2.88 ± 3.17 m` | `-0.311 ± 0.211` | `0.353 ± 0.123` (`0.330`) |
| `Q1 @ 12.5% bs=64 / 16` | `-0.53 / +1.55 m` | `+0.197 / +0.047` | `0.398 / 0.421` | — | — | — | — |

白盒探针观测到的表征现象及其严格的因果归因边界如下：
1. **正向窄带 `Q1` 上的径向对齐与局部均值改善趋势**：在 `Q1` 上，无论 `100%` 还是 `12.5%`，测试查询与标签最近邻支持原型之间的学习特征径向差均较小（$|\Delta e_{\mathrm{nn}}| \le 0.41$），`±100 m` 邻域平均径向惩罚处于温和水平（$\mathcal{P}_{\mathrm{rad},\pm 100\mathrm{m}} \approx 0.379\text{–}0.421$），在 `Q1 @ 100%` 伴随 `-1.95` 至 `-3.69 m` 的局部均值改善趋势（`[1, 2) km` 中远段为 `-6.44 ± 3.93 m` / `-2.88 ± 3.17 m`）。
2. **`Q4 @ 100%` 远距段已存在的学习特征径向偏移（严守物理归因边界）**：在 `Q4`（远离航段训练、接近航段测试）的 `[2, 3] km` 区间，早在 `100%` 满密度下探针即观测到显著的**学习特征径向偏移** $\Delta e_{\mathrm{nn}} = -3.061$（`bs=64`）/ $-3.142$（`bs=16`），对应 `±100 m` 邻域均值惩罚 `1.366 / 1.268`（最近原型惩罚 `1.368 / 1.278`）。但在 `100%` 密度下（支持集 `480` 槽且 `GHLD` 激活），该偏移未伴随整体误差恶化（`bs=16` 录得 `-13.20 ± 22.96 m` 均值变化，`bs=64` 为 `-0.56 ± 24.36 m`）。**必须严守因果归因边界：该白盒探针并未分别测量或干预投射器辐射方向性、海底地形坡度或环境背景噪声，因此不能据此证明“拖船艏艉辐射不对称”或某一单一物理机制是观测到的学习特征径向偏移的成因。**
3. **`Q4 @ 12.5%` 极稀疏下的邻域惩罚饱和与远距误差升高**：当训练支持集抽稀至仅 `61` 个训练窗且 `GHLD` 因 $\rho_{\mathrm{sup}} = 0$ 关闭（$w_{\mathrm{ld}} = 0$）时，`[2, 3] km` 区间仅存寥寥数个同距离段支持原型。此时 $\Delta e_{\mathrm{nn}} \approx -3.0$ 触发平方截断上限 `4.0`，**`±100 m` 邻域平均径向惩罚 $\mathcal{P}_{\mathrm{rad},\pm 100\mathrm{m}}$** 升至 **`1.422 ± 0.037`**（`bs=64`）与 **`1.415 ± 0.007`**（`bs=16`），**最近原型惩罚 $\mathcal{P}_{\mathrm{rad,nn}}$** 为 **`1.419`** 与 **`1.411`**。就单个未归一化径向匹配因子而言，$\exp(-1.42) \approx 0.24$ 意味着该因子被压缩至无惩罚时的约四分之一（最终 softmax 权重还取决于对全部支持槽求和的归一化分母；若部分非真近邻因特征幅值偶然接近查询而未触发截断惩罚，真近邻在分母竞争中即被显著排斥），同期观测到 `bs=64` 在 `[2, 3] km` 区间误差恶化 **`+23.47 ± 9.12 m`**（`bs=16` 为统计不显著的 **`+5.09 ± 11.44 m`**）。
4. **单检查点 5 查询的逐槽因子分解可视化（专题 09）**：在 `Q4 @ 100%, bs=16`（480 支持槽）单个检查点的 5 个代表性查询（Near/Mid/Far）逐支持槽因子分解中，实测 $\gamma_{\mathrm{rad}} \in [0.3531, 0.3539]$（接近初始温和先验 `0.3649`），这 5 个查询的有效支持度集中在 $N_{\mathrm{eff}} = 56.5\text{–}93.0 / 480$。

### 3.3 适用边界与未来演进方向

综合上述闭环实证，可明确 `URK` 的适用边界与三种理论改进方向：
- **适用边界**：`URK` 仅增加 `+70` 个参数，在学习特征径向分布较对齐的局部工况（如 `Q1 @ 100%`）呈现均值改善趋势，但在 `100%` 满密度下并不具备跨批量一致的宏平均增益（`SCM Q1–Q4, bs=64` 为 `-0.24 ± 2.79 m`），且在**跨 CPA 航段存在显著学习特征径向偏移并叠加极稀疏支持集（$N_{\mathrm{tr}} < 100$）**时存在近邻惩罚饱和与过约束风险。
- **未来理论改进方向**：
  1. **样本量自适应径向门控退火**：借鉴机制 ③ `GHLD` 的支持集密度先验 $\rho_{\mathrm{sup}} \in [0, 1]$，将径向惩罚系数修正为 $\tilde{\gamma}_{\mathrm{rad}} = \rho_{\mathrm{sup}}^{\kappa}\,\gamma_{\mathrm{rad}}(\mathbf{c}_{\mathrm{ind}})$（$\kappa > 0$），在极稀疏支持集下自动收缩径向惩罚、避免排斥稀缺真近邻；
  2. **航段级无监督去均值对齐**：在支持连续观测流的部署场景下，对测试航段（或滑动时间窗）的特征对数均方根幅值 $u_i$ 执行在线分位数或均值对齐，抑制跨航段常数偏移；
  3. **重尾鲁棒径向惩罚替换**：用对大偏移呈现对数渐近增长的 Cauchy/Student-$t$ 惩罚 $-\gamma_{\mathrm{rad}}\ln\bigl(1 + (e_i - e_j^{\mathrm{sup}})^2 / \nu\bigr)$ 替代截断平方惩罚，柔化跨 CPA 偏移区间的权重压制斜率。

---

## 4. 与既有文献的本质差异对照与规范参考文献

| 对比维度 | 经典非参数度量学习（Vinyals et al., 2016; Snell et al., 2017） | 连续回归对比表征（Zha et al., 2023; Zhao et al., 2026） | 本文机制 ① **`URK`** |
| :--- | :--- | :--- | :--- |
| **嵌入空间与匹配因子** | 纯欧氏空间或单一单位超球面余弦空间（方向与幅值混叠或完全舍弃幅值） | Zha et al. 主用负欧氏距离；Zhao et al. 使用欧氏度量配合二维矩形近邻阈值 | 在 $\mathbb{S}^{63} \times [-4, 4]$ 上将方向余弦项与**查询条件化截断平方径向惩罚**组合成未归一化匹配因子，在不施加距离单调性约束的前提下引入学习特征幅值维度 |
| **增广下的原型同步机制** | 情景式小样本分类直接以前向样本作为支持集，无跨轮增广–无增广分离与归一化统计保护 | 无持久化支持集原型记忆库，仅在批内或双视图上计算对比损失 | **训练态无梯度统计隔离双前向**：避免将当前步谱增广输入直接写入记忆库（共享主干权重与查询侧统计仍受增广塑形）；BRN 冻结统计、标准 BN 暂更新后恢复，首次有效槽直接写入轮内均值，后续轮末以 $\alpha_{\mathrm{ema}} = 0.50$ 同步 |
| **边界收缩修正** | Nadaraya–Watson 凸组合严格受限于支持集标签凸包，无显式局部残差补偿 | 依赖末端全连接回归头，极稀疏下易向均值塌缩或剧烈震荡 | 结合上下文径向残差 $\Delta e_i \in [-2.5, 2.5]$ 与学习得到的 $0.60\tanh(\cdot)$ 有界局部残差头，在原型分支 $\pm 0.60\sigma_r$ 残差界内提供局部修偏信号 |
| **归因与局限透明度** | 面向视觉类别分类，不涉及跨 CPA 航段分布偏移 | 未拆解无校准特征幅值在跨 CPA 极稀疏下的近邻惩罚饱和现象 | 通过 522 检查点白盒探针透明报告 `Q4` 远距段学习特征径向偏移、邻域惩罚饱和与稀疏过约束，严守“无校准学习特征范数 $\neq$ 物理 SPL，探针未证明特定声源物理成因”的边界 |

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
