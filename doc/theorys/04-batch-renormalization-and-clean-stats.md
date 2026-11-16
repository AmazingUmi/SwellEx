# 04. 尾批/小批稳健复数批重归一化与干净统计隔离原理（`_ComplexBatchRenorm2d` & `_preserve_norm_stats`）

> **对应源码模块**：[`_RealBatchRenorm2d` / `_ComplexBatchRenorm2d`](../../scripts/network_training/neural/models/complex_bridge_proto_net.py#L122-L201)、[`_BridgeComplexResBlock`](../../scripts/network_training/neural/models/complex_bridge_proto_net.py#L203-L257) 与 [`_preserve_norm_stats`](../../scripts/network_training/neural/models/complex_bridge_proto_net.py#L618-L669)
> **对比基线归一化**：[`ComplexBatchNorm2d`](../../scripts/network_training/neural/models/heads.py#L95-L105)
> **实证支撑**：[专题四报告 §5–6](../../doc/report/04-audio-small-sample-methods-report.md#6-phase-2b小样本梯度步数饥饿step-starvation与批大小敏感性拆解)、[专题五报告 §5.2](../../doc/report/05-waveguide-prototype-fusion-report.md#52-125-极低密度区-22-正交析因与假说-h3a-证伪真实批归一化机理揭示) 与 [专题六报告 §5](../../doc/report/06-bridge-proto-sota-report.md#5-h3-与-h4-检验四组件-loo-因果剥离与-batchrenorm--batchsize-正交析因)

---

## 1. 问题动机：小样本尾批/小批均值方差漂移破坏 $1/\sqrt{r}$ 柱面扩展单调性

### 1.1 跨样本能量尺度与 `Bridge A` 在 `bs=16` 下的反常退化

在浅海波导中，声源距离 $r$ 与垂直线列阵（VLA）接收声强一阶近似服从柱面扩展规律 $I(r) \propto r^{-1}\sum_{m,n} A_m A_n \cos(\Delta k_{mn} r)$（声压幅值 $\propto 1/\sqrt{r}$）。专题四与专题五通过 `Bridge A`（[`AudioProtoKernelNet`](../../scripts/network_training/neural/models/audio_proto_kernel_net.py) 置 `proto_bc_backbone=False`，采用二维 `ComplexBatchNorm2d` 紧凑复残差干流）证实：**保留跨样本能量绝对标尺**对窄带与跨 CPA 测距至关重要——将逐样本 `GroupNorm` 替换回 `ComplexBatchNorm2d` 后，`SCM Q1–Q4 @ 100%` MAE 从 `94.97 m` 降至 `89.81 m`，最难窄带反向象限 `Q2` 跨四档密度一致降低 `-7.28 ~ -18.65 m`（见[专题五报告 §4.2](../../doc/report/05-waveguide-prototype-fusion-report.md#42-正向核心结论-1诊断桥-bridge-a-全四档与小批闭环确立跨密度稳健基座)）。

然而，专题五 Part B3 的跨模型批大小敏感性对照（[专题五报告表 5-4](../../doc/report/05-waveguide-prototype-fusion-report.md#52-125-极低密度区-22-正交析因与假说-h3a-证伪真实批归一化机理揭示)）揭示了一个尖锐反常：在 `12.5%` 极小样本（`stride=8`，训练窗仅 `61–81` 个）下，当 `batch_size` 从 `64` 切至 `16`（以恢复每轮梯度步数 `1–2 -> 4–5` 步）时：
- 采用逐样本 `GroupNorm` 的 `AudioProtoKernelNet` 顺畅改善 **`-4.38 ± 3.10 m`**（`98.63 -> 94.25 m`）；
- 采用 `ComplexBatchNorm2d` 的 `Bridge A` 却在全部五个象限一致**恶化 `+4.94 ± 4.40 m`**（`SCM Q1–Q4`: `91.72 -> 96.65 m`；`All Q1–Q5`: `+4.01 ± 3.76 m`）。

专题五 `Memory-RnC × BatchSize` 正交析因（$I = +6.52\text{ m}$）排除了“批内 `RnC` 负样本对饥饿”假说，将真正根源锁定为**小批与尾批下标准 `ComplexBatchNorm2d` 的批统计量估计漂移**：

| 评测象限 | `12.5%` 训练窗数 $N_{\text{train}}$ | `bs=64` 批切分（[`training.py#L274-L282`](../../scripts/network_training/neural/training.py#L274-L282)） | `bs=16` 批切分（含 `drop_last` 单样本保护） |
| :--- | :---: | :--- | :--- |
| **`Q1` / `Q5`** | `81` | `64 + 17`（**17 窗尾批**，2 步/epoch） | `81 % 16 == 1` 触发 `drop_last=True` $\to$ `5 × 16`（5 步/epoch） |
| **`Q2` / `Q3`** | `71` | `64 + 7`（**极小 7 窗尾批**，2 步/epoch） | `4 × 16 + 7`（**7 窗尾批**，5 步/epoch） |
| **`Q4`** | `61` | `1 × 61`（**单一整批，无尾批跳变**，1 步/epoch） | `3 × 16 + 13`（4 步/epoch） |

在 `bs=16` 或 `bs=64` 极小尾批（仅 `7–17` 个窗）下，由于 SwellEx-96 航迹跨越近场（`< 1.0 km`）至远场（`> 2.2 km`），随机抽样出的小批或尾批内部样本距离分布极不均衡，导致批均值 $\mu_B$ 与批标准差 $\sigma_B$ 发生剧烈随机涨落：
1. **破坏跨样本 $1/\sqrt{r}$ 柱面扩展单调性**：标准 BatchNorm 在训练态用当前噪音巨大的 $(\mu_B, \sigma_B)$ 做归一化，将本应反映物理距离远近的通道能量差异强行拉平到随机抽取的少数邻域样本均值上；
2. **训练–推理激活失配与 `running_var` 污染**：当批大小降至 `7–16` 时，样本方差估偏与深度残差块（4 阶段）逐级放大导致上层网络适应了“批内相对统计分布”，而推理期（`eval()`）改用滑动平均 $(\mu_{\text{run}}, \sigma_{\text{run}})$ 时特征分布发生系统性偏移。

### 1.2 双路干净前向的运行统计隔离需求

在 `ComplexBridgeProtoNet` 中，当开启 `use_radial_clean=True`（模块一）时，每个训练 step 需对编码干流执行**两次前向**：一次基于未增广原始流 `(x_depth_raw, x_lag_raw)` 在 `torch.no_grad()` 下累积干净支持集原型与径向声压基准；一次基于 `FilterMix` 增广流 `(x_depth_q, x_lag_q)` 计算梯度。若两次前向均放任归一化层更新缓冲区，将导致：
- `num_batches_tracked` 在每步被重复加 `2`，使 200 步预热时间减半且随 `use_radial_clean` 开关变化而破坏模块正交性；
- 未增广通路上无梯度的统计量额外改写 `running_mean` 与 `running_var`。

为此，项目同时设计了**零额外可训练参数**的 `_ComplexBatchRenorm2d` 与上下文管理器 `_preserve_norm_stats()`，协同实现“稳健训练统计对齐 + 干净通路统计隔离”。

---

## 2. 学术渊源与原文精准对照（Ioffe, *NeurIPS* 2017）

`_RealBatchRenorm2d` 直接基于 Sergey Ioffe (2017) 提出的 **Batch Renormalization**（本地 PDF：[`Batch Renormalization Towards Reducing Minibatch Dependence in Batch-Normalized Models.pdf`](../papers_reference/architecture_papers/Batch%20Renormalization%20Towards%20Reducing%20Minibatch%20Dependence%20in%20Batch-Normalized%20Models.pdf)，`arXiv:1702.03275v2`），并针对水声复数残差干流与小样本迭代步数做了明确工程适配。

### 2.1 原文核心论点与公式锚点

- **小批与非 i.i.d. 批的病理分析（Sec. 1, p. 1；Sec. 2, p. 2）**：Ioffe 指出标准 BatchNorm 在训练态依赖整个 mini-batch 统计 $(\mu_{\mathcal{B}}, \sigma_{\mathcal{B}})$，而推理态改用总体滑动统计 $(\mu, \sigma)$（$y_{\text{inference}} = \frac{x-\mu}{\sigma}\gamma + \beta$，p. 2）。当批大小较小时，均值/方差估计变差并在深层网络中逐层放大；当强行在训练期直接使用 $(\mu, \sigma)$ 归一化时，梯度下降会与归一化互相抵消（如偏置/权重尺度无界增长而损失不降，Sec. 2, p. 2）。
- **仿射等价恒等式与 Stop-Gradient 校正（Sec. 3, p. 3）**：设 $(\mu, \sigma)$ 为总体滑动均值与标准差估计，则目标推理归一化与当前批归一化之间严格满足仿射恒等关系：

$$
\frac{x_i - \mu}{\sigma} = \frac{x_i - \mu_{\mathcal{B}}}{\sigma_{\mathcal{B}}} \cdot r + d, \qquad \text{where } r = \frac{\sigma_{\mathcal{B}}}{\sigma}, \quad d = \frac{\mu_{\mathcal{B}} - \mu}{\sigma} \quad (\text{Sec. 3, p. 3}).
$$

BatchNorm 本质上等价于强行令 $r = 1, d = 0$。Ioffe 在 **Algorithm 1**（p. 3）中提出对 $(r, d)$ 施加区间截断与梯度阻断（`stop_gradient`）：

$$
r \leftarrow \operatorname{stop\_gradient}\!\left(\operatorname{clip}_{[1/r_{\max},\, r_{\max}]}\!\left(\frac{\sigma_{\mathcal{B}}}{\sigma}\right)\right), \qquad d \leftarrow \operatorname{stop\_gradient}\!\left(\operatorname{clip}_{[-d_{\max},\, d_{\max}]}\!\left(\frac{\mu_{\mathcal{B}} - \mu}{\sigma}\right)\right),
$$

$$
\widehat{x}_i \leftarrow \frac{x_i - \mu_{\mathcal{B}}}{\sigma_{\mathcal{B}}}\cdot r + d, \qquad y_i \leftarrow \gamma \widehat{x}_i + \beta \quad (\text{Algorithm 1, p. 3}).
$$

- **零空间投影（Null-Space Projection）反向传播解释（Sec. 3, pp. 3–4）**：在 Sec. 3（p. 3）给出的反向传播链式法则下，因损失函数关于整体平移 $\{x_i + t\}$ 和整体放缩 $\{x_i(1+t)\}$ 局部不变（p. 4），梯度向量 $\left\{\frac{\partial\ell}{\partial x_i}\right\}$ 始终正交于 $p_0 = (1,\dots,1)$ 与 $p_1 = (x_1,\dots,x_m)$，即处于 $\operatorname{Null}(p_0, p_1)$ 中。当 $r = \sigma_{\mathcal{B}}/\sigma$ 时，Batch Renormalization 的反向传播等价于按推理尺度 $x/\sigma$ 计算梯度后再投影至 $\operatorname{Null}(p_0, p_1)$，从而在不产生参数爆炸的前提下使上层网络在训练期直接观测到与推理一致的激活分布。
- **原文超参调度与小批实证（Sec. 4, pp. 4–6）**：原文在 ImageNet Inception-v3 上前 5,000 步保持 $r_{\max}=1, d_{\max}=0$（即纯 BatchNorm），随后逐步放宽至 $r_{\max}=3$（40k 步）与 $d_{\max}=5$（25k 步），滑动更新率 $\alpha = 0.01$（Sec. 4, p. 4）。在 microbatch 大小为 `4` 的实验（Sec. 4.2, Fig. 2, pp. 4–5）与非 i.i.d. 度量采样实验（Sec. 4.3, Fig. 3, pp. 5–6）中分别将验证准确率从 `74.2%` 提至 `76.5%`、从 `67.0%` 提至 `78.5%`。

### 2.2 与 Ioffe (2017) 原文及 Trabelsi (2018) 复数批归一化的工程差异

1. **方差 EMA 存储对齐 PyTorch 语义（[`complex_bridge_proto_net.py#L165,L174-L185`](../../scripts/network_training/neural/models/complex_bridge_proto_net.py#L165)）**：Ioffe Algorithm 1 直接对标准差 $\sigma$ 做指数移动平均 $\sigma \leftarrow \sigma + \alpha(\sigma_{\mathcal{B}} - \sigma)$；本项目的 `_RealBatchRenorm2d` 遵循 PyTorch `nn.BatchNorm2d` 缓冲契约，维护无偏样本方差的滑动平均 `running_var`（`correction=1`, `momentum = 0.1`），并由 $\sigma_{\text{ema}} = \sqrt{\text{running\_var} + \epsilon}$ 导出总体标准差。
2. **紧凑 `200` 步线性预热与紧界 $(r_{\max}=1.5, d_{\max}=0.5)$**：不同于 ImageNet 13 万步的 $(5\text{k}, 40\text{k})$ 与 $(3.0, 5.0)$ 宽松边界，本任务总训练预算在 `100` 轮下仅为 `100–4,000` 步（`12.5% bs=64` 仅 `100–200` 步），因此采用从 step `0` 起步的 `warmup_steps = 200` 线性预热与较紧截断界 $(1.5, 0.5)$，既能平抑尾批方差突变，又避免小样本下早期滑动统计过校正。
3. **独立实/虚边际重归一化 vs 2×2 复协方差白化**：Trabelsi et al. (*ICLR* 2018) 提出基于 $2\times 2$ 实虚协方差矩阵平方根逆的复白化批归一化；本项目基准 [`ComplexBatchNorm2d`](../../scripts/network_training/neural/models/heads.py#L95-L105) 与 [`_ComplexBatchRenorm2d`](../../scripts/network_training/neural/models/complex_bridge_proto_net.py#L190-L200) 均采用实部、虚部分别独立的二维归一化（每组含 $\gamma_r, \beta_r, \gamma_i, \beta_i$ 共 $4C$ 个可训练参数），从而在切换 `use_batch_renorm` 开关时**严格保持零额外参数（`+0` 参数）**并保证四开关全关时与 `Bridge A` 位级同构。

---

## 3. 完整数学形式化与源码逐行锚定

### 3.1 `_RealBatchRenorm2d` 与 `_ComplexBatchRenorm2d`（第 `122–201` 行）

设单路实张量输入 $x \in \mathbb{R}^{B \times C \times H \times W}$（对于 `_ComplexBatchRenorm2d`，先经 `xr, xi = x.chunk(2, dim=1)` 将 $2C$ 通道拆分为实部与虚部，各自独立通过 `self.real` 与 `self.imag` 后沿通道维拼接，第 `193–200` 行）。每个 `_RealBatchRenorm2d` 声明可学习仿射参数 $\gamma = \text{weight} \in \mathbb{R}^C$（初值 `1`）、$\beta = \text{bias} \in \mathbb{R}^C$（初值 `0`），持久化缓冲 `running_mean`（$\mu_{\text{run}}$，初值 `0`）、`running_var`（$\sigma_{\text{run}}^2$，初值 `1`）与步数计数器 `num_batches_tracked`（$t$，初值 `0`），以及非持久化布尔隔离标志 `freeze_stats: bool = False`（默认超参 `eps = 1.0e-5`, `momentum = 0.1`, `warmup_steps = 200`，第 `125–145` 行）。

前向传播严格划分为两个分支：

#### （1）评估态或 `B < 2` 单样本安全回退分支（第 `152–156` 行）

当 `not self.training` 或输入批大小 $B < 2$ 时，直接绕过批内统计量计算与缓冲区更新，完全使用滑动全局统计量执行逐通道仿射归一化：

$$
\hat{x}_{n,c,h,w} = \frac{x_{n,c,h,w} - \mu_{\text{run}, c}}{\sqrt{\sigma_{\text{run}, c}^2 + \epsilon}}, \qquad y_{n,c,h,w} = \gamma_c\,\hat{x}_{n,c,h,w} + \beta_c.
$$

**`B < 2` 回退的工程必要性**：在训练尾部或极小自定义批次中若出现单样本批次（$B=1$），总体方差 `var(correction=0)` 仅反映单样本自身的空频起伏而非跨样本方差，且无偏方差 `var(correction=1)` 在 $H=W=1$ 时将发生 $0/0$ 奇异（PyTorch `nn.BatchNorm2d` 会直接抛出 `ValueError`）。`x.shape[0] < 2` 保护分支（第 `152` 行）保证模型在任意合法维度（含 $B=1, E=1, F=1$）下前向/反向数值有限。

#### （2）训练态且 `B >= 2` 的 200 步线性预热重归一化分支（第 `158–187` 行）

设单通道批元素总数为 $M = B \cdot H \cdot W$（`elems_per_channel = x.numel() // self.channels`，第 `175` 行）：

1. **批内一、二阶统计量（第 `158–160` 行）**：

$$
\mu_{B, c} = \frac{1}{M}\sum_{n=1}^{B}\sum_{h=1}^{H}\sum_{w=1}^{W} x_{n,c,h,w}, \qquad \sigma_{B, c}^2 = \frac{1}{M}\sum_{n,h,w} \bigl(x_{n,c,h,w} - \mu_{B, c}\bigr)^2, \qquad \sigma_{B, c} = \sqrt{\sigma_{B, c}^2 + \epsilon}.
$$

2. **200 步线性预热界 $(r_{\max}, d_{\max})$（第 `162–164` 行）**：读取当前已追踪更新步数 $t = \text{num\_batches\_tracked}$，构造单调线性预热系数 $\alpha(t)$ 与双界：

$$
\alpha(t) = \min\!\left(1.0,\; \frac{t}{200}\right), \qquad r_{\max}(t) = 1.0 + 0.5\,\alpha(t) \in [1.0,\, 1.5], \qquad d_{\max}(t) = 0.5\,\alpha(t) \in [0.0,\, 0.5].
$$

   - 在第 `0` 步（$t = 0, \alpha = 0$）：$r_{\max} = 1.0, d_{\max} = 0.0$，强制 $r \equiv 1, d \equiv 0$，即**严格退化为标准 BatchNorm**，使初始化未收敛阶段的滑动统计量不参与校正，避免大梯度震荡；
   - 在 $t \in [1, 199]$ 步：校正窗口随 `running_mean`、`running_var` 收敛同步线性放开；
   - 在 $t \ge 200$ 步（$\alpha = 1.0$）：达到稳态校正界 $r_{\max} = 1.5,\ d_{\max} = 0.5$。

   结合专题六 `100 epochs` 协议下的真实优化总步数：
   - **`100% bs=64`（`800–1,000` 步）**：第 `20–25` 轮即完成 200 步预热；
   - **`12.5% bs=16`（`400–500` 步）**：第 `40–50` 轮完成预热，后半程全量启用 $(1.5, 0.5)$ 校正抑制 `bs=16` 小批与 `7/13` 窗尾批方差漂移；
   - **`12.5% bs=64`（`100–200` 步）**：`Q1/Q2/Q3/Q5`（`200` 步）在整段训练期内渐进线性放开至 $(1.5, 0.5)$，`Q4`（`100` 步）至末轮线性达到 $(1.25, 0.25)$。

3. **带梯度阻断的重归一化变换（第 `165–171`、`187` 行）**：以 $\sigma_{\text{ema}, c} = \sqrt{\sigma_{\text{run}, c}^2 + \epsilon}$ 计算截断校正因子并执行线性仿射变换：

$$
r_c = \operatorname{clip}\!\left(\frac{\operatorname{sg}(\sigma_{B, c})}{\sigma_{\text{ema}, c}},\; \frac{1}{r_{\max}(t)},\; r_{\max}(t)\right), \qquad d_c = \operatorname{clip}\!\left(\frac{\operatorname{sg}(\mu_{B, c}) - \mu_{\text{run}, c}}{\sigma_{\text{ema}, c}},\; -d_{\max}(t),\; d_{\max}(t)\right),
$$

$$
\hat{x}_{n,c,h,w} = \left(\frac{x_{n,c,h,w} - \mu_{B, c}}{\sigma_{B, c}}\right) r_c + d_c, \qquad y_{n,c,h,w} = \gamma_c\,\hat{x}_{n,c,h,w} + \beta_c.
$$

   其中 $\operatorname{sg}(\cdot)$ 对应源码 `.detach()`（第 `167–168` 行）。依据标准链式法则，单通道内任意输入元素 $x_j$（$j \in \{1,\dots,M\}$）的反向梯度满足（cf. Ioffe 2017, Sec. 3, p. 3）：

$$
\frac{\partial \ell}{\partial x_j} = \frac{r_c}{\sigma_{B,c}} \left[\frac{\partial \ell}{\partial \hat{x}_j} - \frac{1}{M}\sum_{k=1}^{M}\frac{\partial \ell}{\partial \hat{x}_k} - \frac{x_j - \mu_{B,c}}{M\,\sigma_{B,c}^2}\sum_{k=1}^{M}\frac{\partial \ell}{\partial \hat{x}_k}(x_k - \mu_{B,c})\right],
$$

   显然仍有 $\sum_{j=1}^M \frac{\partial\ell}{\partial x_j} = 0$ 与 $\sum_{j=1}^M x_j \frac{\partial\ell}{\partial x_j} = 0$，保证平移/放缩零空间不变性不被破坏。

4. **受 `freeze_stats` 控制的运行统计量更新（第 `173–185` 行）**：仅当 `not self.freeze_stats` 时，在 `with torch.no_grad():` 内执行：

$$
s_{B, c}^2 = \begin{cases} \frac{1}{M - 1}\sum_{n,h,w}\bigl(x_{n,c,h,w} - \mu_{B,c}\bigr)^2, & M > 1, \\ \sigma_{B,c}^2, & M \le 1, \end{cases}
$$

$$
\mu_{\text{run}, c} \leftarrow (1 - 0.1)\,\mu_{\text{run}, c} + 0.1\,\mu_{B, c}, \qquad \sigma_{\text{run}, c}^2 \leftarrow (1 - 0.1)\,\sigma_{\text{run}, c}^2 + 0.1\,s_{B, c}^2, \qquad t \leftarrow t + 1.
$$

### 3.2 在 4 阶段双流复残差干流中的嵌入拓扑（第 `203–272` 行）

在 [`_make_bridge_complex_stream`](../../scripts/network_training/neural/models/complex_bridge_proto_net.py#L259-L272) 构建的 `depth_backbone` 与 `lag_backbone` 中，每个通道金字塔包含 4 个 [`_BridgeComplexResBlock`](../../scripts/network_training/neural/models/complex_bridge_proto_net.py#L203-L256)（`base_channels = 16` 时复通道为 `8 -> 16 -> 32 -> 32`，步幅依次为 `(1,1), (2,2), (2,2), (1,2)`）。因为 4 个块均满足 `stride != (1, 1) or in_channels != out_channels`（第 `239` 行），故每个残差块的三个分支（`local_branch` `3×3`、`freq_branch` `1×5` 与下采样 `shortcut` `1×1`）均挂载 1 个归一化层：

$$
\text{总计归一化模块数} = 2\text{（双流）}\times 4\text{（阶段）}\times 3\text{（分支）} = 24\text{ 个 } \text{\_ComplexBatchRenorm2d} = 48\text{ 个 } \text{\_RealBatchRenorm2d}.
$$

### 3.3 `_preserve_norm_stats()` 干净支持集统计隔离机制（第 `618–669`、`901–940` 行）

当 `use_radial_clean=True` 且处于训练态时，[`_encode_features`](../../scripts/network_training/neural/models/complex_bridge_proto_net.py#L901-L940) 按严格顺序执行两次编码前向：

```text
[原始双流 (x_depth_raw, x_lag_raw)]
   ├─► (干净支持通路, lines 902-925): with torch.no_grad(), self._preserve_norm_stats():
   │      1) 进入上下文: 对全部 _RealBatchRenorm2d 备份 (freeze_stats, rm, rv, nbt) 并置 freeze_stats=True;
   │                   对全部 nn.BatchNorm2d 备份 (rm, rv, nbt)  [兼容 use_batch_renorm=False]
   │      2) 保持 module.training == True 前向计算 z_dir_clean, u_clean, z_str_clean
   │      3) 仅基于 u_clean 更新 radial_ready 与径向声压缓冲 (running_u_mean, running_u_std)
   │      4) 退出上下文 (finally): 在 torch.no_grad() 下恢复所有备份的 rm, rv, nbt 与 freeze_stats
   │
   └─► (增广查询通路, lines 927-930): (x_depth_q, x_lag_q) = self.filter_mix(x_depth_raw, x_lag_raw)
          1) 带梯度前向计算 h_cal, z_dir, u_q, z_str (is_clean_pass=False)
          2) 更新 BatchNorm/BatchRenorm 运行统计量与 num_batches_tracked (+1)
          3) 仅在此通路更新对比度校准缓冲 running_cv (lines 840-846)
```

**关键设计辨析——为什么不直接对骨干调用 `.eval()` 来做干净前向？**
若在干净前向期间临时将骨干切至 `.eval()`，会使干净通路突然改用 `running_mean / running_var` 归一化，而同一步的查询通路仍使用当前批 $(\mu_B, \sigma_B)$ 与预热因子 $(r, d)$ 归一化——这将在预热前期（`t < 200`）或启用 `use_batch_renorm=False` 时人为引入两路特征尺度的系统错位。相反，[`_preserve_norm_stats`](../../scripts/network_training/neural/models/complex_bridge_proto_net.py#L618-L669) 让模型**保持在 `train()` 模式**完成干净前向，同时通过 `freeze_stats = True` 与 `finally:` 快照回滚机制，保证：
1. 每步训练后 `num_batches_tracked` **精确递增 `1`**（单测 [`test_clean_support_refresh_norm_stat_preservation_and_ema_retention`](../../scripts/network_training/neural/tests/test_complex_bridge_proto_net.py#L388-L459) 针对 `use_batch_renorm ∈ {True, False}` 双路强校验通过）；
2. `running_mean`、`running_var` 与 `running_cv` 完全不受未增广通路二次刷写干扰；
3. 径向对数声压基准 `(running_u_mean, running_u_std)` 仅在干净通路上更新，彻底杜绝 `FilterMix` 的 `[0.35, 2.85]` 能量波动污染径向标尺。

---

## 4. `use_batch_renorm` 开关分析、LOO 消融与 `2×2` 正交析因实证

### 4.1 开关契约与容量零开销特性

- **配置与 CLI 接入**：[`RbdComplexBridgeProtoNetConfig` / `ScmComplexBridgeProtoNetConfig`](../../scripts/network_training/neural/models/configs.py#L272-L292) 默认 `use_batch_renorm: bool = True`；可通过 CLI `--no-bproto-batch-renorm`（[`cli.py#L246`](../../scripts/network_training/neural/cli.py#L246)、[`training.py#L121,L148,L328`](../../scripts/network_training/neural/training.py#L121)）显式置为 `False`，使 `_BridgeComplexResBlock`（第 `216` 行）回退至标准 `ComplexBatchNorm2d`。
- **零额外参数**：开启或关闭 `use_batch_renorm` 时，模型总参数量完全不变（`168,084` `SCM` / `167,844` `RBD`；见[专题六报告表 2-1](../../doc/report/06-bridge-proto-sota-report.md#23-模型容量与位级退化等价核验diagnosticsjson)）。当四个布尔开关同置为 `False` 时，模型退化为 `120,834` / `120,594` 参数，与 `Bridge A` 在前向、损失与原型刷新上绝对误差 `< 1e-6`。

### 4.2 Part B LOO 消融实证（[专题六报告 §5.1, 表 5-1](../../doc/report/06-bridge-proto-sota-report.md#51-h3-检验四组件-leave-one-out-正交消融100-vs-125bs64)）

在 `batch_size = 64` 下的 LOO 剥离实验中（$\Delta\text{MAE}_{\text{vs Full}} = \text{MAE}(\text{w/o BatchRenorm}) - \text{MAE}(\text{Full}) > 0$ 表示 `BatchRenorm` 提供正向净收益）：
- **`100%` 满样本**：剥离 `BatchRenorm` 在 `SCM Q1–Q4` 恶化 **`+0.74 ± 0.80 m`**（`82.76 -> 83.50 m`），在 `All Q1–Q5` 恶化 **`+0.70 ± 0.54 m`**（`85.99 -> 86.69 m`）；
- **`12.5%` 极小样本（含尾批）**：剥离 `BatchRenorm` 在 `SCM Q1–Q4` 恶化 **`+2.22 ± 2.94 m`**（`93.05 -> 95.27 m`），`All Q1–Q5` 恶化 **`+1.81 ± 1.97 m`**（`97.24 -> 99.05 m`）。其中尾批仅 `7` 窗的宽带 `Q3 @ 12.5%` 恶化高达 **`+7.77 ± 16.21 m`**（`80.91 -> 88.67 m`），`Q2 @ 12.5%` 恶化 **`+3.65 ± 7.34 m`**。唯一例外是恰好无尾批跳变的 `Q4 @ 12.5%`（`61` 窗构成 `bs=64` 单一整批，标准 `BatchNorm` 略优 `-3.43 m`）。

### 4.3 Part C `BatchRenorm × BatchSize` `2×2` 正交析因实证（[专题六报告 §5.2, 表 5-2](../../doc/report/06-bridge-proto-sota-report.md#52-h4-检验batchrenorm--batchsize-正交-22-析因实验25-与-125)）

定义交互项 $I = \bigl(\text{MAE}_{\text{BatchRenorm},16} - \text{MAE}_{\text{BatchRenorm},64}\bigr) - \bigl(\text{MAE}_{\text{BatchNorm},16} - \text{MAE}_{\text{BatchNorm},64}\bigr)$（$I < 0$ 表示 `BatchRenorm` 抑制小批统计噪声、释放小批更新步数红利）：

| 汇总范围 | 密度 | `BatchNorm bs=64 -> 16` ($\Delta$) | `BatchRenorm bs=64 -> 16` ($\Delta$) | `Renorm@16` 净增益 (`BN16 -> BRN16`) | 正交交互项 $I$ (`m`) | 历史对照：`Bridge A 16-64` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **`SCM Q1–Q4`** | `25%` (`s=4`) | `— -> 89.49 ± 3.26` | `92.09 -> 86.72` (**`-5.38 ± 2.14`**) | **`-2.77 ± 2.72`** | — | `-2.08 ± 1.20` |
| **`All Q1–Q5`** | `25%` (`s=4`) | `— -> 92.19 ± 3.56` | `95.02 -> 89.96` (**`-5.06 ± 2.17`**) | **`-2.24 ± 2.18`** | — | `-1.72 ± 0.55` |
| **`SCM Q1–Q4`** | `12.5%` (`s=8`) | `95.27 -> 94.99` (`-0.28 ± 5.41`) | `93.05 -> 92.05` (**`-1.00 ± 3.97`**) | **`-2.93 ± 1.16`** | **`-0.72 ± 1.95`** | **`+4.94 ± 4.40`** |
| **`All Q1–Q5`** | `12.5%` (`s=8`) | `99.05 -> 98.76` (`-0.29 ± 4.25`) | `97.24 -> 95.99` (**`-1.25 ± 3.35`**) | **`-2.78 ± 0.64`** | **`-0.96 ± 1.38`** | **`+4.01 ± 3.76`** |

结论极其清晰：**`ComplexBatchRenorm2d` 彻底逆转了 `Bridge A` 在 `12.5% bs=64 -> 16` 下的反常退化**；在 `bs=16` 下，无论 `25%` 还是 `12.5%`，`BatchRenorm` 在 **`Q1–Q5` 全部五个单象限上 100% 一致击败标准 `ComplexBatchNorm2d`**（`12.5% bs=16`: `Q1 -2.50 m`、`Q2 -4.26 m`、`Q3 -3.68 m`、`Q4 -1.30 m`、`Q5 -2.14 m`），同时使 `BProto_Full_bs16 @ 12.5%` 的跨种子标准差压缩至全矩阵最低（`±2.88 m` `SCM` / `±3.35 m` `All Q1–Q5`，较 `Bridge A bs=64` 的 `±8.78 m` 缩小 `3×`）。

---

## 5. 参考文献

1. **Ioffe, S.** (2017). Batch renormalization: Towards reducing minibatch dependence in batch-normalized models. *Advances in Neural Information Processing Systems (NeurIPS)*, `arXiv:1702.03275v2`（本地 PDF：[`Batch Renormalization Towards Reducing Minibatch Dependence in Batch-Normalized Models.pdf`](../papers_reference/architecture_papers/Batch%20Renormalization%20Towards%20Reducing%20Minibatch%20Dependence%20in%20Batch-Normalized%20Models.pdf)，Sec. 1–3, Algorithm 1, pp. 1–4; Sec. 4, pp. 4–6）.
2. **Trabelsi, C., Bilaniuk, O., Zhang, Y., Serdyuk, D., Subramanian, S., Santos, J. F., Mehri, S., Rostamzadeh, N., Bengio, Y., & Pal, C. J.** (2018). Deep complex networks. *International Conference on Learning Representations (ICLR)*, `arXiv:1705.09792`（本地 PDF：[`Deep Complex Networks.pdf`](../papers_reference/architecture_papers/Deep%20Complex%20Networks.pdf)，Sec. 3.5, p. 5；说明：本文档所述 `_ComplexBatchRenorm2d` 与 `heads.py:ComplexBatchNorm2d` 采用独立实/虚边际归一化而非 Trabelsi 2018 的 $2\times 2$ 复协方差矩阵白化，以保持零额外参数及 `Bridge A` 退化等价）.
