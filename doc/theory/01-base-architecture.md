# 01. `CPK-Base` 架构模块

> **定位**：本文定义 `CPK-Base` 前向计算的五个模块，`CPK-Net` 沿用全部五个模块。只在训练时起作用的机制见 [02 训练机制](02-base-training.md)，模块总图见[总纲](00-overview.md) §1.1，对照设计见[架构消融任务书](../experiments/ablation/architecture/README.md)。

| 模块 | 一句话机制 | 关键参数 | 章节 |
| :--- | :--- | :--- | :---: |
| ① 双流深度–空间滞后表征前端（*Dual-Stream Depth–Lag Front-End*） | 将 `SCM` 或 `RBD` 重排为规则 $[M,F]$ 网格上的多基线深度流和空间滞后流 | `0` 可训练参数；$M=21$、$F\in\{22,64\}$；$C_d=5$（`SCM`）或 $4$（`RBD`），$C_l=2$ | §1 |
| ② 多尺度复值残差编码器（*Multiscale Complex Residual Encoder*, **MCRE**） | 三分支复残差块独立编码两流，先取复模长再池化，得到 64 维非负特征 $\mathbf h$ | `103,808`（`SCM`）/ `103,568`（`RBD`）参数，约占 `CPK-Net` 的 `61.76%`；通道 `8 -> 16 -> 32 -> 32` | §2 |
| ③ 方向嵌入投影 | 将 $\mathbf h$ 投影并归一化为单位嵌入 $\mathbf z\in\mathbb S^{63}$ | 层归一化与两层投影 | §3 |
| ④ 原型核回归 | 按余弦相似度对支持集的距离标签做核加权插值 | $\gamma_{\mathrm{dir}}\in[2,50]$，初值 `12.0` | §4 |
| ⑤ 局部残差修正 | 由 $\mathbf h$ 和嵌入差给出有界修正量 | 上界 `0.60`（归一化单位） | §5 |

**审稿边界红线**

1. SwellEx-96 `S5` 的测距标签是**基于拖船轨迹的水平距离代理**。跨 CPA 距离重叠切分检验**同事件跨 CPA 航段泛化**，不能推出超出训练距离域或跨海区的结论。
2. 滞后流按阵元索引滞后做对角平均。将其解释为单一物理间距的无偏空间协方差，须假设等间距与空间平稳。
3. `9s` 窗下 `SCM`（`17×1s` 快拍外积平均）与 `RBD`（`9s` 长窗单快拍外积）是不同的统计估计，频格与样本预算也不同，见 §6.1。
4. 无偏置复卷积对全局相位旋转等变，`ModReLU` 在非零激活区保持相位，但**实虚独立仿射的 BN/BRN 一般会破坏整个骨干的严格全局复旋转等变性**。
5. 零填充与步幅下采样不支持严格平移等变，全局平均池化**不能证明多普勒频移不变性**。$\mathrm{RF}_h=17$ 只是前端网格上卷积路径的名义感受野，不代表原始阵元的完整依赖范围。
6. 实虚独立归一化是规避极小批量 $2\times2$ 复协方差奇异的折中，标准复批归一化在极稀疏小批量（`bs=16`）下存在统计噪声回退。
7. 残差头直接读取 $\mathbf h$，能够绕过原型匹配回归部分距离信息，完整模型的误差不能单独归功于原型核回归。
8. 须区分**测试标签是否落在支持标签区间内**与**模型预测是否越界**，不得宣称全部预测窗零越界，反例见 §5.3。

---

## 1. 模块 ①：双流深度–空间滞后表征前端

```mermaid
flowchart LR
    X["复数观测输入 X (SCM: P=231xF 或 RBD: M=21xF)"] --> SC["阵元数值尺度调整 (SCM 乘 M; RBD 乘 sqrt(M))"]
    SC --> D1["多基线互谱抽取与保相平方根压缩 S(.)"]
    SC --> L1["按阵元索引滞后做对角平均 (权重 1/(M-l))"]
    D1 --> XDEP["深度-频率流 X_dep (SCM: C_d=5; RBD: C_d=4; 网格 M x F)"]
    L1 --> L2["双尺度拼接: 线性滞后流 + 压缩滞后流 S(.)"]
    L2 --> XLAG["空间滞后流 X_lag (双路统一 C_l=2; 网格 M x F)"]
    XDEP --> MCRE["送入 MCRE 双流编码器（训练时先经 PP-SEA 增广）"]
    XLAG --> MCRE
```

### 1.1 浅海波导垂直线列阵观测模型与 `RBD` / `SCM` 输入契约

在 SwellEx-96 浅海垂直线列阵（Vertical Line Array, VLA；阵元数 $M=21$，按阵元序号 $1,\dots,M$ 对应严格递增的接收深度 $z_1 < z_2 < \dots < z_M$）被动声源测距任务中，接收阵元在频点 $f$ 上的单快拍频域复声压矢量遵循简正波叠加观测模型（Niu, Reeves, & Gerstoft, *JASA* 2017, Section II.A, p. 1177, Eq. (1)）：

$$\mathbf{p}(f) = S(f)\,\mathbf{g}(f, r, z_s) + \boldsymbol{\epsilon}(f) \in \mathbb{C}^{M},$$

其中 $S(f)$ 为未知声源复频谱，$\mathbf{g}(f, r, z_s)$ 为取决于声源水平距离 $r$ 与深度 $z_s$ 的浅海波导格林函数矢量（在 SwellEx-96 `S5` 基准评测中，监督测距标签取**基于拖船轨迹的水平距离代理**，即由拖船与垂直线列阵经纬度计算并按分析窗中心插值的地表水平距离，而非分别针对各拖曳投射器的三维物理声源斜距），$\boldsymbol{\epsilon}(f)$ 为加性海洋环境噪声。为降低未知源谱幅度 $|S(f)|$ 的直接依赖并在外积中抵消随机源相位，Niu et al. (2017, Section II.A, p. 1177, Eqs. (2)–(3)) 对单快拍复声压逐频执行单位 $\ell_2$ 归一化，并在 $N_s$ 个快拍上构建平均归一化样本协方差矩阵（Sample Covariance Matrix, `SCM`）：

$$\tilde{\mathbf{p}}_s(f) = \frac{\mathbf{p}_s(f)}{\|\mathbf{p}_s(f)\|_2} = \frac{\mathbf{p}_s(f)}{\sqrt{\sum_{m=1}^{M} |p_{s,m}(f)|^2}}, \qquad \mathbf{C}(f) = \frac{1}{N_s}\sum_{s=1}^{N_s} \tilde{\mathbf{p}}_s(f)\tilde{\mathbf{p}}_s^{\mathrm{H}}(f) \in \mathbb{C}^{M \times M}.$$

**输入归一化特征的物理统计边界（重要澄清）**：实际数据生成中，`SCM` 对每个频点的每个快拍执行单位 $\ell_2$ 归一化并设有数值下限 $10^{-12}$（因此 $\operatorname{tr}(\mathbf{C}(f)) = 1$ 需满足参与平均的各快拍范数均达到该归一化下限），`RBD` 的阵元复谱同样在逐频点上做单位 $\ell_2$ 归一化。需要指出的是，Niu et al. (2017, Section II.A) 仅借单快拍归一化降低对源幅度 $|S(f)|$ 的依赖，并未据此断言柱面扩展信噪比衰减（$\mathrm{SNR}(r) \propto r^{-1}$）蕴含全部非对角互谱或深层特征幅值随距离单调衰减；事实上，该单调性推导并不成立，原因有三：
1. **导向矢量外积的距离变化可抵消或反转信噪比包络**：即便在空间不相关白噪声协方差近似下，非对角元素仍包含随距离演化的单位导向矢量外积 $\hat{g}_p(f, r)\hat{g}_q^*(f, r)$。例如在二阵元情形下，若近距离单位导向矢量为 $(1, 0)^\top$、远距离为 $(1, 1)^\top/\sqrt{2}$，则尽管信噪比随距离下降，非对角互谱模长反而由 $0$ 增至非零；
2. **归一化外积的期望不等同于未归一化协方差除以期望功率**：$\mathbb{E}\bigl[\tilde{\mathbf{p}}_s(f)\tilde{\mathbf{p}}_s^{\mathrm{H}}(f)\bigr]$ 一般不能普遍改写为 $\mathbb{E}[\mathbf{p}_s\mathbf{p}_s^{\mathrm{H}}] / \mathbb{E}[\|\mathbf{p}_s\|_2^2]$；
3. **多因素联合调制**：声源辐射幅度、背景环境噪声、多阶简正波干涉以及地声环境变化均共同影响观测互谱与相对幅值。

因此，本理论系列在指代输入与中间表征时，统一以**归一化互谱、相对幅值或学习后的特征幅值**表述，而不假定其服从距离单调的柱面扩展衰减律。同时，外积中的 $S(f)S^*(f) = |S(f)|^2$ 抵消了未知源相位，使 $\mathbf{C}(f)$ 的非对角元素承载跨阵元空间干涉相位与相对幅值结构。为兼顾波束域复声压表征（`RBD`）与二阶互谱表征（`SCM`），本框架定义了如表 1-1 所示的双路由复张量输入契约。

| 输入路由 | 复张量逻辑形状 | 实虚通道存储形状 | 物理定义与轴语义 |
| :--- | :---: | :---: | :--- |
| **`RBD`** | $\mathbb{C}^{B \times M \times F}$ | $\mathbb{R}^{B \times 2 \times M \times F}$ | 波束形成等效复声压估计（通道 `0` 实部、`1` 虚部）；$M=21$ 阵元按接收深度严格递增；有效频点阵元复谱逐频经单位 $\ell_2$ 归一化 |
| **`SCM`** | $\mathbb{C}^{B \times P \times F}$ | $\mathbb{R}^{B \times 2 \times P \times F}$ | $N_s$ 快拍逐频单位 $\ell_2$ 归一化（下限 $10^{-12}$）平均互谱矩阵的对角线与上三角阵元对（$1 \le p \le q \le M$），共 $P = M(M+1)/2 = 231$ 行，按 **1-based 列主序**打包存储 |

在频域维度上，SwellEx-96 `S5` 基准评测覆盖两类选频配置：离散导频集合 `f22`（`Q1/Q2/Q5`，$F=22$ 个离散声源导频点）与梅尔目标频率吸附频点集合 `f64`（`Q3/Q4`，在 `[1, 750]` Hz 范围内将梅尔标度目标频率吸附至对应 FFT 频格所得的 $F=64$ 个离散频点）。

### 1.2 为何必须以双流物理网格替代直接卷积与逐样本标量标准化

若直接将打包后的三维复张量送入常规二维卷积网络并施加加载器逐样本（instance-level）实/虚独立标量标准化（对每个样本沿空间/阵元对与频率两维独立标准化），将引发三项根本性的物理与几何失配：

1. **打包上三角阵元对的空间非局域性与换行折返伪影**：在 `SCM` 路线中，长度为 $P=231$ 的行维是按列主序线性展开的上三角阵元对序列：
   $$(1,1),\; (1,2),(2,2),\; (1,3),(2,3),(3,3),\; \dots$$
   当行索引从第 $q$ 列底部的自功率项 $(q,q)$ 跨越至第 $q+1$ 列顶部的跨阵元项 $(1,q+1)$ 时，物理水听器位置发生从深阵元到最浅阵元的剧烈跳变。二维局部卷积核跨越此类人为换行边界时，会将毫无局部几何邻接关系的阵元对强制混叠。
2. **加载器逐样本实/虚独立标量标准化同时破坏复相位角与跨样本相对幅值分布**：若在数据加载器中对每个样本沿空间/阵元对与频率两维分别对实部和虚部施加零均值、单位方差标量标准化，不等值的平移与方差缩放会一方面系统性扭曲任意互谱元素的跨阵元复相位角 $\arg(C_{pq})$ 与 Hermitian 正半定物理结构，另一方面将全部样本强制缩放至同一标量方差，抹平跨样本的归一化互谱相对幅值与能量分布差异。因此，`CPK-Base` 与 `CPK-Net` 全程禁用加载器逐样本实/虚独立标量标准化。
3. **绝对深度模态与阵元索引滞后平均的坐标互补性**：浅海垂直线列阵上的简正波声场可展开为 $p(z_m, f) \approx \sum_n A_n \psi_n(z_m)\,e^{\mathrm{j} k_{rn} r}$。其中：
   - **绝对深度–频率网格 $(z_m, f)$** 直接刻画各阶简正波深度模态振型 $\psi_n(z_m)$ 的空间包络及局部相邻基线相位梯度；
   - **空间滞后–频率网格 $(l, f)$** 通过**按阵元索引滞后 $l$ 做对角平均（权重 $1/(M-l)$）**汇聚跨阵元互谱，平滑单阵元局部零点与局部起伏。需要说明的是，SWellEx-96 实际 VLA 存在缺阵元与轻微倾斜（相邻有效阵元间距约为 $5.62\text{ m}$ 或 $11.24\text{ m}$），因此将按阵元索引滞后得到的对角平均解释为单一物理间距上的无偏空间协方差估计，须以等间距阵元布置与适当的空间平稳性假设为前提。

基于上述机理，本前端在不引入任何可训练参数的前提下，将 `SCM` 与 `RBD` 输入统一重映射为尺寸严格对齐的规则二维物理网格 $[M, F]$ 上的双流复张量 $(\mathbf{X}_{\mathrm{dep}}, \mathbf{X}_{\mathrm{lag}})$，使下游编码器在首层之后实现 100% 路线对称。

### 1.3 阵元数精确反演与列主序对称查找表

对于 `SCM` 输入，上三角阵元对总数 $P$ 与阵元数 $M$ 满足三角形数恒等式 $P = M(M+1)/2$。由整数精确判别式可唯一反演阵元数：

$$\Delta = 1 + 8P, \qquad M = \frac{\sqrt{1 + 8P} - 1}{2},$$

并强制满足整数平方条件 $\lfloor\sqrt{\Delta}\rfloor^2 = \Delta$ 且 $\sqrt{\Delta} - 1$ 为偶数。当 $P=231$ 时，$\Delta = 1849 = 43^2$，精确还原 $M=21$。

随后构造 0-based 对称索引查找表 $\mathbf{T} \in \{0, \dots, P-1\}^{M \times M}$，按列 $q = 0, \dots, M-1$、行 $p = 0, \dots, q$ 递增映射至线性打包位置：

$$T[p, q] = T[q, p] = \frac{q(q+1)}{2} + p, \qquad 0 \le p \le q < M.$$

**命题 1.1（上三角访问的共轭符号不变性）**：尽管互谱矩阵满足 Hermitian 共轭对称 $C_{qp} = C_{pq}^*$，本前端的全部多基线深度抽取索引 $(m, m+d)$ 与滞后平均索引 $(m, m+l)$ 均严格满足非负偏移条件 $p = m \le q = m + d$（或 $m + l$）。因此，前端通过 $\mathbf{T}$ 提取的全部复元素均落于上三角与主对角线内，无需对虚部执行共轭取反即可保持原始相位符号严格一致。

### 1.4 按阵元索引滞后的对角平均权重

针对阵元索引滞后阶数 $l \in \{0, 1, \dots, M-1\}$，有效阵元对集合为 $\{(m, m+l)\}_{m=0}^{M-1-l}$，其基数为 $V_l = M - l$。定义长度固定的对角平均权重矩阵 $\mathbf{W}_{\mathrm{lag}} \in \mathbb{R}^{M \times M}$：

$$W_{\mathrm{lag}}[l, m] = \begin{cases} \dfrac{1}{M - l}, & 0 \le m < M - l, \\[6pt] 0, & M - l \le m < M. \end{cases}$$

越界尾槽位（$m \ge M - l$）在加权求和中被精确置零。采用权重 $1/(M-l)$ 对同索引滞后阶 $l$ 的有效阵元对求平均，消除了有效采样对数量随滞后阶数 $l$ 线性衰减所引起的系统性幅值斜坡畸变，使不同滞后阶在同一数值尺度下可直接比较。需要说明的是，由于 SWellEx-96 VLA 存在缺阵元与轻微倾斜（相邻有效阵元间距约为 $5.62\text{ m}$ 或 $11.24\text{ m}$），同一索引滞后 $l$ 可能对应不同的实际垂直间距；将该对角平均解释为单一物理间距上的无偏空间协方差估计，须依赖等间距阵元布置与适当的空间平稳性假设。

### 1.5 保相平方根动态范围压缩算子 $\mathcal{S}(\cdot)$

为缓解归一化互谱矩阵二次外积动态范围过大对局部卷积核的淹没效应并调整数值尺度，定义平滑保相平方根压缩算子 $\mathcal{S}: \mathbb{C} \to \mathbb{C}$。对任意复数 $z = z_r + \mathrm{j}\,z_i$：

$$|z|_{\varepsilon} = \sqrt{z_r^2 + z_i^2 + \varepsilon_1}, \qquad \varepsilon_1 = 1.0 \times 10^{-8},$$

$$s(z) = \bigl(|z|_{\varepsilon} + \varepsilon_2\bigr)^{-1/2}, \qquad \varepsilon_2 = 1.0 \times 10^{-6},$$

$$\mathcal{S}(z_r + \mathrm{j}\,z_i) = s(z)\,z_r + \mathrm{j}\,s(z)\,z_i.$$

**定理 1.1（$\mathcal{S}(\cdot)$ 的相位不变性、数值尺度压缩与梯度有界性）**：对任意非零复数 $z \in \mathbb{C}\setminus\{0\}$：
1. **严格零相位畸变**：因缩放标量 $s(z) > 0$ 为严格正实函数，故输出辐角满足 $\arg\bigl(\mathcal{S}(z)\bigr) = \arg(z)$，任意跨阵元或跨频点相位差零畸变。
2. **动态范围平方根压缩与双路数值尺度对齐**：在主信号区 $|z| \gg \varepsilon_2$ 上，输出模长满足 $|\mathcal{S}(z)| \approx \sqrt{|z|}$。由于 `SCM` 与 `RBD` 均已逐频做单位 $\ell_2$ 归一化，此压缩用于**调整数值尺度**而非恢复物理绝对声压级（SPL），可将二阶归一化互谱元素的动态范围压缩至与归一化 `RBD` 复谱幅值同量级的数值尺度，避免高能量自功率对角线淹没次强跨阵元干涉纹理。
3. **零点奇异消除与相对幅值保留**：相较于将全部复数硬投影至单位圆的相位白化算子 $z / \sqrt{|z|^2 + \varepsilon}$（该算子会把极低能量纯噪声频点等权放大至单位模长），$\mathcal{S}(\cdot)$ 既通过 $\varepsilon_1, \varepsilon_2$ 保证了 $z \to 0$ 处的梯度光滑有界，又保留了频点间与跨样本的归一化互谱相对幅值排序。

### 1.6 双路由物理前端构造与张量维度汇总

由于数据生成阶段对 `SCM` 单快拍复声压按 $\|\tilde{\mathbf{p}}\|_2 = 1$（下限 $10^{-12}$）逐频归一化（有效快拍下阵元平均自功率为 $1/M$），而 `RBD` 阵元复谱同样逐频经单位 $\ell_2$ 归一化（单阵元典型幅值量级为 $1/\sqrt{M}$），两类前端首先施加阵元数**数值尺度调整因子**，将输入特征调整至 $O(1)$ 数值量级（$M=21$ 时 `SCM` 乘 $21.0$，`RBD` 乘 $\sqrt{21} \approx 4.5826$；该乘法仅用于调整数值尺度，并不恢复物理绝对声压级或距离单调的柱面扩展尺度）：

- **`SCM` 路线数值尺度调整**：$C^{\mathrm{sc}}_{pq}[b, f] = M \cdot C_{pq}[b, f]$；
- **`RBD` 路线数值尺度调整**：$p^{\mathrm{sc}}_{m}[b, f] = \sqrt{M} \cdot p_{m}[b, f]$。

在此基础上，双流复张量的精确构造如下（均采用通道分割存储，即前一半实通道为实部、后一半为虚部）：

#### （1）`SCM` 双流前端（$C_d = 5,\; C_l = 2$）

- **多基线深度–频率流 $\mathbf{X}_{\mathrm{dep}} \in \mathbb{C}^{B \times 5 \times M \times F}$**：选取 5 组呈近似倍增跨度的基线偏移 $d_k \in \{0, 1, 2, 4, 8\}$（在 $M=21$ 上覆盖自功率剖面至跨 8 个阵元索引步长的垂直子孔径），经保相平方根压缩并在深度末端零填充 $d_k$ 行对齐至长度 $M$：
  $$\bigl[\mathbf{X}_{\mathrm{dep}}\bigr]_{b, k, m, f} = \begin{cases} \mathcal{S}\!\bigl(C^{\mathrm{sc}}_{m,\, m+d_k}[b, f]\bigr), & 0 \le m < M - d_k, \\ 0, & M - d_k \le m < M, \end{cases} \qquad k = 0, \dots, 4.$$
- **空间滞后流 $\mathbf{X}_{\mathrm{lag}} \in \mathbb{C}^{B \times 2 \times M \times F}$**：沿阵元索引滞后阶 $l = 0, \dots, M-1$ 按权重 $1/(M-l)$ 做对角平均并计算其保相平方根压缩，并列堆叠为 2 个复通道（线性滞后互谱尺度 + 平方根压缩数值尺度）：
  $$L_{b, l, f} = \frac{1}{M - l}\sum_{m=0}^{M-1-l} C^{\mathrm{sc}}_{m,\, m+l}[b, f], \qquad \tilde{L}_{b, l, f} = \mathcal{S}\bigl(L_{b, l, f}\bigr),$$
  $$\mathbf{X}_{\mathrm{lag}}[b, :, l, f] = \bigl[\,L_{b, l, f},\; \tilde{L}_{b, l, f}\,\bigr]^\top \in \mathbb{C}^2.$$

#### （2）`RBD` 双流前端（$C_d = 4,\; C_l = 2$）

- **复声压 + 多基线互谱深度流 $\mathbf{X}_{\mathrm{dep}} \in \mathbb{C}^{B \times 4 \times M \times F}$**：
  - 复通道 $k=0$ 直接保留数值尺度调整后的波束复声压 $p^{\mathrm{sc}}_{m}[b, f]$，完整保留沿深度轴的复数模态振型符号与相位；
  - 复通道 $k \in \{1, 2, 3\}$ 对偏移 $d_k \in \{1, 2, 4\}$ 显式计算共轭互谱乘积并经 $\mathcal{S}(\cdot)$ 压缩与底部零填充对齐：
    $$\bigl[\mathbf{X}_{\mathrm{dep}}\bigr]_{b, k, m, f} = \begin{cases} \mathcal{S}\!\Bigl(p^{\mathrm{sc}}_{m}[b, f]\,\bigl(p^{\mathrm{sc}}_{m+d_k}[b, f]\bigr)^*\Bigr), & 0 \le m < M - d_k, \\ 0, & M - d_k \le m < M. \end{cases}$$
- **空间滞后流 $\mathbf{X}_{\mathrm{lag}} \in \mathbb{C}^{B \times 2 \times M \times F}$**：利用共轭滞后外积按阵元索引滞后做对角平均（权重 $1/(M-l)$）并堆叠双尺度通道：
  $$L_{b, l, f} = \frac{1}{M - l}\sum_{m=0}^{M-1-l} p^{\mathrm{sc}}_{m}[b, f]\,\bigl(p^{\mathrm{sc}}_{m+l}[b, f]\bigr)^* = \frac{1}{M-l}\sum_{m=0}^{M-1-l} M \cdot p_{b,m,f}\,p_{b,m+l,f}^*,$$
  $$\mathbf{X}_{\mathrm{lag}}[b, :, l, f] = \bigl[\,L_{b, l, f},\; \mathcal{S}(L_{b, l, f})\,\bigr]^\top \in \mathbb{C}^2.$$

在单快拍条件下，两条路线的滞后流 $\mathbf{X}_{\mathrm{lag}}$ 具有**完全同构的数学定义**，且复通道数严格均为 $C_l = 2$（4 个实通道）。

| 张量对象 | 复通道数 | 实虚分割维度（$M=21$） | 通道物理语义 | 可训练参数量 |
| :--- | :---: | :---: | :--- | :---: |
| `SCM` 输入 $\mathbf{X}$ | $1$ | $[B, 2, 231, F]$ | 上三角归一化互谱矩阵（列主序 $p \le q$） | — |
| `RBD` 输入 $\mathbf{X}$ | $1$ | $[B, 2, 21, F]$ | 归一化波束形成等效复声压 | — |
| `SCM` 深度流 $\mathbf{X}_{\mathrm{dep}}$ | $C_d = 5$ | $[B, 10, 21, F]$ | 偏移 $\{0,1,2,4,8\}$ 保相平方根压缩互谱 | **`0`** |
| `RBD` 深度流 $\mathbf{X}_{\mathrm{dep}}$ | $C_d = 4$ | $[B, 8, 21, F]$ | 复声压 + 偏移 $\{1,2,4\}$ 保相平方根压缩互谱 | **`0`** |
| 双路滞后流 $\mathbf{X}_{\mathrm{lag}}$ | $C_l = 2$ | $[B, 4, 21, F]$ | 按索引滞后对角平均互谱 $L$ + 平方根压缩滞后互谱 $\mathcal{S}(L)$ | **`0`** |

> **双路由参数差勘正说明**：双路滞后流输入复通道数严格均为 $C_l = 2$（4 个实通道）。因此，在 `CPK-Base`（`120,834` vs `120,594`）与完整 `CPK-Net`（`168,084` vs `167,844`）的全部架构配置下，`SCM` 与 `RBD` 全网恒定仅差 **`240`** 个可训练参数，其唯一来源正是深度流首阶段卷积输入复通道数 $C_d = 5$ 与 $C_d = 4$ 之差（详见§2.6）。

---

## 2. 模块 ②：多尺度复值残差编码器（MCRE）

```mermaid
flowchart TD
    XD["深度-频率流 X_dep (C_d x M x F)"] --> D1["深度干流 Stage 1: C_d -> 8, 步幅 (1,1), 网格 21 x F"]
    XL["空间滞后流 X_lag (C_l=2 x M x F)"] --> L1["滞后干流 Stage 1: 2 -> 8, 步幅 (1,1), 网格 21 x F"]
    D1 --> Z1["首阶段全频复特征拼接 Z^(1) (16 复通道, 21 x F) -> 供给 CIPK"]
    L1 --> Z1
    D1 --> D2["深度干流 Stage 2-4: 8 -> 16 -> 32 -> 32, 步幅 (2,2),(2,2),(1,2)"]
    L1 --> L2["滞后干流 Stage 2-4: 8 -> 16 -> 32 -> 32, 步幅 (2,2),(2,2),(1,2)"]
    subgraph Block["单级多尺度复残差块 (归一化层无缝切换标准复批归一化 / SC-BRN)"]
        direction LR
        B1["局部核 3x3 复卷积 + 归一化"] --> SUM["1/sqrt(3) 尺度合并: (B_local + B_freq + B_shortcut) / sqrt(3)"]
        B2["频轴核 1x5 复卷积 + 归一化"] --> SUM
        B3["1x1 复卷积或恒等捷径"] --> SUM
        SUM --> ACT["保相 ModReLU 激活"]
    end
    D2 --> CAT["双流末端复通道拼接 (64 复通道, 6 x F_4)"]
    L2 --> CAT
    CAT --> MOD["逐点复模长解调 |Z| = sqrt(Re^2 + Im^2 + eps)"]
    MOD --> GAP["二维全局平均池化 -> 非负特征幅值向量 h (64 维)"]
    GAP --> OUT["输出至方向超球面映射 z、URK 径向坐标 u 与 CIPK 对比度校准"]
```

### 2.1 设计动机

经双流深度–空间滞后前端构造的深度流 $\mathbf{X}_{\mathrm{dep}}$（`SCM`: $C_d=5$；`RBD`: $C_d=4$）与空间滞后流 $\mathbf{X}_{\mathrm{lag}}$（$C_l=2$）均为保持水声复相干结构的二维网格张量。在浅海波导中，第 $m$ 阶与第 $n$ 阶简正波干涉形成的水平波数拍频 $\Delta k_{mn} = k_{rm} - k_{rn}$ 同时编码在复波场的**相位梯度**与**跨频幅度条纹**中。作为 `CPK-Base` 与 `CPK-Net` 的共享核心特征提取器，多尺度复值残差编码器（**MCRE**）围绕四项设计与统计考量构建：

1. **复域代数耦合与逐算子相位保真**：以复值卷积替代无复乘法约束的普通实值卷积，并以保相 `ModReLU` 替代实虚独立截断的 `CReLU`。其中无偏置复卷积对全局相位旋转等变，`ModReLU` 在非零激活区保持复相位角；但须明确，引入实虚独立仿射参数的批归一化（BN）或批重归一化（BRN）一般会**破坏整个骨干的严格全局复旋转等变性**，该设计系在相位耦合与极小批量数值稳健性之间的工程权衡。
2. **各向异性多尺度卷积核协同**：并行部署局部 $3\times 3$ 复卷积核（捕捉相邻阵元/索引滞后阶与相邻频点的局部耦合纹理）与沿频率轴延展的 $1\times 5$ 纯频轴复卷积核（在零空间跨越下直接追踪跨频幅度与相位调制）。
3. **三分支 $1/\sqrt{3}$ 尺度校正与紧凑卷积路径感受野**：在三分支残差相加时乘以 $1/\sqrt{3}$，在理想弱相关同方差分支假设下维持单级合并尺度；同时通过四阶段步幅配置使卷积路径在前端网格上的名义空间感受野保持为 $\mathrm{RF}_h = 17$（详见 §2.5、§2.7 对理想条件与完整依赖范围的边界说明）。
4. **先解调复模长再全局池化，保留学习后的特征幅值尺度**：在干流末端先逐点计算复模长、再执行二维全局平均池化，避免周期振荡复相位在空间–频率求和时的代数相消干涉（需要指出，零填充与步幅下采样不支持严格平移等变，全局平均池化仅对其输入特征图位置置换不变，并不能证明多普勒频移不变性）；另一方面，与抹平样本间幅值差异的逐样本归一化不同，基于批归一化/重归一化的 `MCRE` 在 $\mathbf{h}$ 中保留了跨样本的相对幅值与学习后的特征幅值尺度，为下游方向嵌入、径向幅值核（`URK`）与对比度校准（`CIPK`）提供特征幅值信息。

### 2.2 实虚分割复张量表示与复拼接不变量

遵循 Deep Complex Networks（Trabelsi et al., 2018, Section 3.1, p. 4）与 Unitary Evolution RNN（Arjovsky, Shah, & Bengio, 2016, Section 4.1, pp. 3–4）在实数自动微分体系中表达复运算的标准范式，任意 $C$ 通道二维复特征图 $\mathbf{Z} = \mathbf{Z}_r + \mathrm{j}\,\mathbf{Z}_i \in \mathbb{C}^{B \times C \times H \times W}$ 均沿通道维对半存储为实虚分割张量：

$$\mathbf{U} = \bigl[\mathbf{Z}_r,\; \mathbf{Z}_i\bigr] \in \mathbb{R}^{B \times 2C \times H \times W}.$$

当沿通道维拼接多个复张量 $\{\mathbf{Z}^{(1)}, \dots, \mathbf{Z}^{(K)}\}$ 时，必须先分离各张量的实部与虚部，再按 $\bigl[\mathbf{Z}^{(1)}_r, \dots, \mathbf{Z}^{(K)}_r,\; \mathbf{Z}^{(1)}_i, \dots, \mathbf{Z}^{(K)}_i\bigr]$ 的顺序重组，从而在全网任意位置严格维持“前半通道全实部、后半通道全虚部”的结构不变量。

### 2.3 复值二维卷积算子与 `50%` 参数效率

设复卷积核为 $\mathbf{W} = \mathbf{W}_r + \mathrm{j}\,\mathbf{W}_i \in \mathbb{C}^{C_{\mathrm{out}} \times C_{\mathrm{in}} \times k_h \times k_w}$。依据复数乘法分配律（Trabelsi et al., 2018, Section 3.2, p. 4, Eqs. (1)–(2)；Arjovsky et al., 2016, Section 4.1, p. 4, Eq. (7)），二维复卷积定义为：

$$\mathbf{W} * \mathbf{Z} = (\mathbf{W}_r * \mathbf{Z}_r - \mathbf{W}_i * \mathbf{Z}_i) + \mathrm{j}\,(\mathbf{W}_r * \mathbf{Z}_i + \mathbf{W}_i * \mathbf{Z}_r),$$

其等价实数分块线性算子形式为：

$$\begin{bmatrix} \operatorname{Re}(\mathbf{W} * \mathbf{Z}) \\ \operatorname{Im}(\mathbf{W} * \mathbf{Z}) \end{bmatrix} = \begin{bmatrix} \mathbf{W}_r & -\mathbf{W}_i \\ \mathbf{W}_i & \mathbf{W}_r \end{bmatrix} * \begin{bmatrix} \mathbf{Z}_r \\ \mathbf{Z}_i \end{bmatrix}.$$

- **`50%` 参数效率**：在无偏置配置下，从 $C_{\mathrm{in}}$ 到 $C_{\mathrm{out}}$ 个复通道的复卷积包含 $2 C_{\mathrm{in}} C_{\mathrm{out}} k_h k_w$ 个实数权重参数，恰好为同等实通道规模（$2C_{\mathrm{in}} \to 2C_{\mathrm{out}}$）普通二维实卷积（$4 C_{\mathrm{in}} C_{\mathrm{out}} k_h k_w$）的 **`50%`**，同时前向调用 4 次实卷积完成复域相位–幅度耦合（Trabelsi et al., 2018, Section 6.4, p. 17）。
- **权重初始化与方差重定标**：不同于 Trabelsi et al. (2018, Section 3.6, pp. 6–7, Eqs. (8)–(10)) 依赖瑞利（Rayleigh）模长与半酉约束的复初始化，本编码器中每个复卷积分支均紧接复归一化层以显式重定标特征方差，因此直接采用标准 Kaiming 均匀初始化即可确保跨随机种子的稳健收敛。

### 2.4 保相模长修正激活（`ModReLU`）与水声相位保真特性

对第 $c$ 个复通道分配唯一可学习实偏置 $b_c \in \mathbb{R}$（全零初始化），正则化保相模长修正激活定义为（在 Arjovsky et al., 2016, Section 4.2, p. 4, Eq. (8) 基础上加入数值稳定项 $\varepsilon$）：

$$|z|_{\varepsilon} = \sqrt{z_r^2 + z_i^2 + \varepsilon}, \qquad \varepsilon = 1.0 \times 10^{-8},$$

$$\operatorname{ModReLU}(z)_c = \frac{\operatorname{ReLU}\bigl(|z|_{\varepsilon} + b_c\bigr)}{|z|_{\varepsilon} + \varepsilon}\,(z_r + \mathrm{j}\,z_i).$$

该激活函数在水声复网络中具备三项核心理论与数值性质：

1. **正则化可微性边界**：如 Trabelsi et al. (2018, Section 3.3–3.4.1, pp. 4–5, Eq. (3); Appendix Section 6.2–6.3, pp. 16–17, Eqs. (11)–(14)) 所证，$\operatorname{ModReLU}$ 不满足 Cauchy–Riemann 方程，因而不具备复变函数全纯性，但在实值损失函数下可按 $\mathbb{R}^2 \to \mathbb{R}^2$ 广义实链式法则求次梯度。在平方根内与分母同时加入 $\varepsilon = 10^{-8}$，**消除了原点 $z=0$ 处的除零与模长求导奇异**；但在 ReLU 开关边界 $|z|_{\varepsilon} + b_c = 0$ 处**仍存在分段不可微性**。
2. **相对 `CReLU` 的水声相位保真优势**：Arjovsky et al. (2016, p. 4) 指出，对实虚部分别施加 ReLU（即 `CReLU`）会粗暴改变复数相位角（*"brutally impacts the phase of a complex number"*）。尽管 Trabelsi et al. (2018, Section 4.1, pp. 8–9, Table 1; Section 6.7, p. 19, Fig. 6) 在自然图像分类上发现 `CReLU` 优于 `ModReLU`，但在浅海被动声纳复互谱与波束声场中，复相位角直接编码跨阵元波数干涉相移；在 $|z|_{\varepsilon} + b_c > 0$ 的非零激活区，$\operatorname{ModReLU}$ 仅乘以严格正实标量，**保持复相位角 $\arg(z)$ 零畸变**。
3. **正则化死区条件与低幅门控边界**：由 $|z|_{\varepsilon} + b_c \le 0 \iff \sqrt{|z|^2 + \varepsilon} \le -b_c$ 可知，正则化 $\operatorname{ModReLU}$ **仅当 $b_c < -\sqrt{\varepsilon}$**（即 $b_c < -10^{-4}$）时才在原点周围形成正半径死区，其精确边界半径为 $\sqrt{b_c^2 - \varepsilon}$（而非 $|b_c|$）；在初始值 $b_c = 0$ 处，因 $|z|_{\varepsilon} \ge \sqrt{\varepsilon} > 0$，**不存在死区**。此外，低模长本身并不足以唯一识别非相干噪声（相消干涉谷点同样呈现低模长），故该机制应准确理解为可学习的低幅阈值门控。

### 2.5 三分支多尺度复残差块：$1/\sqrt{3}$ 尺度合并与任意尺寸对齐定理

单级多尺度复残差块采用**三分支并行拓扑 + $1/\sqrt{3}$ 尺度合并 + `ModReLU`** 结构。给定输入复张量 $\mathbf{Z}$、步幅 $\mathbf{s} = (s_h, s_w)$ 与输入/输出复通道 $(C_{\mathrm{in}}, C_{\mathrm{out}})$：

$$\mathcal{B}_{\mathrm{local}}(\mathbf{Z}) = \operatorname{Norm}\!\bigl(\operatorname{CConv}_{3\times 3,\,\mathbf{s},\,p=(1,1)}(\mathbf{Z})\bigr),$$

$$\mathcal{B}_{\mathrm{freq}}(\mathbf{Z}) = \operatorname{Norm}\!\bigl(\operatorname{CConv}_{1\times 5,\,\mathbf{s},\,p=(0,2)}(\mathbf{Z})\bigr),$$

$$\mathcal{B}_{\mathrm{shortcut}}(\mathbf{Z}) = \begin{cases} \operatorname{Norm}\!\bigl(\operatorname{CConv}_{1\times 1,\,\mathbf{s},\,p=(0,0)}(\mathbf{Z})\bigr), & \mathbf{s} \ne (1,1)\ \text{或}\ C_{\mathrm{in}} \ne C_{\mathrm{out}}, \\ \mathbf{Z}, & \mathbf{s} = (1,1)\ \text{且}\ C_{\mathrm{in}} = C_{\mathrm{out}}, \end{cases}$$

$$\mathbf{Z}_{\mathrm{out}} = \operatorname{ModReLU}\!\left(\frac{\mathcal{B}_{\mathrm{local}}(\mathbf{Z}) + \mathcal{B}_{\mathrm{freq}}(\mathbf{Z}) + \mathcal{B}_{\mathrm{shortcut}}(\mathbf{Z})}{\sqrt{3}}\right).$$

**性质 2.1（三分支 $1/\sqrt{3}$ 尺度校正的理想化条件）**：在理想化假设下，若三个并行残差分支的输出 $\mathbf{U}_1, \mathbf{U}_2, \mathbf{U}_3$ 近似满足等方差 $\sigma^2$ 且彼此低相关，则引入缩放因子 $1/\sqrt{3}$ 可使单级合并输出的方差维持在与单分支相近的量级：

$$\operatorname{Var}\!\left(\frac{\mathbf{U}_1 + \mathbf{U}_2 + \mathbf{U}_3}{\sqrt{3}}\right) = \frac{1}{3}\sum_{k=1}^{3}\operatorname{Var}(\mathbf{U}_k) + \frac{2}{3}\sum_{1 \le i < j \le 3}\operatorname{Cov}(\mathbf{U}_i, \mathbf{U}_j) \approx \sigma^2.$$

需要明确的是，该结论仅在“分支近似等方差且低相关”的理想化条件下成立；在实际网络中，三个分支共享同一输入且串联了归一化层、恒等捷径与非线性激活，跨多级传播时方差不会按固定常数倍连乘，因此 $1/\sqrt{3}$ 应理解为单级合并尺度的工程校正而非跨 4 级严格方差守恒定理。

**定理 2.2（任意整数输入尺寸下的三分支严格输出对齐）**：对任意正整数网格尺寸 $(H, W) \in \mathbb{Z}_{>0}^2$ 与步幅 $\mathbf{s} = (s_h, s_w) \in \{(1,1), (2,2), (1,2)\}$，三个卷积分支的输出空间–频率尺寸严格相等：
- 当 $s_h = 1$ 时，$3\times 3$（$p_h=1$）、$1\times 5$（$p_h=0$）与 $1\times 1$（$p_h=0$）的高度输出均为 $H$；当 $s_h = 2$ 时，三者高度输出依次为 $\lfloor (H + 2 - 3)/2 \rfloor + 1$、$\lfloor (H - 1)/2 \rfloor + 1$、$\lfloor (H - 1)/2 \rfloor + 1$，恒同等于 $\lceil H/2 \rceil$。
- 当 $s_w = 1$ 时，三者宽度输出均为 $W$；当 $s_w = 2$ 时，三者宽度输出依次为 $\lfloor (W + 2 - 3)/2 \rfloor + 1$、$\lfloor (W + 4 - 5)/2 \rfloor + 1$、$\lfloor (W - 1)/2 \rfloor + 1$，恒同等于 $\lceil W/2 \rceil$。

因此，无论面对奇数阵元 $M=21$ 还是偶数/质数频点数 $F \in \{22, 23, 64\}$，三分支残差相加均无需裁剪或额外补零对齐。

**与 `SC-BRN` 的零额外参数归一化接口及等变性说明**：上述算子中的归一化层 $\operatorname{Norm}(\cdot)$ 在 `CPK-Base` 中采用实虚解耦标准二维批归一化，在完整 `CPK-Net` 中无缝切换为实虚解耦批重归一化（**`SC-BRN`**）。两种归一化层均仅包含实部与虚部各自的仿射缩放和平移参数（每层 $4 C_{\mathrm{out}}$ 个可训练参数），**参数量严格相等（差值为 `0`）**；两者均放弃了 Trabelsi et al. (2018, Section 3.5, pp. 5–6, Eqs. (6)–(7)) 中需对 $2\times 2$ 实虚协方差矩阵求逆平方根 $\mathbf{V}^{-1/2}$ 的复白化方案，以规避极稀疏小批量或极小尾批下的协方差矩阵近奇异风险。同时须明确：尽管无偏置复卷积对全局相位旋转等变、`ModReLU` 在非零激活区保持相位，但上述实虚独立仿射的 BN/BRN 层一般会**破坏整个骨干的严格全局复旋转等变性**。

### 2.6 四阶段通道金字塔与精确参数账本

以基础复通道 $C = 16$ 为基准，深度干流与滞后干流各自堆叠 4 个多尺度复残差块，复通道序列遵循 $C_{\mathrm{in}} \to \max(1, \lfloor C/2 \rfloor) = 8 \to C = 16 \to 2C = 32 \to 2C = 32$，步幅序列锁定为 $(1,1) \to (2,2) \to (2,2) \to (1,2)$（表 2-1）。

| 阶段 | 复通道演进 | 步幅 $(s_h, s_w)$ | 空间维演进 ($M=21$) | 频点维演进 ($F=22 / 64$) | `SCM` 深度流参数 | `RBD` 深度流参数 | 滞后流参数（双路同） | 核心结构职能 |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| **Stage 1** | $C_{\mathrm{in}} \to 8$ | $(1, 1)$ | `21 -> 21` | `22 -> 22` / `64 -> 64` | `1,304` ($C_d=5$) | `1,064` ($C_d=4$) | `584` ($C_l=2$) | 100% 保留原始阵元/滞后与频率分辨率；双流拼接输出首阶段全频复特征 $\mathbf{Z}^{(1)} \in \mathbb{C}^{16 \times M \times F}$ 供给 `CIPK` |
| **Stage 2** | `8 -> 16` | $(2, 2)$ | `21 -> 11` | `22 -> 11` / `64 -> 32` | `4,048` | `4,048` | `4,048` | 首次空间–频率联合降采样，复通道倍增至 `16` |
| **Stage 3** | `16 -> 32` | $(2, 2)$ | `11 -> 6` | `11 -> 6` / `32 -> 16` | `15,776` | `15,776` | `15,776` | 二次空间–频率联合降采样，复通道倍增至 `32` |
| **Stage 4** | `32 -> 32` | $(1, 2)$ | `6 -> 6` | `6 -> 3` / `16 -> 8` | `31,136` | `31,136` | `31,136` | 维持垂直空间分辨率 `6` 不变，仅沿频率轴再折半 |
| **合计** | $C_{\mathrm{in}} \to 32$ | 总步幅 `(4, 8)` | `21 -> 6` | `22 -> 3` / `64 -> 8` | **`52,264`** | **`52,024`** | **`51,544`** | 双流总计 **`103,808`（`SCM`） / `103,568`（`RBD`）**，差值 **`240`** |

**双路由唯一 `240` 参数差精确校验**：深度干流 Stage 1 的参数差 `1,304 - 1,064 = 240` 精确对应 `1` 个额外输入复通道经三个无偏置复卷积核（$3\times 3$、$1\times 5$、$1\times 1$）映射到 `8` 个输出复通道的实数权重增量：

$$\Delta \Theta = 2 \times 8 \times (3\times 3 + 1\times 5 + 1\times 1) = 16 \times 15 = 240.$$

在完整 `CPK-Net`（`168,084` `SCM` / `167,844` `RBD`）中，双流 `MCRE` 占全网可训练参数的 **`61.76%`（`SCM`）/ `61.70%`（`RBD`）**；在四开关全关的基座 `CPK-Base`（`120,834` `SCM` / `120,594` `RBD`）中占 **`85.91%`（`SCM`）/ `85.88%`（`RBD`）**。且 `MCRE` 在 Stage 1 之后与全部下游分支均保持 100% `RBD`/`SCM` 双路对称。

### 2.7 卷积路径前端网格名义感受野推导与解释边界

设每级最大卷积核半跨度为 $\Delta_{r} = (k-1)/2$（空间轴由 $3\times 3$ 主导，$k_h=3 \Rightarrow \Delta_{r,h}=1$；频率轴由 $1\times 5$ 主导，$k_w=5 \Rightarrow \Delta_{r,w}=2$），第 $t \in \{1,2,3,4\}$ 级输入端累积步幅为 $S_t = \prod_{i=1}^{t-1} s_i$：

- **垂直空间（深度/索引滞后）轴**：各阶段输入累积步幅 $S_{1..4} = (1, 1, 2, 4)$，卷积路径在前端网格上的名义空间感受野为：
  $$\mathrm{RF}_h = 1 + 2\sum_{t=1}^{4} \Delta_{r,h}\,S_t = 1 + 2(1 + 1 + 2 + 4) = 17.$$
- **频率轴**：由于 Stage 4 的频率下采样步幅 $2$ 作用于该级输出端，各阶段输入累积步幅同样为 $S_{1..4} = (1, 1, 2, 4)$，卷积路径在前端网格上的名义频轴感受野为：
  $$\mathrm{RF}_w = 1 + 2\sum_{t=1}^{4} \Delta_{r,w}\,S_t = 1 + 4(1 + 1 + 2 + 4) = 33.$$
  在 $F=22$ 上覆盖全部离散频点索引，在 $F=64$ 上覆盖约半数频点索引（更宽跨度的跨频共轭统计由从 Stage 1 引出 $\mathbf{Z}^{(1)}$ 的 `CIPK` 协同提供）。

**名义感受野的解释边界**：$\mathrm{RF}_h = 17$ 仅刻画**卷积路径在前端 $[M, F]$ 网格上的名义空间感受野**，而**不能用于断言网络对原始水听器的完整依赖范围，也不能保证避开零填充边界效应**，原因包括：① 滞后流 $\mathbf{X}_{\mathrm{lag}}$ 在进入卷积前已在前端对跨阵元对完成全局对角平均；② 训练期的批归一化/批重归一化跨整个空频网格与批次聚合统计量；③ 编码器末端执行二维全局平均池化，最终表征整合了全部空间与频率位置。

### 2.8 双流末端复模长解调与全局平均池化

设深度干流与滞后干流 Stage 4 的末端复特征图分别为 $\mathbf{Z}_{\mathrm{dep}}^{(4)}, \mathbf{Z}_{\mathrm{lag}}^{(4)} \in \mathbb{C}^{B \times 32 \times 6 \times F_4}$。双流按复通道拼接为 $\mathbf{Z}^{(4)} \in \mathbb{C}^{B \times 64 \times 6 \times F_4}$（即 $4C = 64$ 个复通道），随后顺序执行逐点复模长解调与二维全局平均池化：

$$A_{b,c,u,v} = \sqrt{\bigl(\operatorname{Re} Z^{(4)}_{b,c,u,v}\bigr)^2 + \bigl(\operatorname{Im} Z^{(4)}_{b,c,u,v}\bigr)^2 + 10^{-8}} \in \mathbb{R}_{>0}^{B \times 64 \times 6 \times F_4},$$

$$h_{b,c} = \frac{1}{6 F_4}\sum_{u=1}^{6}\sum_{v=1}^{F_4} A_{b,c,u,v}, \qquad \mathbf{h}_b = [h_{b,1}, \dots, h_{b,64}]^\top \in \mathbb{R}_{>0}^{64}.$$

**双项关键设计机理与性质边界**：
1. **先求模长后全局池化，避免复相消干涉**：局部复特征在不同空间与频点位置往往呈正负交替振荡；若直接对复数实虚部执行全局平均池化，正反相位的响应将在空间–频率维相互抵消。先解调非负模长 $A_{b,c,u,v}$ 再全局平均，可避免此类代数相消干涉。同时须明确：**零填充与步幅下采样不支持精确输入平移等变，而二维全局平均池化仅对其输入特征图 $(6 \times F_4)$ 的位置置换不变，并不能由此证明多普勒频移不变性**。
2. **保留归一化互谱相对幅值与学习后的特征幅值尺度**：与逐样本归一化（如实例归一化或组归一化）抹平样本间幅值差异不同，基于批归一化/重归一化的 `MCRE` 在 $\mathbf{h}_b$ 的整体范数与通道离散度中保留了跨样本的相对幅值与学习后的特征幅值尺度（且未对其施加距离单调的柱面扩展约束）。下游由此直接从 $\mathbf{h}_b$ 提取标量对数均方根径向特征 $u_b = \frac{1}{2}\ln\bigl(\frac{1}{64}\|\mathbf{h}_b\|_2^2 + 10^{-8}\bigr)$（支撑 `URK`）与通道变异系数（支撑 `CIPK` 评估期幂律对比度校准）。

---

## 3. 模块 ③：方向嵌入投影

由 `MCRE` 输出的 64 维非负模态幅值向量 $\mathbf{h}_i \in \mathbb{R}_{>0}^{64}$（启用 `CIPK` 且处于评估态时为经幂律校准的 $\tilde{\mathbf{h}}_i$）经层归一化与两层非线性投影映射至单位超球面 $\mathbb{S}^{63}$：

$$\mathbf{z}_i = \frac{\mathbf{u}_i}{\max(\|\mathbf{u}_i\|_2,\, \varepsilon)}, \qquad \mathbf{u}_i = \mathbf{W}_2\,\operatorname{SiLU}\!\Bigl(\mathbf{W}_1\,\operatorname{LN}(\mathbf{h}_i) + \mathbf{b}_1\Bigr) + \mathbf{b}_2 \in \mathbb{R}^{64},$$

其中数值保护常数 $\varepsilon = 10^{-8}$，当 $\|\mathbf{u}_i\|_2 \ge 10^{-8}$ 时，$\mathbf{z}_i$ 严格位于单位超球面 $\mathbb{S}^{63}$ 上。

该单位球面同时是 ④ 的匹配空间和 [`RnC`](02-base-training.md) 的监督空间。投影消去了 $\mathbf h_i$ 的模长信息，由 [`URK`](03-urk-radial-kernel.md) 另行补回。

---

## 4. 模块 ④：原型核回归

### 4.1 稀疏监督下参数化回归头的坍塌与基于支持集的原型核读出转型

在 SWellEx-96 `S5` 同事件跨 CPA 测距任务中，数据切分采用跨 CPA 距离重叠协议（先按 CPA 划分接近/远离两侧航段，再取两侧共同覆盖的距离区间；抽稀后支持集端点可能略有变化，该协议检验的是**同事件跨 CPA 航段泛化**，而非超出训练距离域或跨海区的外推泛化）。当训练样本按时间等距抽稀至 `12.5%`（各象限最稀疏档仅余 $N_{\mathrm{tr}} \in \{61, 71, 81\}$ 个训练窗，而模型选择阶段仍使用 `140` 或 `160` 个验证窗）时，依赖高自由度全连接权重或离散概率桶的参数化读出头面临每轮优化步数骤减与稀疏边界区震荡的双重打击（内部强参数化对照在此条件下明显退化，见[专题 04 报告](../report/04-audio-small-sample-methods-report.md) §4）。正如 Zhao et al. (2026, Sec. 3.2.2, p. 13) 对水声有限区间测距误差结构的诊断，位于距离范围近端与远端的样本仅拥有**单侧相邻样本支持（one-sided adjacent sample support）**；在极端稀疏抽稀下，参数化映射缺乏足够的局部密度支撑，容易向训练集均值坍缩或产生剧烈离群预测。

小样本度量学习——Matching Networks（Vinyals et al., 2016, Sec. 2.1, Eq. (1), p. 3）与 Prototypical Networks（Snell et al., 2017, Sec. 2.2, Eqs. (1)–(2), p. 2）——结合经典 Nadaraya–Watson 核平滑回归（Nadaraya, 1964; Watson, 1964），提供了一条结构转型路径：将基座 `CPK-Base` 构建为**可训练复值编码器与基于支持集的原型核读出**，使距离映射由“完全隐式记忆在末端参数化全连接/分类头中”转化为“由可训练编码器学习有序特征表征，并在读出端检索真实训练支持集邻域、辅以有界局部残差修偏”，显著降低读出端参数自由度对训练样本密度的敏感性。

### 4.2 方向余弦核与加权插值

支持集 $\{(\mathbf z_j^{\mathrm{sup}},\tilde r_j^{\mathrm{sup}})\}$ 的来源在训练与评估时不同，见 [02 训练机制](02-base-training.md) §3。标准化距离 $\tilde r$ 的定义见同篇 §2.1。

在基座 `CPK-Base` 中，查询嵌入 $\mathbf{z}_i \in \mathbb{S}^{63}$ 与支持原型 $\mathbf{z}_j^{\mathrm{sup}} \in \mathbb{S}^{63}$ 之间的核对数得分由可学习逆温度 $\gamma_{\mathrm{dir}} \in [2.0, 50.0]$（以对数形式参数化，初值 $\gamma_{\mathrm{dir},0} = 12.0$）缩放余弦相似度给出：

$$\ell_{ij} = \gamma_{\mathrm{dir}}\,\langle \mathbf{z}_i,\, \mathbf{z}_j^{\mathrm{sup}}\rangle, \qquad w_{ij} = \frac{\exp(\ell_{ij})}{\sum_{k}\exp(\ell_{ik})}$$

（训练期在 $M_{ij}^{\mathrm{self}} = 1$ 处强制 $\ell_{ij} = -\infty$；在完整 `CPK-Net` 中，$\ell_{ij}$ 在对数核空间叠加 `URK` 的查询条件化截断平方径向惩罚与 `CIPK` 的跨频干涉核项，组合为未归一化匹配因子的乘积）。

由单纯形注意力权重 $w_{ij} \ge 0,\; \sum_j w_{ij} = 1$，计算零阶 Nadaraya–Watson 核插值预测与支持集加权欧氏平均上下文向量：

$$\hat{\tilde{r}}_{\mathrm{nw},i} = \sum_{j} w_{ij}\,\tilde{r}_j^{\mathrm{sup}}, \qquad \mathbf{z}_{\mathrm{ctx},i} = \sum_{j} w_{ij}\,\mathbf{z}_j^{\mathrm{sup}} \in \mathbb{R}^{64}.$$

---

## 5. 模块 ⑤：局部残差修正

### 5.1 设计动机

**Nadaraya–Watson 凸包边界收缩与离散化台阶误差**：纯凸组合 $\hat{\tilde{r}}_{\mathrm{nw},i} = \sum_j w_{ij}\tilde{r}_j$ 的值域被代数锁定在有效支持集标签闭包 $[\min_j \tilde{r}_j,\, \max_j \tilde{r}_j]$ 内部，在区间两端容易引发近场正偏置与远场负收缩偏置，在稀疏锚点之间也会留下插值台阶误差。

### 5.2 有界残差的定义与解释边界

为缓解零阶核插值的凸包边界收缩与锚点间台阶误差，构造查询嵌入与加权欧氏平均上下文向量之间的欧氏差分 $\Delta\mathbf{z}_i = \mathbf{z}_i - \mathbf{z}_{\mathrm{ctx},i} \in \mathbb{R}^{64}$（直接取 $\mathbb{R}^{64}$ 欧氏向量差，未施加超球面切空间投影或一阶导数约束），与 64 维非负模态幅值向量 $\mathbf{h}_i$ 拼接为 128 维输入 $\mathbf{v}_i = [\mathbf{h}_i,\, \Delta\mathbf{z}_i] \in \mathbb{R}^{128}$（启用 `URK` 后扩为 129 维并入截断局部径向残差 $\Delta e_i$），送入两层轻量多层感知机 $f_{\mathrm{res}}: \mathbb{R}^{128} \xrightarrow{\mathrm{LN}} \mathbb{R}^{64} \xrightarrow{\mathrm{SiLU},\,\mathrm{Drop}(0.15)} \mathbb{R}$ 并施加双曲正切硬限幅，形成**学习得到的有界局部残差**：

$$\delta_i = 0.60\,\tanh\!\bigl(f_{\mathrm{res}}(\mathbf{v}_i)\bigr) \in (-0.60,\, +0.60), \qquad \hat{\tilde{r}}_{\mathrm{proto},i} = \hat{\tilde{r}}_{\mathrm{nw},i} + \delta_i.$$

最终反标准化输出水平距离代理预测：仅启用原型分支时为 $\hat{r}_i = \hat{r}_{\mathrm{proto},i} = \sigma_r \hat{\tilde{r}}_{\mathrm{proto},i} + \mu_r$；启用 `GHLD` 后，先将 $\hat{\tilde{r}}_{\mathrm{proto},i}$ 与高斯标签分布读出 $\hat{\tilde{r}}_{\mathrm{ld},i} \in [-2.2, +2.2]$ 按门控权重 $w_{\mathrm{ld}}$ 凸融合得到 $\hat{\tilde{r}}_i = (1 - w_{\mathrm{ld}})\hat{\tilde{r}}_{\mathrm{proto},i} + w_{\mathrm{ld}}\hat{\tilde{r}}_{\mathrm{ld},i}$，再还原为 $\hat{r}_i = \sigma_r \hat{\tilde{r}}_i + \mu_r$。

**残差的作用与解释边界**：
- 在支持集内部稠密区，$\mathbf{z}_i$ 与加权欧氏平均 $\mathbf{z}_{\mathrm{ctx},i}$ 接近，残差 MLP 联合利用 $\mathbf{h}_i$ 与 $\Delta\mathbf{z}_i$ 学习修补核离散化台阶；
- 在支持集区间边界附近，非零欧氏差分 $\Delta\mathbf{z}_i$ 为 MLP 提供可学习的局部修偏输入（属数据驱动的残差映射，而非严格意义上的黎曼切空间一阶泰勒展开）；
- 上界常数 $0.60$ 将原型分支的局部残差修正严格限制在 $\pm 0.60\sigma_r$（在 `S5` 航段约 $\pm 0.24\text{ km}$；距离近似均匀分布时约为全程的 17%）以内，使原型分支预测保守有界于 $[r_{\min} - 0.60\sigma_r,\, r_{\max} + 0.60\sigma_r]$（启用 `GHLD` 时，最终输出的保守界还需进一步涵盖 $\hat{r}_{\mathrm{ld}} \in [\mu_r - 2.2\sigma_r,\, \mu_r + 2.2\sigma_r]$）。
- 残差头直接输入 $\mathbf{h}_i$，因此不依赖匹配结果也能回归出部分距离信息。评价原型核回归时，须同时报告 $\hat{r}_{\mathrm{nw}}$ 与 $\hat{r}$ 的误差。

### 5.3 三层输出有界性

1. **纯核估计**　$\hat{r}_{\mathrm{nw}}$ 是支持标签的凸组合，严格位于 $[r_{\min}, r_{\max}]$。
2. **原型分支**　叠加残差后位于 $[r_{\min} - 0.60\sigma_r,\, r_{\max} + 0.60\sigma_r]$。
3. **启用 `GHLD` 后的最终输出**　是原型分支与 $\hat{r}_{\mathrm{ld}} \in [\mu_r - 2.2\sigma_r,\, \mu_r + 2.2\sigma_r]$ 的凸组合，不保证位于 $[r_{\min}, r_{\max}]$。

历史导出的逐窗预测中，完整模型没有越界，但移除 `SC-BRN` 的一个检查点有 3 个窗低于支持下界约 `2.5–4.3 m`。明细见[专题 08 报告](../report/08-jasa-supplemental-mechanisms-report.md) §5.4。测试标签落在支持区间内，不等于预测也落在区间内。

---

## 6. 历史证据与适用边界

> 以下结论来自 SWellEx-96 `S5` 单一事件、固定划分和固定验证集（`140` 或 `160` 窗）的历史协议，每组 3 个随机种子。数值以所链报告为准，不能直接当作新协议下的结论。

### 6.1 双流前端

#### 输入特征与选频配置

1. **特征载体和窗长存在交互**。在完整 `CPK-Net` 的 192 槽析因实验中，`SCM` 的平均误差低于 `RBD`，优势主要出现在 64 频点、9 s 窗。1 s 窗下两者的总体精度接近。见[专题 07 报告](../report/07-full-matrix-bridge-proto-report.md) §4.1。
2. **选频配置主要改变系统偏差的占比**。`f22` 与 `f64` 同时改变选点规则、频点数、频点位置和覆盖频带，因此只能解释为联合效应，不能归因于单一带宽因素。

#### 9 s 窗下两种特征的差异

- **`SCM`**　对 17 个 1 s 快拍分别计算归一化复谱外积，再求平均。
- **`RBD`**　对 9 s 长窗做一次相干 FFT。`best` 波束模式在同一频点对全部阵元乘以相同的单位模复因子，构造外积时该相位相消，因此互谱通道保留的是长窗复谱的单快拍外积。

在 64 频点配置下，9 s 相对 1 s 使 `SCM` 误差下降、`RBD` 误差上升，四档密度的方向一致。描述符探针还观察到 `SCM` 的 $c_{\mathrm{freq}}$ 上升、$c_{\mathrm{spat}}$ 下降。见[专题 08 报告](../report/08-jasa-supplemental-mechanisms-report.md) §5.5。该对照不能证明瞬态噪声减少，因为 9 s 窗同时改变了隔离带、训练窗数、更新步数和 FFT 频格。

#### 适用边界

1. **频格不同**。64 频点、9 s 窗下，`SCM` 吸附到 1 Hz 频格，`RBD` 吸附到 1/9 Hz 频格，两者只有 `11/64` 个频点重合。
2. **样本预算不同**。9 s 窗需要更宽的验证隔离带，训练窗比 1 s 配置少 `80` 个。
3. **双流重排不是物理不变量**。它描述阵列观测的二阶相干结构，未经跨海区或跨季节验证。
4. **双流的互补性尚无单流对照**。两路各自的贡献由[架构消融](../experiments/ablation/architecture/README.md)检验。

### 6.2 MCRE

1. **整体更换主干后误差下降**。以二维双流 `MCRE` 替换早期一维频轴主干（`73,698` 参数）后，批量 64 下 `SCM Q1–Q4` 的平均误差在 100% 和 12.5% 标签时均下降。该替换同时改变卷积维度、拓扑、归一化方式和参数量，只能说明为什么选用这一主干，不能归因于某条支路或某种声学特征。见[专题 05 报告](../report/05-waveguide-prototype-fusion-report.md) §4。
2. **批归一化对批量敏感**。`CPK-Base` 在 12.5% 标签下，批量由 64 降到 16 时平均误差上升，100% 标签下则下降。比较各变体时必须固定批量大小。以 `SC-BRN` 替换批归一化的效果见[分册 06](06-scbrn-batch-renorm.md)与[专题 08 报告](../report/08-jasa-supplemental-mechanisms-report.md) §4。
3. **尚无支路级证据**。历史实验没有单独移除 $1\times5$ 频向支路。多尺度支路的作用由[架构消融](../experiments/ablation/architecture/README.md)检验。

### 6.3 原型核回归与局部残差

以下实验使用早期主干或完整 `CPK-Net`，**不能作为 `CPK-Base` 各模块的贡献**。

1. **有界残差**　[专题 04](../report/04-audio-small-sample-methods-report.md) §5 移除残差后，`Q4` 在 12.5% 标签下的平均误差上升，但波动与差值相当；`SCM Q1–Q4` 平均误差在 100% 和 12.5% 标签下反而略降，其中 100% 标签下的降幅略大于种子间波动。现有证据不足以判断残差是否有益。
2. **原型注意力**　专题 08 对完整 `CPK-Net` 的探针显示，标签由 100% 减至 12.5% 时，参与加权的有效支持比例大致稳定在支持集的五分之一，注意力更集中于少数近邻。该结果描述的是完整模型，不能直接套用到 `CPK-Base`。见[专题 08 报告](../report/08-jasa-supplemental-mechanisms-report.md) §5.4。
3. **直接回归头**　尚无历史对照，由[架构消融](../experiments/ablation/architecture/README.md)检验。

---

## 7. 与既有文献的本质差异对照

### 7.1 双流前端

| 对比维度 | Niu, Reeves, & Gerstoft (*JASA* 2017) | 早期直接打包二维复卷积基线 | `CPK-Base` / `CPK-Net` 双流前端 |
| :--- | :--- | :--- | :--- |
| **SCM 空间组织方式** | 提取上三角实虚部完全展平为一维向量，多频直接拼接为 $M(M+1)F$ 维向量输入 FNN/SVM/RF（Sec. II.A, p. 1177; Sec. IV.B, p. 1183） | 直接对 `[2, 231, F]` 列主序打包矩阵做局部 `3×3` 卷积，受困于列底到列顶的换行空间折返伪影 | 零参数重排至规则 $[M, F]$ 多基线深度流 $\mathbf{X}_{\mathrm{dep}}$ 与按阵元索引滞后做对角平均（权重 $1/(M-l)$）的空间滞后流 $\mathbf{X}_{\mathrm{lag}}$，消除换行空间折返伪影 |
| **输入归一化与相位保真** | 单快拍逐频 $\ell_2$ 归一化降低未知源幅度依赖，无显式平方根动态范围压缩 | 施加加载器逐样本（instance-level）实/虚独立标量标准化（沿空间/阵元对与频率两维），同时破坏跨阵元复相位角、Hermitian 结构与归一化互谱相对幅值差异 | 禁用加载器逐样本实/虚独立标量标准化；采用零相位畸变的平方根压缩 $\mathcal{S}(\cdot)$ 调整数值尺度并保留跨样本归一化互谱相对幅值差异 |
| **双载体（`SCM` / `RBD`）统一性** | 仅面向多快拍归一化 `SCM` | 需按不同输入行数 $231$ vs $21$ 各自硬编码空间下采样拓扑 | 分别通过 $C_d=5$ 与 $C_d=4$ 映射至统一 $[M, F]$ 网格与同构 $C_l=2$ 滞后流，下游网络 100% 路由对称 |

### 7.2 MCRE

| 机制组件 | 既有代表性文献与原型设计 | `CPK-Base` / `CPK-Net` 中 `MCRE` 的本质演进 |
| :--- | :--- | :--- |
| **复值二维卷积** | **Trabelsi et al. (2018)**（*ICLR*, Sec. 3.1–3.2, Eqs. (1)–(2); Sec. 3.6, Eqs. (8)–(10)）：实虚通道分割复卷积 + 瑞利/半酉复初始化 | 沿用 `50%` 参数效率的实虚通道分割复卷积规则；借助分支末端归一化层重定标方差，采用标准初始化确保跨种子复现 |
| **复值残差拓扑** | **Trabelsi et al. (2018)**（Sec. 3.7, Fig. 1b, p. 15）：3 阶段单尺度 $3\times 3$ 复残差网；**Yang et al. (2025)**（*JASA* 158(4), 3017–3035）：水声主动深度复残差网络先行实践 | 演进为双流并行的 $3\times 3 + 1\times 5 + 1\times 1$ 三分支多尺度复残差金字塔，引入 **$1/\sqrt{3}$ 三分支尺度合并**、四阶段紧凑通道配置（`8->16->32->32`，`~103.8k`）与卷积路径前端网格名义感受野 $\mathrm{RF}_h = 17$ |
| **复激活函数** | **Arjovsky et al. (2016)**（*ICML*, Sec. 4.2, Eq. (8)）在酉 RNN 中提出 `ModReLU`；**Trabelsi et al. (2018)**（Table 1, pp. 8–9）在图像分类中改用 `CReLU` | 针对水声复特征相位敏感性采用正则化保相 `ModReLU`（$\varepsilon=10^{-8}$ 消除原点奇异），在非零激活区保持相位零畸变，并在 $b_c < -\sqrt{\varepsilon}$ 时提供边界半径 $\sqrt{b_c^2-\varepsilon}$ 的可学习低幅阈值门控 |
| **复归一化与末端池化** | **Trabelsi et al. (2018)**（Sec. 3.5, Eqs. (6)–(7); Sec. 4.1, p. 9）：$2\times 2$ 协方差白化复批归一化 + 实数展平/直接池化 | 采用零额外参数可切换至 `SC-BRN` 的实虚解耦归一化规避小批奇异（代价是打破严格全局复旋转等变性），并在末端**先求逐点复模长再全局平均池化**，避免复相消干涉并保留跨样本相对幅值与学习后的特征幅值尺度 |

### 7.3 原型核回归

| 对比维度 | 既有代表性文献原型 | `CPK-Base` / `CPK-Net` 原型记忆库与批内 `RnC` 的本质演进 |
| :--- | :--- | :--- |
| **基于支持集的检索与读出机制** | **Vinyals et al. (2016)**（*NeurIPS*, Sec. 2.1–2.2, Eqs. (1)–(2), pp. 3–4）情景注意力分类；**Snell et al. (2017)**（*NeurIPS*, Sec. 2.2–2.3, Eqs. (1)–(6), pp. 2–3）类质心欧氏原型分类；**Nadaraya (1964)**（Zotero 未收录 PDF）/ **Watson (1964)**固定特征核回归 | 面向连续水声测距重构为**可训练复值编码器 + 训练分区全槽位轮末球面 EMA 原型记忆库**（$\alpha_{\mathrm{ema}}=0.30/0.50$），训练期采用“批内可微支持 + 批外有效历史非空时 75% 无放回子采样 + 存在异 ID 时的自匹配屏蔽”，并叠加学习得到的 $\pm 0.60$ 有界局部残差与 `0.25` 纯核锚点监督 |

---

## 8. 规范参考文献

1. **Niu, H., Reeves, E., & Gerstoft, P. (2017).** Source localization in an ocean waveguide using supervised machine learning. *The Journal of the Acoustical Society of America (JASA)*, 142(3), 1176–1188. DOI: `10.1121/1.5000165`.（Zotero：[Source localization in an ocean waveguide using supervised machine learning](zotero://select/library/items/8NBKKAEL)；主要参照 Section II.A, p. 1177, Eqs. (1)–(3) 及 Section IV.B, p. 1183）。
2. **Trabelsi, C., Bilaniuk, O., Zhang, Y., Serdyuk, D., Subramanian, S., Santos, J. F., Mehri, S., Rostamzadeh, N., Bengio, Y., & Pal, C. J. (2018).** Deep complex networks. *International Conference on Learning Representations (ICLR 2018)* (`arXiv:1705.09792v4`).（Zotero：[Deep Complex Networks](zotero://select/library/items/4DF7SUHZ)；主要参照 Section 3.1–3.7, pp. 4–8, Eqs. (1)–(10); Section 4.1, pp. 8–9, Tables 1–2; Section 6.2–6.7, pp. 15–19, Eqs. (11)–(14)）。
3. **Arjovsky, M., Shah, A., & Bengio, Y. (2016).** Unitary evolution recurrent neural networks. *Proceedings of the 33rd International Conference on Machine Learning (ICML 2016)*, JMLR: W&CP Vol. 48 (`arXiv:1511.06464v4`).（Zotero：[Unitary Evolution Recurrent Neural Networks](zotero://select/library/items/MDCE5L29)；主要参照 Section 4.1–4.2, pp. 3–4, Eqs. (7)–(8)）。
4. **Yang, L., Wu, Z., Jiang, L., & Duan, Y. (2025).** Underwater source localization via active deep complex residual network in a shallow-water waveguide. *The Journal of the Acoustical Society of America (JASA)*, 158(4), 3017–3035. DOI: `10.1121/10.0039579`.（仅作水声复残差先行实践背景参照）。
5. **Snell, J., Swersky, K., & Zemel, R. (2017).** Prototypical networks for few-shot learning. *Advances in Neural Information Processing Systems (NeurIPS 2017)* (`arXiv:1703.05175v2`).（Zotero：[Prototypical Networks for Few-shot Learning](zotero://select/library/items/LENBIZPP)；主要参照 Section 2.2, Eqs. (1)–(2), p. 2; Section 2.3, Eqs. (3)–(6), p. 3; Section 2.4, Eqs. (7)–(8), p. 4）。
6. **Vinyals, O., Blundell, C., Lillicrap, T., Kavukcuoglu, K., & Wierstra, D. (2016).** Matching networks for one shot learning. *Advances in Neural Information Processing Systems (NeurIPS 2016)* (`arXiv:1606.04080v2`).（Zotero：[Matching Networks for One Shot Learning](zotero://select/library/items/BHGNDHRQ)；主要参照 Section 2.1, Eq. (1), p. 3; Section 2.1.1–2.2, Eq. (2), pp. 3–4; Section 5, p. 8）。
7. **Nadaraya, E. A. (1964).** On estimating regression. *Theory of Probability and Its Applications*, 9(1), 141–142.（**Zotero 未收录 PDF**）。
8. **Watson, G. S. (1964).** Smooth regression analysis. *Sankhyā: The Indian Journal of Statistics, Series A*, 26(4), 359–372。
9. **Zhao, J., Qin, Z., Ma, B., Lan, W., Liu, B., & Pang, S. (2026).** MTCL-Net: A multi-task contrastive learning network for underwater acoustic source ranging. *Remote Sensing*, 18(9), 1343. DOI: `10.3390/rs18091343`.（Zotero：[MTCL-Net A multi-task contrastive learning network for underwater acoustic source ranging](zotero://select/library/items/3L83PWT3)；主要参照 Section 2.1–2.4, Eqs. (5)–(9), pp. 3–8; Section 3.2.2, p. 13; Section 3.2.3, pp. 16–18［仿真源域矩形近邻包含距离 `30 m` 与深度 `25 m` 两维］）。

实现源码、变量名与审计账本映射见 [源码与数据溯源表](traceability.md)。
