# 04. 轮末同步情景原型记忆库与批内连续排序对比正则

> **论文写作速查卡（Epoch-Synchronized Episodic Prototype Memory & In-Batch Rank-N-Contrast）**
>
> | 维度 | 核心内容 |
> | :--- | :--- |
> | **规范中英术语** | 轮末同步情景原型记忆库与批内连续排序对比正则（*Epoch-Synchronized Episodic Prototype Memory & In-Batch Rank-N-Contrast*）；所属基座 **`CPK-Base`**，构成 **`CPK-Net`** 在极稀疏监督下杜绝参数坍塌的非参数几何核心 |
> | **一句话核心机制** | 在严格训练分区零泄漏契约下，通过批内无尺度连续排序对比（`RnC`）将特征映射为按物理距离单调保序的单位超球面流形 $\mathbf{z}\in \mathbb{S}^{63}$，借助轮内静止、轮末球面 EMA 同步的情景原型记忆库 $\mathcal{M}$ 与留一法自匹配屏蔽执行可微 Nadaraya–Watson 核平滑插值，并以有界局部残差 $\delta_i = 0.60\tanh(\cdot)$ 实施一阶局部修偏 |
> | **关键参数与实证速查** | 方向嵌入 $\mathbf{z}\in \mathbb{S}^{63}$，核尺度 $\gamma_{\mathrm{dir}}\in[2, 50]$（初值 `12.0`）；历史记忆无放回子采样率 **`75%`**；轮末 EMA 保留系数 $\alpha_{\mathrm{ema}} = 0.30$（基座；开启 `URK` 时为 `0.50`）；有界局部残差上界 **`0.60`**（归一化单位）；物理距离损失含纯核锚点权重 `0.25` 与批内 `RnC` 权重 `0.15`（$\tau=0.20, B\ge 3$）；专题 04 消融中剥离 `RnC` 在 `12.5%` 使 `SCM Q1–Q4` 恶化 **`+12.80 ± 3.45 m`**（RMSE `+20.66 m`）；522 检查点白盒探针（`100% -> 12.5%`）：有效支持比稳定于 **`16.7%–19.5% -> 18.7%–21.7%`**（绝对支持数 `88.3–116.4 -> 12.1–16.4`），归一化熵 $H_{\mathrm{norm}}$ 由 `0.7435–0.7648` 锐化至 **`0.6482–0.6786`**，最大单原型权重升近 7 倍至 **`0.1077–0.1479`**，`±100 m` 邻域权重维持 **`0.4466–0.6803`**；纯 Nadaraya–Watson 核 $\hat{r}_{\mathrm{nw}}$ 在全部 `522` 个检查点上满足**严格代数凸包有界** $[r_{\min}, r_{\max}]$（越界恒为 **`0.00 m`**），叠加有界局部残差 $\delta_i \in (-0.60, +0.60)$ 后的最终预测代数最坏界为 $[r_{\min} - 0.60\sigma_r,\, r_{\max} + 0.60\sigma_r]$，其在全部 `54` 个落盘代表性预测窗上越界 **`0.00 m`** 属边界向心牵引主导下的**实证零越界** |
> | **审稿边界红线** | ① 必须严格区分**测试真值超出训练闭区间的几何外距**（`Q1/Q3/Q5 = 0.00 m`，`Q2/Q4` 均值仅 `0.0025 m` 毫米级端点尾差）与**模型输出的有界性层次**（纯 Nadaraya–Watson 核 $\hat{r}_{\mathrm{nw}}$ 在全部 `522` 个检查点上严格代数凸包有界 $[r_{\min}, r_{\max}]$；叠加有界局部残差后的最终预测代数最坏界为 $[r_{\min} - 0.60\sigma_r,\, r_{\max} + 0.60\sigma_r]$，在全部 `54` 个落盘代表性预测窗上呈边界向心牵引主导下的实证零越界 `0.00 m`）；② 非参数凸包杜绝稀疏离群发散，但残余边界误差表现为可控向心牵引（`Q1 Far +107.63 -> +151.14 m`、`Q4 Far +47.26 -> +94.61 m`、`Q2 Near +109.30 -> +131.73 m`），跨 CPA 物理非对称硬边界不可仅靠残差外推消除；③ 本文聚焦 `CPK-Base` 共享机制，无增广双前向与径向幅值核（`URK`）、跨频乘积核（`CIPK`）及混合分布读出（`GHLD`）分别在对应扩展文档独立展开 |

```mermaid
flowchart TD
    H["末端非负模态幅值向量 h (64 维; 开启 CIPK 评估态为校准向量 h_tilde)"] --> PROJ["超球面投影与 L2 归一化 -> 单位方向嵌入 z in S^63"]
    PROJ --> RNC["批内无尺度连续排序对比损失 L_RnC (tau=0.20, B >= 3, 保障 delta_ord-有序流形)"]
    PROJ --> SPLIT{"训练态 vs 评估态"}
    SPLIT -- "训练态: 混合情景支持集" --> MIX["S = 当前批可微支持 || 75% 历史有效原型无放回子采样 + LOO 自匹配屏蔽"]
    SPLIT -- "评估态: 严格只读查询" --> READ["只读查询全部有效训练支持原型 M (零测试泄漏, 单样本置换不变)"]
    MEM["情景原型记忆库 M (仅限训练分区, 同轮静止)"] -. "历史冻结原型" .-> MIX
    MEM -. "只读全量原型" .-> READ
    MIX --> KERNEL["方向余弦原型核 Softmax 权重 w_ij (逆温度 gamma_dir in [2, 50])"]
    READ --> KERNEL
    KERNEL --> NW["零阶核加权插值 r_tilde_nw = sum_j w_ij * r_tilde_j 与上下文质心 z_ctx"]
    NW --> RES["有界局部残差 delta = 0.60 * tanh(f_res([h, z - z_ctx])) -> 原型预测 r_tilde_proto = r_tilde_nw + delta"]
    H --> RES
    RES --> LOSS["物理距离 km 空间协同目标: SmoothL1(r_hat, r) + 0.25*SmoothL1(r_hat_nw, r) + 0.15*L_RnC"]
    PROJ -. "轮内无梯度延迟累积, 轮末球面 EMA 同步 (alpha_ema=0.30; URK 为 0.50)" .-> MEM
```

---

## 1. 设计动机与水声物理/统计直觉

### 1.1 稀疏监督下参数化回归头的坍塌与非参数几何转型

在 SwellEx-96 `S5` 跨 CPA 测距任务中，当训练样本按时间等距抽稀至 `12.5%`（各象限仅余 $N_{\mathrm{tr}} \in \{61, 71, 81\}$ 个训练窗）时，依赖高自由度全连接权重或离散概率桶的参数化读出头面临每轮优化步数骤减与稀疏锚点外推震荡的双重打击（例如内部强参数化对照［双流 Conformer + LD］在 `12.5% bs=64` 下测试 MAE 恶化至 `195.37 ± 18.50 m`）。正如 Zhao et al. (2026, Sec. 3.2.2, p. 13) 对水声有限区间测距误差结构的诊断，位于距离范围近端与远端的样本仅拥有**单侧相邻样本支持（one-sided adjacent sample support）**；在极端稀疏抽稀下，参数化映射缺乏足够的局部密度支撑，极易向训练集均值剧烈坍缩或产生失控的离群预测。

小样本非参数度量学习——Matching Networks（Vinyals et al., 2016, Sec. 2.1, Eq. (1), p. 3）与 Prototypical Networks（Snell et al., 2017, Sec. 2.2, Eqs. (1)–(2), p. 2）——结合经典 Nadaraya–Watson 核平滑回归（Nadaraya, 1964; Watson, 1964），提供了一条根本性的结构转型路径：将距离映射由“隐式记忆在数万参数权重中”转化为“在有序特征流形上检索真实训练支持集邻域并执行局部残差修正”，使读出端自由度与训练样本密度彻底解耦。

### 1.2 落地水声连续测距的三大核心挑战

将小样本分类原型网络改造成高精度连续水声测距基座 `CPK-Base`，必须同时攻克三项关键机理难题：

1. **支持集零泄漏与同轮几何平稳性**：情景查询必须从物理与代数上杜绝验证/测试窗混入支持集；同时，若在训练步内实时覆盖记忆库，同轮不同批次将面对持续漂移的非平稳支持几何，引发检索振荡。
2. **Nadaraya–Watson 凸包边界收缩与离散化台阶误差**：纯凸组合 $\hat{\tilde{r}}_{\mathrm{nw},i} = \sum_j w_{ij}\tilde{r}_j$ 的值域被代数锁定在支持集标签闭包 $[\min_j \tilde{r}_j,\, \max_j \tilde{r}_j]$ 内部，在区间两端必然引发近场正偏置与远场负收缩偏置，在稀疏锚点之间也会留下插值台阶误差。
3. **无尺度连续嵌入保序需求**：当样本从 `100%` 抽稀至 `12.5%` 时，相邻训练锚点的物理间距扩大数倍。依赖固定物理距离核带宽（如固定 $\tau_r = 0.08\text{ km}$）或硬矩形距离阈值的对比损失会出现正样本枯竭；嵌入空间必须在**不依赖物理带宽超参**的前提下严格按真实距离单调保序，防止特征流形碎片化（Zha et al., 2023, Fig. 1, pp. 1–2）。

---

## 2. 数学形式化与理论性质分析

### 2.1 严格训练分区零泄漏契约与支持集记忆库结构

设有效训练子集包含 $N_{\mathrm{tr}} \ge 2$ 个互异样本身份索引 $\{id_1, \dots, id_{N_{\mathrm{tr}}}\}$ 及其对应物理距离真值 $r_j \in \mathbb{R}_{>0}$（单位：km）。仅基于训练子集计算距离均值 $\mu_r$ 与**总体标准差** $\sigma_r$（`ddof=0`，以区别于多随机种子实验指标报告所用的样本标准差 `ddof=1`），定义标准化距离坐标：

$$\tilde{r}_j = \frac{r_j - \mu_r}{\sigma_r}, \qquad j = 1, \dots, N_{\mathrm{tr}}.$$

支持集情景原型记忆库 $\mathcal{M}$ 严格按训练分区样本身份升序建立固定槽位：

$$\mathcal{M} = \Bigl\{\bigl(\mathbf{z}_j^{\mathrm{sup}},\; \tilde{r}_j,\; v_j\bigr)\Bigr\}_{j=1}^{N_{\mathrm{tr}}}, \qquad \mathbf{z}_j^{\mathrm{sup}} \in \mathbb{S}^{63},\quad v_j \in \{0, 1\},$$

其中 $v_j$ 为原型有效性标记（初始化全为 $0$，在对应训练样本首次完成轮末同步后置 $1$）。（注：当在完整 `CPK-Net` 中分别启用扩展机制 **`URK`** 与 **`CIPK`** 时，记忆库槽位正交扩展为 $\mathcal{M} = \{(\mathbf{z}_j^{\mathrm{sup}}, e_j^{\mathrm{sup}}, \mathbf{s}_j^{\mathrm{sup}}, \tilde{r}_j)\}_{j=1}^{N_{\mathrm{tr}}}$，同步记录标准化径向对数幅值坐标 $e_j^{\mathrm{sup}} \in [-4, 4]$ 与单位跨频干涉嵌入 $\mathbf{s}_j^{\mathrm{sup}} \in \mathbb{S}^{47}$。）

**零泄漏双门禁契约**：训练期每一步前向与损失计算均强制核验两项不变量：① 当前批次全部样本身份均严格归属于训练分区索引集合；② 批次真值距离与记忆库对应槽位记录的 $r_j$ 在浮点容差内逐样本完全一致。任何验证集或测试集样本在任何阶段均无权进入记忆库槽位或触发同步写入。

### 2.2 方向超球面投影、训练期混合支持集与留一法（LOO）屏蔽

由 `MCRE` 输出的 64 维非负模态幅值向量 $\mathbf{h}_i \in \mathbb{R}_{>0}^{64}$（启用 `CIPK` 且处于评估态时为经幂律校准的 $\tilde{\mathbf{h}}_i$）经层归一化与两层非线性投影映射至单位超球面 $\mathbb{S}^{63}$：

$$\mathbf{z}_i = \frac{\mathbf{u}_i}{\max(\|\mathbf{u}_i\|_2,\, \varepsilon)}, \qquad \mathbf{u}_i = \mathbf{W}_2\,\operatorname{SiLU}\!\Bigl(\mathbf{W}_1\,\operatorname{LN}(\mathbf{h}_i) + \mathbf{b}_1\Bigr) + \mathbf{b}_2 \in \mathbb{R}^{64},$$

其中数值保护常数 $\varepsilon = 10^{-8}$，当 $\|\mathbf{u}_i\|_2 \ge 10^{-8}$ 时，$\mathbf{z}_i$ 严格位于单位超球面 $\mathbb{S}^{63}$ 上。

在训练阶段，遵循 Matching Networks 的情景训练对齐原则（Vinyals et al., 2016, Sec. 2.2, Eq. (2), p. 4），当前小批 $B$ 个样本先直接置于支持集前端（保留端到端可微梯度）：

$$S_{\mathrm{batch}} = \Bigl\{\bigl(\mathbf{z}_i,\; \tilde{r}_i,\; id_i\bigr)\Bigr\}_{i=1}^{B}.$$

当历史轮次已同步出有效原型时，提取所有**不在当前批次内**的有效历史原型索引集合 $\mathcal{M}_{\mathrm{out}} = \{m \mid v_m = 1 \wedge m \notin \mathcal{I}_{\mathrm{batch}}\}$。为控制大样本查询复杂度（Vinyals et al., 2016, Sec. 5, p. 8）并注入情景结构随机正则化，按固定比例 $q_{\mathrm{sub}} = 0.75$ 从 $\mathcal{M}_{\mathrm{out}}$ 中**无放回随机子采样** $K_{\mathrm{mem}} = \max\bigl(1,\, \operatorname{round}(0.75\,|\mathcal{M}_{\mathrm{out}}|)\bigr)$ 个冻结历史原型构成 $S_{\mathrm{mem}}$，拼接形成当步混合支持集：

$$S = S_{\mathrm{batch}} \;\Vert\; S_{\mathrm{mem}}, \qquad |S| = B + K_{\mathrm{mem}}.$$

**留一法自匹配屏蔽（Leave-One-Out Self-Masking）**：由于当前批样本同时作为查询与支持集前端成员出现，若允许样本 $i$ 匹配自身槽位，因 $\langle\mathbf{z}_i, \mathbf{z}_i\rangle = 1$ 达到余弦上界，Softmax 注意力将坍缩为 $w_{ii} \to 1$，使模型退化为恒等自复制器。因此，定义身份匹配矩阵 $m_{ij} = \mathbb{I}(id_i = id_j^{\mathrm{sup}})$ 与非自身存在指示 $a_i = \bigvee_{j=1}^{|S|} (\neg m_{ij})$，构造有效屏蔽掩码：

$$M_{ij}^{\mathrm{loo}} = m_{ij} \wedge a_i.$$

在计算核归一化权重前，将全部 $M_{ij}^{\mathrm{loo}} = 1$ 位置的对数核得分置为 $-\infty$，迫使每个训练样本严格依赖**其他训练样本**预测自身距离；同时借助 $a_i$ 在极端单身份退化情形下自动解除屏蔽，杜绝全 $-\infty$ 导致的数值奇异。

### 2.3 轮内延迟累积、轮末球面 EMA 同步与评估期置换不变性

1. **轮内静止与延迟累积（Epoch-Consistent Memory）**：在单个训练轮次的全部小批更新中，已同步原型 $\{\mathbf{z}_j^{\mathrm{sup}}\}$ 始终保持冻结静止，使同轮各批次面对一致的支持集几何。各批次仅将阻断梯度的单位嵌入 $\operatorname{sg}(\mathbf{z}_i)$ 按样本槽位累加至轮内临时求和缓冲 $\mathbf{A}_j \leftarrow \mathbf{A}_j + \operatorname{sg}(\mathbf{z}_i)$ 与计数缓冲 $n_j \leftarrow n_j + 1$。
2. **轮末球面指数移动平均同步**：每轮结束后，对本轮全部观测样本（$n_j > 0$）计算轮内平均方向向量并重投影至单位超球面：
   $$\bar{\mathbf{z}}_j = \operatorname{L2Norm}\!\left(\frac{\mathbf{A}_j}{n_j}\right) \in \mathbb{S}^{63}.$$
   设历史原型保留系数为 $\alpha_{\mathrm{ema}} \in (0, 1)$（在 `CPK-Base` 中取 $\alpha_{\mathrm{ema}} = 0.30$；在完整 `CPK-Net` 开启 **`URK`** 无增广原型同步后提升至 $\alpha_{\mathrm{ema}} = 0.50$ 以进一步平滑跨轮方差）：
   - 若该槽位尚未初始化（$v_j = 0$），直接赋值为 $\mathbf{z}_j^{\mathrm{sup,new}} = \bar{\mathbf{z}}_j$ 并置 $v_j = 1$；
   - 若已有效（$v_j = 1$），执行球面线性混合后再归一化：
     $$\mathbf{z}_j^{\mathrm{sup,new}} = \operatorname{L2Norm}\!\Bigl(\alpha_{\mathrm{ema}}\,\mathbf{z}_j^{\mathrm{sup,old}} + (1 - \alpha_{\mathrm{ema}})\,\bar{\mathbf{z}}_j\Bigr) \in \mathbb{S}^{63}.$$
   同步完毕后立即清空轮内全部临时累积缓冲。完整记忆库状态随模型检查点持久化保存，确保续训与推理恢复时几何状态逐位一致。

**定理 2.1（评估期严格只读、单样本置换不变性与批切分无关性）**：在验证与测试评估态下，模型严格仅以记忆库中全部已同步的有效训练原型 $\mathcal{M}_{\mathrm{val}} = \{j \mid v_j = 1\}$ 作为只读支持集——既不将同批其他测试样本混入支持集，也不施加样本身份屏蔽，且绝不向轮内缓冲写入任何状态。因此，对任意测试查询序列 $\{\mathbf{X}_i\}_{i=1}^{N_{\mathrm{te}}}$，每个测试样本的输出 $\hat{r}_i$ 仅是其自身输入 $\mathbf{X}_i$ 与固定训练集记忆库 $\mathcal{M}_{\mathrm{val}}$ 的确定性函数，严格满足**单样本置换不变性**与**任意评估批大小无关性**。

### 2.4 方向余弦原型核插值与有界局部残差补偿

在基座 `CPK-Base` 中，查询嵌入 $\mathbf{z}_i \in \mathbb{S}^{63}$ 与支持原型 $\mathbf{z}_j^{\mathrm{sup}} \in \mathbb{S}^{63}$ 之间的核对数得分由可学习逆温度 $\gamma_{\mathrm{dir}} \in [2.0, 50.0]$（以对数形式参数化，初值 $\gamma_{\mathrm{dir},0} = 12.0$）缩放余弦相似度给出：

$$\ell_{ij} = \gamma_{\mathrm{dir}}\,\langle \mathbf{z}_i,\, \mathbf{z}_j^{\mathrm{sup}}\rangle, \qquad w_{ij} = \frac{\exp(\ell_{ij})}{\sum_{k}\exp(\ell_{ik})}$$

（训练期在 $M_{ij}^{\mathrm{loo}} = 1$ 处强制 $\ell_{ij} = -\infty$；在完整 `CPK-Net` 中，$\ell_{ij}$ 在对数核空间正交叠加 `URK` 的径向平方幅值惩罚与 `CIPK` 的跨频干涉乘积核项，等价于概率空间多核乘积）。

由单纯形注意力权重 $w_{ij} \ge 0,\; \sum_j w_{ij} = 1$，计算零阶 Nadaraya–Watson 核插值预测与支持集局部上下文质心：

$$\hat{\tilde{r}}_{\mathrm{nw},i} = \sum_{j} w_{ij}\,\tilde{r}_j^{\mathrm{sup}}, \qquad \mathbf{z}_{\mathrm{ctx},i} = \sum_{j} w_{ij}\,\mathbf{z}_j^{\mathrm{sup}} \in \mathbb{R}^{64}.$$

为打破零阶核插值的凸包边界收缩与锚点间台阶误差，构造查询嵌入相对于最近邻支持质心的局部切向差分 $\Delta\mathbf{z}_i = \mathbf{z}_i - \mathbf{z}_{\mathrm{ctx},i} \in \mathbb{R}^{64}$，与 64 维非负模态幅值向量 $\mathbf{h}_i$ 拼接为 128 维输入 $\mathbf{v}_i = [\mathbf{h}_i,\, \Delta\mathbf{z}_i] \in \mathbb{R}^{128}$（启用 `URK` 后扩为 129 维并入截断局部径向能量残差 $\Delta e_i$），送入两层轻量残差映射 $f_{\mathrm{res}}: \mathbb{R}^{128} \xrightarrow{\mathrm{LN}} \mathbb{R}^{64} \xrightarrow{\mathrm{SiLU},\,\mathrm{Drop}(0.15)} \mathbb{R}$ 并施加双曲正切硬限幅：

$$\delta_i = 0.60\,\tanh\!\bigl(f_{\mathrm{res}}(\mathbf{v}_i)\bigr) \in (-0.60,\, +0.60), \qquad \hat{\tilde{r}}_{\mathrm{proto},i} = \hat{\tilde{r}}_{\mathrm{nw},i} + \delta_i.$$

最终反标准化输出物理距离预测 $\hat{r}_i = \sigma_r \hat{\tilde{r}}_{\mathrm{proto},i} + \mu_r$（启用 `GHLD` 后，先将 $\hat{\tilde{r}}_{\mathrm{proto},i}$ 与高斯标签分布读出 $\hat{\tilde{r}}_{\mathrm{ld},i}$ 按置信门控 $w_{\mathrm{ld}}$ 凸融合得到 $\hat{\tilde{r}}_i$，再还原为 $\hat{r}_i = \sigma_r \hat{\tilde{r}}_i + \mu_r$）。

**局部一阶泰勒修正与有界安全阀机理**：
- 在支持集内部稠密区，$\mathbf{z}_i \approx \mathbf{z}_{\mathrm{ctx},i}$，残差头利用高维幅值模态 $\mathbf{h}_i$ 与微小位移 $\Delta\mathbf{z}_i$ 精细消除核离散化台阶；
- 在支持集边界附近，非零位移向量 $\Delta\mathbf{z}_i$ 显式指示外推方向，等价于沿超球面流形的局部一阶泰勒补偿；
- 上界常数 $0.60$ 将外推修正严格锁死在 $\pm 0.60\sigma_r$（在 `S5` 航段约 $\pm 0.24\text{ km}$）以内，充当防稀疏过拟合发散的硬安全阀。

### 2.5 批内无尺度连续排序对比损失（`RnC`）与物理空间协同目标

为在任意样本抽稀密度下维持超球面流形的物理距离单调序，对批内单位嵌入 $\{\mathbf{z}_i\}_{i=1}^{B}$ 与停止梯度的物理距离标签 $\{r_i\}_{i=1}^{B}$ 施加批内无尺度连续排序对比损失（Rank-N-Contrast, `RnC`; Zha et al., 2023）。当小批大小 $B < 3$ 时（无法构成至少一对有序距离三元组比较），该项恒为零；当 $B \ge 3$ 时，定义物理距离成对差 $d_{ik} = |r_i - r_k|$、温度缩放余弦相似度 $s_{ij} = \langle\mathbf{z}_i, \mathbf{z}_j\rangle / \tau$（默认温度 $\tau = 0.20$）及排位不近于正样本候选 $j$ 的分母集合：

$$\mathcal{S}_{i,j} = \Bigl\{k \in \{1, \dots, B\}\setminus\{i\} \;\Big|\; d_{ik} \ge d_{ij} - 10^{-6}\Bigr\},$$

批内 `RnC` 损失定义为全部 $B(B-1)$ 个有序样本对的平均负对数似然：

$$\mathcal{L}_{\mathrm{RnC}}(\mathbf{z}, r) = \frac{1}{B(B-1)}\sum_{i=1}^{B}\sum_{\substack{j=1 \\ j \neq i}}^{B}\left[\operatorname{logsumexp}_{k \in \mathcal{S}_{i,j}}\bigl(s_{ik}\bigr) - s_{ij}\right] = \frac{1}{B(B-1)}\sum_{i=1}^{B}\sum_{\substack{j=1 \\ j \neq i}}^{B} -\ln\frac{\exp\bigl(\langle\mathbf{z}_i, \mathbf{z}_j\rangle / \tau\bigr)}{\sum_{k \in \mathcal{S}_{i,j}}\exp\bigl(\langle\mathbf{z}_i, \mathbf{z}_k\rangle / \tau\bigr)}.$$

**理论保序保障（Zha et al., 2023, Sec. 4, Def. 1 & Thms. 1–3, pp. 4–5; App. A–B, pp. 14–17）**：Zha 等人严格证明，$\mathcal{L}_{\mathrm{RnC}}$ 存在仅由相等距离标签重数决定的严格紧下界 $L^\star$；当优化使 $\mathcal{L}_{\mathrm{RnC}}$ 逼近 $L^\star + \epsilon$ 时，嵌入空间必然收敛至 $\delta_{\mathrm{ord}}$-有序（$\delta_{\mathrm{ord}}$-ordered）几何状态——对任意 $d_{ij} < d_{ik}$，必有 $s_{ij} > s_{ik} + 1/\delta_{\mathrm{ord}}$——且可通过 Rademacher 复杂度降低连续回归泛化误差上界（在紧致单位超球面 $\mathbb{S}^{63}$ 与固定温度 $\tau = 0.20$ 下，温度缩放相似度跨度有界于 $[-5, +5]$，故损失收敛于高于无界下界 $L^\star$ 的紧致流形约束极小值，并在该有界区间内驱动单调保序）。由于 $\mathcal{S}_{i,j}$ 仅依赖序关系 $d_{ik} \ge d_{ij} - 10^{-6}$，**完全不含物理距离核带宽超参**，因此从 `100%` 抽稀至 `12.5%`、相邻样本物理间距放大 8 倍时仍保持无尺度保序稳健性。

最终，`CPK-Base` 在物理距离（km）空间直接构建端到端联合训练目标（`SmoothL1` 阈值 $\beta_{\mathrm{hub}} = 0.5\text{ km}$）：

$$\mathcal{L}_{\mathrm{base}} = \operatorname{SmoothL1}_{0.5}(\hat{r},\, r) + 0.25\,\operatorname{SmoothL1}_{0.5}(\hat{r}_{\mathrm{nw}},\, r) + 0.15\,\mathcal{L}_{\mathrm{RnC}}(\mathbf{z},\, r).$$

其中 `0.25` 权重的纯核锚点监督 $\operatorname{SmoothL1}_{0.5}(\hat{r}_{\mathrm{nw}}, r)$ 强制要求零阶核插值本身精确贴合真实距离，杜绝局部残差头“架空”超球面原型几何；`0.15` 权重的 $\mathcal{L}_{\mathrm{RnC}}$ 则与方向原型核共享完全同构的单位球面余弦度量，实现嵌入序结构与核逆温度 $\gamma_{\mathrm{dir}}$ 的单阶段协同演化。（在完整 `CPK-Net` 中，该目标进一步正交叠加 `CIPK` 条纹锚点/排序项与 `GHLD` 密度加权 KL/SmoothL1 项。）

---

## 3. 实证机理验证与适用边界

### 3.1 `RnC` 与有界局部残差的因果消融证据（专题 04 / 05）

1. **`RnC` 是抵御 `12.5%` 极稀疏原型核坍塌的第一核心支柱（专题 04 120 槽 LOO 消融）**：
   - 在 `100%` 稠密支持集（`480–640` 窗）下，移除 $\mathcal{L}_{\mathrm{RnC}}$ 对平均 MAE 几乎无损（`SCM Q1–Q4` 变化 `-1.68 ± 2.56 m`）；
   - 然而一旦抽稀至 **`12.5%`（仅 `61–81` 个支持原型）**，剥离 $\mathcal{L}_{\mathrm{RnC}}$ 导致全五象限一致剧烈崩塌：`SCM Q1–Q4` MAE 从 `98.63 ± 11.00 m` 恶化 **`+12.80 ± 3.45 m`** 至 `111.43 ± 8.36 m`（超额稀疏退化 $\Delta\Delta\mathrm{MAE} = +14.48 \pm 2.68\text{ m}$，RMSE 暴涨 **`+20.66 ± 7.60 m`**，P95 尾部误差从 `242.57 m` 飙升 `+82.89 m` 至 `325.46 m`），在反向跨 CPA 象限 `Q2` 与 `Q4` 分别造成 **`+24.96 ± 8.07 m`** 与 **`+22.37 ± 5.14 m`** 的严重退化。原因在于：当支持锚点平均间距扩大至 `60–80 m` 时，缺乏 $\delta_{\mathrm{ord}}$-有序约束的编码器会将具有相似局部旁瓣的不同距离样本折叠至超球面近邻，引发严重跨距离区错配。
2. **有界局部残差在极稀疏宽带反向区的补偿价值**：在支持集最稀疏（仅 `61` 窗）的宽带反向象限 `Q4 @ 12.5%` 中，移除局部残差头退化为纯 Nadaraya–Watson 核回归使 MAE 恶化 **`+7.70 ± 7.89 m`**（`78.12 -> 85.83 m`，RMSE 恶化 `+11.69 m`），印证 $\delta_i$ 有效修补了稀疏锚点间的插值台阶与边界收缩。
3. **坚持批内单视图 `RnC` 与轮末静止同步的反面证伪（专题 05 60 槽 `2×2` 析因）**：专题 05 曾检验“在 `bs=16` 下引入跨批步内动量记忆库对比能否缓解小批负样本不足”的假说，结果被明确证伪（`SCM Q1–Q4` 正交交互项 $I = +6.52 \pm 3.89\text{ m}$）：纯净批内 `RnC` 在 `bs=64 -> 16` 切换下完全稳健（仅 `+0.55 m`），证明批内单视图 `RnC` 不存在负样本对饥饿，而轮内保持记忆库静止并在轮末同步则是维持几何一致性的必要前提。

### 3.2 522 检查点白盒探针：原型注意力自适应聚焦与零越界几何验证（专题 08 §5.4）

在专题 08 针对全部 `522` 个 `CPK-Net` 已训检查点执行的零重训白盒推理探针中（全部 522 轮复现误差严格为 `0.00e+00`，且测试查询窗与训练支持记忆窗之间的源航段重叠数恒为 **`0`**），原型注意力展现出清晰的**相对有效支持比稳定 + 绝对带宽自适应锐化**规律（表 3-1）：

| 内部白盒探针指标（`Q1–Q5`, `CPK-Net`） | `100%` 满密度区间 | `12.5%` 极稀疏区间 | 机理演化诠释 |
| :--- | :---: | :---: | :--- |
| **有效支持比** $\rho_{\mathrm{eff}} = \bigl(\sum_j w_{ij}^2\bigr)^{-1} / N_{\mathrm{tr}}$ | **`16.7% – 19.5%`** | **`18.7% – 21.7%`** | 跨 8 倍样本抽稀，核注意力自动保持占支持集约 1/5 的稳定相对聚焦比例（上限 `21.68%`） |
| **绝对有效支持样本数** $N_{\mathrm{eff}}$ | `88.3 – 116.4` | **`12.1 – 16.4`** | 绝对参与加权的近邻原型数随抽稀同步收窄约 7 倍，杜绝稀疏区均匀平均坍缩 |
| **归一化注意力香农熵** $H_{\mathrm{norm}}$ | `0.7435 – 0.7648` | **`0.6482 – 0.6786`** | 注意力分布随稀疏度增大而显著锐化，聚焦于最相似局部原型 |
| **最大单原型权重** $w_{(1)}$ | `0.0163 – 0.0211` | **`0.1077 – 0.1479`** | 主匹配原型权重抬升近 **7 倍**，强化最近邻锚定 |
| **前五原型权重和** $\sum_{k=1}^5 w_{(k)}$ | `0.0770 – 0.0991` | **`0.4367 – 0.5422`** | 极稀疏下约半数注意力质量精准汇聚于前 5 个近邻原型 |
| **`±100 m` 真实邻域权重和** | `0.4494 – 0.6803` | **`0.4466 – 0.5939`** | 即使锚点稀疏 8 倍，仍将约 45%–60% 注意力稳健锁定于真值 `±100 m` 物理邻域内 |

### 3.3 真值区间覆盖与凸组合有界性的严格区分及适用边界

白盒探针进一步对“稀疏外推发散”与“凸包向心收缩”作出严格区分：

1. **测试真值超出训练闭区间 $[r_{\min}, r_{\max}]$ 的几何外距**：在正向训练象限 `Q1 / Q3 / Q5` 上，全部测试窗真值落于训练支持集距离闭区间外部的距离恒为 **`0.00 m`**；在反向训练象限 `Q2 / Q4` 上，全体均值仅 **`0.0025 m`（`2.53 mm`）**（近区 `0.0004 m`、中区 `0.00 m`、远区 `0.0081 m`），纯属毫米级航迹插值端点尾差。
2. **模型输出侧严格代数凸包与实证零越界（杜绝稀疏发散）**：在模型输出侧须明确区分两个层次——纯 Nadaraya–Watson 核插值 $\hat{r}_{\mathrm{nw}} = \sum_j w_{ij} r_j^{\mathrm{sup}}$ 因单纯形凸组合性质，在全部 `522` 个检查点上满足**严格代数凸包有界** $[r_{\min}, r_{\max}]$（越界恒为 **`0.00 m`**）；而叠加有界局部残差 $\delta_i \in (-0.60, +0.60)$ 后的最终预测 $\hat{r}$ 的代数最坏界为 $[r_{\min} - 0.60\sigma_r,\, r_{\max} + 0.60\sigma_r]$，其在全部 `54` 个落盘代表性预测窗上超出 $[r_{\min}, r_{\max}]$ 的距离实测恒为 **`0.00 m`**，属于**边界向心牵引主导下的实证零越界**。这一“核心严格代数凸包 + 外层有界安全阀”机制彻底杜绝了稀疏区离群发散（形成鲜明对比的是，领域参数化分类基线 `Niu-FNN` 在 `Q5 @ 12.5%` 发生剧烈远场崩塌，远区误差飙升至 `436.56 m`）。
3. **残余边界误差的可控向心牵引边界**：在非参数零越界保护下，剩余系统误差表现为随样本稀疏度平滑增大的**可控向心牵引偏置**（`bs=16`, `100% -> 12.5%`：`Q1` 远区由 `+107.63 m` 增至 `+151.14 m`、`Q4` 远区由 `+47.26 m` 增至 `+94.61 m`、`Q2` 近区由 `+109.30 m` 增至 `+131.73 m`）。这构成了原型核架构的清晰物理适用边界：当跨 CPA 航段存在非对称海底坡度或传播环境差异、且远端测试特征落于训练支持集超球面内部而非切向外部时，单靠有限局部残差无法完全消除向心牵引，需结合更宽带宽多快拍物理特征（如 `f64 SCM 17×1s`）从声学信息源头压低系统偏置。

---

## 4. 与既有文献的本质差异对照

| 对比维度 | 既有代表性文献原型 | `CPK-Base` / `CPK-Net` 原型记忆库与批内 `RnC` 的本质演进 |
| :--- | :--- | :--- |
| **非参数支持–查询机制** | **Vinyals et al. (2016)**（*NeurIPS*, Sec. 2.1–2.2, Eqs. (1)–(2), pp. 3–4）情景注意力分类；**Snell et al. (2017)**（*NeurIPS*, Sec. 2.2–2.3, Eqs. (1)–(6), pp. 2–3）类质心欧氏原型分类；**Nadaraya (1964) / Watson (1964)**（未附本地 PDF）固定特征核回归 | 面向连续水声距离回归重构为**训练分区全槽位轮末球面 EMA 记忆库**（$\alpha_{\mathrm{ema}}=0.30/0.50$），训练期采用“批内可微支持 + 75% 历史无放回子采样 + LOO 自匹配屏蔽”，并叠加 $\pm 0.60$ 有界局部残差与 `0.25` 纯核锚点监督，打破纯凸包台阶与收缩 |
| **连续对比监督形式** | **Zhao et al. (2026)**（*Remote Sensing*, `MTCL-Net`, Sec. 2.3, Eqs. (5)–(6), pp. 6–7）：二元矩形窗阈值（$\Delta r = 30\text{ m}$）+ Siamese margin 损失；早期软核对比依赖固定物理带宽 $\tau_r = 0.08\text{ km}$ | 继承 **Zha et al. (2023)**（*NeurIPS*, Sec. 3, Eqs. (1)–(3), pp. 3–4）的**无尺度连续排序对比**，仅依赖物理距离序关系 $d_{ik} \ge d_{ij} - 10^{-6}$，在 `100% -> 12.5%` 间距倍增下无需重调任何物理带宽 |
| **对比相似度度量与训练范式** | **Zha et al. (2023)**（Sec. 5, p. 6; Table 6b–c, p. 9; App. G.3 Table 10, p. 21）：主实验采用负 $L_2$ 距离、双视图 $2N$ 批与“预训练冻结 + 线性探测”两阶段范式 | 改用**单位超球面余弦相似度** $\langle\mathbf{z}_i, \mathbf{z}_j\rangle / \tau$（$\tau=0.20$）使对比度量与原型核注意力完全同构（并将相干能量径向幅值尺度正交解耦至 `URK` 径向核），以**批内单视图（$B \ge 3$）+ 单阶段端到端联合训练**同步优化超球面序几何与核逆温度 |

---

## 5. 规范参考文献

1. **Snell, J., Swersky, K., & Zemel, R. (2017).** Prototypical networks for few-shot learning. *Advances in Neural Information Processing Systems (NeurIPS 2017)* (`arXiv:1703.05175v2`).（本地 PDF：[Prototypical Networks for Few-shot Learning.pdf](../papers_reference/architecture_papers/Prototypical%20Networks%20for%20Few-shot%20Learning.pdf)；主要参照 Section 2.2, Eqs. (1)–(2), p. 2; Section 2.3, Eqs. (3)–(6), p. 3; Section 2.4, Eqs. (7)–(8), p. 4）。
2. **Vinyals, O., Blundell, C., Lillicrap, T., Kavukcuoglu, K., & Wierstra, D. (2016).** Matching networks for one shot learning. *Advances in Neural Information Processing Systems (NeurIPS 2016)* (`arXiv:1606.04080v2`).（本地 PDF：[Matching Networks for One Shot Learning.pdf](../papers_reference/architecture_papers/Matching%20Networks%20for%20One%20Shot%20Learning.pdf)；主要参照 Section 2.1, Eq. (1), p. 3; Section 2.1.1–2.2, Eq. (2), pp. 3–4; Section 5, p. 8）。
3. **Zha, K., Cao, P., Son, J., Yang, Y., & Katabi, D. (2023).** Rank-N-Contrast: Learning continuous representations for regression. *Advances in Neural Information Processing Systems (NeurIPS 2023)* (`arXiv:2210.01189v2`).（本地 PDF：[Rank-N-Contrast Learning Continuous Representations for Regression.pdf](../papers_reference/architecture_papers/Rank-N-Contrast%20Learning%20Continuous%20Representations%20for%20Regression.pdf)；主要参照 Section 3, Eqs. (1)–(3), pp. 3–4; Section 4, Definition 1 & Theorems 1–3, pp. 4–5; Section 5.2–5.3 & Table 6, pp. 8–9; Appendix A–B, pp. 14–17; Appendix G.3 Table 10, p. 21）。
4. **Zhao, J., Qin, Z., Ma, B., Lan, W., Liu, B., & Pang, S. (2026).** MTCL-Net: A multi-task contrastive learning network for underwater acoustic source ranging. *Remote Sensing*, 18(9), 1343. DOI: `10.3390/rs18091343`.（本地 PDF：[MTCL-Net A multi-task contrastive learning network for underwater acoustic source ranging.pdf](../papers_reference/architecture_papers/MTCL-Net%20A%20multi-task%20contrastive%20learning%20network%20for%20underwater%20acoustic%20source%20ranging.pdf)；主要参照 Section 2.1–2.4, Eqs. (5)–(9), pp. 3–8; Section 3.2.2, p. 13）。
5. **Nadaraya, E. A. (1964).** On estimating regression. *Theory of Probability and Its Applications*, 9(1), 141–142.（**未附本地 PDF**）。
6. **Watson, G. S. (1964).** Smooth regression analysis. *Sankhyā: The Indian Journal of Statistics, Series A*, 26(4), 359–372.（**未附本地 PDF**）。

实现源码、变量名与审计账本映射见 [工程实现与审计溯源总表](traceability.md)。
