# 04. 轮末同步情景原型记忆库与批内连续排序对比正则

> **论文写作速查卡（Epoch-Synchronized Episodic Prototype Memory & In-Batch Rank-N-Contrast）**
>
> | 维度 | 核心内容 |
> | :--- | :--- |
> | **规范中英术语** | 轮末同步情景原型记忆库与批内连续排序对比正则（*Epoch-Synchronized Episodic Prototype Memory & In-Batch Rank-N-Contrast*）；所属基座 **`CPK-Base`**，由**可训练复值编码器与基于支持集的原型核读出**构成，是 **`CPK-Net`** 在极稀疏监督下缓解参数坍塌的几何回归基座 |
> | **一句话核心机制** | 在严格训练分区零泄漏契约下，通过无需设定物理核带宽的批内连续排序对比监督（`RnC`），鼓励基于拖船轨迹的水平距离代理更近的样本在单位超球面 $\mathbf{z}\in \mathbb{S}^{63}$ 上获得更高嵌入相似度；借助轮内静止、轮末球面 EMA 同步的情景原型记忆库 $\mathcal{M}$ 与留一法自匹配屏蔽执行可微 Nadaraya–Watson 核平滑插值，并以学习得到的有界局部残差 $\delta_i = 0.60\tanh(\cdot)$ 实施局部修偏 |
> | **关键参数与实证速查** | 方向嵌入 $\mathbf{z}\in \mathbb{S}^{63}$，核尺度 $\gamma_{\mathrm{dir}}\in[2, 50]$（初值 `12.0`）；批外有效历史记忆非空时无放回子采样率 **`75%`**（$\max(1, \operatorname{round}(0.75\,K))$）；轮末 EMA 保留系数 $\alpha_{\mathrm{ema}} = 0.30$（基座；开启 `URK` 时为 `0.50`）；有界局部残差上界 **`0.60`**（归一化单位）；水平距离代理损失含纯核锚点权重 `0.25` 与批内 `RnC` 权重 `0.15`（$\tau=0.20, B\ge 3$）；架构演进消融依据：专题 04 早期音频启发原型核基座剥离 `RnC` 在 `12.5%` 使 `SCM Q1–Q4` 恶化 **`+12.80 ± 3.45 m`**（RMSE `+20.66 m`），专题 05 联合移除步内写库与跨批对比（`Memory-RnC`）在 `Q1–Q5 @ 100%` 录得 **`-14.49 ± 2.76 m`**；专题 06–08 合计 **`522` 个检查点（`252` 个 Full + `270` 个消融）** 白盒探针中，Full 分组（`100% -> 12.5%`）有效支持比稳定于 **`16.7%–19.5% -> 18.7%–21.7%`**（绝对支持数 `88.3–116.4 -> 12.1–16.4`），归一化熵 $H_{\mathrm{norm}}$ 由 `0.7435–0.7648` 锐化至 **`0.6482–0.6786`**，最大单原型权重升近 7 倍至 **`0.1077–0.1479`**，`±100 m` 邻域权重维持 **`0.4466–0.6803`**；输出有界性须分三层核算：纯 NW 核 $\hat{r}_{\mathrm{nw}}$ 严格位于有效支持标签凸包 $[r_{\min}, r_{\max}]$（本地导出的 **`54` 个逐窗 CSV 文件、共 `40,300` 条预测记录** 中 `0` 例越界），原型分支 $\hat{r}_{\mathrm{proto}} \in [r_{\min} - 0.60\sigma_r,\, r_{\max} + 0.60\sigma_r]$，启用 `GHLD` 后最终输出进一步与 $\hat{r}_{\mathrm{ld}} \in [\mu_r - 2.2\sigma_r,\, \mu_r + 2.2\sigma_r]$ 凸融合（**代数上不保证留在 $[r_{\min}, r_{\max}]$ 内**）；实测 `22` 个 Full 检查点（`16,300` 条记录）`0` 例最终越界，但 `Q1 @ 12.5%, bs=16, seed=2026, w/o SC-BRN` 存在 **`3` 例** 最终预测低于支持下界 `2.525–4.298 m` |
> | **审稿边界红线** | ① 必须严格区分**测试标签（基于拖船轨迹的水平距离代理）超出训练支持闭区间的几何外距**（比较测试标签而非预测值，`Q1/Q3/Q5 = 0.00 m`，`Q2/Q4` 均值 `0.0025 m`，上述 `3` 例消融越界窗上该指标仍为 `0`）与**模型输出的三层有界性**（纯 NW $\hat{r}_{\mathrm{nw}} \in [r_{\min}, r_{\max}]$ 严格代数凸包有界；原型分支 $\hat{r}_{\mathrm{proto}} \in [r_{\min} - 0.60\sigma_r,\, r_{\max} + 0.60\sigma_r]$；含 `GHLD` 最终输出融合 $\hat{r}_{\mathrm{ld}} \in [\mu_r - 2.2\sigma_r,\, \mu_r + 2.2\sigma_r]$，代数上不保证不越界；导出台账为 `54` 个 CSV 文件 / `40,300` 条记录，`22` 个 Full / `16,300` 条记录 `0` 例越界，`w/o SC-BRN` 存在 `3` 例轻度越界，**不得宣称全部代表性预测窗零越界或彻底杜绝稀疏外推离群**）；② 跨 CPA 距离重叠切分协议检验的是**同事件跨 CPA 航段泛化**（两侧航段共享重叠距离区间，`61–81` 为最稀疏档训练窗数，验证选模仍使用 `140` 或 `160` 个验证窗），不可据此推出超出训练距离域或跨海区泛化结论；残余边界误差表现为可控向心牵引（`Q1 Far +107.63 -> +151.14 m`、`Q4 Far +47.26 -> +94.61 m`、`Q2 Near +109.30 -> +131.73 m`），难以仅靠有界局部残差消除；③ 本文聚焦 `CPK-Base` 共享机制，无增广双前向与径向幅值惩罚（`URK`）、跨频乘积核（`CIPK`）及混合分布读出（`GHLD`）分别在对应扩展文档独立展开 |

```mermaid
flowchart TD
    H["末端非负模态幅值向量 h (64 维; 开启 CIPK 评估态为校准向量 h_tilde)"] --> PROJ["超球面投影与 L2 归一化 -> 单位方向嵌入 z in S^63"]
    PROJ --> RNC["批内无带宽连续排序对比监督 L_RnC (tau=0.20, B >= 3, 鼓励近标签样本高相似度)"]
    PROJ --> SPLIT{"训练态 vs 评估态"}
    SPLIT -- "训练态: 混合情景支持集" --> MIX["S = 当前批可微支持 || 批外有效历史非空时无放回子采样 max(1, round(0.75 K)) + 有异 ID 时 LOO 屏蔽"]
    SPLIT -- "评估态: 严格只读查询" --> READ["只读查询全部已同步有效训练支持原型 M (零测试泄漏, 单样本置换不变)"]
    MEM["情景原型记忆库 M (仅限训练分区, 同轮静止)"] -. "历史冻结原型" .-> MIX
    MEM -. "只读已同步有效原型" .-> READ
    MIX --> KERNEL["方向余弦原型核 Softmax 权重 w_ij (逆温度 gamma_dir in [2, 50])"]
    READ --> KERNEL
    KERNEL --> NW["零阶核加权插值 r_tilde_nw = sum_j w_ij * r_tilde_j 与加权欧氏平均上下文 z_ctx"]
    NW --> RES["学习得到的有界局部残差 delta = 0.60 * tanh(f_res([h, z - z_ctx])) -> 原型预测 r_tilde_proto = r_tilde_nw + delta"]
    H --> RES
    RES --> LOSS["水平距离代理 km 空间协同目标: SmoothL1(r_hat, r) + 0.25*SmoothL1(r_hat_nw, r) + 0.15*L_RnC"]
    PROJ -. "轮内无梯度延迟累积, 轮末球面 EMA 同步 (alpha_ema=0.30; URK 为 0.50)" .-> MEM
```

---

## 1. 设计动机与水声物理/统计直觉

### 1.1 稀疏监督下参数化回归头的坍塌与基于支持集的原型核读出转型

在 SWellEx-96 `S5` 同事件跨 CPA 测距任务中，数据切分采用跨 CPA 距离重叠协议（先按 CPA 划分接近/远离两侧航段，再取两侧共同覆盖的距离区间；抽稀后支持集端点可能略有变化，该协议检验的是**同事件跨 CPA 航段泛化**，而非超出训练距离域或跨海区的外推泛化）。当训练样本按时间等距抽稀至 `12.5%`（各象限最稀疏档仅余 $N_{\mathrm{tr}} \in \{61, 71, 81\}$ 个训练窗，而模型选择阶段仍使用 `140` 或 `160` 个验证窗）时，依赖高自由度全连接权重或离散概率桶的参数化读出头面临每轮优化步数骤减与稀疏边界区震荡的双重打击（例如内部强参数化对照［双流 Conformer + LD］在 `12.5% bs=64` 下测试 MAE 恶化至 `195.37 ± 18.50 m`）。正如 Zhao et al. (2026, Sec. 3.2.2, p. 13) 对水声有限区间测距误差结构的诊断，位于距离范围近端与远端的样本仅拥有**单侧相邻样本支持（one-sided adjacent sample support）**；在极端稀疏抽稀下，参数化映射缺乏足够的局部密度支撑，容易向训练集均值坍缩或产生剧烈离群预测。

小样本度量学习——Matching Networks（Vinyals et al., 2016, Sec. 2.1, Eq. (1), p. 3）与 Prototypical Networks（Snell et al., 2017, Sec. 2.2, Eqs. (1)–(2), p. 2）——结合经典 Nadaraya–Watson 核平滑回归（Nadaraya, 1964; Watson, 1964），提供了一条结构转型路径：将基座 `CPK-Base` 构建为**可训练复值编码器与基于支持集的原型核读出**，使距离映射由“完全隐式记忆在末端参数化全连接/分类头中”转化为“由可训练编码器学习有序特征表征，并在读出端检索真实训练支持集邻域、辅以有界局部残差修偏”，显著降低读出端参数自由度对训练样本密度的敏感性。

### 1.2 落地水声连续测距的三大核心挑战

将小样本分类原型网络改造成高精度连续水声测距基座 `CPK-Base`（可训练复值编码器 + 基于支持集的原型核读出），必须同时攻克三项关键机理难题：

1. **支持集零泄漏与同轮几何平稳性**：情景查询必须从契约与实现上杜绝验证/测试窗混入支持集；同时，若在训练步内实时覆盖记忆库，同轮不同批次将面对持续漂移的非平稳支持几何，引发检索振荡。
2. **Nadaraya–Watson 凸包边界收缩与离散化台阶误差**：纯凸组合 $\hat{\tilde{r}}_{\mathrm{nw},i} = \sum_j w_{ij}\tilde{r}_j$ 的值域被代数锁定在有效支持集标签闭包 $[\min_j \tilde{r}_j,\, \max_j \tilde{r}_j]$ 内部，在区间两端容易引发近场正偏置与远场负收缩偏置，在稀疏锚点之间也会留下插值台阶误差。
3. **无带宽超参的连续嵌入排序监督需求**：当样本从 `100%` 抽稀至 `12.5%` 时，相邻训练锚点的距离间距扩大数倍。依赖固定物理距离核带宽（如固定 $\tau_r = 0.08\text{ km}$）或硬矩形距离阈值的对比损失容易出现正样本枯竭；嵌入空间需要一种**无需设定物理核带宽的批内排序监督**，持续鼓励标签距离更近的样本获得更高的嵌入相似度，缓解稀疏特征流形碎片化（Zha et al., 2023, Fig. 1, pp. 1–2）。

---

## 2. 数学形式化与理论性质分析

### 2.1 严格训练分区零泄漏契约与支持集记忆库结构

设有效训练子集包含 $N_{\mathrm{tr}} \ge 2$ 个互异样本身份索引 $\{id_1, \dots, id_{N_{\mathrm{tr}}}\}$ 及其对应**基于拖船轨迹的水平距离代理**标签 $r_j \in \mathbb{R}_{>0}$（单位：km，由拖船与垂直线列阵经纬度地表距离按分析窗中心插值得到，而非包含水下声源与阵元深度的三维物理斜距）。仅基于训练子集计算距离均值 $\mu_r$ 与**总体标准差** $\sigma_r$（`ddof=0`，以区别于多随机种子实验指标报告所用的样本标准差 `ddof=1`），定义标准化距离坐标：

$$\tilde{r}_j = \frac{r_j - \mu_r}{\sigma_r}, \qquad j = 1, \dots, N_{\mathrm{tr}}.$$

支持集情景原型记忆库 $\mathcal{M}$ 严格按训练分区样本身份升序建立固定槽位：

$$\mathcal{M} = \Bigl\{\bigl(\mathbf{z}_j^{\mathrm{sup}},\; \tilde{r}_j,\; v_j\bigr)\Bigr\}_{j=1}^{N_{\mathrm{tr}}}, \qquad \mathbf{z}_j^{\mathrm{sup}} \in \mathbb{S}^{63},\quad v_j \in \{0, 1\},$$

其中 $v_j$ 为原型有效性标记（初始化全为 $0$，在对应训练样本首次完成轮末同步后置 $1$）。（注：当在完整 `CPK-Net` 中分别启用扩展机制 **`URK`** 与 **`CIPK`** 时，记忆库槽位扩展为 $\mathcal{M} = \{(\mathbf{z}_j^{\mathrm{sup}}, e_j^{\mathrm{sup}}, \mathbf{s}_j^{\mathrm{sup}}, \tilde{r}_j, v_j)\}_{j=1}^{N_{\mathrm{tr}}}$，同步记录标准化径向对数幅值坐标 $e_j^{\mathrm{sup}} \in [-4, 4]$ 与单位跨频干涉嵌入 $\mathbf{s}_j^{\mathrm{sup}} \in \mathbb{S}^{47}$。）

**零泄漏双门禁契约**：训练期每一步前向与损失计算均强制核验两项不变量：① 当前批次全部样本身份均严格归属于训练分区索引集合；② 批次距离代理标签与记忆库对应槽位记录的 $r_j$ 在浮点容差内逐样本完全一致。任何验证集或测试集样本在任何阶段均无权进入记忆库槽位或触发同步写入。

### 2.2 方向超球面投影、训练期混合支持集与留一法（LOO）屏蔽

由 `MCRE` 输出的 64 维非负模态幅值向量 $\mathbf{h}_i \in \mathbb{R}_{>0}^{64}$（启用 `CIPK` 且处于评估态时为经幂律校准的 $\tilde{\mathbf{h}}_i$）经层归一化与两层非线性投影映射至单位超球面 $\mathbb{S}^{63}$：

$$\mathbf{z}_i = \frac{\mathbf{u}_i}{\max(\|\mathbf{u}_i\|_2,\, \varepsilon)}, \qquad \mathbf{u}_i = \mathbf{W}_2\,\operatorname{SiLU}\!\Bigl(\mathbf{W}_1\,\operatorname{LN}(\mathbf{h}_i) + \mathbf{b}_1\Bigr) + \mathbf{b}_2 \in \mathbb{R}^{64},$$

其中数值保护常数 $\varepsilon = 10^{-8}$，当 $\|\mathbf{u}_i\|_2 \ge 10^{-8}$ 时，$\mathbf{z}_i$ 严格位于单位超球面 $\mathbb{S}^{63}$ 上。

在训练阶段，遵循 Matching Networks 的情景训练对齐原则（Vinyals et al., 2016, Sec. 2.2, Eq. (2), p. 4），当前小批 $B$ 个样本先直接置于支持集前端（保留端到端可微梯度）：

$$S_{\mathrm{batch}} = \Bigl\{\bigl(\mathbf{z}_i,\; \tilde{r}_i,\; id_i\bigr)\Bigr\}_{i=1}^{B}.$$

当历史轮次已同步出有效原型时，提取所有**不在当前批次内**的有效历史原型槽位集合 $\mathcal{M}_{\mathrm{out}} = \{m \mid v_m = 1 \wedge m \notin \mathcal{I}_{\mathrm{batch}}\}$。为控制大样本查询复杂度（Vinyals et al., 2016, Sec. 5, p. 8）并注入情景结构随机正则化，**仅在 $\mathcal{M}_{\mathrm{out}}$ 非空时**按固定比例 $q_{\mathrm{sub}} = 0.75$ 从 $\mathcal{M}_{\mathrm{out}}$ 中**无放回随机子采样** $K_{\mathrm{mem}} = \max\bigl(1,\, \operatorname{round}(0.75\,|\mathcal{M}_{\mathrm{out}}|)\bigr)$ 个冻结历史原型构成 $S_{\mathrm{mem}}$（当 $\mathcal{M}_{\mathrm{out}}$ 为空时不执行采样，$S_{\mathrm{mem}} = \emptyset$），拼接形成当步混合支持集：

$$S = S_{\mathrm{batch}} \;\Vert\; S_{\mathrm{mem}}, \qquad |S| = B + K_{\mathrm{mem}}.$$

**留一法自匹配屏蔽（Leave-One-Out Self-Masking）**：由于当前批样本同时作为查询与支持集前端成员出现，若允许样本 $i$ 匹配自身槽位，因 $\langle\mathbf{z}_i, \mathbf{z}_i\rangle = 1$ 达到余弦上界，Softmax 注意力将坍缩为 $w_{ii} \to 1$，使模型退化为恒等自复制器。因此，定义身份匹配矩阵 $m_{ij} = \mathbb{I}(id_i = id_j^{\mathrm{sup}})$ 与异 ID 候选存在指示 $a_i = \bigvee_{j=1}^{|S|} (\neg m_{ij})$，构造有效屏蔽掩码：

$$M_{ij}^{\mathrm{loo}} = m_{ij} \wedge a_i.$$

**仅当支持集中至少存在一个异 ID 候选（$a_i = 1$）时**，在计算核归一化权重前将 $M_{ij}^{\mathrm{loo}} = 1$ 位置的对数核得分置为 $-\infty$，迫使每个训练样本依赖其他训练样本预测自身距离；若出现所有候选均与查询同 ID 的极端单身份退化情形（$a_i = 0$），则自动保留单身份回退、不屏蔽自身，避免全 $-\infty$ 导致的数值奇异。

### 2.3 轮内延迟累积、轮末球面 EMA 同步与评估期置换不变性

1. **轮内静止与延迟累积（Epoch-Consistent Memory）**：在单个训练轮次的全部小批更新中，已同步原型 $\{\mathbf{z}_j^{\mathrm{sup}}\}$ 始终保持冻结静止，使同轮各批次面对一致的支持集几何。各批次仅将阻断梯度的单位嵌入 $\operatorname{sg}(\mathbf{z}_i)$ 按样本槽位累加至轮内临时求和缓冲 $\mathbf{A}_j \leftarrow \mathbf{A}_j + \operatorname{sg}(\mathbf{z}_i)$ 与计数缓冲 $n_j \leftarrow n_j + 1$。
2. **轮末球面指数移动平均同步**：每轮结束后，对本轮全部观测样本（$n_j > 0$）计算轮内平均方向向量并重投影至单位超球面：
   $$\bar{\mathbf{z}}_j = \operatorname{L2Norm}\!\left(\frac{\mathbf{A}_j}{n_j}\right) \in \mathbb{S}^{63}.$$
   设历史原型保留系数为 $\alpha_{\mathrm{ema}} \in (0, 1)$（在 `CPK-Base` 中取 $\alpha_{\mathrm{ema}} = 0.30$；在完整 `CPK-Net` 开启 **`URK`** 无增广原型同步后提升至 $\alpha_{\mathrm{ema}} = 0.50$ 以进一步平滑跨轮方差）：
   - 若该槽位尚未初始化（$v_j = 0$），直接赋值为 $\mathbf{z}_j^{\mathrm{sup,new}} = \bar{\mathbf{z}}_j$ 并置 $v_j = 1$（不与零向量做 EMA 混合）；
   - 若已有效（$v_j = 1$），执行球面线性混合后再归一化：
     $$\mathbf{z}_j^{\mathrm{sup,new}} = \operatorname{L2Norm}\!\Bigl(\alpha_{\mathrm{ema}}\,\mathbf{z}_j^{\mathrm{sup,old}} + (1 - \alpha_{\mathrm{ema}})\,\bar{\mathbf{z}}_j\Bigr) \in \mathbb{S}^{63}.$$
   同步完毕后立即清空轮内全部临时累积缓冲。完整记忆库状态随模型检查点持久化保存，确保续训与推理恢复时几何状态一致。

**定理 2.1（评估期严格只读、单样本置换不变性与批切分无关性）**：在验证与测试评估态下，模型严格仅以记忆库中全部**已同步的有效训练槽位** $\mathcal{M}_{\mathrm{val}} = \{j \mid v_j = 1\}$ 作为只读支持集——既不将同批其他测试样本混入支持集，也不施加样本身份屏蔽，且绝不向轮内缓冲写入任何状态。因此，对任意测试查询序列 $\{\mathbf{X}_i\}_{i=1}^{N_{\mathrm{te}}}$，每个测试样本的输出 $\hat{r}_i$ 仅是其自身输入 $\mathbf{X}_i$ 与固定训练集记忆库 $\mathcal{M}_{\mathrm{val}}$ 的确定性函数，满足**单样本置换不变性**与**评估批切分无关性**。

### 2.4 方向余弦原型核插值与学习得到的有界局部残差

在基座 `CPK-Base` 中，查询嵌入 $\mathbf{z}_i \in \mathbb{S}^{63}$ 与支持原型 $\mathbf{z}_j^{\mathrm{sup}} \in \mathbb{S}^{63}$ 之间的核对数得分由可学习逆温度 $\gamma_{\mathrm{dir}} \in [2.0, 50.0]$（以对数形式参数化，初值 $\gamma_{\mathrm{dir},0} = 12.0$）缩放余弦相似度给出：

$$\ell_{ij} = \gamma_{\mathrm{dir}}\,\langle \mathbf{z}_i,\, \mathbf{z}_j^{\mathrm{sup}}\rangle, \qquad w_{ij} = \frac{\exp(\ell_{ij})}{\sum_{k}\exp(\ell_{ik})}$$

（训练期在 $M_{ij}^{\mathrm{loo}} = 1$ 处强制 $\ell_{ij} = -\infty$；在完整 `CPK-Net` 中，$\ell_{ij}$ 在对数核空间叠加 `URK` 的查询条件化截断平方径向惩罚与 `CIPK` 的跨频干涉核项，组合为未归一化匹配因子的乘积）。

由单纯形注意力权重 $w_{ij} \ge 0,\; \sum_j w_{ij} = 1$，计算零阶 Nadaraya–Watson 核插值预测与支持集加权欧氏平均上下文向量：

$$\hat{\tilde{r}}_{\mathrm{nw},i} = \sum_{j} w_{ij}\,\tilde{r}_j^{\mathrm{sup}}, \qquad \mathbf{z}_{\mathrm{ctx},i} = \sum_{j} w_{ij}\,\mathbf{z}_j^{\mathrm{sup}} \in \mathbb{R}^{64}.$$

为缓解零阶核插值的凸包边界收缩与锚点间台阶误差，构造查询嵌入与加权欧氏平均上下文向量之间的欧氏差分 $\Delta\mathbf{z}_i = \mathbf{z}_i - \mathbf{z}_{\mathrm{ctx},i} \in \mathbb{R}^{64}$（直接取 $\mathbb{R}^{64}$ 欧氏向量差，未施加超球面切空间投影或一阶导数约束），与 64 维非负模态幅值向量 $\mathbf{h}_i$ 拼接为 128 维输入 $\mathbf{v}_i = [\mathbf{h}_i,\, \Delta\mathbf{z}_i] \in \mathbb{R}^{128}$（启用 `URK` 后扩为 129 维并入截断局部径向残差 $\Delta e_i$），送入两层轻量多层感知机 $f_{\mathrm{res}}: \mathbb{R}^{128} \xrightarrow{\mathrm{LN}} \mathbb{R}^{64} \xrightarrow{\mathrm{SiLU},\,\mathrm{Drop}(0.15)} \mathbb{R}$ 并施加双曲正切硬限幅，形成**学习得到的有界局部残差**：

$$\delta_i = 0.60\,\tanh\!\bigl(f_{\mathrm{res}}(\mathbf{v}_i)\bigr) \in (-0.60,\, +0.60), \qquad \hat{\tilde{r}}_{\mathrm{proto},i} = \hat{\tilde{r}}_{\mathrm{nw},i} + \delta_i.$$

最终反标准化输出水平距离代理预测：仅启用原型分支时为 $\hat{r}_i = \hat{r}_{\mathrm{proto},i} = \sigma_r \hat{\tilde{r}}_{\mathrm{proto},i} + \mu_r$；启用 `GHLD` 后，先将 $\hat{\tilde{r}}_{\mathrm{proto},i}$ 与高斯标签分布读出 $\hat{\tilde{r}}_{\mathrm{ld},i} \in [-2.2, +2.2]$ 按门控权重 $w_{\mathrm{ld}}$ 凸融合得到 $\hat{\tilde{r}}_i = (1 - w_{\mathrm{ld}})\hat{\tilde{r}}_{\mathrm{proto},i} + w_{\mathrm{ld}}\hat{\tilde{r}}_{\mathrm{ld},i}$，再还原为 $\hat{r}_i = \sigma_r \hat{\tilde{r}}_i + \mu_r$。

**学习得到的有界局部残差与安全阀机理**：
- 在支持集内部稠密区，$\mathbf{z}_i$ 与加权欧氏平均 $\mathbf{z}_{\mathrm{ctx},i}$ 接近，残差 MLP 联合利用 $\mathbf{h}_i$ 与 $\Delta\mathbf{z}_i$ 学习修补核离散化台阶；
- 在支持集区间边界附近，非零欧氏差分 $\Delta\mathbf{z}_i$ 为 MLP 提供可学习的局部修偏输入（属数据驱动的残差映射，而非严格意义上的黎曼切空间一阶泰勒展开）；
- 上界常数 $0.60$ 将原型分支的局部残差修正严格限制在 $\pm 0.60\sigma_r$（在 `S5` 航段约 $\pm 0.24\text{ km}$）以内，使原型分支预测保守有界于 $[r_{\min} - 0.60\sigma_r,\, r_{\max} + 0.60\sigma_r]$（启用 `GHLD` 时，最终输出的保守界还需进一步涵盖 $\hat{r}_{\mathrm{ld}} \in [\mu_r - 2.2\sigma_r,\, \mu_r + 2.2\sigma_r]$）。

### 2.5 无需设定物理核带宽的批内连续排序监督（`RnC`）与协同目标

为在跨密度抽稀条件下持续塑造有序嵌入几何，对批内单位嵌入 $\{\mathbf{z}_i\}_{i=1}^{B}$ 与停止梯度的水平距离代理标签 $\{r_i\}_{i=1}^{B}$ 施加批内连续排序对比损失（Rank-N-Contrast, `RnC`; Zha et al., 2023）。当小批大小 $B < 3$ 时（无法构成至少一对有序距离三元组比较），该项恒为零；当 $B \ge 3$ 时，定义标签距离差 $d_{ik} = |r_i - r_k|$、固定温度缩放余弦相似度 $s_{ij} = \langle\mathbf{z}_i, \mathbf{z}_j\rangle / \tau$（默认温度 $\tau = 0.20$）及排位不近于正样本候选 $j$ 的分母集合（固定距离容差 $10^{-6}\text{ km}$）：

$$\mathcal{S}_{i,j} = \Bigl\{k \in \{1, \dots, B\}\setminus\{i\} \;\Big|\; d_{ik} \ge d_{ij} - 10^{-6}\Bigr\},$$

批内 `RnC` 损失定义为全部 $B(B-1)$ 个有序样本对的平均负对数似然：

$$\mathcal{L}_{\mathrm{RnC}}(\mathbf{z}, r) = \frac{1}{B(B-1)}\sum_{i=1}^{B}\sum_{\substack{j=1 \\ j \neq i}}^{B}\left[\operatorname{logsumexp}_{k \in \mathcal{S}_{i,j}}\bigl(s_{ik}\bigr) - s_{ij}\right] = \frac{1}{B(B-1)}\sum_{i=1}^{B}\sum_{\substack{j=1 \\ j \neq i}}^{B} -\ln\frac{\exp\bigl(\langle\mathbf{z}_i, \mathbf{z}_j\rangle / \tau\bigr)}{\sum_{k \in \mathcal{S}_{i,j}}\exp\bigl(\langle\mathbf{z}_i, \mathbf{z}_k\rangle / \tau\bigr)}.$$

**理论前提与在 `CPK-Net` 中的适用边界**：Zha et al. (2023, Sec. 4, Def. 1 & Thms. 1–3, pp. 4–5; App. A–B, pp. 14–17) 证明了 $\mathcal{L}_{\mathrm{RnC}}$ 存在由相等标签重数决定的下界 $L^\star$，且在损失充分逼近 $L^\star + \epsilon$ 的前提下可推出 $\delta_{\mathrm{ord}}$-有序分离性质（对任意 $d_{ij} < d_{ik}$ 有 $s_{ij} > s_{ik} + 1/\delta_{\mathrm{ord}}$）。但该严格分离定理**不能直接套用于 `CPK-Net` 的当前实现**：
1. 在单位超球面 $\mathbb{S}^{63}$ 上采用固定温度 $\tau = 0.20$ 的余弦相似度时，得分严格有界于 $s_{ij} \in [-5, +5]$（任意两对得分差最大不超过 $10$），因此只要批内存在互异的标签距离，对任何 $\delta_{\mathrm{ord}} \le 0.1$ 均不可能在代数上满足 $s_{ij} - s_{ik} > 1/\delta_{\mathrm{ord}} \ge 10$；
2. 本文采用**批内单视图**形式、固定 $10^{-6}\text{ km}$ 距离容差，并将 $\mathcal{L}_{\mathrm{RnC}}$ 嵌入含回归损失的多项联合目标中协同优化；同时，不同抽稀密度下的小批采样会改变实际参与批内排序比较的样本对分布。

因此，在 `CPK-Base` / `CPK-Net` 中，应将 $\mathcal{L}_{\mathrm{RnC}}$ 精确界定为**无需设定物理核带宽的批内排序监督，用于鼓励标签距离更近的样本获得更高的嵌入相似度**：由于 $\mathcal{S}_{i,j}$ 仅依赖序关系 $d_{ik} \ge d_{ij} - 10^{-6}$，不含物理距离核带宽超参，在 `100% -> 12.5%` 抽稀引起相邻样本间距放大时仍无需手动重调核带宽。

最终，`CPK-Base` 在水平距离代理（km）空间直接构建端到端联合训练目标（`SmoothL1` 阈值 $\beta_{\mathrm{hub}} = 0.5\text{ km}$）：

$$\mathcal{L}_{\mathrm{base}} = \operatorname{SmoothL1}_{0.5}(\hat{r},\, r) + 0.25\,\operatorname{SmoothL1}_{0.5}(\hat{r}_{\mathrm{nw}},\, r) + 0.15\,\mathcal{L}_{\mathrm{RnC}}(\mathbf{z},\, r).$$

其中 `0.25` 权重的纯核锚点监督 $\operatorname{SmoothL1}_{0.5}(\hat{r}_{\mathrm{nw}}, r)$ 约束零阶核插值本身贴合距离标签，避免局部残差头架空原型检索；`0.15` 权重的 $\mathcal{L}_{\mathrm{RnC}}$ 则与方向原型核共享同构的单位球面余弦度量，实现嵌入排序几何与核逆温度 $\gamma_{\mathrm{dir}}$ 的单阶段协同优化。（在完整 `CPK-Net` 中，该目标进一步叠加 `CIPK` 跨频锚点/排序项与 `GHLD` 密度加权 KL/SmoothL1 项。）

---

## 3. 实证机理验证与适用边界

### 3.1 `RnC`、局部残差与轮末静止同步的架构演进依据（专题 04 / 05）

以下历史消融来自专题 04 与专题 05 的前序架构探索，用以提供 `CPK-Base` 选择批内单视图 `RnC`、有界局部残差与轮末静止同步的**架构演进依据**（而非直接等同于终版 `CPK-Net` 的单因素剥离实验）：

1. **早期音频启发原型核基座上的 `RnC` 消融（专题 04 120 槽 LOO 消融）**：
   - 该消融在专题 04 的早期小样本音频启发原型核基座上执行：在 `100%` 稠密支持集（`480–640` 窗）下，移除 $\mathcal{L}_{\mathrm{RnC}}$ 对平均 MAE 几乎无损（`SCM Q1–Q4` 变化 `-1.68 ± 2.56 m`）；
   - 然而一旦抽稀至 **`12.5%`（仅 `61–81` 个训练支持窗，验证选模仍用 `140` 或 `160` 窗）**，剥离 $\mathcal{L}_{\mathrm{RnC}}$ 导致全五象限一致退化：`SCM Q1–Q4` MAE 从 `98.63 ± 11.00 m` 恶化 **`+12.80 ± 3.45 m`** 至 `111.43 ± 8.36 m`（超额稀疏退化 $\Delta\Delta\mathrm{MAE} = +14.48 \pm 2.68\text{ m}$，RMSE 增长 **`+20.66 ± 7.60 m`**，P95 尾部误差从 `242.57 m` 升至 `325.46 m`），在反向跨 CPA 象限 `Q2` 与 `Q4` 分别造成 **`+24.96 ± 8.07 m`** 与 **`+22.37 ± 5.14 m`** 的退化。这说明在极稀疏锚点下，缺乏无带宽连续排序监督更容易导致不同距离样本在超球面上发生近邻错配。
2. **有界局部残差在极稀疏宽带反向区的历史消融证据（专题 04）**：在同一早期原型核基座的宽带反向最稀疏象限 `Q4 @ 12.5%`（仅 `61` 个训练窗）中，移除局部残差头退化为纯 Nadaraya–Watson 核回归使 MAE 恶化 **`+7.70 ± 7.89 m`**（`78.12 -> 85.83 m`，RMSE 恶化 `+11.69 m`），支持保留学习得到的有界局部残差以修补稀疏锚点间的插值台阶与边界收缩。
3. **坚持批内单视图 `RnC` 与轮末静止同步的联合改动证伪（专题 05）**：专题 05 在前序波导–原型核架构上评估了 `Memory-RnC`（步内写库叠加跨批动量记忆库对比）及其剥离效果：移除 `Memory-RnC` 在 `Q1–Q5 @ 100%` 上表现为 **`-14.49 ± 2.76 m`**（且在 `bs=64 -> 16` 的 60 槽 `2×2` 析因中交互项 $I = +6.52 \pm 3.89\text{ m}$，纯净批内 `RnC` 切换 `bs=64 -> 16` 仅变化 `+0.55 m`）。由于移除 `Memory-RnC` **同时移除了步内记忆写库与跨批对比两项改动**，该差值衡量的是联合改动的综合效应，并作为 `CPK-Base` / `CPK-Net` 舍弃步内写库与跨批对比、坚持“批内单视图 `RnC` + 轮内静止/轮末同步”的架构演进依据。

### 3.2 522 检查点白盒探针：原型注意力自适应聚焦与核验范围（专题 08 §5.4）

专题 08 针对来自专题 06–08 的全部 **`522` 个检查点（含 `252` 个 Full 检查点与 `270` 个消融检查点）** 执行了零重训白盒推理探针。须明确两项技术核验口径的准确含义：① 全部 `522` 个检查点上同一输入批的探针重建输出与模型直接前向的最大绝对差为 `0.00e+00`，这表明**探针在同一输入批上精确复现了模型前向计算**，不能解读为预测误差为零，也不能直接推出任意批大小下逐位相等；② 源航段重叠核验比较的是测试窗与有效支持槽之间的源航段编号（全部 `522` 个检查点重叠数恒为 **`0`**），至于原始采样时间窗隔离、数据生成期拟合分区与验证选模隔离，分别由对应的数据与实验契约/报告保障。

在 **Full 检查点分组（`Q1–Q5`, `CPK-Net Full`）** 中，原型注意力随训练抽稀展现出清晰的**相对有效支持比稳定 + 绝对带宽自适应锐化**统计规律（表 3-1）：

| 内部白盒探针指标（`Q1–Q5`, `CPK-Net Full` 分组） | `100%` 满密度区间 | `12.5%` 极稀疏区间 | 统计观测诠释 |
| :--- | :---: | :---: | :--- |
| **有效支持比** $\rho_{\mathrm{eff}} = \bigl(\sum_j w_{ij}^2\bigr)^{-1} / N_{\mathrm{tr}}$ | **`16.7% – 19.5%`** | **`18.7% – 21.7%`** | 跨 8 倍样本抽稀，核注意力保持占支持集约 1/5 的相对聚焦比例（上限 `21.68%`） |
| **绝对有效支持样本数** $N_{\mathrm{eff}}$ | `88.3 – 116.4` | **`12.1 – 16.4`** | 绝对参与加权的近邻原型数随抽稀同步收窄约 7 倍，缓解稀疏区均匀平均坍缩 |
| **归一化注意力香农熵** $H_{\mathrm{norm}}$ | `0.7435 – 0.7648` | **`0.6482 – 0.6786`** | 注意力分布随稀疏度增大而锐化，更集中于高相似度局部原型 |
| **最大单原型权重** $w_{(1)}$ | `0.0163 – 0.0211` | **`0.1077 – 0.1479`** | 主匹配原型权重抬升近 **7 倍**，强化最近邻锚定 |
| **前五原型权重和** $\sum_{k=1}^5 w_{(k)}$ | `0.0770 – 0.0991` | **`0.4367 – 0.5422`** | 极稀疏下约半数注意力质量汇聚于前 5 个近邻原型 |
| **`±100 m` 标签邻域权重和** | `0.4494 – 0.6803` | **`0.4466 – 0.5939`** | 即使锚点稀疏 8 倍，仍将约 45%–60% 注意力集中于距离标签 `±100 m` 邻域内 |

### 3.3 标签区间覆盖、三层输出有界性与逐窗越界反例

白盒探针与逐窗输出台账要求对“标签区间外距”和“模型输出三层有界性”作出严格区分：

1. **测试标签超出训练支持闭区间 $[r_{\min}, r_{\max}]$ 的几何外距**：该指标比较的是**测试样本的距离代理标签**（而非模型预测值）与训练支持集标签区间的关系。在正向训练象限 `Q1 / Q3 / Q5` 上，全部测试标签落于 $[r_{\min}, r_{\max}]$ 外部的距离恒为 **`0.00 m`**；在反向训练象限 `Q2 / Q4` 上，全体均值仅 **`0.0025 m`（`2.53 mm`）**（近区 `0.0004 m`、中区 `0.00 m`、远区 `0.0081 m`），属毫米级航迹插值端点尾差。
2. **模型输出侧的三层有界性与逐窗实证台账**：在模型输出侧必须严格区分三个代数层次：
   - **纯 Nadaraya–Watson 核读出 $\hat{r}_{\mathrm{nw}} = \sum_j w_{ij} r_j^{\mathrm{sup}}$**：作为有效支持集标签的凸组合，代数上严格有界于 $[r_{\min}, r_{\max}]$；在本地导出的全部 **`54` 个逐窗预测 CSV 文件（共 `40,300` 条预测记录，同一测试时窗跨不同检查点重复计入）** 中，纯 NW 读出越界次数严格为 **`0`**；
   - **原型分支输出 $\hat{r}_{\mathrm{proto}} = \hat{r}_{\mathrm{nw}} + \sigma_r\delta_i$**：叠加有界局部残差 $\delta_i \in (-0.60, +0.60)$ 后，其保守代数界为 $[r_{\min} - 0.60\sigma_r,\, r_{\max} + 0.60\sigma_r]$；
   - **启用 `GHLD` 后的最终输出 $\hat{r}$**：为 $\hat{r}_{\mathrm{proto}}$ 与标签分布期望读出 $\hat{r}_{\mathrm{ld}} \in [\mu_r - 2.2\sigma_r,\, \mu_r + 2.2\sigma_r]$ 的凸组合，因此**最终预测在代数上并不保证停留在 $[r_{\min}, r_{\max}]$ 内部**。

   核对本地导出的 **`54` 个逐窗预测 CSV 文件（`40,300` 条记录）** 实测台账：其中全部 **`22` 个 Full 检查点（`16,300` 条记录）** 的最终预测未出现越界（`0` 例）；但消融子集中存在 **`3` 例最终预测越界反例**，均出自 `Q1 @ 12.5%, bs=16, seed=2026, w/o SC-BRN`（该检查点支持集标签下界为 **`0.9071333408 km`**）：

   | 样本索引 | 最终预测值（km） | 低于支持集下界（m） | 测试标签超出支持集外距（m） |
   | :---: | :---: | :---: | :---: |
   | `3` | `0.9028350115` | `4.298` | `0.000` |
   | `4` | `0.9040983915` | `3.035` | `0.000` |
   | `13` | `0.9046084881` | `2.525` | `0.000` |

   可见，因标签外距指标比较的是测试标签（而非模型预测）与支持集距离区间，该字段在这三个样本上仍为 `0`。因此，不可将结果概括为“全部代表性预测窗零越界”或“彻底杜绝稀疏外推离群”，而应准确表述为：纯 NW 核严格代数凸包有界、已导出 Full 子集（`22` 检查点 / `16,300` 条记录）实测无最终越界、且有界残差与分布读出在消融配置下可能出现数米级轻度越界（对比之下，参数化分类基线 `Niu-FNN` 在 `Q5 @ 12.5%` 的远区误差高达 `436.56 m`）。
3. **残余边界误差的可控向心牵引与跨 CPA 航段泛化边界**：在纯核凸包锚定与有界残差约束下，剩余系统误差表现为随样本稀疏度平滑增大的**可控向心牵引偏置**（`bs=16`, `100% -> 12.5%`：`Q1` 远区由 `+107.63 m` 增至 `+151.14 m`、`Q4` 远区由 `+47.26 m` 增至 `+94.61 m`、`Q2` 近区由 `+109.30 m` 增至 `+131.73 m`）。这构成了该架构在同事件跨 CPA 航段泛化中的清晰适用边界：当两侧航段存在传播环境差异、且远端测试特征落于训练支持集超球面内部时，单靠有限局部残差难以完全消除向心牵引，需结合宽频段多快拍特征（如 `f64 SCM 17×1s`）改善输入信息表征。

---

## 4. 与既有文献的本质差异对照

| 对比维度 | 既有代表性文献原型 | `CPK-Base` / `CPK-Net` 原型记忆库与批内 `RnC` 的本质演进 |
| :--- | :--- | :--- |
| **基于支持集的检索与读出机制** | **Vinyals et al. (2016)**（*NeurIPS*, Sec. 2.1–2.2, Eqs. (1)–(2), pp. 3–4）情景注意力分类；**Snell et al. (2017)**（*NeurIPS*, Sec. 2.2–2.3, Eqs. (1)–(6), pp. 2–3）类质心欧氏原型分类；**Nadaraya (1964) / Watson (1964)**（未附本地 PDF）固定特征核回归 | 面向连续水声测距重构为**可训练复值编码器 + 训练分区全槽位轮末球面 EMA 原型记忆库**（$\alpha_{\mathrm{ema}}=0.30/0.50$），训练期采用“批内可微支持 + 批外有效历史非空时 75% 无放回子采样 + 存在异 ID 时的 LOO 自匹配屏蔽”，并叠加学习得到的 $\pm 0.60$ 有界局部残差与 `0.25` 纯核锚点监督 |
| **连续对比监督形式** | **Zhao et al. (2026)**（*Remote Sensing*, `MTCL-Net`, Sec. 2.3, Eqs. (5)–(6), pp. 6–7; Sec. 3.2.3, pp. 16–18）：仿真源域采用**二维矩形近邻阈值（距离 `30 m` 与深度 `25 m` 两个维度）** + Siamese margin 损失（区别于本地专题 09 的单域纯距离适应版 `80 m`）；早期软核对比依赖固定物理带宽 $\tau_r = 0.08\text{ km}$ | 借鉴 **Zha et al. (2023)**（*NeurIPS*, Sec. 3, Eqs. (1)–(3), pp. 3–4）的连续排序对比形式，仅依赖水平距离代理的序关系 $d_{ik} \ge d_{ij} - 10^{-6}$，不含物理距离核带宽超参，在 `100% -> 12.5%` 抽稀下无需重调物理核带宽 |
| **对比相似度度量与联合训练设计** | **Zha et al. (2023)**（Sec. 5, p. 6；NeurIPS 2023 正式版与本地 `arXiv:2210.01189v2` PDF 均为 `Table 6(b)/(c), p. 9` 与 `App. G.3 Table 10, p. 21`，arXiv LaTeXML HTML 版编号为 `Table 5(b)/(c)` 与 `Table 9`）：主实验默认选择负 $L_2$ 距离、双视图与“预训练冻结 + 线性探测”两阶段范式，但**原文已系统评估过**单阶段联合训练（`regularization`，AgeDB MAE `6.42`）、余弦相似度（`cosine`，MAE `6.51`）与单视图（`One-view`，Table 10 / HTML Table 9） | 实质差异不在于首次尝试单阶段、余弦相似度或单视图，而在于将单位超球面余弦 `RnC`（$\tau=0.20$）与**双支路单位球面原型核匹配（主方向 $\mathbb{S}^{63}$ + 跨频 $\mathbb{S}^{47}$）、轮末同步情景原型记忆库以及混合标签分布读出（`GHLD`）**进行一体化联合设计 |

---

## 5. 规范参考文献

1. **Snell, J., Swersky, K., & Zemel, R. (2017).** Prototypical networks for few-shot learning. *Advances in Neural Information Processing Systems (NeurIPS 2017)* (`arXiv:1703.05175v2`).（本地 PDF：[Prototypical Networks for Few-shot Learning.pdf](../papers_reference/architecture_papers/Prototypical%20Networks%20for%20Few-shot%20Learning.pdf)；主要参照 Section 2.2, Eqs. (1)–(2), p. 2; Section 2.3, Eqs. (3)–(6), p. 3; Section 2.4, Eqs. (7)–(8), p. 4）。
2. **Vinyals, O., Blundell, C., Lillicrap, T., Kavukcuoglu, K., & Wierstra, D. (2016).** Matching networks for one shot learning. *Advances in Neural Information Processing Systems (NeurIPS 2016)* (`arXiv:1606.04080v2`).（本地 PDF：[Matching Networks for One Shot Learning.pdf](../papers_reference/architecture_papers/Matching%20Networks%20for%20One%20Shot%20Learning.pdf)；主要参照 Section 2.1, Eq. (1), p. 3; Section 2.1.1–2.2, Eq. (2), pp. 3–4; Section 5, p. 8）。
3. **Zha, K., Cao, P., Son, J., Yang, Y., & Katabi, D. (2023).** Rank-N-Contrast: Learning continuous representations for regression. *Advances in Neural Information Processing Systems (NeurIPS 2023)* (`arXiv:2210.01189v2`).（本地 PDF：[Rank-N-Contrast Learning Continuous Representations for Regression.pdf](../papers_reference/architecture_papers/Rank-N-Contrast%20Learning%20Continuous%20Representations%20for%20Regression.pdf)；主要参照 Section 3, Eqs. (1)–(3), pp. 3–4; Section 4, Definition 1 & Theorems 1–3, pp. 4–5; Section 5.2–5.3 & Table 6(b)/(c), pp. 8–9; Appendix A–B, pp. 14–17; Appendix G.3 Table 10, p. 21［上述表号在 NeurIPS 2023 正式版与本地 `arXiv:2210.01189v2` PDF 中一致；arXiv LaTeXML HTML 版中对应编号为 Table 5(b)/(c) 与 Table 9］）。
4. **Zhao, J., Qin, Z., Ma, B., Lan, W., Liu, B., & Pang, S. (2026).** MTCL-Net: A multi-task contrastive learning network for underwater acoustic source ranging. *Remote Sensing*, 18(9), 1343. DOI: `10.3390/rs18091343`.（本地 PDF：[MTCL-Net A multi-task contrastive learning network for underwater acoustic source ranging.pdf](../papers_reference/architecture_papers/MTCL-Net%20A%20multi-task%20contrastive%20learning%20network%20for%20underwater%20acoustic%20source%20ranging.pdf)；主要参照 Section 2.1–2.4, Eqs. (5)–(9), pp. 3–8; Section 3.2.2, p. 13; Section 3.2.3, pp. 16–18［仿真源域矩形近邻包含距离 `30 m` 与深度 `25 m` 两维］）。
5. **Nadaraya, E. A. (1964).** On estimating regression. *Theory of Probability and Its Applications*, 9(1), 141–142.（**未附本地 PDF**）。
6. **Watson, G. S. (1964).** Smooth regression analysis. *Sankhyā: The Indian Journal of Statistics, Series A*, 26(4), 359–372.（**未附本地 PDF**）。

实现源码、变量名与审计账本映射见 [工程实现与审计溯源总表](traceability.md)。
