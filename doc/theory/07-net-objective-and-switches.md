# 07. `CPK-Net` 整体：训练目标、开关联动与共用描述符

> **定位**：本文汇总跨机制的内容，包括完整训练目标（§2.1）、训练与评估协议（§2.2）、开关组合与退化关系（§2.3–§2.4）、默认训练配置（§2.5），以及三项扩展机制共用的相干描述符（§2.6）。单项机制见 `03`–`06`。

> **论文写作速查卡（期刊 / 学位论文双通用）**
> - **中英规范术语**：千米空间联合训练目标（*kilometer-scale joint training objective*）；无尺度连续排序对比损失（*scale-free continuous Rank-N-Contrast loss*, `RnC`）；双态零泄漏协议（*dual-mode zero-leakage protocol*）；评估期单样本置换不变性（*evaluation-time single-sample permutation invariance*）；四开关独立组合与退化代数（*four-switch toggle and degeneracy algebra*）。
> - **一句话核心机制**：在基于拖船轨迹的水平距离代理（km，光滑 $\ell_1$ 阈值 $\beta_{\mathrm{hub}} = 0.5\text{ km}$）空间中，将主混合预测、原型核锚点、跨频条纹核锚点、双支路批内连续排序对比（`RnC`）及由 $\rho_{\mathrm{sup}}$ 调制的标签分布 KL/期望监督组合成 7 项完整目标函数，配合“训练态自匹配屏蔽与批外子采样 + 轮末 EMA 同步、评估态只读单样本无状态推理”双态协议；四项增量机制支持独立布尔开关 $\boldsymbol{\zeta} = (\mathbf{1}_{\mathrm{URK}}, \mathbf{1}_{\mathrm{CIPK}}, \mathbf{1}_{\mathrm{GHLD}}, \mathbf{1}_{\mathrm{SC\text{-}BRN}}) \in \{0,1\}^4$（但存在结构与训练交互），全置零时在架构、参数量、前向算子、3 项损失与支持集刷新上代数退化为基准锚点 `CPK-Base`，并在同种子合成 `RBD` 小批单测中通过数值容差校验（绝对容差 $10^{-6}$、含默认相对容差 $10^{-5}$）。
> - **关键参数与验证数值速查**：
>   - 7 项联合损失权重：`1.0`（主预测）/ `0.25`（融合原型核 NW 锚点）/ `0.15`（主干批内 `RnC`，$\tau = 0.20$）/ `0.04`（独立跨频条纹核 NW 锚点）/ `0.05`（条纹批内 `RnC`，$\tau = 0.20$）/ $0.12\,\rho_{\mathrm{sup}}$（单高斯软标签 KL 散度）/ $0.10\,\rho_{\mathrm{sup}}$（`GHLD` 期望误差）。
>   - 全 16 组合闭式参数恒等式：$N_{\mathrm{param}} = N_{\mathrm{base}} + 70\,\mathbf{1}_{\mathrm{URK}} + 35{,}558\,\mathbf{1}_{\mathrm{CIPK}} + 8{,}454\,\mathbf{1}_{\mathrm{GHLD}} + 3{,}168\,\mathbf{1}_{\mathrm{CIPK}}\mathbf{1}_{\mathrm{GHLD}}$，其中 `SCM` $N_{\mathrm{base}} = 120{,}834$、`RBD` $N_{\mathrm{base}} = 120{,}594$，全部 16 种组合恒满足 **`SCM - RBD = 240`**；完整 `CPK-Net` 为 **`168,084`（`SCM`）/ `167,844`（`RBD`）**，比内部强参数化对照（双流 Conformer + LD，`174,627` / `174,387`）少 `6,543`（`-3.75%`）。
>   - 退化校验与零泄漏核验：`(0,0,0,0)` 与 `CPK-Base` 在同种子合成 `RBD` 小批（`4` 训练 / `3` 查询样本）的前向预测、损失、轮末状态与评估输出上通过绝对容差 $10^{-6}$（含默认相对容差 $10^{-5}$）校验，双路参数差另由独立断言核验。校验范围见 §3。
> - **审稿边界红线**：
>   1. **完整目标接管约束**：模型自定义完整训练目标后，外部训练循环不得再额外叠加常规回归损失，确保千米尺度与七项权重配比唯一；
>   2. **训练/验证目标与选模透明性**：验证态（评估态）下批内 `RnC` 项（编号 ③ 与 ⑤）自动置零以消除批大小与批内样本排布对验证损失的依赖；训练流程**完成配置的全部训练轮数，按验证集 RMSE 保存最优检查点**（不启用早停提前终止），且最稀疏档（`61–81` 训练窗）选模仍使用 `140` 或 `160` 个验证窗；
>   3. **适用域与样本重复口径声明**：专题 03–09 全项目累计 `2,120` 个去重运行槽位（其中专题 06–09 新增 `876` 槽；专题 06–08 阶段 `522` 个 `CPK` 族检查点完成白盒探针审计，含 `252` 个 Full 与 `270` 个消融变体）均在 SwellEx-96 `S5` 单海试事件固定划分与跨 CPA 航段泛化协议下开展；各象限、密度与种子构成**运行槽位**而非独立海试重复，`mean ± SD` 反映单事件固定划分上的种子变化，结论严格限定于同海试事件跨 CPA 航段泛化，不外推为跨事件/跨海区零样本泛化证明。

```mermaid
flowchart TD
    Sw["四独立布尔开关向量 (1_URK, 1_CIPK, 1_GHLD, 1_SC-BRN) in {0,1}^4 (含结构与训练交互)"] --> Mode{"运行模式"}
    Mode -- "训练态 (Training)" --> Tr1["1. 仅用训练子集拟合 (mu_r, sigma_r) 与 rho_sup; 查询侧施加保相特征幅值增广"]
    Tr1 --> Tr2["2. 若 1_URK=1 则在训练态无梯度+统计隔离下提取无增广原型; 批外有效历史非空时按 max(1, round(0.75 K)) 子采样 + 异标识存在时施加自匹配屏蔽"]
    Tr2 --> Tr3["3. 千米空间计算 7 项联合损失 (B>=3 激活双路 RnC); 校验标签一致后轮末同步 (首次有效槽直接初始化, 后续 EMA 0.50 或 0.30)"]
    Mode -- "评估态 (Evaluation)" --> Ev1["1. 关闭增广; SC-BRN 与径向/对比度缓冲只读; 若 1_CIPK=1 激活幂律对比度校准"]
    Ev1 --> Ev2["2. 全量已同步有效支持记忆库只读查询 (无子采样、无自匹配屏蔽); 单样本置换不变性输出 r_hat"]
    Sw -- "全关 (0, 0, 0, 0)" --> Deg["代数退化为 CPK-Base (120,834 SCM / 120,594 RBD, 3 项核心损失, EMA=0.30; 同种子合成 RBD 单测通过绝对容差 1e-6 与默认相对容差 1e-5 校验)"]
```

---

## 1. 设计动机与水声物理/统计直觉

多机制融合神经网络最易陷入两类工程与科学陷阱：一是**多分支目标失衡与量纲混杂**——若各辅助分支在各自无量纲空间内独立加权，或由强参数化分支“架空”原型核核心分支（例如残差头或 `GHLD` 分布头接管全部拟合能力，导致原型核余弦相似度退化为均匀噪声），架构的可解释性与小样本稳健性便会瓦解；二是**隐式状态泄漏与不可验证的增量归因**——引入支持集记忆库、滑动对比度统计、径向基准与批重归一化后，一旦训练态与评估态的边界稍有松动，或新增模块无法干净退化回原始基座，消融实验便难以区分真实机理增益与实现副作用。

针对上述问题，`CPK-Net` 在系统层面确立了三项顶层数学契约：
1. **统一千米空间监督与分层锚定**：将全部距离回归误差还原至基于拖船轨迹的水平距离代理（km）空间并采用统一阈值 $\beta_{\mathrm{hub}} = 0.5\text{ km}$ 的光滑 $\ell_1$（SmoothL1）准则，使近中场（误差 $< 500\text{ m}$）拥有平滑二阶曲率、大误差离群窗保持线性有界梯度；同时通过原型核 Nadaraya–Watson 锚点监督、独立跨频条纹核锚点监督及双支路无尺度排序对比（`RnC`），逐层约束方向流形 $\mathbb{S}^{63}$ 与条纹流形 $\mathbb{S}^{47}$ 的几何判别力；
2. **双态零泄漏协议**：严格区分训练态与评估态的数学算子，以“批内累积、轮末一次性同步、评估态绝对只读”的契约杜绝验证窗、测试窗或跨航段信息污染记忆库；
3. **构造性四开关退化代数**：将四项增量机制设计为可独立切换的布尔开关（虽在结构参数与训练动力学上存在交互，如 `CIPK × GHLD` 参数交叉项与共享首阶段编码器），使 `(0, 0, 0, 0)` 在参数维度、前向算子、目标函数与记忆刷新上**代数退化为 `CPK-Base`**，从而为全部 16 种构型与 Leave-One-Out 消融提供明确参照原点。

---

## 2. 数学形式化与理论性质分析

### 2.1 千米空间 7 项联合训练目标

设训练集样本的基于拖船轨迹的水平距离代理（单位：km）均值与标准差为 $(\mu_r, \sigma_r)$（严格仅在当前抽稀后的训练子集上拟合），任何标准化预测值 $\hat{\tilde{r}}_{\bullet}$ 均通过仿射反变换 $\hat{r}_{\bullet} = \sigma_r \hat{\tilde{r}}_{\bullet} + \mu_r$ 映射回千米距离空间。定义阈值为 $\beta_{\mathrm{hub}} = 0.5\text{ km}$ 的光滑 $\ell_1$ 损失：

$$
\operatorname{SmoothL1}_{0.5}(\hat{r}, r) = \begin{cases}
\dfrac{(\hat{r} - r)^2}{2 \times 0.5} = (\hat{r} - r)^2, & |\hat{r} - r| < 0.5\text{ km}, \\[6pt]
|\hat{r} - r| - 0.25, & |\hat{r} - r| \ge 0.5\text{ km}.
\end{cases}
$$

对于任意单位球面嵌入集合 $\mathbf{U} = \{\mathbf{u}_i\}_{i=1}^{B} \subset \mathbb{S}^{d-1}$（取主干方向嵌入 $\mathbf{z}_i \in \mathbb{S}^{63}$ 或跨频条纹嵌入 $\mathbf{s}_i \in \mathbb{S}^{47}$）与对应水平距离代理标签 $\{r_i\}_{i=1}^{B}$，定义温度 $\tau = 0.20$ 的批内无尺度连续排序对比损失（`RnC`，Zha et al., 2023）：

$$
\mathcal{L}_{\mathrm{RnC}}(\mathbf{U}, \mathbf{r}; \tau) = \frac{1}{B(B - 1)}\sum_{i=1}^{B}\sum_{\substack{j=1 \\ j \neq i}}^{B}\left[\ln\!\left(\sum_{\substack{k=1,\, k \neq i \\ |r_i - r_k| \ge |r_i - r_j| - \varepsilon_{\mathrm{tie}}}}^{B} \exp\!\left(\frac{\langle \mathbf{u}_i, \mathbf{u}_k \rangle}{\tau}\right)\right) - \frac{\langle \mathbf{u}_i, \mathbf{u}_j \rangle}{\tau}\right]
$$

其中 $\varepsilon_{\mathrm{tie}} = 10^{-6}\text{ km}$ 用于处理等距平局样本；当批大小 $B < 3$ 或处于评估态时，该项严格置零。

由此，`CPK-Net` 的完整 7 项千米空间联合训练目标 $\mathcal{L}_{\mathrm{total}}$ 形式化为：

$$
\begin{aligned}
\mathcal{L}_{\mathrm{total}} &= \underbrace{\operatorname{SmoothL1}_{0.5}(\hat{r}, r)}_{\text{(1) 主融合预测误差}} + \underbrace{0.25\,\operatorname{SmoothL1}_{0.5}(\hat{r}_{\mathrm{nw}}, r)}_{\text{(2) 融合原型核 NW 锚点监督}} + \underbrace{\mathbf{1}_{\mathrm{tr} \land B \ge 3}\cdot 0.15\,\mathcal{L}_{\mathrm{RnC}}(\mathbf{Z}, \mathbf{r}; \tau = 0.20)}_{\text{(3) 主干方向流形连续排序对比}} \\
&\quad + \mathbf{1}_{\mathrm{CIPK}}\!\left(\underbrace{0.04\,\operatorname{SmoothL1}_{0.5}(\hat{r}_{\mathrm{cf,nw}}, r)}_{\text{(4) 独立跨频条纹核 NW 锚点监督}} + \underbrace{\mathbf{1}_{\mathrm{tr} \land B \ge 3}\cdot 0.05\,\mathcal{L}_{\mathrm{RnC}}(\mathbf{S}, \mathbf{r}; \tau = 0.20)}_{\text{(5) 跨频条纹流形连续排序对比}}\right) \\
&\quad + \mathbf{1}_{\mathrm{GHLD}}\,\rho_{\mathrm{sup}}(N_{\mathrm{tr}})\!\left(\underbrace{0.12\,\mathcal{L}_{\mathrm{ld,kl}}(\boldsymbol{\eta}_{\mathrm{ld}}, \tilde{r})}_{\text{(6) 单高斯软标签 KL 散度}} + \underbrace{0.10\,\operatorname{SmoothL1}_{0.5}(\hat{r}_{\mathrm{ld}}, r)}_{\text{(7) 分布连续期望距离监督}}\right)
\end{aligned}
$$

其中 $\mathbf{1}_{\mathrm{tr} \land B \ge 3}$ 为“训练态且 $B \ge 3$”的布尔指示符，$\mathbf{1}_{\mathrm{CIPK}}, \mathbf{1}_{\mathrm{GHLD}} \in \{0, 1\}$ 为对应机制开关。表 2-1 逐项汇总全部 7 个损失分量的权重常量、激活条件、职责与训练态/评估态差异：

| 编号 | 损失项 | 权重常量 | 激活条件 | 训练态 vs 评估态行为 | 几何与优化职责 |
| :---: | :--- | :---: | :--- | :--- | :--- |
| **①** | $\mathcal{L}_{\mathrm{main}}$ | `1.00` | 始终激活 | 训练态与评估态均计算 | 驱动最终输出 $\hat{r}$ 拟合水平距离代理标签 $r$，协同更新主干、核逆温度、残差头与门控层 |
| **②** | $\mathcal{L}_{\mathrm{nw}}$ | `0.25` | 始终激活 | 训练态与评估态均计算 | 直接监督核加权插值 $\hat{r}_{\mathrm{nw}}$，意在避免残差头或 `GHLD` 取代原型匹配，实际作用待[架构消融](../experiments/ablation/architecture/README.md)检验 |
| **③** | $\mathcal{L}_{\mathrm{RnC}}(\mathbf{Z})$ | `0.15` | 训练态且 $B \ge 3$ | **评估态自动跳过** | 无需设定物理核带宽的批内排序监督，鼓励 $\mathbb{S}^{63}$ 上标签距离较近的样本获得较高相似度 |
| **④** | $\mathcal{L}_{\mathrm{cf,nw}}$ | `0.04` | $\mathbf{1}_{\mathrm{CIPK}} = 1$ | 训练态与评估态均计算 | 独立监督纯跨频条纹核预测 $\hat{r}_{\mathrm{cf,nw}}$，迫使 $\mathbf{s} \in \mathbb{S}^{47}$ 自身具备独立测距判别力 |
| **⑤** | $\mathcal{L}_{\mathrm{RnC}}(\mathbf{S})$ | `0.05` | $\mathbf{1}_{\mathrm{CIPK}} = 1$、训练态且 $B \ge 3$ | **评估态自动跳过** | 约束跨频条纹嵌入 $\mathbf{s} \in \mathbb{S}^{47}$ 的距离序平滑性，抑制跨频分支发生模式折叠 |
| **⑥** | $\mathcal{L}_{\mathrm{ld,kl}}$ | $0.12\,\rho_{\mathrm{sup}}$ | $\mathbf{1}_{\mathrm{GHLD}} = 1$ | 训练态与评估态均按 $\rho_{\mathrm{sup}}$ 加权（$N_{\mathrm{tr}} \le 85$ 时权重归零，但前向分布头含训练 `Dropout` 与 KL 求值仍执行后再乘 `0`） | 用 $K=64$ 单高斯软标签（$\sigma_{\mathrm{LD}} = 0.12$）塑形概率分布，在满样本大批量联合训练中提供辅助表征监督 |
| **⑦** | $\mathcal{L}_{\mathrm{ld,l1}}$ | $0.10\,\rho_{\mathrm{sup}}$ | $\mathbf{1}_{\mathrm{GHLD}} = 1$ | 训练态与评估态均按 $\rho_{\mathrm{sup}}$ 加权（$N_{\mathrm{tr}} \le 85$ 时归零） | 直接对齐连续期望 $\hat{r}_{\mathrm{ld}}$ 与水平距离代理标签 $r$，抑制纯 KL 对远端离群次峰的尾部偏差 |

### 2.2 训练态与评估态双态零泄漏数学契约

为从机制层面确保跨 CPA 验证与测试的严格隔离，表 2-2 精确对比 `CPK-Net` 在训练态与评估态的八项核心算子契约：

| 算子 / 状态维度 | 训练态（Training Mode） | 评估态（Evaluation Mode） | 零泄漏与数学一致性保障 |
| :--- | :--- | :--- | :--- |
| **输入归一化与特征契约** | 直接消费禁用加载器逐样本实/虚独立标量标准化的原始复张量（`SCM` $P=231$ / `RBD` $M=21$） | 严格一致 | 保持归一化互谱、相对幅值与学习后的特征幅值尺度以及跨阵元相位结构 |
| **保相特征幅值增广** | 对训练前向施加无标签保相频带倾斜 + 对数包络混合（增益限幅 $[0.35, 2.85]$） | **完全关闭**（恒等映射） | 保持各非零复特征元素的相位不变 |
| **支持集记忆库构造与掩码** | 仅用当前抽稀训练子集样本标识初始化；批外历史有效槽非空时按 $\max\bigl(1, \operatorname{round}(0.75 K)\bigr)$ 无放回随机子采样并与批内实时嵌入拼接（空集不采样）；**仅当至少存在一个异标识候选槽位时**施加同标识自匹配 $-\infty$ 屏蔽（单标识退化时保留回退） | 全量**已同步有效**训练原型只读查询；无随机子采样、无自匹配屏蔽 | 强制训练查询学习非平凡跨样本核插值，规避训练自匹配捷径与测试窗跨段入库 |
| **支持集原型刷新协议** | 强制逐样本校核批内标签与登记表一致（相对容差 $10^{-4}$、绝对容差 $10^{-5}$）；批内仅累加无梯度原型（`URK` 开启时为无增广干净嵌入），**每轮末尾一次性同步**：**首个有效观测槽直接初始化而不做 EMA 混合**（方向/跨频槽重新 $\ell_2$ 归一化，径向槽写入标量均值），后续轮次执行 EMA（历史保留权重 $\alpha_{\mathrm{ema}} = 0.50$［`URK` 开启］或 $0.30$［`URK` 关闭］）并重新 $\ell_2$ 归一化 | **绝对只读**，严禁写入任何支持原型或待刷新累加器 | 批内优化步间支持字典静止稳定，且验证/测试样本永不污染支持记忆库 |
| **批重归一化与干净前向统计隔离** | $B \ge 2$ 时启用 200 步线性预热截断重归一化（$B < 2$ 时使用滑动统计并立即返回、不更新统计与步数）；若 `URK` 开启，干净支持前向在**保持训练态且无梯度上下文**中执行：`SC-BRN` 置位统计冻结标志，标准批归一化暂态更新后按快照恢复（此时若启用 `CIPK`，其训练态 `Dropout` 仍处于激活状态） | 严格采用全局滑动统计 $(\mu_{\mathrm{run}}, \sigma_{\mathrm{run}}^2)$，无批间耦合 | 保证评估期满足**单样本置换不变性**：任意测试样本的预测结果仅取决于自身输入与冻结模型状态，与测试批大小及排布次序严格无关 |
| **幂律对比度校准（`CIPK`）** | 仅在增广查询通路上以动量 $0.05$ 跟踪批内样本通道变异系数 $v_{\mathrm{cur},i}$ 的均值至滑动基准 $v_{\mathrm{run}}$，保持 $\tilde{\mathbf{h}}_i = \mathbf{h}_i$ | 冻结 $v_{\mathrm{run}}$，由 $v_{\mathrm{cur},i}$ 与相干阻尼 $\eta_i$ 确定校准指数 $g_{\mathrm{cal},i}$ 并施加非线性幂律对比度调节 $\tilde{\mathbf{h}}_i = \mu_{h,i}\bigl((\mathbf{h}_i + 10^{-6})/(\mu_{h,i} + 10^{-6})\bigr)^{g_{\mathrm{cal},i}}$ | 调节相对对比度，单样本逐窗无跨窗耦合 |
| **径向特征幅值基准（`URK`）** | 仅在无增广干净通路上以动量 $0.05$ 更新 $(\mu_u, \sigma_u)$ | 只读使用冻结 $(\mu_u, \sigma_u)$ 计算 $e_i \in [-4, 4]$ | 避免同一步频带增广 $[0.35, 2.85]$ 能量波动直接写入径向基准 |
| **批内排序对比损失（`RnC`）** | $B \ge 3$ 时在主干（`0.15`）与条纹（`0.05`）流形激活 | **完全跳过** | 验证与测试评估完全独立于批次切分方式 |

### 2.3 四开关独立组合、结构交互与 `CPK-Base` 退化代数

记四项扩展机制的独立布尔开关向量为：

$$
\boldsymbol{\zeta} = (\mathbf{1}_{\mathrm{URK}},\, \mathbf{1}_{\mathrm{CIPK}},\, \mathbf{1}_{\mathrm{GHLD}},\, \mathbf{1}_{\mathrm{SC\text{-}BRN}}) \in \{0, 1\}^4
$$

**开关独立切换与结构/训练耦合的区分**：四项机制允许在 $\{0,1\}^4$ 空间中任意独立启用或关闭（全部 16 种组合合法且可执行）；但这并**不**意味着四者在结构或优化上彼此正交解耦——相反，它们存在显式的结构与训练交互：例如下文参数恒等式显式包含 `CIPK × GHLD` 交叉项 `+3,168`（`CIPK` 拼接至 `GHLD` 输入），`CIPK` 与主干方向分支共享首阶段复残差编码器，而 `SC-BRN` 与 `GHLD` 在稀疏过渡区亦通过共享特征统计相互影响。

**定理 2.2（四开关全 16 组合闭式参数恒等式与双路精确对称性）**。在默认基础复通道宽度 $C = 16$ 下，全部 $2^4 = 16$ 种合法构型的可训练参数总数满足双线性闭式多项式：

$$
N_{\mathrm{param}}(\boldsymbol{\zeta}) = N_{\mathrm{base}} + 70\,\mathbf{1}_{\mathrm{URK}} + 35{,}558\,\mathbf{1}_{\mathrm{CIPK}} + 8{,}454\,\mathbf{1}_{\mathrm{GHLD}} + 3{,}168\,\mathbf{1}_{\mathrm{CIPK}}\mathbf{1}_{\mathrm{GHLD}} + 0 \cdot \mathbf{1}_{\mathrm{SC\text{-}BRN}}
$$

其中基座参数量 $N_{\mathrm{base}}^{\mathrm{SCM}} = 120{,}834$、$N_{\mathrm{base}}^{\mathrm{RBD}} = 120{,}594$。且对全部 16 种布尔组合 $\boldsymbol{\zeta} \in \{0, 1\}^4$，跨载体参数差恒为不变量：

$$
N_{\mathrm{param}}^{\mathrm{SCM}}(\boldsymbol{\zeta}) - N_{\mathrm{param}}^{\mathrm{RBD}}(\boldsymbol{\zeta}) \equiv 240
$$

**推导**：
- **双路恒差 `240` 的唯一来源**：`SCM` 深度流前端输出 `5` 个复通道（阵元偏移 $\{0, 1, 2, 4, 8\}$），`RBD` 深度流输出 `4` 个复通道（原始波场加偏移 $\{1, 2, 4\}$），两者之差仅作用于深度流第 1 阶段复残差块的 3 个无偏置复卷积核（输出 `8` 复通道，核面积之和 $3\times 3 + 1\times 5 + 1\times 1 = 15$，每复权含实/虚 `2` 实参）：$(5 - 4) \times 8 \times 15 \times 2 = 240$。此后全部深层主干、四项扩展机制、支持集记忆库与联合损失在 `SCM` 与 `RBD` 上 **100% 结构对称**；
- **交叉项 `+3,168` 的精确来源**：当且仅当 $\mathbf{1}_{\mathrm{CIPK}} = \mathbf{1}_{\mathrm{GHLD}} = 1$ 时，`GHLD` 支路输入由 $\tilde{\mathbf{h}} \in \mathbb{R}^{64}$ 拼接跨频条纹嵌入 $\mathbf{s} \in \mathbb{R}^{48}$ 扩维至 $112$ 维，使输入层归一化增加 $2 \times 48 = 96$ 参数、首层线性投影增加 $48 \times 64 = 3{,}072$ 参数，合计 $+3{,}168$。$\blacksquare$

**定理 2.3（`CPK-Base` 代数退化与数值单测校验范围）**。当 $\boldsymbol{\zeta} = (0, 0, 0, 0)$ 时，`CPK-Net` 在以下五个结构层面代数退化为基准锚点 `CPK-Base`：
1. **归一化算子退化**：$\mathbf{1}_{\mathrm{SC\text{-}BRN}} = 0$ 使双流 24 个复归一化节点退回标准实虚解耦复批归一化（参数变化 `0`）；
2. **表征与核函数退化**：$\mathbf{1}_{\mathrm{CIPK}} = 0$ 使评估期对比度校准退化为恒等映射 $\tilde{\mathbf{h}} \equiv \mathbf{h}$，移除全部条纹模块与乘积核项；$\mathbf{1}_{\mathrm{URK}} = 0$ 移除无增广第二路前向与径向核惩罚，残差头输入退回 128 维 $[\mathbf{h}, \mathbf{z} - \mathbf{z}_{\mathrm{ctx}}]$，融合核对数几率退化为纯余弦核 $\ell_{ij} = \gamma_{\mathrm{dir}}\langle \mathbf{z}_i, \mathbf{z}_j^{\mathrm{sup}} \rangle$；
3. **读出算子退化**：$\mathbf{1}_{\mathrm{GHLD}} = 0$ 移除分布头与置信度门控，最终标准化输出退化为 $\hat{\tilde{r}} \equiv \hat{\tilde{r}}_{\mathrm{proto}} = \hat{\tilde{r}}_{\mathrm{nw}} + 0.60\tanh(\cdot)$；
4. **联合损失退化**：式 $\mathcal{L}_{\mathrm{total}}$ 的后四项系数均精确为零，严格退化为 3 项核心目标 $\mathcal{L}_{\mathrm{base}} = \operatorname{SmoothL1}_{0.5}(\hat{r}, r) + 0.25\,\operatorname{SmoothL1}_{0.5}(\hat{r}_{\mathrm{nw}}, r) + \mathbf{1}_{\mathrm{tr}\land B \ge 3}\cdot 0.15\,\mathcal{L}_{\mathrm{RnC}}(\mathbf{Z}, \mathbf{r}; 0.20)$；
5. **支持集刷新退化与单测验证边界**：轮末 EMA 历史保留权重从 `0.50` 自动回落至 `0.30`，仅以查询流嵌入刷新方向支持集。在工程数值单测中，该退化等价性在**同权重、同随机种子的小型合成 `RBD` 批次（`4` 个训练样本 / `3` 个查询样本）**上，对前向预测、联合损失、轮末同步状态与评估输出执行了**绝对容差 $10^{-6}$（并含默认相对容差 $10^{-5}$）的数值近似校验**并全部通过，而双路（`SCM` / `RBD`）参数差恒等性由独立参数断言核验。因此，该单测支持“所测合成构造通过数值容差校验”，而不应表述为已在任意输入或双路上直接测得严格 $< 10^{-6}$ 的全局最大绝对误差上界。

表 2-3 汇总核心构型与全部 LOO 消融变体的精确参数对照：

| 开关构型 $(\mathbf{1}_{\mathrm{URK}}, \mathbf{1}_{\mathrm{CIPK}}, \mathbf{1}_{\mathrm{GHLD}}, \mathbf{1}_{\mathrm{SC\text{-}BRN}})$ | 学术架构身份 | `SCM` 参数量（$P=231$） | `RBD` 参数量（$M=21$） | 相对 `CPK-Base` 增量 | 相对内部强参数化对照（双流 Conformer + LD，`174,627`） |
| :---: | :--- | ---: | ---: | ---: | :---: |
| `(1, 1, 1, 1)` | **`CPK-Net`（完整架构）** | **`168,084`** | **`167,844`** | `+47,250`（`+39.10%`） | **`-6,543`（`-3.75%`）** |
| `(1, 1, 1, 0)` | `CPK-Net (w/o SC-BRN)` | `168,084` | `167,844` | `+47,250` | `-6,543`（`-3.75%`） |
| `(0, 1, 1, 1)` | `CPK-Net (w/o URK)` | `168,014` | `167,774` | `+47,180` | `-6,613`（`-3.79%`） |
| `(1, 1, 0, 1)` | `CPK-Net (w/o GHLD)` | `156,462` | `156,222` | `+35,628` | `-18,165`（`-10.40%`） |
| `(1, 0, 1, 1)` | `CPK-Net (w/o CIPK)` | `129,358` | `129,118` | `+8,524` | `-45,269`（`-25.92%`） |
| `(0, 0, 0, 0)` | **`CPK-Base`（严格退化基座）** | **`120,834`** | **`120,594`** | **`0`（退化原点）** | `-53,793`（`-30.80%`） |

---

### 2.4 开关与损失的联动

四项开关各自改变多个环节，留一法得到的是整项机制的联合影响。

| 机制 | 结构变化 | 同时改变的训练环节 |
| --- | --- | --- |
| `URK` | 增加径向幅值匹配和残差输入 | 原型改由无增广前向更新，EMA 旧值权重由 `0.30` 改为 `0.50` |
| `CIPK` | 引入早期跨频特征和乘积核，评估时校准池化特征 | 增加核回归与 `RnC` 两项辅助损失，权重 `0.04` 和 `0.05`；启用 `GHLD` 时，跨频特征也送入其读出头 |
| `GHLD` | 增加标签分布读出和置信度门控 | 增加 KL 与 SmoothL1 两项损失，权重 `0.12` 和 `0.10`，再乘 $\rho_{\mathrm{sup}}$ |
| `SC-BRN` | 批归一化替换为批重归一化 | 前 200 步线性预热 |

基座内部也有一处联动。关闭局部残差后，核估计成为最终输出，单独的核回归损失随之取消，核估计改由主损失以权重 `1` 监督。用固定权重读取核估计，与关闭残差后重新训练，检验的是不同问题。

### 2.5 默认训练配置

神经网络 CLI 的默认值为 AdamW、学习率 $3\times10^{-4}$、权重衰减 $10^{-4}$、100 轮、批量 16、梯度范数上限 5.0。每轮先更新参数，再同步原型，最后验证，按验证 RMSE 保存最佳检查点。

批量大小同时影响批归一化、批内支持集、包络混合和 `RnC`，历史结果的方向也随批量改变。比较变体时必须固定批量。正式实验采用的取值以任务书为准。

### 2.6 三维无参声场相干与能量描述符 $\mathbf{c}_{\mathrm{ind}}$（三项扩展机制共用）

$\mathbf{c}_{\mathrm{ind}}$ 由[双流前端](01-base-architecture.md)的输出计算，供 `URK`、`CIPK` 和 `GHLD` 共用。`CPK-Base` 的预测和损失都不使用它。它是无参观测描述符，不是物理不变量，未经跨海区或跨季节验证。关闭其中任一机制时，描述符仍供其余机制使用，因此不属于任何单项机制的消融对象。

从滞后流 $\mathbf{X}_{\mathrm{lag}}$（训练查询通路取经保相频谱包络增广后的张量，评估及无增广原型通路取原始张量）中提取第 `0` 复通道——即未压缩的线性空间滞后互谱 $L_{b,l,f} = L^{(r)}_{b,l,f} + \mathrm{j}\,L^{(i)}_{b,l,f}$——在严格阻断梯度回传的条件下，计算三维无参观测描述符 $\mathbf{c}_{\mathrm{ind},b} = [c_{\mathrm{eng},b},\, c_{\mathrm{spat},b},\, c_{\mathrm{freq},b}]^\top \in \mathbb{R}^3$：

1. **有界宽带对数总功率 $c_{\mathrm{eng},b} \in (-1, 1)$**：
   $$\bar{P}_b = \frac{1}{M F}\sum_{l=0}^{M-1}\sum_{f=0}^{F-1} \bigl|L_{b,l,f}\bigr|^2, \qquad c_{\mathrm{eng},b} = \tanh\!\Bigl(0.25\,\ln\bigl(\bar{P}_b + 10^{-6}\bigr)\Bigr).$$
   采用 $\tanh(0.25\ln(\cdot))$ 将跨越数个数量级的对数能量平稳压至 $(-1,1)$，既捕捉归一化滞后互谱的相对幅值与谱包络起伏，又避免极端功率离群点引发下游 Sigmoid 门控饱和。

2. **跨阵元空间滞后相对相干度 $c_{\mathrm{spat},b} \in [0, 1]$**：
   当 $M > 1$ 时，定义平滑滞后幅值 $A_{b,l,f} = \sqrt{|L_{b,l,f}|^2 + 10^{-12}}$，度量全部非零索引滞后相对零滞后自功率均值的平均幅值比：
   $$c_{\mathrm{spat},b} = \frac{1}{(M-1)F}\sum_{l=1}^{M-1}\sum_{f=0}^{F-1}\operatorname{clip}\!\left(\frac{A_{b,l,f}}{A_{b,0,f} + 10^{-8}},\; 0,\; 1\right).$$
   当 $M \le 1$ 时置 $0$。在空间不相关环境白噪声近似下，噪声贡献集中于零滞后 $l=0$ 自功率项，而相干波场在 $l \ge 1$ 仍保留较高非零滞后幅值，因此 $c_{\mathrm{spat}}$ 刻画阵列接收场经定义的非零滞后与零滞后幅值比。

3. **相邻频点共轭相位相干度 $c_{\mathrm{freq},b} \in [0, 1]$**：
   当 $F > 1$ 时，沿不含零滞后的非对角滞后子集 $\mathcal{L} = \{1,\dots,M-1\}$（若 $M=1$ 则取 $\mathcal{L}=\{0\}$）计算相邻频点空间滞后矢量的归一化 Hermitian 内积模长均值：
   $$P_{b,f} = \sum_{l \in \mathcal{L}} |L_{b,l,f}|^2, \qquad \mathrm{coh}_{b,f} = \sum_{l \in \mathcal{L}} L_{b,l,f}\,L_{b,l,f-1}^*,$$
   $$c_{\mathrm{freq},b} = \frac{1}{F-1}\sum_{f=1}^{F-1}\operatorname{clip}\!\left(\frac{\sqrt{|\mathrm{coh}_{b,f}|^2 + 10^{-12}}}{\sqrt{P_{b,f}\,P_{b,f-1} + 10^{-12}} + 10^{-8}},\; 0,\; 1\right).$$
   当 $F \le 1$ 时置 $0$。剔除 $l=0$ 消除了非负自功率对角线带来的虚假正相关偏置，使 $c_{\mathrm{freq}}$ 反映相邻频点间非对角滞后矢量的复相干连续性。

**关键性质与数值保护边界说明**：
- **与 `PP-SEA` 增广的交互**：对滞后流施加逐频正实增益 $g_{\mathrm{lag},b}(f) > 0$ 时，若忽略数值保护常数（$10^{-12}, 10^{-8}$），$c_{\mathrm{spat}}$ 中同频增益在分子与分母相消，$c_{\mathrm{freq}}$ 中相邻频点增益的乘积 $g_{\mathrm{lag},b}(f)\,g_{\mathrm{lag},b}(f-1)$ 同样在分子与分母相消；仅有 $c_{\mathrm{eng}}$ 随谱增益变化（因此不应将 $c_{\mathrm{freq}}$ 解释为对增广谱斜率的主动感知，证明见定理 2.4）。
- **数值保护下限退化边界**：当输入滞后张量全为零且存在多个空间滞后（$M > 1$）或多个频点（$F > 1$）时，分子与分母中的数值保护常数将给出 $\sqrt{10^{-12}} / \bigl(\sqrt{10^{-12}} + 10^{-8}\bigr) = 10^{-6}/(10^{-6}+10^{-8}) \approx 0.9901$，从而使 $c_{\mathrm{spat}} \approx 0.9901$ 或 $c_{\mathrm{freq}} \approx 0.9901$。因此，较高的 $c_{\mathrm{spat}}$ 或 $c_{\mathrm{freq}}$ 数值不能脱离信号幅值孤立解释，必须结合能量描述符 $c_{\mathrm{eng}}$ 与具体输入条件共同判读。

**定理 2.4（无参描述符 $\mathbf{c}_{\mathrm{ind}}$ 对逐频正实增益的相消与响应性质）**：考察从增广后滞后流 $\mathbf{X}_{\mathrm{lag}}^{\mathrm{aug}}$ 第 `0` 复通道 $L'_{b,l,f} = g_{\mathrm{lag},b}(f)\,L_{b,l,f}$ 提取的三维无参描述符 $\mathbf{c}_{\mathrm{ind}} = [c_{\mathrm{eng}}, c_{\mathrm{spat}}, c_{\mathrm{freq}}]^\top$（忽略数值保护常数 $10^{-12}$ 与 $10^{-8}$）：
1. **$c_{\mathrm{spat}}$ 同频增益相消**：因 $g_{\mathrm{lag},b}(f) > 0$ 与滞后阶数 $l$ 无关，分子与分母同频增益严格相消：
   $$\frac{\bigl|g_{\mathrm{lag},b}(f)\,L_{b,l,f}\bigr|}{\bigl|g_{\mathrm{lag},b}(f)\,L_{b,0,f}\bigr|} = \frac{|L_{b,l,f}|}{|L_{b,0,f}|}, \qquad l = 1, \dots, M-1.$$
2. **$c_{\mathrm{freq}}$ 相邻频点增益乘积同样相消**：在 $c_{\mathrm{freq}}$ 的定义中，相邻频点跨非零滞后的 Hermitian 内积模长与分母功率几何平均同时乘以正实因子 $g_{\mathrm{lag},b}(f)\,g_{\mathrm{lag},b}(f-1)$，从而精确相消：
   $$\frac{\Bigl|\sum_{l\in\mathcal{L}} \bigl(g_{\mathrm{lag},b}(f)\,L_{b,l,f}\bigr)\bigl(g_{\mathrm{lag},b}(f-1)\,L_{b,l,f-1}\bigr)^*\Bigr|}{\sqrt{\Bigl(\sum_{l\in\mathcal{L}} g_{\mathrm{lag},b}(f)^2|L_{b,l,f}|^2\Bigr)\Bigl(\sum_{l\in\mathcal{L}} g_{\mathrm{lag},b}(f-1)^2|L_{b,l,f-1}|^2\Bigr)}} = \frac{\bigl|\sum_{l\in\mathcal{L}} L_{b,l,f}\,L_{b,l,f-1}^*\bigr|}{\sqrt{P_{b,f}\,P_{b,f-1}}}.$$
   因此，在忽略数值保护项时，$c_{\mathrm{spat}}$ 与 $c_{\mathrm{freq}}$ 均对 `PP-SEA` 的逐频正实增益近似不变；**不应将 $c_{\mathrm{freq}}$ 解释为对增广谱斜率的主动感知**。
3. **$c_{\mathrm{eng}}$ 随谱增益变化**：由于 $\bar{P}'_b = \frac{1}{MF}\sum_{l,f} g_{\mathrm{lag},b}(f)^2 |L_{b,l,f}|^2$ 直接受逐频增益加权，$c_{\mathrm{eng}}$ 会随 `PP-SEA` 谱增益发生改变，从而仅通过能量维度向消费 $\mathbf{c}_{\mathrm{ind}}$ 的下游门控引入增广扰动。
4. **数值保护下限退化提醒**：当输入滞后张量全为零且存在多个空间滞后（$M>1$）或多个频点（$F>1$）时，数值保护项将产生 $\sqrt{10^{-12}} / (\sqrt{10^{-12}} + 10^{-8}) \approx 0.9901$，使 $c_{\mathrm{spat}} \approx 0.9901$ 或 $c_{\mathrm{freq}} \approx 0.9901$。因此，较高的 $c_{\mathrm{spat}}$ 或 $c_{\mathrm{freq}}$ 数值必须结合信号幅值（$c_{\mathrm{eng}}$）与输入条件共同解读。

在 `CPK-Net` 中，$\mathbf{c}_{\mathrm{ind}}$ 作为零参数观测先验，驱动三项扩展机制的四处门控（见下表）。

| 下游扩展机制 | 门控表达式 | 物理调控语义 |
| :--- | :--- | :--- |
| **`URK`**（径向幅值核惩罚） | $\gamma_{\mathrm{rad}}(\mathbf{c}_{\mathrm{ind}}) = 2\,\sigma(\mathbf{w}_{\mathrm{rad}}^\top \mathbf{c}_{\mathrm{ind}} + b_{\mathrm{rad}}) \in (0,2)$ | 根据功率与相干质量自适应调节径向对数幅值核的二次惩罚强度（初值 $\approx 0.365$） |
| **`CIPK`**（评估期对比度校准阻尼） | $\eta(\mathbf{c}_{\mathrm{ind}}) = 1 - 0.4\,\sigma\bigl([0.5, 2.5, 3.0]\,\mathbf{c}_{\mathrm{ind}} - 2.2\bigr) \in (0.6, 1)$ | 当空间与频域相干度均很高时适度阻尼幂律对比度拉伸，防止高信噪比样本过校准 |
| **`CIPK`**（跨频干涉乘积核权重） | $\psi(\mathbf{c}_{\mathrm{ind}}) = \sigma(\mathbf{w}_{\psi}^\top \mathbf{c}_{\mathrm{ind}} + b_{\psi}) \in (0,1)$ | 动态调制跨频干涉原型对数似然在总核注意力中的叠加比例（初值 $\approx 0.378$） |
| **`GHLD`**（混合标签分布置信门控） | $w_{\mathrm{ld}} = 0.70\,\rho_{\mathrm{sup}}(N_{\mathrm{tr}})\,\sigma\bigl(\mathbf{w}_{\mathrm{gate}}^\top [s_{\max},\, 1-H_{\mathrm{norm}},\, \mathbf{c}_{\mathrm{ind}}^\top]^\top + b_{\mathrm{gate}}\bigr)$ | 联合原型最大余弦相似度、核注意力锐度与信号相干质量动态分配高斯桶读出权重 |

既有方法（如 Niu et al., 2017）没有输入级的相干度门控，这是本描述符与它们的差别。

---

## 3. 历史证据与适用边界

> 以下结论来自 SWellEx-96 `S5` 单一事件、固定划分和固定验证集（`140` 或 `160` 窗）的历史协议，每组 3 个随机种子。数值以所链报告为准，不能直接当作新协议下的结论。

1. **四机制的留一法结果随条件改变**。概要见[总纲](00-overview.md) §5.2，批量 16 与 64 的完整对照见[专题 08 报告](../report/08-jasa-supplemental-mechanisms-report.md) §4。
2. **退化校验的范围有限**。四项全关与 `audio_ProtoKernelNet` 的等价性，只在小型合成 `RBD` 批次上比较了前向、损失、轮末原型和评估输出，且训练前向时记忆库为空。`SCM` 只核对了参数量。训练第二轮起加入批外原型后的等价性尚未检验。
3. **隔离审计**。历史探针确认测试窗与支持原型的源航段没有重叠。原始采样区间和验证集的隔离由数据契约保障。见[专题 08 报告](../report/08-jasa-supplemental-mechanisms-report.md) §5。
4. **输出范围**。纯核估计严格位于支持标签区间，最终输出不保证如此，反例见[分册 01](01-base-architecture.md) §5.3。

---

## 4. 与既有文献的本质差异对照与规范参考文献

### 4.1 与既有对比学习及原型度量回归文献的本质差异

| 对比维度 | Zha et al. (2023) Rank-N-Contrast (`RnC`) | Zhao et al. (2026) `MTCL-Net` 距离对比 | 本工作 `CPK-Net` 联合目标与双态退化体系 |
| :--- | :--- | :--- | :--- |
| **训练阶段与相似度选择** | 默认采用两阶段解耦（第一阶段 `RnC` 表征学习、第二阶段冻结编码器线性微调，Sec. 3, p. 3），同时在消融中亦评测了单阶段联合正则训练（`regularization` 对照）与余弦相似度度量（NeurIPS 2023 正式版与所核验的 `arXiv:2210.01189v2` PDF 为 `Table 6(b)/(c), p. 9` 及 `App. G.3 Table 10, p. 21`；arXiv HTML 自动编号为 `Table 5(b)/(c)` 与 `Table 9`） | 原文面向仿真源域与多任务迁移，在仿真源域中采用距离/深度二维矩形近邻阈值（$\Delta r = 30\text{ m}, \Delta d = 25\text{ m}$）与回归任务联合训练；专题 09 统一协议单域测距适应版为单域仅测距变体（`12.35M–12.61M` 参数，距离邻域 `80 m`） | **单阶段端到端 7 项千米空间联合优化**：将单位球面余弦 `RnC` 同步嵌入**双支路流形（$\mathbb{S}^{63} \times \mathbb{S}^{47}$）**，并与**持久化支持集核匹配、有界局部残差及门控标签分布监督**联合求解 |
| **特征度量与核结构** | 通用单流形实值嵌入对比，不构建持久化支持集核插值记忆库 | 双域 ResNet18 配硬阈值对比，无显式支持集核插值 | 紧凑复残差主干（`168k` 参数，较单域适应版小 `74×`）+ **双流形（$\mathbb{S}^{63} \times \mathbb{S}^{47}$）对数空间乘积核** + 轮末同步支持集记忆库 |
| **样本量自适应退化与归因** | 固定目标函数与网络结构，无稀疏样本自动降级机制 | 固定参数化回归头 | **四开关独立组合与退化代数**（`(0,0,0,0)` 代数退化为 `CPK-Base`，同种子合成 `RBD` 小批单测通过绝对容差 $10^{-6}$ / 默认相对容差 $10^{-5}$ 校验）与 $\rho_{\mathrm{sup}}$ 稀疏静默隔离机制 |

### 4.2 规范参考文献

1. **Zha, K., Cao, P., Son, J., Yang, Y., & Katabi, D.** (2023). Rank-N-Contrast: Learning continuous representations for regression. *Advances in Neural Information Processing Systems (NeurIPS)*, 36, `arXiv:2210.01189v2`. 原文（Zotero）：[Rank-N-Contrast Learning Continuous Representations for Regression](zotero://select/library/items/KKRI5W8Y)（参见 Section 3, Eqs. (1)–(3), pp. 3–4；NeurIPS 2023 正式版与本地 PDF 之 `Table 6(b)/(c), p. 9` 与 `App. G.3 Table 10, p. 21`［arXiv HTML 自动编号对应 `Table 5(b)/(c)` 与 `Table 9`］）。
2. **Zhao, J., Qin, Z., Ma, B., Lan, W., Liu, B., & Pang, S.** (2026). MTCL-Net: A multi-task contrastive learning network for underwater acoustic source ranging. *Remote Sensing*, 18(9), 1343. DOI: 10.3390/rs18091343. 原文（Zotero）：[MTCL-Net A multi-task contrastive learning network for underwater acoustic source ranging](zotero://select/library/items/3L83PWT3)（注：原文在仿真源域采用距离 `30 m` 与深度 `25 m` 矩形近邻约束；本地专题 09 对照为同事件单域仅测距适应版）。
3. **Niu, H., Reeves, E., & Gerstoft, P.** (2017). Source localization in an ocean waveguide using supervised machine learning. *The Journal of the Acoustical Society of America*, 142(3), 1176–1188. 原文（Zotero）：[Source localization in an ocean waveguide using supervised machine learning](zotero://select/library/items/8NBKKAEL)。
4. **Geng, X.** (2016). Label distribution learning. *IEEE Transactions on Knowledge and Data Engineering*, 28(7), 1734–1748 (`arXiv:1408.6027v2`). 预印本（Zotero）：[Label Distribution Learning](zotero://select/library/items/FSQABNLF)。
5. **Ge, F.-X., Bai, Y., Li, M., Zhu, G., & Yin, J.** (2022). Label distribution-guided transfer learning for underwater source localization. *The Journal of the Acoustical Society of America*, 151(6), 4140–4149. 原文（Zotero）：[Label distribution-guided transfer learning for underwater source localization](zotero://select/library/items/DKJD5TP3)。
6. **Ioffe, S.** (2017). Batch renormalization: Towards reducing minibatch dependence in batch-normalized models. *Advances in Neural Information Processing Systems (NeurIPS)*, 30, `arXiv:1702.03275v2`. 原文（Zotero）：[Batch Renormalization Towards Reducing Minibatch Dependence in Batch-Normalized Models](zotero://select/library/items/AQGHTG9A)。
7. **Trabelsi, C., Bilaniuk, O., Zhang, Y., Serdyuk, D., Subramanian, S., Santos, J. F., Mehri, S., Rostamzadeh, N., Bengio, Y., & Pal, C. J.** (2018). Deep complex networks. *International Conference on Learning Representations (ICLR)*, `arXiv:1705.09792`. 原文（Zotero）：[Deep Complex Networks](zotero://select/library/items/4DF7SUHZ)。
8. **Snell, J., Swersky, K., & Zemel, R.** (2017). Prototypical networks for few-shot learning. *Advances in Neural Information Processing Systems (NeurIPS)*, 30, `arXiv:1703.05175`. 原文（Zotero）：[Prototypical Networks for Few-shot Learning](zotero://select/library/items/LENBIZPP)。
9. **Vinyals, O., Blundell, C., Lillicrap, T., Kavukcuoglu, K., & Wierstra, D.** (2016). Matching networks for one shot learning. *Advances in Neural Information Processing Systems (NeurIPS)*, 29, `arXiv:1606.04080`. 原文（Zotero）：[Matching Networks for One Shot Learning](zotero://select/library/items/BHGNDHRQ)。
10. **Nadaraya, E. A.** (1964). On estimating regression. *Theory of Probability & Its Applications*, 9(1), 141–142；**Watson, G. S.** (1964). Smooth regression analysis. *Sankhyā: The Indian Journal of Statistics, Series A*, 26(4), 359–372。

---

实现源码、变量名与审计账本映射见 [源码与数据溯源表](traceability.md)。
