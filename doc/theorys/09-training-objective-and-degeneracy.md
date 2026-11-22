# 09. 全局 7 项物理空间联合训练目标、双态零泄漏协议与 `CPK-Base` 严格退化代数

> **论文写作速查卡（期刊 / 学位论文双通用）**
> - **中英规范术语**：千米空间联合训练目标（*kilometer-scale joint training objective*）；无尺度连续排序对比损失（*scale-free continuous Rank-N-Contrast loss*, `RnC`）；双态零泄漏协议（*dual-mode zero-leakage protocol*）；评估期单样本置换不变性（*evaluation-time single-sample permutation invariance*）；四开关独立组合与退化代数（*four-switch toggle and degeneracy algebra*）。
> - **一句话核心机制**：在基于拖船轨迹的水平距离代理（km，光滑 $\ell_1$ 阈值 $\beta_{\mathrm{hub}} = 0.5\text{ km}$）空间中，将主混合预测、原型核锚点、跨频条纹核锚点、双支路批内连续排序对比（`RnC`）及由 $\rho_{\mathrm{sup}}$ 调制的标签分布 KL/期望监督组合成 7 项完整目标函数，配合“训练态留一子采样 + 轮末 EMA 同步、评估态只读单样本无状态推理”双态协议；四项增量机制支持独立布尔开关 $\boldsymbol{\zeta} = (\mathbf{1}_{\mathrm{URK}}, \mathbf{1}_{\mathrm{CIPK}}, \mathbf{1}_{\mathrm{GHLD}}, \mathbf{1}_{\mathrm{SC\text{-}BRN}}) \in \{0,1\}^4$（但存在结构与训练交互），全置零时在架构、参数量、前向算子、3 项损失与支持集刷新上代数退化为基准锚点 `CPK-Base`，并在同种子合成 `RBD` 小批单测中通过数值容差校验（绝对容差 $10^{-6}$、含默认相对容差 $10^{-5}$）。
> - **关键参数与验证数值速查**：
>   - 7 项联合损失权重：`1.0`（主预测）/ `0.25`（融合原型核 NW 锚点）/ `0.15`（主干批内 `RnC`，$\tau = 0.20$）/ `0.04`（独立跨频条纹核 NW 锚点）/ `0.05`（条纹批内 `RnC`，$\tau = 0.20$）/ $0.12\,\rho_{\mathrm{sup}}$（单高斯软标签 KL 散度）/ $0.10\,\rho_{\mathrm{sup}}$（`GHLD` 期望误差）。
>   - 全 16 组合闭式参数恒等式：$N_{\mathrm{param}} = N_{\mathrm{base}} + 70\,\mathbf{1}_{\mathrm{URK}} + 35{,}558\,\mathbf{1}_{\mathrm{CIPK}} + 8{,}454\,\mathbf{1}_{\mathrm{GHLD}} + 3{,}168\,\mathbf{1}_{\mathrm{CIPK}}\mathbf{1}_{\mathrm{GHLD}}$，其中 `SCM` $N_{\mathrm{base}} = 120{,}834$、`RBD` $N_{\mathrm{base}} = 120{,}594$，全部 16 种组合恒满足 **`SCM - RBD = 240`**；完整 `CPK-Net` 为 **`168,084`（`SCM`）/ `167,844`（`RBD`）**，比内部强参数化对照（双流 Conformer + LD，`174,627` / `174,387`）少 `6,543`（`-3.75%`）。
>   - 退化校验与零泄漏核验：`(0,0,0,0)` 与 `CPK-Base` 在同种子合成 `RBD` 小批（`4` 训练 / `3` 查询样本）的前向预测、损失、轮末状态与评估输出上通过绝对容差 $10^{-6}$（含默认相对容差 $10^{-5}$）校验，双路参数差另由独立断言核验；专题 06–08 累计 `522` 个检查点（含 `252` 个 Full 与 `270` 个消融变体）探针确认测试查询窗与有效支持槽的原始源航段标识重叠数为 **`0`**，同一输入批上探针重建输出与模型直接前向的最大绝对差异为 **`0.00e+00`**；专题 09 逐槽因子导出显示支持集注意力逆参与比有效支持度 $N_{\mathrm{eff}} = 56.5\text{–}93.0 / 480$。
> - **审稿边界红线**：
>   1. **完整目标接管约束**：模型自定义完整训练目标后，外部训练循环不得再额外叠加常规回归损失，确保千米尺度与七项权重配比唯一；
>   2. **训练/验证目标与选模透明性**：验证态（评估态）下批内 `RnC` 项（编号 ③ 与 ⑤）自动置零以消除批大小与批内样本排布对验证损失的依赖；训练流程**完成配置的全部训练轮数，按验证集 RMSE 保存最优检查点**（不启用早停提前终止），且最稀疏档（`61–81` 训练窗）选模仍使用 `140` 或 `160` 个验证窗；
>   3. **适用域与样本重复口径声明**：专题 03–09 全项目累计 `2,120` 个去重运行槽位（其中专题 06–09 新增 `876` 槽；专题 06–08 阶段 `522` 个 `CPK` 族检查点完成白盒探针审计，含 `252` 个 Full 与 `270` 个消融变体）均在 SwellEx-96 `S5` 单海试事件固定划分与跨 CPA 航段泛化协议下开展；各象限、密度与种子构成**运行槽位**而非独立海试重复，`mean ± SD` 反映单事件固定划分上的种子变化，结论严格限定于同海试事件跨 CPA 航段泛化，不外推为跨事件/跨海区零样本泛化证明。

```mermaid
flowchart TD
    Sw["四独立布尔开关向量 (1_URK, 1_CIPK, 1_GHLD, 1_SC-BRN) in {0,1}^4 (含结构与训练交互)"] --> Mode{"运行模式"}
    Mode -- "训练态 (Training)" --> Tr1["1. 仅用训练子集拟合 (mu_r, sigma_r) 与 rho_sup; 查询侧施加保相特征幅值增广"]
    Tr1 --> Tr2["2. 若 1_URK=1 则在训练态无梯度+统计隔离下提取无增广原型; 批外有效历史非空时按 max(1, round(0.75 K)) 子采样 + 异标识存在时施加 LOO 掩码"]
    Tr2 --> Tr3["3. 千米空间计算 7 项联合损失 (B>=3 激活双路 RnC); 校验标签一致后轮末同步 (首次有效槽直接初始化, 后续 EMA 0.50 或 0.30)"]
    Mode -- "评估态 (Evaluation)" --> Ev1["1. 关闭增广; SC-BRN 与径向/对比度缓冲只读; 若 1_CIPK=1 激活幂律对比度校准"]
    Ev1 --> Ev2["2. 全量已同步有效支持记忆库只读查询 (无子采样、无 LOO 掩码); 单样本置换不变性输出 r_hat"]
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
| **②** | $\mathcal{L}_{\mathrm{nw}}$ | `0.25` | 始终激活 | 训练态与评估态均计算 | 直接监督纯核加权插值 $\hat{r}_{\mathrm{nw}}$，防止局部残差头或 `GHLD` 架空支持集核度量结构 |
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
| **保相特征幅值增广** | 仅对查询流施加无标签保相频带倾斜 + 对数包络混合（增益限幅 $[0.35, 2.85]$） | **完全关闭**（恒等映射） | 保持各非零复特征元素的相位不变 |
| **支持集记忆库构造与掩码** | 仅用当前抽稀训练子集样本标识初始化；批外历史有效槽非空时按 $\max\bigl(1, \operatorname{round}(0.75 K)\bigr)$ 无放回随机子采样并与批内实时嵌入拼接（空集不采样）；**仅当至少存在一个异标识候选槽位时**施加同标识 LOO 自匹配 $-\infty$ 掩码（单标识退化时保留回退） | 全量**已同步有效**训练原型只读查询；无随机子采样、无 LOO 掩码 | 强制训练查询学习非平凡跨样本核插值，规避训练自匹配捷径与测试窗跨段入库 |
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

## 3. 白盒机理验证与适用边界（专题 06–09 全闭环）

### 3.1 `bs=16` vs `bs=64` 矩阵对称消融总览

表 3-1 汇总专题 06 与专题 08 累计 `270` 个 LOO 消融运行槽位及 `Full` / `CPK-Base` 对照运行槽（注：`mean ± SD` 均反映 SwellEx-96 `S5` 单一海试事件固定划分上的 3 种子波动，各象限、密度与种子构成**运行槽位**而非独立海试重复；$\Delta_{\mathrm{vs\,Full}} = \mathrm{MAE}(\text{变体}) - \mathrm{MAE}(\text{Full})$，正值表示剔除后恶化即该机制有益；$\Delta_{\mathrm{vs\,Base}} = \mathrm{MAE}(\text{变体}) - \mathrm{MAE}(\text{CPK-Base})$，负值表示优于退化基座；单位 `m`）：

| 汇总域 | 密度 | 架构 / 消融变体 | `bs=16` MAE | $\Delta_{\mathrm{vs\,Full}}$（`16`） | $\Delta_{\mathrm{vs\,Base}}$（`16`） | `bs=64` MAE | $\Delta_{\mathrm{vs\,Full}}$（`64`） | 跨批量变化 $\Delta\mathrm{LOO}_{16-64}$ |
| :---: | :---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **`SCM Q1–Q4`** | `100%` | **`CPK-Net`（Full）** | **`80.17 ± 0.66`** | `+0.00 ± 0.00` | **`-4.36 ± 2.91`** | **`82.76 ± 1.88`** | `+0.00 ± 0.00` | `+0.00` |
| `SCM Q1–Q4` | `100%` | `w/o URK` | `81.12 ± 0.11` | `+0.94 ± 0.63` | `-3.41 ± 2.56` | `82.52 ± 1.46` | `-0.24 ± 2.79` | `+1.18` |
| `SCM Q1–Q4` | `100%` | `w/o CIPK` | `82.47 ± 4.65` | `+2.30 ± 4.47` | `-2.05 ± 3.95` | `93.03 ± 1.73` | **`+10.27 ± 0.49`** | `-7.97` |
| `SCM Q1–Q4` | `100%` | `w/o GHLD` | **`77.36 ± 1.39`** | **`-2.82 ± 0.81`** | `-7.17 ± 3.71` | `88.32 ± 2.58` | **`+5.56 ± 0.83`** | **`-8.37`** |
| `SCM Q1–Q4` | `100%` | `w/o SC-BRN` | `82.92 ± 2.05` | **`+2.75 ± 2.01`** | `-1.60 ± 1.98` | `83.50 ± 2.65` | `+0.74 ± 0.80` | `+2.02` |
| `SCM Q1–Q4` | `100%` | `CPK-Base (0,0,0,0)` | `84.53 ± 2.46` | `+4.36 ± 2.91` | `+0.00 ± 0.00` | `89.81 ± 4.92` | `+7.06 ± 3.23` | `-2.70` |
| **`SCM Q1–Q4`** | `25%` | **`CPK-Net`（Full）** | **`86.72 ± 2.52`** | `+0.00 ± 0.00` | **`-3.66 ± 3.45`** | `92.09 ± 2.68` | `+0.00 ± 0.00` | `+0.00` |
| `SCM Q1–Q4` | `25%` | `w/o SC-BRN` | `89.49 ± 3.26` | **`+2.77 ± 2.72`** | `-0.88 ± 2.69` | `92.89 ± 3.00` | `+0.79 ± 2.46` | `+1.98` |
| `SCM Q1–Q4` | `25%` | `CPK-Base (0,0,0,0)` | `90.38 ± 5.36` | `+3.66 ± 3.45` | `+0.00 ± 0.00` | `92.46 ± 5.42` | `+0.36 ± 3.38` | `+3.30` |
| **`SCM Q1–Q4`** | `12.5%` | **`CPK-Net`（Full）** | **`92.05 ± 2.88`** | `+0.00 ± 0.00` | **`-4.60 ± 1.88`** | `93.05 ± 6.40` | `+0.00 ± 0.00` | `+0.00` |
| `SCM Q1–Q4` | `12.5%` | `w/o URK` | **`89.05 ± 4.12`** | **`-3.00 ± 1.41`** | `-7.60 ± 0.64` | **`90.44 ± 5.76`** | **`-2.61 ± 1.34`** | `-0.39` |
| `SCM Q1–Q4` | `12.5%` | `w/o CIPK` | `93.42 ± 5.55` | `+1.37 ± 2.95` | `-3.23 ± 2.40` | `97.07 ± 7.73` | **`+4.02 ± 2.06`** | `-2.65` |
| `SCM Q1–Q4` | `12.5%` | `w/o GHLD` | `92.28 ± 4.74` | `+0.22 ± 3.69` | `-4.38 ± 3.49` | `95.47 ± 4.22` | `+2.43 ± 7.86` | `-2.20` |
| `SCM Q1–Q4` | `12.5%` | `w/o SC-BRN` | `94.99 ± 2.25` | **`+2.93 ± 1.16`** | `-1.67 ± 2.58` | `95.27 ± 7.33` | `+2.22 ± 2.94` | `+0.72` |
| `SCM Q1–Q4` | `12.5%` | `CPK-Base (0,0,0,0)` | `96.65 ± 4.69` | `+4.60 ± 1.88` | `+0.00 ± 0.00` | `91.72 ± 8.78` | `-1.33 ± 4.73` | `+5.93` |
| **`All Q1–Q5`** | `100%` | **`CPK-Net`（Full）** | **`83.22 ± 1.12`** | `+0.00 ± 0.00` | **`-3.33 ± 2.05`** | `85.99 ± 2.17` | `+0.00 ± 0.00` | `+0.00` |
| `All Q1–Q5` | `100%` | `w/o URK` | `83.97 ± 0.45` | `+0.75 ± 0.72` | `-2.58 ± 2.57` | `86.02 ± 1.69` | `+0.03 ± 2.26` | `+0.72` |
| `All Q1–Q5` | `100%` | `w/o CIPK` | `84.75 ± 3.74` | `+1.53 ± 2.79` | `-1.79 ± 1.29` | `94.76 ± 1.53` | **`+8.76 ± 0.91`** | `-7.23` |
| `All Q1–Q5` | `100%` | `w/o GHLD` | **`80.44 ± 2.06`** | **`-2.78 ± 1.67`** | `-6.11 ± 3.61` | `91.31 ± 2.55` | **`+5.32 ± 0.44`** | **`-8.09`** |
| `All Q1–Q5` | `100%` | `w/o SC-BRN` | `85.60 ± 2.69` | `+2.38 ± 1.68` | `-0.95 ± 1.03` | `86.69 ± 2.53` | `+0.70 ± 0.54` | `+1.68` |
| `All Q1–Q5` | `100%` | `CPK-Base (0,0,0,0)` | `86.55 ± 2.74` | `+3.33 ± 2.05` | `+0.00 ± 0.00` | `91.53 ± 4.72` | `+5.53 ± 2.56` | `-2.20` |
| **`All Q1–Q5`** | `12.5%` | **`CPK-Net`（Full）** | **`95.99 ± 3.35`** | `+0.00 ± 0.00` | **`-2.43 ± 3.02`** | `97.24 ± 6.66` | `+0.00 ± 0.00` | `+0.00` |
| `All Q1–Q5` | `12.5%` | `w/o URK` | **`94.05 ± 3.77`** | `-1.94 ± 1.14` | `-4.38 ± 1.93` | `94.66 ± 5.26` | `-2.58 ± 1.41` | `+0.64` |
| `All Q1–Q5` | `12.5%` | `w/o CIPK` | `96.78 ± 5.29` | `+0.79 ± 3.29` | `-1.64 ± 0.66` | `98.77 ± 7.54` | `+1.53 ± 2.46` | `-0.74` |
| `All Q1–Q5` | `12.5%` | `w/o GHLD` | `96.60 ± 5.04` | `+0.61 ± 2.96` | `-1.83 ± 5.56` | `98.89 ± 3.43` | `+1.65 ± 6.60` | `-1.05` |
| `All Q1–Q5` | `12.5%` | `w/o SC-BRN` | `98.76 ± 3.33` | **`+2.78 ± 0.64`** | `+0.34 ± 3.63` | `99.05 ± 7.49` | `+1.81 ± 1.97` | `+0.96` |
| `All Q1–Q5` | `12.5%` | `CPK-Base (0,0,0,0)` | `98.42 ± 5.42` | `+2.43 ± 3.02` | `+0.00 ± 0.00` | `94.41 ± 9.14` | `-2.83 ± 5.93` | `+5.26` |

### 3.2 四机制协同分工、零泄漏审计与相对外部基线的帕累托效率

综合专题 03–09 全项目累计 `2,120` 个去重运行槽位（其中专题 06–09 新增 `876` 槽；专题 06–08 阶段 `522` 个 `CPK` 族检查点完成白盒探针审计，包含 **`252` 个 Full 与 `270` 个消融变体**），四大机制与联合目标在 SwellEx-96 `S5` 跨 CPA 航段泛化协议下的实证表现与适用边界如下：

1. **相对外部基线与内部高容量基线的帕累托优势（及其内部消融边界）**：在统一 `bs=16` 协议下，`168.1k` 参数的完整 `CPK-Net` 于 `SCM Q1–Q4` 四档密度（最稀疏 `12.5%` 训练窗为 `61–81` 窗，选模仍使用 `140` 或 `160` 个验证窗）取得 **`80.17 ± 0.66` / `80.55 ± 1.82` / `86.72 ± 2.52` / `92.05 ± 2.88 m`**（退化幅度 `+11.88 ± 2.55 m`，退化斜率 `+4.18 ± 0.97 m/halving`），在全部 4 档密度上均值一致优于同批量 `CPK-Base`（配对差 `-4.36 / -5.98 / -3.66 / -4.60 m`）；相对参数略多的内部高容量对照（双流 Conformer + LD，`174.6k`，退化 `+28.82 ± 3.05 m`，`12.5%` 退至 `109.02 m`）在稀疏端优势达 `-16.97 m`；相对容量大 `9.7×–180×` 的**四类神经适应基线**（专题 09：`MTCL-Net` 单域适应版 `12.35M–12.61M`、`Niu-FNN` 适应版 `10.47M–30.34M`、`LD-TL` 从头适应版 `30.03M–30.05M`、`ACA-Net` 4 阵元紧凑适应版 `1.63M`），在 `SCM Q1–Q4` 全四档 `3` 种子（合计 **`12/12` 同种子配对全胜**）中取得 **`24.41–122.67 m`** 的净误差优势；同时亦优于确定性方法 `GRNN` 与两种物理匹配场处理器（`Bartlett MFP` / `LFDMFP`，均按确定性单次结果报告而不做种子配对）。需严谨界定的是：**上述容量–精度帕累托优势是相对外部领域基线与内部高容量对照成立的，并不对全部内部 `CPK-Net` 消融变体成立**——例如在 `100%, bs=16` 下 `w/o GHLD` 参数更少（`156,462` vs `168,084`）且 `SCM Q1–Q4` MAE 更低（`77.36 m` vs `80.17 m`）；在 `12.5%, bs=16` 下 `w/o URK` 参数更少（`168,014` vs `168,084`）且 MAE 更低（`89.05 m` vs `92.05 m`）。
2. **四机制边界透明映射**：
   - **`CIPK`** 为宽带多快拍（`Q3 / Q4`）的主要增益引擎（`f64 s9 SCM` 纯条纹核 MAE 低至 **`59.27 ± 6.90 m`**，`Q4 @ 100%` 为 `52.93 m`，`Q3 @ 12.5%` 为 `54.34 m`），而在 `Q3 @ 100%, bs=16` 剥离差值仅 `+0.42 ± 3.80 m`，且在 22 频点窄带单快拍极稀疏 `Q5 @ 12.5%` 存在局部过参数化；
   - **`SC-BRN`** 在已执行对称消融的三档密度（**`100% / 25% / 12.5%`**，**未覆盖 `50%`**）的 `bs=16` `SCM Q1–Q4` 宏平均上一致有益（`+2.75 / +2.77 / +2.93 m`），并在 `Q4 @ 25%` 呈现 `-8.47 ± 4.12 m` 的负值交互趋势（`3/3` 种子同向，双侧 $p = 0.071$）；但在单象限层面 **`Q3 @ 100%, bs=16` 剔除 `SC-BRN` 后均值反而降低 `0.41 m`**，故不宣称全密度无条件稳健；
   - **`GHLD`** 在大批量满样本（`bs=64 @ 100%` `+5.56 m`）下使联合训练学得的原型分支表现更优（`81.80 m` vs `w/o GHLD` `88.32 m`，同一检查点加入输出融合反而增 `+0.96 m` 至 `82.76 m`），在 `12.5%` 通过 $\rho_{\mathrm{sup}} = 0$ 隔离欠训分布头输出与主干梯度，而在 `bs=16 @ 100%` 下较无 `GHLD` 重训高 `+2.82 m`；
   - **`URK`** 在正向窄带 `Q1 @ 100%` 呈现局部均值有益趋势（`+1.95 / +3.69 m`），但在 `SCM Q1–Q4, bs=64, 100%` 宏平均上剥离差值为 `-0.24 ± 2.79 m`，且在跨 CPA 特征径向偏移且原型极稀疏的 `Q4 @ 12.5%` `[2, 3] km` 区间引发二次径向惩罚过约束（剔除后 `SCM Q1–Q4 @ 12.5%` 达 `89.05 m [bs=16]` / `90.44 m [bs=64]`）。
3. **零泄漏审计口径、凸包代数界与逐窗实测反例**：
   - **探针核验范围（`522 = 252 Full + 270 消融`，专题 06–08）**：源航段重叠审计逐一比对测试查询窗与有效支持槽的**原始源航段标识**，全部 `522` 个检查点重叠数均为 **`0`**（原始采样区间隔离、数据生成拟合分区与验证选模隔离分别由对应上游契约保障）；同一输入批上探针重建输出与模型直接前向的最大绝对差异恒为 **`0.00e+00`**（验证同批重建一致性，不等价于预测误差为零或跨任意批大小逐位相等）。在对应 `Full` 分组上观测到支持集注意力随抽稀自适应聚焦的统计规律（有效支持比稳定于 `16.7%–21.7%`，归一化熵 $H_{\mathrm{norm}}$ 从 `0.7435–0.7648` 锐化至 `0.6482–0.6786`，前 5 权重之和升至 `0.4367–0.5422`；专题 09 对 `Q4 @ 100%` 单个检查点 5 个查询的逐槽因子可视化显示有效支持度 $N_{\mathrm{eff}} = (\sum_j w_j^2)^{-1} \in [56.5, 93.0]$，占 480 支持槽的 `11.8%–19.4%`）。
   - **代数边界与逐窗越界实测账本**：在代数上，仅**纯 NW 读出 $\hat{r}_{\mathrm{nw}}$** 严格保证落于支持标签区间 $[r_{\min}, r_{\max}]$；**原型支路 $\hat{r}_{\mathrm{proto}}$** 因含 $\pm 0.60\sigma_r$ 有界残差，保守界为 $[r_{\min} - 0.60\sigma_r,\; r_{\max} + 0.60\sigma_r]$；启用 **`GHLD`** 后最终输出为 $\hat{r}_{\mathrm{proto}}$ 与 $\hat{r}_{\mathrm{ld}} \in [\mu_r - 2.2\sigma_r,\; \mu_r + 2.2\sigma_r]$ 的凸组合，保守界须同时涵盖两支路区间。在专题 08 导出的 **`54` 份逐窗 CSV 文件（合计 `40,300` 条记录**，相同测试时窗可跨检查点重复）中：纯 NW 读出全部 **`0 / 40,300`** 越界；`22` 个 **Full 检查点（`16,300` 条记录）**的最终预测 **`0 / 16,300`** 越界；但在消融检查点 **`Q1 @ 12.5%, bs=16`（种子 `2026`，`w/o SC-BRN`）**中存在 **`3` 条最终预测越界反例**，低于支持标签下界 `0.9071333408 km` 达 **`2.525–4.298 m`**（样本索引 `3`、`4`、`13` 分别为 `0.9028350115 km`、`0.9040983915 km`、`0.9046084881 km`；另注：逐窗表中测试标签相对支持区间的越界距离字段比较的是*测试标签*而非*模型预测*与支持区间，故在这三条反例中该字段仍为 `0`）。因此，本文分别报告纯 NW 代数界、Full 导出子集的零越界实测以及上述 `3` 条消融反例，不作“全部预测窗绝对零越界”或“彻底杜绝稀疏离群”的概括。

---

## 4. 与既有文献的本质差异对照与规范参考文献

### 4.1 与既有对比学习及原型度量回归文献的本质差异

| 对比维度 | Zha et al. (2023) Rank-N-Contrast (`RnC`) | Zhao et al. (2026) `MTCL-Net` 距离对比 | 本工作 `CPK-Net` 联合目标与双态退化体系 |
| :--- | :--- | :--- | :--- |
| **训练阶段与相似度选择** | 默认采用两阶段解耦（第一阶段 `RnC` 表征学习、第二阶段冻结编码器线性微调，Sec. 3, p. 3），同时在消融中亦评测了单阶段联合正则训练（`regularization` 对照）与余弦相似度度量（NeurIPS 2023 正式版与本地 `arXiv:2210.01189v2` PDF 为 `Table 6(b)/(c), p. 9` 及 `App. G.3 Table 10, p. 21`；arXiv HTML 自动编号为 `Table 5(b)/(c)` 与 `Table 9`） | 原文面向仿真源域与多任务迁移，在仿真源域中采用距离/深度二维矩形近邻阈值（$\Delta r = 30\text{ m}, \Delta d = 25\text{ m}$）与回归任务联合训练；专题 09 统一协议单域测距适应版为单域仅测距变体（`12.35M–12.61M` 参数，距离邻域 `80 m`） | **单阶段端到端 7 项千米空间联合优化**：将单位球面余弦 `RnC` 同步嵌入**双支路流形（$\mathbb{S}^{63} \times \mathbb{S}^{47}$）**，并与**持久化支持集核匹配、有界局部残差及门控标签分布监督**联合求解 |
| **特征度量与核结构** | 通用单流形实值嵌入对比，不构建持久化支持集核插值记忆库 | 双域 ResNet18 配硬阈值对比，无显式支持集核插值 | 紧凑复残差主干（`168k` 参数，较单域适应版小 `74×`）+ **双流形（$\mathbb{S}^{63} \times \mathbb{S}^{47}$）对数空间乘积核** + 轮末同步支持集记忆库 |
| **样本量自适应退化与归因** | 固定目标函数与网络结构，无稀疏样本自动降级机制 | 固定参数化回归头 | **四开关独立组合与退化代数**（`(0,0,0,0)` 代数退化为 `CPK-Base`，同种子合成 `RBD` 小批单测通过绝对容差 $10^{-6}$ / 默认相对容差 $10^{-5}$ 校验）与 $\rho_{\mathrm{sup}}$ 稀疏静默隔离机制 |

### 4.2 规范参考文献

1. **Zha, K., Cao, P., Son, J., Yang, Y., & Katabi, D.** (2023). Rank-N-Contrast: Learning continuous representations for regression. *Advances in Neural Information Processing Systems (NeurIPS)*, 36, `arXiv:2210.01189v2`. 本地原文：[Rank-N-Contrast Learning Continuous Representations for Regression.pdf](<../papers_reference/architecture_papers/Rank-N-Contrast Learning Continuous Representations for Regression.pdf>)（参见 Section 3, Eqs. (1)–(3), pp. 3–4；NeurIPS 2023 正式版与本地 PDF 之 `Table 6(b)/(c), p. 9` 与 `App. G.3 Table 10, p. 21`［arXiv HTML 自动编号对应 `Table 5(b)/(c)` 与 `Table 9`］）。
2. **Zhao, J., Qin, Z., Ma, B., Lan, W., Liu, B., & Pang, S.** (2026). MTCL-Net: A multi-task contrastive learning network for underwater acoustic source ranging. *Remote Sensing*, 18(9), 1343. DOI: 10.3390/rs18091343. 本地原文：[MTCL-Net A multi-task contrastive learning network for underwater acoustic source ranging.pdf](<../papers_reference/architecture_papers/MTCL-Net A multi-task contrastive learning network for underwater acoustic source ranging.pdf>)（注：原文在仿真源域采用距离 `30 m` 与深度 `25 m` 矩形近邻约束；本地专题 09 对照为同事件单域仅测距适应版）。
3. **Niu, H., Reeves, E., & Gerstoft, P.** (2017). Source localization in an ocean waveguide using supervised machine learning. *The Journal of the Acoustical Society of America*, 142(3), 1176–1188. 本地原文：[Source localization in an ocean waveguide using supervised machine learning.pdf](<../papers_reference/architecture_papers/Source localization in an ocean waveguide using supervised machine learning.pdf>)。
4. **Geng, X.** (2016). Label distribution learning. *IEEE Transactions on Knowledge and Data Engineering*, 28(7), 1734–1748 (`arXiv:1408.6027v2`). 本地预印本：[Label Distribution Learning.pdf](<../papers_reference/architecture_papers/Label Distribution Learning.pdf>)。
5. **Ge, F.-X., Bai, Y., Li, M., Zhu, G., & Yin, J.** (2022). Label distribution-guided transfer learning for underwater source localization. *The Journal of the Acoustical Society of America*, 151(6), 4140–4149. 本地原文：[Label distribution-guided transfer learning for underwater source localization.pdf](<../papers_reference/architecture_papers/Label distribution-guided transfer learning for underwater source localization.pdf>)。
6. **Ioffe, S.** (2017). Batch renormalization: Towards reducing minibatch dependence in batch-normalized models. *Advances in Neural Information Processing Systems (NeurIPS)*, 30, `arXiv:1702.03275v2`. 本地原文：[Batch Renormalization Towards Reducing Minibatch Dependence in Batch-Normalized Models.pdf](<../papers_reference/architecture_papers/Batch Renormalization Towards Reducing Minibatch Dependence in Batch-Normalized Models.pdf>)。
7. **Trabelsi, C., Bilaniuk, O., Zhang, Y., Serdyuk, D., Subramanian, S., Santos, J. F., Mehri, S., Rostamzadeh, N., Bengio, Y., & Pal, C. J.** (2018). Deep complex networks. *International Conference on Learning Representations (ICLR)*, `arXiv:1705.09792`. 本地原文：[Deep Complex Networks.pdf](<../papers_reference/architecture_papers/Deep Complex Networks.pdf>)。
8. **Snell, J., Swersky, K., & Zemel, R.** (2017). Prototypical networks for few-shot learning. *Advances in Neural Information Processing Systems (NeurIPS)*, 30, `arXiv:1703.05175`. 本地原文：[Prototypical Networks for Few-shot Learning.pdf](<../papers_reference/architecture_papers/Prototypical Networks for Few-shot Learning.pdf>)。
9. **Vinyals, O., Blundell, C., Lillicrap, T., Kavukcuoglu, K., & Wierstra, D.** (2016). Matching networks for one shot learning. *Advances in Neural Information Processing Systems (NeurIPS)*, 29, `arXiv:1606.04080`. 本地原文：[Matching Networks for One Shot Learning.pdf](<../papers_reference/architecture_papers/Matching Networks for One Shot Learning.pdf>)。
10. **Nadaraya, E. A.** (1964). On estimating regression. *Theory of Probability & Its Applications*, 9(1), 141–142；**Watson, G. S.** (1964). Smooth regression analysis. *Sankhyā: The Indian Journal of Statistics, Series A*, 26(4), 359–372。

---

实现源码、变量名与审计账本映射见 [工程实现与审计溯源总表](traceability.md)。
