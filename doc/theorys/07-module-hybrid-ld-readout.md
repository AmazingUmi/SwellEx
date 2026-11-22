# 07. 机制 ③ `GHLD`：样本量与核置信度双门控混合标签分布读出

> **论文写作速查卡（期刊 / 学位论文双通用）**
> - **中英规范术语**：样本量与核置信度双门控混合标签分布读出（*Gated Hybrid Label-Distribution Readout*, **`GHLD`**）；确定性训练样本量先验（*deterministic training sample-size prior*, $\rho_{\mathrm{sup}}(N_{\mathrm{tr}})$）；直通梯度缩放（*straight-through gradient scaling*）；单高斯软标签分布期望读出（*single-Gaussian soft label-distribution expectation readout*）。
> - **一句话核心机制**：在非参数原型核读出 $\hat{\tilde{r}}_{\mathrm{proto}}$ 之旁并行挂载一条由 $K=64$ 个标准化虚拟锚点构成的连续期望标签分布支路 $\hat{\tilde{r}}_{\mathrm{ld}}$，借助仅由训练样本数 $N_{\mathrm{tr}}$ 决定的对数饱和先验 $\rho_{\mathrm{sup}}(N_{\mathrm{tr}}) \in [0, 1]$ 与 5 维无梯度启发式核置信度门控 $w_{\mathrm{ld}} \in [0, 0.70\rho_{\mathrm{sup}}]$，在满样本大批量条件下与主干联合训练时展现明显降错收益；在极稀疏样本区（最稀疏档训练窗 $N_{\mathrm{tr}} \in \{61, 71, 81\} \le 85$，选模仍使用 `140` 或 `160` 个验证窗）通过 $\rho_{\mathrm{sup}} = 0$ 使当步融合权重 $w_{\mathrm{ld}}$、主干直通梯度系数与辅助损失系数同步归零，输出端精确回落至原型核支路 $\hat{\tilde{r}}_{\mathrm{proto}}$。
> - **关键参数与消融 / 探针数值速查**：
>   - 参数预算增量：**`+11,622`**（`CIPK` 开启，输入维 $d_{\mathrm{ld}} = 112$）/ **`+8,454`**（`CIPK` 关闭，输入维 $d_{\mathrm{ld}} = 64$）；零跨载体差异（`SCM` 与 `RBD` 完全同构）。
>   - 锚点网格与读出边界：$K = 64$，区间 $[-2.2, +2.2]$，步长 $\Delta a = 4.4/63 \approx 0.06984$，无量纲高斯核宽 $\sigma_{\mathrm{LD}} = 0.12$（覆盖比 $\sigma_{\mathrm{LD}}/\Delta a \approx 1.718$）；门控初值 $w_{\mathrm{ld}}^{(0)} \approx 0.2643\,\rho_{\mathrm{sup}}$，强制原型保留权重 $\ge 30\%$（注意：该下限约束参数化支路占比，但因原型分支含 $\pm 0.60\sigma_r$ 有界残差且分布支路落于 $[\mu_r - 2.2\sigma_r,\ \mu_r + 2.2\sigma_r]$，不能仅凭此下限保证最终预测落在支持集区间 $[r_{\min}, r_{\max}]$ 内）。
>   - `bs=64 @ 100%`（`8–10 steps/epoch`）剥离消融：剔除 `GHLD` 致 `SCM Q1–Q4` MAE 恶化 **`+5.56 ± 0.83 m`**（`82.76` vs `88.32 m`；`All Q1–Q5` 恶化 **`+5.32 ± 0.44 m`**，全五象限一致正向：`Q4 +16.77 ± 6.92 m`、`Q5 +4.35 ± 1.66 m`、`Q2 +3.32 ± 2.18 m`、`Q1 +1.11 ± 2.61 m`、`Q3 +1.03 ± 3.02 m`）；同一完整检查点探针显示其内部原型支路 MAE 为 `81.80 m`，加入输出融合反而增加 `+0.96 m`（`82.76 m`）。
>   - `bs=16 @ 100%`（`30–40 steps/epoch`）反转与探针解构：剔除 `GHLD` 降至 **`77.36 ± 1.39 m`**（较完整 `CPK-Net` `80.17 ± 0.66 m` 优 **`-2.82 ± 0.81 m`**，`Q1–Q5` `80.44` vs `83.22 m`）；分支探针显示该配置下主原型支路误差低于伴随分布头（`SCM` $\hat{r}_{\mathrm{proto}}$ MAE `79.56 m` vs $\hat{r}_{\mathrm{ld}}$ MAE `83.43 m`；仅 `Q4` 以 `50.11 m` 优于 `55.41 m`，其余四象限在 `~25.5%` 融合权重下带来 `-0.97` 至 `-2.09 m` 轻微拖累）。
>   - `12.5%`（最稀疏训练窗 $N_{\mathrm{tr}} \in \{61, 71, 81\} \le 85$）静默隔离：$\rho_{\mathrm{sup}} = 0.0000 \implies w_{\mathrm{ld}} \equiv 0$，将潜伏 MAE 高达 `320.0–334.8 m` 的欠训分布头从最终输出与主干直通梯度中隔离（但分布子网前向、其训练态随机失活及乘零前的 KL 计算仍照常执行）。
> - **审稿边界红线**：
>   1. **严禁将 $\rho_{\mathrm{sup}}(N_{\mathrm{tr}})$ 称为特征空间“局部支持集密度”**：它是由训练集总样本量 $N_{\mathrm{tr}}$ 唯一决定的**确定性训练样本量先验（deterministic training sample-size prior）**，不依赖任何样本级邻域体积或核密度估计；同时 5 维“核置信度”向量仅为启发式门控输入，线性门权重无符号约束；
>   2. **如实披露 `bs=16 @ 100%` 反转并限定因果措辞**：不得隐瞒 `CPK-Net (w/o GHLD)` 在 `bs=16 @ 100%` 下达到 `77.36 m` 优于完整版 `80.17 m` 的实证现象；同时由于改变批大小同时变动优化步数、批内 `RnC` 配对、尾批形态与归一化统计量且缺乏仅变动 KL 或步数匹配的对照，“欠步下 KL 加速收敛 / 充足步数下原型已充分收敛”须表述为**与观察一致的假说**，而非已证实的因果机制；
>   3. **明确区分单阶段静态期望读出与 Ge et al. (2022) 原文**：本机制不执行仿真预训练迁移、不使用离散 GPS 真实类别、不采用跨轮次动态标签平滑更新，亦不采用最大后验（$\arg\max$）离散跳变读出。

```mermaid
flowchart TD
    InFeat["联合特征 f_raw = (h_tilde, s) 或 h_tilde"] --> ST["确定性训练样本量先验 rho_sup(N_tr) 直通梯度缩放: f_scaled = rho_sup * f_raw + (1 - rho_sup) * sg(f_raw)"]
    Ntr["训练集有效样本数 N_tr"] --> Rho["对数饱和映射 rho_sup = clip(ln(max(N_tr,1)/85) / ln(480/85), 0, 1)"]
    Rho --> ST
    Rho --> GateScale["门控上界缩放 0.70 * rho_sup"]
    Rho --> LossScale["分布辅助损失加权 rho_sup * (0.12 L_kl + 0.10 L_ld)"]
    ST --> MLP["层归一化 + 线性映射(64) + SiLU + Dropout(0.15) -> 隐特征 f_ld"]
    MLP --> Anchors["K=64 标准化虚拟锚点 [-2.2, +2.2] Softmax 概率 p_ld"]
    Anchors --> ExpRead["连续期望读出 r_tilde_ld = sum_k p_ld,k * a_k"]
    Anchors --> LossScale
    ExpRead --> LossScale
    Conf["5 维无梯度启发式核置信度指示 g_i = (s_max, 1 - H_norm, c_ind)"] --> Gate["无符号约束线性门控 + Sigmoid"]
    Gate --> GateScale
    GateScale --> Blend["标准化域凸组合 r_tilde = (1 - w_ld) * r_tilde_proto + w_ld * r_tilde_ld -> 物理反标准化 r_hat"]
    Proto["原型核读出分支 r_tilde_proto (保留权重 >= 30%)"] --> Blend
    ExpRead --> Blend
```

---

## 1. 设计动机与水声物理/统计直觉

浅海垂直线列阵（VLA）同事件跨最近通过点（CPA）航段泛化测距在跨标注密度工况下存在一对尖锐的建模张力——**参数化概率分布读出在高样本密度下的曲率去偏潜力，与高维离散分类桶在极稀疏样本下的梯度饥饿崩塌**。

1. **参数化高斯标签分布头的高密度优势与稀疏崩塌**：将基于拖船轨迹的水平距离代理 $r$ 映射为 $K = 64$ 个固定虚拟锚点上的软概率分布并取概率期望，能够在训练样本密集时通过多锚点平滑分布精细刻画跨 CPA 宽带多模声场的局部非线性曲率，并抑制直接标量回归在航段边界的过冲震荡。例如，内部强参数化对照（双流 Conformer + LD）在 `100%` 满样本（`bs=64`）下于 `SCM Q1–Q4` 曾取得 `84.22 ± 2.51 m`（宽带反向 `Q4` 为 `62.42 ± 5.66 m`、`All Q1–Q5` 为 `84.02 ± 3.01 m`）；但当训练集沿时间抽稀至 `12.5%`（最稀疏档训练窗数 $N_{\mathrm{tr}} \in \{61, 71, 81\}$，选模仍使用 `140` 或 `160` 个验证窗）时，大量距离锚点区间仅被个位数样本覆盖甚至完全空缺，高维参数化分类头陷入严重的**梯度饥饿（gradient starvation）**与过拟合，致使该内部强参数化对照（双流 Conformer + LD）在 `bs=64` 下崩塌至 `195.37 ± 18.50 m`（即使切至 `bs=16` 恢复梯度步数后仍停留在 `109.02 ± 2.19 m`，`Q4 @ 12.5%` 高达 `118.39 ± 4.59 m`）。同样，在专题 09 的跨密度领域基线测试中，采用 64 桶硬分类的 `Niu-FNN`（适应版）在单快拍波束域 `Q5 @ 12.5%` 亦因离散桶覆盖不足发生断崖坍缩（`238.87 ± 15.48 m`，预测坍缩至仅 `17` 个有效桶）。
2. **原型核读出的稀疏稳健与大批量天花板赤字**：与之相对，四开关全关的复值原型核基础锚点 `CPK-Base` 通过支持集余弦相似度 Nadaraya–Watson 插值叠加有界局部残差，将模型有效自由度与训练样本量解耦，从而在 `12.5%` 极稀疏工况（`bs=64`）稳居 `91.72 ± 8.78 m`；但在 `100%` 满样本与大批量（`bs=64`，每轮仅 `8–10` 次参数更新）条件下，纯标量回归在有限步数内对深层复残差特征流形的塑形较慢，使 `CPK-Base` 在 `100%` 下滞后于内部强参数化对照（双流 Conformer + LD）（`89.81 m` vs `84.22 m`，尤其在宽带 `Q4` 上落后达 `+16.05 m`）。

为在单一统一架构内兼得两类范式之长并在极稀疏区间隔离分布头负迁移，`CPK-Net` 设计了**样本量与核置信度双门控混合标签分布读出（`GHLD`）**：
- 以原型核读出分支 $\hat{\tilde{r}}_{\mathrm{proto}}$ 为常驻主基座（通过 $w_{\mathrm{ld}} \le 0.70\rho_{\mathrm{sup}}$ 保留至少 $30\%$ 融合权重）；
- 构造仅依赖有效训练样本数 $N_{\mathrm{tr}}$ 的**确定性训练样本量先验** $\rho_{\mathrm{sup}}(N_{\mathrm{tr}}) \in [0, 1]$，同步调控三条链路——前向融合权重上界、直通反向特征梯度缩放系数与分布辅助损失权重；
- 在样本充裕（$\rho_{\mathrm{sup}} > 0$）时，再由样本级的 5 维无梯度启发式核置信度指示向量 $\mathbf{g}_i$ 经无符号约束线性门控分配各查询点对参数化分布期望 $\hat{\tilde{r}}_{\mathrm{ld}}$ 的融合比例；当最稀疏档训练窗满足 $N_{\mathrm{tr}} \le 85$ 时，$\rho_{\mathrm{sup}} = 0$ 使当步融合权重 $w_{\mathrm{ld}}$、主干直通梯度与辅助损失系数同步归零，从预测输出与主干梯度层面隔离欠训分布头。

---

## 2. 数学形式化与理论性质分析

### 2.1 确定性训练样本量先验 $\rho_{\mathrm{sup}}(N_{\mathrm{tr}})$

在训练阶段初始化支持集记忆库 $\mathcal{M}$ 时，模型仅根据当前训练分区的实际有效样本数 $N_{\mathrm{tr}} = |\mathcal{M}|$ 确定性地计算标量先验 $\rho_{\mathrm{sup}}(N_{\mathrm{tr}})$，并作为持久模型状态固定保存至推理期：

$$
\rho_{\mathrm{sup}}(N_{\mathrm{tr}}) = \operatorname{clip}\!\left(\frac{\ln\!\bigl(\max(N_{\mathrm{tr}}, 1) / 85\bigr)}{\ln(480 / 85)},\; 0,\; 1\right)
$$

其中对数跨度常数 $\ln(480/85) \approx 1.73113$。该分段对数饱和律将训练样本规模划分为三个界限清晰的动力学区域：

1. **极稀疏硬静默区（$N_{\mathrm{tr}} \le 85$）**：$\rho_{\mathrm{sup}} = 0$。当 $K=64$ 个虚拟锚点平均每个锚点不足 $1.33$ 个训练窗支撑时，参数化分布头处于强欠定状态，硬静默保证 `GHLD` 在输出端与主干梯度端零介入。在 SwellEx-96 `S5` 五大评测象限的 `12.5%` 工况下，最稀疏档训练窗数 $N_{\mathrm{tr}} \in \{61, 71, 81\}$ 全部严格落于该静默区（注：模型检查点选择仍使用 `140` 或 `160` 个验证窗）。
2. **中等稀疏对数过渡区（$85 < N_{\mathrm{tr}} < 480$）**：样本量每翻一倍，$\rho_{\mathrm{sup}}$ 在未截断区平滑抬升 $\Delta \rho_{\mathrm{sup}} = \ln 2 / \ln(480/85) \approx 0.4004$，与有效锚点覆盖度随样本数倍增的对数信息增益相匹配。
3. **全量饱和区（$N_{\mathrm{tr}} \ge 480$）**：$\rho_{\mathrm{sup}} = 1$。在 `100%` 满样本下，平均每个虚拟锚点获得 $7.5\text{–}10.0$ 个训练窗支撑，分布头充分激活。

表 2-1 列出 SwellEx-96 `S5` 五大跨 CPA 评测象限（`Q1–Q5`）在四档时间抽稀密度下的精确训练样本数 $N_{\mathrm{tr}}$ 与对应的 $\rho_{\mathrm{sup}}(N_{\mathrm{tr}})$ 数值：

| 评测象限 | 载体与频带配置 | `100%`（步长 `1`）<br>$N_{\mathrm{tr}}$ / $\rho_{\mathrm{sup}}$ | `50%`（步长 `2`）<br>$N_{\mathrm{tr}}$ / $\rho_{\mathrm{sup}}$ | `25%`（步长 `4`）<br>$N_{\mathrm{tr}}$ / $\rho_{\mathrm{sup}}$ | `12.5%`（步长 `8`）<br>$N_{\mathrm{tr}}$ / $\rho_{\mathrm{sup}}$ |
| :---: | :--- | :---: | :---: | :---: | :---: |
| **`Q1`** | `SCM` 窄带正向（$F=22$，`1 s`） | `640` / **`1.0000`** | `321` / **`0.7676`** | `161` / **`0.3690`** | `81` / **`0.0000`** |
| **`Q2`** | `SCM` 窄带反向（$F=22$，`1 s`） | `560` / **`1.0000`** | `281` / **`0.6907`** | `141` / **`0.2924`** | `71` / **`0.0000`** |
| **`Q3`** | `SCM` 宽带正向（$F=64$，`9 s`） | `560` / **`1.0000`** | `281` / **`0.6907`** | `141` / **`0.2924`** | `71` / **`0.0000`** |
| **`Q4`** | `SCM` 宽带反向（$F=64$，`9 s`） | `480` / **`1.0000`** | `241` / **`0.6020`** | `121` / **`0.2040`** | `61` / **`0.0000`** |
| **`Q5`** | `RBD` 波束域正向（$F=22$，`1 s`） | `640` / **`1.0000`** | `321` / **`0.7676`** | `161` / **`0.3690`** | `81` / **`0.0000`** |

> [!IMPORTANT]
> **术语严谨性界定**：$\rho_{\mathrm{sup}}(N_{\mathrm{tr}})$ 仅是训练集全局样本量 $N_{\mathrm{tr}}$ 的确定性单调函数，与单个查询样本在嵌入流形中的局部邻域间距或核密度无关。在论文与答辩陈述中必须严格称其为**确定性训练样本量先验（deterministic training sample-size prior）**，而将查询点局部匹配状态的启发式指示职责明确归属于下节的 5 维门控输入向量 $\mathbf{g}_i$。

### 2.2 直通梯度缩放与分布编码子网

对于第 $i$ 个查询样本，首先拼接其校准后主干模态向量 $\tilde{\mathbf{h}}_i \in \mathbb{R}_{>0}^{64}$ 与（当 `CIPK` 启用时的）跨频条纹嵌入 $\mathbf{s}_i \in \mathbb{S}^{47}$，构成 `GHLD` 支路的原始输入向量 $\mathbf{f}_{\mathrm{raw}, i} \in \mathbb{R}^{d_{\mathrm{ld}}}$：

$$
\mathbf{f}_{\mathrm{raw}, i} = \begin{cases}
[\tilde{\mathbf{h}}_i^\top,\; \mathbf{s}_i^\top]^\top \in \mathbb{R}^{112}, & \mathbf{1}_{\mathrm{CIPK}} = 1, \\
\tilde{\mathbf{h}}_i \in \mathbb{R}^{64}, & \mathbf{1}_{\mathrm{CIPK}} = 0.
\end{cases}
$$

随后施加**直通梯度缩放（straight-through gradient scaling）**算子：

$$
\mathbf{f}_{\mathrm{scaled}, i} = \rho_{\mathrm{sup}}\,\mathbf{f}_{\mathrm{raw}, i} + (1 - \rho_{\mathrm{sup}})\,\operatorname{sg}(\mathbf{f}_{\mathrm{raw}, i})
$$

其中 $\operatorname{sg}(\cdot)$ 表示停止梯度算子（前向为恒等映射，反向雅可比矩阵为零）。

**命题 2.1（直通梯度缩放的前向恒等性与反向线性衰减）**。对于任意 $\rho_{\mathrm{sup}} \in [0, 1]$ 及任意光滑标量损失 $\mathcal{L}$：
1. **前向严格恒等**：$\mathbf{f}_{\mathrm{scaled}, i} \equiv \mathbf{f}_{\mathrm{raw}, i}$，特征幅值与统计分布不随 $\rho_{\mathrm{sup}}$ 缩小，避免层归一化前输入趋零引发数值退化；
2. **反向精确按 $\rho_{\mathrm{sup}}$ 线性缩放**：由链式法则及 $\partial \operatorname{sg}(\mathbf{f}_{\mathrm{raw}, i}) / \partial \mathbf{f}_{\mathrm{raw}, i} = \mathbf{0}$ 立即得

$$
\frac{\partial \mathcal{L}}{\partial \mathbf{f}_{\mathrm{raw}, i}} = \left(\rho_{\mathrm{sup}}\mathbf{I} + (1 - \rho_{\mathrm{sup}})\mathbf{0}\right) \frac{\partial \mathcal{L}}{\partial \mathbf{f}_{\mathrm{scaled}, i}} = \rho_{\mathrm{sup}}\,\frac{\partial \mathcal{L}}{\partial \mathbf{f}_{\mathrm{scaled}, i}}.
$$

特别地，当 $N_{\mathrm{tr}} \le 85$ 时 $\rho_{\mathrm{sup}} = 0$，当步的融合权重 $w_{\mathrm{ld}}$、经由直通路径回传至共享特征 $\mathbf{f}_{\mathrm{raw}, i}$ 的梯度系数以及分布辅助损失权重均同步归零，使主干流形不承受来自欠训离散分类头的反向扰动（需注意：在实现层面，`GHLD` 子网前向及其训练态随机失活、以及乘以零之前的 KL 散度求值仍照常执行，详见 §3.3）。

缩放后的特征经层归一化（LayerNorm）、线性变换（$d_{\mathrm{ld}} \to 64$）、SiLU 激活与概率 $0.15$ 的随机失活（Dropout）映射为 64 维隐表征 $\tilde{\mathbf{f}}_{\mathrm{ld}, i} \in \mathbb{R}^{64}$。表 2-2 汇总默认基础复通道宽度 $C = 16$ 下 `GHLD` 模块的逐层参数量分解：

| 子结构 | 映射维度与算子（`CIPK` 开启，$d_{\mathrm{ld}} = 112$） | 参数量（`CIPK` 开启） | 参数量（`CIPK` 关闭，$d_{\mathrm{ld}} = 64$） |
| :--- | :--- | ---: | ---: |
| 输入特征层归一化 | $\mathbb{R}^{d_{\mathrm{ld}}} \to \mathbb{R}^{d_{\mathrm{ld}}}$（缩放与偏置） | `224` | `128` |
| 非线性隐层投影 | $\mathbb{R}^{d_{\mathrm{ld}}} \to \mathbb{R}^{64}$（含偏置、SiLU、Dropout `0.15`） | `7,232` | `4,160` |
| 64 锚点分布线性头 | $\mathbb{R}^{64} \to \mathbb{R}^{64}$（含偏置） | `4,160` | `4,160` |
| 5 维置信度门控层 | $\mathbb{R}^{5} \to \mathbb{R}^{1}$（含偏置） | `6` | `6` |
| **`GHLD` 合计增量** | — | **`+11,622`** | **`+8,454`** |

### 2.3 $K=64$ 标准化虚拟锚点、单高斯软标签 KL 散度与连续期望读出

在仅由训练集统计量 $(\mu_r, \sigma_r)$ 定义的标准化连续距离轴上，预先布设 $K = 64$ 个等距固定虚拟锚点 $\mathbf{a} = [a_1, \dots, a_{64}]^\top$：

$$
a_k = -2.2 + \frac{4.4}{63}(k - 1), \qquad k = 1, \dots, 64, \qquad \Delta a = \frac{4.4}{63} \approx 0.06984
$$

隐表征 $\tilde{\mathbf{f}}_{\mathrm{ld}, i}$ 经线性投影生成对数几率 $\boldsymbol{\eta}_{\mathrm{ld}, i} = \mathbf{W}_{\mathrm{ld}} \tilde{\mathbf{f}}_{\mathrm{ld}, i} + \mathbf{b}_{\mathrm{ld}} \in \mathbb{R}^{64}$，经 Softmax 变换得到满足概率单纯形约束 $\Delta^{63}$ 的预测分布 $\mathbf{p}_{\mathrm{ld}, i}$，并输出其**连续期望读出（continuous expectation readout）**：

$$
p_{\mathrm{ld}, ik} = \frac{\exp(\eta_{\mathrm{ld}, ik})}{\sum_{m=1}^{64}\exp(\eta_{\mathrm{ld}, im})}, \qquad \hat{\tilde{r}}_{\mathrm{ld}, i} = \sum_{k=1}^{64} p_{\mathrm{ld}, ik}\, a_k \in [-2.2,\, +2.2]
$$

对于基于拖船轨迹的水平距离代理的标准化标签 $\tilde{r}_i = (r_i - \mu_r)/\sigma_r$，在锚点网格上构造带宽 $\sigma_{\mathrm{LD}} = 0.12$ 的**静态单高斯目标软标签分布** $\mathbf{q}_i \in \Delta^{63}$，并以批次平均前向 Kullback–Leibler（KL）散度度量分布差异：

$$
q_{ik} = \frac{\exp\!\left(-\dfrac{(\tilde{r}_i - a_k)^2}{2\sigma_{\mathrm{LD}}^2}\right)}{\sum_{m=1}^{64}\exp\!\left(-\dfrac{(\tilde{r}_i - a_m)^2}{2\sigma_{\mathrm{LD}}^2}\right)}, \qquad \mathcal{L}_{\mathrm{ld,kl}} = \frac{1}{B}\sum_{i=1}^{B} D_{\mathrm{KL}}\bigl(\mathbf{q}_i \,\|\, \mathbf{p}_{\mathrm{ld}, i}\bigr) = \frac{1}{B}\sum_{i=1}^{B}\sum_{k=1}^{64} q_{ik}\ln\frac{q_{ik}}{p_{\mathrm{ld}, ik}}
$$

**超参几何合理性与边缘偏差说明**：核宽与锚点步长之比满足 $\sigma_{\mathrm{LD}} / \Delta a \approx 1.718$，使得在**锚点网格内部区间**（远离 $\pm 2.2$ 端点处），有效概率质量（$\pm 2\sigma_{\mathrm{LD}}$）平滑覆盖约 $7$ 个相邻虚拟锚点，避免过窄核导致的稀疏锯齿梯度；然而在**锚点网格边缘附近**，经 $[-2.2, +2.2]$ 离散截断与重新归一化后的高斯目标分布仍存在向网格内部偏移的期望偏差。连续期望 $\sum_k p_{\mathrm{ld}, ik} a_k$ 消除了离散最大后验（$\arg\max$）读出固有的 $\pm \Delta a / 2$ 台阶量化误差；同时，联合损失中同步施加拐点阈值 $\beta_{\mathrm{hub}} = 0.5\text{ km}$ 的千米空间期望误差 $\operatorname{SmoothL1}_{0.5}(\hat{r}_{\mathrm{ld}, i}, r_i)$（其中 $\hat{r}_{\mathrm{ld}, i} = \sigma_r \hat{\tilde{r}}_{\mathrm{ld}, i} + \mu_r$），用以纠正纯 KL 散度对预测分布远端次峰尾偏的相对钝感。

### 2.4 5 维无梯度启发式核置信度门控与有界凸组合读出

即使在满样本区，各查询点在支持集流形中的局部几何可靠性仍存在差异。为此，`GHLD` 构造如下 5 维**完全阻断梯度**的**启发式门控输入向量**（习惯简称“核置信度”指示向量）$\mathbf{g}_i \in \mathbb{R}^5$：

$$
\mathbf{g}_i = \operatorname{sg}\!\Bigl(\bigl[\, s_{\max, i},\;\; 1 - H_{\mathrm{norm}, i},\;\; \mathbf{c}_{\mathrm{ind}, i}^\top \,\bigr]^\top\Bigr) \in \mathbb{R}^5
$$

各分量定义如下：
1. **最高方向支持相似度 $s_{\max, i} \in [-1, 1]$**：
   $$
   s_{\max, i} = \operatorname{clip}\!\left(\max_{j \in \mathcal{S}_{\mathrm{eff}}(i)} \langle \mathbf{z}_i,\, \mathbf{z}_j^{\mathrm{sup}} \rangle,\; -1,\; 1\right)
   $$
   其中训练态的有效支持集合 $\mathcal{S}_{\mathrm{eff}}(i)$ 在至少存在一个异标识候选槽位时排除同标识自匹配槽位（留一法 LOO 掩码），评估态则覆盖全部已同步有效支持原型。
2. **核注意力归一化确定性 $1 - H_{\mathrm{norm}, i} \in [0, 1]$**：记融合原型核经 Softmax 归一化后的注意力权重为 $w_{ij}$，有效支持槽位数 $m_{\mathrm{eff}, i} = \max(|\mathcal{S}_{\mathrm{eff}}(i)|, 2)$，则归一化香农熵为
   $$
   H_{\mathrm{norm}, i} = \operatorname{clip}\!\left(\frac{-\sum_{j \in \mathcal{S}_{\mathrm{eff}}(i)} w_{ij}\ln(w_{ij} + 10^{-8})}{\ln m_{\mathrm{eff}, i}},\; 0,\; 1\right)
   $$
   注意力越聚焦于少数近邻原型，$H_{\mathrm{norm}, i}$ 越小，确定性 $1 - H_{\mathrm{norm}, i}$ 越高。
3. **3 维无参数相干与能量描述符 $\mathbf{c}_{\mathrm{ind}, i} = [c_{\mathrm{eng}, i}, c_{\mathrm{spat}, i}, c_{\mathrm{freq}, i}]^\top \in \mathbb{R}^3$**：由空间滞后流首通道直接计算的对数能量、相邻空间滞后幅值比与相邻频点复相干度描述符，提供声学特征幅值与相干结构上下文。

阻断 $\mathbf{g}_i$ 的反向梯度可防止门控层通过梯度反向操纵相似度或注意力熵。经线性门控（参数 $\mathbf{w}_{\mathrm{gate}} \in \mathbb{R}^5$ 零初始化，偏置 $b_{\mathrm{gate}}$ 初始化为 $-0.5$）输出标量混合权重 $w_{\mathrm{ld}, i}$ 并执行最终凸组合：

$$
w_{\mathrm{ld}, i} = 0.70\,\rho_{\mathrm{sup}}(N_{\mathrm{tr}})\,\sigma\!\bigl(\mathbf{w}_{\mathrm{gate}}^\top \mathbf{g}_i + b_{\mathrm{gate}}\bigr) \in \bigl[0,\; 0.70\,\rho_{\mathrm{sup}}\bigr]
$$

$$
\hat{\tilde{r}}_i = (1 - w_{\mathrm{ld}, i})\,\hat{\tilde{r}}_{\mathrm{proto}, i} + w_{\mathrm{ld}, i}\,\hat{\tilde{r}}_{\mathrm{ld}, i}, \qquad \hat{r}_i = \sigma_r\,\hat{\tilde{r}}_i + \mu_r
$$

需特别明确：**线性门控权重 $\mathbf{w}_{\mathrm{gate}} \in \mathbb{R}^5$ 不施加任何符号约束**。因此，“核置信度”仅作为门控的启发式输入特征，较高的支持相似度 $s_{\max, i}$ 或较低的归一化熵 $H_{\mathrm{norm}, i}$ 在数学上并**不保证**产生更低的分布头权重 $w_{\mathrm{ld}, i}$，其实际响应方向完全由训练优化决定。

**代数边界与实测越界核验**：
- **保守平滑启步**：初始化时 $\mathbf{w}_{\mathrm{gate}}^{(0)} = \mathbf{0}, b_{\mathrm{gate}}^{(0)} = -0.5 \implies \sigma(-0.5) \approx 0.3775$，故初始融合权重 $w_{\mathrm{ld}}^{(0)} \approx 0.2643\,\rho_{\mathrm{sup}}$（满样本下约 `26.4%` 分布头 + `73.6%` 原型核），避免早期未收敛的分布头在输出端占主导；
- **逐层保守代数界（严格区分于支持集区间 $[r_{\min}, r_{\max}]$）**：
  1. **纯 Nadaraya–Watson 读出 $\hat{r}_{\mathrm{nw}}$** 是有效支持标签的凸组合，代数上严格满足 $\hat{r}_{\mathrm{nw}} \in [r_{\min},\, r_{\max}]$；
  2. **原型核支路 $\hat{r}_{\mathrm{proto}}$** 在 $\hat{r}_{\mathrm{nw}}$ 上叠加了有界局部残差 $0.60\,\sigma_r\tanh(\cdot)$，故其保守代数界扩张为 $[r_{\min} - 0.60\sigma_r,\; r_{\max} + 0.60\sigma_r]$；
  3. **启用 `GHLD` 后的最终预测 $\hat{r}$** 是 $\hat{r}_{\mathrm{proto}}$ 与分布期望 $\hat{r}_{\mathrm{ld}} \in [\mu_r - 2.2\sigma_r,\; \mu_r + 2.2\sigma_r]$ 的凸组合，因此其保守外包代数界须同时涵盖两支路的取值区间，即 $[\min(r_{\min} - 0.60\sigma_r,\, \mu_r - 2.2\sigma_r),\; \max(r_{\max} + 0.60\sigma_r,\, \mu_r + 2.2\sigma_r)]$。由此可知，硬上限 $0.70$ 为 $\hat{r}_{\mathrm{proto}}$ 保留至少 $30\%$ 权重虽然限制了分布头的占比，但**并不在代数上保证最终预测 $\hat{r}$ 必然留在训练支持区间 $[r_{\min}, r_{\max}]$ 之内**；
- **逐窗实测诊断账本**：在专题 08 导出的 `54` 份逐窗诊断 CSV 文件（合计 `40,300` 条预测记录，同一测试时窗可跨检查点重复）中，纯 NW 读出 $\hat{r}_{\mathrm{nw}}$ 零越界（`0 / 40,300`）；`22` 个完整 `CPK-Net`（Full）检查点合计 `16,300` 条记录的最终预测亦零越界（`0 / 16,300`）；但在消融检查点 `Q1 @ 12.5%, bs=16`（种子 `2026`，`w/o SC-BRN`，此时 $\rho_{\mathrm{sup}} = 0$，最终预测等于 $\hat{r}_{\mathrm{proto}}$）中观测到 **`3` 窗最终预测越界**，低于支持标签下界 `0.9071333408 km` 达 **`2.525–4.298 m`**（样本索引 `3`、`4`、`13` 的预测值分别为 `0.9028350115 km`、`0.9040983915 km`、`0.9046084881 km`）；
- **极稀疏融合权重归零**：当 $N_{\mathrm{tr}} \le 85$ 时 $\rho_{\mathrm{sup}} = 0 \implies w_{\mathrm{ld}, i} \equiv 0$，于是输出端 $\hat{\tilde{r}}_i \equiv \hat{\tilde{r}}_{\mathrm{proto}, i}$ 成立。

---

## 3. 白盒机理验证与适用边界（专题 06–09 全闭环）

联合专题 06（`bs=64` 120 槽 LOO 消融）、专题 08（`bs=16` 对称 105 槽 LOO 消融与 `522` 检查点纯推理分支探针）以及专题 09（全密度 `bs=16` 领域基线与逐槽因子导出），`GHLD` 呈现清晰的**批大小–样本密度响应规律**。定义分支融合净收益（正值表示混入 $\hat{r}_{\mathrm{ld}}$ 降低了最终误差，负值表示轻微拉高误差）：

$$
\Delta_{\mathrm{blend}} = \operatorname{MAE}(\hat{r}_{\mathrm{proto}}, r) - \operatorname{MAE}(\hat{r}, r)
$$

### 3.1 `bs=64 @ 100%`（`8–10 steps/epoch`）：大批量联合训练收益与分支拆解

在常规大批量 `bs=64` 下，`100%` 满样本每轮仅执行 `8–10` 次梯度更新（100 轮总计 `800–1,000` 步）。表 3-1 给出 `bs=64 @ 100%` 与 `bs=16 @ 100%` 的对称 LOO 消融结果（记 $\Delta\mathrm{MAE}_{\mathrm{LOO}} = \mathrm{MAE}(\text{w/o GHLD}) - \mathrm{MAE}(\text{Full})$，正值表示 `GHLD` 提供净降错收益；`mean ± SD` 反映同海试事件固定划分上的 3 种子波动）：

| 评测范围 / 象限 | `bs=64 @ 100%`<br>Full vs w/o `GHLD`（m） | `bs=64` 剥离效应<br>$\Delta\mathrm{MAE}_{\mathrm{LOO}}$（m） | `bs=16 @ 100%`<br>Full vs w/o `GHLD`（m） | `bs=16` 剥离效应<br>$\Delta\mathrm{MAE}_{\mathrm{LOO}}$（m） | 批大小反转幅度<br>$\Delta\mathrm{LOO}_{16-64}$（m） |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **`SCM Q1–Q4`** | `82.76 ± 1.88` vs `88.32 ± 2.58` | **`+5.56 ± 0.83`** | `80.17 ± 0.66` vs **`77.36 ± 1.39`** | **`-2.82 ± 0.81`** | **`-8.37`** |
| **`All Q1–Q5`** | `85.99 ± 2.17` vs `91.31 ± 2.55` | **`+5.32 ± 0.44`** | `83.22 ± 1.12` vs **`80.44 ± 2.06`** | **`-2.78 ± 1.67`** | **`-8.09`** |
| `Q1`（窄带正向） | `91.81` vs `92.91` | `+1.11 ± 2.61` | `90.51` vs `87.33` | `-3.18` | `-4.29` |
| `Q2`（窄带反向） | `111.33` vs `114.65` | `+3.32 ± 2.18` | `106.91` vs `103.86` | `-3.05` | `-6.37` |
| `Q3`（宽带正向） | `73.04` vs `74.06` | `+1.03 ± 3.02` | `70.17` vs `65.04` | `-5.14` | `-6.17` |
| `Q4`（宽带反向） | `54.87` vs `71.63` | **`+16.77 ± 6.92`** | `53.10` vs `53.20` | `+0.10` | `-16.67` |
| `Q5`（`RBD` 正向） | `98.93` vs `103.29` | **`+4.35 ± 1.66`** | `95.39` vs `92.78` | `-2.61` | `-6.96` |

在 `bs=64 @ 100%` 下，`GHLD` 在**全部五个象限一致呈现正均值收益**（`SCM Q1–Q4` **`+5.56 ± 0.83 m`**、`All Q1–Q5` **`+5.32 ± 0.44 m`**），其中宽带反向 `Q4` 的剥离恶化高达 **`+16.77 ± 6.92 m`**（`54.87 -> 71.63 m`）。结合专题 08 纯推理探针可见：在 `bs=64 @ 100%` 的 `SCM Q1–Q4` 宏平均中，完整 `CPK-Net`（Full）的原型支路 MAE 为 **`81.80 m`**，最终融合输出为 **`82.76 m`**（即在同一检查点上混入分布头反而使误差增加 **`+0.96 m`**，$\Delta_{\mathrm{blend}} = -0.96\text{ m}$，此时伴随分布头自身读出 MAE 为 `87.44 m`；仅 `Q4` 上 $\hat{r}_{\mathrm{proto}} = 55.73\text{ m}$、$\hat{r}_{\mathrm{ld}} = 55.61\text{ m}$、$\Delta_{\mathrm{blend}} = +0.86\text{ m}$），而去掉 `GHLD` 重新训练的模型停留在 **`88.32 m`**。这组数据表明：**在 `bs=64` 联合训练设置下学得的原型支路本身表现更优（`81.80 m` vs `88.32 m`），而同一检查点上的输出融合整体上反而增加了 `0.96 m`**。一种**与上述观察一致的假说**是：在 `bs=64` 较低更新步数下，高斯软标签 KL 散度与期望监督经直通路径反传至共享特征可能提供了有益的多任务表征正则与收敛助力；但需明确，改变批大小同时变动了优化步数、批内 `RnC` 配对结构、尾批形态与归一化统计量，在缺乏仅变动 KL 项或匹配梯度步数的专门对照实验之前，不能将“KL 加速收敛”表述为已证实的因果机制。

### 3.2 `bs=16 @ 100%`（`30–40 steps/epoch`）：反转现象与分支输出拆解

当批大小减至 `bs=16`（优化步数增至 `3,000–4,000` 步）时，表 3-1 揭示了一个必须诚实阐明的**反转现象**：剥离 `GHLD` 后，`CPK-Net (w/o GHLD)` 在 `SCM Q1–Q4` 上进一步降至 **`77.36 ± 1.39 m`**（优于完整版 `80.17 ± 0.66 m` 达 **`-2.82 ± 0.81 m`**），在 `All Q1–Q5` 上降至 **`80.44 ± 2.06 m`**（优于完整版 `83.22 ± 1.12 m` 达 **`-2.78 ± 1.67 m`**）。

专题 08 对完整 `CPK-Net`（`bs=16 @ 100%`）执行逐支路解耦（表 3-2），展示了这一 `-2.82 m` 反转在输出分支层面的微观表现：

| 象限 / 汇总域（`bs=16 @ 100%`, Full） | 主原型支路<br>$\operatorname{MAE}(\hat{r}_{\mathrm{proto}}, r)$（m） | 伴随分布支路<br>$\operatorname{MAE}(\hat{r}_{\mathrm{ld}}, r)$（m） | 融合后最终<br>$\operatorname{MAE}(\hat{r}, r)$（m） | 融合净收益<br>$\Delta_{\mathrm{blend}}$（m） | 分支误差对比 |
| :--- | :---: | :---: | :---: | :---: | :--- |
| `Q1`（窄带正向） | `88.42` | `96.63` | `90.51` | `-2.09` | 原型支路显著优于分布头（高 `+8.21 m`） |
| `Q2`（窄带反向） | `105.94` | `110.09` | `106.91` | `-0.97` | 原型支路略优，混合轻度拖累 |
| `Q3`（宽带正向） | `68.48` | `76.89` | `70.17` | `-1.69` | 原型支路显著优于分布头（高 `+8.41 m`） |
| **`Q4`（宽带反向）** | `55.41` | **`50.11`** | **`53.10`** | **`+2.32`** | **唯一分布头显著优于原型（`-5.30 m`）的象限** |
| `Q5`（`RBD` 正向） | `93.40` | `101.31` | `95.39` | `-1.99` | 原型支路显著优于分布头（高 `+7.91 m`） |
| **`SCM Q1–Q4`** | **`79.56`** | `83.43` | `80.17` | `-0.61` | 四象限正负部分抵消；无 `GHLD` 重训达 `77.36 m` |
| **`All Q1–Q5`** | **`82.33`** | `87.01` | `83.22` | `-0.89` | 无 `GHLD` 重训达 `80.44 m` |

分支探针结果呈现三项清晰观察：
1. 在 `bs=16 @ 100%` 下，完整模型内主原型支路 $\hat{r}_{\mathrm{proto}}$ 的 `SCM Q1–Q4` MAE 为 `79.56 m`，低于伴随分布头（`83.43 m`），而完全移除 `GHLD` 重训可达 `77.36 m`；一种**与观察一致的假说**是：在 `bs=16` 更多更新步数及对应批内配置下，原型核主支路已不再需要 `GHLD` 的辅助正则即可收敛至更低误差，并行保留 `GHLD` 反而引入了输出端融合拖累与潜在多任务竞争（鉴于批大小同步改变优化步数、批内 `RnC` 配对、尾批与归一化统计量且缺少步数匹配/仅 KL 对照，该解释保留为假说而非因果定论）；
2. 唯独在宽带多模跨 CPA 反向象限 `Q4` 上，连续期望分布头 $\hat{r}_{\mathrm{ld}}$ 以 **`50.11 m`** 显著优于主原型支路的 `55.41 m`（产生 **`+2.32 m`** 融合净增益；专题 09 对 `Q4 @ 100%, bs=16` 代表性检查点的逐样本导出亦显示门控权重稳定在 $w_{\mathrm{ld}} \in [0.2512, 0.2518]$）；
3. 而在其余四个象限（`Q1 / Q2 / Q3 / Q5`）上，分布头的自身 MAE 均高于主原型支路（高 `4.15–8.41 m`），满样本 $\rho_{\mathrm{sup}} = 1.0$ 下约 `25.5%` 的融合权重在输出端引入了 `-0.97` 至 `-2.09 m` 的轻微拖累。

### 3.3 `25%` 临界过渡区与 `12.5%` 极稀疏静默保护

1. **`25%` 半开启过渡区与 `SC-BRN` 的协同观测**：在 `Q4 @ 25%`（$N_{\mathrm{tr}} = 121$，$\rho_{\mathrm{sup}} = 0.2040$，$w_{\mathrm{ld}} \approx 0.052$）下，若批大小为 `bs=64`（仅 `2 steps/epoch`），伴随分布头误差高达 `262.16 m`（产生 $\Delta_{\mathrm{blend}} = -8.23\text{ m}$ 拖累）；切换至 `bs=16`（`8 steps/epoch`）并联合 `SC-BRN` 后，$\hat{r}_{\mathrm{ld}}$ MAE 降至 **`85.55 m`**（拖累缩至 `-0.65 m`）。按恒等式 $\mathrm{MAE}(\hat{r}, r) = \mathrm{MAE}(\hat{r}_{\mathrm{proto}}, r) - \Delta_{\mathrm{blend}}$ 作算术拆分，融合拖累差值（`-2.43 m`）占 `Q4 @ 25%` 交互项 $I_{\mathrm{MAE}} = -8.47 \pm 4.12\text{ m}$（3/3 种子同向，双侧 $p = 0.071$）的 **`28.7%`**（未舍入单元均值比为 `28.78%`，详见 [08. 机制 ④ `SC-BRN`](08-module-batch-renorm.md)）。
2. **`12.5%` 极稀疏静默保护与 $\rho_{\mathrm{sup}} = 0$ 执行细节**：在全部 `Q1–Q5 @ 12.5%`（最稀疏档训练窗 $N_{\mathrm{tr}} \in \{61, 71, 81\} \le 85$）上，$\rho_{\mathrm{sup}} = 0.0000$ 使当步融合权重 $w_{\mathrm{ld}}$、经由直通路径回传至主干的梯度系数以及分布辅助损失系数均归零。内部探针显示，此时被隔离的潜伏分布头若强行输出，其 MAE 将高达 **`320.0–334.8 m`**，`GHLD` 的对数零点静默机制有效阻断了该误差进入最终输出与主干梯度。需严谨说明的是：**$\rho_{\mathrm{sup}} = 0$ 仅将当步的融合权重与辅助损失系数乘零，但 `GHLD` 分布子网的前向计算（含训练态 `Dropout(0.15)`）仍在每步照常执行，且损失计算仍会先对 KL 散度求值再乘以 `0`**。因此，`12.5%` 消融中 Full 与 `w/o GHLD` 重训之间观测到的差值（`bs=16` 下 `+0.22 ± 3.69 m`、`bs=64` 下 `+2.43 ± 7.86 m`）**不能唯一归因于初始化阶段的随机数消耗**，亦不能仅依据 $\rho_{\mathrm{sup}} = 0$ 的数学公式宣称两者的训练优化轨迹逐位一致（实际同时涉及初始化随机状态偏移、每步 `Dropout` 随机数消耗及浮点执行细节差异）。
3. **跨窗对照中的 $\rho_{\mathrm{sup}}$ 匹配说明**：专题 08 §5.5 的同航段跨窗对照中，仅 `100%` 与 `12.5%` 两端精确满足 $\Delta\rho_{\mathrm{sup}} = 0.0$（中间 `50% / 25%` 同航段对照因 `s9` 窗口切分改变训练窗数而存在 $\Delta\rho_{\mathrm{sup}} \neq 0$）；在端点 $\rho_{\mathrm{sup}}$ 恒定甚至为零的条件下，`f64 SCM` 长窗多快拍（`9 s`）相对短窗（`1 s`）的 `-20.54` 至 `-51.52 m` 误差降低依然成立，伴随输入频域相干度提升 $\Delta c_{\mathrm{freq}} = +0.1479$（满样本下门控 Sigmoid 值变化 `+0.0163`），排除了仅由 $\rho_{\mathrm{sup}}$ 阈值差异导致的单因素解释（不过 `s9` 同时改变验证隔离带、训练窗数、更新步数与频点子集）。

---

## 4. 与既有文献的本质差异对照与规范参考文献

### 4.1 与 Geng (2016) 及 Ge et al. (2022) 的本质差异对照

`GHLD` 汲取了通用标签分布学习（LDL）将单值监督转化为概率单纯形平滑分布的思想，但在训练范式、锚点空间、监督动力学与读出结构上与既有文献存在严格本质区分（表 4-1）：

| 对比维度 | Geng (2016) 通用 LDL 框架 | Ge et al. (2022) 水声测距 LD-TL 框架 | 本工作 `CPK-Net` 机制 ③（`GHLD`） |
| :--- | :--- | :--- | :--- |
| **任务与训练范式** | 监督标签分布学习（最大熵模型 / BP 神经网络，单阶段） | 两阶段迁移学习：海量 `KRAKEN` 简正波仿真源域预训练 + 少量实测微调（Sec. II.A, Fig. 1） | **单阶段目标海试从头训练**，不依赖物理仿真预训练库或源–目标域迁移 |
| **标签 / 锚点空间定义** | 离散预定义标签集合 $\{y_1, \dots, y_c\}$ | 数据集真实离散 GPS 距离观测点作为 $J=165$ 个分类类别（Sec. III.A, p. 4143） | 仅由训练集拟合的**标准化连续距离空间 $[-2.2, +2.2]$ 上 $K=64$ 个固定虚拟锚点**（标签为基于拖船轨迹的水平距离代理），与测试集轨迹坐标解耦 |
| **高斯带宽设定** | 任务相关邻域描述度分布（如年龄估计 `IIS-LLD`） | 物理距离空间固定标准差 $\sigma = 0.04\text{ km}$（Sec. II.C.1, Eq. (5), p. 4142；Sec. III.B, p. 4145） | 标准化空间无量纲带宽 $\sigma_{\mathrm{LD}} = 0.12$（等效 $0.12\,\sigma_r\text{ km}$，$\sigma_{\mathrm{LD}}/\Delta a \approx 1.718$） |
| **目标分布演化机制** | 静态给定真实描述度分布 $D_i$ | 跨轮次动态标签平滑更新：在相对误差容限 $\varepsilon=0.1$ 内按 $\alpha=0.5$ 混合历史标签与模型预测（Eqs. (11)–(12), pp. 4142–4143） | **静态单高斯软标签**：每个样本的分布目标 $\mathbf{q}_i$ 始终由其固定标准化距离代理 $\tilde{r}_i$ 唯一确定，不执行跨轮次自举标签更新 |
| **距离读出算子** | 预测整个描述度向量 $\hat{D}$ | 离散最大后验（MAP）跳变读出 $\hat{r}_m = \arg\max_{r(j)} \hat{p}_m(r(j))$（Eqs. (10), (13), pp. 4142–4143） | **连续概率期望读出** $\hat{\tilde{r}}_{\mathrm{ld}} = \sum_{k=1}^{64} p_{\mathrm{ld},k} a_k$，消除离散锚点量化台阶误差 |
| **在架构中的地位与稀疏保护** | 作为唯一输出头（KL 散度 Eq. (1) 或平方误差） | 作为 1D-CNN 唯一分类输出头与交叉熵目标（Eq. (9)） | 作为**原型核读出的受控伴随支路**，受确定性样本量先验 $\rho_{\mathrm{sup}}$（直通梯度缩放 + 硬静默）与 5 维无符号约束启发式门控 $w_{\mathrm{ld}} \in [0, 0.70\rho_{\mathrm{sup}}]$ 双重调控 |

### 4.2 规范参考文献

1. **Geng, X.** (2016). Label distribution learning. *IEEE Transactions on Knowledge and Data Engineering*, 28(7), 1734–1748 (preprint `arXiv:1408.6027v2`, pp. 1–14). 本地预印本：[Label Distribution Learning.pdf](<../papers_reference/architecture_papers/Label Distribution Learning.pdf>)（参见 Section 1, pp. 1–3；Section 3, Eqs. (1)–(3), p. 4；Section 4.2–4.3, Eqs. (5)–(7), pp. 4–6；Section 5.1, Fig. 3, pp. 6–7）。
2. **Ge, F.-X., Bai, Y., Li, M., Zhu, G., & Yin, J.** (2022). Label distribution-guided transfer learning for underwater source localization. *The Journal of the Acoustical Society of America*, 151(6), 4140–4149. DOI: `10.1121/10.0011741`. 本地原文：[Label distribution-guided transfer learning for underwater source localization.pdf](<../papers_reference/architecture_papers/Label distribution-guided transfer learning for underwater source localization.pdf>)（参见 Section I–II.C, Fig. 1, Eqs. (4)–(13), pp. 4140–4143；Section III.A–B, Table II, pp. 4143–4146）。
3. **Snell, J., Swersky, K., & Zemel, R.** (2017). Prototypical networks for few-shot learning. *Advances in Neural Information Processing Systems (NeurIPS)*, 30, `arXiv:1703.05175`. 本地原文：[Prototypical Networks for Few-shot Learning.pdf](<../papers_reference/architecture_papers/Prototypical Networks for Few-shot Learning.pdf>)。
4. **Vinyals, O., Blundell, C., Lillicrap, T., Kavukcuoglu, K., & Wierstra, D.** (2016). Matching networks for one shot learning. *Advances in Neural Information Processing Systems (NeurIPS)*, 29, `arXiv:1606.04080`. 本地原文：[Matching Networks for One Shot Learning.pdf](<../papers_reference/architecture_papers/Matching Networks for One Shot Learning.pdf>)。

---

实现源码、变量名与审计账本映射见 [工程实现与审计溯源总表](traceability.md)。
