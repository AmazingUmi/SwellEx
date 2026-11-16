# 07. 支持集密度门控混合标签分布读出、联合损失与四开关退化体系

> **对应模块**：`ComplexBridgeProtoNet` 模块三（`use_hybrid_ld_readout`）、整网 7 项联合训练目标 `compute_loss` 及四开关正交退化体系  
> **核心源码**：[`complex_bridge_proto_net.py`](../../scripts/network_training/neural/models/complex_bridge_proto_net.py)、[`heads.py`](../../scripts/network_training/neural/models/heads.py)、[`configs.py`](../../scripts/network_training/neural/models/configs.py)、[`training.py`](../../scripts/network_training/neural/training.py)  
> **实证基准**：[专题六实验报告](../report/06-bridge-proto-sota-report.md)（1,514 槽统一审计账本）及 [`bproto_ablation.md`](../../output/data/topic06-bridge-sota-summary/bproto_ablation.md)

---

## 1. 设计动机：全量密集区与极稀疏区之间的读出张力

在前序专题三至专题五的跨 CPA 测距实验中，两类代表性读出机制呈现出鲜明的互补与对立关系（见[专题六报告第 1.1 节](../report/06-bridge-proto-sota-report.md#11-前序-1244-槽位揭示的四大结构性瓶颈)）：

1. **参数化高斯标签分布读出（`ComplexFreqConformerLD`）的“全量优势与稀疏崩塌”**：将连续距离回归转换为 $K=64$ 个离散高斯锚点上的软标签分布预测，并通过概率期望输出连续距离，能够在大样本密集区精细刻画多峰后验并抑制边界外推震荡（`100%` 下 `All Q1–Q5` 曾达到 `84.02 ± 3.01 m`，其中宽带 `Q4` 为 `62.42 ± 5.66 m`、波束域 `Q5` 为 `83.22 ± 5.03 m`）。然而，当训练样本抽稀至 `12.5%`（$N_{\text{train}} \in \{61, 71, 81\}$ 窗）时，线性分类头 `Linear(64, 64)` 的大量离散桶处于**梯度饥饿（gradient starvation）**状态，在 `bs=64` 下导致 `SCM Q1–Q4` 测试 MAE 急剧恶化至 `195.37 ± 18.50 m`。
2. **非参数原型核读出（`Bridge A`）的“稀疏稳健与全量赤字”**：基于支持集余弦注意力核的 Nadaraya–Watson 插值配合有界标量线性残差（`residual_head`），使模型容量与样本密度解耦，在 `12.5%` 极小样本下稳居跨象限基座榜首（`91.72 ± 8.78 m`）；但在 `100%` 满样本下，由于纯标量线性残差缺乏概率分布期望对局部曲率的平滑去偏能力，`Bridge A` 在 `SCM Q1–Q4`（`89.81 m`）与 `Q4`（`78.47 m`）上显著落后于 `ComplexFreqConformerLD`。

为打破“高密度最优与低密度稳健不可兼得”的瓶颈，[`ComplexBridgeProtoNet`](../../scripts/network_training/neural/models/complex_bridge_proto_net.py#L353-L1483) 在保留非参数原型核读出 $\hat{y}_{\text{proto}}$ 为基座的前提下，设计了**支持集密度先验 $\rho_{\text{sup}}$ 与核置信度双门控混合标签分布读出**（`use_hybrid_ld_readout`）：
- 当支持集密集（`100%` 满样本，$\rho_{\text{sup}} = 1.0$）时，激活 $K=64$ 高斯软标签头 $\hat{y}_{\text{ld,norm}}$ 并依据原型核匹配置信度动态分担预测权重，释放参数化分布在宽带多模场景的精细去偏能力；
- 随着训练窗口数量 $N_{\text{train}}$ 下降，$\rho_{\text{sup}}$ 对数平滑衰减，同时对特征反向传播施加**直通梯度缩放（straight-through gradient scaling）**并按比例压低混合权重上限与 `LD` 辅助损失权重；
- 当 $N_{\text{train}} \le 85$（覆盖 `Q1–Q5` 全部 `12.5%` 极稀疏工况）时，$\rho_{\text{sup}} = 0.0$ 在数学上彻底静默 `LD` 读出混合、特征梯度回传与辅助损失，使网络自动无缝退化至纯非参数原型核读出，从根本上杜绝稀疏桶塌缩。

---

## 2. 理论渊源与原文对比：Geng (2016) 与 Ge et al. (2022)

### 2.1 原论文核心理论脉络

1. **Geng (2016) 通用标签分布学习（LDL）框架**（[Label Distribution Learning.pdf](<../papers_reference/architecture_papers/Label Distribution Learning.pdf>)，*IEEE TKDE*, `arXiv:1408.6027v2`）：
   - **描述度与分布约束**（Section 1, pp. 1–3）：不同于单标签学习（SLL）与多标签学习（MLL）仅回答“哪些标签描述实例”，LDL 为每个可能标签 $y$ 分配实值描述度 $d_x^y \in [0, 1]$，满足概率单纯形完备性约束 $\sum_y d_x^y = 1$，从而定量刻画“各标签对实例的相对重要程度”。
   - **KL 散度优化目标**（Section 3, Eq. (1), p. 4）：在参数化条件分布模型 $p(y|x;\boldsymbol{\theta})$ 下，通过最小化真实分布 $D_i = \{d_{x_i}^{y_1},\dots,d_{x_i}^{y_c}\}$ 与预测分布之间的 Kullback–Leibler 散度求解最优参数（并证明 SLL 的 Eq. (2) 与 MLL 的 Eq. (3) 均为其特例）：
     $$\boldsymbol{\theta}^* = \arg\min_{\boldsymbol{\theta}} \sum_i \sum_j \left( d_{x_i}^{y_j} \ln \frac{d_{x_i}^{y_j}}{p(y_j|x_i;\boldsymbol{\theta})} \right) = \arg\max_{\boldsymbol{\theta}} \sum_i \sum_j d_{x_i}^{y_j} \ln p(y_j|x_i;\boldsymbol{\theta})$$
   - **神经网络输出适配与邻近分布构建**：Section 4.2（Eq. (5), p. 5）的 `AA-BP` 算法采用 Softmax 输出层 $z_j = \exp(\eta_j) / \sum_{k=1}^c \exp(\eta_k)$ 满足单纯形约束（注：原论文 `AA-BP` 优化平方和误差，而 Section 4.3 `SA-IIS` / `SA-BFGS` 基于最大熵模型 Eq. (6) 直接优化 KL 目标 Eq. (7)）；Section 4.3（p. 5）进一步指出在人脸年龄估计（`IIS-LLD`）等样本稀疏场景下，通过在真实值及其相邻标签上构造渐减描述度分布，可使单个样本同时贡献于邻近标签的学习；Section 5.1（Fig. 3, pp. 6–7）将 KL 散度 $Dis_4(D, \hat{D}) = \sum_{j=1}^c d_j \ln(d_j / \hat{d}_j)$ 确立为六类代表性分布度量之一。

2. **Ge et al. (2022) 水声测距标签分布迁移学习（LD-TL）**（[Label distribution-guided transfer learning for underwater source localization.pdf](<../papers_reference/architecture_papers/Label distribution-guided transfer learning for underwater source localization.pdf>)，*J. Acoust. Soc. Am.*, 151(6), pp. 4140–4149）：
   - **两阶段迁移框架与数据形式**（Section I & II.A–B, pp. 4140–4141, Fig. 1, Eqs. (1)–(3)）：先利用 `KRAKEN` 简正波模型生成海量仿真声场数据预训练一维卷积神经网络（1D-CNN），再用极少量实测数据微调；实验验证在 SwellEx-96 `S5` 事件上进行（Section III.A, p. 4143：21 阵元 VLA、9 个导频频点、$1\text{ s}$ 滑窗、共 $3300$ 样本，划分为 $2970$ 训练与 $330$ 测试，对应 $J=165$ 个离散 GPS 距离类）。
   - **环境不确定性高斯标签分布构造**（Section II.C.1, pp. 4141–4142, Eqs. (4)–(7)）：针对 one-hot 编码 Eq. (4) 对邻近距离样本过度自信的缺陷，依据中心极限定理用高斯函数建模环境不确定性引起的测距分布：
     $$p(c_j^{(i)}) = \frac{1}{\sqrt{2\pi}\sigma}\exp\!\left(-\frac{(r(j) - r(i))^2}{2\sigma^2}\right), \qquad \bar{p}(c_j^{(i)}) = \frac{p(c_j^{(i)})}{\sum_{j=1}^J p(c_j^{(i)})}$$
     其中实测实验取 $\sigma = 0.04\text{ km}$（Section III.B, p. 4145），并从贝叶斯后验概率视角 Eq. (7) 给出理论解释。
   - **交叉熵训练、动态标签更新与 $\arg\max$ 读出**（Section II.C.2–4, pp. 4142–4143, Eqs. (8)–(13)）：采用 Softmax 概率输出 Eq. (8) 与交叉熵损失 $H = -\sum_{n=1}^N \sum_{j=1}^J \bar{p}_n(c_j^{(i)})\log\hat{p}_n(c_j^{(i)})$（Eq. (9)）；并在训练过程中按 Eq. (11) 执行**跨轮次动态标签平滑更新**（当训练预测 $\hat{r}_n$ 落在真实距离相对误差区间 $r(i)\times [1-\varepsilon, 1+\varepsilon]$ 内时，以平滑系数 $\alpha$ 混合旧分布与模型预测分布 $[\bar{p}_n]_{ep+1} = \alpha[\bar{p}_n]_{ep} + (1-\alpha)[\hat{p}_n]_{ep}$ 并经 Eq. (12) 重新归一化，实验中 $\alpha=0.5, \varepsilon=0.1$）；最终通过离散类最大后验 $\hat{r}_m = \arg\max_{r(j)} \hat{p}_m(r(j))$（Eqs. (10), (13)）输出估计距离。

### 2.2 原论文机制与本项目实现的本质差异

必须严格区分 Geng (2016) / Ge et al. (2022) 原论文机制与本项目 [`GaussianLabelDistributionHead`](../../scripts/network_training/neural/models/heads.py#L352-L400) 及 `ComplexBridgeProtoNet` 混合读出头之间的工程与数学边界（见 [`heads.py#L1-L6`](../../scripts/network_training/neural/models/heads.py#L1-L6) 与 [`heads.py#L352-L360`](../../scripts/network_training/neural/models/heads.py#L352-L360) 文档契约）：

| 对比维度 | Geng (2016) / Ge et al. (2022) 原论文机制 | 本项目 `GaussianLabelDistributionHead` + `ComplexBridgeProtoNet` |
| :--- | :--- | :--- |
| **训练范式与阶段** | Ge et al. (2022) 采用“海量 `KRAKEN` 仿真源域预训练 + 少量实测目标域微调”两阶段迁移学习（Section II.A, Fig. 1） | 单阶段仅在目标海试 `periodic_blocked` 训练集上从头训练，不依赖仿真预训练库或域迁移（专题二另有独立 `LD_Paper` 对照研究） |
| **类别/锚点空间** | Ge et al. (2022) 直接使用数据集中的 $J=165$ 个离散 GPS 距离观测点作为分类类别（Section III.A, p. 4143） | 定义在**仅由训练集拟合的标准化连续距离空间** $[-2.2, +2.2]$ 上均匀分布的 $K=64$ 个固定虚拟锚点，与测试集真实 GPS 离散坐标完全解耦 |
| **高斯带宽 $\sigma$ 定义** | Ge et al. (2022) Eq. (5) 在物理空间设定固定标准差 $\sigma = 0.04\text{ km}$（Section III.B, p. 4145） | 设定为标准化空间无量纲带宽 $\sigma_{\text{LD}} = 0.12$（`heads.py` 通用类默认 `0.10`，`ComplexBridgeProtoNet` 与 `ComplexFreqConformerLD` 均显式传参 `0.12`），对应物理带宽为 $0.12\,\sigma_y\text{ km}$ |
| **标签监督形式** | Ge et al. (2022) Eq. (11)–(12) 在训练每个 epoch 结束后依据预测精度动态混合模型输出以更新目标分布 | **静态单高斯软标签**：每个样本的目标分布 $q$ 始终由其固定标准化真值 $y_{\text{norm}}$ 经归一化高斯核确定，**不执行**跨 epoch 动态标签更新 |
| **距离读出方式** | Ge et al. (2022) Eq. (10), (13) 采用离散极大似然/MAP $\hat{r}_m = \arg\max_{r(j)} \hat{p}_m(r(j))$ | **连续期望读出**：$\hat{y}_{\text{ld,norm}} = \sum_{k=1}^{64} p_{\text{ld},k} a_k$，消除离散锚点间距（$\Delta a \approx 0.07\,\sigma_y$）带来的量化台阶误差 |
| **在网络中的角色** | 作为独立主干网络（1D-CNN）的唯一输出头及主要交叉熵目标（Eq. (9)） | 作为**辅助条件分支**，通过支持集密度先验 $\rho_{\text{sup}}$、直通梯度缩放与 5 维核置信度门控 $w_{\text{ld}}$，与非参数原型核读出 $\hat{y}_{\text{proto}}$ 凸组合融合 |

---

## 3. 模块三数学形式化与源码逐行对齐

启用 `use_hybrid_ld_readout = True`（配置字段 `bproto_hybrid_ld_readout`）时，模块三在 [`ComplexBridgeProtoNet.__init__`](../../scripts/network_training/neural/models/complex_bridge_proto_net.py#L510-L532) 中实例化 `ld_feat_norm`、`ld_mlp`、`ld_head` 与 `ld_gate` 四个子模块，并在 [`configure_training`](../../scripts/network_training/neural/models/complex_bridge_proto_net.py#L552-L616) 及 [`_query_support_readout`](../../scripts/network_training/neural/models/complex_bridge_proto_net.py#L1038-L1071) 中执行以下四级计算。

### 3.1 支持集密度先验 $\rho_{\text{sup}}$

在 [`configure_training`](../../scripts/network_training/neural/models/complex_bridge_proto_net.py#L552-L616) 初始化训练分区支持集时，模型仅依据当前训练集实际样本数 $N_{\text{train}}$ 计算确定性标量**支持集密度先验（support density prior）** [`_compute_rho_sup`](../../scripts/network_training/neural/models/complex_bridge_proto_net.py#L547-L550)，并写入持久非可训练缓冲区 `self.rho_sup`（[`#L541`](../../scripts/network_training/neural/models/complex_bridge_proto_net.py#L541), [`#L613`](../../scripts/network_training/neural/models/complex_bridge_proto_net.py#L613)）：

$$\rho_{\text{sup}}(N_{\text{train}}) = \operatorname{clip}\!\left(\frac{\ln\!\bigl(\max(N_{\text{train}}, 1) / 85.0\bigr)}{\ln(480.0 / 85.0)},\; 0.0,\; 1.0\right)$$

其中对数底比 $\ln(480.0 / 85.0) \approx 1.73114$。该分段对数饱和调度律具有明确边界性质：
- **极稀疏硬静默区（$N_{\text{train}} \le 85$）**：$\rho_{\text{sup}} = 0.0$。在 SwellEx-96 `S5` `12.5%`（`stride = 8`）全五象限工况下，$N_{\text{train}} \in \{61, 71, 81\}$ 均严格满足 $\le 85$，确保 `LD` 头对任何极稀疏工况均零注入。
- **中等稀疏对数过渡区（$85 < N_{\text{train}} < 480$）**：随样本数量倍增按等比对数规律平滑抬升（每次训练窗数翻倍，原始未截断值约增加 $\ln 2 / \ln(480/85) \approx 0.4004$），使 `LD` 权重随每个锚点附近可用支撑窗密度增加而渐进增强。
- **全量饱和区（$N_{\text{train}} \ge 480$）**：$\rho_{\text{sup}} = 1.0$。在 `100%` 全量密度下，$N_{\text{train}} \in \{480, 560, 640\}$ 全部达到饱和上限 $1.0$。

表 3-1 汇总了专题六统一审计账本 [`slot_metrics.csv`](../../output/data/topic06-bridge-sota-summary/slot_metrics.csv) 中 `Q1–Q5` 各象限在四档抽稀密度下的实际训练窗数及对应的精确 $\rho_{\text{sup}}$ 数值：

| 评测象限 | 特征路由 / 频带 | `100%` (`stride=1`)<br>$N_{\text{train}}$ / $\rho_{\text{sup}}$ | `50%` (`stride=2`)<br>$N_{\text{train}}$ / $\rho_{\text{sup}}$ | `25%` (`stride=4`)<br>$N_{\text{train}}$ / $\rho_{\text{sup}}$ | `12.5%` (`stride=8`)<br>$N_{\text{train}}$ / $\rho_{\text{sup}}$ |
| :---: | :--- | :---: | :---: | :---: | :---: |
| **`Q1`** | `SCM` 窄带正向 (`22` 频点) | `640` / **`1.0000`** | `321` / **`0.7676`** | `161` / **`0.3690`** | `81` / **`0.0000`** |
| **`Q2`** | `SCM` 窄带反向 (`22` 频点) | `560` / **`1.0000`** | `281` / **`0.6907`** | `141` / **`0.2924`** | `71` / **`0.0000`** |
| **`Q3`** | `SCM` 宽带正向 (`64` 频点) | `560` / **`1.0000`** | `281` / **`0.6907`** | `141` / **`0.2924`** | `71` / **`0.0000`** |
| **`Q4`** | `SCM` 宽带反向 (`64` 频点) | `480` / **`1.0000`** | `241` / **`0.6020`** | `121` / **`0.2040`** | `61` / **`0.0000`** |
| **`Q5`** | `RBD` 波束域正向 (`22` 频点) | `640` / **`1.0000`** | `321` / **`0.7676`** | `161` / **`0.3690`** | `81` / **`0.0000`** |

> [!NOTE]
> `self.rho_sup` 作为 `nn.Module` 持久缓冲区（`persistent=True` 默认注册）保存在模型 `state_dict` 中，因此推理阶段或 `--resume-checkpoint` 续训时无需重新传入样本数，可严格复现训练时锁定的密度先验。

### 3.2 直通梯度缩放与 LD 特征编码子网

在 [`_query_support_readout`](../../scripts/network_training/neural/models/complex_bridge_proto_net.py#L1047-L1056) 中，首先构造 `LD` 分支的原始输入特征 $f_{\text{raw}} \in \mathbb{R}^{B \times d_{\text{ld,in}}}$：
- 当 `use_striation_product = True`（默认主模型）时，拼接校准后主干模态向量 $h_{\text{cal}} \in \mathbb{R}^{B \times 64}$ 与 Stage-1 条纹嵌入 $z_{\text{str}} \in \mathbb{S}^{47} \subset \mathbb{R}^{B \times 48}$，即 $f_{\text{raw}} = [h_{\text{cal}},\, z_{\text{str}}] \in \mathbb{R}^{B \times 112}$；
- 当 `use_striation_product = False`（`bproto_wo_striation_product`）时，$f_{\text{raw}} = h_{\text{cal}} \in \mathbb{R}^{B \times 64}$。

随后对 $f_{\text{raw}}$ 施加**支持集密度直通梯度缩放（straight-through gradient scaling）**（[`#L1052-L1053`](../../scripts/network_training/neural/models/complex_bridge_proto_net.py#L1052-L1053)）：

$$f_{\text{scaled}} = \rho_{\text{sup}}\,f_{\text{raw}} + (1 - \rho_{\text{sup}})\,\operatorname{sg}(f_{\text{raw}})$$

其中 $\operatorname{sg}(\cdot)$ 表示停止梯度算子（PyTorch `detach()`）。该操作具有两项关键代数性质：
1. **前向传播数值严格恒等**：无论 $\rho_{\text{sup}} \in [0, 1]$ 取何值，前向数值恒满足 $f_{\text{scaled}} \equiv f_{\text{raw}}$，特征尺度不被衰减；
2. **反向传播梯度精确按 $\rho_{\text{sup}}$ 线性缩放**：由链式法则可得

$$\frac{\partial \mathcal{L}}{\partial f_{\text{raw}}} = \rho_{\text{sup}} \cdot \frac{\partial \mathcal{L}}{\partial f_{\text{scaled}}}$$

当 $N_{\text{train}} \le 85$（$\rho_{\text{sup}} = 0.0$）时，$\frac{\partial \mathcal{L}}{\partial f_{\text{raw}}} \equiv \mathbf{0}$，`LD` 分类头即使在构造上保留了参数，也完全无法向复数残差干流与条纹 Conformer 注入任何梯度扰动，从而彻底保护稀疏区共享表示流形不被失配桶梯度扭曲。

经过 `ld_feat_norm`（`LayerNorm(d_ld_in)`）与 `ld_mlp`（`Linear(d_ld_in -> 64) -> SiLU -> Dropout(0.15)`）映射后，得到 64 维隐特征 $\tilde{f}_{\text{ld}} \in \mathbb{R}^{B \times 64}$。表 3-2 列出默认 `base_channels = 16` 下模块三的逐层参数量分解（与 [`diagnostics.json`](../../output/data/topic06-bridge-sota-summary/diagnostics.json) 强校验数值完全一致）：

| 子模块名 | 层结构 (`use_striation_product = True`, $d_{\text{ld,in}} = 112$) | 参数量 (`SP=True`) | 参数量 (`SP=False`, $d_{\text{ld,in}} = 64$) |
| :--- | :--- | ---: | ---: |
| `ld_feat_norm` | `LayerNorm(d_ld_in)` | `224` | `128` |
| `ld_mlp` | `Linear(d_ld_in, 64, bias=True) + SiLU + Dropout(0.15)` | `7,232` | `4,160` |
| `ld_head.logits_proj` | `Linear(64, 64, bias=True)` | `4,160` | `4,160` |
| `ld_gate` | `Linear(5, 1, bias=True)` | `6` | `6` |
| **模块三合计** | — | **`11,622`** | **`8,454`** |

### 3.3 $K=64$ 锚点 `GaussianLabelDistributionHead` 高斯软标签 KL 散度与期望读出

隐特征 $\tilde{f}_{\text{ld}}$ 送入共享组件 [`GaussianLabelDistributionHead`](../../scripts/network_training/neural/models/heads.py#L352-L400)（[`#L518-L524`](../../scripts/network_training/neural/models/complex_bridge_proto_net.py#L518-L524) 配置：`num_anchors = 64`、`anchor_min = -2.2`、`anchor_max = 2.2`、`sigma = 0.12`）：

1. **标准化虚拟锚点网格**：在标准化距离空间预先生成 $K=64$ 个等距固定锚点 $\mathbf{a} = [a_1, \dots, a_{64}] \in \mathbb{R}^{1 \times 64}$（`persistent=False` 缓冲区）：
   $$a_k = -2.2 + \frac{4.4}{63}(k - 1), \qquad k = 1, \dots, 64, \qquad \Delta a = \frac{4.4}{63} \approx 0.06984$$
   选取核宽 $\sigma_{\text{LD}} = 0.12$ 使相邻锚点间距比达到 $\sigma_{\text{LD}} / \Delta a \approx 1.718$，保证任意连续标准化标签均能平滑覆盖至少 $5\text{–}7$ 个邻近锚点而不发生稀疏锯齿震荡；同时区间 $[-2.2, +2.2]$ 覆盖均值 $\pm 2.2$ 倍训练集标准差，兼顾 SwellEx-96 `S5` 航段主范围。
2. **预测分布与连续期望读出**（[`heads.py#L384-L388`](../../scripts/network_training/neural/models/heads.py#L384-L388)）：
   $$\mathbf{z}_{\text{ld},i} = W_{\text{proj}}\tilde{f}_{\text{ld},i} + \mathbf{b}_{\text{proj}} \in \mathbb{R}^{64}, \qquad p_{\text{ld},ik} = \frac{\exp(z_{\text{ld},ik})}{\sum_{m=1}^{64}\exp(z_{\text{ld},im})}, \qquad \hat{y}_{\text{ld,norm},i} = \sum_{k=1}^{64} p_{\text{ld},ik}\,a_k$$
3. **单高斯软标签目标与 KL 散度损失**（[`heads.py#L394-L400`](../../scripts/network_training/neural/models/heads.py#L394-L400)）：给定标准化目标标签 $y_{\text{norm},i} = (y_{\text{km},i} - \mu_y)/\sigma_y$，在各锚点上计算平方距离并经 `log_softmax` 离散归一化生成单高斯目标概率分布 $\mathbf{q}_i \in \Delta^{63}$：
   $$q_{ik} = \frac{\exp\!\Bigl(-\frac{(y_{\text{norm},i} - a_k)^2}{2\sigma_{\text{LD}}^2}\Bigr)}{\sum_{m=1}^{64}\exp\!\Bigl(-\frac{(y_{\text{norm},i} - a_m)^2}{2\sigma_{\text{LD}}^2}\Bigr)}, \qquad \sigma_{\text{LD}} = 0.12$$
   随后以 PyTorch `F.kl_div(log_p, q, reduction="batchmean")` 计算批次平均前向 KL 散度：
   $$\mathcal{L}_{\text{ld,kl}} = \frac{1}{B}\sum_{i=1}^B \sum_{k=1}^{64} q_{ik}\bigl(\ln q_{ik} - \ln p_{\text{ld},ik}\bigr) = \frac{1}{B}\sum_{i=1}^B D_{\mathrm{KL}}\bigl(\mathbf{q}_i \,\|\, \mathbf{p}_{\text{ld},i}\bigr)$$
   当且仅当预测分布 $\mathbf{p}_{\text{ld},i}$ 在全部 64 个锚点上逐点匹配单高斯分布 $\mathbf{q}_i$ 时，该 KL 散度取全局最小值 $0$。

### 3.4 5 维核置信度门控与混合读出 $w_{\text{ld}}$

并非所有满样本查询点都适合交由参数化 `LD` 头主导：当支持集中存在极近邻原型且核注意力高度集中时，非参数原型核读出 $\hat{y}_{\text{proto}}$ 本身已极其可靠；反之，当查询样本落入支持集局部稀疏空隙或核注意力分散（高熵）时，引入 `LD` 分布期望读出可显著平滑外推误差。为此，[`_query_support_readout`](../../scripts/network_training/neural/models/complex_bridge_proto_net.py#L1058-L1071) 构造如下 5 维门控指示向量 $\mathbf{g}_i \in \mathbb{R}^5$：

$$\mathbf{g}_i = \begin{bmatrix} s_{\max,i} \\ 1 - H_{\text{norm},i} \\ c_{\text{ind},i} \end{bmatrix} \in \mathbb{R}^5$$

各分量严格定义为（全部截断梯度 `.detach()`，避免门控权重通过修改相似度分布自我操纵）：
1. **最高余弦支持相似度 $s_{\max,i}$**（[`#L1058-L1059`](../../scripts/network_training/neural/models/complex_bridge_proto_net.py#L1058-L1059)）：
   $$s_{\max,i} = \operatorname{clip}\!\left(\max_{j \in \mathcal{S}_{\text{eff}}(i)} \langle z_{\text{dir},i},\, s_{z,j}\rangle,\; -1.0,\; 1.0\right)$$
   其中训练态通过 `effective_mask` 将自匹配 `sample_id` 位置掩码设为 `-1.0` 后再取最大值，严格遵守留一法（LOO）约束；评估态无掩码，在全部有效支持原型上取最大值。
2. **核注意力归一化确定性 $1 - H_{\text{norm},i}$**（[`#L1061-L1066`](../../scripts/network_training/neural/models/complex_bridge_proto_net.py#L1061-L1066)）：记最终对数核注意力权重为 $w_{ij} = \operatorname{softmax}_j(\ell_{ij})$（已含自匹配 `-inf` 掩码，总有效支持槽位数 $m_{\text{eff},i} = \max(|\mathcal{S}_{\text{eff}}(i)|,\, 2)$），计算其归一化香农熵与确定性指标：
   $$H_{\text{norm},i} = \operatorname{clip}\!\left(\frac{-\sum_{j} w_{ij}\ln(w_{ij} + 10^{-8})}{\ln m_{\text{eff},i}},\; 0.0,\; 1.0\right), \qquad 1 - H_{\text{norm},i} \in [0, 1]$$
   注意力越聚焦于少数近邻原型，熵 $H_{\text{norm},i}$ 越低、确定性 $1 - H_{\text{norm},i}$ 越高。
3. **3 维物理相干指示向量 $c_{\text{ind},i} \in \mathbb{R}^3$**（[`#L714-L747`](../../scripts/network_training/neural/models/complex_bridge_proto_net.py#L714-L747)）：即滞后流首通道的 `[log_energy, spatial_coh, freq_coh]`（宽带对数总功率、跨阵元空间幅值衰减比与相邻频点相位相干度），为门控提供跨频带与信噪比物理上下文。

由线性门控层 `ld_gate = Linear(5, 1)`（初始化权重全零 `weight = 0`、偏置 `bias = -0.5`，见 [`#L525-L527`](../../scripts/network_training/neural/models/complex_bridge_proto_net.py#L525-L527)）输出标量混合权重 $w_{\text{ld},i}$ 并执行凸组合读出（[`#L1068-L1071`](../../scripts/network_training/neural/models/complex_bridge_proto_net.py#L1068-L1071)）：

$$w_{\text{ld},i} = \underbrace{0.70\,\rho_{\text{sup}}}_{\text{上界 } \texttt{ld\_max\_gate} \cdot \rho_{\text{sup}}} \cdot \sigma\bigl(\mathbf{w}_{\text{gate}}^\top \mathbf{g}_i + b_{\text{gate}}\bigr) \in \bigl[0,\; 0.70\,\rho_{\text{sup}}\bigr]$$

$$\hat{y}_{\text{norm},i} = (1 - w_{\text{ld},i})\,\hat{y}_{\text{proto},i} + w_{\text{ld},i}\,\hat{y}_{\text{ld,norm},i}$$

关键参数设计理由如下：
- **初始值平滑启步**：零权重与 `-0.5` 偏置使训练初期 $\sigma(-0.5) \approx 0.3775$，从而 $w_{\text{ld}}^{(0)} \approx 0.2643\,\rho_{\text{sup}}$（`100%` 下约为 `26.4%` `LD` + `73.6%` 原型核），避免未充分拟合的 `LD` 头在初期破坏原型核轨迹；
- **硬上限 `ld_max_gate = 0.70`**：即使在全量数据且门控全开时，原型核读出 $\hat{y}_{\text{proto}}$ 仍强制保留至少 $30\%$ 权重，维系非参数局部插值对近场/远场结构约束；
- **稀疏区精确归零**：当 $\rho_{\text{sup}} = 0$ 时，$w_{\text{ld},i} \equiv 0$ 恒成立，最终输出 $\hat{y}_{\text{norm},i} \equiv \hat{y}_{\text{proto},i}$。

---

## 4. `ComplexBridgeProtoNet` 完整 7 项联合损失 `compute_loss`

`ComplexBridgeProtoNet` 通过自定义 [`compute_loss`](../../scripts/network_training/neural/models/complex_bridge_proto_net.py#L1245-L1320) 接管训练与验证损失计算（调度器在 [`training_utils.py#L99-L112`](../../scripts/network_training/neural/training_utils.py#L99-L112) 检测到 `compute_loss` 后不再外部叠加常规 `SmoothL1` 准则；[`training.py#L401-L403`](../../scripts/network_training/neural/training.py#L401-L403) 记录该目标日志）。

### 4.1 物理千米（`km`）尺度对齐与 SmoothL1 定义

除量纲无关的分布 KL 散度在标准化锚点空间计算外，所有距离回归误差项均先通过训练集统计量 $(\mu_y, \sigma_y)$ 还原至**物理距离空间（`km`）**（[`#L1257-L1266`](../../scripts/network_training/neural/models/complex_bridge_proto_net.py#L1257-L1266), [`#L1303`](../../scripts/network_training/neural/models/complex_bridge_proto_net.py#L1303), [`#L1315`](../../scripts/network_training/neural/models/complex_bridge_proto_net.py#L1315)）：

$$\hat{y}_{\bullet,\text{km}} = \hat{y}_{\bullet,\text{norm}}\,\sigma_y + \mu_y, \qquad \beta = 0.5\text{ km}$$

其中阈值 $\beta = 0.5\text{ km}$ 的 `SmoothL1` 损失定义为：

$$\operatorname{SmoothL1}_{0.5}(\hat{y}, y) = \begin{cases} \dfrac{(\hat{y} - y)^2}{2 \times 0.5} = (\hat{y} - y)^2, & |\hat{y} - y| < 0.5\text{ km}, \\[6pt] |\hat{y} - y| - 0.25, & |\hat{y} - y| \ge 0.5\text{ km}. \end{cases}$$

相比纯 $\ell_2$ 损失，$\beta = 0.5\text{ km}$ 在近场/中场精准区间提供平滑二阶梯度，同时对远场大于 $0.5\text{ km}$ 的偶发离群误差呈线性梯度以防止极小样本批内梯度爆炸。

### 4.2 7 项联合损失方程与逐项解析

完整目标函数 $\mathcal{L}_{\text{total}}$ 由 2 项基础原型核项 + 1 项主干排序对比项 + 2 项条纹分支项 + 2 项混合 `LD` 项，共 **7 项**构成（[`#L1268-L1320`](../../scripts/network_training/neural/models/complex_bridge_proto_net.py#L1268-L1320)）：

$$\begin{aligned}
\mathcal{L}_{\text{total}} &= \underbrace{\operatorname{SmoothL1}_{0.5}(\hat{y}_{\text{km}}, y_{\text{km}})}_{(1)\;\text{主混合/原型预测误差}} + \underbrace{0.25\,\operatorname{SmoothL1}_{0.5}(\hat{y}_{\text{nw,km}}, y_{\text{km}})}_{(2)\;\text{原型核 NW 锚点监督}} + \underbrace{\mathbf{1}_{\text{train}\land B\ge 3}\cdot 0.15\,\mathcal{L}_{\text{RnC}}(z_{\text{dir}}, y_{\text{km}};\tau{=}0.20)}_{(3)\;\text{主干嵌入批内排序对比}} \\
&\quad + \mathbf{1}_{\text{str}}\Bigl(\underbrace{0.04\,\operatorname{SmoothL1}_{0.5}(\hat{y}_{\text{str,nw,km}}, y_{\text{km}})}_{(4)\;\text{独立条纹核 NW 锚点监督}} + \underbrace{\mathbf{1}_{\text{train}\land B\ge 3}\cdot 0.05\,\mathcal{L}_{\text{RnC}}(z_{\text{str}}, y_{\text{km}};\tau{=}0.20)}_{(5)\;\text{条纹嵌入批内排序对比}}\Bigr) \\
&\quad + \mathbf{1}_{\text{ld}}\,\rho_{\text{sup}}\Bigl(\underbrace{0.12\,\mathcal{L}_{\text{ld,kl}}\bigl(\mathbf{z}_{\text{ld}}, y_{\text{norm}}\bigr)}_{(6)\;\text{高斯软标签 KL 散度}} + \underbrace{0.10\,\operatorname{SmoothL1}_{0.5}(\hat{y}_{\text{ld,km}}, y_{\text{km}})}_{(7)\;\text{LD 期望距离监督}}\Bigr)
\end{aligned}$$

表 4-1 逐项总结这 7 个损失分量的超参常量、激活条件、物理/优化作用以及训练态 vs 评估态行为差异：

| 编号 | 损失项 | 权重常量 | 激活条件 | 训练态 vs 评估态差异与职责 | 源码行号 |
| :---: | :--- | :---: | :--- | :--- | :--- |
| **1** | $\mathcal{L}_{\text{main}}$ | `1.0` | 始终激活 | 对最终融合预测 $\hat{y}_{\text{km}}$ 施压，同时驱动主干、核温度、残差头与门控参数 | [`#L1268`](../../scripts/network_training/neural/models/complex_bridge_proto_net.py#L1268) |
| **2** | $\mathcal{L}_{\text{nw}}$ | `nw_anchor_weight = 0.25` | 始终激活 | 直接监督纯核注意力均值 $\hat{y}_{\text{nw,km}}$，防止 `residual_head` 或 `LD` 头架空支持集余弦相似度度量 | [`#L361`](../../scripts/network_training/neural/models/complex_bridge_proto_net.py#L361), [`#L1269`](../../scripts/network_training/neural/models/complex_bridge_proto_net.py#L1269) |
| **3** | $\mathcal{L}_{\text{rnc}}$ | `rnc_weight = 0.15` | `self.training and B >= 3` | 批内无尺度连续排序对比（$\tau = 0.20$），维护 $\mathbb{S}^{63}$ 流形距离序结构；**评估态自动跳过** | [`#L359-L360`](../../scripts/network_training/neural/models/complex_bridge_proto_net.py#L359-L360), [`#L1297-L1300`](../../scripts/network_training/neural/models/complex_bridge_proto_net.py#L1297-L1300) |
| **4** | $\mathcal{L}_{\text{str,nw}}$ | `str_nw_weight = 0.04` | `use_striation_product` | 独立监督纯条纹核预测 $\hat{y}_{\text{str,nw,km}}$，迫使 $z_{\text{str}}$ 在与主干融合前自身具备测距判别力 | [`#L362`](../../scripts/network_training/neural/models/complex_bridge_proto_net.py#L362), [`#L1302-L1306`](../../scripts/network_training/neural/models/complex_bridge_proto_net.py#L1302-L1306) |
| **5** | $\mathcal{L}_{\text{str,rnc}}$ | `str_rnc_weight = 0.05` | `use_striation_product and self.training and B >= 3` | 对 $z_{\text{str}} \in \mathbb{S}^{47}$ 施加批内连续排序对比（$\tau = 0.20$）；**评估态自动跳过** | [`#L363`](../../scripts/network_training/neural/models/complex_bridge_proto_net.py#L363), [`#L1307-L1310`](../../scripts/network_training/neural/models/complex_bridge_proto_net.py#L1307-L1310) |
| **6** | $\mathcal{L}_{\text{ld,kl}}$ | `ld_kl_weight = 0.12` | `use_hybrid_ld_readout` | 由 $\rho_{\text{sup}}$ 调制；用单高斯软标签 KL 塑形 64 维锚点分布概率（$\rho_{\text{sup}}=0$ 时权重归零） | [`#L364`](../../scripts/network_training/neural/models/complex_bridge_proto_net.py#L364), [`#L1312-L1318`](../../scripts/network_training/neural/models/complex_bridge_proto_net.py#L1312-L1318) |
| **7** | $\mathcal{L}_{\text{ld,l1}}$ | `ld_l1_weight = 0.10` | `use_hybrid_ld_readout` | 由 $\rho_{\text{sup}}$ 调制；直接对齐高斯期望 $\hat{y}_{\text{ld,km}}$ 与真值，弥补 KL 分布形状匹配对尾部离散峰偏置的钝感 | [`#L365`](../../scripts/network_training/neural/models/complex_bridge_proto_net.py#L365), [`#L1317-L1318`](../../scripts/network_training/neural/models/complex_bridge_proto_net.py#L1317-L1318) |

> [!IMPORTANT]
> **训练支持集一致性守门与记忆累加**（[`#L1271-L1295`](../../scripts/network_training/neural/models/complex_bridge_proto_net.py#L1271-L1295)）：在 `self.training` 模式下，`compute_loss` 强制校核传入 `y_km` 与支持集登记表 `state["y_km"][pos]` 的逐样本一致（`rtol=1e-4, atol=1e-5`），随后将当前批无梯度原型特征（`z_sup`、`e_sup`、`z_str_sup`）以 `float32` 累加到 CPU `pending_*_sum` 与 `pending_count`，待 `on_epoch_end()` 统一执行一次轮末 EMA 同步。评估态（`eval()`）下绝不触碰任何支持集缓冲区。

---

## 5. 四开关正交退化、16 种组合矩阵与消融实证总表

### 5.1 四项正交布尔开关的机制控制矩阵

[`ComplexBridgeProtoNet`](../../scripts/network_training/neural/models/complex_bridge_proto_net.py#L403-L416) 通过 `RbdComplexBridgeProtoNetConfig` / `ScmComplexBridgeProtoNetConfig`（[`configs.py#L271-L292`](../../scripts/network_training/neural/models/configs.py#L271-L292)）严格校验四个互不耦合的布尔开关（均默认为 `True`）。在单次实验或消融中，可通过 [`training.py#L118-L148`](../../scripts/network_training/neural/training.py#L118-L148) 的 CLI 标志 `--no-bproto-*` 单独剥离其中任意一项（表 5-1）：

| 配置开关字段 (`configs.py`) | CLI 剥离参数 (`training.py`) | 置 `True` 时启用的机制与损失项 | 置 `False` 时的严格退化行为 | 参数量变化 |
| :--- | :--- | :--- | :--- | :---: |
| `use_radial_clean` | `--no-bproto-radial-clean` | `_preserve_norm_stats()` 保护下无增广干净前向累积原型（`EMA=0.50`）、径向坐标 $e_i$ 与核惩罚 $-\gamma_{\text{rad}}\min((e_i-s_{e,j})^2,4)$、残差头增扩 `1` 维 $\Delta e_i$ | 仅单次前向（用 `FilterMix` 增广嵌入刷新原型，`EMA=0.30`）、无径向核惩罚、`residual_head` 退回 `128` 维输入 `[h_cal, z_dir - z_ctx]` | **`-70`**<br>(`radial_gate` `4` + `residual_head`首层 `2+64`) |
| `use_striation_product` | `--no-bproto-striation-product` | 评估期幂律对比度校准 $h_{\text{cal}}$、Stage-1 全频 7 组条纹统计 + 1 层 `_StriationConformerBlock` + 对数空间正交乘积核 $\psi\gamma_{\text{str}}\langle z_{\text{str}}, s_{\text{str}}\rangle$ + 损失项 `(4)(5)` | $h_{\text{cal}} \equiv h_{\text{raw}}$、移除全部条纹模块与损失项 `(4)(5)`；若 `HLD=True`，`ld_in_dim` 从 `112` 缩减为 `64` | **`-35,558`**（若 `HLD=False`）<br>**`-38,726`**（若 `HLD=True`） |
| `use_hybrid_ld_readout` | `--no-bproto-hybrid-ld-readout` | `rho_sup` 直通梯度缩放 + `ld_mlp` + $K=64$ `GaussianLabelDistributionHead` + 5 维门控 $w_{\text{ld}}$ + 损失项 `(6)(7)` | 移除 `ld_*` 全部 4 个子层与损失项 `(6)(7)`，输出直接退化为纯原型核 $\hat{y}_{\text{norm}} \equiv \hat{y}_{\text{proto}}$ | **`-11,622`**（若 `SP=True`）<br>**`-8,454`**（若 `SP=False`） |
| `use_batch_renorm` | `--no-bproto-batch-renorm` | 4 阶段双流复残差网络中全部 `24` 个复归一化层（`4 块 × 3 分支 × 2 流`，对应 `48` 个实值 `_RealBatchRenorm2d` 实例）采用 `_ComplexBatchRenorm2d`（`warmup_steps=200`，$r_{\max}=1.5, d_{\max}=0.5$） | 全部切换为标准 `ComplexBatchNorm2d` | **`0`**<br>（零额外可训练参数） |

### 5.2 四开关退化拓扑与全部代表性组合参数核验

由于四个开关的源码依赖完全正交，总计 $2^4 = 16$ 种布尔组合在 `RBD` 与 `SCM` 双路及任意频点数 $F \ge 1$ 下均可无分支报错地合法前反向运行（由单测 [`test_all_16_switch_combinations_across_routes_and_freq_grids`](../../scripts/network_training/neural/tests/test_complex_bridge_proto_net.py#L274-L362) 强校验，且全 16 组合恒满足 $\text{Params}(\text{SCM}) - \text{Params}(\text{RBD}) = 240$）。表 5-2 列出默认全开、四大 LOO 消融变体与全关退化锚点的精确参数量（核验自 [`diagnostics.json`](../../output/data/topic06-bridge-sota-summary/diagnostics.json)）：

| 组合编码 `(RC, SP, HLD, BRN)` | 模型 / 消融变体身份 | `SCM` 参数量 (`P=231`) | `RBD` 参数量 (`N=21`) | 相对 `Bridge A` 增量 | 相对 `ConformerLD` (`174.6k`) | 结构等价性说明 |
| :---: | :--- | ---: | ---: | ---: | :---: | :--- |
| `(T, T, T, T)` | **`ComplexBridgeProtoNet` (`Full`)** | **`168,084`** | **`167,844`** | `+47,250` (`+39.10%`) | `-6,543` (`-3.75%`) | 专题 06 默认 SOTA 全配置 |
| `(T, T, T, F)` | `bproto_wo_batch_renorm` | `168,084` | `167,844` | `+47,250` | `-6,543` (`-3.75%`) | 退回 `ComplexBatchNorm2d`，与 `Full` 参数同量 |
| `(F, T, T, T)` | `bproto_wo_radial_clean` | `168,014` | `167,774` | `+47,180` | `-6,613` (`-3.79%`) | 退回 `EMA=0.30` 与无径向惩罚，极稀疏 `Q4` 最佳变体 |
| `(T, T, F, T)` | `bproto_wo_hybrid_ld` | `156,462` | `156,222` | `+35,628` | `-18,165` (`-10.40%`) | 剥离模块三，退回纯原型核 + 径向/条纹读出 |
| `(T, F, T, T)` | `bproto_wo_striation_product` | `129,358` | `129,118` | `+8,524` | `-45,269` (`-25.92%`) | 剥离模块二，验证 `StriationProduct` 核心驱动力 |
| `(F, F, F, F)` | **`Bridge A` 退化锚点** | **`120,834`** | **`120,594`** | **`0` (退化基准)** | `-53,793` (`-30.80%`) | **与 `AudioProtoKernelNet(proto_bc_backbone=False)` 位级等价**（同种子误差 `< 1e-6`） |

> [!NOTE]
> 单测 [`test_default_parameter_budget_constructive_bridge_equivalence_and_rho_sup`](../../scripts/network_training/neural/tests/test_complex_bridge_proto_net.py#L109-L273)（其中 `Bridge A` 等价段为 `#L158-L258`）已实证：在 `(F, F, F, F)` 下，`ComplexBridgeProtoNet` 与 `AudioProtoKernelNet(use_bc_backbone=False, use_filter_mix=True, use_rnc_loss=True, use_local_residual=True)` 在前向预测、`compute_loss`、`on_epoch_end` 支持集嵌入及评估态推理上的最大绝对误差严格小于 `1e-6`。

### 5.3 Part B LOO 实证消融结果总表（`batch_size = 64`）

表 5-3 汇总 [`bproto_ablation.md`](../../output/data/topic06-bridge-sota-summary/bproto_ablation.md) 与[专题六报告表 5-1](../report/06-bridge-proto-sota-report.md#51-h3-检验四组件-leave-one-out-正交消融100-vs-125bs64) 的 120 槽位 LOO 实证对照（$\Delta\text{MAE}_{\text{vs Full}} = \text{MAE}(\text{LOO}) - \text{MAE}(\text{Full})$，正值表示剥离后误差增大、即该模块贡献正向净增益；$\Delta\text{MAE}_{\text{vs Bridge A}} = \text{MAE}(\text{variant}) - \text{MAE}(\text{Bridge A})$，负值表示超越退化基座）：

| 评测范围 | 密度 (`stride`) | 消融变体 | 测试 MAE (`m`) | $\Delta\text{MAE}_{\text{vs Full}}$ (`m`) | $\Delta\text{MAE}_{\text{vs Bridge A}}$ (`m`) | 核心因果机理结论 |
| :---: | :---: | :--- | :---: | :---: | :---: | :--- |
| **`SCM Q1–Q4`** | `100%` (`s=1`) | **`Full: complex_BridgeProtoNet`** | **`82.76 ± 1.88`** | `+0.00 ± 0.00` | **`-7.06 ± 3.23`** | 四模块协同显著超越 `Bridge A`（`-7.06 m`） |
| **`SCM Q1–Q4`** | `100%` (`s=1`) | `w/o RadialClean` | `82.52 ± 1.46` | `-0.24 ± 2.79` | `-7.29 ± 5.19` | `Q1` 有益（`+3.69 m`）但被 `Q3/Q4` 轻微负偏移抵消 |
| **`SCM Q1–Q4`** | `100%` (`s=1`) | `w/o StriationProduct` | `93.03 ± 1.73` | **`+10.27 ± 0.49`** | `+3.22 ± 3.20` | **第一大驱动引擎**：剥离后 `Q4 +22.87 m`、`Q3 +15.70 m` |
| **`SCM Q1–Q4`** | `100%` (`s=1`) | `w/o HybridLDReadout` | `88.32 ± 2.58` | **`+5.56 ± 0.83`** | `-1.50 ± 2.41` | **第二大驱动引擎**：五象限全正增益（`Q4 +16.77 m`、`Q5 +4.35 m`） |
| **`SCM Q1–Q4`** | `100%` (`s=1`) | `w/o BatchRenorm` | `83.50 ± 2.65` | `+0.74 ± 0.80` | `-6.32 ± 2.82` | 满样本整批占比高，轻微正向稳定贡献 |
| **`SCM Q1–Q4`** | `100%` (`s=1`) | `Bridge A (F,F,F,F)` | `89.81 ± 4.92` | `+7.06 ± 3.23` | `+0.00 ± 0.00` | 全关退化基座（`120.8k` 参数） |
| **`SCM Q1–Q4`** | `12.5%` (`s=8`) | **`Full: complex_BridgeProtoNet`** | `93.05 ± 6.40` | `+0.00 ± 0.00` | `+1.33 ± 4.73` | 切至 `bs=16` 后 `BProto_Full_bs16` 达 **`92.05 ± 2.88 m`** |
| **`SCM Q1–Q4`** | `12.5%` (`s=8`) | **`w/o RadialClean`** | **`90.44 ± 5.76` ★** | `-2.61 ± 1.34` | **`-1.27 ± 6.00`** | **全仓 1,514 槽唯一在 `12.5%` 突破 `91 m` 的配置**（`Q4` 改善 `-9.36 m`） |
| **`SCM Q1–Q4`** | `12.5%` (`s=8`) | `w/o StriationProduct` | `97.07 ± 7.73` | **`+4.02 ± 2.06`** | `+5.35 ± 2.90` | 极稀疏下仍主导宽带 `Q3 (+10.34 m)` / `Q4 (+7.43 m)` 增益 |
| **`SCM Q1–Q4`** | `12.5%` (`s=8`) | `w/o HybridLDReadout` | `95.47 ± 4.22` | `+2.43 ± 7.86` | `+3.76 ± 7.73` | $\rho_{\text{sup}}=0.0$ 时 `LD` 已数学静默；差异源自主干初始化随机数流偏移 |
| **`SCM Q1–Q4`** | `12.5%` (`s=8`) | `w/o BatchRenorm` | `95.27 ± 7.33` | **`+2.22 ± 2.94`** | `+3.55 ± 7.57` | 守护 `bs=64` 尾批（`Q3` 仅 `7` 窗尾批恶化 `+7.77 m`），`bs=16` 下全五象限一致增益 |
| **`SCM Q1–Q4`** | `12.5%` (`s=8`) | `Bridge A (F,F,F,F)` | `91.72 ± 8.78` | `-1.33 ± 4.73` | `+0.00 ± 0.00` | `bs=16` 时反常恶化至 `96.65 ± 4.69 m` |
| **`All Q1–Q5`** | `100%` (`s=1`) | **`Full: complex_BridgeProtoNet`** | **`85.99 ± 2.17`** | `+0.00 ± 0.00` | **`-5.53 ± 2.56`** | `w/o StriationProduct` 恶化 `+8.76 m`；`w/o HybridLD` 恶化 **`+5.32 ± 0.44 m`** |
| **`All Q1–Q5`** | `12.5%` (`s=8`) | **`Full: complex_BridgeProtoNet`** | `97.24 ± 6.66` | `+0.00 ± 0.00` | `+2.83 ± 5.93` | `w/o RadialClean` 达 `94.66 ± 5.26 m`；`BProto_Full_bs16` 达 `95.99 ± 3.35 m` |

综合全部实证结果，`use_hybrid_ld_readout` 精准兑现了其立项设计契约：在 `100%` 全量密度下以仅 `+11,622` 个参数为全部五个评测象限提供稳定正收益（`SCM Q1–Q4` **`+5.56 ± 0.83 m`**、`All Q1–Q5` **`+5.32 ± 0.44 m`**，其中 `Q4` 高达 **`+16.77 ± 6.92 m`**）；在 `12.5%` 极小样本下借由 $\rho_{\text{sup}} = 0.0$ 与直通梯度阻断实现零参数风险自动静默，彻底消除了离散高斯桶在小样本区的崩塌隐患。

---

## 6. 规范参考文献

1. **Geng, X.** (2016). Label distribution learning. *IEEE Transactions on Knowledge and Data Engineering* (preprint `arXiv:1408.6027v2`, pp. 1–14). 本地预印本：[Label Distribution Learning.pdf](<../papers_reference/architecture_papers/Label Distribution Learning.pdf>)（参见 Section 1, pp. 1–3；Section 3, Eq. (1), p. 4；Section 4.2–4.3, Eqs. (5)–(7), pp. 4–6；Section 5.1, Fig. 3, pp. 6–7）。
2. **Ge, F.-X., Bai, Y., Li, M., Zhu, G., & Yin, J.** (2022). Label distribution-guided transfer learning for underwater source localization. *The Journal of the Acoustical Society of America*, 151(6), 4140–4149. DOI: `10.1121/10.0011741`. 本地原文：[Label distribution-guided transfer learning for underwater source localization.pdf](<../papers_reference/architecture_papers/Label distribution-guided transfer learning for underwater source localization.pdf>)（参见 Section I–II.C, Eqs. (4)–(13), pp. 4140–4143；Section III.A–B, Table II, pp. 4143–4146）。
3. **项目内部源码与实证基准**：
   - [`scripts/network_training/neural/models/complex_bridge_proto_net.py`](../../scripts/network_training/neural/models/complex_bridge_proto_net.py)
   - [`scripts/network_training/neural/models/heads.py`](../../scripts/network_training/neural/models/heads.py)
   - [`scripts/network_training/neural/models/configs.py`](../../scripts/network_training/neural/models/configs.py)
   - [`scripts/network_training/neural/training.py`](../../scripts/network_training/neural/training.py)
   - [`scripts/network_training/neural/tests/test_complex_bridge_proto_net.py`](../../scripts/network_training/neural/tests/test_complex_bridge_proto_net.py)
   - [专题六：以 `Bridge A` 为基座的全密度与全象限 SOTA 波导桥接原型核实验报告](../report/06-bridge-proto-sota-report.md)
   - [`output/data/topic06-bridge-sota-summary/bproto_ablation.md`](../../output/data/topic06-bridge-sota-summary/bproto_ablation.md) 与 [`diagnostics.json`](../../output/data/topic06-bridge-sota-summary/diagnostics.json)
