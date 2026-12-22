# `CPK-Net` 架构理论与机理分析文档总导航

> **体系定位**：本目录（`doc/theory/`）系统阐述浅海垂直线列阵（VLA）全密度被动声源测距架构 **`CPK-Net`**（*Complex Prototype-Kernel Network*，复值原型核网络）及其退化基座 **`CPK-Base`** 的水声物理动机、严格数学形式化、白盒机理验证（覆盖专题 06–09 实证闭环）与学术文献差异边界，面向英文期刊论文（如 *JASA*）与中文学位论文撰写提供双通用权威参考。  
> **职责划分**：本目录是模型结构、公式和训练机制的唯一文档来源。消融对象、对照与验收见[消融任务书](../experiments/README.md#消融实验)，实测数值以[实测报告](../report/README.md)为准，实际行为以源码为准。总纲、`01`、`02` 和 `07` 已按此划分修订；`03`–`06` 仍含较多历史数值，待留一法消融时同步整理。  
> **设计原则**：正文分册 [`00`](00-overview.md)–[`07`](07-net-objective-and-switches.md) 坚持**纯学术数学与物理表述**（去代码化）与**科学严密命名**；全部仓库源码路径、类名、行号锚点、历史专题工程代号、CLI 开关、单元测试与冻结审计账本统一归档于独立的 [源码与数据溯源表](traceability.md)。

---

## 1. 全目录结构一览（10 份文档）

### 总纲与全局规范

| 文档 | 核心定位 | 适用撰写环节 |
| :--- | :--- | :--- |
| **[00. `CPK-Net` 理论总纲](00-overview.md)** | `CPK-Net` / `CPK-Base` 设计哲学、端到端三通路架构图、**权威统一水声数学符号总表**、`CPK-Base` 五模块与训练机制总览、完整参数账本，以及历史证据与适用边界概要 | Method §总框架、Introduction 贡献总结、Table（参数/主结果）、Discussion 综合讨论 |

### 第一部分：`CPK-Base`（`01`–`02`）

| 编号与文档 | 覆盖内容 |
| :--- | :--- |
| **[01. `CPK-Base` 架构模块](01-base-architecture.md)** | ① 双流深度–空间滞后表征前端、② 多尺度复值残差编码器（**MCRE**）、③ 方向嵌入投影、④ 原型核回归、⑤ 局部残差修正，以及三层输出有界性 |
| **[02. `CPK-Base` 训练机制](02-base-training.md)** | 保相频谱包络增广（**PP-SEA**）、原型记忆库更新、支持集构造与自匹配屏蔽、联合训练目标（含批内 `RnC`） |

### 第二部分：四项可独立开关的扩展机制（`03`–`06`，严格一开关一篇）

| 编号与文档 | 规范英文名称 / 缩写 | 核心理论与白盒实证覆盖 |
| :--- | :--- | :--- |
| **[03. 扩展机制 `URK`：无增广原型同步与径向幅值核](03-urk-radial-kernel.md)** | Unaugmented-Prototype Radial-Norm Kernel (**`URK`**) | 训练态统计隔离无增广前向、学习特征对数均方根径向坐标 $e$、查询条件化截断平方径向惩罚与局部幅值差残差 $\Delta e$（`+70` 参数）；专题 08 522 检查点白盒探针（跨 CPA 特征偏移与 `Q4@12.5%` 饱和过约束） |
| **[04. 扩展机制 `CIPK`：跨频干涉乘积核](04-cipk-cross-frequency-kernel.md)** | Cross-Frequency Interference Product Kernel (**`CIPK`**) | `LayerNorm` 近似缩放抵消条件、评估期相干阻尼幂律对比度调节、全频分辨率 7 组跨频共轭统计、单层无位置编码 Conformer 与对数空间加性融合核；专题 08 纯跨频独立读出（`59.27 m`）与专题 09 单检查点 5 查询逐槽因子分解 |
| **[05. 扩展机制 `GHLD`：混合标签分布读出](05-ghld-label-distribution.md)** | Gated Hybrid Label-Distribution Readout (**`GHLD`**) | 确定性训练样本量先验 $\rho_{\mathrm{sup}}(N_{\mathrm{tr}})$、直通梯度缩放、$K=64$ 静态高斯锚点连续期望读出、5 维启发式门控 $w_{\mathrm{ld}}$；专题 06/08 `bs=64` 联合训练效应（`+5.56 m`）vs `bs=16 @ 100%` 分支竞争（`-2.82 m`）解析 |
| **[06. 扩展机制 `SC-BRN`：实虚解耦批重归一化](06-scbrn-batch-renorm.md)** | Split-Complex Batch Renormalization (**`SC-BRN`**) | 24 复 / 48 实实例零额外参数实虚解耦重归一化、200 步线性预热 $(r_{\max}, d_{\max})$、单样本不更新计数安全回退、未截断等价条件与 $\epsilon>0$ 近似尺度正交性；专题 08 `100%/25%/12.5%` 对称消融与 `Q4@25%` 交互拐点（$I_{\mathrm{MAE}}=-8.47\text{ m}$，$p=0.071$） |

### 第三部分：全局联合优化与独立工程溯源

| 文档 | 核心定位 | 适用环节 |
| :--- | :--- | :--- |
| **[07. `CPK-Net` 整体：训练目标、开关联动与共用描述符](07-net-objective-and-switches.md)** | 物理千米空间 7 项联合损失函数、训练/评估双态数学契约、四开关 $2^4 = 16$ 组合拓扑、开关联动、默认训练配置、`CPK-Base` 退化校验范围，以及三项扩展机制共用的相干与能量描述符 $\mathbf{c}_{\mathrm{ind}}$ | Method 末尾训练目标与退化校验 |
| **[源码与数据溯源表](traceability.md)** | 科学命名 ↔ 仓库工程名对照、权威符号 ↔ 源码变量对照、精确文件/类/方法/行号锚点、单测清单与专题 06–09 冻结哈希/审计账本 | 代码复核、审稿返修数据溯源、论文草稿统一校对 |

---

## 2. 按论文撰写任务快速查阅路线

- **撰写 Method（方法论）章节**：依次阅读 [`00`](00-overview.md)（总架构图、符号表、参数表）→ [`01`](01-base-architecture.md)、[`02`](02-base-training.md)（`CPK-Base` 的模块与训练机制）→ [`03`](03-urk-radial-kernel.md)–[`06`](06-scbrn-batch-renorm.md)（逐节展开四大机制）→ [`07`](07-net-objective-and-switches.md)（损失函数与退化恒等式）。
- **撰写 Results（实验与消融）章节**：实验设计见[实验任务书](../experiments/README.md)，数值取自[实测报告](../report/README.md)。历史结论的概要与边界见 [`00`](00-overview.md) §5 和[`01`](01-base-architecture.md) §6、[`02`](02-base-training.md) §5。历史协议的数值不能与新协议的结果混用。
- **撰写 Discussion（机理讨论与局限性）章节**：直接汇集每篇篇首**论文写作速查卡**中的“审稿边界红线”与 [`00`](00-overview.md) §5.2 的适用边界列。
- **撰写学位论文（完整理论推导与文献综述）**：通读 [`00`](00-overview.md)–[`07`](07-net-objective-and-switches.md) 全部数学命题/证明与“与既有文献的本质差异对照”表。
- **核对代码实现或更新草稿记号**：直接检索 [源码与数据溯源表](traceability.md)。

---

## 3. 完整参考文献总映射表

本目录严格区分**已核验的 20 篇 PDF 原文**（由 Zotero 管理，链接打开对应条目）（全部位于 [架构参考论文索引](../papers_reference/architecture_papers/README.md)）与**Zotero 未收录 PDF 的 1 篇经典文献**（绝不编造未见页码或公式号）。

### 3.1 已核验原文的文献（20 篇）

| 参考文献 | Zotero 条目 | 核验章节 / 页码 / 公式范围 | 对应理论分册 |
| :--- | :--- | :--- | :---: |
| **Niu, Reeves, & Gerstoft (2017)**, *JASA* 142(3), 1176–1188 | [Source localization in an ocean waveguide using supervised machine learning](zotero://select/library/items/8NBKKAEL) | Sec. II.A, p. 1177, Eqs. (1)–(3); Sec. IV.B, p. 1183 | [01](01-base-architecture.md) |
| **Trabelsi et al. (2018)**, *ICLR* (`arXiv:1705.09792v4`) | [Deep Complex Networks](zotero://select/library/items/4DF7SUHZ) | Sec. 3.1–3.7, pp. 4–8, Eqs. (1)–(10); Sec. 4.1, pp. 8–9, Tables 1–2; Sec. 6.2–6.7, pp. 15–19, Eqs. (11)–(14) | [01](01-base-architecture.md), [06](06-scbrn-batch-renorm.md) |
| **Arjovsky, Shah, & Bengio (2016)**, *ICML* (`arXiv:1511.06464v4`) | [Unitary Evolution Recurrent Neural Networks](zotero://select/library/items/MDCE5L29) | Sec. 4.1–4.2, pp. 3–4, Eqs. (7)–(8) (`modReLU`) | [01](01-base-architecture.md) |
| **Nam, Kim, & Park (2022)**, *ICASSP* (`arXiv:2110.03282v4`) | [FilterAugment An Acoustic Environmental Data Augmentation Method](zotero://select/library/items/N5KVN4M2) | Sec. 2–3, pp. 2–3, Figs. 1(c), 2(b) (Linear Type 5 步算法); Sec. 4.2, p. 4 | [02](02-base-training.md) |
| **Zhou, Yang, Qiao, & Xiang (2021)**, *ICLR* (`arXiv:2104.02008v1`) | [Domain Generalization with MixStyle](zotero://select/library/items/CLPSUYKT) | Sec. 2.1–2.2, pp. 2–3, Eqs. (1)–(7), Fig. 2(b); Appendix A.1 Algorithm 1, p. 13 | [02](02-base-training.md) |
| **Kim et al. (2022)**, *Interspeech* (`arXiv:2206.12513v1`) | [Domain Generalization with Relaxed Instance Frequency-wise Normalization for Multi-device Acoustic Scene Classification](zotero://select/library/items/JC3DZMEW) | Sec. 2–3, pp. 1–3, Eqs. (1)–(2), Figs. 1–2; Sec. 4.3 & Table 2, pp. 3–4 (`Freq-MixStyle`) | [02](02-base-training.md) |
| **Snell, Swersky, & Zemel (2017)**, *NeurIPS* (`arXiv:1703.05175v2`) | [Prototypical Networks for Few-shot Learning](zotero://select/library/items/LENBIZPP) | Sec. 2.2, Eqs. (1)–(2), p. 2; Sec. 2.3, Eqs. (3)–(6), p. 3; Sec. 2.4, Eqs. (7)–(8), p. 4; Sec. 2.6 & Table 5, pp. 4, 13 | [01](01-base-architecture.md), [03](03-urk-radial-kernel.md) |
| **Vinyals et al. (2016)**, *NeurIPS* (`arXiv:1606.04080v2`) | [Matching Networks for One Shot Learning](zotero://select/library/items/BHGNDHRQ) | Sec. 2.1, Eq. (1), p. 3; Sec. 2.1.1–2.2, Eq. (2), pp. 3–4; Sec. 5, p. 8 | [01](01-base-architecture.md), [02](02-base-training.md) |
| **Zha et al. (2023)**, *NeurIPS* (`arXiv:2210.01189v2`) | [Rank-N-Contrast Learning Continuous Representations for Regression](zotero://select/library/items/KKRI5W8Y) | Sec. 3, Eqs. (1)–(3), pp. 3–4; Sec. 4, Def. 1 & Thms. 1–3, pp. 4–5; Sec. 5 & Table 6(a)–(c), pp. 6, 9（含单阶段 `regularization` 与 `cosine` 对照；注：NeurIPS 正式版与所核验的 `arXiv:2210.01189v2` PDF 为 Table 6 与 App. G.3 Table 10，arXiv HTML 版顺移为 Table 5 与 Table 9）; App. A–B & G.3, pp. 14–17, 21 | [02](02-base-training.md), [07](07-net-objective-and-switches.md) |
| **Zhao et al. (2026)**, *Remote Sens.* 18(9), 1343 | [MTCL-Net A multi-task contrastive learning network for underwater acoustic source ranging](zotero://select/library/items/3L83PWT3) | Sec. 2.1–2.4, Eqs. (5)–(9), pp. 3–8; Sec. 3.2.2–3.2.3（边界分析与仿真源域 $\Delta r=30\text{ m},\,\Delta d=25\text{ m}$ 矩形近邻）, pp. 13, 16–18 | [01](01-base-architecture.md), [02](02-base-training.md), [07](07-net-objective-and-switches.md) |
| **Gulati et al. (2020)**, *Interspeech* (`arXiv:2005.08100v1`) | [Conformer Convolution-augmented Transformer for Speech Recognition](zotero://select/library/items/QTSQJCGM) | Sec. 2, Figs. 1–4, Eq. (1), pp. 1–3; Table 1, p. 3; Sec. 3.4 & Tables 3–7, pp. 3–4 | [04](04-cipk-cross-frequency-kernel.md) |
| **Vo et al. (2025)**, *EUSIPCO*, pp. 236–240 (`arXiv:2506.17409`) | [Adaptive control attention network for underwater acoustic localization and domain adaptation](zotero://select/library/items/2EB85ITG) | Sec. II.A–B, Fig. 1, Eqs. (1)–(2), pp. 237–238; Table I, p. 238; Sec. V.B, Eq. (8), p. 239 | [04](04-cipk-cross-frequency-kernel.md) |
| **Jang & Meyer (2023)**, *FUSION*, pp. 1–8 (`arXiv:2306.06426v1`) | [Navigation in shallow water using passive acoustic ranging](zotero://select/library/items/NNK4ISH8) | Sec. II.A, Eqs. (1)–(2), pp. 2–3; Sec. II.B, Fig. 2, Eqs. (4), (6)–(9), pp. 3–4; Sec. IV.B, Fig. 6, pp. 6–7 | [04](04-cipk-cross-frequency-kernel.md) |
| **Geng (2016)**, *IEEE TKDE* (`arXiv:1408.6027v2`) | [Label Distribution Learning](zotero://select/library/items/FSQABNLF) | Sec. 1, pp. 1–3; Sec. 3, Eq. (1), p. 4; Sec. 4.2–4.3, Eqs. (5)–(7), pp. 4–6; Sec. 5.1, Fig. 3, pp. 6–7 | [05](05-ghld-label-distribution.md) |
| **Ge et al. (2022)**, *JASA* 151(6), 4140–4149 | [Label distribution-guided transfer learning for underwater source localization](zotero://select/library/items/DKJD5TP3) | Sec. I–II.C, Eqs. (4)–(13), pp. 4140–4143; Sec. III.A–B, Table II, pp. 4143–4146 | [05](05-ghld-label-distribution.md) |
| **Ioffe (2017)**, *NeurIPS* (`arXiv:1702.03275v2`) | [Batch Renormalization Towards Reducing Minibatch Dependence in Batch-Normalized Models](zotero://select/library/items/AQGHTG9A) | Sec. 1–3, Algorithm 1, pp. 1–4 (含零空间投影); Sec. 4, Figs. 2–3, pp. 4–6 | [06](06-scbrn-batch-renorm.md) |
| **Yang et al. (2025)** (`ADCRN`), *JASA* 158(4), 3017–3035 | [Underwater source localization via active deep complex residual network in a shallow-water waveguide](zotero://select/library/items/BMF9KUCI) | Abstract, p. 3017; Sec. III.A, p. 3020 起（复残差网络）; Sec. IV.D, pp. 3031–3033, Figs. 10–11（SWellEx-96 S5 水平阵） | [01](01-base-architecture.md) |
| **Watson (1964)**, *Sankhyā Ser. A* 26(4), 359–372 | [Smooth Regression Analysis](zotero://select/library/items/PRVADXKL) | Sec. 2, p. 361, Eqs. (2.14)–(2.15)（核加权回归估计） | [01](01-base-architecture.md), [03](03-urk-radial-kernel.md) |
| **Rakotonarivo & Kuperman (2012)**, *JASA* 132(4), 2218–2223（本地为 HAL 作者稿 `hal-01128131`，页码与期刊版不同） | [Model-independent range localization of a moving source in shallow water](zotero://select/library/items/G8VIQ82L) | Sec. II.A–B（声场差分与互相关）; Sec. III, Figs. 5–6（SWellEx-96 S5） | [04](04-cipk-cross-frequency-kernel.md) |
| **Yan et al. (2026)**, *JASA* 160(2), 1314–1327 | [Fusing line spectrum enhancement, physics-informed features, and data-driven models Underwater weak acoustic source ranging using deep learning](zotero://select/library/items/6RHXNG43) | Sec. II.A, p. 1316 起; Sec. III.A–D, pp. 1319–1323; Sec. IV.A, Table IV, pp. 1323–1324 | [04](04-cipk-cross-frequency-kernel.md) |

### 3.2 Zotero 未收录 PDF 的经典参考文献（1 篇）

| 参考文献 | 出版信息 / DOI | 状态声明与在体系中的参照位置 |
| :--- | :--- | :--- |
| **Nadaraya (1964)** | *Theory Probab. Appl.*, 9(1), 141–142 | **Zotero 未收录 PDF**；经典非参数核平滑回归公式原型（[分册 01](01-base-architecture.md)） |
