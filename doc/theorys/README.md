# `CPK-Net` 架构理论与机理分析文档总导航

> **体系定位**：本目录（`doc/theorys/`）系统阐述浅海垂直线列阵（VLA）全密度被动声源测距架构 **`CPK-Net`**（*Complex Prototype-Kernel Network*，复值原型核网络）及其退化基座 **`CPK-Base`** 的水声物理动机、严格数学形式化、白盒机理验证（覆盖专题 06–09 实证闭环）与学术文献差异边界，面向英文期刊论文（如 *JASA*）与中文学位论文撰写提供双通用权威参考。  
> **设计原则**：正文分册 [`00`](00-overall-framework.md)–[`09`](09-training-objective-and-degeneracy.md) 坚持**纯学术数学与物理表述**（去代码化）与**科学严密命名**；全部仓库源码路径、类名、行号锚点、历史专题工程代号、CLI 开关、单元测试与冻结审计账本统一归档于独立的 [工程实现与审计溯源总表](traceability.md)。

---

## 1. 全目录结构一览（12 份文档）

### 总纲与全局规范

| 文档 | 核心定位 | 适用撰写环节 |
| :--- | :--- | :--- |
| **[00. 总体架构理论框架与机制总览](00-overall-framework.md)** | `CPK-Net` / `CPK-Base` 设计哲学、端到端三通路架构图、**权威统一水声数学符号总表**、完整参数账本（含领域基线）与专题 06–09 **Mechanism–Evidence–Boundary 总表** | Method §总框架、Introduction 贡献总结、Table（参数/主结果）、Discussion 综合讨论 |

### 第一部分：`CPK-Base` 共享基座机制（`01`–`04`）

| 编号与文档 | 规范英文名称 / 缩写 | 核心理论与白盒实证覆盖 |
| :--- | :--- | :--- |
| **[01. 双流深度–空间滞后表征前端与无参相干描述符](01-base-dual-stream-stem.md)** | Dual-Stream Depth–Lag Front-End & $\mathbf{c}_{\mathrm{ind}}$ | 上三角列主序反演、按阵元索引滞后对角平均、保相平方根压缩、`SCM`（5+2 流）/`RBD`（4+2 流）对称构造、三维相干描述符（含零输入保护项边界）；专题 07/08 `SCM 17×1s` vs `RBD 9s` 对照分岔与 $\Delta c_{\mathrm{freq}}=+0.1479$ |
| **[02. 多尺度复值残差编码器](02-base-complex-res-backbone.md)** | Multiscale Complex Residual Encoder (**MCRE**) | 复卷积（50% 参数效率）、正则化 `ModReLU`（死区条件 $b < -\sqrt{\epsilon}$）、三分支 $3\times 3 + 1\times 5 + 1\times 1$ 与 $1/\sqrt{3}$ 合并缩放、四阶段前端网格名义感受野（$\mathrm{RF}_h = 17$）与模长全局平均池化 $\mathbf{h}$ |
| **[03. 保相频谱包络增广](03-base-filter-mix-augmentation.md)** | Phase-Preserving Spectral Envelope Augmentation (**PP-SEA**) | 特征域保相幅值增广：4 节点中心化分段线性 FilterAugment + 频轴对数 RMS 包络 Freq-MixStyle + $[0.35, 2.85]$ 近似互倒限幅；非零元素零相位畸变与相干描述符 $c_{\mathrm{spat}}$/$c_{\mathrm{freq}}$ 近似增益相消 |
| **[04. 轮末同步情景原型记忆库与批内连续排序对比正则](04-base-prototype-memory-rnc.md)** | Epoch-Synchronized Episodic Prototype Memory & In-Batch RnC | 训练分区零泄漏、批外有效槽 75% 情景子采样与带单身份回退的 LOO 屏蔽、轮末 EMA 同步、评估只读置换不变性、学习有界局部残差、批内无尺度 RnC 排序监督；专题 08 纯 NW 凸包界与最终预测逐窗审计（含 3 窗消融反例） |

### 第二部分：四项可独立开关的扩展机制（`05`–`08`，严格一开关一篇）

| 编号与文档 | 规范英文名称 / 缩写 | 核心理论与白盒实证覆盖 |
| :--- | :--- | :--- |
| **[05. 机制 ①：无增广原型同步与径向幅值核](05-module-radial-clean.md)** | Unaugmented-Prototype Radial-Norm Kernel (**`URK`**) | 训练态统计隔离无增广前向、学习特征对数均方根径向坐标 $e$、查询条件化截断平方径向惩罚与局部幅值差残差 $\Delta e$（`+70` 参数）；专题 08 522 检查点白盒探针（跨 CPA 特征偏移与 `Q4@12.5%` 饱和过约束） |
| **[06. 机制 ②：跨频干涉乘积核与幂律对比度校准](06-module-striation-product.md)** | Cross-Frequency Interference Product Kernel (**`CIPK`**) | `LayerNorm` 近似缩放抵消条件、评估期相干阻尼幂律对比度调节、全频分辨率 7 组跨频共轭统计、单层无位置编码 Conformer 与对数空间加性融合核；专题 08 纯跨频独立读出（`59.27 m`）与专题 09 单检查点 5 查询逐槽因子分解 |
| **[07. 机制 ③：样本量与核置信度双门控混合标签分布读出](07-module-hybrid-ld-readout.md)** | Gated Hybrid Label-Distribution Readout (**`GHLD`**) | 确定性训练样本量先验 $\rho_{\mathrm{sup}}(N_{\mathrm{tr}})$、直通梯度缩放、$K=64$ 静态高斯锚点连续期望读出、5 维启发式门控 $w_{\mathrm{ld}}$；专题 06/08 `bs=64` 联合训练效应（`+5.56 m`）vs `bs=16 @ 100%` 分支竞争（`-2.82 m`）解析 |
| **[08. 机制 ④：实虚解耦批重归一化](08-module-batch-renorm.md)** | Split-Complex Batch Renormalization (**`SC-BRN`**) | 24 复 / 48 实实例零额外参数实虚解耦重归一化、200 步线性预热 $(r_{\max}, d_{\max})$、单样本不更新计数安全回退、未截断等价条件与 $\epsilon>0$ 近似尺度正交性；专题 08 `100%/25%/12.5%` 对称消融与 `Q4@25%` 交互拐点（$I_{\mathrm{MAE}}=-8.47\text{ m}$，$p=0.071$） |

### 第三部分：全局联合优化与独立工程溯源

| 文档 | 核心定位 | 适用环节 |
| :--- | :--- | :--- |
| **[09. 联合训练目标、双态契约与退化代数](09-training-objective-and-degeneracy.md)** | 物理千米空间 7 项联合损失函数、训练/评估双态数学契约、四开关 $2^4 = 16$ 组合拓扑与 `CPK-Base` 构造性退化容差校验 | Method 末尾训练目标与退化校验、消融实验设计 |
| **[工程实现与审计溯源总表](traceability.md)** | 科学命名 ↔ 仓库工程名对照、权威符号 ↔ 源码变量对照、精确文件/类/方法/行号锚点、单测清单与专题 06–09 冻结哈希/审计账本 | 代码复核、审稿返修数据溯源、论文草稿统一校对 |

---

## 2. 按论文撰写任务快速查阅路线

- **撰写 Method（方法论）章节**：依次阅读 [`00`](00-overall-framework.md)（总架构图、符号表、参数表）→ [`01`](01-base-dual-stream-stem.md)–[`04`](04-base-prototype-memory-rnc.md)（精炼概括 `CPK-Base`）→ [`05`](05-module-radial-clean.md)–[`08`](08-module-batch-renorm.md)（逐节展开四大机制）→ [`09`](09-training-objective-and-degeneracy.md)（损失函数与退化恒等式）。
- **撰写 Results（实验与消融）章节**：先看 [`00`](00-overall-framework.md) §5 主矩阵与总分工表，再按各机制分册 [`05`](05-module-radial-clean.md)–[`08`](08-module-batch-renorm.md) 与 [`04`](04-base-prototype-memory-rnc.md) 的“白盒机理验证”一节直接提取 `bs=16/64` 对称 LOO、522 检查点探针、192 槽 ANOVA 与逐支持槽乘积核因子分解数据；完整实验报告外链见 [专题 06](../report/06-bridge-proto-sota-report.md)、[专题 07](../report/07-full-matrix-bridge-proto-report.md)、[专题 08](../report/08-jasa-supplemental-mechanisms-report.md) 与 [专题 09](../report/09-field-baselines-cross-density-report.md)。
- **撰写 Discussion（机理讨论与局限性）章节**：直接汇集每篇篇首**论文写作速查卡**中的“审稿边界红线”与 [`00`](00-overall-framework.md) §5.2 总分工矩阵的适用边界列。
- **撰写学位论文（完整理论推导与文献综述）**：通读 [`00`](00-overall-framework.md)–[`09`](09-training-objective-and-degeneracy.md) 全部数学命题/证明与“与既有文献的本质差异对照”表。
- **核对代码实现或更新草稿记号**：直接检索 [工程实现与审计溯源总表](traceability.md)。

---

## 3. 完整参考文献总映射表

本目录严格区分**已下载并逐页核验的 16 篇本地 PDF**（全部位于 [架构参考论文索引](../papers_reference/architecture_papers/README.md)）与**未附本地 PDF 的 5 篇经典/补充文献**（绝不编造未见页码或公式号）。

### 3.1 本地 PDF 已核验文献（16 篇，100% 覆盖 `architecture_papers/`）

| 参考文献 | 本地 PDF 链接 | 核验章节 / 页码 / 公式范围 | 对应理论分册 |
| :--- | :--- | :--- | :---: |
| **Niu, Reeves, & Gerstoft (2017)**, *JASA* 142(3), 1176–1188 | [Source localization in an ocean waveguide using supervised machine learning.pdf](<../papers_reference/architecture_papers/Source localization in an ocean waveguide using supervised machine learning.pdf>) | Sec. II.A, p. 1177, Eqs. (1)–(3); Sec. IV.B, p. 1183 | [01](01-base-dual-stream-stem.md) |
| **Trabelsi et al. (2018)**, *ICLR* (`arXiv:1705.09792v4`) | [Deep Complex Networks.pdf](<../papers_reference/architecture_papers/Deep Complex Networks.pdf>) | Sec. 3.1–3.7, pp. 4–8, Eqs. (1)–(10); Sec. 4.1, pp. 8–9, Tables 1–2; Sec. 6.2–6.7, pp. 15–19, Eqs. (11)–(14) | [02](02-base-complex-res-backbone.md), [08](08-module-batch-renorm.md) |
| **Arjovsky, Shah, & Bengio (2016)**, *ICML* (`arXiv:1511.06464v4`) | [Unitary Evolution Recurrent Neural Networks.pdf](<../papers_reference/architecture_papers/Unitary Evolution Recurrent Neural Networks.pdf>) | Sec. 4.1–4.2, pp. 3–4, Eqs. (7)–(8) (`modReLU`) | [02](02-base-complex-res-backbone.md) |
| **Nam, Kim, & Park (2022)**, *ICASSP* (`arXiv:2110.03282v4`) | [FilterAugment An Acoustic Environmental Data Augmentation Method.pdf](<../papers_reference/architecture_papers/FilterAugment An Acoustic Environmental Data Augmentation Method.pdf>) | Sec. 2–3, pp. 2–3, Figs. 1(c), 2(b) (Linear Type 5 步算法); Sec. 4.2, p. 4 | [03](03-base-filter-mix-augmentation.md) |
| **Zhou, Yang, Qiao, & Xiang (2021)**, *ICLR* (`arXiv:2104.02008v1`) | [Domain Generalization with MixStyle.pdf](<../papers_reference/architecture_papers/Domain Generalization with MixStyle.pdf>) | Sec. 2.1–2.2, pp. 2–3, Eqs. (1)–(7), Fig. 2(b); Appendix A.1 Algorithm 1, p. 13 | [03](03-base-filter-mix-augmentation.md) |
| **Kim et al. (2022)**, *Interspeech* (`arXiv:2206.12513v1`) | [Domain Generalization with Relaxed Instance Frequency-wise Normalization for Multi-device Acoustic Scene Classification.pdf](<../papers_reference/architecture_papers/Domain Generalization with Relaxed Instance Frequency-wise Normalization for Multi-device Acoustic Scene Classification.pdf>) | Sec. 2–3, pp. 1–3, Eqs. (1)–(2), Figs. 1–2; Sec. 4.3 & Table 2, pp. 3–4 (`Freq-MixStyle`) | [03](03-base-filter-mix-augmentation.md) |
| **Snell, Swersky, & Zemel (2017)**, *NeurIPS* (`arXiv:1703.05175v2`) | [Prototypical Networks for Few-shot Learning.pdf](<../papers_reference/architecture_papers/Prototypical Networks for Few-shot Learning.pdf>) | Sec. 2.2, Eqs. (1)–(2), p. 2; Sec. 2.3, Eqs. (3)–(6), p. 3; Sec. 2.4, Eqs. (7)–(8), p. 4; Sec. 2.6 & Table 5, pp. 4, 13 | [04](04-base-prototype-memory-rnc.md), [05](05-module-radial-clean.md) |
| **Vinyals et al. (2016)**, *NeurIPS* (`arXiv:1606.04080v2`) | [Matching Networks for One Shot Learning.pdf](<../papers_reference/architecture_papers/Matching Networks for One Shot Learning.pdf>) | Sec. 2.1, Eq. (1), p. 3; Sec. 2.1.1–2.2, Eq. (2), pp. 3–4; Sec. 5, p. 8 | [04](04-base-prototype-memory-rnc.md) |
| **Zha et al. (2023)**, *NeurIPS* (`arXiv:2210.01189v2`) | [Rank-N-Contrast Learning Continuous Representations for Regression.pdf](<../papers_reference/architecture_papers/Rank-N-Contrast Learning Continuous Representations for Regression.pdf>) | Sec. 3, Eqs. (1)–(3), pp. 3–4; Sec. 4, Def. 1 & Thms. 1–3, pp. 4–5; Sec. 5 & Table 6(a)–(c), pp. 6, 9（含单阶段 `regularization` 与 `cosine` 对照；注：NeurIPS 正式版与本地 `arXiv:2210.01189v2` PDF 为 Table 6 与 App. G.3 Table 10，arXiv HTML 版顺移为 Table 5 与 Table 9）; App. A–B & G.3, pp. 14–17, 21 | [04](04-base-prototype-memory-rnc.md), [09](09-training-objective-and-degeneracy.md) |
| **Zhao et al. (2026)**, *Remote Sens.* 18(9), 1343 | [MTCL-Net A multi-task contrastive learning network for underwater acoustic source ranging.pdf](<../papers_reference/architecture_papers/MTCL-Net A multi-task contrastive learning network for underwater acoustic source ranging.pdf>) | Sec. 2.1–2.4, Eqs. (5)–(9), pp. 3–8; Sec. 3.2.2–3.2.3（边界分析与仿真源域 $\Delta r=30\text{ m},\,\Delta d=25\text{ m}$ 矩形近邻）, pp. 13, 16–18 | [04](04-base-prototype-memory-rnc.md), [09](09-training-objective-and-degeneracy.md) |
| **Gulati et al. (2020)**, *Interspeech* (`arXiv:2005.08100v1`) | [Conformer Convolution-augmented Transformer for Speech Recognition.pdf](<../papers_reference/architecture_papers/Conformer Convolution-augmented Transformer for Speech Recognition.pdf>) | Sec. 2, Figs. 1–4, Eq. (1), pp. 1–3; Table 1, p. 3; Sec. 3.4 & Tables 3–7, pp. 3–4 | [06](06-module-striation-product.md) |
| **Vo et al. (2025)**, *EUSIPCO*, pp. 236–240 (`arXiv:2506.17409`) | [Adaptive control attention network for underwater acoustic localization and domain adaptation.pdf](<../papers_reference/architecture_papers/Adaptive control attention network for underwater acoustic localization and domain adaptation.pdf>) | Sec. II.A–B, Fig. 1, Eqs. (1)–(2), pp. 237–238; Table I, p. 238; Sec. V.B, Eq. (8), p. 239 | [06](06-module-striation-product.md) |
| **Jang & Meyer (2023)**, *FUSION*, pp. 1–8 (`arXiv:2306.06426v1`) | [Navigation in shallow water using passive acoustic ranging.pdf](<../papers_reference/architecture_papers/Navigation in shallow water using passive acoustic ranging.pdf>) | Sec. II.A, Eqs. (1)–(2), pp. 2–3; Sec. II.B, Fig. 2, Eqs. (4), (6)–(9), pp. 3–4; Sec. IV.B, Fig. 6, pp. 6–7 | [06](06-module-striation-product.md) |
| **Geng (2016)**, *IEEE TKDE* (`arXiv:1408.6027v2`) | [Label Distribution Learning.pdf](<../papers_reference/architecture_papers/Label Distribution Learning.pdf>) | Sec. 1, pp. 1–3; Sec. 3, Eq. (1), p. 4; Sec. 4.2–4.3, Eqs. (5)–(7), pp. 4–6; Sec. 5.1, Fig. 3, pp. 6–7 | [07](07-module-hybrid-ld-readout.md) |
| **Ge et al. (2022)**, *JASA* 151(6), 4140–4149 | [Label distribution-guided transfer learning for underwater source localization.pdf](<../papers_reference/architecture_papers/Label distribution-guided transfer learning for underwater source localization.pdf>) | Sec. I–II.C, Eqs. (4)–(13), pp. 4140–4143; Sec. III.A–B, Table II, pp. 4143–4146 | [07](07-module-hybrid-ld-readout.md) |
| **Ioffe (2017)**, *NeurIPS* (`arXiv:1702.03275v2`) | [Batch Renormalization Towards Reducing Minibatch Dependence in Batch-Normalized Models.pdf](<../papers_reference/architecture_papers/Batch Renormalization Towards Reducing Minibatch Dependence in Batch-Normalized Models.pdf>) | Sec. 1–3, Algorithm 1, pp. 1–4 (含零空间投影); Sec. 4, Figs. 2–3, pp. 4–6 | [08](08-module-batch-renorm.md) |

### 3.2 未附本地 PDF 的补充与经典参考文献（5 篇）

| 参考文献 | 出版信息 / DOI | 状态声明与在体系中的参照位置 |
| :--- | :--- | :--- |
| **Yang, Wu, Jiang, & Duan (2025)** (`ADCRN`) | *J. Acoust. Soc. Am.*, 158(4), 3017–3035 (`10.1121/10.0039579`) | **未附本地 PDF**（付费出版物）；作为水声复值残差网络先行实践背景参照（[分册 02](02-base-complex-res-backbone.md)） |
| **Nadaraya (1964)** | *Theory Probab. Appl.*, 9(1), 141–142 | **未附本地 PDF**；经典非参数核平滑回归公式原型（[分册 04](04-base-prototype-memory-rnc.md)） |
| **Watson (1964)** | *Sankhyā Ser. A*, 26(4), 359–372 | **未附本地 PDF**；经典非参数核平滑回归公式原型（[分册 04](04-base-prototype-memory-rnc.md)） |
| **Rakotonarivo & Kuperman (2012)** | *J. Acoust. Soc. Am.*, 132(4), 2218–2223 | **未附本地 PDF**；无模型声场差分原理（由 Jang & Meyer 2023 Sec. II.A 综述引用，[分册 06](06-module-striation-product.md)） |
| **Yan et al. (2026)** | *J. Acoust. Soc. Am.*, 160(2), 1314–1327 (`10.1121/10.0044574`) | **未附本地 PDF**（付费出版物）；水声线谱增强与物理+Transformer 背景参照（[分册 06](06-module-striation-product.md)） |
