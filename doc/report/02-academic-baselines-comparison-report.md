# 专题 02：水声测距方法实现复核与同协议评估

复核日期：2026-11-09。本版依据经典学习/物理方法原文审计（见[第 2.1 节](#21-经典学习与物理方法原文逐项核对)）与神经方法原文审计（见[第 2.2 节](#22-神经方法原文与共享组件逐项核对)）更正方法身份、比较条件及结论强度。审计中的论文页码、公式和修复前源码位置是具体证据入口。本版不将历史实现结果改称原论文结果，分别登记核心实现验收、短程闭环与正式评估状态；本轮59个有效槽与3条LFv1替代链已完成远端验收；完整论文训练阶段与独立环境泛化仍按下文限制解释。

**追加复核：完整核心与流程已补齐，仍不能称原文逐项完全复现。** [第 5 节](#5-修复实现验收与正式评估结果)保留的是检查点 `30cdc1e` 之前完成的适配实验；ACA紧凑网络、LD从头训练与MTCL同域消融不能满足完整原方法要求。完整作者ACA候选、SIO读取、原生KRAKEN多环境仿真及实际两阶段迁移已另设模块。LD完整20+30轮与MTCL完整200+50轮均已完成，原生派生协议留出MAE/RMSE分别为1.043304/1.917046 km、0.844648/1.385098 km，均未重现论文精度；ACA完整100+30+30轮已完成，S59在0%/15%/30%标签预算下MAE为332.739/63.976/39.512 m。Niu2019九网已完成，36个S5事件MAE为4789.615 m；新统一Q的36个正式运行也已完成，ACA/LD/MTCL四Q等权MAE分别为92.926±2.511、111.147±4.125、171.433±1.243 m。正式结果与组件证据、材料及门禁统一记录在[第 6 节](#6-完整方法补齐独立运行与结果边界)。以下历史指标未被改写或重新归因。

## 1. 当前结论与历史证据

此前已完成NiuFNN、ACA/LD/MTCL核心任务适配、GRNN同索引holdout及LFDMFP压力GL8 v2的实现与远端验收，17个run的59有效槽和3条LF替代链全部通过。这批适配结果支持本S5固定协议下的描述：GRNN与MTCL同域消融四Q平均MAE接近（117.904m与118.154±7.461m），不能据约0.250m差声称稳定优劣；LFv2积分证书通过仍伴随较大海试误差。完整表、输入差异与未复现的论文训练阶段见[第 5 节](#5-修复实现验收与正式评估结果)。

专题 02 的历史预测和日志仍有保留价值，但此前“学界方法同协议复刻”的表述超过了实际实现范围。历史 `niu_Classifier`、`aca_ResConformer`、`mtcl_Net` 和 `complex_FreqResNet_LD` 是本项目借鉴变体；旧 `LFDMFP` 与 Song 2024 的核心运算不等价。`ResNet18/50` 是通用二维回归基线。GRNN 的高斯核与 SCM 输入基本符合所引方法，但原实验的参考集和调参切分不符合本项目神经网络的同索引比较条件。

历史报告保存在[审计前完整快照](../../archive/source/topic02-pre-audit/doc/report/02-academic-baselines-comparison-report.md)，其中保留全部逐象限指标、预测图件引用及附录完整 run ID。原表共122行，对应121个唯一 run；共享或重复引用不能计作额外独立实验。历史运行的 `PASS` 表示相应冻结源码、配置与交付流程通过，不证明原方法复现一致，也不证明物理解释正确。

| 证据 | 可追溯入口 | 本版用途 |
|---|---|---|
| 历史11种实现的Q1–Q4统计及Q5辅线 | [原报告第二、四节及附录](../../archive/source/topic02-pre-audit/doc/report/02-academic-baselines-comparison-report.md) | 记录原实现的数值表现，不作为修复后排名 |
| 经典方法原文与实现差异 | [第 2.1 节：Niu、GRNN、ResNet、Bartlett和LFDMFP审计](#21-经典学习与物理方法原文逐项核对) | 确定必须保留的核心与重跑范围 |
| 神经方法原文与实现差异 | [第 2.2 节：ACA、MTCL、LD及共享组件审计](#22-神经方法原文与共享组件逐项核对) | 区分必要适配、借鉴改写和缺失阶段 |
| 同一录音的小样本项目变体 | [专题03修订报告](03-small-sample-architecture-report.md) | 保留历史指标，限制消融和泛化解释 |

## 2. 原方法、必要适配与项目变体

“忠实核心”指输入、运算、目标与读出保留原文的关键机制；“必要适配”指明示的阵元/频点数量、距离范围、独立验证、输出接口和训练预算选择；“借鉴变体”指改变关键表征、主干或目标。完整方法还必须包含原文要求的仿真、迁移和训练阶段。实现部分核心或从头训练不能称完整论文复现。

| 原方法或基线 | 忠实核心及可接受适配 | 历史实现身份 | 本轮修复/扩展与尚未复现部分 |
|---|---|---|---|
| Niu 2017 FNN | 单快拍单位范数声压的平均SCM，上三角实虚部跨频拼接；单隐藏Sigmoid、Dropout、硬标签CE、argmax距离类。频点数、训练距离支持和K可明确适配 | `niu_Classifier` 有根号压缩、LayerNorm、三层GELU、Gaussian KL、回归目标和期望读出，是软标签MLP变体 | 已实现并验收 `NiuFNN` 核心路径；K=64与训练集物理距离bin属于统一协议适配。原文138类、单频/66频、训练预算及数据时段不照搬为已重现。RBD只能另标输入迁移 |
| Wang & Peng 2018 GRNN | 欧氏距离高斯核、参考标签归一加权；SCM压缩排列适配不改变欧氏距离。原文随机k折MAPE可保留为独立论文协议 | 旧Q实验随机CV在W9重叠窗间可能共享原始采样，且全量建库额外使用了神经网络验证/gap样本 | 新增同协议路径采用相同时间阻隔train/val索引，sigma只在验证集选、参考库仅拟合训练子集。此选择与原文随机CV分别披露，不能把内部选择泄漏风险扩大为已发现跨CPA测试泄漏 |
| Niu 2019 magnitude-only ResNet | 单水听器原始声压模值、全向量及分段归一、一维ResNet50、粗细距离/深度硬分类、大规模环境仿真训练 | 当前 `ResNet18/50` 消费SCM/RBD实虚双通道，采用二维视觉骨干和标量回归 | 保留通用二维回归基线标签。独立S5宽带MAG路线已完成全部九网训练和36事件评估，实测表现很差；频带、环境先验与仿真计算规模适配单列，不以旧二维基线评价原论文路线 |
| 固定环境 Bartlett | 单位replica的SCM二次型及多频非相干汇总；输入的逐快拍归一约定另行披露 | `Bartlett_MFP` 可作为固定 `.env` 下的非相干Bartlett基准；RBD含波束域投影适配 | 未实现Musil的距离相关环境反演，也未实现Gemba的多频SBL。简正波自一致性不等于KRAKEN或真实海洋场独立验证 |
| Song 2024 LFDMFP | 同步复声压与replica先形成复数匹配幅度；完整水柱深度积分后取模，再扣除两个自谱项，以成本argmin估距离 | 旧实现对频率间SCM/RBD做逐元素差频积并二维寻峰，缺少原文积分与自谱扣除 | 已实现同步复频域快拍sidecar及独立算法版本校验；W9跨快拍/多频对聚合是本项目必要扩展。缺sidecar应拒绝。原RBD Q5不自然支持该方法，不能复制pressure结果充数 |
| Vo 2025 ACA-Net | 原始音频生成Log-Mel与GCC-PHAT；原式AGC、双ResNet分支、可学习2×2共享融合和时序Conformer；MSE回归 | `aca_ResConformer` 用归一化SCM/RBD能量–相位和频率注意力，缺少原始Log-Mel/GCC-PHAT及原AGC，是项目变体 | 第5节 `ACA_Paper` 为四阵元紧凑适配。新增 `ACA_Author` 使用21阵元、210对及40,502,545参数，作者历史源码特征/前向数值对照通过，S5→S59完整流程与独立Q路线见第6节；候选版本与论文定稿的唯一对应尚未证实 |
| Ge 2022 LD-TL | SCM、论文1D-CNN、高斯物理标签（40m）、soft CE、argmax、按样本动态标签更新，以及仿真预训后实测微调 | `complex_FreqResNet_LD` 是项目复残差主干加固定标准化高斯KL/期望头与回归损失，没有原网络、动态更新或迁移阶段 | 第5节 `LD_Paper` 是从头消融，物理grid及标签状态可追溯。第6节已完成真实九频KRAKEN预训练20轮→364实测拟合30轮，保持完整网络与源类别轴；源网格、类别映射、优化器和切分为预先披露重建，精度未重现 |
| Zhao 2026 MTCL-Net | 完整Hermitian SCM、共享ResNet18、两距离任务与Siamese margin目标；标准/扰动环境按距离和深度配对，预训后冻结骨干微调 | `mtcl_Net` 是项目复残差单距离头加连续距离核KL，无跨环境双域、深度配对及冻结微调 | 第5节为 `single_domain_range_ablation`。新增真实标准/32扰动环境、30m/25m配对、完整ResNet18预训练与S头冻结微调流程通过门禁，正式结果见第6节；三个标量头、margin=1及S分支为明确重建，原文矛盾未伪装成已解决的作者配置 |
| 本项目复数模型 | `complex_CNN`、`complex_FreqResNet` 及LD/CL/Conformer扩展按项目源码定义 | 属于本项目模型或历史锚点 | 可报告同一任务下的经验表现，不借论文命名追加物理准确性或未知环境泛化能力 |

ACA-Net出处为EUSIPCO 2025；MTCL-Net出处为Remote Sensing 2026，不能标为JASA。对固定高斯目标，KL与soft CE的预测梯度等价；LD历史变体的关键差异是额外回归损失、期望读出、主干与训练阶段，不能仅凭“使用KL”判错。

### 2.1 经典学习与物理方法原文逐项核对

本小节记录修复前源码与本地存档原文（`doc/papers_reference/selected_papers/`，页码按 PDF 文件页计数）的逐项对照；代码行号对应审计开始时的实现，后续修复不覆盖历史运行。

1. **Niu 2017 分类 FNN**（*Source localization in an ocean waveguide using supervised machine learning*）：

| 维度 | 原文证据 | 修复前源码 | 评价与修复要求 |
|---|---|---|---|
| 特征 | PDF p.3 Eq.(2–3)：每快拍声压向量单位范数化，再平均外积；只取上三角及对角实虚部，跨频拼接 | `feature_math.py:158–164` SCM 与此一致；`niu_classifier.py:79–84` 额外缩放、复幅值根号压缩、LayerNorm | SCM 存储适配合理；额外非线性前端不是论文要求，已在 `NiuFNN` 移除 |
| 架构 | p.3 Eq.(5–7)：输入—单隐藏层—输出；隐藏激活 logistic sigmoid | `niu_classifier.py:51–70` 三隐藏层、LayerNorm、GELU | 恢复单隐藏层 `Linear → Sigmoid → Dropout → Linear(K)` |
| 标签/损失 | p.3 Eq.(4) 等宽距离 bin 的 one-hot；p.4 Eq.(9–13) softmax + CE（等价 one-hot KL） | `niu_classifier.py:71–76,95–102` 高斯软标签 KL；`training_utils.py:95–106` 另叠主回归损失 | 恢复纯硬标签 CE（`compute_loss` 独立定义），不叠 SmoothL1 或高斯 KL |
| 读出 | p.3 明确 softmax 最大值对应预测距离 | `niu_classifier.py:86–93` 概率加权期望 | 恢复 argmax bin 中心读出；bin 仅由训练集确定并写入 checkpoint |
| 学习参数与划分 | p.9：10 个连续 1 s 快拍、138 类覆盖 0.1–3 km，隐藏 128（单频）/1024（66 频），dropout 0.5，Adam lr 0.01、最多 1000 步 | Q 协议 100 epochs、batch64、lr3e-4、输入22/64频点及S1/W9、跨 CPA 协议 | `NiuFNN` 采用隐藏 1024、dropout 0.5、K=64 等宽训练距离 bin；频点、K 与训练预算列为同协议适配，RBD 另标输入迁移 |

2. **Wang & Peng 2018 GRNN**（*Underwater acoustic source localization using generalized regression neural network*）：
   - PDF p.4 的核网络公式以欧氏距离形成高斯响应，再将参考标签作归一加权；`grnn/model.py:119–142` 的 `cdist`、指数权重与归一读出一致（逐行减最小距离仅作数值稳定，不改变权重比）。PDF p.5 Eq.(11–12) 的逐快拍单位范数声压、SCM 平均及上三角实虚拼接与 `feature_math.py:158–164`、`grnn/data.py:38–85` 一致。
   - **同协议公平性修复**：旧 `grnn/cli.py:210–216` 在样本层随机分折，Q3/Q4 的 W9 窗口相邻样本仅差 1 秒，不同 CV 折共享原始采样（属内部 sigma 选择泄漏风险，非跨 CPA 测试泄漏）；且旧实现以整个 train HDF5 建库，比神经网络多使用了验证及 gap 样本（如 800/700 参考窗 vs. 神经网络 Q3/Q4 的 560/480 训练窗）。新增 `periodic_blocked` 模式复用公共切分函数与时间支持区间，sigma 仅在同索引验证集按 MAPE 选择，最终参考库仅保存对应训练子集；旧 `legacy` 随机 CV 模式保留给专题 03 历史复现，不混入同协议排名。

3. **Niu 2019 magnitude-only ResNet**（*Deep-learning source localization using multi-frequency magnitude-only data*）：

| 原文机制 | 原文位置 | 旧 `ResNet18/50` 差异 | 独立补齐路线 |
|---|---|---|---|
| 单水听器多频声压模值 $q_f=|p_f|$ | PDF p.3 Eq.(1–2) | 消费阵列 SCM/RBD 复实虚双通道 | 独立 `MAG/Niu2019` 提取最深单水听器 200–400 Hz 宽带模值 |
| 全向量 min-max 后分段最大值归一（段长20） | p.3 Eq.(3–4) | 无该前端；SCM/RBD 归一不恢复跨频绝对幅值 | 完整实现全向量 min-max 与 20 频点分段最大值归一 |
| 一维 ResNet50（去掉 maxpool）与 9 个粗细分类器 | p.4–5 Table I / Fig.3 / p.7 Eq.(12) | torchvision 二维 ResNet18/50 单模型标量回归 | 独立实现 9 个无 maxpool 一维 ResNet50 分类器，按粗距离 argmax 路由细距离/深度 |
| KRAKEN 多环境仿真训练与独立环境验证 | p.6–7 Tables II–III | 数百实测训练窗直接回归 | 16/4/4 独立仿真环境（69,120 样本）训练/验证/测试，详见[第 6.2 节](#62-niu2019宽带独立评测)与[第 6.5 节](#65-niu2019独立宽带路线的信号证据与冻结方案) |

4. **Bartlett、range-dependent MFI 与 SBL 的引用边界**：
   - Musil 1999（PDF p.2–4 Eq.(3–5)）结合距离相关传播与 downhill simplex 环境/几何参数反演；Gemba 2017（PDF p.3–5 Table I）核心是多快拍、多频稀疏贝叶斯学习（SBL）。当前 `mfp/processors.py` 仅实现固定 `.env` 下的单位 replica 非相干 Bartlett 基准（可引用 Gemba p.3 Eq.(1–2) 的 Bartlett 对照式），未实现距离相关环境反演或 SBL。

5. **Song 2024 LFDMFP：运算、输入与 HDF5 信息充分性**（*Source range estimation using linear frequency-difference matched field processing in a shallow water waveguide*）：
   - **原文公式**：令同步频域快拍为 $p_f\in\mathbb{C}^E$，位置 replica 为 $g_f(r,z)\in\mathbb{C}^E$。
     1. PDF p.3 Eq.(3) 复数归一化匹配幅度（保留复数相位，不提前取模平方）：
        $$E_f(r,z) = \frac{g_f(r,z)^H p_f}{\|g_f(r,z)\|_2 \|p_f\|_2}$$
     2. PDF p.4 Eq.(5–6) 对完整水柱深度 $H$ 积分后取外层模值：
        $$\Gamma_{ab}(r) = \left|\int_0^H E_b(r,z)\, E_a^*(r,z)\, dz\right|$$
     3. PDF p.5 Eq.(11–14) 自谱 $\Gamma_{aa}(r)=\int_0^H |E_a(r,z)|^2 dz$（同理 $\Gamma_{bb}$）与成本最小化：
        $$C_{ab}(r) = \left|2\Gamma_{ab}(r) - \Gamma_{aa}(r) - \Gamma_{bb}(r)\right|, \qquad \hat{r} = \arg\min_r C_{ab}(r)$$
     4. PDF p.6 Eq.(15)：先估距离 $\hat{r}$，再在该距离处用单频 $|E_f(\hat{r},z)|$ 辅助估深度。
   - **历史实现差异与 HDF5 充分性**：旧实现计算已平均 SCM/RBD 的逐元素 Hadamard 跨频积并在二维距离—深度网格寻峰，缺少跨阵元复数匹配幅度、水柱积分与自谱扣除。由于 `/X` 只保存各频率边缘二阶统计，W9 平均 SCM 无法恢复同步快拍的跨频相位结构。因此新增 `/pressure/snapshots` 保存同步未归一化复声压 `[sample,snapshot,element,frequency,real_imag]`；每个同步快拍与预声明有效频对（$0<\Delta f\le 25\text{ Hz}$）独立计算标量成本后等权平均，再按距离 argmin。开放 GL8 求积与算子收敛门禁见[第 5.6 节](#56-lfdmfp全水柱开放gl8算子与收敛证书)。

### 2.2 神经方法原文与共享组件逐项核对

本小节汇总三篇神经方法本地存档原文与修复前源码的对照，以及对专题 03 共享组件的影响范围。

| 原文 | 页码规则 | 可核实出处 |
|---|---|---|
| [Vo et al., Adaptive Control Attention Network for Underwater Acoustic Localization and Domain Adaptation](<../papers_reference/selected_papers/Adaptive control attention network for underwater acoustic localization and domain adaptation.pdf>) | PDF 第 1–5 页 = 印刷页 236–240 | EUSIPCO 2025（非 IEEE J. Ocean. Eng.） |
| [Zhao et al., MTCL-Net: A Multi-Task Contrastive Learning Network for Underwater Acoustic Source Ranging](<../papers_reference/selected_papers/MTCL-Net A multi-task contrastive learning network for underwater acoustic source ranging.pdf>) | PDF 页码 = 论文页码，1–25 | Remote Sensing 2026, 18, 1343，DOI `10.3390/rs18091343`（非 JASA） |
| [Ge et al., Label distribution-guided transfer learning for underwater source localization](<../papers_reference/selected_papers/Label distribution-guided transfer learning for underwater source localization.pdf>) | PDF 第 1 页为封面；第 2–11 页 = 正文 4140–4149 | JASA 2022, 151(6), 4140–4149，DOI `10.1121/10.0011741` |

1. **ACA-Net（Vo et al., 2025）**：

| 项目 | 原文证据 | 旧变体 `aca_ResConformer` | 新增模块处理 |
|---|---|---|---|
| 输入表征 | p236–238 §II.A/§III：Log-Mel 与 GCC-PHAT 双分支；STFT 40 样本 Hann 窗、50% 重叠 | `_ScmEnergyPhaseStem`：归一化 SCM 对角 log 与空间滞后软白化 cos/sin；离散选频已丢弃片段内 STFT 时序与跨频总能量 | 新增 `/aca`（4阵元紧凑适配 `ACA_Paper`）与 `/aca_author`（21阵元/210对原生特征 `ACA_Author`），直接从原始音频计算 |
| AGC | p238 式 (1)–(2)：$E=N^{-1}\sum_i x_i^2$，$x_{\text{adaptive}}=[(E_{\text{target}}/(E+\epsilon)-1)\alpha+1]x$，$E_{\text{target}}=1,\alpha=0.2,\epsilon=10^{-6}$ | `LearnablePerFreqAGC`：逐频空间标准化、可训练 gain/bias 与 Conv1d 门控 | 按原式实现无学习参数能量 AGC（`ACA_Author` 对齐作者源码拼接 14,784 维联合能量） |
| 编码器及融合 | p237 Fig.1：双分支 ResNet、时序 Conformer、可学习 2×2 共享权重，参数量 40,502,545；p238 式 (3) MSE | 紧凑实值残差双编码器（约 156.5k 参数）、频率序列注意力、SmoothL1 | `ACA_Paper` 为紧凑适配；`ACA_Author` 完整对齐作者候选 `ACA_DTNET1`（40,502,545 参数、MSE 回归、S5→S59 微调） |

2. **MTCL-Net（Zhao et al., 2026）**：

| 项目 | 原文证据 | 旧变体 `mtcl_Net` | 新增模块处理 |
|---|---|---|---|
| 输入与网络 | p5 式 (2)–(4)：完整 Hermitian SCM 实虚堆叠 $L\times L\times 2F$；p4/p8 §2.4：共享 ResNet18 + CNN-S/CNN-P 距离分支与 CNN-SPS 对比分支（每分支两层 3×3 卷积、FC256） | `ScmDualStreamStem` 双流复残差 + 单回归头 + 64 维归一化投影头 | `MTCL_Paper` 从上三角无损重建 Hermitian SCM $[B,2F,L,L]$，采用共享 ResNet18 与三个任务分支 |
| 域配对与损失 | p5–7 §2.3 式 (5)：标准/扰动环境同时按距离（30 m）和深度（25 m）邻域配对（1:1）；p7–8 式 (6)–(9)：$L_{sps}=(2N)^{-1}\sum_i [y_i D_i^2 + (1-y_i)\max(\text{margin}-D_i,0)^2]$，总损失 $\text{MSE}_s+\text{MSE}_p+0.1L_{sps}$ | 同批单域距离核 KL：$p_{ij}\propto e^{-|r_i-r_j|/0.08}$，$q_{ij}\propto e^{u_i^T u_j/0.15}$，叠加 $0.25\,\text{KL}(p\|q)$ 与主 SmoothL1 | 第 5 节为单域距离消融（`single_domain_range_ablation`）；第 6 节通过 `simulation_bank.py` 与 `neural/transfer/` 执行标准+32扰动环境各 36,040 样本双域预训练与冻结主干/BN 的 S 头微调 |

3. **LD-TL（Ge et al., 2022）**：

| 项目 | 原文证据 | 旧变体 `complex_FreqResNet_LD` | 新增模块处理 |
|---|---|---|---|
| 特征与架构 | p4141–4145 式 (2)–(3)、表 I：单快拍 SCM，9 浅源频点；1D Conv128 k5 → MaxPool2 → Conv128 k3 → MaxPool2 → FC2048 → 165，ReLU、dropout 0.3 | 双流复残差主干、64 维投影、64 个标准化锚点 $[-2.2, 2.2]$ | `LD_Paper` 实现原表 I 的 1D-CNN 结构与 165 类物理距离网格 |
| 标签分布、损失与读出 | p4142–4143 式 (5)–(10)、(13)：物理距离高斯 $\sigma=0.04\text{ km}$，soft CE，argmax 类别对应距离 | 标准化宽度 $\sigma=0.12\,y_{\text{std}}$，0.15 倍 KL 叠加主 SmoothL1，期望值读出 | `LD_Paper` 使用固定 $\sigma=0.04\text{ km}$ 物理高斯、纯 soft CE 与 argmax 读出 |
| 动态更新与迁移 | p4142–4145 式 (11)–(12)、表 V：预测落入真值 $\pm\epsilon$（$\epsilon=0.1$）相对范围时按 $\alpha=0.5$ 混合更新标签分布；53,130 仿真预训 20 轮 → 364 实测微调 30 轮 | 固定高斯无跨 epoch 更新，从头训练 100 轮 | 按稳定样本 ID 持久化/恢复跨 epoch 动态标签状态；第 5 节为从头消融，第 6 节完成 9 频 KRAKEN 53,130 样本预训练 20 轮与实测 30 轮微调 |

4. **专题 03 与共享源码的影响边界**：

| 共享组件位置 | 核对结论 | 处理方式 |
|---|---|---|
| `heads.py:312–338`、`complex_freq_resnet_ld_mtcl.py`、`complex_freq_conformer_ld.py` | 共享 `mtcl_contrastive_loss` 是本项目指数绝对距离核 KL（$e^{-|\Delta r|/\tau_r}$），非 Zhao 式 (6) Siamese margin，也非高斯核 | 更正 docstring 与报告归属；保留原函数行为以维持专题 03 历史结果可复现 |
| [专题03报告](03-small-sample-architecture-report.md) 历史权重描述 | 历史 `mtcl_Net` 的 $\lambda_{cl}=0.25$，而 `complex_FreqResNet_LD_MTCL` 为 $0.20$ | 已在专题 03 报告更正实际参数，撤回“严格 2×2 同权重正交损失消融”表述 |
| `GaussianLabelDistributionHead`（LD / LD+CL / Conformer LD 共享） | 继承标准化锚点 $[-2.2, 2.2]$ 与 $\sigma=0.12$，但 Conformer 另混合线性输出分支 | 保持共享头代码不变；新 `LD_Paper` 独立放置于 `neural/paper_models/`，不触碰专题 03 架构 |

## 3. 统一任务协议与比较限制

历史Q任务均来自SwellEx-96 Event S5同一录音。Q1/Q2为22个导频频点的单快拍S1、CPA前后双向测试；Q3/Q4为Mel刻度64个离散DFT频点和17个半秒步进快拍组成的W9窗口；Q5为Q1时窗的RBD输入辅线。Mel刻度选频不是Log-Mel滤波器组特征，RBD不是原始声压或SCM的通用替代。

| 协议 | 特征/时间支持 | 历史神经网络训练/验证窗 | 测试窗 |
|---|---|---:|---:|
| Q1 | SCM，22频点S1，before→after | 640 / 160 | 700 |
| Q2 | SCM，22频点S1，after→before | 560 / 140 | 800 |
| Q3 | SCM，64频点W9，before→after | 560 / 160 | 700 |
| Q4 | SCM，64频点W9，after→before | 480 / 140 | 800 |
| Q5 | RBD，22频点S1，before→after | 640 / 160 | 700 |

Q3的训练窗数已按[实际历史checkpoint与summary核查](../../output/data/topic02-review-20261109/parity-q3-count-audit.json)更正为560（验证160），不是原文档误写的528；Q4实际480/140维持不变。专题03的Q3抽稀实际神经拟合窗数相应为281/141/71，旧MAE/RMSE不因计数更正而重算。审计前快照保留原文以供溯源。

新结果的可比性应同时核对原始样本时间支持、train/val/test索引、频率轴、阵元轴、随机种子、模型选择标准、目标支持与实际拟合样本数。命中相同HDF5不能替代这些检查。ACA原始特征和LFDMFP原始声压拥有不同信息输入，应单列输入条件，而不宣称所有方法“完全相同特征”。

神经网络的种子均值±样本SD仅描述固定数据、固定协议下的训练随机性；确定性方法的一次输出也不构成海试重复。Q1–Q4等权平均是预先声明的任务汇总，并非跨海况总体风险或置信区间。before/after共有距离交集的构造使用了两侧标签，属于本数据集评测范围定义；独立部署与外推能力需要另行验证。

## 4. 历史数值能够支持什么

旧表保留的观察包括：`complex_FreqResNet_LD` 在Q1–Q4的历史平均MAE为96.5m；`mtcl_Net` 在Q1为84.0±1.3m；`aca_ResConformer` 在Q4为70.0±4.2m。它们分别属于旧的混合回归LD、距离核KL和能量–相位频率注意力变体，不能用于排序原始LD-TL、MTCL-Net或ACA-Net。

旧 `niu_Classifier` 的结果不能回答硬分类是否优于或劣于高斯标签分布；旧GRNN与神经网络参考预算不一致，不能当作严格公平排名；旧LFDMFP五条结果须从论文方法比较中隔离。ResNet18/50的误差仅描述当前二维回归配置，不能否定原文单水听器幅度路线。

误差降低、偏差符号或浅深度极值没有单独识别原因的能力。海底斜坡、阵列倾角、辐射方向、声源混合、频段与环境参数均可能相关；需要环境敏感性、独立几何/声源证据及受控消融才能区分。LD组合改善不直接定位“均值坍缩”，注意力组合改善不直接证明提取了某条物理不变量；去偏RMSE也不是物理分辨率下界。

## 5. 修复实现验收与正式评估结果

### 5.1 已实现的输入、参数与训练边界

新神经模块、原始特征旁路及GRNN周期holdout已通过下节所列远端门禁及短程闭环。LFDMFP已从压力梯形v1修复为开放GL8算子v2，独立公式/输入测试、CUDA合成对照及代表性真实环境的相邻规则差界门禁已通过；S1短程全run、Q1–Q4的LFv2完整运行及401距离全网格证书均已通过，Q1–Q3的v1→v2显式替代链验收完成；上述离散门禁不证明连续积分真误差。该批次冻结目录共17种架构、31个方法/模型槽位，其中25个神经槽位；旧10架构默认集合不变，论文核心模块独立显式注册。核心实现验收不等于完整论文训练阶段重现，也不替代正式100轮结果。

在读取新增模型测试集结果前预先固定的重跑方案（配置位于 `scripts/remote_workflow/presets/academic_baselines/review_20261109/protocols/`）规定：先通过 quick（独立公式 oracle、原生特征保真/时间支持、GRNN/neural 切分索引一致、检查点及 CUDA 前反向）与 smoke 短训练闭环，再派发 **59 个有效比较槽位**（SCM Q1–Q4 × 3 种子 × 4 神经模型 = 48 槽；SCM Q1–Q4 × GRNN/LFDMFP 各 1 次 = 8 槽；RBD Q5 NiuFNN/GRNN 与 RBD Q2 GRNN = 3 槽）。神经模型统一采用100 epochs、batch size 64、AdamW（lr=3e-4、weight decay=1e-4）、cosine调度及验证RMSE选择检查点；验证比例0.20、`periodic_blocked`；Q1/Q2的 `val_gap_s=1.0`，Q3/Q4的 `val_gap_s=9.0`，神经网络与GRNN分别使用对应协议值。这些是本项目统一任务适配，不是各论文原始优化配置。`compute_loss` 返回完整模型目标，运行时不额外叠加SmoothL1。GRNN和LFDMFP没有epochs或梯度优化器。

| 路径 | 当前实际实现与固定参数 | 必要适配与尚缺阶段 |
|---|---|---|
| NiuFNN | 多频单隐藏1024单元、Sigmoid、Dropout=0.5；64个训练距离等宽bin，纯硬CE，argmax中心距离读出 | 支持范围仅从实际训练子集拟合并存入checkpoint，验证/测试不扩展类别；频点、类别数与训练预算为适配。RBD是输入迁移辅线 |
| ACA_Paper | 同窗原始音频Log-Mel/GCC-PHAT；Hann窗40 samples、hop20、FFT256、64 Mel、lag −64…64；预先均匀选4阵元，21阵元时0-based `[0,7,13,20]`；双分支宽32/64/128、各3残差块与2个Conformer、Dropout=0.15、物理km空间MSE | 对称Hann、不居中、不补帧、自然对数功率及HTK三角Mel滤波器均明示；AGC以每样本非batch轴均方能量计算，可学习2×2融合的放置和0.9/0.1初值、层宽/池化为实现选择。不是原40.5M网络精确复现，未完成原跨事件微调 |
| LD_Paper | 128通道1D-CNN、2048 FC、Dropout=0.3、165个训练距离均匀grid、σ=0.04km、soft CE、argmax；动态更新α=0.5、相对误差阈值0.1，按稳定样本ID保存/恢复状态 | 有效卷积及实部后虚部序列排列为明示选择；本轮阶段为 `from_scratch_ablation`，缺原论文仿真预训与实测迁移。不能将新结果称完整LD-TL |
| MTCL_Paper | 重建Hermitian SCM，ResNet18首层为2F输入通道、随机初始化；任务卷积64、FC256、Dropout=0；双MSE与0.1倍Siamese margin（margin=1），同域批内以80m邻域抽取等量不同样本正负对 | 本轮为 `single_domain_range_ablation`，缺任一类对时该批对比项为0。双环境/深度配对及冻结微调接口有来源拒绝约束，但当前运行没有这些阶段；5m深度阈值仅属于未启用完整配对接口，不能当作本轮实测深度标签 |
| GRNN周期holdout | 与神经网络相同 `periodic_blocked` 索引；候选σ沿用0.01…0.10（步长0.01）、0.20…2.00（步长0.10），仅按验证MAPE选择；最终库仅保存train索引 | 不将验证集回灌参考库；这与旧legacy随机CV及旧专题03预算不同，新结果不覆盖旧表 |
| LFDMFP | 同步复声压、Song式(3)(5)(11)、全水柱开放GL8、自谱扣除与标量成本argmin；complex128自谱/交叉算子等价因子化，算法版本 `song2024_eq3_5_11_pressure_gl8_operators_v2`；固定0<Δf≤25Hz并剔除无模态频对 | 积分参数独立为2m/1e-5/6，逐级复用同一模态解，以所有距离/参与频率/频对的算子差界连续两次通过才接受；不读压力/标签。多快拍/频对成本平均及辅助Bartlett深度为适配，Q1–Q4全网格与正式运行均通过；不证明连续真值准确 |

`dataset.supplemental_features=["pressure","aca"]` 在HDF5追加原生表示，不改原 `/X` 定义。`/pressure/snapshots` 为 `[sample,snapshot,element,frequency,real_imag]` 未归一化复FFT；LFDMFP在匹配前按频率、快拍作单位范数化。ACA实际输入为 `[B,4,64,T]` Log-Mel与 `[B,6,129,T]` GCC-PHAT，保存全阵列物理签名、子阵索引与帧/频率/lag轴。ACA所含原始能量和声压跨频相位条件不同于归一化SCM/RBD，须单列输入条件。缺原生特征、签名不符或旧LFDMFP算法版本均拒绝，不从SCM反推声压或从SCM合成ACA替代量。

### 5.2 远端验证台账与保留失败

以下证据来自 [validation-ledger.json](../../output/data/topic02-review-20261109/validation-ledger.json)，运行目录均在 `haiqin:/mnt/SDD/project/SwellEx_validation/runs/<run_id>/`。本地时间为2026-11-09，run ID采用UTC而显示20261108。早期只读核心/科学终审未发现其检查范围内的阻断问题；随后补查发现LFDMFP v1求积精度缺口，另按下述v2门禁处理，前次审计不覆盖该缺口。

| 阶段 | 完整run ID | 状态与证据范围 |
|---|---|---|
| 首次quick | `20261108T161736Z-base-full-all-all-db5564b1` | **FAIL**；workflow、GRNN单元测试及RBD/SCM loader检查失败，失败日志保留；修复为默认/可选模型目录契约同步、GRNN时间隔离测试夹具扩大至800窗、tiny loader补齐/同步截断时间支持元数据，未据此改方法参数。runtime.device及各模型前向检查通过 |
| 修复后quick | `20261108T162028Z-base-full-all-all-01cfeda7` | **PASS**；源码/环境、全注册契约、公式/状态/原生输入等quick检查及data_numerical通过，验证后源码未变 |
| 通用smoke | `20261108T162425Z-base-full-all-all-119ffa17` | **PASS**；真实输入身份、生成/数据契约、RBD/SCM神经短训练/预测、GRNN build/predict、checkpoint续训及绘图闭环通过 |
| 原生路径首轮短程 | `20261108T162536Z-base-full-SCM-LFDMFP+NiuFNN+ACA_Paper+LD_Paper+MTCL_Paper-627b8798` | **FAIL**；失败发生在绘图对canonical method/model pair的映射检查，不能据训练/预测子项通过把整run记PASS |
| 绘图修复后原生短程 | `20261108T162828Z-base-full-SCM-LFDMFP+NiuFNN+ACA_Paper+LD_Paper+MTCL_Paper-d2aa9427` | **PASS**；LFDMFP build/predict、4个新神经路径短训练/预测及最终绘图通过；`data_generation=SKIP`表示复用已生成数据，数据契约检查仍通过 |
| 绘图回归 | 同上源码快照；`python -B -m unittest scripts.remote_workflow.visualization.tests.test_results -q` | **PASS**，41项，12.861s |
| 汇总器首版审计测试 | `haiqin`独立审计目录 `audits/topic02-review-20261109-summary` | **PASS**，7项；覆盖显式run集合/槽位数、配置篡改、失败状态、种子与远端来源、缺失/重复模型拒绝及等权/样本SD |
| 后续整合quick | `20261108T164531Z-base-full-all-all-0661f48c` | **PASS**；48组quick检查及环境、数据数值、源码完整性通过 |
| LFv2整合quick | `20261108T174424Z-base-full-all-all-c623e4d5` | **PASS**；48组quick检查及环境、数据数值、源码完整性通过，仍不替代正式全网格LF门禁 |
| 汇总器v2替代链测试 | [summary-unit-tests-v2.log](../../output/data/topic02-review-20261109/summary-unit-tests-v2.log) | **PASS**，12项；保留首版范围并校验superseded/replacement的同测试身份、版本/收敛证书、非法排除及原运行保留 |

首quick涉及的修复位置为 `scripts/remote_workflow/{remote.py,tests/test_packs.py,tests/test_selected_worker.py,validation/quick.py}` 与 `scripts/network_training/grnn/tests/test_grnn_temporal_split.py`。汇总器[首轮失败日志及源码摘要](../../output/data/topic02-review-20261109/summary-unit-tests-source-and-first-failure.log)也予保留：首轮7项中1项仅因异常文案regex断言不符而失败，修正测试断言后[7项通过](../../output/data/topic02-review-20261109/summary-unit-tests.log)。负对照故意产生的 `FAIL: 1 diagnostic(s)` 后有 `ok`，不是修复后测试总体失败。

冻结环境摘要为 `fffb003561f1d581476a8f5cf7774a1c5e35e5377b3c7fd38d083c117c3fe45f`。日志出现 `Can't initialize NVML` 警告，但torch CUDA设备检查及后续CUDA前反向/训练成功；本轮未据此改驱动或依赖，也没有CPU回退。短程结果仅证明工程闭环，不用于调整100轮方案或充作最终精度。

[六协议最终parity](../../output/data/topic02-review-20261109/parity-v3-six-protocols-final.json)为PASS/COMPLETE：SCM Q1–Q4、RBD Q5及RBD Q2的旧/新实际HDF5、旧/新helper、当前neural/GRNN和已保存产物索引一致，stride1/2/4/8完整核对；共检查23个保存的神经/GRNN产物，训练/验证原始时间支持互斥。SCM每份train/test的16个旧数组、RBD每份21个旧数组逐位与字节SHA256一致。此证据不等于重跑专题03全部种子/密度，也不代替独立环境评估。

| 协议 | 输入 | train/val | 保存产物数 | 旧神经checkpoint对照 |
|---|---|---:|---:|---|
| Q1 | SCM | 640/160 | 5 | 可用且一致 |
| Q2 | SCM | 560/140 | 5 | 可用且一致 |
| Q3 | SCM | 560/160 | 5 | 可用且一致 |
| Q4 | SCM | 480/140 | 5 | 可用且一致 |
| Q5 | RBD | 640/160 | 2 | 可用且一致 |
| Q2_RBD | RBD | 560/140 | 1 | **NOT_AVAILABLE**；使用冻结旧神经split helper作用于真实旧HDF5 |

RBD反向旧run只有legacy GRNN，没有历史神经checkpoint，故该项不声称完成旧神经artifact直接比对；新GRNN保存索引和旧helper的一致性仍有实数据证据。

[新增输入跨run检查](../../output/data/topic02-review-20261109/new-input-parity-final.json)覆盖17个run、34份HDF5：SCM四Q各train/test共8组的20个dataset（含4个原生pressure/ACA dataset）跨种子/缓存及LF替代run逐字节相同。RBD Q5/Q2各只有单run，共4个split组为 `SINGLE_RUN_NO_CROSS_RUN_COMPARISON`；总体状态PASS但 `cross_run_coverage=PARTIAL_SINGLE_RUN_GROUPS`，不得说RBD原生输入跨run比较通过。

[parity边界检查](../../output/data/topic02-review-20261109/parity-v2-boundary-checks.json)6项通过，覆盖导入不改环境、完整产物要求、证据文件禁止覆盖、缺产物失败及SCM运行不能冒充RBD输入。Q1最初[PARTIAL证据](../../output/data/topic02-review-20261109/parity-Q1-initial.json)及缺产物负对照均保留，后续COMPLETE是新增证据，不覆盖旧文件。

Q3[首次实数据parity](../../output/data/topic02-review-20261109/parity-v2-Q3-initial.json)为FAIL，唯一失败项是审计计划沿用了文档错误的 `expected_counts=528`；全部原HDF5数组字节一致，旧checkpoint、旧/新helper和新GRNN实际索引均为560/160。此失败不表示输入或算法切分发生变化。[后续Q3计数审计](../../output/data/topic02-review-20261109/parity-q3-count-audit.json)以20份旧神经checkpoint逐项核实full=560及stride2/4/8=281/141/71、验证始终160，summary与checkpoint一致；历史指标没有重算。更正审计计划后，以上Q3完整parity复测已通过；原FAIL记录保留。

LFDMFP v1曾将默认2m的辅助深度搜索步长复用于全水柱梯形求积，平滑余弦测试未覆盖最高750Hz模态振荡，压力释放表面的归一化端点置零可能带来一阶误差。修复后的积分精度门禁（算子推导与四Q收敛表见[第 5.6 节](#56-lfdmfp全水柱开放gl8算子与收敛证书)）明确以开放GL8避免端点采样，以独立 `lfd_integration_{max_cell_m,rtol,max_refinements}=2.0m/1e-5/6` 比较相邻两级自谱/交叉算子；全部距离/参与频率/频对的水深归一化成本差界须连续两次不超过阈值才接受参考库。它只约束同一数值模态场的离散规则之差，不声称连续积分真误差界或真实声环境准确。

| LFv2独立验证 | 已完成证据及范围 |
|---|---|
| 公式/契约与分块单测 | [6次预算CPU合成测试](../../output/data/topic02-review-20261109/unit-tests-budget6.log)11项通过；显式CPU单测不是生产CPU回退，旧4次预算日志/哈希另保留 |
| CUDA算子/完整predict对照 | [RTX A5000结果](../../output/data/topic02-review-20261109/lfd-cuda-result.json)PASS；仅合成单位压力，强制分块预算256，A/C最大绝对差3.553111e-15，score差2.220446e-16 |
| 代表性真实环境无标签诊断 | [actual-env-result.json](../../output/data/topic02-review-20261109/actual-env-result.json)PASS；21阵元、0.5/1.5/2.5km及低/中/高三频对；6次预算下第4/5次差界2.1806255e-6、5.2681393e-7连续通过，接受3488单元/27904内部节点 |
| 工作流积分参数契约 | [targeted测试](../../output/data/topic02-review-20261109/workflow-quadrature-budget6-tests.log)19项通过，含默认6次预算及参数转发 |
| 真实LFv2 S1短程端到端 | `20261108T175940Z-base-full-SCM-LFDMFP-96fac111` 全 run PASS，含数据生成/契约、LF build/predict、绘图及源码未变；是短程工程验收 |
| Q4 W9正式LF分项 | `20261108T181658Z-base-after-SCM-GRNN+LFDMFP+NiuFNN+ACA_Paper+LD_Paper+MTCL_Paper-6fd46f0f` 的LF build/predict已通过；[全网格参考摘要](../../output/data/topic02-review-20261109/lfd-Q4-full-grid-summary.json)覆盖64频轴中63有效频率/102频对/401距离，排除无模态index0（1Hz）；refinement4/5差界2.7519103e-6、6.2675143e-7连续达标，接受27904节点，预算6/阈值1e-5。Q4整run后续已PASS，完整交付已取回；其余三Q的最终v2选择及证书亦已在最终验收登记 |

代表性诊断原4次资源预算按设计拒绝：只有第4次首次达标，不足连续两次；[失败日志](../../output/data/topic02-review-20261109/lfd-actual-env-budget4-fail.log)保留。扩大最大细化预算为6时没有放宽1e-5阈值，决策未读取压力/标签或误差。三距离×三频对诊断本身不覆盖正式401距离及全部保留频对；Q4后续正式参考库已独立通过上述401距离/102频对门禁，其他正式协议仍各自需要全范围验收。

Q1–Q3压力v1的LF槽已按显式 `superseded/replacement` 关系退役，Q4首次LF直接冻结v2。[最终验收](../../output/data/topic02-review-20261109/final-59/final-verification.json)确认四Q的全部401距离及各自参与频率/频对证书均通过，三条替代链测试身份匹配；原run的源码、配置、日志与指标保留在[退役明细](../../output/data/topic02-review-20261109/final-59/superseded.md)，不进入新均值，也不被v2数字覆盖。神经网络和GRNN未因LF求积修复重跑；有效比较仍是59槽。

[7文件独立AST证明](../../output/data/topic02-review-20261109/legacy-model-docstring-proof.json)确认旧模型出处与机制归因只改首部docstring，其余字符串常量和可执行节点保留。[最终源码/配置合同审计](../../output/data/topic02-review-20261109/source-contract-audit-final.json)为PASS、`final_acceptance=true`，覆盖17个run的59槽、49神经槽；各神经槽元数据均记录完成100 epochs。不同源码快照分别按49项raw一致，或42项raw一致＋7项已证明docstring-only且可执行AST一致登记；当前工作区属于后者，不能笼统称49项原始字节相同。先前[42槽部分审计](../../output/data/topic02-review-20261109/source-contract-audit-comment-only-partial.json)保留，其PARTIAL不被改写。静态审计证明元数据与源码合同，不检查checkpoint张量或重算精度；数值闭环由下面远端汇总承担。

### 5.3 正式59槽结果（远端验收完成）

[最终运行清单](../../output/data/topic02-review-20261109/ledger-final.json)明确选择17个已完成run的 **59个有效槽**：48个SCM神经槽、8个SCM GRNN/LFDMFP槽、RBD Q5 NiuFNN/GRNN及RBD Q2 GRNN共3槽；神经槽总数49，均为100 epochs。另有3条压力v1 LF槽单独superseded，不重复计入有效样本或方法数。[最终验证](../../output/data/topic02-review-20261109/final-59/final-verification.json)为PASS，[诊断](../../output/data/topic02-review-20261109/final-59/diagnostics.json)无错误。

数字由haiqin的 `scripts.remote_workflow.academic_review_summary` 从已有明确run的预测、日志与交付重新计算，远端输出时间为2026-11-08 20:25 UTC（本地2026-11-09）。逐槽预测与报告指标、配置/源码、导出证据和替代测试身份均通过检查；[provenance](../../output/data/topic02-review-20261109/final-59/provenance.json)保存脚本摘要与源文件哈希。下表仅格式化已取回的[分Q汇总](../../output/data/topic02-review-20261109/final-59/summary.json)和[四Q等权汇总](../../output/data/topic02-review-20261109/final-59/equal_weight.json)，没有在本地重算实验。

每格为 **MAE / RMSE，单位m**；三种子显示均值±样本SD（ddof=1），单次输出不写SD。四Q等权按同一种子先取Q1–Q4算术均值，再在配对种子均值上求SD；等权RMSE是四个任务RMSE的平均，不是合并全部预测后的pooled RMSE。种子SD只描述本数据和训练预算下的随机性，不是跨海况置信区间。Bias/MAPE/P95若另引原run报告，不声称本汇总器已统一重算。

| 路径/身份 | 每Q种子数 | Q1 | Q2 | Q3 | Q4 | Q1–Q4等权 |
|---|---:|---|---|---|---|---|
| NiuFNN，SCM硬分类 | 3 | 182.340 ± 0.640 / 202.247 ± 0.660 | 167.018 ± 0.295 / 191.216 ± 0.090 | 83.201 ± 0.387 / 105.641 ± 1.085 | 80.117 ± 1.983 / 102.188 ± 1.557 | 128.169 ± 0.365 / 150.323 ± 0.132 |
| ACA_Paper，原生双特征适配 | 3 | 196.331 ± 59.958 / 249.371 ± 62.150 | 133.951 ± 4.696 / 174.487 ± 6.335 | 159.533 ± 22.277 / 222.756 ± 19.562 | 156.158 ± 17.471 / 198.312 ± 29.396 | 161.493 ± 14.008 / 211.231 ± 10.707 |
| LD_Paper，from-scratch | 3 | 152.788 ± 3.004 / 174.650 ± 2.062 | 244.153 ± 3.862 / 344.760 ± 6.983 | 92.326 ± 9.603 / 120.598 ± 14.357 | 111.918 ± 14.115 / 144.903 ± 17.152 | 150.296 ± 3.473 / 196.228 ± 5.310 |
| MTCL_Paper，同域距离消融 | 3 | 126.610 ± 6.427 / 144.268 ± 6.371 | 169.182 ± 15.083 / 190.744 ± 24.652 | 77.451 ± 7.671 / 95.804 ± 10.196 | 99.375 ± 2.163 / 110.522 ± 1.887 | 118.154 ± 7.461 / 135.334 ± 10.202 |
| GRNN，同索引holdout | 1 | 163.087 / 180.692 | 143.235 / 159.399 | 83.005 / 102.719 | 82.289 / 105.417 | 117.904 / 137.057 |
| LFDMFP，同步pressure v2 | 1 | 211.476 / 289.665 | 294.930 / 376.608 | 917.665 / 983.262 | 887.253 / 960.922 | 577.831 / 652.614 |

RBD辅线不进入SCM四Q平均，NiuFNN的RBD是输入迁移，不是原论文SCM复现。以下均seed2026、单次结果。

| 协议 | 模型 | MAE（m） | RMSE（m） | 完整run ID |
|---|---|---:|---:|---|
| Q5，RBD | NiuFNN | 123.387 | 154.047 | `20261108T195101Z-base-before-RBD-GRNN+NiuFNN-fdb783de` |
| Q5，RBD | GRNN | 127.382 | 146.200 | `20261108T195101Z-base-before-RBD-GRNN+NiuFNN-fdb783de` |
| Q2，RBD | GRNN | 124.825 | 145.155 | `20261108T202358Z-base-after-RBD-GRNN-204a4c6a` |

GRNN与MTCL同域消融的四Q平均MAE分别117.904m和118.154±7.461m，差约0.250m；这不能支持稳定优劣或统计显著性，二者的RMSE也不是同一排序。NiuFNN小种子SD不证明跨环境稳定。ACA的原始特征与层宽适配、LD从头训练、MTCL同域配对和优化预算均限制与原论文的对应；本表不能用于断言完整论文方法的优劣。

LFv2四Q平均MAE/RMSE为577.831/652.614m，W9的Q3/Q4误差尤其大。完成独立积分门禁保证本轮指定离散规则接受条件及工程闭环，不保证所设固定环境、声源深度/频谱假设或模态模型适合该海试。不能由边界预测或总误差唯一归因于环境失配、阵倾或某一声源；也未据这些误差再选频率、网格、积分阈值或训练参数。新旧输入和训练目标同时变化，旧变体与新核心结果之间不构成单因素因果消融。

[逐槽完整表](../../output/data/topic02-review-20261109/final-59/slots.md)、[slots.json](../../output/data/topic02-review-20261109/final-59/slots.json)保留全部59槽的模型、种子、完整run ID、测试数、epoch、训练阶段及训练/参考库摘要；拟合/验证数和所选epoch/σ从该逐槽摘要追溯。[superseded完整表](../../output/data/topic02-review-20261109/final-59/superseded.md)另存三条旧LF结果及替代理由，不把旧结果隐藏或并入新均值。

### 5.4 图件身份与视觉验收

原Q1–Q3 seed2026混合run多面板含已superseded的LFv1，仅可作原快照溯源，不能充作“全部当前方法”图；其中神经/GRNN面板身份不因此改变。最终LFv2替代图按各自新run ID单独标注，不能将旧多面板的LF曲线解释为v2。

Q4的 [range-time六面板](../../output/figure/20261108T181658Z-base-after-SCM-GRNN+LFDMFP+NiuFNN+ACA_Paper+LD_Paper+MTCL_Paper-6fd46f0f/range-time.pdf)来自首次v2整run，[视觉QA](../../output/data/topic02-review-20261109/visual-qa-Q4.json)PASS：六个面板、图例及带单位坐标可见，无观察到缺页或裁切；LF边界预测保留，没有以缩放掩盖其表现。PDF在haiqin生成，本地仅渲染检查，不重算数值或代表已完成所有协议图件验收。

单模型原PDF的长purpose标题曾出现裁切，旧图保留。仅修purpose空格与长词换行后，5组图已[远端重导](../../output/data/topic02-review-20261109/render-review.json)，[41项绘图测试](../../output/data/topic02-review-20261109/title-wrap-tests.log)通过（13.035s）。以下5份 **range-time PDF**逐一视觉QA通过，标题、带单位坐标与图例完整，无观察到裁切；[视觉证据](../../output/data/topic02-review-20261109/visual-qa-title-wrap.json)不声称所有重导PDF均已目视检查。[5组新旧metrics.csv逐字节一致](../../output/data/topic02-review-20261109/title-wrap-metrics-byte-parity.json)另有PASS证据，本地仅比较远端生成文件的字节，没有重算统计。

| 当前图件身份 | 新range-time PDF |
|---|---|
| Q1 LFv2替代 | [已验收图件](../../output/figure/topic02-review-20261109-title-wrap/20261108T182045Z-base-before-SCM-LFDMFP-783943d1/range-time.pdf) |
| Q2 LFv2替代 | [已验收图件](../../output/figure/topic02-review-20261109-title-wrap/20261108T191324Z-base-after-SCM-LFDMFP-9811c7e8/range-time.pdf) |
| Q3 LFv2替代 | [已验收图件](../../output/figure/topic02-review-20261109-title-wrap/20261108T193457Z-base-before-SCM-LFDMFP-22ccd6eb/range-time.pdf) |
| RBD Q5 GRNN/NiuFNN | [已验收图件](../../output/figure/topic02-review-20261109-title-wrap/20261108T195101Z-base-before-RBD-GRNN+NiuFNN-fdb783de/range-time.pdf) |
| RBD Q2 GRNN | [已验收图件](../../output/figure/topic02-review-20261109-title-wrap/20261108T202358Z-base-after-RBD-GRNN-204a4c6a/range-time.pdf) |

### 5.5 最终运行与替代索引

下列是最终有效槽所属run；完整配置/模型集合以ledger-final及slots为准。旧Q1–Q3混合run仍为神经/GRNN有效身份，仅其LF槽退役。

| 协议 | 输入 | seed | 有效槽数 | 完整run ID |
|---|---|---:|---:|---|
| Q1 | SCM | 2026 | 5 | `20261108T162920Z-base-before-SCM-GRNN+LFDMFP+NiuFNN+ACA_Paper+LD_Paper+MTCL_Paper-412a73ab` |
| Q1 | SCM | 2027 | 4 | `20261108T163542Z-base-before-SCM-NiuFNN+ACA_Paper+LD_Paper+MTCL_Paper-fe2284d9` |
| Q1 | SCM | 2028 | 4 | `20261108T164153Z-base-before-SCM-NiuFNN+ACA_Paper+LD_Paper+MTCL_Paper-c7de1786` |
| Q2 | SCM | 2026 | 5 | `20261108T164744Z-base-after-SCM-GRNN+LFDMFP+NiuFNN+ACA_Paper+LD_Paper+MTCL_Paper-f45b09fc` |
| Q2 | SCM | 2027 | 4 | `20261108T165434Z-base-after-SCM-NiuFNN+ACA_Paper+LD_Paper+MTCL_Paper-571e9260` |
| Q2 | SCM | 2028 | 4 | `20261108T165951Z-base-after-SCM-NiuFNN+ACA_Paper+LD_Paper+MTCL_Paper-5942d759` |
| Q3 | SCM | 2026 | 5 | `20261108T170511Z-base-before-SCM-GRNN+LFDMFP+NiuFNN+ACA_Paper+LD_Paper+MTCL_Paper-fb54d303` |
| Q3 | SCM | 2027 | 4 | `20261108T173851Z-base-before-SCM-NiuFNN+ACA_Paper+LD_Paper+MTCL_Paper-8d65721b` |
| Q3 | SCM | 2028 | 4 | `20261108T175820Z-base-before-SCM-NiuFNN+ACA_Paper+LD_Paper+MTCL_Paper-a1723bbd` |
| Q4 | SCM | 2026 | 6 | `20261108T181658Z-base-after-SCM-GRNN+LFDMFP+NiuFNN+ACA_Paper+LD_Paper+MTCL_Paper-6fd46f0f` |
| Q4 | SCM | 2027 | 4 | `20261108T190923Z-base-after-SCM-NiuFNN+ACA_Paper+LD_Paper+MTCL_Paper-f26f8cb4` |
| Q4 | SCM | 2028 | 4 | `20261108T193113Z-base-after-SCM-NiuFNN+ACA_Paper+LD_Paper+MTCL_Paper-dc99180f` |
| Q5 | RBD | 2026 | 2 | `20261108T195101Z-base-before-RBD-GRNN+NiuFNN-fdb783de` |
| Q2 | RBD | 2026 | 1 | `20261108T202358Z-base-after-RBD-GRNN-204a4c6a` |
| Q1 | SCM | 2026 | 1 | `20261108T182045Z-base-before-SCM-LFDMFP-783943d1` |
| Q2 | SCM | 2026 | 1 | `20261108T191324Z-base-after-SCM-LFDMFP-9811c7e8` |
| Q3 | SCM | 2026 | 1 | `20261108T193457Z-base-before-SCM-LFDMFP-22ccd6eb` |

| 协议 | 退役LFv1所在完整run ID | 最终LFv2替代run ID |
|---|---|---|
| Q1 | `20261108T162920Z-base-before-SCM-GRNN+LFDMFP+NiuFNN+ACA_Paper+LD_Paper+MTCL_Paper-412a73ab` | `20261108T182045Z-base-before-SCM-LFDMFP-783943d1` |
| Q2 | `20261108T164744Z-base-after-SCM-GRNN+LFDMFP+NiuFNN+ACA_Paper+LD_Paper+MTCL_Paper-f45b09fc` | `20261108T191324Z-base-after-SCM-LFDMFP-9811c7e8` |
| Q3 | `20261108T170511Z-base-before-SCM-GRNN+LFDMFP+NiuFNN+ACA_Paper+LD_Paper+MTCL_Paper-fb54d303` | `20261108T193457Z-base-before-SCM-LFDMFP-22ccd6eb` |

### 5.6 LFDMFP全水柱开放GL8算子与收敛证书

记同一模态解给出的阵列 replica 归一化向量为 $u_f(z,r)$，每个同步快拍的单位范数声压为 $p_f$，复匹配为 $E_f=u_f^H p_f$。在给定求积规则上定义与观测无关的预积分算子（实现见 [`quadrature.py`](../../scripts/network_training/mfp/quadrature.py) 与 [`lfdmfp.py:cost_from_operators`](../../scripts/network_training/mfp/lfdmfp.py)，累计与存储均为 `complex128`）：

$$A_f(r)=\int_0^H u_f(z,r)u_f(z,r)^H\,dz,\qquad C_{ab}(r)=\int_0^H u_a(z,r)u_b(z,r)^H\,dz$$

单快拍/单频对标量成本等价写作：

$$c_{ab}(r)=\left|2\left|p_a^H C_{ab}(r)p_b\right|-p_a^H A_a(r)p_a-p_b^H A_b(r)p_b\right|$$

生产规则 `composite_gauss_legendre_open_8` 将完整水柱 $[0,H]$（$H=216.5\text{ m}$）等分，每单元取 8 个严格内部 Gauss–Legendre 节点，避免采样压力释放表面零 replica 端点。初始单元数为 $\lceil H/\text{max\_cell\_m}\rceil$，每次细化将单元数加倍。由二次型界与模值的 Lipschitz 性质，任意单位范数阵列声压在相邻两级离散规则下的成本差满足：

$$\left|c_{ab}^{(k)}(r)-c_{ab}^{(k-1)}(r)\right| \le 2\|\Delta C_{ab}(r)\|_F + \|\Delta A_a(r)\|_F + \|\Delta A_b(r)\|_F$$

门禁不读取海试声压或标签：默认 `lfd_integration_max_cell_m=2.0`、`lfd_integration_rtol=1e-5`、`lfd_integration_max_refinements=6`，对全部距离、有效频率和频对取右端最大值除以 $H$，要求**连续两次细化不超过 `rtol`** 才接受参考库（算法版本 `song2024_eq3_5_11_pressure_gl8_operators_v2`，记录 `continuous_error_bound_claimed=false`）。首轮代表性真实环境诊断在 4 次细化预算下依次为 `2.29433e-5`、`1.42742e-5`、`1.25982e-5`、`2.18063e-6`，仅第 4 次首次达标而被按设计拒绝（见 [`lfd-actual-env-budget4-fail.log`](../../output/data/topic02-review-20261109/lfd-actual-env-budget4-fail.log)）；将最大细化预算扩为 6 次后（不放宽 `1e-5` 阈值），Q1–Q4 全网格证书全部通过：

| 协议 | 完整LFv2 run ID | 距离/有效频率/频对 | 连续通过级别 | 两级水深归一化差界 | 接受内部节点数 | 整run |
|---|---|---|---|---|---:|---|
| Q1 | `20261108T182045Z-base-before-SCM-LFDMFP-783943d1` | 401 / 22 / 26 | 3 / 4 | `6.686613896e-06` / `8.959424387e-07` | 13,952 | PASS |
| Q2 | `20261108T191324Z-base-after-SCM-LFDMFP-9811c7e8` | 401 / 22 / 26 | 3 / 4 | `6.686613896e-06` / `8.959424387e-07` | 13,952 | PASS |
| Q3 | `20261108T193457Z-base-before-SCM-LFDMFP-22ccd6eb` | 401 / 63 / 102 | 4 / 5 | `2.751910260e-06` / `6.267514334e-07` | 27,904 | PASS |
| Q4 | `20261108T181658Z-base-after-SCM-GRNN+LFDMFP+NiuFNN+ACA_Paper+LD_Paper+MTCL_Paper-6fd46f0f` | 401 / 63 / 102 | 4 / 5 | `2.751910260e-06` / `6.267514334e-07` | 27,904 | PASS |

## 6. 完整方法补齐：独立运行与结果边界

用户确认按“完整方法移植到SwellEx”推进：保持完整网络和原文要求的特征、物理仿真、预训练与迁移；未披露或矛盾配置预先固定并披露。原生论文派生协议与02统一Q评估各自报告，不能用[第 5 节](#5-修复实现验收与正式评估结果)的紧凑/从头/同域结果替换。作者仓库检索、S59/KRAKEN材料与工程验证门禁详见[第 6.3 节](#63-完整方法材料s59时间通道审计与仿真迁移门禁)至[第 6.5 节](#65-niu2019独立宽带路线的信号证据与冻结方案)。

| 原生协议路线 | 完整阶段与当前结果 | 独立run |
|---|---|---|
| LD-TL重建 | 9频真实KRAKEN、完整128通道/2048 FC/165类CNN；源20轮→364实测拟合/297验证的30轮微调；330留出窗MAE **1043.304 m**、RMSE **1917.046 m**。源/目标最佳轮为20/23，全部20/30轮均完成。**未重现论文精度**，不得因工程PASS宣称算法复现成功 | [`20261109T015903Z-base-full-SCM-LD_Paper-f5a4f8fa`](../../output/data/20261109T015903Z-base-full-SCM-LD_Paper-f5a4f8fa/report.json) |
| ACA完整作者候选 | 40,502,545参数、21阵元/210对原生特征、作者源码数值对照；S5 100轮及S59两组各30轮均完成，最佳轮为97/22/29；全部拟合后才评估四组留出结果，见下表 | [`20261109T022026Z-base-full-SCM-ACA_Author-fdc6fa49`](../../output/data/20261109T022026Z-base-full-SCM-ACA_Author-fdc6fa49/report.json) |
| MTCL完整重建 | 标准与32随机环境合成的扰动域各36,040样本、完整ResNet18/三个标量头；完整200轮源预训练→冻结骨干/BN并微调S头50轮；435留出窗MAE **844.648 m**、RMSE **1385.098 m**。源/目标最佳轮191/47；**未重现论文精度** | [`20261109T022017Z-base-full-SCM-MTCL_Paper-deb220c0`](../../output/data/20261109T022017Z-base-full-SCM-MTCL_Paper-deb220c0/report.json) |

LD原精确环境/网格/364索引未取得，独立验证、优化器和均匀物理类别轴是明示重建；源总53,130样本中实际拟合47,817、验证5,313。实测364拟合加297验证合计661个已用有标签窗，不能写成总标签预算364，也不能据本表声称与原文相同标签预算。源验证RMSE约15.9 m与海试留出误差相差很大，但此事实不能单独识别环境失配、特征、标签代理或优化配置各自的因果贡献。没有据留出误差调整参数或补选有利种子。

ACA的17份交付文件通过SHA校验，四组结果来自同一正式run；PCL-5%为相对距离误差不超过5%的样本比例。

| ACA评估组 | 留出窗 | 目标拟合/验证标签 | MAE (m) | RMSE (m) | PCL-5% (%) |
|---|---:|---:|---:|---:|---:|
| S5源域留出 | 750 | 不适用；S5为3000/750 | 74.333 | 122.667 | 95.467 |
| S59，0% | 640 | 0 / 0 | 332.739 | 488.090 | 35.625 |
| S59，15% | 640 | 461 / 115 | 63.976 | 84.479 | 86.563 |
| S59，30% | 640 | 1037 / 115 | 39.512 | 56.343 | 98.906 |

S59三组使用相同留出窗；15%/30%按3840窗分母计入拟合和验证标签，分别为576/1152，不能把验证标签视为免费数据。两组均独立从同一S5源权重开始。这是一个固定种子和一对海试事件下的完整方法移植结果，支持本协议内微调后的误差改善；作者候选与定稿的唯一对应、未披露的训练细节及拖船标签代理限制仍在，不能改称原论文表格的精确复现或广泛跨环境泛化。LD、MTCL与ACA的原生测试集合和标签预算不同，本节不做跨方法排名。

原生流程的[独立汇总清单](../../output/data/topic02-full-methods-20261109/paper-methods-native-20261109T050109Z/report/manifest.json)核验三条正式run、对应门禁、所选checkpoint及全部预测CSV；CSV舍入造成的末位差与原报告在既定容差内一致。图件为[ACA四组](../../output/figure/20261109T050109Z-topic02-native-paper-methods/native-aca2025.png)、[LD](../../output/figure/20261109T050109Z-topic02-native-paper-methods/native-ld2022.png)、[MTCL](../../output/figure/20261109T050109Z-topic02-native-paper-methods/native-mtcl2026.png)，同目录提供PDF；[交付与视觉核验](../../output/data/topic02-full-methods-20261109/native-paper-methods-final-figures-v1.json)记录逐文件SHA。所有离群误差保留，时间块之间不连线，未生成混合原生协议排名或伪置信区间。

### 6.1 统一Q使用原生输入：36个正式运行完成

新Q评估保留历史测试窗的中心、原始ID和float32标签字节，直接从原始音频生成各方法所需输入，不将W9/Mel64强塞给原网络：ACA/LD使用中心±0.5 s，MTCL使用中心±1 s。三个方法共用不会与验证/测试原始采样重叠的训练交集；Q1/Q2各比历史拟合集少10窗，Q3/Q4不再减少。

| Q | 新完整方法共同train/val/test | 与历史表的关系 |
|---|---:|---|
| Q1 | 630 / 160 / 700 | 历史640拟合，新2秒支持额外purge10 |
| Q2 | 550 / 140 / 800 | 历史560拟合，新2秒支持额外purge10 |
| Q3 | 560 / 160 / 700 | 保留旧时间分区，模型输入仍为各自原生窗；不解释为网络利用W9 |
| Q4 | 480 / 140 / 800 | 同上 |

预定为3方法×4Q×3种子（2026/2027/2028），共36个独立目标训练run，各100轮、验证RMSE选最早最佳；优化器、batch和输入按各方法固定，因此等epoch不等更新次数或计算量。ACA每Q从头训练，禁止使用见过全S5的源checkpoint；LD/MTCL只复用独立纯仿真源。Q训练标签约0.907 km，原LD 1–10 km类别轴不能合法覆盖；已独立完成0.5–10 km/165类源预训练20轮（[`97bcf12b`](../../output/data/20261109T050111Z-base-full-SCM-LD_Paper-97bcf12b/report.json)），不裁剪标签或重新拟合目标头。MTCL保留1–10 km标量回归源，低端轻度外推另行披露。

[真实四Q原生数据门禁](../../output/data/topic02-full-methods-20261109/native-q-20261109T022156Z-gate-data-manifest.json)、[历史checkpoint索引核验](../../output/data/topic02-full-methods-20261109/native-q-checkpoint-index-20261109T023607Z.json)及[24份正式HDF5准备](../../output/data/20261109T023115Z-base-full-SCM-ACA_Author+LD_Paper+MTCL_Paper-33ba4966/report.json)通过后，36个正式run已全部PASS，各自完成100轮才执行留出预测。[完整交付清单](../../output/data/topic02-full-methods-20261109/native-q-verified-delivery-ledger-v1.json)和[根线程独立复核](../../output/data/topic02-full-methods-20261109/native-q-final-root-crosscheck-v1.json)核验444份交付文件、配置/门禁/冻结代码身份、100条训练历史及相同测试标签；27,000行预测是方法、种子及共享Q重复评估的累计行数，不是27,000个独立观测。全部训练使用同一冻结代码 `3523b8b`（见[只读冻结派发证明](../../output/data/topic02-full-methods-20261109/native-q-frozen-dispatch-proof-3523b.json)）和haiqin CUDA环境，没有据留出结果调参。

下表由haiqin从36份交付CSV重算并与原报告核对，每格为 **MAE / RMSE，单位m，三种子均值±样本SD**。逐Q数据见[12行分协议表](../../output/data/topic02-full-methods-20261109/native-q-formal-report-20261109T094258Z/per-protocol/per-protocol.md)。四Q等权先对同一种子的四个任务指标取均值，再对三个种子均值求样本SD；平均RMSE不是pooled RMSE，SD不是置信区间。LD/MTCL固定同一仿真源，种子波动不涵盖重新仿真或预训练的变化。

| 完整方法路线 | Q1 | Q2 | Q3 | Q4 | Q1–Q4等权 |
|---|---|---|---|---|---|
| ACA_Author，原生输入、Q内从头训练 | 73.123 ± 11.269 / 93.179 ± 14.390 | 104.377 ± 9.195 / 116.221 ± 11.384 | 73.898 ± 8.578 / 94.321 ± 7.015 | 120.306 ± 12.381 / 132.988 ± 10.503 | 92.926 ± 2.511 / 109.177 ± 2.882 |
| LD_Paper，纯仿真预训练→目标微调 | 125.523 ± 3.476 / 215.612 ± 7.042 | 83.730 ± 2.164 / 109.772 ± 2.227 | 136.021 ± 6.171 / 212.751 ± 39.660 | 99.314 ± 22.447 / 188.367 ± 124.711 | 111.147 ± 4.125 / 181.625 ± 29.012 |
| MTCL_Paper，双环境预训练→S头微调 | 141.058 ± 11.966 / 166.664 ± 11.891 | 206.225 ± 1.819 / 287.983 ± 2.558 | 130.333 ± 2.999 / 156.366 ± 3.467 | 208.115 ± 3.108 / 291.393 ± 5.694 | 171.433 ± 1.243 / 225.601 ± 0.613 |

在这三个完整方法移植和固定预算内，ACA的四Q等权MAE与RMSE最低，但不是所有Q/指标均最低：LD在Q2/Q4的MAE及Q2的RMSE更低。LD的Q4 RMSE种子散布较大，三个种子均保留；不以删去不利种子、继续训练或重新调参改善表格。此结果与第5节的排序不同，但输入、主干、源训练、优化器与部分拟合窗同时变化，不能当作单因素消融。

旧59槽仍是原训练预算下的历史表，不与新Q1/Q2声称严格同训练样本比较。Q1/Q3及Q2/Q4分别共享原生测试输入和标签，新表的差别来自训练集合，不解释为W9输入收益。各方法原生输入、源预训练成本和目标更新次数也不同；同一录音分区及三个训练种子不能证明未知声环境泛化或统计显著性。

[36项逐run结果与完整ID](../../output/data/topic02-full-methods-20261109/native-q-formal-report-20261109T094258Z/report/slots.md)、[等权汇总](../../output/data/topic02-full-methods-20261109/native-q-formal-report-20261109T094258Z/report/equal-weight.md)、[来源清单](../../output/data/topic02-full-methods-20261109/native-q-formal-report-20261109T094258Z/report/manifest.json)及[独立高精度算术核验](../../output/data/topic02-full-methods-20261109/native-q-formal-report-20261109T094258Z/independent-q-check.json)均保留。图件为[四Q MAE](../../output/figure/20261109T094258Z-topic02-unified-q-paper-methods/unified-q-mae_km.png)和[四Q RMSE](../../output/figure/20261109T094258Z-topic02-unified-q-paper-methods/unified-q-rmse_km.png)，同目录提供PDF；显示全部三种子、均值及样本SD，保留LD的大误差和散布。[18件最终交付SHA清单](../../output/data/topic02-full-methods-20261109/native-q-formal-report-20261109T094258Z/final-delivery-sha256.txt)与[PDF视觉核验](../../output/data/topic02-full-methods-20261109/native-q-formal-report-20261109T094258Z/visual-pdf-qa.json)另存。

### 6.2 Niu2019宽带独立评测

用户追加的Niu2019路线与上述Q矩阵分开。S5最深单水听器已完成无标签全记录扫频核验，固定6组36个200–400 Hz事件，包含初始弱组；用7秒捕获窗提取201个1 Hz间隔模值，保留原文全向量及20频点分段归一。完整9个一维ResNet50按粗距离argmax路由细距离与深度分类器，采用16/4/4独立仿真环境进行训练/验证/测试，无实测微调。[第 6.5 节](#65-niu2019独立宽带路线的信号证据与冻结方案)列明频带、环境先验、类别范围及计算预算适配；24环境/69,120样本不能等同原文2亿至8亿样本。

数据、物理门禁、公开CUDA门禁和同代码quick通过后，正式 [`20261109T050559Z-base-full-MAG-Niu2019-7340ebff`](../../output/data/20261109T050559Z-base-full-MAG-Niu2019-7340ebff/report.json)完成全部九网及11000次更新，24份交付文件SHA通过。每网约1600万参数；粗网1000次、各距离网2000次、各深度网500次全部执行，验证CE选模及所选权重重载后才统一评估。[分类器清单](../../output/data/20261109T050559Z-base-full-MAG-Niu2019-7340ebff/niu2019-verified/classifiers.csv)记录各网预算及最佳更新位置。

| 评估范围 | 样本数 | 距离MAE (m) | 距离RMSE (m) | 粗距离准确率 (%) | 深度参照及MAE (m) |
|---|---:|---:|---:|---:|---|
| 四个独立仿真环境 | 11,520 | 276.684 | 791.691 | 91.632 | 真实仿真坐标：4.005 |
| S5六组接收事件 | 36 | 4789.615 | 5686.306 | 19.444 | 名义54 m代理：12.556 |

实测距离平均偏差为 **+4755.827 m**，本次完整方法移植在固定S5事件上表现很差，没有重现原论文精度。仿真结果不能替代实测性能；也不能由这一结果断言原论文方法普遍失效，或唯一归因于源谱、声环境、噪声、网格或缩减训练规模中的某一项。所有36事件均保留，没有根据误差重新筛选频带、删除弱组、增加去CW处理或调参。实测距离为船位代理；深度只有一个固定名义值，其代理误差不能验证未知深度的定位能力，也不将其他文献约60 m的值按结果择优替换。

[全部分层指标](../../output/data/20261109T050559Z-base-full-MAG-Niu2019-7340ebff/niu2019-verified/metrics.csv)及[仿真图](../../output/figure/20261109T050559Z-base-full-MAG-Niu2019-7340ebff/niu2019-verified/niu2019-simulation.png)、[实测图](../../output/figure/20261109T050559Z-base-full-MAG-Niu2019-7340ebff/niu2019-verified/niu2019-measured.png)由haiqin专用汇总器核对九份checkpoint、HDF5及预测CSV后生成；同目录提供PDF。初版图例遮挡少量点，v2仅移动图例，三份指标/分类器/摘要表与v1逐字节相同；[绘图修订记录](../../output/data/20261109T050559Z-base-full-MAG-Niu2019-7340ebff/niu2019-verified/plot-only-revision.json)和[独立交付复核](../../output/data/topic02-full-methods-20261109/niu2019-formal-root-crosscheck-v1.json)保留版本与SHA。

### 6.3 完整方法材料、S59时间/通道审计与仿真迁移门禁

1. **ACA 完整作者网络候选（`ACA_Author`）**：
   - 作者公开仓库提交 `da7e9329c93622ee87a7ba095075afd85b3ecca5`（模型与特征实现 `ACA_DTNET1`）及 `357e8ecbe4e272697087d1f478daa76265de795f`（特征配置）对应 [`aca_author.py`](../../scripts/network_training/neural/paper_models/aca_author.py)、[`conformer_032.py`](../../scripts/network_training/neural/paper_models/conformer_032.py)、[`aca_author_features.py`](../../scripts/data_processing/aca_author_features.py) 与纯标准库 [`author_configs.py`](../../scripts/network_training/neural/paper_models/author_configs.py)。
   - 固定规格：21 阵元、1500 Hz、1 s 单快拍、210 个无序阵元对；Log-Mel `[21,75,64]`（FFT1024、周期 Hann40/hop20、居中零填充、Slaney 面积归一滤波器、逐阵元 80 dB 截幅）与 GCC-PHAT `[210,75,64]`（lag $-32\ldots 31$，零互谱映射为单位相位）；同一时刻拼接 14,784 维联合能量 AGC（$1, 0.2, 10^{-6}$）；64/128/256/512 通道双分支 + 512 维双层 Conformer + 逐通道 2×2 顺序融合，总参数 **40,502,545**，物理 km 空间 MSE。

2. **原始海试 S59 时间/通道审计与 KRAKEN/迁移工程门禁**：
   - **S59 对齐与通道顺序**（见 [`s59-alignment-audit.json`](../../output/data/topic02-full-methods-20261109/s59-alignment-audit.json)）：UCSD 官方 `J1341145.vla.21els.sio.gz`（SHA256 `f0587310a4e32b6197588351fbd64f64008bb92089ecfc2368ff62a14d658d23`，21 通道×5,850,000 帧）起始于 J134 11:45 UTC，而发布距离表 `SproulToVLA.S59.txt` 首行为 11:46（Duration=0），存在 **60 秒原点偏移**（直接当音频秒数会造成最大 0.16595 km 标签差）。本协议仅取发布表覆盖的音频 `[60, 3900)` 共 3,840 个 1 秒窗。S5 与 S59 的 SIO 音频通道均由浅到深，仅反转官方位置表映射。发布表存在 S5 `720–840 s` 及 S59 `540–660 s` 的两分钟插值间隙，属拖船轨迹代理限制。
   - **KRAKEN/FIELD 与两阶段迁移管线**：[`kraken.py`](../../scripts/data_processing/kraken.py) 与 [`simulation_bank.py`](../../scripts/data_processing/simulation_bank.py) 按带 SHA 的逐频 `.env/.flp` 计划运行原生 KRAKEN/FIELD，核对频率/源深/接收深/距离轴并输出 `swellex-simulation-bank-v1`；[`neural/transfer/`](../../scripts/network_training/neural/transfer/README.md) 强制校验源检查点 SHA、LD 源类别轴保持与目标样本标签状态重置、MTCL 骨干/BN 冻结与源输出物理尺度（均值 5.5 km、标准差 2.601299 km）保持，以及留出分区在全部拟合完成后只读打开。统一 Q 的 LD 源域由 [`native_q_ld_source.py`](../../scripts/data_processing/native_q_ld_source.py) 独立生成 `0.5–10 km` 165 类物理轴（仅读 5 个环境/求解器输入，零实测读取），以覆盖 Q 约 `0.907 km` 的训练标签。

| 组件验证项 | 远端证据入口 | 结论与边界 |
|---|---|---|
| SIO 读取与 S59 VLA 全文件校验 | [`sio-report-20261109T005340Z.json`](../../output/data/topic02-full-methods-20261109/sio-report-20261109T005340Z.json)、[`s59-validation-20261109T005955Z.json`](../../output/data/topic02-full-methods-20261109/s59-validation-20261109T005955Z.json) | 7 项合成测试与 S59 全文件 gzip CRC/长度/首末抽查 PASS |
| ACA_Author 特征/前向源码差分与公共集成 | [`aca-20261109T010154Z-validation.log`](../../output/data/topic02-full-methods-20261109/aca-20261109T010154Z-validation.log)、[`aca-integration-report-20261109T013122Z.json`](../../output/data/topic02-full-methods-20261109/aca-integration-report-20261109T013122Z.json) | 5 类合成输入 Mel/GCC 与 16 探针前向相对作者函数 float32 最大绝对差均为 `0.0` |
| KRAKEN 隔离构建、SHD 与双域仿真库 | [`kraken-engineering-report-v3.json`](../../output/data/topic02-full-methods-20261109/kraken-engineering-report-v3.json)、[`simulation-bank-engineering-report.json`](../../output/data/topic02-full-methods-20261109/simulation-bank-engineering-report.json) | 19 项 KRAKEN/SHD 测试与 13 项双环境仿真库测试 PASS，SCM 外积误差 $<7.3\times 10^{-9}$ |
| 两阶段迁移、物理尺度保持与留出隔离 | [`transfer-20261109T014210Z-validation.log`](../../output/data/topic02-full-methods-20261109/transfer-20261109T014210Z-validation.log)、[`transfer-20261109T014744Z-heldout-clip-validation.log`](../../output/data/topic02-full-methods-20261109/transfer-20261109T014744Z-heldout-clip-validation.log)、[`mtcl-heldout-schedule-tests-v1.log`](../../output/data/topic02-full-methods-20261109/mtcl-heldout-schedule-tests-v1.log) | 源权重 SHA 核验、LD 状态重置、MTCL 零步物理预测逐位一致及独立 StepLR 全部 PASS |
| LD / ACA / MTCL 原生派生协议门禁链 | [`ld2022-data-engineering-report-v1.json`](../../output/data/topic02-full-methods-20261109/ld2022-data-engineering-report-v1.json)、`f6350966`、`dfb3bca5`、`8295c744` | 数据单测、短程 1+1 轮门禁与统一 quick 通过后才启动正式 20+30、100+30+30、200+50 轮训练 |

### 6.4 共享代码对专题03的影响审计

[静态审计 v5](../../output/data/topic02-full-methods-20261109/shared-code-static-audit-v5.json) 与 [v6](../../output/data/topic02-full-methods-20261109/shared-code-static-audit-v6.json) 记录检查点 `30cdc1e` 至最终统一 quick [`ad0023ac`](../../output/data/20261109T042044Z-base-full-all-all-ad0023ac/report.json)（50 组检查 PASS）和普通 smoke `92c105e9`（22 阶段及 15 件图表交付 PASS）期间的受控文件一致性：36 份专题 03 抽稀预设、13 份引用的 02 协议、3 份默认预设、3 份冻结环境文件、13 份默认神经模型/配置、17 份 GRNN/MFP 及 8 份共享切分/目标/预测源码保持 SHA 一致（专题 03 报告在此后报告合并时仅同步了指向本报告的相对锚点链接，未改动任何数值或实验结论）。默认 AdamW/cosine/clip5、旧检查点缺省身份与续训逻辑不变；未发现要求重算专题 03 历史指标的默认行为变化。

### 6.5 Niu2019：独立宽带路线的信号证据与冻结方案

1. **S5 无标签宽带扫频事件核验与文献对照**：
   - 原文 JASA 2019（p.212 式(3)–(4)、p.213–214 Table I、p.216 Table III）规定全向量 min–max 后每 20 频点最大值归一、无 maxpool 的一维 ResNet50、1 个粗距离分类器及 4 对细距离/深度分类器、验证 CE 选模及无噪声平坦源谱仿真训练。[公开作者源码检索](../../output/data/topic02-full-methods-20261109/niu2019-public-author-source-audit.json)未识别可核实的 2019 作者代码。
   - 固定 S5 最深第 21 水听器（212.25 m）对全 4,500 秒原音频做无标签扫描（见[初扫报告](../../output/data/topic02-full-methods-20261109/niu2019-applicability/signal-v2/report.json)与[36事件清单 v3](../../output/data/topic02-full-methods-20261109/niu2019-applicability/events-v3/report.json)），冻结 6 组（起始约 42、1055、1270、2275、3339、3502 s）共 **36 个 200–400 Hz 扫频事件**（含初始弱组）。[Feng et al. 2018](https://www.researchgate.net/publication/324712274_Performance_Evaluation_of_Acoustic_Model-Based_Blind_Channel_Estimation_in_Ocean_Waveguides) p.27243 §IV.A 支持 200–400 Hz、5 秒 LFM/HFM 各重复三次、5 秒间隔的信号设计；[周玉媛等 2023](../../output/data/topic02-full-methods-20261109/niu2019-applicability/sources/Zhou2023-array-invariant.pdf) p.676 将 21–22 分钟附近六个信号统称 LFM。S5 官方说明将发射扫频深源记为约 54 m（Feng 写约 60 m），本轮预先固定 **54 m 为名义深度代理**。
   - 每个事件取 5 秒扫频前后各 1 秒的 **7 秒捕获窗**（1500 Hz 采样、10,500 点矩形窗 DFT、不去均值、不补零；原生 FFT 间隔 $1/7\text{ Hz}$，每 7 个 bin 抽取 200–400 Hz 的 201 个 1 Hz 间隔模值）。训练侧仅消费 HDF5 与纯标准库契约 [`niu2019_contract.py`](../../scripts/data_processing/niu2019_contract.py)。

2. **多环境物理仿真与九网训练门禁**：
   - [固定物理与训练计划](../../output/data/topic02-full-methods-20261109/niu2019-applicability/physical-plan-accepted-v2.json)采用 24 个独立环境（16 训练 / 4 验证 / 4 仿真测试），每环境 96 距离（`0.5–10 km`、步长 `0.1 km`）× 30 深度（`2–60 m`、步长 `2 m`），共 **69,120 样本、4,824 次 KRAKEN/FIELD 求解**（属缩减仿真环境数与更新预算的显式适配，不等同原文 $2\times 10^8\text{–}8\times 10^8$ 样本）。
   - 粗距离分为 `[0.5,2.5)`、`[2.5,5)`、`[5,7.5)`、`[7.5,10]` km 四类；四个重叠细区间为 `[0.5,3]`、`[2,5.5]`、`[4.5,8]`、`[7,10]` km（距离类别数 26/36/36/31，各深度头 30 类），推理强制由粗分类 argmax 路由对应细距离/深度网络。固定 Adam `lr=1e-3`、batch 384，粗网 1000 次、每距离网 2000 次、每深度网 500 次更新（总 11,000 次更新）。
   - 门禁与来源证据：[18项测试与真实物理门禁交付 v2](../../output/data/topic02-full-methods-20261109/niu2019-applicability/delivery-v2.json)、[4,824份 SHD 与 HDF5 全量存储审计](../../output/data/topic02-full-methods-20261109/niu2019-applicability/source-formal-v2/storage-audit.json)、[实测前端/契约 SHA 复核 v2](../../output/data/topic02-full-methods-20261109/niu2019-independent-review-v2.json)、[层间依赖静态复核](../../output/data/topic02-full-methods-20261109/niu2019-root-static-review-v2.json)及公开九网 fit-only 门禁 `0aef7ff7` 均 PASS 后，才执行[第 6.2 节](#62-niu2019宽带独立评测)的正式运行 [`7340ebff`](../../output/data/20261109T050559Z-base-full-MAG-Niu2019-7340ebff/report.json)（计算前主动撤销的旧排队任务记录于 [`superseded-before-compute-v1.json`](../../output/data/topic02-full-methods-20261109/superseded-before-compute-v1.json)）。
