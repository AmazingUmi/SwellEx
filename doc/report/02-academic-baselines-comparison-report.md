# 专题 02：水声测距方法实现复核与同协议评估

复核日期：2026-11-09。本版依据[经典方法审计](02-paper-fidelity-audit-classic.md)与[神经方法审计](02-paper-fidelity-audit-neural.md)更正方法身份、比较条件及结论强度。审计中的论文页码、公式和修复前源码位置是具体证据入口。本版不将历史实现结果改称原论文结果，分别登记核心实现验收、短程闭环与正式评估状态；本轮59个有效槽与3条LFv1替代链已完成远端验收；完整论文训练阶段与独立环境泛化仍按下文限制解释。

## 1. 当前结论与历史证据

本轮已完成NiuFNN、ACA/LD/MTCL核心任务适配、GRNN同索引holdout及LFDMFP压力GL8 v2的实现与远端验收，17个run的59有效槽和3条LF替代链全部通过。新结果支持本S5固定协议下的描述：GRNN与MTCL同域消融四Q平均MAE接近（117.904m与118.154±7.461m），不能据约0.250m差声称稳定优劣；LFv2积分证书通过仍伴随较大海试误差。完整新表、输入差异与未复现的论文训练阶段见第5节。

专题 02 的历史预测和日志仍有保留价值，但此前“学界方法同协议复刻”的表述超过了实际实现范围。历史 `niu_Classifier`、`aca_ResConformer`、`mtcl_Net` 和 `complex_FreqResNet_LD` 是本项目借鉴变体；旧 `LFDMFP` 与 Song 2024 的核心运算不等价。`ResNet18/50` 是通用二维回归基线。GRNN 的高斯核与 SCM 输入基本符合所引方法，但原实验的参考集和调参切分不符合本项目神经网络的同索引比较条件。

历史报告保存在[审计前完整快照](../../archive/source/topic02-pre-audit/doc/report/02-academic-baselines-comparison-report.md)，其中保留全部逐象限指标、预测图件引用及附录完整 run ID。原表共122行，对应121个唯一 run；共享或重复引用不能计作额外独立实验。历史运行的 `PASS` 表示相应冻结源码、配置与交付流程通过，不证明原方法复现一致，也不证明物理解释正确。

| 证据 | 可追溯入口 | 本版用途 |
|---|---|---|
| 历史11种实现的Q1–Q4统计及Q5辅线 | [原报告第二、四节及附录](../../archive/source/topic02-pre-audit/doc/report/02-academic-baselines-comparison-report.md) | 记录原实现的数值表现，不作为修复后排名 |
| 经典方法原文与实现差异 | [Niu、GRNN、ResNet、Bartlett和LFDMFP审计](02-paper-fidelity-audit-classic.md) | 确定必须保留的核心与重跑范围 |
| 神经方法原文与实现差异 | [ACA、MTCL、LD及共享组件审计](02-paper-fidelity-audit-neural.md) | 区分必要适配、借鉴改写和缺失阶段 |
| 同一录音的小样本项目变体 | [专题03修订报告](03-small-sample-architecture-report.md) | 保留历史指标，限制消融和泛化解释 |

## 2. 原方法、必要适配与项目变体

“忠实核心”指输入、运算、目标与读出保留原文的关键机制；“必要适配”指明示的阵元/频点数量、距离范围、独立验证、输出接口和训练预算选择；“借鉴变体”指改变关键表征、主干或目标。完整方法还必须包含原文要求的仿真、迁移和训练阶段。实现部分核心或从头训练不能称完整论文复现。

| 原方法或基线 | 忠实核心及可接受适配 | 历史实现身份 | 本轮修复/扩展与尚未复现部分 |
|---|---|---|---|
| Niu 2017 FNN | 单快拍单位范数声压的平均SCM，上三角实虚部跨频拼接；单隐藏Sigmoid、Dropout、硬标签CE、argmax距离类。频点数、训练距离支持和K可明确适配 | `niu_Classifier` 有根号压缩、LayerNorm、三层GELU、Gaussian KL、回归目标和期望读出，是软标签MLP变体 | 已实现并验收 `NiuFNN` 核心路径；K=64与训练集物理距离bin属于统一协议适配。原文138类、单频/66频、训练预算及数据时段不照搬为已重现。RBD只能另标输入迁移 |
| Wang & Peng 2018 GRNN | 欧氏距离高斯核、参考标签归一加权；SCM压缩排列适配不改变欧氏距离。原文随机k折MAPE可保留为独立论文协议 | 旧Q实验随机CV在W9重叠窗间可能共享原始采样，且全量建库额外使用了神经网络验证/gap样本 | 新增同协议路径采用相同时间阻隔train/val索引，sigma只在验证集选、参考库仅拟合训练子集。此选择与原文随机CV分别披露，不能把内部选择泄漏风险扩大为已发现跨CPA测试泄漏 |
| Niu 2019 magnitude-only ResNet | 单水听器原始声压模值、全向量及分段归一、一维ResNet50、粗细距离/深度硬分类、大规模环境仿真训练 | 当前 `ResNet18/50` 消费SCM/RBD实虚双通道，采用二维视觉骨干和标量回归 | 保留通用二维回归基线标签。原幅度一维分类路线及仿真训练尚未复现；当前劣势不能评价该论文路线 |
| 固定环境 Bartlett | 单位replica的SCM二次型及多频非相干汇总；输入的逐快拍归一约定另行披露 | `Bartlett_MFP` 可作为固定 `.env` 下的非相干Bartlett基准；RBD含波束域投影适配 | 未实现Musil的距离相关环境反演，也未实现Gemba的多频SBL。简正波自一致性不等于KRAKEN或真实海洋场独立验证 |
| Song 2024 LFDMFP | 同步复声压与replica先形成复数匹配幅度；完整水柱深度积分后取模，再扣除两个自谱项，以成本argmin估距离 | 旧实现对频率间SCM/RBD做逐元素差频积并二维寻峰，缺少原文积分与自谱扣除 | 已实现同步复频域快拍sidecar及独立算法版本校验；W9跨快拍/多频对聚合是本项目必要扩展。缺sidecar应拒绝。原RBD Q5不自然支持该方法，不能复制pressure结果充数 |
| Vo 2025 ACA-Net | 原始音频生成Log-Mel与GCC-PHAT；原式AGC、双ResNet分支、可学习2×2共享融合和时序Conformer；MSE回归 | `aca_ResConformer` 用归一化SCM/RBD能量–相位和频率注意力，缺少原始Log-Mel/GCC-PHAT及原AGC，是项目变体 | 已实现并验收 `ACA_Paper` 原始特征路径；native阵列/子阵选择、未公开的层通道、Mel与GCC细节必须列为实现选择。统一CPA预算下从头训练不重现S5→S59及目标域微调实验 |
| Ge 2022 LD-TL | SCM、论文1D-CNN、高斯物理标签（40m）、soft CE、argmax、按样本动态标签更新，以及仿真预训后实测微调 | `complex_FreqResNet_LD` 是项目复残差主干加固定标准化高斯KL/期望头与回归损失，没有原网络、动态更新或迁移阶段 | 已实现并验收 `LD_Paper` 核心路径；物理grid、样本身份与动态标签状态进入checkpoint，验证不更新训练状态。从头实测训练仅评估该路径的统一任务适配，缺原仿真预训和迁移时不得称完整LD-TL |
| Zhao 2026 MTCL-Net | 完整Hermitian SCM、共享ResNet18、两距离任务与Siamese margin目标；标准/扰动环境按距离和深度配对，预训后冻结骨干微调 | `mtcl_Net` 是项目复残差单距离头加连续距离核KL，无跨环境双域、深度配对及冻结微调 | 已实现并验收 `MTCL_Paper` 核心接口；本轮普通海试运行明确为 `single_domain_range_ablation`，未公开margin与层参数属于实现选择。同录音配对或从头训练不能代替双环境物理仿真与迁移验证 |
| 本项目复数模型 | `complex_CNN`、`complex_FreqResNet` 及LD/CL/Conformer扩展按项目源码定义 | 属于本项目模型或历史锚点 | 可报告同一任务下的经验表现，不借论文命名追加物理准确性或未知环境泛化能力 |

原文证据、公式及可访问PDF链接见两份审计文件。ACA-Net出处为EUSIPCO 2025；MTCL-Net出处为Remote Sensing 2026，不能标为JASA。对固定高斯目标，KL与soft CE的预测梯度等价；LD历史变体的关键差异是额外回归损失、期望读出、主干与训练阶段，不能仅凭“使用KL”判错。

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

新神经模块、原始特征旁路及GRNN周期holdout已通过下节所列远端门禁及短程闭环。LFDMFP已从压力梯形v1修复为开放GL8算子v2，独立公式/输入测试、CUDA合成对照及代表性真实环境的相邻规则差界门禁已通过；S1短程全run、Q1–Q4的LFv2完整运行及401距离全网格证书均已通过，Q1–Q3的v1→v2显式替代链验收完成；上述离散门禁不证明连续积分真误差。当前活动目录共17种架构、31个方法/模型槽位，其中25个神经槽位；旧10架构默认集合不变，论文核心模块独立显式注册。核心实现验收不等于完整论文训练阶段重现，也不替代正式100轮结果。

正式方案见[测试结果读取前固定的重跑计划](02-review-20261109-run-plan.md)。神经模型统一采用100 epochs、batch size 64、AdamW（lr=3e-4、weight decay=1e-4）、cosine调度及验证RMSE选择检查点；验证比例0.20、`periodic_blocked`；Q1/Q2的 `val_gap_s=1.0`，Q3/Q4的 `val_gap_s=9.0`，神经网络与GRNN分别使用对应协议值。这些是本项目统一任务适配，不是各论文原始优化配置。`compute_loss` 返回完整模型目标，运行时不额外叠加SmoothL1。GRNN和LFDMFP没有epochs或梯度优化器。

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

LFDMFP v1曾将默认2m的辅助深度搜索步长复用于全水柱梯形求积，平滑余弦测试未覆盖最高750Hz模态振荡，压力释放表面的归一化端点置零可能带来一阶误差。修复后的[积分精度审计](02-lfdmfp-quadrature-audit.md)明确以开放GL8避免端点采样，以独立 `lfd_integration_{max_cell_m,rtol,max_refinements}=2.0m/1e-5/6` 比较相邻两级自谱/交叉算子；全部距离/参与频率/频对的水深归一化成本差界须连续两次不超过阈值才接受参考库。它只约束同一数值模态场的离散规则之差，不声称连续积分真误差界或真实声环境准确。

| LFv2独立验证 | 已完成证据及范围 |
|---|---|
| 公式/契约与分块单测 | [6次预算CPU合成测试](../../output/data/topic02-review-20261109/unit-tests-budget6.log)11项通过；显式CPU单测不是生产CPU回退，旧4次预算日志/哈希另保留 |
| CUDA算子/完整predict对照 | [RTX A5000结果](../../output/data/topic02-review-20261109/lfd-cuda-result.json)PASS；仅合成单位压力，强制分块预算256，A/C最大绝对差3.553111e-15，score差2.220446e-16 |
| 代表性真实环境无标签诊断 | [actual-env-result.json](../../output/data/topic02-review-20261109/actual-env-result.json)PASS；21阵元、0.5/1.5/2.5km及低/中/高三频对；6次预算下第4/5次差界2.1806255e-6、5.2681393e-7连续通过，接受3488单元/27904内部节点 |
| 工作流积分参数契约 | [targeted测试](../../output/data/topic02-review-20261109/workflow-quadrature-budget6-tests.log)19项通过，含默认6次预算及参数转发 |
| 真实LFv2 S1短程端到端 | `20261108T175940Z-base-full-SCM-LFDMFP-96fac111` [全run PASS](../../output/data/20261108T175940Z-base-full-SCM-LFDMFP-96fac111/report.json)，含数据生成/契约、LF build/predict、绘图及源码未变；是短程工程验收 |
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
