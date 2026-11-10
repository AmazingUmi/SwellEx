# SwellEx 项目进展

核对日期：2026-11-10。本版根据当前源码、保留结果、专题02原文一致性审计、2026-11-10专题03方案2受控消融与同预算GRNN校准批次，以及2026-11-10专题04小样本音频识别方法化用与极小样本退化机制解耦批次修正项目状态。历史PASS仅对应其各自冻结源码和配置，不能跨批次迁移。更早的完整进展保存在[清理前快照](../archive/source/doc/project-progress.pre-cleanup.md)。

追加工作以 `30cdc1e` 为检查点，此后不再提交或推送。下文59槽继续作为既有适配结果保留，不能代替完整ACA/LD-TL/MTCL；完整作者ACA候选、SIO、原生KRAKEN双域仿真及两阶段迁移模块见[专题02完整方法与门禁](report/02-academic-baselines-comparison-report.md#63-完整方法材料s59时间通道审计与仿真迁移门禁)。完整LD已完成20轮仿真预训练和30轮实测微调，330留出窗MAE/RMSE为1043.304/1917.046 m；MTCL完成200轮双域预训练和50轮S头微调，435窗为844.648/1385.098 m，二者均未重现论文精度。ACA完整S5→S59的100+30+30轮已PASS，S5留出为74.333/122.667 m，S59的0%/15%/30%标签预算分别为332.739/488.090、63.976/84.479、39.512/56.343 m。三方法原生测试集合及标签预算不同，不直接排名；各项重建边界仍保留，统一Q另报。

统一Q的新完整方法采用原生特征并沿用历史测试中心、ID与标签，Q1/Q2为避免原始采样重叠各多排除10个拟合窗，形成630/160/700、550/140/800；Q3/Q4维持560/160/700、480/140/800。正式计划为3方法×4Q×3种子、各100目标轮，另计纯仿真源阶段；24份正式原生HDF5、独立LD源20轮及三方法训练门禁均已验收，36个正式任务全部PASS、444份交付文件SHA通过。四Q等权MAE为ACA 92.926±2.511、LD 111.147±4.125、MTCL 171.433±1.243 m，RMSE为109.177±2.882、181.625±29.012、225.601±0.613 m；先对每种子的四Q取均值，再算三种子样本SD。ACA汇总最低，LD在Q2/Q4的MAE及Q2的RMSE更低；不宣称所有任务一致排序。旧59槽与新Q1/Q2不具有完全相同训练预算，Q对共享测试输入，种子SD不代表跨环境不确定度。完整来源、逐Q表与图件见[02第6.1节](report/02-academic-baselines-comparison-report.md#61-统一q使用原生输入36个正式运行完成)。

另按用户确认新增Niu2019独立宽带路线：无标签S5信号审查固定6组36个200–400 Hz扫频事件，保留全部9个完整一维ResNet50和真实多环境仿真；MAG输入、粗细分类及独立协议与通用二维ResNet18/50和Q矩阵分开。24环境/69,120样本及固定更新预算是明示计算规模适配。v2源库与36/6实测事件HDF5、18项测试、物理门禁和全量存储审计均PASS；独立及公共CUDA门禁均已PASS，正式九网run `7340ebff` 完成11000次更新及全部评估：四个仿真测试环境距离MAE/RMSE为276.684/791.691 m，36个实测事件为4789.615/5686.306 m，实测偏差+4755.827 m。该移植未重现论文精度；保留全部负面结果，不用测试误差调参，名义深度仅作代理。详见[方案与材料边界](report/02-academic-baselines-comparison-report.md#65-niu2019独立宽带路线的信号证据与冻结方案)。

2026-11-10追加完成专题03方案2受控消融与同预算小样本GRNN校准批次（不改写75组历史运行结果）：在远端验证Quick Gate `20261110T030038Z-base-full-all-all-468d52e2`（`PASS`）与一致冻结源码摘要 `ef8bbeb37715b0bfea002e7e27f04b05ee95444de5296093db86a11e151a187b` 下，48份预注册预设（[review_20261110](../scripts/remote_workflow/presets/small_sample_generalization/review_20261110/README.md)）驱动的48组正式运行 / 75个新增槽位全部 `PASS`（100%复用既有HDF5特征缓存），连同历史锚点共509槽位台账经汇总校验 `PASS`。该批次补齐了统一 `lambda_cl=0.20` 的严格 `2×2`（`±LD × ±CL@0.20`）因素消融、`complex_FreqConformer_LD` 三组件 Leave-One-Out 消融（透明披露 `is_rbd` 超参分支）及 `Q1–Q5` 四档同索引 `periodic_blocked GRNN` 小样本曲线；完整台账与指标见[补充消融汇总](../output/data/topic03-ablation-20261110/summary/summary.md)、[新增运行清单](../output/data/topic03-ablation-20261110/new-runs-manifest.json)与[专题03第6节](report/03-small-sample-architecture-report.md#6-2026-11-10-补充消融与同预算-grnn-校准结果)。

2026-11-10追加完成**专题 04 小样本音频识别方法化用与极小样本退化机制解耦批次**：在远端门禁 Quick Gate `20261110T060421Z-base-full-all-all-8f901dac`（`PASS`）与 Smoke Gate `20261110T060800Z-base-full-all-all-9baa001e`（`PASS`）及一致冻结可执行源码摘要 `d330b71796f585234f55d625d5439fd726dd5b7130c14170968798abe7973ce5` 下，168 份预注册配置（[`topic04_audio_fewshot`](../scripts/remote_workflow/presets/small_sample_generalization/topic04_audio_fewshot/README.md)）驱动 **210 组远端运行 / 450 个新增槽位全部 `PASS`**（100% 命中既有 `SCM`/`RBD` `/X` 缓存，零数据重生成、零跳窗未标注样本利用），联合专题 02/03 同协议冻结锚点 509 槽位，总计 **959 个槽位** 经 [`topic04_audio_summary.py`](../scripts/remote_workflow/topic04_audio_summary.py) 审计 `PASS`（见 [`output/data/topic04-audio-20261110/summary/`](../output/data/topic04-audio-20261110/summary/) 与 [`04-audio-small-sample-methods-report.md`](report/04-audio-small-sample-methods-report.md)）。核心实证结论：（1）**主矩阵四档密度（`batch_size=64`）**：`audio_ProtoKernelNet`（`73.7k`/`73.6k` 参数）在 `SCM Q1–Q4` 四象限等权均值下取得 `100%=94.97±5.81 m`（第2）、`50%=93.21±7.63 m`（**第1**）、`25%=92.25±2.57 m`（**第1**）、`12.5%=98.63±11.00 m`（**第1**，减半退化斜率仅 `+1.00±1.04 m / halving`），在 `12.5%`（`61–81` 窗）下优于 `audio_BCSubSpecNet`（`115.61±9.63 m`）、`complex_FreqResNet`（`116.40±5.28 m`）、`audio_SpecMAENet`（`119.27±9.58 m`）、同预算 `GRNN_periodic_blocked`（`120.02 m`）、`audio_FilterMixNet`（`122.62±5.66 m`）及 `complex_FreqConformer_LD`（`195.37±18.50 m`）；五象限 `Q1–Q5` 均值同样在 `50%/25%/12.5%`（`95.48±4.55 / 93.76±3.53 / 100.22±8.48 m`，斜率 `+1.02±1.68 m / halving`）连续位居第 1，其中 `Q4 12.5%`（`61` 窗）达 `78.12±19.69 m`（第1）。（2）**四组件 LOO 消融（`100%` vs `12.5%`）**：证实 `RnCLoss` 是防止极小样本支持集核坍缩的关键正则（剥离后 `12.5%` `SCM Q1–Q4` MAE 恶化 `+12.80±3.45 m` 至 `111.43±8.36 m`，超额退化 $\Delta\Delta\text{MAE} = +14.48\pm2.68\text{ m}$，`Q2`/`Q4` 分别恶化 `+24.96 m` / `+22.37 m`）；同时发现 `w/o BCBackbone`（使用 2D 复残差主干配合支持集原型核读出与 `RnCLoss`）在 `SCM Q1–Q4` `100%` 与 `12.5%` 下进一步达到 `89.81±4.92 m` 与 `91.72±8.78 m`（五象限 `91.53±4.72 m` 与 `94.41±9.14 m`），证明小样本退化瓶颈在于高维参数化读出头而非 2D 复卷积主干本身。（3）**`batch_size=16 vs 64` 步数饥饿解耦（`25%` 与 `12.5%`）**：在 `12.5%` 下将 `batch_size` 从 `64`（每轮 `1–2` 步）降至 `16`（每轮 `4–5` 步）使 `complex_FreqConformer_LD` 的 `SCM Q1–Q4` MAE 骤降 `-86.36±16.82 m`（`195.37 -> 109.02±2.19 m`，`Q4` 从 `285.14` 降至 `118.39 m`），定量证实其 `12.5%` 退化中 `77.7%` 源于固定轮数下的梯度步数饥饿、`22.3%`（`+24.80 m`）源于架构固有样本渴求；而 `audio_ProtoKernelNet` 在 `bs=16` 下进一步降至 `94.25±7.90 m`（五象限 `95.87±6.71 m`），以 `12.5%` 样本反超自身 `100% (bs=64)` 全样本表现。

## 当前代码与本轮实现

| 范围 | 状态及边界 |
|---|---|
| 数据生成 | Python生成RBD/SCM，支持时间窗、Hann/boxcar、窗内/全记录去均值、多快拍、频率选择及两类生成期切分。本轮新增原始音频Log-Mel/GCC-PHAT及同步复频域pressure旁路，保留原 `/X` 定义；原生输入契约与短程闭环已通过本轮远端验收 |
| 历史 `base_pack` | 保留10个项目神经架构、GRNN与两类MFP的历史身份和产物。`niu_Classifier`、`aca_ResConformer`、`mtcl_Net`、`complex_FreqResNet_LD`属于借鉴变体；旧LFDMFP不等价于Song 2024 |
| 新论文核心路径 | 另设NiuFNN（RBD/SCM）、ACA_Paper/LD_Paper/MTCL_Paper（SCM）身份，保留旧模块。该批次为17架构/31槽位、神经25槽位；后续新增完整作者ACA候选后为18架构/32槽位、神经26槽位，专题04新增4种音频启发架构（`TOPIC04_NEURAL_MODELS`，RBD/SCM双路）后全部注册为22架构/40槽位、神经34槽位（RBD 15、SCM 19），旧默认10神经架构范围不变；注册、输入、公式/状态与短程闭环已验收，正式59有效槽与3条LF替代链已远端验收；不等于完整论文复现。见[catalog](../scripts/network_training/catalog.py)与[固定计划](report/02-academic-baselines-comparison-report.md#51-已实现的输入参数与训练边界) |
| 专题04小样本音频架构 | `TOPIC04_NEURAL_MODELS` 显式注册 `audio_FilterMixNet`、`audio_BCSubSpecNet`、`audio_SpecMAENet`、`audio_ProtoKernelNet`（RBD/SCM双路8槽位，总计22架构/40槽位、神经34槽位）。`audio_ProtoKernelNet` 维护支持集原型记忆库（仅由训练子集 `ids` 拟合、`on_epoch_end` EMA同步并随检查点 `extra_state` 恢复，验证/测试只读查询且支持 `proto_{bc_backbone,filter_mix,rnc_loss,local_residual}` 正交消融开关）。168份预注册配置驱动210组运行/450新增槽位与联合959槽位汇总均已远端 `PASS`。见[专题04报告](report/04-audio-small-sample-methods-report.md) |
| 公平性与物理方法修复 | GRNN同索引周期holdout只以train索引建库；时间隔离按原始时间支持判定；LFDMFP采用同步pressure、水柱积分及自谱扣除，旧artifact拒绝。v1的2m梯形求积复用辅助depth search已修为独立开放GL8算子v2，2m/1e-5/6资源/阈值与辅助深度独立。合成与代表性无标签门禁通过，S1短程全run、Q4首次v2的401距离/102频对LF分项通过，Q1–Q4整run及全网格证书均通过，Q1–Q3 v1→v2替代映射完成。六协议23个保存产物索引/四档抽稀parity通过，RBD单run/缺历史checkpoint限制仍披露 |
| 调度与交付 | 公共入口为 `./scripts/run.sh base_pack`，按neural/grnn/mfp分发；源码快照上传、冻结uv/CUDA、后台存活及交付SHA256校验继续遵循[远端指南](guides/remote_workflow/run-and-validate.md) |

退役内容仍仅作归档参考，见[归档索引](../archive/README.md)：ELM、real_CNN、joint_feature_pack、data_scale_pack、MoE_data_scale与MoE_learn。不得从活动代码导入。

## 本轮远端验证与正式交付

早期适配批次在2026-11-09本地日期运行，其UTC验证run ID以20261108开头；后续完整方法扩展run ID以20261109开头，另见上方补齐清单。完整[验证台账](../output/data/topic02-review-20261109/validation-ledger.json)、[专题02验证表及参数边界](report/02-academic-baselines-comparison-report.md#52-远端验证台账与保留失败)保留失败与复测，不能只报最终PASS。

| 验证 | 完整run ID或独立证据 | 当前结论 |
|---|---|---|
| 首quick与修复后quick | `20261108T161736Z-base-full-all-all-db5564b1` → `20261108T162028Z-base-full-all-all-01cfeda7` | **FAIL → PASS**；同步默认/可选目录契约、时间支持测试夹具，未据测试误差改方法参数 |
| 通用smoke | `20261108T162425Z-base-full-all-all-119ffa17` | **PASS**；生成、神经/GRNN短程、续训与绘图闭环 |
| 原生4神经模型与LFDMFP短程 | `20261108T162536Z-base-full-SCM-LFDMFP+NiuFNN+ACA_Paper+LD_Paper+MTCL_Paper-627b8798` → `20261108T162828Z-base-full-SCM-LFDMFP+NiuFNN+ACA_Paper+LD_Paper+MTCL_Paper-d2aa9427` | **FAIL → PASS**；首轮失败为绘图canonical pair映射，修复后全闭环通过；复用已生成数据项标SKIP |
| 绘图及汇总回归 | 上述d2aa9427绘图快照41项；首版汇总器7项及[v2替代链测试](../output/data/topic02-review-20261109/summary-unit-tests-v2.log)12项 | **PASS**；旧失败/日志保留，v2验证显式superseded/replacement和测试身份，不把负对照诊断当总体失败 |
| 后续整合quick | `20261108T164531Z-base-full-all-all-0661f48c`、LFv2 `20261108T174424Z-base-full-all-all-c623e4d5` | **PASS**；各48组quick检查加数据数值、环境及源码完整性 |
| LFv2独立验证 | [求积审计及原始证据](report/02-academic-baselines-comparison-report.md#56-lfdmfp全水柱开放gl8算子与收敛证书) | CPU合成11项、CUDA合成predict对照、工作流契约19项及3距离×3频对真实环境无标签诊断PASS；四Q的401距离全网格证书均通过：Q1/Q2为22频率/26频对，Q3/Q4为63有效频率/102频对，最终终态及替代链完整 |
| LFv2 S1真实短程端到端 | `20261108T175940Z-base-full-SCM-LFDMFP-96fac111` | **全run PASS**，数据生成、build/predict、绘图与源码未变 |
| Q4 W9全网格LF分项 | `20261108T181658Z-base-after-SCM-GRNN+LFDMFP+NiuFNN+ACA_Paper+LD_Paper+MTCL_Paper-6fd46f0f`；[参考摘要](../output/data/topic02-review-20261109/lfd-Q4-full-grid-summary.json) | LF build/predict通过；原64频轴剔除无模态1Hz后63频/102频对/401距离，第4/5次界2.7519103e-6/6.2675143e-7，27904节点，预算6/阈值1e-5；后续整run已PASS，六面板视觉QA通过 |

[最终验证台账](../output/data/topic02-review-20261109/validation-ledger.json)追加 `final_acceptance=PASS`，包括59有效槽、17个正式run、49神经槽各100 epochs及3条superseded和证据哈希；[更新前台账](../output/data/topic02-review-20261109/validation-ledger-before-final.json)另存，历史FAIL不覆盖。LFv2四Q的完整证书/终态见[最终验收](../output/data/topic02-review-20261109/final-59/final-verification.json)，图件换行修复后41测试和5份range-time视觉QA通过，Q4原六面板QA独立保留。

冻结环境摘要 `fffb003561f1d581476a8f5cf7774a1c5e35e5377b3c7fd38d083c117c3fe45f` 下，NVML初始化有告警，但torch CUDA设备与后续前反向/训练通过；未改驱动、依赖或回退CPU。早期核心/科学只读终审未发现其范围内阻断，后续LF求积缺口独立修复；前次审计和工程PASS都不扩展为完整论文重现或物理真实性证明。

正式交付已完成：[ledger-final](../output/data/topic02-review-20261109/ledger-final.json)选择17个run、59有效槽，其中48个SCM神经槽、8个SCM GRNN/LF槽及3个RBD辅线槽。神经槽合计49，元数据均完成100 epochs；GRNN/LFDMFP无epochs。Q1–Q3三条LFv1明确superseded，由新v2完整run替代，原日志/指标另存，Q4首次即v2。冻结AdamW lr=3e-4/weight decay=1e-4、验证RMSE选checkpoint等参数未据测试误差重选。

[远端最终汇总](../output/data/topic02-review-20261109/final-59/summary.md)、[等权汇总](../output/data/topic02-review-20261109/final-59/equal_weight.md)、[59槽完整run索引](../output/data/topic02-review-20261109/final-59/slots.md)、[3条退役链](../output/data/topic02-review-20261109/final-59/superseded.md)与[provenance](../output/data/topic02-review-20261109/final-59/provenance.json)已取回，诊断无错误。四Q平均MAE：GRNN117.904m，MTCL同域消融118.154±7.461m，NiuFNN128.169±0.365m，LD从头训练150.296±3.473m，ACA输入适配161.493±14.008m，LFv2 577.831m。GRNN/MTCL约0.250m差不支持稳定优劣；确定性单次方法不写种子SD。完整RMSE、逐Q和RBD辅线见[专题02最终结果](report/02-academic-baselines-comparison-report.md#53-正式59槽结果远端验收完成)。等权按配对种子先四Q平均再SD，平均RMSE不是pooled RMSE。

上述59槽中的LD是 `from_scratch_ablation`，MTCL为 `single_domain_range_ablation`；它们缺少原仿真预训、双域/深度配对和实测迁移，不使用完整LD-TL/MTCL迁移结论。后续完整方法有独立run与结果表，不追溯更改这些身份。ACA原始能量/时延、LFDMFP跨频相位拥有不同输入条件，不能仅因HDF5载体相同宣称所有方法信息相同。

## 已保留的历史实验

| 实验 | 保留观察 | 可作出的结论 |
|---|---|---|
| 历史 `range_overlap` before→after | 单种子RBD complex_CNN的MAE/RMSE为72.6/98.7m；SCM为90.5/121.0m | 属于清理前随机验证协议，不能等同后续带隔离带的同协议结果 |
| 历史 `full_interleaved` | SCM GRNN的MAE/RMSE为4.7/31.5m | 训练测试邻窗仅差1s，反映该交错协议下的邻近参考能力，不证明跨侧或未知环境泛化 |
| 多快拍SCM专题01 | 92组历史独立运行覆盖预处理、时间孔径和频率选择；窄带S1 BestPrep下complex_CNN为92.2±7.5m MAE；宽带W9反向为91.3±3.1m | 支持所列协议下预处理与时间孔径的经验差异，跨尺度样本预算和隔离带差异需一并披露。见[专题01](report/01-scm-multisnapshot-report.md) |
| 项目主干对照 | complex_FreqResNet在SCM宽带W9正向为77.5±4.1m MAE，complex_CNN为101.9±4.2m | 支持该主干组合在该任务优于历史对照；前端、主干及读出变化不能自动拆成单组件因果贡献 |
| 专题02旧方法集合 | 原报告122表行对应121唯一run，保留指标和PASS溯源；项目LD的Q1–Q4平均MAE为96.5m，旧mtcl_Net在Q1为84.0±1.3m，旧aca_ResConformer在Q4为70.0±4.2m | 数值属于借鉴变体。GRNN旧参考预算不齐，旧LFDMFP运算不等价，不能当作原论文公平排名。见[专题02复核版](report/02-academic-baselines-comparison-report.md)及其历史快照链接 |
| 专题03项目架构与抽稀 | 历史Conformer项目模型Q1–Q4平均MAE/RMSE为84.2/96.7m，Q5为83.2±5.0m MAE；50%五任务平均MAE为95.8m；更稀疏时标量模型退化较平缓。`2026-11-10`补充48组运行/75槽位完成等权`2×2`（`mtcl_Net(0.20)`五任务MAE `103.41±0.63m`）、三组件LOO消融及同索引`periodic_blocked GRNN`四档曲线（五任务MAE `119.80/122.11/122.48/121.00m`） | 历史75运行与旧`legacy GRNN`原样保留不改写；补充实验量化了LD主效应（`SCM Q1–Q4` `-11.41±3.30m` MAE、交互项 `-0.47±2.20m`）及`ContrastCal`/`HybridReadout`/`StriationConformer`工程净贡献，仍不宣称普适样本密度阈值或跨海况泛化。见[专题03复核版](report/03-small-sample-architecture-report.md)及[第6节](report/03-small-sample-architecture-report.md#6-2026-11-10-补充消融与同预算-grnn-校准结果) |
| 专题04小样本音频化用与机制解耦 | 210组新运行/450槽位联合509历史锚点共959槽位`PASS`：`audio_ProtoKernelNet`在`SCM Q1–Q4` `50%/25%/12.5%`（`93.21±7.63 / 92.25±2.57 / 98.63±11.00 m`，斜率`+1.00±1.04 m/halving`）与`Q1–Q5` `50%/25%/12.5%`（`95.48±4.55 / 93.76±3.53 / 100.22±8.48 m`）均居第1；LOO消融证实`RnCLoss`抑制`12.5%`核坍缩（剥离恶化`+12.80±3.45 m`）且`w/o BCBackbone`达`89.81±4.92 / 91.72±8.78 m`；`bs=16`使`complex_FreqConformer_LD`在`12.5%`下`SCM Q1–Q4` MAE骤降`-86.36±16.82 m`至`109.02±2.19 m`，`audio_ProtoKernelNet`降至`94.25±7.90 m` | 证明非参数化支持集原型核读出配合物理距离连续对比正则（`RnCLoss`）可有效克服小样本高维参数读出过拟合，且定量解耦出固定轮数下`complex_FreqConformer_LD`极小样本退化中`77.7%`源于梯度步数饥饿、`22.3%`源于架构样本渴求；全部训练严格遵守零跳窗未标注样本利用，不宣称跨海况外推。见[专题04报告](report/04-audio-small-sample-methods-report.md) |

历史Quick Gate `20261108T062521Z-base-full-all-all-7ccdaa87`及专题03原运行索引均予保留；它们证明当时相应工程检查通过，不构成本轮新增模块、sidecar和切分修复的验证；`2026-11-10`专题03补充消融与`periodic_blocked GRNN`批次由独立Quick Gate `20261110T030038Z-base-full-all-all-468d52e2`（`PASS`）覆盖；`2026-11-10`专题04小样本音频方法与退化解耦批次由独立Quick Gate `20261110T060421Z-base-full-all-all-8f901dac`（`PASS`）与Smoke Gate `20261110T060800Z-base-full-all-all-9baa001e`（`PASS`）覆盖。

## 原文核查后修正的方法身份

详细页码、公式、PDF与源码证据见[经典方法审计](report/02-academic-baselines-comparison-report.md#21-经典学习与物理方法原文逐项核对)和[神经方法审计](report/02-academic-baselines-comparison-report.md#22-神经方法原文与共享组件逐项核对)。

- Niu 2017原方法是单隐藏Sigmoid硬分类FNN，纯CE、argmax读出。历史三层软标签MLP不能代表该方法；新NiuFNN的K=64、训练距离grid、频率数与统一预算须列为必要适配。
- ResNet18/50为通用二维SCM/RBD回归基线；独立Niu2019 MAG路线另行实现完整一维九网分类及多环境仿真，不把旧模型重新命名。其旧误差不能否定原论文幅度路线。
- ACA原方法需要Log-Mel/GCC-PHAT、原AGC和共享融合。早期四阵元子阵属于适配；新 `ACA_Author` 使用21阵元/210对、40,502,545参数和固定作者历史源码数值对照，但该版本与定稿实验的一一对应尚无作者确认。统一Q从头训练与独立S5→S59迁移分别报告。
- LD-TL需要论文1D-CNN、物理高斯标签、soft CE/argmax、逐样本动态更新及仿真预训后微调。MTCL-Net需要完整SCM、双距离任务、Siamese margin、标准/扰动环境配对和冻结后微调。缺少原仿真和迁移时，只能称核心机制与任务适配。
- 固定环境Bartlett不代表距离相关环境反演或SBL；真实LFDMFP需要复匹配幅度、完整水柱积分及自谱扣除。旧差频SCM/RBD积的指标独立保留，pressure路径不能复制成RBD结果。
- 共享距离正则的核为 `exp(-|Δr|/tau_r)`，属于拉普拉斯型而非高斯核；历史mtcl_Net的CL权重0.25，LD+CL为0.20（`2026-11-10`已用统一`lambda_cl=0.20`独立补齐等权`2×2`对照，历史`0.25`保留不改写）。专题03仍撤回“训练少8倍导致批内邻居少8倍”的无直接证据断言。

## 数据解释与尚未完成的研究

| 项目 | 当前证据与限制 |
|---|---|
| 新模块与正式结果 | 59有效槽、17正式run、49神经槽100 epochs和3条LF替代链最终PASS。新数值仅属本轮固定任务、输入和预算，不将历史指标迁入新表，不声称完整论文实验重现 |
| 原有输入与索引 | [六协议最终parity](../output/data/topic02-review-20261109/parity-v3-six-protocols-final.json)PASS/COMPLETE，23个保存的神经/GRNN产物；SCM Q1–Q4、RBD Q5/Q2的原数组、实际切分与stride1/2/4/8一致，原始训练/验证支持互斥。RBD Q2旧神经checkpoint为NOT_AVAILABLE，以冻结旧helper作用于真实HDF5为依据，不能声称旧神经artifact直接比对 |
| 新增原生特征跨run | [输入parity](../output/data/topic02-review-20261109/new-input-parity-final.json)读取17run/34HDF5；SCM8组train/test全部20个dataset（含4native）跨cache/种子/替代run字节一致。RBD4组各单run，`SINGLE_RUN_NO_CROSS_RUN_COMPARISON`，总体跨run范围为`PARTIAL_SINGLE_RUN_GROUPS`，不声称RBD native跨run通过 |
| GRNN比较预算 | 周期`periodic_blocked` holdout仅以train索引建库，与neural训练/验证隔离带及保端点抽稀步长一致。历史专题03旧GRNN仍属`legacy`随机CV及未扣验证/隔离带预算（五象限四档均MAE `126.97/135.31/134.01/131.07 m`），历史结果原样保留不改写；`2026-11-10`已完成12组补充运行（15槽位）联合专题02 `100%`锚点的`Q1–Q5`四档同索引`periodic_blocked GRNN`重跑，参考窗数（`640/321/161/81`、`560/281/141/71`、`480/241/121/61`）与神经逐档严格一致，五象限均MAE为 `119.80 / 122.11 / 122.48 / 121.00 m`（`SCM Q1–Q4`为`117.90 / 120.74 / 120.50 / 120.02 m`），纠正了旧随机CV邻窗泄漏与选参失真。见[小样本GRNN核验表](../output/data/topic03-ablation-20261110/summary/grnn_small_sample.md) |
| Q3实际样本计数 | [旧产物审计](../output/data/topic02-review-20261109/parity-q3-count-audit.json)20checkpoint确认神经full/50%/25%/12.5%=560/281/141/71，验证160；旧GRNN三档401/201/101。文档计数原误写528/265/133/67已更正；按表2–13指标列抽取，107模型结果行/887指标cell与旧快照完全一致，非整行字节一致；首次错误expected_counts的FAIL保留，最终parity通过。Q4维持480/140 |
| 小样本与消融 | 既有抽稀协议含36份`Q1–Q4×3步长×3种子`预设（`Q5`复用`Q1`选`RBD`），历史神经小样本结果保持不变；`2026-11-10`新增48份预注册预设（[review_20261110](../scripts/remote_workflow/presets/small_sample_generalization/review_20261110/README.md)）已在门禁`468d52e2`（源码`ef8bbeb3...1a187b`）下完成48组运行/75槽位（509槽位总台账`PASS`，见[补充汇总](../output/data/topic03-ablation-20261110/summary/summary.md)与[专题03第6节](report/03-small-sample-architecture-report.md#6-2026-11-10-补充消融与同预算-grnn-校准结果)）：等权`2×2`（`±LD × ±CL@0.20`）中`mtcl_Net(0.20)`五象限均MAE为`103.41±0.63 m`（历史`0.25`为`103.63±1.02 m`），确认主导降错来自LD（`SCM Q1–Q4` $\Delta_{\text{LD}}=-11.41\pm3.30\text{ m}$ MAE / $-24.21\pm3.15\text{ m}$ RMSE，交互项 $I=-0.47\pm2.20\text{ m}$ / 五象限 `-0.62±1.75 m`）；`complex_FreqConformer_LD`逐组件LOO透明披露`is_rbd`超参分支并量化五象限$\Delta\text{MAE}$（`ContrastCal` `+7.27±1.21 m`、`HybridReadout` `+3.91±3.99 m`、`StriationConformer` `+1.39±1.17 m`且集中于宽带`Q3/Q4`）。同日专题04新增168份预注册预设（[topic04_audio_fewshot](../scripts/remote_workflow/presets/small_sample_generalization/topic04_audio_fewshot/README.md)）在门禁`8f901dac`/`9baa001e`（源码`d330b717...973ce5`）下完成210组运行/450新增槽位（联合总台账959槽位`PASS`，见[专题04汇总](../output/data/topic04-audio-20261110/summary/)与[专题04报告](report/04-audio-small-sample-methods-report.md)）：严格零跳窗未标注样本利用，`bs=16`诊断槽位与`wo_*`消融槽位同`bs=64`主矩阵严格隔离；证实`RnCLoss`抑制`12.5%`支持集核坍缩（剥离后`SCM Q1–Q4`恶化`+12.80±3.45 m`、$\Delta\Delta\text{MAE}=+14.48\pm2.68\text{ m}$），`w/o BCBackbone`表明小样本瓶颈在于高维参数化读出头而非2D复残差主干，且`bs=16`解耦出`complex_FreqConformer_LD`在`12.5%`下`77.7%`退化源于固定轮数梯度步数饥饿。逐运行物理LD越界截断统计及独立海况/跨事件外推验证仍作为后续边界保留 |
| 源码与训练元数据 | [最终源码/配置审计](../output/data/topic02-review-20261109/source-contract-audit-final.json)PASS/final_acceptance=true，覆盖59槽/49神经槽。快照逐run区分49raw相同与42raw＋7docstring-only/可执行AST一致；当前工作区为后者。[7文件AST证据](../output/data/topic02-review-20261109/legacy-model-docstring-proof.json)保留。元数据证明100 epochs，不替代checkpoint张量或远端数值检查 |
| 图件身份 | 原Q1–Q3混合面板含superseded LFv1，不能作为全部当前方法图；Q4原六面板QA通过，换行修复后[5份range-time QA](../output/data/topic02-review-20261109/visual-qa-title-wrap.json)和[41项测试](../output/data/topic02-review-20261109/title-wrap-tests.log)通过，不扩大为每张新PDF均目视验收。图在haiqin生成，本地仅渲染检查；[5组metrics.csv新旧字节一致](../output/data/topic02-review-20261109/title-wrap-metrics-byte-parity.json)PASS，没有本地重算 |
| LFv2积分门禁 | 四Q的401距离/参与频率/频对证书均通过同一2m/1e-5/6规则，连续两次相邻离散成本差界达标，不读取压力/标签。该差界不是真值余项界或声环境真实性证明。4次预算原拒绝保留，仅扩资源至6次，不放宽阈值；高海试误差未触发反向调参 |
| 因果机制 | 偏差符号、浅深度极值、特征对比度与误差不能单独定位海底斜坡、阵倾或拖船声源；需要独立几何、环境敏感性、声源分离及受控消融，去偏RMSE不是物理下界 |
| 独立环境与外推 | before↔after仍属同S5录音。跨事件/海域/独立航迹及原论文完整仿真到实测迁移未完成；种子SD仅为训练随机性，不是跨海况置信区间。总样本数不直接推出批内邻居密度或普适最少样本数 |
| 评测范围与输入 | `range_overlap`用两侧真值距离构造共有支持；Mel刻度离散DFT选频不等于Log-Mel滤波器。ACA原始能量/时延及pressure跨频相位拥有不同信息条件，HDF5载体相同不证明所有模型输入信息相同 |
