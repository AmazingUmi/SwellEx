# SwellEx-96 实验报告与技术路线索引

本目录存放 SwellEx-96 垂直线列阵（VLA）声源测距项目的阶段性实测诊断报告、学界代表性方法同协议对比报告及配套高分辨率统计图件，所有结论与数据均与仓库源码契约及远端 `haiqin` 交付记录逐一对齐。

---

## 一、专题报告与导航

| 报告文件 | 定位与核心内容 | 关联实验规模 |
|---|---|---|
| [01-scm-multisnapshot-report.md](01-scm-multisnapshot-report.md) | **专题一：多快拍 `SCM` 与复数卷积网络测距实验报告**：汇总 `haiqin` 上 **92 组独立 TOML 配置**（3 随机种子 + `periodic_blocked` 隔离带 `val_gap_s = T_eff`）的正交预处理消融（锁定 `BestPrep`）、窄带导频与宽带 `mel-64` 多快拍物理分岔、跨 CPA 正反偏置镜像翻转规律、网络池化瓶颈诊断及全部 `<run_id>` 索引 | 92 组 PASS 运行 + 4 幅诊断图 |
| [02-academic-baselines-comparison-report.md](02-academic-baselines-comparison-report.md) | **专题二：方法原文一致性复核与同协议评估**：区分项目借鉴变体、必要适配与完整论文方法；保留旧结果，并独立登记完整网络、物理仿真预训练及迁移流程。协议、材料与门禁见[报告第6节](02-academic-baselines-comparison-report.md#6-完整方法补齐独立运行与结果边界) | 旧修复批次17个run/59有效槽及3条LF替代链保留；完整LD、MTCL、ACA原生流程已PASS；统一Q的24份数据和Niu2019宽带/仿真数据已验收；统一Q的36个100轮正式任务全部PASS并完成独立汇总/图件核验；Niu2019九网正式评测已完成，实测表现很差并如实保留 |
| [03-small-sample-architecture-report.md](03-small-sample-architecture-report.md) | **专题三：项目架构与小样本评估复核**：保留Conformer与复残差LD/CL系列在同S5录音、Q1–Q5和四档标注密度下的历史结果（修正Q3样本计数，旧`legacy GRNN`原样保留）；`2026-11-10`补充完成同索引 `periodic_blocked GRNN` 四档小样本曲线、等权 `2×2`（`±LD × ±CL@0.20`）因素消融、`ComplexFreqConformerLD` 三组件 LOO 消融及 `is_rbd` 超参分支披露（见[报告第6节](03-small-sample-architecture-report.md#6-2026-11-10-补充消融与同预算-grnn-校准结果)），仍不外推为独立环境泛化 | 75 组历史运行及 4 幅诊断图保留 + `2026-11-10` 冻结门禁 `468d52e2` 下新增 **48 组受控补充运行 / 75 个槽位**（总计 509 槽位经 [`topic03_ablation_summary.py`](../../scripts/remote_workflow/topic03_ablation_summary.py) 校验通过） |
| [04-audio-small-sample-methods-report.md](04-audio-small-sample-methods-report.md) | **专题四：小样本音频识别机制化用与声源被动测距实验报告**：在 100% 复用 `Q1–Q5` 既有 HDF5 特征与同预算监督边界下，化用四类小样本音频机制（`audio_FilterMixNet`、`audio_BCSubSpecNet`、`audio_SpecMAENet`、`audio_ProtoKernelNet`）；`audio_ProtoKernelNet`（`73.7k` 参数）在 `SCM Q1–Q4` 的 `50%`（`93.21 m`）、`25%`（`92.25 m`）、`12.5%`（`98.63 m`，斜率 `+1.00 m/halving`）全面位列第一，并通过 120 组 LOO 消融与 30 组 `batch_size=16 vs 64` 对照拆解了 `RnCLoss` 的稀疏流形锚定机理及 `complex_FreqConformer_LD` 的步数饥饿占比（`77.7%`） | 冻结源码摘要 `d330b71796f5` 下新增 **210 组 PASS 远端运行 / 450 个模型槽位**（含主矩阵 60 组、LOO 消融 120 组、`bs=16` 敏感性 30 组，联合 509 个锚点槽位共计 **959 槽位** 经 [`topic04_audio_summary.py`](../../scripts/remote_workflow/topic04_audio_summary.py) 审计通过 + 4 幅 300 DPI 诊断图） |
| [05-waveguide-prototype-fusion-report.md](05-waveguide-prototype-fusion-report.md) | **专题五：波导条纹表征与全局记忆原型核融合实验报告**：补齐诊断桥 `Bridge A`（`audio_ProtoKernelNet` `proto_bc_backbone=false`，`120.8k` 参数）完整四档与 `bs=16` 曲线（确立 `Bridge A` 在 `50%/25%/12.5%` 全域领先，`SCM Q1–Q4` `bs=64` 四档 `89.81 / 90.58 / 92.46 / 91.72 m`、斜率 `+0.76 m/halving`，`bs=16 @ 25%` `90.38 m` 创全场最佳）；提出与 `ComplexFreqConformerLD` 1:1 等参数（`174,614` / `174,374`）且双路由对称的 `complex_ConformerProtoNet`，实现近似零退化斜率（`+0.03 m/halving`）并在窄带跨 CPA 反向 `Q2` 四档密度全面夺冠（`100.10 / 103.69 / 106.69 / 110.05 m`），同时如实披露全局 `H1` 未达标并通过 120 槽四组件 LOO 消融与 60 槽 `2×2` `Memory-RnC × BatchSize` 正交析因（交互项 $I = +6.52\text{ m}$）证伪“批内对比饥饿假说”、定位步内增广原型污染机理与 `ComplexBatchNorm2d` 小批方差噪声，验证相干门控 `ContrastCal` 的跨象限正向净收益 | 冻结源码摘要 `c41792520579`（Quick `9b95ac30` / Smoke `65731021`）下由 228 份冻结 TOML 驱动新增 **285 组 PASS 远端运行 / 285 个模型槽位**（联合专题三 509 槽与专题四 450 槽共计 **1,244 槽位** 经 [`topic05_waveguide_proto_summary.py`](../../scripts/remote_workflow/topic05_waveguide_proto_summary.py) 强校验通过 + 4 幅 300 DPI 诊断图） |
| [06-bridge-proto-sota-report.md](06-bridge-proto-sota-report.md) | **专题六：以 Bridge A 为基座的全密度与全象限 SOTA 波导桥接原型核实验报告**：提出严格以 `Bridge A` 为退化特例（`(F,F,F,F)` `120,834` / `120,594` 参数完全等价）且参数低于 `ComplexFreqConformerLD`（`Full` `168,084` / `167,844` 参数，`-3.75%`）的双路由对称架构 `complex_BridgeProtoNet`；`BProto_Full_bs16` 在 `SCM Q1–Q4` 的 `100%`（`80.17 ± 0.66 m`）、`50%`（`80.55 ± 1.82 m`）、`25%`（`86.72 ± 2.52 m`）及全五象限 `Q1–Q5` 的 `100%`（`83.22 ± 1.12 m`）、`50%`（`83.50 ± 2.19 m`）、`25%`（`89.96 ± 2.10 m`）创全场历史最高精度（`12.5%` 下 `92.05 ± 2.88 m` 位居主曲线 #2，与 `Bridge A` `91.72 ± 8.78 m` 仅差 `0.34 m` 且跨种子 SD 缩小 `3×`，而消融变体 `BProto_wo_radial_clean` 达 `90.44 ± 5.76 m`），在宽带 `Q4` 四档全满贯夺冠（`53.10 / 59.99 / 68.62 / 73.51 m`）并彻底消除专题五 `Q3` 回退（`100%/50%/25%` 单科 #1：`70.17 / 67.68 / 72.64 m`）；通过 120 槽四组件 LOO 消融与 30 槽 `BatchRenorm × BatchSize` `2×2` 正交析因量化 `StriationProduct`（`+10.27 m`）、`HybridLDReadout`（`+5.56 m`）与 `BatchRenorm`（`12.5%` 小批全五象限一致增益 `-2.93 / -2.78 m`，交互项 $I = -0.72 / -0.96\text{ m}$）的因果贡献，并如实披露 `RadialClean` 在 `12.5%` 宽带反向 `Q4` 的过约束效应（`-9.36 m`）与 `Q1/Q2/Q5` 单科边界 | 冻结源码摘要 `f36d84402612`（Quick `bb29928f` / Smoke `3f7af96d`）下由 216 份冻结 TOML 驱动新增 **270 组 PASS 远端运行 / 270 个模型槽位**（联合专题三 509 槽、专题四 450 槽与专题五 285 槽共计 **1,514 槽位** 经 [`topic06_bridge_sota_summary.py`](../../scripts/remote_workflow/topic06_bridge_sota_summary.py) 强校验通过 + 4 幅 300 DPI 诊断图） |
| [07-full-matrix-bridge-proto-report.md](07-full-matrix-bridge-proto-report.md) | **专题七：`haiqin` 数据集重整归位与第一组 `4×2×4×2` 全矩阵（192 槽位）`complex_BridgeProtoNet` 实证报告**：收紧 [`CORE_GENERATION_SOURCE_PATHS`](../../scripts/data_processing/generation_config.py#L16-L25)（最终收敛为 `generate.py` 的 `8` 源码 AST 闭包，剥离 `validator_sources` 与下游合约模块）并完成 `datasets/{paper_studies,archive/SCM}/` 迁移兼容修复；归位 `haiqin` 第一/二/三组数据并完成 `50/50` 目录 `8` 文件重键（`3,864 -> 3,870` 条运行软链接 `0` 断链、`4,120` 个 `.pt` 检查点完好留存）；以 `RBD 9s` 相干长窗 Hann FFT（$\Delta f=1/9\text{ Hz}$）对齐 `SCM 9s` 17 快拍窗补齐缺失 `11` 份核心数据集与 **`132` 槽位**（严禁 `--no-cache`：`11` 次首生成 + `121` 次缓存复用），联合专题 06 `PartA2` `60` 槽位形成平衡 `192` 槽位（`4×2×4×2×3`）矩阵并解耦五因子方差贡献（$R^2=88.13\%$：`method 23.79%`、`window*method 15.02%`、`stride 14.72%`、`bandwidth*stride 6.64%`、`bandwidth*window*method 6.57%`；`Bias²/RMSE²` 由 `bandwidth` 占 `74.79%` 从 `57.70%` 降至 `10.68%`），证实 **`SCM × f64 × s9` 非相干多快拍宽带协同（`68.14 m`）唯一制胜**、而 `RBD 9s` 长窗相干 FFT 在 `f22`/`f64` 全线恶化（`+18.41 / +35.20 m`），同时显式披露 `f64_s9` 频格差异与 `val_gap_s=9.0` 样本量/`rho_sup` 耦合 | `132` 槽位运行期锁定源码摘要 `b9b55c465b65`（Quick `1647efab` / Smoke `849a0974`），由 108 份冻结 TOML 驱动 **132 组 PASS 远端运行 / 132 槽位**（联合专题 06 `PartA2` `60` 槽位共计 **192 槽位** 经 [`topic07_full_matrix_summary.py`](../../scripts/remote_workflow/topic07_full_matrix_summary.py) `--strict-source-sha --strict-cache-audit` 审计通过 + [`topic07_full_matrix_plots.py`](../../scripts/remote_workflow/topic07_full_matrix_plots.py) 4 幅 300 DPI 诊断图；复审修复后通过 `Quick 0b694191` / `Smoke ba19339f` 缓存命中验证） |

关联文档：

- **项目整体进展与科学解释边界**：[../project-progress.md](../project-progress.md)
- **远端数据集路径结构、三分组清单与 `8` 文件缓存键**：[../guides/data_processing/remote-dataset-layout.md](../guides/data_processing/remote-dataset-layout.md)
- **专题 08 补充实验与投稿强化任务书（已完成基于专题 07 底座重设与手稿同步审计，待执行）**：[../topic08-task-spec.md](../topic08-task-spec.md)
- **SWellEx-96 参考文献汇编（35 篇）**：[../papers_reference/README.md](../papers_reference/README.md)（同步汇总表见 [../papers_reference/papers.xlsx](../papers_reference/papers.xlsx)）
- **完整论文方法补齐与关键材料**：[02-academic-baselines-comparison-report.md#63-完整方法材料s59时间通道审计与仿真迁移门禁](02-academic-baselines-comparison-report.md#63-完整方法材料s59时间通道审计与仿真迁移门禁)
- **模块实现指南**：[HDF5 数据集与划分](../guides/data_processing/hdf5-datasets-and-splits.md)、[神经网络扩展规范](../guides/network_training/extension-guide.md)、[远端 `haiqin` 执行与验证](../guides/remote_workflow/run-and-validate.md)

---

## 二、图表与数据溯源

### 2.1 诊断图件清单

实验报告配套的高分辨率统计诊断图位于 `figures/` 目录（`300 DPI`）：

- **专题一：多快拍 `SCM` 四阶段实验图件（[01-scm-multisnapshot-report.md](01-scm-multisnapshot-report.md)）**：
  1. [stage1-prep-orth-ablation.png](figures/stage1-prep-orth-ablation.png)：Stage 1 信号预处理（`hann + per_window` vs `boxcar + full_record`）与输入归一化（`normalize_input`）正交消融及验证集泄漏审计。
  2. [narrowband-vs-broadband-teff.png](figures/narrowband-vs-broadband-teff.png)：窄带导频 `deep+shallow` 与宽带 `mel-64` 的多快拍有效时长 $T_{\text{eff}}$ 曲线及近/中/远场径向运动学三区分岔机理。
  3. [range-trajectories-comparison.png](figures/range-trajectories-comparison.png)：单快拍与多快拍配置在 `before -> after` 及 `after -> before` 跨 CPA 测试航迹上的预测距离轨迹对比。
  4. [stage4-bidirectional-and-stride.png](figures/stage4-bidirectional-and-stride.png)：`W4` 滑窗帧移冗余消融及跨 CPA 正反向有符号偏差镜像翻转对比。
- **专题二：审计前历史方法图件**（保留旧实现身份；修复后图件与run映射见[02报告第5节](02-academic-baselines-comparison-report.md#54-图件身份与视觉验收)）：
  5. [academic-baselines-q1-q4-overview.png](figures/academic-baselines-q1-q4-overview.png)：11 种架构在 `Q1–Q4` 四大 `SCM` 评测象限下的测试 MAE / RMSE 均值 ± 标准差与跨 CPA 有符号偏差全景对比。
  6. [academic-baselines-range-zones.png](figures/academic-baselines-range-zones.png)：`Q1–Q4` 径向运动学三区（Near / Mid / Far）分层 RMSE 与有符号偏差热力分解（按四象限综合排名排序）。
  7. [academic-baselines-trajectories.png](figures/academic-baselines-trajectories.png)：历史实现的 `Q1–Q4` 跨CPA预测距离轨迹。偏差和边界预测本身不能唯一识别平底失配、拖船声源或标签机制。
  8. [academic-baselines-ecdf-and-rbd.png](figures/academic-baselines-ecdf-and-rbd.png)：宽带 `Q3` / `Q4` 绝对误差经验累积分布曲线（ECDF）、`Q5`（`RBD` vs `SCM`）跨通道对比与参数效率帕累托图。
- **专题三：Phase R2+ 物理频空融合与小样本泛化图件（[03-small-sample-architecture-report.md](03-small-sample-architecture-report.md)）**：
  9. [small-sample-ablation-q1-q5.png](figures/small-sample-ablation-q1-q5.png)：`Q1–Q5` 全五象限（`100%` 标注窗，3随机种子）的项目架构及综合均值对比；多结构与CL权重差异限制单组件归因。
  10. [small-sample-degradation-q1-q5.png](figures/small-sample-degradation-q1-q5.png)：`Q1–Q5` 全五象限在 `100% -> 50% -> 25% -> 12.5%`（`stride = 1, 2, 4, 8`）四档标注密度下的小样本退化曲线对比。
  11. [small-sample-trajectories-q4-q5.png](figures/small-sample-trajectories-q4-q5.png)：`Q4`（宽带反向）、`Q5`（`RBD` 波束域正向）与 `Q2`（`25%` 稀疏窄带反向）跨 CPA 预测轨迹及 `Near / Mid / Far` 三区误差分解。
  12. [small-sample-conformer-diagnostics.png](figures/small-sample-conformer-diagnostics.png)：跨 CPA 模态滤波器组通道对比度衰减与恢复、滞后相干自适应混合读出及参数效率帕累托前沿诊断。
- **专题四：小样本音频识别机制化用与声源被动测距图件（[04-audio-small-sample-methods-report.md](04-audio-small-sample-methods-report.md)）**：
  13. [topic04-degradation-q1-q5.png](figures/topic04-degradation-q1-q5.png)：`Q1–Q5` 全五象限及 `SCM Q1–Q4` 四象限均值在 `100% -> 50% -> 25% -> 12.5%` 四档标注密度下的小样本退化曲线对比。
  14. [topic04-proto-ablation-and-batch.png](figures/topic04-proto-ablation-and-batch.png)：`audio_ProtoKernelNet` 四组件 Leave-One-Out 正交消融（`100%` vs `12.5%`）与 `batch_size = 16 vs 64` 步数饥饿敏感性拆解。
  15. [topic04-range-zones-and-pareto.png](figures/topic04-range-zones-and-pareto.png)：`12.5%` 稀疏预算下径向运动学三区（Near / Mid / Far）误差分解与 `100%` vs `12.5%` 双预算精度帕累托前沿及参数规模联合对比。
  16. [topic04-trajectories-q2-q4-q5.png](figures/topic04-trajectories-q2-q4-q5.png)：`12.5%`（`stride = 8`）极小样本下 `Q2`（窄带反向）、`Q4`（宽带反向，`61` 窗）与 `Q5`（`RBD` 波束域正向）跨 CPA 预测距离轨迹与 `15 s` 滑窗残差对比。
- **专题五：波导条纹表征与全局记忆原型核融合图件（[05-waveguide-prototype-fusion-report.md](05-waveguide-prototype-fusion-report.md)）**：
  17. [topic05-all-regime-degradation-q1-q5.png](figures/topic05-all-regime-degradation-q1-q5.png)：`Q1–Q5` 全五象限四档密度退化曲线（含 `bs=16` 恢复标记）及对数步长减半退化斜率横向对比（`complex_ConformerProtoNet` vs `Bridge A` vs `audio_ProtoKernelNet` vs `complex_FreqConformer_LD`）。
  18. [topic05-cproto-loo-and-memory-rnc.png](figures/topic05-cproto-loo-and-memory-rnc.png)：`complex_ConformerProtoNet` 四组件 Leave-One-Out 因果剥离与 `12.5%` 极小样本下 `2×2`（`Global Memory-RnC vs In-Batch RnC` × `bs=64 vs bs=16`）正交交互效应 $I$ 剖析。
  19. [topic05-boundary-bias-and-pareto.png](figures/topic05-boundary-bias-and-pareto.png)：`100%` vs `12.5%` 参数容量–精度帕累托前沿、距离三区（Near / Mid / Far）有符号凸包向内收缩偏置及 `Q1/Q5` 正交误差分解（$\text{RMSE}^2 = \text{Debiased\_RMSE}^2 + \text{Bias}^2$）。
  20. [topic05-trajectories-q2-q4-q5.png](figures/topic05-trajectories-q2-q4-q5.png)：`12.5%`（`stride = 8`）极低密度下 `Q2`（窄带反向）、`Q4`（宽带反向）与 `Q5`（`RBD` 波束域正向）三种子平均预测轨迹与 `15 s` 滑窗残差对比。
- **专题六：以 Bridge A 为基座的全密度与全象限 SOTA 波导桥接原型核图件（[06-bridge-proto-sota-report.md](06-bridge-proto-sota-report.md)）**：
  21. [topic06-sota-degradation-and-radar-q1-q5.png](figures/topic06-sota-degradation-and-radar-q1-q5.png)：`Q1–Q5` 五大单科评测象限及 `SCM Q1–Q4` / `All Q1–Q5` 跨象限综合均值的 `2×3` 四档密度退化曲线与 `bs=16 vs bs=64` 对比。
  22. [topic06-bproto-loo-and-renorm-factorial.png](figures/topic06-bproto-loo-and-renorm-factorial.png)：`complex_BridgeProtoNet` 四组件 Leave-One-Out 因果剥离（`100%` vs `12.5%`）与 `12.5%` 下 `BatchRenorm × BatchSize` `2×2` 正交析因交互轨迹及全五象限 `Renorm@16` 改善对比。
  23. [topic06-bias-variance-and-pareto.png](figures/topic06-bias-variance-and-pareto.png)：`100%` vs `12.5%` 双预算精度帕累托前沿、`Q1–Q5` 正交误差分解（$\text{RMSE}^2 = \text{Debiased\_RMSE}^2 + \text{Bias}^2$）与远场边界区（`Far >= 1.65 km`）测试 MAE 对比。
  24. [topic06-trajectories-all-quadrants.png](figures/topic06-trajectories-all-quadrants.png)：全五象限 `Q1–Q5` 在 `100%` 全量与 `12.5%` 极小样本下的三种子平均预测距离轨迹对比。
- **专题七：第一组 `4×2×4×2` 全矩阵（192 槽位）`complex_BridgeProtoNet` 补测图件（[07-full-matrix-bridge-proto-report.md](07-full-matrix-bridge-proto-report.md)）**：
  25. [topic07-full-matrix-degradation.png](figures/topic07-full-matrix-degradation.png)：`bandwidth (f22, f64) × window (s1, s9) × direction (before, after) × method (SCM, RBD) × density (100%–12.5%)` 全 16 数据集（64 条件 × 3 种子 ± 1 SD）退化曲线总览。
  26. [topic07-five-way-variance-decomposition.png](figures/topic07-five-way-variance-decomposition.png)：平衡五因子固定效应 ANOVA（`df_total=191`）在 MAE 上的主效应/交互项方差占比与偏 $\eta_p^2$，以及跨 MAE/RMSE/Debiased_RMSE/`|Bias|`/`Bias²/RMSE²` 五项正交指标的方差解释热力图。
  27. [topic07-window-vs-bandwidth-interaction.png](figures/topic07-window-vs-bandwidth-interaction.png)：`SCM 17×1s` 非相干快拍平均 vs `RBD 9s` 相干长窗 FFT 的 `Bandwidth × Window` 二阶交互曲线（`Error bars: ±1 SD across n=8 cell means`）、8 层 `RBD - SCM` 配对 `95% CI`、方向非对称性及稀疏抽稀斜率拆解（由 [`topic07_full_matrix_plots.py`](../../scripts/remote_workflow/topic07_full_matrix_plots.py) 生成）。
  28. [topic07-boundary-bias-and-zones.png](figures/topic07-boundary-bias-and-zones.png)：全 16 数据集单元的精确槽位平方均值能量分解（$\text{mean}(\text{RMSE}^2) = \text{mean}(\text{Debiased\_RMSE}^2) + \text{mean}(\text{Bias}^2)$，`RMS` / `Bias2` 标签严格对齐）与近/中/远距离三区（`< 1.15` / `[1.15, 1.65)` / `>= 1.65 km`）测试 MAE 热力图。

### 2.2 配置与交付结果溯源

- **独立实验预设**：
  - [`scripts/remote_workflow/presets/scm_multisnapshot/`](../../scripts/remote_workflow/presets/scm_multisnapshot/)：多快拍 `SCM` 四阶段实验配置（共 92 份 `.toml`）。
  - [`scripts/remote_workflow/presets/complex_freq_resnet/`](../../scripts/remote_workflow/presets/complex_freq_resnet/)：`complex_FreqResNet` 基准评测配置（共 13 份 `.toml`）。
  - [`scripts/remote_workflow/presets/academic_baselines/protocols/`](../../scripts/remote_workflow/presets/academic_baselines/protocols/)：`P0–P4` 与模型正交解耦的 13 份纯数据协议预设（`Q1–Q4 × 3 seeds + Q5 seed 2026`）。
  - [`scripts/remote_workflow/presets/small_sample_generalization/protocols/`](../../scripts/remote_workflow/presets/small_sample_generalization/protocols/)：**36 份**小样本抽稀纯协议 `.toml`（`Q1–Q4 × 3 步长 × 3 种子`，覆盖 `50% / 25% / 12.5%` 抽稀步长 `stride = 2, 4, 8`，`Q5` 通过 `--method RBD` 复用 `Q1`）。
  - [`scripts/remote_workflow/presets/small_sample_generalization/review_20261110/`](../../scripts/remote_workflow/presets/small_sample_generalization/review_20261110/)：**48 份**专题 03 补充组件消融与同索引 `periodic_blocked GRNN` 小样本校准预设及[说明文档](../../scripts/remote_workflow/presets/small_sample_generalization/review_20261110/README.md)。
  - [`scripts/remote_workflow/presets/small_sample_generalization/topic04_audio_fewshot/`](../../scripts/remote_workflow/presets/small_sample_generalization/topic04_audio_fewshot/)：**168 份**专题 04 音频小样本主矩阵、四组件 LOO 消融与 `batch_size = 16` 步数敏感性预设及[说明文档](../../scripts/remote_workflow/presets/small_sample_generalization/topic04_audio_fewshot/README.md)。
  - [`scripts/remote_workflow/presets/small_sample_generalization/topic05_waveguide_proto/`](../../scripts/remote_workflow/presets/small_sample_generalization/topic05_waveguide_proto/)：**228 份**专题 05 `Bridge A` 全四档闭环、`complex_ConformerProtoNet` 主矩阵、四组件 LOO 消融与 `2×2` `Memory-RnC × BatchSize` 析因预设及[说明文档](../../scripts/remote_workflow/presets/small_sample_generalization/topic05_waveguide_proto/README.md)。
  - [`scripts/remote_workflow/presets/small_sample_generalization/topic06_bridge_sota/`](../../scripts/remote_workflow/presets/small_sample_generalization/topic06_bridge_sota/)：**216 份**专题 06 `complex_BridgeProtoNet` 全四档主矩阵（`bs=64` 与 `bs=16`）、四组件 LOO 消融与 `BatchRenorm × BatchSize` `2×2` 析因预设及[说明文档](../../scripts/remote_workflow/presets/small_sample_generalization/topic06_bridge_sota/README.md)。
  - [`scripts/remote_workflow/presets/small_sample_generalization/topic07_full_matrix/`](../../scripts/remote_workflow/presets/small_sample_generalization/topic07_full_matrix/)：**108 份**专题 07 `4×2×4×2` 全矩阵补测预设（9 个叶目录覆盖 11 个缺失核心数据集、`bs=16`、`RBD 9s` 长窗 FFT 与 `SCM 9s` 17 快拍对齐，驱动 132 槽位）及[说明文档](../../scripts/remote_workflow/presets/small_sample_generalization/topic07_full_matrix/README.md)。
- **本地交付目录**：指标表、预测 CSV 与日志保存在 `output/data/<run_id>/`，远端自动生成的标准评估图保存在 `output/figure/<run_id>/`（按仓库 Git 规则不纳入版本控制，完整 `<run_id>` 对照表见各专题报告附录）。
