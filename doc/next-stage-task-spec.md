# Phase R2+历史研发计划与执行结果对照

2026-11-10复核（保留2026-11-09历史复核脉络）：本文对应专题03已经执行的项目架构与训练子集抽稀计划，现用于历史追溯与补充验证闭环对照，**不是当前运行指令或已确立的跨海况SOTA结论**。原任务书的完整设计、门槛、命令、分工与待选方案已从2026-11-09审计开始时的Git HEAD逐字节保存在[归档完整计划](../archive/source/topic02-pre-audit/doc/next-stage-task-spec.md)；其“必须取得优势”“正交消融”“物理原因”等原措辞属于当时目标或假说，不能直接当作原始运行的验收结果。

实际历史指标、run_id、配置与抽稀计数以[专题03复核报告](report/03-small-sample-architecture-report.md)为准；针对原运行遗留的CL权重混杂、多组件耦合与小样本GRNN预算不齐问题，`2026-11-10`预注册补充批次的结果与台账见[专题03第6节补充消融与同预算GRNN校准结果](report/03-small-sample-architecture-report.md#6-2026-11-10-补充消融与同预算-grnn-校准结果)与[补充消融汇总表](../output/data/topic03-ablation-20261110/summary/summary.md)。原文方法身份与机制边界见[神经方法审计](report/02-academic-baselines-comparison-report.md#22-神经方法原文与共享组件逐项核对)和[经典方法审计](report/02-academic-baselines-comparison-report.md#21-经典学习与物理方法原文逐项核对)；新论文核心路径由[专题02复核报告](report/02-academic-baselines-comparison-report.md)另行记录，不回写为旧计划已经执行的内容。

## 原计划范围与实际交付

原计划不引入多环境仿真预训练，在同一S5海试数据上扩展 `complex_FreqResNet_LD_MTCL` 与 `complex_FreqConformer_LD`，并比较Q1–Q4（SCM）及Q5（RBD）在名义100%/50%/25%/12.5%训练子集上的表现。两种模型与抽稀能力已进入活动代码，75组历史运行原样保留在专题03；`2026-11-10`另由[补充预设集](../scripts/remote_workflow/presets/small_sample_generalization/review_20261110/README.md)在不改动历史结果的前提下完成48组受控补充运行（75个槽位）；本文件不重复派发实验。

神经网络先切训练/验证并隔离，再按stride1/2/4/8抽稀拟合子集，补保时间末端；比例因保端点而近似，验证和测试不参与抽稀。保时间端点不保证任意航迹上保持距离极值，训练标签均值/标准差与LD物理锚点也不保证不变。既有小样本协议实际有[36份TOML](../scripts/remote_workflow/presets/small_sample_generalization/protocols/)（Q1–Q4×3密度×3种子），Q5复用Q1配置选择RBD；文件数、run数与模型槽位数须分开。

历史专题03中的旧GRNN未实现与神经网络相同的训练/验证/gap参考预算（例如Q3神经网络full/50%/25%/12.5%为560/281/141/71窗，旧GRNN三档参考库为401/201/101窗，来自原800窗输入且采用`legacy`随机CV），旧实现未满足原计划“相同采样密度即公平同台”的设想，历史旧表保留不改写。`2026-11-10`已显式启用 `val_split_mode="periodic_blocked"` 完成Q1–Q5四档步长同索引GRNN重跑（实际参考窗数 `640/321/161/81`、`560/281/141/71`、`480/241/121/61` 与神经网络逐档严格一致），补齐了公平同预算对照（见[小样本GRNN核验表](../output/data/topic03-ablation-20261110/summary/grnn_small_sample.md)）。

## 原假说与已执行结果的区别

| 当时目标或假说 | 历史运行观察与2026-11-10补充验证结论 |
|---|---|
| H1：LD与连续距离对比正则能同时改善误差与种子波动，并形成严格2×2消融 | 历史 `mtcl_Net` 的CL权重为`0.25`、`LD+CL`为`0.20`（该正则是项目拉普拉斯型距离核KL，非Zhao原文Siamese margin），历史组合不构成等权正交设计。`2026-11-10`补齐 `mtcl_Net(lambda_cl=0.20)` 等权 `2×2`（`±LD × ±CL@0.20`）因素消融：五象限均MAE为 `103.41 ± 0.63 m`（与历史 `0.25` 的 `103.63 ± 1.02 m` 一致），确认主导降错来自LD（`SCM Q1–Q4` $\Delta_{\text{LD}} = -11.41 \pm 3.30\text{ m}$ MAE / $-24.21 \pm 3.15\text{ m}$ RMSE；五象限 $\Delta_{\text{LD}} = -7.07 \pm 3.23\text{ m}$ MAE），距离核CL主效应微弱（`-0.59 ± 0.99 m` / `-0.58 ± 1.53 m`），且二因素交互项 $I$ 接近零（`SCM Q1–Q4` `-0.47 ± 2.20 m`、五象限 `-0.62 ± 1.75 m` MAE）。详见[第6节](report/03-small-sample-architecture-report.md#6-2026-11-10-补充消融与同预算-grnn-校准结果)。 |
| H2：保频分支在改善Q4的同时不损害其余协议 | 完整 `complex_FreqConformer_LD` 在Q1–Q4平均MAE为`84.2 m`（Q4为`62.4 m`），但Q3为`76.7 m`（弱于 `complex_FreqResNet_LD` 的`70.9 m`），未满足“所有其余任务不退化”。`2026-11-10`完成逐组件 Leave-One-Out 消融（`w/o StriationConformer`、`w/o ContrastCal`、`w/o HybridReadout`）并透明披露 `is_rbd` 超参分支差异（`SCM` 动态 `kl_weight∈[0.08,0.15], lambda_cl=0.20, w_lin≤0.08` vs `RBD` `kl_weight=0.025, lambda_cl=0.08, w_lin≤0.65`）：五象限去组件净退化 $\Delta\text{MAE}$ 依次为 `ContrastCal` `+7.27 ± 1.21 m`、`HybridReadout` `+3.91 ± 3.99 m`（集中消除Q5 RBD负偏置 `+15.24 ± 7.66 m`）、`StriationConformer` `+1.39 ± 1.17 m`（收益集中于宽带 `Q3` `+3.36 ± 8.92 m` 与 `Q4` `+4.27 ± 3.47 m`，窄带 `Q1` 为 `-3.09 ± 5.01 m`）。各工程组件净贡献已量化，但仍不等同波导物理机理的唯一因果识别。 |
| H3：复合约束在极少标签时优于标量模型并保持平缓退化 | 五象限均MAE：`complex_FreqConformer_LD` 在100%/50%为`84.0 / 95.8 m`，25%/12.5%升至`116.8 / 176.9 m`；标量 `complex_FreqResNet` 在后两档为`106.7 / 112.5 m`，未支持“极稀疏下复合模型持续占优”。`2026-11-10`补齐同索引 `periodic_blocked GRNN` 四档小样本重跑后，五象限均MAE为 `119.80 / 122.11 / 122.48 / 121.00 m`（纠正旧随机CV邻窗泄漏与选参失真导致的 `126.97 / 135.31 / 134.01 / 131.07 m` 偏差）；同预算下极稀疏12.5%（`61–81`窗）由标量残差网与无参核回归保持平缓退化，但该样本交叉点仅描述S5本组航迹，不能外推为普适样本阈值。 |
| 通过五任务与三种子确立SOTA、独立环境泛化或物理因果 | 这些结果均属同一S5录音、固定候选集合与配置内的受控比较。不同论文的输入、训练域与协议不一致，三种子仅衡量训练随机初始化波动，不等于三次独立海试；不能据此作跨事件SOTA或未知环境泛化结论。 |

历史基准数值保持专题03原表不变；`2026-11-10`新增消融及同预算GRNN数值均取自远端 `haiqin` 门禁 `468d52e2` 下的509槽位核验汇总（[专题03第6节](report/03-small-sample-architecture-report.md#6-2026-11-10-补充消融与同预算-grnn-校准结果)）。原计划中的阈值是预期验收目标；满足某一平均指标不能覆盖局部象限权衡或原文训练阶段缺失。

## 保留的机制假说与后续边界

“池化抹去全部条纹”“海底斜坡或舰首/舰尾辐射谱导致偏差”“总样本减少8倍使批内正样本密度下降8倍”“复合约束撕裂流形”等仍不能作为已证实的物理或几何解释。尽管 `2026-11-10` LOO消融量化了跨CPA特征对比度校准、混合读出与保频Conformer分支在S5测试集上的经验净贡献，学习特征仍可在池化前编码结构，批内有效邻居亦由批大小、距离分布及采样策略共同决定；物理层面的归因仍需独立声源分离、环境敏感性及训练批/嵌入几何诊断。

现存 `complex_FreqResNet_LD` 仍为项目固定标准化高斯LD混合目标，未执行原LD-TL的动态更新与仿真迁移；旧 `aca_ResConformer` 也没有原生Log-Mel/GCC-PHAT和论文AGC。新增 `NiuFNN`、`ACA_Paper`、`ACA_Author`、`LD_Paper`、`MTCL_Paper` 使用独立注册及新run，当前适配/消融与完整移植身份不能被原任务书的名称覆盖。

截至 `2026-11-10`，统一 `lambda_cl=0.20` 的 `2×2` 因素消融、`complex_FreqConformer_LD` 三组件LOO消融与同索引 `periodic_blocked GRNN` 四档小样本校准已在冻结源码与一致缓存输入签名下闭环完成。尚未完成的后续边界包括：逐运行物理LD支撑越界截断比例统计、跨海试事件（如S59等）或未知海况泛化评估以及可选频谱伸缩增广；多环境仿真预训练与完整论文迁移由专题02独立维护，当前命令契约见[远端运行指南](guides/remote_workflow/run-and-validate.md)。
