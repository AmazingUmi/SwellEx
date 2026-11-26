# 文档导航索引

`guides/` 目录下的技术指南与 `scripts/` 下的三层架构（`data_processing/`、`network_training/`、`remote_workflow/`）严格一一对应。常用启动命令见仓库根目录 [README](../README.md) 与[远端运行与验证指南](guides/remote_workflow/run-and-validate.md)；解耦的 Colab/本地交互式 Notebook 位于 [01_data_processing_cpu.ipynb](../notebooks/01_data_processing_cpu.ipynb) 与 [02_network_training_gpu.ipynb](../notebooks/02_network_training_gpu.ipynb)。

- **已验证实验结果与科学解释边界**：[project-progress.md](project-progress.md)
- **专题实验报告索引**：[report/README.md](report/README.md)（[`01-scm-multisnapshot-report.md`](report/01-scm-multisnapshot-report.md)、[`02-academic-baselines-comparison-report.md`](report/02-academic-baselines-comparison-report.md)、[`03-small-sample-architecture-report.md`](report/03-small-sample-architecture-report.md)、[`04-audio-small-sample-methods-report.md`](report/04-audio-small-sample-methods-report.md)、[`05-waveguide-prototype-fusion-report.md`](report/05-waveguide-prototype-fusion-report.md)、[`06-bridge-proto-sota-report.md`](report/06-bridge-proto-sota-report.md)、[`07-full-matrix-bridge-proto-report.md`](report/07-full-matrix-bridge-proto-report.md)、[`08-jasa-supplemental-mechanisms-report.md`](report/08-jasa-supplemental-mechanisms-report.md)、[`09-field-baselines-cross-density-report.md`](report/09-field-baselines-cross-density-report.md)）
- **专题 07 数据集清理归位、缓存收紧与第一组 `4×2×4×2` 全矩阵（192 槽位）闭环（已完成含复审修复）**：[专题07报告](report/07-full-matrix-bridge-proto-report.md)与[远端数据集路径结构与分组](guides/data_processing/remote-dataset-layout.md)（已将 [`generation_config.py`](../scripts/data_processing/generation_config.py#L16-L25) 与 [`worker.py`](../scripts/remote_workflow/worker.py#L297-L328) 缓存键收紧至 `generate.py` 的 **`8` 个核心生成文件** AST 闭包并彻底剥离 `validator_sources` 与下游合约模块；扩展 [`paper_study_runtime.py`](../scripts/remote_workflow/paper_study_runtime.py)/[`paper_study_niu.py`](../scripts/remote_workflow/paper_study_niu.py)/[`paper_study_q_data.py`](../scripts/remote_workflow/paper_study_q_data.py)/[`paper_study_q_target.py`](../scripts/remote_workflow/paper_study_q_target.py) 兼容 `datasets/{paper_studies,archive/SCM}/`；完成 `haiqin` 第一/二/三组归位与 `50/50` 目录 `8` 文件再重键［`3,864 -> 3,870` 软链接 `0` 断链、留存 `4,120` 个 `.pt` 检查点］；新增 [`topic07_full_matrix/`](../scripts/remote_workflow/presets/small_sample_generalization/topic07_full_matrix/README.md) 108 份冻结 TOML 补测 `132` 槽位［`11` 新数据集首次生成 + `121` 缓存复用］并提交 [`topic07_full_matrix_plots.py`](../scripts/remote_workflow/topic07_full_matrix_plots.py) 重绘 4 图，联合专题 06 既有 `60` 槽位构成全平衡 `192` 槽位五因子析因矩阵，已完成并归档过期任务书）
- **专题 08 JASA 投稿补充实验与内部机理验证（已完成全闭环）**：[专题08报告](report/08-jasa-supplemental-mechanisms-report.md)（在单一源码摘要 `topic08_source_sha256 = 47a63378...` 与双预检门禁［Quick `dcfd36da` / Smoke `1e377915` `PASS`，审阅后增补绘图脚本并通过复审闭环门禁 Quick `c93fa6b4` / Smoke `417293ff` `PASS`］下，通过 [`topic08_jasa_supplement/`](../scripts/remote_workflow/presets/small_sample_generalization/topic08_jasa_supplement/README.md) `216` 份冻结 TOML 以 **`100%` `SKIP` 缓存命中**完成 **`270/270`** 补充槽位［`task81=15`、`task82_core=60`、`task82_ext=90`、`task83_tier2a=30`、`task83_tier2b=75`］，与只读专题 06 `1,514` 槽位合账 **`1,784`** 个槽位并交叉校验只读专题 07 `192` 槽位；由 [`topic08_supplemental_summary.py`](../scripts/remote_workflow/topic08_supplemental_summary.py) 严格执行 `complex_CNN` `100%`-only 守卫［剔除 `Q5` 稀疏格点 3 个单元格 / 9 槽位］，闭合 `25%`/`12.5%` 完整 `2×2` `BatchRenorm × BatchSize` 析因［`Q4@25%` 3/3 种子同向负值交互（超加和协同降错）`I_MAE = -8.47 ± 4.12 m`、`Ren@16 = -6.79 ± 3.31 m`］、`bs=16` 全 4 档基线对齐及对称四组件 LOO 消融，并由 [`topic08_supplemental_plots.py`](../scripts/remote_workflow/topic08_supplemental_plots.py) 渲染 4 幅诊断图；[`diagnose_bridge_proto.py`](../scripts/network_training/neural/diagnose_bridge_proto.py) 完成 **`522`** 个 `complex_BridgeProtoNet` 检查点纯推理探针［`skipped=0`、`max_parity_abs_diff=0.00e+00`、训练—测试源航段重叠 `max_overlapping_source_segments=0`］与同航段/跨航段 `s1 vs s9` 物理对照；汇总产物见 [`output/data/topic08-supplemental-summary/`](../output/data/topic08-supplemental-summary/summary.json)；历代小样本预设目录仍位于 [`scripts/remote_workflow/presets/small_sample_generalization/`](../scripts/remote_workflow/presets/small_sample_generalization/)，其中 `protocols/` 36 份、`review_20261110/` 48 份、`topic04_audio_fewshot/` 168 份、`topic05_waveguide_proto/` 228 份、`topic06_bridge_sota/` 216 份、`topic07_full_matrix/` 108 份、`topic08_jasa_supplement/` 216 份）
- **专题 09 领域代表性基线全密度 `bs=16` 对齐矩阵与乘积核因子导出（已完成全闭环）**：[专题09报告](report/09-field-baselines-cross-density-report.md)（零改动 `CORE_GENERATION_SOURCE_PATHS` 8 文件与模型核心训练代码，在唯一冻结源码摘要 `topic09_source_sha256 = 6d243bb0...` 与双门禁［Wave 0 Quick `93d5267e` / Smoke `db1576a1` `PASS`；Wave 4 绘图微调闭环 Quick `1564e8b3` / Smoke `020d66dd` `PASS`；审计修复后最终收口 Quick `3c8f89c1` / Smoke `f87b9795` `PASS`］下，通过 [`topic09_field_baselines/`](../scripts/remote_workflow/presets/academic_baselines/topic09_field_baselines/README.md) `60` 份冻结 TOML 两阶段完成 **`60` 运行 / `204` 槽位**［Task 9.1 `SCM Q1–Q4 × 4 网 = 48 运行 / 192 槽位`，4 次精简 `["aca"]` 首建 + 44 `SKIP`；Task 9.2 `Q5 RBD × NiuFNN = 12 运行 / 12 槽位`，`12/12 SKIP` 命中 `58e8e1c3...`；专题 07/08 既有 `10/10` 活体 `.h5` SHA256 零变动］；由 [`topic09_field_baselines_summary.py`](../scripts/remote_workflow/topic09_field_baselines_summary.py) 直接复用专题 07 分解函数审计 `PASS` 并输出纯新槽 `slot_metrics.csv`、独立参照 `reference_rows.csv` 与严格 10 列 `main_matrix_completed.csv`，证实 `complex_BridgeProtoNet` 全四档密度 `3/3` 种子全面领先全部 7 类领域代表性基线［`SCM_Q1_Q4`: `80.17–92.05 m` vs `MTCL_Paper 112.62–116.46 m` / `GRNN 117.90–120.02 m` / `NiuFNN 127.32–127.24 m` / `LD_Paper 139.20–144.56 m` / `ACA_Paper 143.75–214.72 m`；`Q5 @ 12.5%` `NiuFNN` 崩塌至 `238.87 m` vs `111.73 m`］；Task 9.4 由 [`diagnose_bridge_proto.py`](../scripts/network_training/neural/diagnose_bridge_proto.py) 导出 `6cee73f3` 5 查询 × 480 支持槽乘积核因子 `.npz`［`parity = 0.0`］并由 [`topic09_field_baselines_plots.py`](../scripts/remote_workflow/topic09_field_baselines_plots.py) 渲染 4 幅 300-DPI 诊断图，汇总产物见 [`output/data/topic09-field-baselines-summary/`](../output/data/topic09-field-baselines-summary/summary.json)）
- **专题 10 完整领域方法跨密度对齐基准与 `CPK-Net` 稀疏性能保持补强方案（已起草，待执行）**：[topic10-task-spec.md](topic10-task-spec.md)（零重生成复用 `datasets/paper_studies/native_q/v1/` 24 份原生 HDF5、既有 `LD_Paper`/`MTCL_Paper` 仿真源权重及 `Q1–Q4` 活体 8 文件缓存；以 `val_gap_s = 2.0` 精确对齐 `Q1/Q2` 630/550 共同安全拟合窗，规划 Wave 1 端点对齐 `48` 次目标域拟合［`36` 完整方法 `12.5%` + `12` `CPK-Net` `Q1/Q2` 端点］与 Wave 2 四档全扩展 `+84` 次拟合［累计 `132` 次］及可选同窗基线/步数匹配敏感性对照）
- **`CPK-Net`（工程注册名 `complex_BridgeProtoNet`）架构理论与白盒机理分析（总纲 `00` + 基座 `01–04` + 四大机制 `05–08` + 联合目标 `09` + 独立溯源表）**：[theorys/README.md](theorys/README.md)（按纯学术数学与物理范式统一重构为 `CPK-Net` / `CPK-Base` 及四大正交机制 `URK`、`CIPK`、`GHLD`、`SC-BRN`，融合专题 06–09 五因子 ANOVA、522 检查点白盒探针与领域基线对齐实证；源码行号与冻结账本映射独立收敛于 [traceability.md](theorys/traceability.md)；配套[架构参考论文索引](papers_reference/architecture_papers/README.md)）
- **参考文献汇编与方法综述**：[papers_reference/README.md](papers_reference/README.md)（配套表格 [papers.xlsx](papers_reference/papers.xlsx)）

## 实验包

当前仓库仅激活 `base_pack` 实验包，涵盖特征生成（`scripts/data_processing/`）、模型加载与训练评估（`scripts/network_training/`）以及 SSH 远端工作流调度与绘图（`scripts/remote_workflow/`），统一通过 `./scripts/run.sh base_pack ...` 调用。工作流运行清单与数据集缓存清单均记录 `pack` 身份标识（`status` 与 `fetch` 拒绝跨包运行或清理前的 13/15 模型旧运行），神经网络检查点、GRNN 参考库与 MFP 参考库均强制校验 `method`、模型标识、归一化标志与 `input_signature` 契约。

| 实验包 | 特征通道 | 默认模型架构 | 默认单通道 / 总槽位数 | 数据处理指南 | 网络训练指南 | 远程工作流指南 |
|---|---|---|---|---|---|---|
| `base_pack` | `RBD`, `SCM` | `complex_CNN`, `complex_FreqResNet`, `ResNet18`, `ResNet50`, `niu_Classifier`, `complex_FreqResNet_LD`, `complex_FreqResNet_LD_MTCL`, `complex_FreqConformer_LD`, `aca_ResConformer`, `mtcl_Net`, `GRNN`, `Bartlett_MFP`, `LFDMFP` | 13 / 26 | [HDF5 与数据切分](guides/data_processing/hdf5-datasets-and-splits.md) | [神经架构](guides/network_training/neural-models.md)、[GRNN 方法](guides/network_training/grnn-method.md) | [运行与验证](guides/remote_workflow/run-and-validate.md)、[默认配置](guides/remote_workflow/workflow-config.md) |

默认 `base_pack` 按特征通道独立训练 10 种神经网络回归器（`RBD` 为阵元波束响应向量，`SCM` 为 `i<=j` 上三角互谱对；默认神经模型共 20 个实例，验证状态以远端报告为准），独立构建 `GRNN` 高斯核回归参考库，并基于 `.env` 简正波剖面评估 `Bartlett_MFP` / `LFDMFP` 模糊度表面。跨模型对比须固定相同的数据集切分、频点选择与随机种子。ELM 特征、`real_CNN`、联合特征、数据规模与 MoE 系列实验（含代码、文档与结果）已全部归档，详见[归档索引](../archive/README.md)。

默认矩阵之外，论文核心模块（`PAPER_NEURAL_MODELS`）中 `NiuFNN` 可用于 RBD/SCM，`ACA_Paper`、`ACA_Author`、`LD_Paper`、`MTCL_Paper` 仅用于 SCM；专题 04 小样本音频启发模块（`TOPIC04_NEURAL_MODELS`：`audio_FilterMixNet`、`audio_BCSubSpecNet`、`audio_SpecMAENet`、`audio_ProtoKernelNet`）、专题 05 波导条纹–原型核融合模块（`TOPIC05_NEURAL_MODELS`：`complex_ConformerProtoNet`）与专题 06 桥接–条纹–混合分布–重归一化融合模块（`TOPIC06_NEURAL_MODELS`：`complex_BridgeProtoNet`）均支持 RBD/SCM 双路。全部注册共 24 种架构 / 44 个槽位（神经模型 RBD 17、SCM 21，共 38 个），通过 `--network` 或专题配置显式选择；不自动扩展旧默认预设。独立 `niu2019` study 使用MAG输入和完整九网分类，不计入该矩阵，不走普通网络筛选。输入、完整损失及阶段边界见[神经模型指南](guides/network_training/neural-models.md)、[论文核心模块契约](../scripts/network_training/neural/paper_models/README.md)、[专题04报告](report/04-audio-small-sample-methods-report.md)、[专题05报告](report/05-waveguide-prototype-fusion-report.md)、[专题06报告](report/06-bridge-proto-sota-report.md)、[专题07报告](report/07-full-matrix-bridge-proto-report.md)、[专题08报告](report/08-jasa-supplemental-mechanisms-report.md)、[专题09报告](report/09-field-baselines-cross-density-report.md)与[`CPK-Net` 架构理论与机理分析](theorys/README.md)。

专题02复核：[神经方法原文审计](report/02-academic-baselines-comparison-report.md#22-神经方法原文与共享组件逐项核对)、[经典方法原文审计](report/02-academic-baselines-comparison-report.md#21-经典学习与物理方法原文逐项核对)、[重跑方案](report/02-academic-baselines-comparison-report.md#51-已实现的输入参数与训练边界)、[LFDMFP积分精度审计](report/02-academic-baselines-comparison-report.md#56-lfdmfp全水柱开放gl8算子与收敛证书)；[复核前快照](../archive/source/topic02-pre-audit/README.md)仅作历史归因，不代表新实现结果。LFDMFP 原始声压输入、ACA 原生音频特征与 `/X` 分别记录，不能声称所有模型已消除输入差异。

完整原方法的后续补齐、作者源码候选、S59/KRAKEN材料与验证门禁见[专题02第6节](report/02-academic-baselines-comparison-report.md#6-完整方法补齐独立运行与结果边界)。紧凑ACA、LD从头训练和MTCL同域消融均保留旧身份，不能代替完整方法。

## 数据处理

| 主题 | 指南文档 |
|---|---|
| 原始海试输入、HDF5 结构、特征数学定义、时间窗、频点选择与训练/测试切分 | [HDF5 数据集与切分策略](guides/data_processing/hdf5-datasets-and-splits.md) |
| 远端 `haiqin` 数据集路径结构、三大分组清单与存储清理边界 | [远端数据集路径结构与分组](guides/data_processing/remote-dataset-layout.md) |
| Bartlett 波束峰值搜索、旁瓣抑制与 `/rbd` 诊断字段 | [RBD 多途波束峰值检测](guides/data_processing/rbd-multipath-detection.md) |

## 网络训练

| 主题 | 指南文档 |
|---|---|
| 三层代码边界、`DatasetBundle` 契约及新增模型/加载器规范 | [Python 扩展指南](guides/network_training/extension-guide.md) |
| 复值/实值神经网络架构、输出头范式与目标距离归一化 | [可训练神经网络架构](guides/network_training/neural-models.md) |
| 神经网络 `train` / `predict` CLI、检查点校验与断点续训 | [神经网络训练与预测 CLI](guides/network_training/neural-cli.md) |
| 双通道特征展平规则、高斯核回归数学原理与平滑因子交叉验证 | [RBD/SCM 特征表征与 GRNN 回归](guides/network_training/grnn-method.md) |
| GRNN `build` / `predict` CLI 与参考库导出产物 | [GRNN 构建与预测 CLI](guides/network_training/grnn-cli.md) |

## 远程工作流

| 主题 | 指南文档 |
|---|---|
| `run.sh` 调度命令、筛选器、运行 ID、`status`/`fetch` 与 `local-grnn` | [在 haiqin 上运行模型与验证](guides/remote_workflow/run-and-validate.md) |
| 工作流 TOML 预设与全量参数说明 | [工作流配置默认值](guides/remote_workflow/workflow-config.md) |
| 源码快照、`haiqin` 路径约定、冻结 `uv`/CUDA 运行时与数据集缓存 | [冻结环境与远端运行目录](guides/remote_workflow/remote-environment.md) |
| 本地 `output/{data,figure}/` 交付布局、PDF 评估图与远端手动重绘 | [结果可视化与手动重绘](guides/remote_workflow/result-visualization.md) |

## 文档维护规范

- 每个技术主题在 `guides/` 对应架构层（`data_processing`、`network_training`、`remote_workflow`）内保持单一权威文档，跨层共享契约通过链接引用而非重复抄录表格。
- 明确区分 `run.sh` 工作流默认参数与底层 Python CLI 直接调用时的默认参数。
- 全仓文档统一采用规范中文表述；具体运行日志与指标保存在 `output/data/` 与 `doc/report/` 中，不混入模块设计指南。
