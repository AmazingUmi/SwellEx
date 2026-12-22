# SwellEx-96 水下声源被动测距回归

基于 SwellEx-96 垂直线列阵（VLA）海试录音，提取波束响应（`RBD`）与样本协方差矩阵（`SCM`）复数特征，通过默认的 10 种深度神经网络回归器（`complex_CNN`、`complex_FreqResNet`、`complex_FreqResNet_LD`、`complex_FreqResNet_LD_MTCL`、`complex_FreqConformer_LD`、`niu_Classifier`、`aca_ResConformer`、`mtcl_Net`、`ResNet18`、`ResNet50`）、独立核回归器（`GRNN`）以及简正波匹配场处理器（`Bartlett_MFP`、`LFDMFP`）预测声源水平距离（km）。另提供显式启用的论文核心模块（`PAPER_NEURAL_MODELS`：`NiuFNN` 支持 RBD/SCM，`ACA_Paper`、`ACA_Author`、`LD_Paper`、`MTCL_Paper` 仅支持 SCM）、专题 04 小样本音频启发架构（`TOPIC04_NEURAL_MODELS`：`audio_FilterMixNet`、`audio_BCSubSpecNet`、`audio_SpecMAENet`、`audio_ProtoKernelNet`，均支持 RBD/SCM 双路）、专题 05 波导条纹–原型核融合架构（`TOPIC05_NEURAL_MODELS`：`complex_ConformerProtoNet`，支持 RBD/SCM 双路）与专题 06 桥接–条纹–混合分布–重归一化融合架构（`TOPIC06_NEURAL_MODELS`：`complex_BridgeProtoNet`，支持 RBD/SCM 双路）；默认预设仍为 13 种架构 / 26 个槽位，全部注册为 24 种架构 / 44 个槽位（其中神经模型 38 个：RBD 17、SCM 21）。模型、原生特征和迁移契约见[神经模型指南](doc/guides/network_training/neural-models.md)，实际复现程度、小样本音频化用、波导条纹–原型核融合、桥接–条纹–混合分布–重归一化全密度 SOTA、`4×2×4×2` 五因子全矩阵解耦、JASA 投稿补充实验与 `522` 检查点机理验证，以及领域代表性基线全密度 `bs=16` 对齐与乘积核因子导出、完整领域方法跨密度对齐实证结果见[专题02报告](doc/report/02-academic-baselines-comparison-report.md)、[专题04报告](doc/report/04-audio-small-sample-methods-report.md)、[专题05报告](doc/report/05-waveguide-prototype-fusion-report.md)、[专题06报告](doc/report/06-bridge-proto-sota-report.md)、[专题07报告](doc/report/07-full-matrix-bridge-proto-report.md)、[专题08报告](doc/report/08-jasa-supplemental-mechanisms-report.md)、[专题09报告](doc/report/09-field-baselines-cross-density-report.md)与[专题10报告](doc/report/10-complete-field-methods-sparse-report.md)。

另设 `paper-study` 的 `niu2019` 独立宽带路线：`MAG/Niu2019` 单水听器幅度谱、九个完整一维ResNet50及多环境仿真训练。该路线有独立数据契约与评测事件，不计入上述RBD/SCM矩阵，也不重命名通用二维ResNet18/50的历史结果。

## 快速开始

在**本地项目根目录**执行调度命令；数据生成、模型训练、推理预测与结果绘图均自动派发至远端 GPU 主机 `haiqin` 执行。

| 任务 | 命令示例 |
|---|---|
| 运行 `train_before` 预设下的全部 26 个基准模型 | `./scripts/run.sh base_pack --preset train_before` |
| 按特征通道与模型名称筛选运行子集 | `./scripts/run.sh base_pack --preset train_before --method SCM --network complex_FreqConformer_LD complex_FreqResNet_LD` |
| 查询远端运行状态 / 拉取已完成交付结果 | `./scripts/run.sh base_pack status --run 'RUN_ID'` / `./scripts/run.sh base_pack fetch --run 'RUN_ID'` |
| 查看命令行参数说明（不触发远端任务） | `./scripts/run.sh base_pack --help` |
| 使用自定义或专题研究 TOML 配置文件运行 | `./scripts/run.sh base_pack --config scripts/remote_workflow/presets/train_before.toml` |
| 按冻结 JSON 运行完整论文方法或统一 Q 多阶段实验 | `./scripts/run.sh base_pack paper-study --plan PATH`，见[多阶段指南](doc/guides/remote_workflow/run-and-validate.md#完整论文方法与统一q多阶段运行) |

- **默认配置与参数覆盖**：单独执行 `./scripts/run.sh base_pack` 默认加载 `full` 预设（运行 `RBD` 与 `SCM` 默认 13 种架构、共 26 个模型槽位，含 100 轮神经网络训练、5 折 GRNN 平滑因子交叉验证及 KRAKEN `.env` 简正波网格评估；`validate --suite quick` 检查默认及显式启用模型的注册、输入与训练契约，实际通过状态以远端报告为准）。可通过互斥参数 `--preset {full,train_before,train_after}` 或 `--config PATH` 指定数据集切分、多快拍 `[scm]`、匹配场 `[mfp]`、小样本抽稀步长 `train_subsample_stride` 或训练超参数；详见[远端运行与验证](doc/guides/remote_workflow/run-and-validate.md)及[工作流配置默认值](doc/guides/remote_workflow/workflow-config.md)。
- **生命周期与运行环境**：将 `RUN_ID` 替换为启动时 `Run:` 后输出的完整运行 ID（`status` 与 `fetch` 不接受 `--preset`/`--method`/`--network` 筛选参数）。断开本地终端仅停止进度跟随，远端 worker 会在 `haiqin` 锁定的 Python 3.14 + CUDA `uv` 环境中继续运行（本地派发需具备 `uv`、Python 3.11+、Git、SSH 与 `rsync`）。

## 仓库目录结构

| 路径 | 内容说明 |
|---|---|
| `scripts/data_processing/` | 纯 CPU 特征生成（`Origindata/` → HDF5）、数据集契约校验，以及静态只读的 `matlab_reference/` |
| `scripts/network_training/` | 纯 HDF5 驱动的 PyTorch/GRNN/MFP 训练与评估：`neural/`（RBD/SCM 共享神经网络运行时）、`grnn/`、`mfp/`、`common/` 与模型目录 `catalog.py` |
| `scripts/remote_workflow/` | 统一 CLI 与实验包调度器（`run.py`、`packs.py`、`pack_cli.py`）、`haiqin` SSH 远端工作流（`remote.py`、`worker.py`）、`presets/`（`{full,train_before,train_after}.toml` 及 `scm_multisnapshot/`、`complex_freq_resnet/`、`academic_baselines/protocols/`、`academic_baselines/review_20261109/`、`academic_baselines/topic09_field_baselines/`［60 份专题 09 领域基线全密度 `bs=16` 预注册配置］、`academic_baselines/topic10_complete_sparse/`［135 份专题 10 完整领域方法跨密度对齐预注册配置］、`small_sample_generalization/protocols/` 36 份小样本协议 TOML［`Q1–Q4 × 50% / 25% / 12.5% × 3 seeds`，Q5 复用 Q1 的 RBD 配置］及 `small_sample_generalization/review_20261110/`、`topic04_audio_fewshot/`［168 份］、`topic05_waveguide_proto/`［228 份］、`topic06_bridge_sota/`［216 份］、`topic07_full_matrix/`［108 份］、`topic08_jasa_supplement/`［216 份］等复核、消融、全矩阵与补充实验配置）、专题汇总/绘图器（`topic0{3..9}_*.py`、`topic10_*.py`）、验证套件与评估图渲染器 |
| [`scripts/remote_workflow/jetson_pack/`](scripts/remote_workflow/jetson_pack/) | [专题 11 Jetson 部署](archive/topic11/README.md)的调度、测量、验收、分析、配置与测试，沿用 `base_pack edge-benchmark` 入口 |
| `doc/` | [文档总索引](doc/README.md)：按三层架构组织的模块指南 `doc/guides/{data_processing,network_training,remote_workflow}/`（[HDF5 数据契约](doc/guides/data_processing/hdf5-datasets-and-splits.md)、[远端数据集路径结构](doc/guides/data_processing/remote-dataset-layout.md)、[神经模型架构](doc/guides/network_training/neural-models.md)、[远端工作流](doc/guides/remote_workflow/run-and-validate.md)）、[专题实验报告](doc/report/README.md)（含 [03-small-sample-architecture-report.md](doc/report/03-small-sample-architecture-report.md)、[04-audio-small-sample-methods-report.md](doc/report/04-audio-small-sample-methods-report.md)、[05-waveguide-prototype-fusion-report.md](doc/report/05-waveguide-prototype-fusion-report.md)、[06-bridge-proto-sota-report.md](doc/report/06-bridge-proto-sota-report.md)、[07-full-matrix-bridge-proto-report.md](doc/report/07-full-matrix-bridge-proto-report.md)、[08-jasa-supplemental-mechanisms-report.md](doc/report/08-jasa-supplemental-mechanisms-report.md)、[09-field-baselines-cross-density-report.md](doc/report/09-field-baselines-cross-density-report.md)、[10-complete-field-methods-sparse-report.md](doc/report/10-complete-field-methods-sparse-report.md)）与[参考文献汇编](doc/papers_reference/README.md) |
| `doc/papers_reference/selected_papers/` | 本地收集的论文原文 PDF（不纳入 Git）；文件清单与对应文献见[参考文献汇编](doc/papers_reference/README.md)，克隆仓库后需自行补齐原文 |
| `notebooks/` | 解耦的 Colab/本地交互式 Notebook：[CPU 数据处理](notebooks/01_data_processing_cpu.ipynb)与 [GPU 训练与分析](notebooks/02_network_training_gpu.ipynb) |
| `output/data/<run_id>/`, `output/figure/<run_id>/` | 从远端拉取的本地评估报告、预测 CSV、日志与 PDF 矢量图件（不纳入 Git，本地索引见 `output/data/README.md`） |
| `archive/` | 已退役的实验代码、文档、Notebook 与历史结果（ELM、`real_CNN`、联合特征、数据规模与 MoE 实验包），见[归档索引](archive/README.md) |
| `Origindata/`, `simulation/` | SwellEx-96 原始海试数据（未跟踪）与 KRAKEN 声传播模型环境配置 |

保留的活动实验结论与科学解释边界详见[项目进展](doc/project-progress.md)。

专题02原文一致性审计与修正重跑统一记录于[专题02复核报告](doc/report/02-academic-baselines-comparison-report.md)：含[神经方法审计](doc/report/02-academic-baselines-comparison-report.md#22-神经方法原文与共享组件逐项核对)、[经典方法审计](doc/report/02-academic-baselines-comparison-report.md#21-经典学习与物理方法原文逐项核对)与[预先固定的重跑方案](doc/report/02-academic-baselines-comparison-report.md#51-已实现的输入参数与训练边界)。旧 `niu_Classifier`、`aca_ResConformer`、`mtcl_Net` 与复残差 LD 系列保留为本项目变体。新 LFDMFP 消费同步原始复声压旁路，不从平均 SCM 或 RBD 反推；默认三份预设已请求该旁路，缺旁路的 HDF5、旧Hadamard及压力梯形v1参考库需重新生成。现行v2采用独立开放GL8全水柱积分及不读取观测/标签的算子收敛门禁，见[积分精度审计](doc/report/02-academic-baselines-comparison-report.md#56-lfdmfp全水柱开放gl8算子与收敛证书)。
