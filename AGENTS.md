# AGENTS.md

SwellEx 工作区智能体协作与工程契约指南。

## 范围与执行规范

本项目面向 SwellEx-96 垂直线列阵（VLA）数据进行水下声源被动测距回归。Python 负责从原始海试数据生成 `RBD` 与 `SCM` 复数特征 HDF5；当前唯一活动实验包 `base_pack` 在每路特征下支持 10 种可训练神经网络回归器（历史对照 `complex_CNN`、主干锚点 `complex_FreqResNet`、`complex_FreqResNet_LD`、`complex_FreqResNet_LD_MTCL`、`complex_FreqConformer_LD`、`niu_Classifier`、`aca_ResConformer`、`mtcl_Net`、`ResNet18`、`ResNet50`）、独立核回归 `GRNN` 以及基于简正波物理拷贝场的 `Bartlett_MFP` / `LFDMFP` 评估器（默认单路 13 种、双路共 26 个模型槽位）。显式启用的论文核心模块为 `NiuFNN`（RBD/SCM）与 `ACA_Paper`、`ACA_Author`、`LD_Paper`、`MTCL_Paper`（仅 SCM），专题 04 小样本音频启发模块通过 `TOPIC04_NEURAL_MODELS` 独立显式注册 `audio_FilterMixNet`、`audio_BCSubSpecNet`、`audio_SpecMAENet`、`audio_ProtoKernelNet`（均支持 RBD/SCM 双路，共 8 个槽位），专题 05 波导条纹–原型核融合模块通过 `TOPIC05_NEURAL_MODELS` 独立显式注册 `complex_ConformerProtoNet`（支持 RBD/SCM 双路，共 2 个槽位），专题 06 桥接–条纹–混合分布–重归一化融合模块通过 `TOPIC06_NEURAL_MODELS` 独立显式注册 `complex_BridgeProtoNet`（支持 RBD/SCM 双路，共 2 个槽位）；全部注册共 24 种架构 / 44 个槽位，其中神经模型 38 个（RBD 17、SCM 21）。旧默认预设与 `NEURAL_MODELS` 的 10 架构范围保持；论文核心模块、专题 04 模块、专题 05 模块与专题 06 模块分别通过 `PAPER_NEURAL_MODELS`、`TOPIC04_NEURAL_MODELS`、`TOPIC05_NEURAL_MODELS` 与 `TOPIC06_NEURAL_MODELS` 独立注册。`GRNN` 与 `MFP` 采用无迭代 `build`/`predict` 流程，不涉及训练轮次（epochs）或梯度优化器。`ELM`、`real_CNN`、`joint_feature_pack`、`data_scale_pack`、`MoE_data_scale` 与 `MoE_learn` 已整体归档至 `archive/`（含代码、文档、Notebook 与历史结果，见 [`archive/README.md`](archive/README.md)），不可从 `scripts/` 导入；未经明确要求不得重新引入活动代码。

公共调度入口统一为 `./scripts/run.sh base_pack ...`。单独指定 `PACK` 即启动对应预设实验并实时跟踪进度；本地终端断开不会中断已启动的远端 worker。通过 `--preset`（或互斥的 `--config PATH`）、`--method` 与 `--network` 筛选子集；使用 `--help` 可在不触发远端任务的情况下查看参数。Shell 参数解析规则集中在 `scripts/remote_workflow/pack_cli.py`；顶层 TOML 预设位于 `scripts/remote_workflow/presets/{full,train_before,train_after}.toml`，专题实验配置位于 `presets/{scm_multisnapshot,complex_freq_resnet,academic_baselines,small_sample_generalization}/`。

完整论文方法以 `./scripts/run.sh base_pack paper-study --plan PATH` 运行独立冻结JSON，原生 `ld2022` / `aca2025` / `mtcl2026` 与统一Q的 `nativeq-prepare` / `nativeq-ld-source` / `nativeq-target` 分别保存身份。正式训练必须引用相同可执行源码摘要下的PASS门禁、完整预处理及源阶段产物；不能用工程短跑或旧消融结果替换。纯数据prepare使用同一haiqin冻结环境的独立CPU数据锁，其余训练强制CUDA；留出文件只在全部相关拟合完成后用于最终评价。

独立 `niu2019` study 使用 `MAG/Niu2019` 身份，输入为单水听器连续宽带模值，完整9个一维ResNet50分类器分别训练并按粗分类结果路由。它不进入普通RBD/SCM模型矩阵，不扩展默认 `METHODS` / `ARCHITECTURES`，不能通过普通 `--method MAG` 或 `--network Niu2019` 混入旧实验。MAG HDF5及纯标准库 `niu2019_contract.py` 独立定义频轴、接收深度及归一化；训练只读取HDF5，不导入数值前端。完整仿真、验证环境与仿真测试按环境隔离，全部9网选模后才打开测试分区和实测事件，名义源深度不当作实测深度真值。

代码、配置与文档在本地编辑；数据生成、数值校验、模型训练、推理预测与结果绘图统一在 SSH 远端主机 `haiqin` 上执行。严格使用远端冻结的 `uv` 环境；保持 `scripts/data_processing/matlab_reference/` 静态只读，不运行 MATLAB。环境配置与验证命令范围遵循[远端运行与验证指南](doc/guides/remote_workflow/run-and-validate.md)。在本地项目根目录执行快速烟雾验证：

```bash
./scripts/run.sh base_pack validate --suite smoke
```

本地调度器仅依赖 Python 标准库。验证时自动打包未提交或新增源码快照上传校验，严禁覆盖 `haiqin` 既有代码检出目录或原始海试输入。验证工作流严禁静默回退至 CPU；若仅在沙盒内出现 CUDA 异常，须先在沙盒外复核，不得盲目改动驱动或依赖包。

## 并行子线程加速与协作规范

- **主动并行加速**：在执行多文档编写/润色、跨模块独立代码改动、文献与源码批量核查、多实验结果汇总等可解耦任务时，**应主动调用子线程（`invoke_subagent`）并行分担工作**，以缩短端到端响应耗时并保持主上下文精炼。
- **正交职责与单写者隔离**：向子线程派发写操作任务时，必须按**互不重叠的文件集合或目录边界**划分职责（Single-Writer 原则），严禁主线程与子线程或多个子线程同时修改同一文件。
- **主线程统筹与闭环校验**：主线程负责全局契约设计、顶层导航/配置同步以及子线程完成后的跨文件链接校验、`git diff` 审计与远端验证门禁。

## 架构契约

- 三大代码根目录为 `scripts/data_processing/`、`scripts/network_training/` 与 `scripts/remote_workflow/`，业务模块直接平铺于对应根目录下（`base_pack` 仅作为实验包与运行身份标识）。统一使用规范导入路径 `scripts.data_processing.*`、`scripts.network_training.*` 与 `scripts.remote_workflow.*`，不设兼容别名，并严格维护三层依赖隔离（`data_processing` 严禁导入 PyTorch/matplotlib/训练/调度模块；`network_training` 仅消费 HDF5，严禁导入 `scipy`/`Origindata`/`remote_workflow`）。
- 专题 11 例外按职责集中在 `scripts/remote_workflow/jetson_pack/`，沿用 `base_pack edge-benchmark` 运行身份。脚本与测试遵循[专题目录规范](doc/topic11/README.md)。报告写入 `doc/topic11/reports/`，`doc/topic11/acceptance/` 保留 A–C 历史验收页，封存原件留在对应批次。
- **专题 11 用于科研验证。** 任务书列验收条件，执行主机记录任务码、运行号、起止时间、脚本退出码、业务判定及产物。D–J 按[交接规则](doc/topic11/tasks/README.md#handoff)每卡每修订只在 `receipt.json` 签收，报告写分析。下达任务即同意范围内必要的测试。下达正式采集任务即同意本次采集、同次恢复与取回，不另索本人确认。暂停实验的指令优先。
- 专题 11 固定根目录为 Jetson `/home/nvidia/cpk_edge_bench/SwellEx-topic11/`、haiqin `/mnt/SDD/project/SwellEx_validation/SwellEx-topic11/`。脚本仅在本地开发和管理。查[任务记录和锁](doc/topic11/tasks/README.md#records)确认空闲后，从本地交付并核验代码。两端仅在各自 `project/` 执行专题任务，禁止自定部署路径。Jetson 共用根目录的 `.r2_device.lock`。
- 两端分设输入 `bundle/`、记录 `records/` 和结果 `results/`。仅临测可用 `tmp/<本次测试>/` 下的隔离副本，无论成败均及时清理，断线重连后复查。不得清除原件、失败记录或续传现场。公共 `validate` 保留独立运行目录。
- 断线先查原任务，状态不明即停。I-01 按原 `job_id` 补传，收件中不重复取回。逐段核对两端原件，保留失败原码。仅按 [I-01 有序暂停约定](doc/topic11/tasks/I-01.md#resume) 在原预算内补未测项。累计机时超限不得通过。J-02 仅查表走临测目录，正式修订一次出齐表图。
- `network_training/` 包含 `neural/`（RBD/SCM 共享神经网络运行时）、`grnn/`、`mfp/`（通用 `.env` 简正波拷贝场求解与 Bartlett/LFDMFP 评估器）、`common/`（跨模型族共享路径、HDF5 工具与参数类型）以及纯标准库模型目录 `catalog.py`。HDF5 路径解析与数据集切分统一复用 `common/h5_utils.py`；特征名称 `METHODS` 与坐标轴元数据统一源自 `data_processing/input_contract.py`。
- 神经网络 CLI 入口为 `network_training/neural/main.py {train,predict} --method RBD|SCM`；GRNN 入口为 `network_training/grnn/main.py {build,predict} --method RBD|SCM`；MFP 入口为 `network_training/mfp/main.py {build,predict} --method RBD|SCM --processor bartlett|lfdmfp`。公共 Shell 方法名与输出子目录保持大写（`RBD`、`SCM`）。通过 `MethodBindings`（`neural/bindings.py`）封装训练/预测依赖，普通 RBD 与 SCM 在数据集类与模型配置数据类上区分；论文核心模块按注册的原生输入契约选择数据适配器。
- RBD 特征张量 `/X` 维度为 `[sample,element,frequency,real_imag]`；SCM 维度为 `[sample,pair,frequency,real_imag]`，按列优先顺序存储 `i<=j` 的 1-based 上三角阵元对索引。
- `neural/model.py:MODEL_REGISTRY` 将注册名（`catalog.neural_model_name`：RBD 无前缀，SCM 带 `scm_` 前缀）映射至配置类与模型类；具体架构位于 `neural/models/` 并显式声明类属性 `DATASET_INPUT_NORM: bool`（由 `ast` 静态解析）。RBD 配置使用 `input_elements` 与 `input_freq_bins`，SCM 配置使用 `input_pairs` 与 `input_freq_bins`。模型前向输出归一化 `[batch,1]` 张量（支持可选无状态钩子 `forward_with_aux` / `auxiliary_loss`）。新模块可用 `compute_loss` 定义完整训练目标，此时不得再叠加 SmoothL1；`configure_training` 仅接收实际训练子集标签与索引。LD 跨 epoch 标签状态以及 `audio_ProtoKernelNet` / `complex_ConformerProtoNet` / `complex_BridgeProtoNet` 支持集原型记忆库（仅由训练子集 `ids` 拟合、训练期按样本累积并在 `on_epoch_end` EMA 同步［其中 `complex_BridgeProtoNet` 在启用 `bproto_radial_clean` 时通过 `_preserve_norm_stats()` 累积无增广干净嵌入］、随检查点 `state_dict`/`extra_state` 恢复，验证/测试只读查询；分别支持 `proto_{bc_backbone,filter_mix,rnc_loss,local_residual}`、`cproto_{striation_branch,contrast_calibration,memory_rnc,multiscale_tangent}` 与 `bproto_{radial_clean,striation_product,hybrid_ld_readout,batch_renorm}` 正交消融开关，且 `complex_ConformerProtoNet` 与 `complex_BridgeProtoNet` 在 `__init__` 外保持 100% RBD/SCM 双路对称）必须按样本身份持久化并在续训恢复，验证不得更新；禁止缓存最后一批中间前向张量。`GRNN` 与 `MFP` 保持在可训练神经网络注册表之外。
- 工作流运行清单与数据集缓存清单必须记录 `pack` 身份标识，严禁跨包静默拉取运行结果或复用缓存数据集。神经网络检查点、GRNN 参考库与 MFP 参考库均强制校验 `method`、`model_name`/`artifact_type`、归一化标志与 `input_signature`。清理前包含 ELM 与 `real_CNN` 的 13/15 模型历史运行仅作归档溯源，活动计划校验器直接拒绝。
- 保持 `DatasetBundle` 字段契约不变：`dataset`、`train_dataset`、`val_dataset`、`train_idx`、`val_idx`、`train_labels`、`input_shape`、`split_mode`、`source_paths`、`input_signature`（比对频率轴、阵元深度轴与阵元对索引轴）。当前检查点与参考库均要求 `input_signature` 完全匹配，缺失字段直接报错拒绝。
- 数据生成配置由 `generation_config.py` 严格定义，拒绝未知或非法字段；自适应频点仅在有效训练时间窗上拟合。可选 `dataset.supplemental_features` 请求 `pressure` / `aca` / `aca_author`，不得改变原 `/X`；分别保存同步未归一化复频谱、历史紧凑适配的Log-Mel/GCC-PHAT、完整作者候选的21阵元原生特征。`aca_author` 要求SCM载体、1秒单快拍和不去均值；原生签名随检查点独立校验，不能与`aca`混用。
- LFDMFP 使用 Song2024 式(3)(5)(11)、独立开放GL8全水柱积分与标量成本 argmin；积分参数 `lfd_integration_{max_cell_m,rtol,max_refinements}` 默认为 `2.0 m/1e-5/6`，不得复用辅助深度搜索步长。固定同一模态解，对全部距离/参与频率/频对比较算子差界，连续两次通过才接受v2参考库；该门禁不读取压力/标签，也不证明连续积分真误差或声环境真实性。缺同步声压或旧算法版本参考库直接拒绝。RBD/SCM 在此只是声压载体，不重复计作独立物理方法。GRNN 可显式选择与神经网络相同的 `periodic_blocked` 验证索引，仅以训练索引建最终库；默认 `legacy` 和历史专题03结果不得改写为已采用该策略。
- `NiuFNN` 的类别支持只由训练标签拟合；`ACA_Paper` 的紧凑网络和特征参数是历史适配，`ACA_Author` 为固定作者历史源码的完整候选，两者结果不得互换。LD 从头训练与 MTCL 单域距离消融不等于已完成原论文仿真预训练/迁移。独立仿真库保留真实源坐标、声压、环境/求解来源及预定分区，不伪造录音时间；迁移必须核验并实际加载源检查点，保持物理输出尺度与类别轴，不以来源标志替代权重核验。
- 带时间戳的网络导出产物采用 `MMDD_HHMMSS` 后缀，统一通过 `network_training/common/paths.py:latest_time_suffixed_path` 按修改时间解析最新产物。
- `pyproject.toml` 与 `uv.lock` 必须同步更新。本地交付目录为 `output/data/<run_id>/`（日志、指标表、报告）与 `output/figure/<run_id>/`（图件）；已退役结果存放于未跟踪的 `archive/output/{data,figure}/<category>/`（索引见 [`archive/output/README.md`](archive/output/README.md)）；远端中间产物位于对应运行目录的 `outputs/` 下。

## Git 规范与必读文档

Git 白名单跟踪 `README.md`、`AGENTS.md`、`doc/`、`scripts/`、`simulation/`、`notebooks/`、`archive/`（仅代码、文档与索引文件）以及 `uv` 项目配置文件。严禁提交 `Origindata/`、`outputs/`、`output/`、`archive/output/` 大体积结果文件、本地虚拟环境、macOS 临时文件（`._*`、`.DS_Store`）或临时脚本。仅在用户明确要求时执行 `git commit`，提交说明统一使用详实的中文；仅在用户明确要求时执行 `git push`。

修改核心模块前请先阅读：

- [HDF5 数据集与切分策略](doc/guides/data_processing/hdf5-datasets-and-splits.md)：特征生成、时间窗、频点选择与 HDF5 存储契约。
- [Python 扩展指南](doc/guides/network_training/extension-guide.md)：数据加载器、模型注册与无状态接口约束。
- [远程工作流指南](doc/README.md#远程工作流)：远端派发、状态监控与交付校验契约。
- [项目进展](doc/project-progress.md)：已验证结论、实验基线与科学解释边界。
- [实验包说明](doc/README.md#实验包)：`base_pack` 模型矩阵与调度命令。
- [归档索引](archive/README.md)：已退役内容清单与还原步骤。

维护文档时保持语言统一规范；陈述代码行为或科学验证结论前，必须先核对当前源码与实测报告。
