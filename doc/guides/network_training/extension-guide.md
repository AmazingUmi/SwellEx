# Python 扩展指南

修改数据加载器或模型架构前，请先阅读 [文档索引](../../README.md#实验包) 与 [HDF5 数据集契约](../data_processing/hdf5-datasets-and-splits.md)。

## 目录结构与层隔离边界

代码按职责划分为 `scripts/` 下的三个顶层包（由 [`test_layer_isolation.py`](../../../scripts/remote_workflow/tests/test_layer_isolation.py) 静态强制校验）：

| 路径 | 职责与层隔离边界 |
|---|---|
| `scripts/run.sh`, `scripts/remote_workflow/{run.py,pack_cli.py,packs.py,run_identity.py}` | 仅依赖 Python 标准库的统一启动器、命令行参数契约（`--preset`/`--method`/`--network`）、实验包注册表与运行 ID 生成 |
| `scripts/data_processing/` | 纯 CPU 原始数据读取、声学特征计算、数据集划分、HDF5 写入与数值验证（`generate.py`、`validate.py`、定义 `METHODS`/轴标识的 `input_contract.py`）；严禁导入 PyTorch、matplotlib、`network_training` 或 `remote_workflow` |
| `scripts/network_training/{common,neural,grnn,mfp}/`, `catalog.py` | 纯 HDF5 加载器、统一神经网络运行时（`neural/`：CLI、数据切分、默认10种及显式启用5种神经架构注册表、训练与预测）、独立 `grnn/`、基于物理简正波的匹配场 `mfp/`（`Bartlett_MFP` 与 `LFDMFP`）、跨族共享工具（`common/`）及仅依赖标准库的三族模型目录（`catalog.py`：`neural` / `grnn` / `mfp`，默认双路 26 个槽位，全部注册 18 架构 / 32 个槽位）；严禁导入 `scipy`、`Origindata`、`generation_core` 或 `remote_workflow` |
| `scripts/remote_workflow/` | SSH 快照同步与远端派发（`remote.py`）、远端执行器（`worker.py`）、三族模型执行计划（`model_plan.py`）、统一预测 CSV/指标契约（`metrics_contract.py`）、TOML 预设（`presets/`）、运行时验证（`validation/`）与报告绘图（`visualization/`） |

当前仅 `base_pack` 处于激活状态；默认 13 种架构 / 26 个槽位，另有 6 个显式启用槽位；已退役实验包与模型作为不可导入的历史参考快照保存在 [`archive/`](../../../archive/README.md) 下。

## 命名规范与共享逻辑

模块统一使用 `snake_case` 命名，并采用规范的 `scripts.data_processing.*`、`scripts.network_training.*` 与 `scripts.remote_workflow.*` 绝对导入（不设兼容性别名）。跨模型复用 `network_training/common/{h5_utils.py,paths.py,cli_args.py}`（含保端点下采样 `subsample_endpoint_preserving_indices`）、`data_processing/input_contract.py` 以及 `neural/bindings.py:MethodBindings` 提供的共享训练/预测依赖；普通 `RBD` 与 `SCM` 在数据集类（`neural/data.py`）和模型配置数据类（`neural/models/configs.py`）上区分；论文核心模块另按注册需求选择原生输入适配器。`scripts/remote_workflow/run_identity.py` 统一管理描述性 `run_id`，`scripts/remote_workflow/run_monitor.py` 支持带断线重连的远端日志跟随。保持 `scripts/data_processing/matlab_reference/` 静态只读。

## 新增可训练神经模型

1. 在 `scripts/network_training/neural/models/` 或独立的 `paper_models/` 下实现 `nn.Module`，按物理输入需求声明适用RBD/SCM路线，前向输出归一化距离张量 `[batch, 1]`；在模型类上显式声明布尔类属性 `DATASET_INPUT_NORM: bool`（由 `neural/model.py` 通过 `ast` 在不导入 `torch` 的情况下做静态语法树检查）；并在 `neural/models/configs.py` 或对应模块配置文件中为受支持路线添加配置 dataclass（`RBD` 使用 `input_elements`，`SCM` 使用 `input_pairs`，二者均含 `input_freq_bins`；字段名构成检查点序列化契约）。保持各模型模块相互独立，勿跨兄弟模型文件导入私有辅助函数，可复用的物理坐标前端、回归/分布输出头与对比损失函数（如 `ScmDualStreamStem`、`RbdDualStreamStem`、`GaussianLabelDistributionHead` 与 `mtcl_contrastive_loss`）统一放入 `neural/models/heads.py`。若模型包含辅助训练目标（如 KL 标签分布损失或连续对比学习损失），请实现无状态协议 `forward_with_aux(x) -> (pred_norm, aux)` 与 `auxiliary_loss(aux, y_norm, y_km)`，严禁在实例属性（如 `self._last_*`）上缓存前向中间状态。
2. 在 `neural/model.py`（`_MODEL_SPECS` 惰性模块/类名映射与 `_CONFIG_CLASSES`；`MODEL_REGISTRY` 通过 `_LazyModelRegistry` 按需加载模型模块与 `torchvision`）和 `catalog.py`（`NEURAL_MODELS` 列表，当前含 10 种神经架构；保持 `GRNN` 与 `MFP` 独立于可训练神经模型注册表之外，通过 `FAMILY_BY_ARCHITECTURE` 声明式分派模型族）中注册新模型族；保持默认 `NEURAL_MODELS` 与显式启用 `PAPER_NEURAL_MODELS` 分离，并为仅SCM模型声明适用路线。注册表键名遵循 `catalog.neural_model_name` 规则（`RBD` 无前缀，`SCM` 带 `scm_` 前缀）。
3. 更新 `remote_workflow/validation/quick.py` 中的注册表断言与 `remote_workflow/tests` 中的架构契约测试，并在远端验证检查点读写闭环与 CUDA 前向/反向传播。

## 新增或修改数据加载器

基于 `network_training/common/h5_utils.py`（含 `split_indices`、`blocked_split_indices`、`periodic_blocked_split_indices` 与保端点下采样 `subsample_endpoint_preserving_indices`）与 `data_processing/input_contract.py` 扩展 `neural/data.py`（`random_split_bundle`、`blocked_split_bundle`、`periodic_blocked_split_bundle`、`fixed_split_bundle`），严格保持 `DatasetBundle` 字段契约：

```text
dataset, train_dataset, val_dataset, train_idx, val_idx, train_labels,
input_shape, split_mode, source_paths, input_signature
```

跨文件与检查点校验必须比对完整的物理频率轴、阵元/深度轴与阵元对签名 `input_signature`，而非仅检查张量形状；同时在 `neural/tests/` 中补充异常输入测试。修改完成后，在 `haiqin` 上运行 `./scripts/run.sh base_pack validate --suite quick`（若涉及特征生成、检查点格式或导出契约变更，则运行 `smoke` 套件）完成验证。

## 论文核心模块的运行时扩展

`neural/paper_models/` 保存 ACA/LD/MTCL 核心实现与配置，含独立的完整作者候选 `ACA_Author`；`models/niu_fnn.py` 保存 Niu 单隐层分类器。`NiuFNN` 双路可用，其他四个注册项仅SCM。它们均输出归一化 `[batch,1]`；ACA 输入为原生 `log_mel/gcc_phat` 字典，LD 输入含 `features/sample_id`，MTCL 使用完整Hermitian SCM重建或显式双域字典，不要求所有新模型继续消费同一普通张量。`ACA_Author` 的纯标准库配置位于 `author_configs.py`，全阵元帧轴不能与旧四阵元适配互换。

实现 `compute_loss(aux,y_norm,y_km)` 时，该返回值是完整目标，运行时不再额外添加 SmoothL1 或 `auxiliary_loss`。新训练在切分、隔离和抽稀之后调用 `configure_training(train_labels,y_mean,y_std,train_indices=...)`；类别网格、标签统计与LD样本ID均只能来自真实训练子集。续训恢复模型buffers及状态，禁止再次初始化网格。

LD 是明确允许的有状态训练目标：每个epoch训练预测累计后调用 `on_epoch_end()`，仅更新训练标签分布；验证/推断不得累积或修改。样本ID、标签分布、当轮累计量与阶段在 `state_dict` 中保存，不能用最后一批缓存代替。无状态辅助前向约束仍适用于普通 `forward_with_aux` 中间张量。

原生特征需同时校验 `input_signature` 与 `native_input_signature`；缺少声明的ACA旁路应直接报错。LD/MTCL的迁移阶段必须核验源数据、预训练运行与实际权重摘要；普通单阶段调度只运行从头训练/单域消融，完整多阶段走显式`paper-study --plan`。新增study必须独立定义数据/阶段/交付契约，维持数据、训练和调度三层隔离，不能由训练模块读取原始海试或导入仿真生成器。接口详情与适配数值见[论文核心模块契约](../../../scripts/network_training/neural/paper_models/README.md)及[迁移API](../../../scripts/network_training/neural/transfer/README.md)。

源权重须严格加载、目标新建优化器；LD保留源类别物理轴，MTCL仅优化所选S分支并冻结主干及BN，保留源输出尺度。真实录音fit/heldout文件分离，train/validation及最终留出的原始采样支持互斥。ACA的0/15/30%所有拟合完成后再统一评估；Q工程gate只拟合/验证，完整正式case才打开留出。原生论文派生协议、统一Q与旧消融分别命名和记录，工程PASS不能代替方法对应程度或精度结论。

原方法需要独立分类或多输出流程时，可以另设study身份及HDF5契约，无须强套普通标量回归目录。现有 `MAG/Niu2019` 使用九个完整分类器和预测粗类别路由，保持普通 `METHODS`、模型计数及 `DatasetBundle` 不变；纯标准库 `niu2019_contract.py` 共享元数据，训练器不导入声压DFT前端。数据、模型、训练及公开工作流按独立模块实现，且正式测试必须晚于全部网络的拟合与选模。

LFDMFP数值扩展由 `mfp/quadrature.py`（开放GL8与算子收敛）和 `mfp/lfdmfp.py`（等价成本、artifact证据校验）管理。修改积分不得读取观测/标签决定精度；辅助声源深度网格与积分参数分开。v2参考库必须保留逐距离/频率/频对算子差证据并拒绝旧算法版本，具体门禁与证明边界见[积分精度审计](../../report/02-academic-baselines-comparison-report.md#56-lfdmfp全水柱开放gl8算子与收敛证书)。
