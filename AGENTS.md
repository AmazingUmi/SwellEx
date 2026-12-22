# SwellEx 工作区指南

本项目基于 SWellEx-96 垂直线列阵（VLA）海试数据研究水下声源被动测距，当前聚焦 CPK-Net 论文实验设计。

## 实验设计与分工

SwellEx 通过[实验设计总表](doc/experiments/README.md)统筹领域方法对比、标签效率、消融实验和平台部署。总表维护研究问题、任务依赖和设计状态，未定方案标为待讨论。每项实验单独编写任务书，明确待检验的主张、对照与控制变量、数据划分、评价指标和验收依据。

- **UAL-Benchmark**　负责领域方法精细复现、数据集划分、标签抽稀与统一评测。
- **SwellEx**　负责 CPK-Net 方法开发、消融实验和 Jetson 部署实测。
- **跨项目交接**　核对实现版本、数据与评测协议、训练权重和逐窗参考预测。原文复现、统一评测和同权重板端预测分别核验。

既有专题属于开发探索阶段，编号仅用于追溯。引用[历史实测报告](doc/report/README.md)时，核对原协议与当前条件，说明结果支持或限制哪些主张。设计进度和工程验证通过均不能代替实测结论。

## 工程上下游

唯一活动实验包为 `base_pack`。修改核心模块前，先读[实验包说明](doc/README.md#实验包)、[项目进展](doc/project-progress.md)、[归档索引](archive/README.md)及下表各层的首份指南。其余链接按任务查阅。

| 环节                          | 上游输入与下游交付                                             | 指南                                                                                                                                                                                                                                     |
| ----------------------------- | -------------------------------------------------------------- | ---------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `scripts/data_processing/`  | 海试数据与生成配置 → RBD/SCM 特征、物理坐标与划分信息（HDF5） | [数据集与切分](doc/guides/data_processing/hdf5-datasets-and-splits.md) · [远端数据布局](doc/guides/data_processing/remote-dataset-layout.md)                                                                                              |
| `scripts/network_training/` | HDF5 → 神经网络检查点或参考库 → 预测结果                     | [Python 扩展](doc/guides/network_training/extension-guide.md) · [神经模型](doc/guides/network_training/neural-models.md) · [续训与匹配场](doc/guides/network_training/neural-cli.md) · [GRNN](doc/guides/network_training/grnn-method.md) |
| `scripts/remote_workflow/`  | 源码快照与实验计划 → 远端派发、验证、绘图与结果回传           | [远程工作流](doc/README.md#远程工作流) · [运行与验证](doc/guides/remote_workflow/run-and-validate.md) · [成果交付](doc/guides/remote_workflow/result-visualization.md)                                                                    |

遵循[文档维护规范](doc/README.md#文档维护规范)。陈述代码行为或科学结论前，核对当前源码与对应实测报告。

## 项目约束

- **依赖隔离**　业务模块按上表分层，使用 `scripts.<层名>.*` 绝对导入，不设兼容别名或 `base_pack` 代码层。数据层禁止导入 PyTorch、matplotlib、训练层和调度层。训练层只消费 HDF5，禁止直接读取 `Origindata/` 或导入数值前端、`scipy` 和调度层。本地调度器与模型目录 `catalog.py` 只用 Python 标准库。
- **接口与注册**　复用 `input_contract.py` 的特征和坐标定义及 `common/h5_utils.py` 的路径与切分逻辑，保持 `DatasetBundle` 契约。默认预设、显式启用模型和独立研究分开管理。GRNN 与 MFP 不进入神经网络注册表。`scripts/` 禁止导入归档代码，未经明确要求不得恢复已退役内容。
- **训练与评估**　自适应频点、类别支持和原型库只用实际训练数据拟合。LD 标签状态和原型库按样本身份保存和恢复，验证与测试只读。禁止缓存批次前向中间张量。`complex_ConformerProtoNet` 和 `complex_BridgeProtoNet` 在 `__init__` 外须保持 RBD/SCM 完全对称。
- **产物校验**　运行与缓存清单必须记录 `pack`，禁止跨包静默取回结果或复用缓存。检查点与参考库须核对方法、模型或产物标识、归一化标志及完整 `input_signature`。缺失或不匹配即拒绝。
- **完整论文方法**　使用 [paper-study](doc/guides/remote_workflow/run-and-validate.md#完整论文方法与统一q多阶段运行) 时按冻结计划与阶段门禁执行。正式训练须核对同一可执行源码摘要下的 PASS 记录、预处理和所需源阶段产物。迁移须核验并加载源权重。训练流程须等相关拟合与选模全部结束后才可读取留出数据。短跑、历史适配和消融不得替代完整方法的复现证据。

## 执行与恢复

按本次授权执行，暂停指令优先。历史授权和验收记录不得用于放行新任务。本地编辑代码、配置和文档，从项目根目录用 `./scripts/run.sh base_pack ...` 调度。仅指定包名就会启动实验，查看参数用 `--help`。

派发前核对已有任务和资源锁。断线后先查原作业，状态不明时停止派发。

- **常规任务**　数据生成、数值校验、训练、推理和绘图通过 SSH 在 `haiqin` 的[冻结 uv 环境](doc/guides/remote_workflow/remote-environment.md)执行。按原运行 ID [查询状态](doc/guides/remote_workflow/run-and-validate.md#任务-id状态码与结果回传)。
- **Jetson 实测**　按当前板端任务书执行与恢复。用 `edge-benchmark status` 指定原计划、功率模式和运行 ID，核对原作业、设备锁及结果接收状态。
- **环境保护**　禁止覆盖远端既有检出目录或原始海试输入。`scripts/data_processing/matlab_reference/` 只读，不运行 MATLAB。验证不得静默回退到 CPU。沙盒内出现 CUDA 异常时，先在沙盒外复核，不盲改驱动或依赖。
- **临时测试**　使用隔离目录，无论成败，确认相关进程退出后及时清理临时副本。保留原始产物、失败记录和续传现场。

## 协作与版本管理

- 多文档、跨模块或批量核查等可解耦工作应主动并行分派给子线程。按文件或目录划分互不重叠的写入范围，同一文件只由一个线程修改。主线程负责全局契约、导航与配置同步、链接检查、`git diff` 审计和远端验证。
- `pyproject.toml` 与 `uv.lock` 同步更新。遵守 [Git 跟踪白名单](.gitignore)，归档区只提交代码、文档与索引。禁止提交原始数据、运行产物、归档的大体积结果、本地环境、macOS 临时文件和临时脚本。
- `git commit` 和 `git push` 各自须有用户明确要求。提交说明使用详实的中文。不实用coauthor。
