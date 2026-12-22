# 归档代码与实验索引（archive）

2026-11-05 项目整理说明：当时活动范围收缩为 `base_pack`（**RBD、SCM** 两种特征；此处记录整理时历史范围，现行默认13架构/26槽、含显式启用项17架构/31槽，见 [`doc/project-progress.md`](../doc/project-progress.md)）。早期退役实验的代码、文档、Notebook 与已运行结果统一归档于本目录，原样保留不删除。

整理前基线：Git `HEAD` = `a9fd89f`（工作区另有未提交的 Notebook 改动，已原样备份在 `source/notebooks/`）。如需完整还原旧状态，可执行 `git show a9fd89f:<path>` 提取共享文件的整理前版本。

## 归档目录结构

| 路径 | 内容说明 | Git 状态 |
|---|---|---|
| [`topic11/`](topic11/README.md) | Jetson 部署历史任务书、阶段报告、验收与证据索引。现行[论文实验设计](../doc/experiments/README.md#平台部署)和[正式报告](../doc/report/README.md)留在文档区。 | 跟踪 |
| `source/scripts/{data_processing,network_training,remote_workflow}/{joint_feature_pack,data_scale_pack,MoE_data_scale,MoE_learn}/` | 四个已退役实验包的完整代码（含各自单元测试、TOML 预设与矩阵计划） | 跟踪 |
| `source/scripts/network_training/base_pack/elm/` | ELM 特征神经网络包（`main.py`、`network/…`） | 跟踪 |
| `source/scripts/network_training/base_pack/{rbd,scm}/network/models/real_cnn.py` | 仅幅度输入的 `real_CNN`（在 base/joint 保留运行中均弱于 `complex_CNN`） | 跟踪 |
| `source/scripts/data_processing/common/{joint_builder,joint_contract,elm_feature}.py` | 联合特征拼接构造/契约；`elm_feature` 及其数值校验 `test_elm`（自 `feature_math.py` / `numerical_validation.py` 摘出） | 跟踪 |
| `source/scripts/remote_workflow/tests/test_{data_scale_pack,moe_data_scale_pack,moe_learn_pack}.py` | 退役实验包的远端调度测试 | 跟踪 |
| `source/doc/` | 退役实验包文档：`joint-feature-pack.md`、`data-scale-pack.md`、`moe-data-scale.md`、`moe-learn.md`、`joint-features.md`、`matrix-studies.md` | 跟踪 |
| `source/notebooks/` | 整理前的两个 Colab Notebook 快照 | 跟踪 |
| `source/AGENTS.pre-cleanup.md` | 整理前的 `AGENTS.md`（含 data-scale / MoE / MoE_learn 架构契约） | 跟踪 |
| `source/topic02-pre-audit/` | [专题02复核前源码与报告快照](source/topic02-pre-audit/README.md)，保留旧Niu/GRNN/LFDMFP实现与02/03报告，供方法归因及审计；不可从活动代码导入 | 跟踪 |
| `output/` | 已退役实验的运行结果，见 [`output/README.md`](output/README.md) | 仅跟踪该索引，大文件不入 Git |

## 活动代码重构演进记录

- **第一轮（实验包退役）**：`remote_workflow/{packs,pack_cli,run,run_identity}.py` 仅保留 `base_pack`（方法 `RBD|SCM`，移除 `--fusion`/`study`/`budget-study`）；共享的 `data_processing`、`network_training`、`remote_workflow` 模块中移除 ELM 与 `real_CNN`。
- **第二轮（目录平铺与命名规范化）**：移除三层代码根下的 `base_pack/` 子目录层与 `data_processing/common/`（`base_pack` 仅作为实验包与运行 ID 身份标识；`network_training/common/` 保留为跨模型族共享层）；RBD、SCM 神经网络包合并为 `network_training/neural/`（入口 `neural/main.py {train,predict} --method RBD|SCM`）；`tasks.py` 重命名为 `model_plan.py` 并复用 `catalog.py`；顶层预设规范为 `remote_workflow/presets/{full,train_before,train_after}.toml`；数据集校验统一收敛至 `data_processing/validate.py datasets`；移除专为退役包保留的注入参数（`forbid_adapt_pack`、`window_section_fn`、`generator_version` 等）。
- 生成器版本号 `python-features-v2`、RBD/SCM 特征数学定义与数据集指纹契约保持不变；因 `haiqin` 数据集缓存键包含生成/校验源码哈希，重构后首次运行会自动重新生成 HDF5。
- **`archive/source/` 保持整理前的原始目录布局（`.../base_pack/...`、`common/`），其导入路径与当前活动代码平铺布局不兼容**，仅作历史对照与还原素材。

## 还原已退役实验包步骤

归档源码保留整理前的相对路径与导入命名，不可直接原位混入当前 `scripts/`。如需还原某个实验包：

1. 以 Git 提交 `a9fd89f`（整理前基线）为准取回旧布局，或将 `source/scripts/<layer>/<pack>/` 复制回 `scripts/<layer>/<pack>/`，并将其中的 `scripts.*.base_pack.*`、`...common.*` 导入路径改为当前平铺模块路径（`scripts.data_processing.*`、`scripts.network_training.{common,neural,grnn,mfp}.*`、`scripts.remote_workflow.*`）。
2. 将实验包重新注册至 `remote_workflow/packs.py`；如需还原 ELM，则从 `source/scripts/network_training/base_pack/elm/` 与 `source/scripts/data_processing/common/elm_feature.py` 迁回，并恢复 `data_processing/input_contract.py` 中的 `METHODS`/`FEATURE_AXIS`。
3. 将 `source/doc/` 中对应文档迁回 `doc/guides/` 对应模块目录，必要时将历史结果从 `output/` 迁回仓库根目录下的 `output/`。
4. 同步更新 `scripts/remote_workflow/tests/test_layer_isolation.py` 中的退役模块缺失断言，并在 `haiqin` 上执行 `./scripts/run.sh <pack> validate --suite quick` 完成端到端验证。
