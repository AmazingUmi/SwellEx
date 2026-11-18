# 冻结环境与远程运行目录

调度器会对本地源码（`scripts/`、`simulation/`、`doc/` 及项目根目录文件）制作快照，并在远程主机 `haiqin` 上隔离执行，不修改远程代码检出目录或原始数据目录 `Origindata/`。

## 配置路径与运行时

| TOML 参数 | 内置默认值 | 作用 |
|---|---|---|
| `remote.repository` | `/mnt/SDD/project/SwellEx` | 提供 `Origindata` 的远程既有检出目录 |
| `remote.workspace` | `/mnt/SDD/project/SwellEx_validation` | 存放隔离运行目录、`uv` 环境与数据集缓存的工作区 |
| `remote.base_python` | `/home/yiyang-lu/miniforge3/envs/pytorch/bin/python` | 引导 `uv` 的基础 Python 解释器 |
| `remote.uv` | `/mnt/SDD/project/SwellEx_validation/runtime_profile/tools/uv-0.12.19/uv-x86_64-unknown-linux-gnu/uv` | 锁定版本的 `uv` 可执行文件 |

远程端基于 Linux x86-64、Python 3.14 与 PyTorch CUDA 12.8 预编译轮子，通过 `uv run --frozen` 执行，并将 `UV_PROJECT_ENVIRONMENT` 指向 `environments/<uv_lock_sha256>/.venv`。修改依赖时必须同步更新 `pyproject.toml` 与 `uv.lock`。每次运行都会生成 `environment.json`，完整记录操作系统、GPU、解释器及依赖包哈希。

## 在冻结运行目录中手动执行命令

先查看本地 `output/data/<run_id>/request.json`（获取 `config.remote.workspace`）与 `environment.json`（获取 `uv_environment`），随后登录 `haiqin` 进入对应的源码快照目录：

```bash
ssh haiqin
export SWELLEX_RUN='<workspace>/runs/<run_id>'
export SWELLEX_PYTHON='<uv_environment>/bin/python'
cd "$SWELLEX_RUN/project"
```

使用 `"$SWELLEX_PYTHON"` 可手动执行[神经网络训练与预测](../network_training/neural-cli.md#手动训练与预测)、`scripts/network_training/neural/diagnose_bridge_proto.py` 纯推理检查点机理探针、[GRNN 构建与预测](../network_training/grnn-cli.md#手动构建与预测)（以及 `scripts/network_training/mfp/main.py` 简正波匹配场评估）或[重新绘图](result-visualization.md#在-haiqin-上手动重新绘图)命令；手动生成的产物需另行同步回本地。

## 源码快照、缓存与验证阶段

| `remote.workspace` 下的路径 | 内容说明 |
|---|---|
| `runs/<run_id>/project/` | 冻结的源码快照、指向 `Origindata` 的符号链接，以及中间产物目录 `outputs/` |
| `runs/<run_id>/{logs,reports,export}/` | 命令执行日志、各阶段验证报告，以及待回传的暂存目录 `export/{data,figure}/` |
| `datasets/<METHOD>/<cache_key>/` | 按特征方法隔离且经哈希校验的活体 HDF5 缓存（`Datasets/<name>_<12hex_fingerprint>/`）与 `provenance.json`；历史归档位于 `datasets/archive/`，独立论文方法数据位于 `datasets/paper_studies/`，完整清单见[远端数据集路径结构与分组](../data_processing/remote-dataset-layout.md) |

按特征方法（`RBD` / `SCM`）复用数据集缓存时，必须严格匹配核心数据生成源码（`CORE_GENERATION_SOURCE_PATHS` `8` 文件 AST 闭包；`validation/*` 与下游校验脚本不参与数据集缓存键哈希，但仍于每次运行期照常校验——专题 08 的 `216` 份补充预设 / `270` 个运行槽位即在该契约下实现 `100% SKIP` 零重生成缓存命中，见[专题 08 报告](../../report/08-jasa-supplemental-mechanisms-report.md)）、方法专属配置（`[rbd]` 与 `ctd_file` 不污染 `SCM` 缓存键，`[scm]` 不污染 `RBD` 缓存键，`[mfp]` 不污染任何 HDF5 缓存键）、`uv.lock`、依赖包版本以及原始数据文件 SHA256 哈希（仅在启用 `RBD` 时要求并校验 CTD 文件哈希）。验证流水线依次覆盖 `Quick`（运行时环境、模型前向/反向传播、数据加载器、GRNN、MFP 及工作流/绘图测试）、`Numerical`（特征提取数学基准校验）、`HDF5`（有限数值、物理坐标轴、阵元对顺序、训练/测试划分隔离）以及单方法/跨方法一致性检查。
