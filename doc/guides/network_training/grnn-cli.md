# RBD/SCM GRNN 构建与预测 CLI

`scripts/network_training/grnn/` 基于高斯核广义回归神经网络（GRNN）实现无迭代训练的距离回归，包含 `build`（构建参考样本库并优选平滑带宽 `sigma`）与 `predict`（核加权距离预测）两个子命令，不使用训练轮次（epochs）或优化器。数学定义详见 [GRNN 方法说明](grnn-method.md)；远程工作流可通过 `./scripts/run.sh base_pack --method SCM --network GRNN`（或 [远程验证](../remote_workflow/run-and-validate.md#维护命令) 中的 `local-grnn`）自动调用。

## 手动构建与预测

在 `haiqin` 上 [在冻结运行目录中手动执行命令](../remote_workflow/remote-environment.md#在冻结运行目录中手动执行命令)，并从 `report.json` 中选取目标数据集目录名：

```bash
GRNN_OUTPUT='outputs/manual_results/grnn'
"$SWELLEX_PYTHON" -B scripts/network_training/grnn/main.py build \
  --method RBD --data '<dataset_name>' --device cuda --cv-folds 3 \
  --sigma-candidates 0.01 0.1 1.0 --batch-size 64 --seed 2026 --output-dir "$GRNN_OUTPUT"

"$SWELLEX_PYTHON" -B scripts/network_training/grnn/main.py predict \
  --method RBD --data '<dataset_name>' --device cuda \
  --reference '<path_to_reference>' --batch-size 64 --output-dir "$GRNN_OUTPUT"
```

公用命令行参数：`--method RBD|SCM`（必填）、`--data DATASET`（`outputs/Datasets/` 下的数据集名称或目录路径）、`--device`（可用时默认 `cuda`）、`--output-dir`（默认 `outputs/networks_results/<METHOD>/`）以及 `--batch-size`（CLI 默认 `128`，工作流 TOML 默认 `1024`）。

## 构建选项（`build`）

| 选项 | 默认值 | 说明 |
|---|---|---|
| `--train-data GLOB ...` / `--val-data GLOB ...` | `*_train.h5` / 无 | 参考集 HDF5 文件匹配模式与可选的独立验证集文件模式 |
| `--spread VALUE` | `0.01` | `legacy` 模式未启用 `--val-data` 且未设置 `--cv-folds > 1` 时使用的固定带宽 `sigma`（未显式传入 `--val-data` 时不会自动加载 `*_val.h5`，详见 [带宽选择优先级](grnn-method.md)） |
| `--cv-folds N` / `--seed N` | `0` / `2026` | 当 `N >= 2` 时在参考集上执行 $k$ 折交叉验证；折划分随机种子 |
| `--sigma-candidates VALUE ...` | `0.01..0.10`（步长 `0.01`），`0.20..2.00`（步长 `0.10`） | 默认 29 个候选带宽；要求为正数且 `2*sigma^2` 在 `float32` 有限正规数范围内 |
| `--standardize-input` / `--per-sample-channel-norm` | 关闭 / 关闭 | 按参考集拟合逐坐标 z-score 标准化；单样本内实部/虚部通道独立 z-score 归一化 |
| `--reference-subsample-stride N` | `1` | 正整数参考库下采样步幅：在执行交叉验证优选带宽 $\sigma$ 及写入模式层参考库前，对参考集时间窗应用与神经网络 `--train-subsample-stride` 完全一致的保端点均匀下采样（`subsample_endpoint_preserving_indices`），对齐小样本条件下 GRNN 与可训练神经网络的样本密度及距离凸包 `[r_min, r_max]` |
| `--val-split-mode MODE` / `--val-fraction F` / `--val-gap-s S` | `legacy` / `0.2` / `0.0` | `periodic_blocked` 从训练HDF5按真实窗口支持切分，与神经网络共享索引；不可同时传 `--val-data`，仅用隔离后训练子集建库与验证MAPE选σ，拒绝参考/验证样本数上限；`legacy` 保持独立验证/随机CV原行为 |
| `--max-reference-samples N` / `--max-validation-samples N` | 无限制 | 用于调试的正整数样本数上限 |

## 预测选项（`predict`）与导出产物

| 选项 | 默认值 | 说明 |
|---|---|---|
| `--reference PATH` | 先查 `<dataset>_reference.pt`，否则取最新 `MMDD_HHMMSS` | 若显式指定的路径不存在则直接报错；严格校验物理轴签名 `input_signature` |
| `--input-data GLOB ...` / `--max-predict-samples N` | `*_test.h5` / 无限制 | 测试集 HDF5 文件匹配模式及可选预测样本数上限 |
| `--seed N` | `2026` | 随机种子（`0..2**32-1`） |
| `--predictions-csv PATH` / `--plot-path PATH` / `--no-plot` | 带时间戳的 CSV 与 `.pdf` / 关闭 | 自定义输出路径（自定义文件名仍会自动追加 `_MMDD_HHMMSS` 后缀；`--print-first` 默认打印前 `10` 条样本） |

在 `outputs/networks_results/<METHOD>/<method>_grnn_range/` 下，`build` 写入 `reference_outputs/<dataset>_reference_MMDD_HHMMSS.pt`（当启用 `--val-data`、`periodic_blocked` 或 `--cv-folds >= 2` 时额外写入 `<dataset>_sigma_search_MMDD_HHMMSS.json`），`predict` 写入 `test_outputs/<dataset>_predictions_MMDD_HHMMSS.csv`（以及未指定 `--no-plot` 时的 `<dataset>_range_prediction_MMDD_HHMMSS.pdf`）。

`periodic_blocked` 模式先隔离训练/验证，再对训练索引应用 `--reference-subsample-stride`；最终参考库不回灌验证样本。新专题02复核配置使用该模式，历史专题03仍为 `legacy`，不能仅因共用新源码而改述旧实验切分。
