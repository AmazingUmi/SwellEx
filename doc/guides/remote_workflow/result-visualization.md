# 结果图表与手动重新绘图

按子集筛选的模型运行、`smoke` 验证与完整实验运行均会在 `haiqin` 上自动渲染 PDF 图表，并在回传本地后通过 `delivery-verification.json` 校验文件完整性。

## 交付产物目录结构

```text
output/data/<run_id>/
  report.json, request.json, manifest.json, environment.json, delivery-verification.json
  generation_config.json, data_identity.json, {dispatch,preflight,launch}.json
  logs/                               命令执行日志与训练/预测日志
  reports/                            {datasets,metrics,visualization}.json
  reports/visualization/              metrics.csv, source-report.json, manifest.json
  project/outputs/networks_results/   预测结果 CSV、神经网络训练历史 JSON、GRNN sigma 搜索 JSON 与 MFP 汇总 JSON
output/figure/<run_id>/
  range-time.pdf, prediction-scatter.pdf, residuals-time.pdf, absolute-error-ecdf.pdf, error-metrics.pdf
  models/<METHOD>/<model>/{training/history.pdf, test_outputs/prediction.pdf}   （history.pdf 仅针对神经网络模型生成）
  grnn/<method-model>-sigma.pdf       （启用 GRNN sigma 交叉验证/网格搜索时生成）
```

已归档实验包（ELM、联合特征、数据规模、MoE）的历史运行产物存放在 `archive/output/{data,figure}/<category>/` 下；详见[归档索引](../../../archive/README.md)。

## 图表类型说明

| 图表文件 | 内容与物理量单位 |
|---|---|
| `range-time.pdf` | 预测距离与真实距离（km）随时间窗中心时刻（s）的变化轨迹（未平滑散点） |
| `prediction-scatter.pdf` / `residuals-time.pdf` | 共享坐标轴的 `y=x` 预测散点图；带对称坐标轴范围的有符号残差（km）随时间变化图 |
| `absolute-error-ecdf.pdf` / `error-metrics.pdf` | 绝对误差经验累积分布函数（ECDF）；MAE、RMSE 与最大误差柱状对比图（km） |
| `models/.../history.pdf` / `grnn/...-sigma.pdf` | 神经网络逐轮损失/MAE/RMSE 收敛曲线；GRNN 交叉验证/验证集 MAPE 随 `sigma` 变化曲线 |

`base_pack` 组合网格图以 `RBD`/`SCM` 为行，按规范架构顺序排列各列（默认包含 10 个神经网络架构 `complex_CNN`、`complex_FreqResNet`、`ResNet18`、`ResNet50`、`niu_Classifier`、`complex_FreqResNet_LD`、`aca_ResConformer`、`mtcl_Net`、`complex_FreqResNet_LD_MTCL`、`complex_FreqConformer_LD`，外加 `GRNN` 与 2 个简正波匹配场评估器 `Bartlett_MFP`、`LFDMFP`，默认共 13 种架构 / 26 个模型槽位；连同显式启用的论文核心架构、`TOPIC04_NEURAL_MODELS`、`TOPIC05_NEURAL_MODELS` 与 `TOPIC06_NEURAL_MODELS` 共注册 24 种架构 / 44 个槽位，并自动按当次运行实际启用的子集过滤）。独立 `paper-study` 与 `MAG/Niu2019` 宽带研究分别通过 `visualization/paper_methods.py` 与 `visualization/niu2019_results.py` 导出专用汇总图表；跨专题统计诊断图由对应专题绘图脚本（如专题 07 的 [`topic07_full_matrix_plots.py`](../../../scripts/remote_workflow/topic07_full_matrix_plots.py)、专题 08 的 [`topic08_supplemental_plots.py`](../../../scripts/remote_workflow/topic08_supplemental_plots.py) 与专题 09 的 [`topic09_field_baselines_plots.py`](../../../scripts/remote_workflow/topic09_field_baselines_plots.py)）基于已验证汇总账本与探针数据渲染至 `output/figure/<topic_summary>/` 与 `doc/report/figures/`（详见[实验报告图件清单](../../report/README.md#21-诊断图件清单)、[专题 07 报告](../../report/07-full-matrix-bridge-proto-report.md)、[专题 08 报告](../../report/08-jasa-supplemental-mechanisms-report.md)与[专题 09 报告](../../report/09-field-baselines-cross-density-report.md)）。

## 在 haiqin 上手动重新绘图

首先[进入已完成的冻结运行目录](remote-environment.md#在冻结运行目录中手动执行命令)，随后将全部或指定模型的图表渲染至一个**全新的**输出目录：

```bash
"$SWELLEX_PYTHON" -B scripts/remote_workflow/visualization/plot_results.py \
  --run "$SWELLEX_RUN" --output-dir output/figure/manual-comparison \
  --model RBD/complex_cnn_range --model SCM/scm_grnn_range
```

| 选项 | 默认值 | 说明 |
|---|---|---|
| `--run PATH` | 必填 | 包含 `PASS` 状态的模型子集、`smoke` 或完整实验 `report.json` 的远程运行目录 |
| `--output-dir PATH` | `output/figure/<run_id>/` | 输出目录路径（目标目录必须尚不存在） |
| `--model METHOD/MODEL` | 计划内的全部模型 | 可重复指定的模型过滤项；过滤前仍会先执行完整套件一致性检查 |
| `--dpi N` | `300` | 内嵌光栅图层分辨率 DPI（取值范围 `72..1200`） |

## 输入校验与溯源清单

在按 `--model` 过滤前，绘图器会严格校验运行计划完整性、`PASS` 状态、每个模型唯一对应的预测 CSV、每个神经网络模型唯一对应的训练历史 JSON、有限且自洽的误差指标（由 `remote_workflow/metrics_contract.py` 统一定义），并验证同一 `METHOD` 下所有模型的测试时间窗索引、时刻与真实距离标签完全一致（当 `RBD` 与多快拍 `SCM` 的时间窗数量不同时，两条特征路线会在各自独立的测试网格上分别完成校验与标注）。可视化目录下的 `manifest.json` 会记录全部输入/输出文件的 SHA256 哈希与依赖包版本；流水线状态为 `PASS` 仅代表工程执行与校验通过，不预设科学精度阈值。
