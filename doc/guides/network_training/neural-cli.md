# 神经网络与匹配场训练及预测 CLI

本文档提供 `base_pack` 下 Python 训练与预测 CLI 的直接调用参考（自动化实验与验证请使用 [远程运行与验证](../remote_workflow/run-and-validate.md) 中的 `./scripts/run.sh`）。

## 手动训练与预测

在 `haiqin` 上 [在冻结运行目录中手动执行命令](../remote_workflow/remote-environment.md#在冻结运行目录中手动执行命令)，并从 `report.json` 中选择目标数据集目录名：

```bash
NEURAL_OUTPUT='outputs/manual_results/rbd-complex-cnn'
"$SWELLEX_PYTHON" -B scripts/network_training/neural/main.py train \
  --method RBD --model complex_cnn_range --data '<rbd_dataset_name>' --device cuda \
  --output-dir "$NEURAL_OUTPUT" --no-resume --epochs 100 --loss-space km --huber-beta 0.5

"$SWELLEX_PYTHON" -B scripts/network_training/neural/main.py predict \
  --method RBD --model complex_cnn_range --data '<rbd_dataset_name>' --device cuda \
  --checkpoint '<path_to_best_checkpoint>' --output-dir "$NEURAL_OUTPUT"
```

可训练神经网络共享单一入口 `scripts/network_training/neural/main.py {train,predict}`，`--method` 为必填项且 `--model` 必须属于对应特征路线：

| `--method` | `--model` 可选值（`scripts/network_training/catalog.py` 注册名，默认单路10种） | 默认 `--output-dir` |
|---|---|---|
| `RBD` | `complex_cnn_range`, `complex_freq_resnet_range`, `resnet18_range`, `resnet50_range`, `niu_classifier_range`, `complex_freq_resnet_ld_range`, `aca_res_conformer_range`, `mtcl_net_range`, `complex_freq_resnet_ld_mtcl_range`, `complex_freq_conformer_ld_range` | `outputs/networks_results/RBD` |
| `SCM` | `scm_complex_cnn_range`, `scm_complex_freq_resnet_range`, `scm_resnet18_range`, `scm_resnet50_range`, `scm_niu_classifier_range`, `scm_complex_freq_resnet_ld_range`, `scm_aca_res_conformer_range`, `scm_mtcl_net_range`, `scm_complex_freq_resnet_ld_mtcl_range`, `scm_complex_freq_conformer_ld_range` | `outputs/networks_results/SCM` |

显式启用的注册名另有：
- **论文核心模块（`PAPER_NEURAL_MODELS`）**：`RBD` 下的 `niu_fnn_range`，以及 `SCM` 下的 `scm_niu_fnn_range`、`scm_aca_paper_range`、`scm_aca_author_range`、`scm_ld_paper_range`、`scm_mtcl_paper_range`（6 个槽位）。
- **专题 04 小样本音频启发模块（`TOPIC04_NEURAL_MODELS`）**：`RBD` 下的 `audio_filter_mix_net_range`、`audio_bc_subspec_net_range`、`audio_spec_mae_net_range`、`audio_proto_kernel_net_range`，以及 `SCM` 下对应的 `scm_audio_filter_mix_net_range`、`scm_audio_bc_subspec_net_range`、`scm_audio_spec_mae_net_range`、`scm_audio_proto_kernel_net_range`（双路 8 个槽位）。
- **专题 05 波导条纹-原型核融合模块（`TOPIC05_NEURAL_MODELS`）**：`RBD` 下的 `complex_conformer_proto_net_range` 与 `SCM` 下对应的 `scm_complex_conformer_proto_net_range`（双路 2 个槽位）。
- **专题 06 以 Bridge A 为基座的全密度与全象限 SOTA 模块（`TOPIC06_NEURAL_MODELS`）**：`RBD` 下的 `complex_bridge_proto_net_range` 与 `SCM` 下对应的 `scm_complex_bridge_proto_net_range`（双路 2 个槽位）。

全目录可训练神经模型实例合计 **38 个（`RBD` 17 个、`SCM` 21 个；连同 `GRNN` 与 2 个 `MFP` 全目录共 24 种架构 / 44 个模型槽位）**。`ACA_Paper` 必须包含原生 `/aca` 旁路，`ACA_Author` 必须包含原生 `/aca_author` 旁路；`LD_Paper`、`audio_ProtoKernelNet`、`complex_ConformerProtoNet` 与 `complex_BridgeProtoNet` 训练自动携带 `sample_id`（后三者在每轮结束通过 `on_epoch_end()` 同步单位超球面支持集原型状态并经 `extra_state` 随检查点持久化），详见[模型指南](neural-models.md#显式启用的论文核心模块)、[专题 04 音频模块说明](neural-models.md#显式启用的专题-04-小样本音频启发模块topic04_neural_models)、[专题 05 融合模块说明](neural-models.md#显式启用的专题-05-波导条纹-原型核融合模块topic05_neural_models)与[专题 06 桥接原型模块说明](neural-models.md#显式启用的专题-06-以-bridge-a-为基座的全密度与全象限-sota-模块topic06_neural_models)。

公用 CLI 参数：`--method`、`--data DATASET`（`outputs/Datasets/` 下的数据集名或路径，支持单快拍及含 `num_snapshots_per_segment` / `snapshot_overlap_count` 的多快拍数据集；`predict` 默认读取 `*_test.h5`）、`--model MODEL`、`--device`（可用时默认 `cuda`）、`--output-dir`、`--batch-size`（CLI 默认训练 `16` / 预测 `32`；工作流 TOML 默认 `64`）与 `--num-workers`（`0`）。

## 训练选项（`train`）

| 选项 | 默认值 | 说明 |
|---|---|---|
| `--train-data GLOB ...` / `--val-data GLOB ...` | `*_train.h5` / 自动 | 验证集解析优先级：显式 `--val-data` → 数据集目录下的 `*_val.h5` → 按 `--val-split-mode` 从训练集切分（比例 `--val-fraction`，默认 `0.25`） |
| `--val-split-mode` / `--val-gap-s` | `random` / `0.0` | 支持 `random`（固定种子随机留出）、`blocked`（时序末尾整块留出）或 `periodic_blocked`（保留航迹首尾端点、在内部均匀切出多段验证块），按中心时刻隔离带剔除间隔 `< val_gap_s`（秒）的训练样本，周期切分另用真实 `[window_start_s,window_stop_s)` 支持剔除重叠原始采样点 |
| `--train-subsample-stride N` | `1` | 正整数训练下采样步幅：在完成 `train_idx` 与 `val_idx` 划分（如配合 `val_gap_s` 的 `periodic_blocked`）后，按时间顺序对 `train_idx[::stride]` 执行保端点均匀下采样并强制保留末尾样本 `train_idx[-1]`（`common/h5_utils.py:subsample_endpoint_preserving_indices`），从而严格保持训练距离凸包 `[r_min, r_max]` 不变，同时确保 `val_idx` 与 `*_test.h5` 100% 不受影响 |
| `--epochs N` / `--seed N` | `100` / `2026` | 全新训练轮数或断点续训追加轮数；划分与训练随机种子（`0..2**32-1`） |
| `--lr` / `--weight-decay` | `3e-4` / `1e-4` | 优化器学习率与权重衰减 |
| `--optimizer` / `--lr-schedule` / `--grad-clip-max-norm` | `adamw` / `cosine` / `5.0` | 支持显式切换 `{adamw,adam}`、`{cosine,constant}` 及梯度范数裁剪上限（设为 `0` 完全禁用裁剪；身份写入检查点与摘要） |
| `--mtcl-lambda-cl` | 模型默认（`0.25`） | 可选非负浮点数，覆盖 `mtcl_Net` 的批内距离核 KL 权重 `lambda_cl`（序列化进 `model_config`，续训强制核对） |
| `--no-{striation-branch,contrast-calibration,hybrid-readout}` | 关闭（全启用） | 可选正交消融开关，分别关闭 `complex_FreqConformer_LD` 的保频 Conformer 分支、评估期对比度增益校准或相干度混合读出（关闭混合读出时双路统一使用纯 LD 读出与 `kl_weight=0.15, lambda_cl=0.20`） |
| `--no-proto-{bc-backbone,filter-mix,rnc-loss,local-residual}` | 关闭（全启用） | 可选正交消融开关，分别关闭 `audio_ProtoKernelNet` 的 2D+1D 广播残差 + `ComplexSubSpectralNorm2d` 主干（回退至 `make_compact_complex_stream`）、保相 FilterAugment + Freq-MixStyle、无尺度 Rank-N-Contrast 连续序数流形损失或局部残差斜率修正头（回退至纯 Nadaraya-Watson 核回归读出）；开关写入 `model_config` 并在续训时强制校验 |
| `--no-cproto-striation-branch` / `--no-cproto-contrast-calibration` / `--no-cproto-memory-rnc` / `--no-cproto-multiscale-tangent` | 关闭（全启用） | 可选正交负向消融开关（仅作用于 `complex_ConformerProtoNet`，分别将配置类的 `use_striation_branch`、`use_contrast_calibration`、`use_memory_rnc`、`use_multiscale_tangent` 设为 `False`；其他模型忽略），依次关闭 Stage-0 保频条纹 Conformer 分支及连续原型探针、相干度门控模态对比度校准、步内动量刷新与全局支持集记忆 `Memory-RnC`（回退至批内 `RnC`），或多尺度原型核注意力与一阶局部切向线性外推（回退至单尺度核注意力与有界残差读出）；开关写入 `model_config` 并在续训时强制校验 |
| `--no-bproto-radial-clean` / `--no-bproto-striation-product` / `--no-bproto-hybrid-ld-readout` / `--no-bproto-batch-renorm` | 关闭（全启用） | 可选正交负向消融开关（仅作用于 `complex_BridgeProtoNet`，分别将配置类的 `use_radial_clean`、`use_striation_product`、`use_hybrid_ld_readout`、`use_batch_renorm` 设为 `False`；其他模型忽略），依次关闭 `_preserve_norm_stats()` 干净支持集原型同步与径向对数声压级核、抗 `LayerNorm` 抵消的幂律对比度校准与 Stage-1 双流条纹乘积核、支持集密度 $\rho_{\text{sup}}$ 与核置信度双门控 `Proto + LD` 协同读出，或 `ComplexBatchRenorm2d` 复数批重归一化（回退至标准 `ComplexBatchNorm2d`）；当四个标志同时传入时精确退化为 `Bridge A`（`120,834` / `120,594` 参数）；开关写入检查点 `model_config`，预测时按检查点精确重建配置并在续训时强制校验 |
| `--base-channels` / `--dropout` | `16` / `0.15` | 复数/卷积主干基础通道宽度 `c`；Dropout 比例（`[0, 1)`） |
| `--loss-space` / `--huber-beta` | `normalized` / `0.5` | 旧默认模型及专题 04 的 `audio_FilterMixNet`、`audio_BCSubSpecNet`、`audio_SpecMAENet` 在 `normalized` 或 `km` 空间计算主回归 SmoothL1 损失；实现 `compute_loss` 的模块（论文核心模块、`audio_ProtoKernelNet`、`complex_ConformerProtoNet` 及 `complex_BridgeProtoNet`）使用各自完整训练目标，不再额外叠加该损失（工作流 TOML 使用 `km`）；验证与测试的 MAE/RMSE 始终以 km 报告 |
| `--no-input-norm` | 关闭 | 禁用单样本实/虚部 z-score 归一化（声明 `DATASET_INPUT_NORM = False` 的旧默认 7 种物理保留架构——`complex_FreqResNet`、`complex_FreqResNet_LD`、`niu_Classifier`、`aca_ResConformer`、`mtcl_Net`、`complex_FreqResNet_LD_MTCL`、`complex_FreqConformer_LD`——以及 5 种显式启用论文核心模块、4 种专题 04 小样本音频模块、专题 05 的 `complex_ConformerProtoNet` 与专题 06 的 `complex_BridgeProtoNet` 始终强制 `input_normalized_per_sample = False`） |
| `--no-resume` / `--resume-checkpoint PATH` | 关闭 / 自动 | 强制从头训练或从指定检查点续训（二者互斥） |

## 预测选项、断点续训与检查点查找

`predict` 支持 `--input-data GLOB ...`（默认 `*_test.h5`）、`--checkpoint PATH`、`--predictions-csv PATH`、`--plot-path PATH`（`.pdf`）、`--no-plot` 与 `--print-first N`（默认 `10`）；自定义 `--predictions-csv` 与 `--plot-path` 文件名仍会自动追加 `_MMDD_HHMMSS` 时间戳后缀。

- **自动查找规则**：`train`（未设 `--no-resume` 时）优先检查 `<dataset>_last.pt`，否则通过 `network_training/common/paths.py:latest_time_suffixed_path` 选择修改时间最新的 `MMDD_HHMMSS` `last` 检查点（若均不存在则从头训练）；`predict` 优先检查 `<dataset>_best.pt`，否则选择最新 `best` 检查点。显式传入不存在的路径将直接报错。
- **续训校验契约**：恢复模型权重、配置 dataclass、目标距离均值/标准差、损失参数、优化器状态与训练历史前，严格校验 `method`、`model_name`、`dataset_name`、`input_normalized_per_sample`、`input_signature`、原生表示 `native_input_signature`、`split_mode`（`random` / `blocked` / `periodic_blocked` 或显式验证集路径）、`val_gap_s`、`train_subsample_stride`、训练/验证样本索引及随机种子。每次调用 `train` 均在新增的 `--epochs` 上重新执行从 `--lr` 到 `0` 的余弦退火学习率调度。

## 远端产物与本地回收路径

在 `outputs/networks_results/<METHOD>/<model>/` 下生成：`train_outputs/<dataset>_{best,last,history}_MMDD_HHMMSS.{pt,json}` 与 `test_outputs/<dataset>_predictions_MMDD_HHMMSS.csv`（列为 `sample,source_segment_idx,window_center_s,pred_range_km,true_range_km,abs_error_km`，未指定 `--no-plot` 时同时生成 `<dataset>_range_prediction_MMDD_HHMMSS.pdf`）。自动化工作流 `fetch` 将 CSV、训练历史 JSON 与日志回收至本地 `output/data/<run_id>/`，将 PDF 图像回收至 `output/figure/<run_id>/`。

## 基于物理简正波的匹配场 CLI（`Bartlett_MFP` 与 `LFDMFP`）

简正波匹配场处理器通过 `scripts/network_training/mfp/main.py {build,predict}` 共享完全相同的 HDF5 物理 `input_signature` 校验与带时间戳的预测 CSV/PDF 导出契约：

```bash
MFP_OUTPUT='outputs/manual_results/scm-lfdmfp'
"$SWELLEX_PYTHON" -B scripts/network_training/mfp/main.py build \
  --method SCM --processor lfdmfp --data '<scm_dataset_name>' \
  --env-file simulation/kraken/input_kraken.env --device cuda --output-dir "$MFP_OUTPUT"

"$SWELLEX_PYTHON" -B scripts/network_training/mfp/main.py predict \
  --method SCM --processor lfdmfp --data '<scm_dataset_name>' \
  --device cuda --output-dir "$MFP_OUTPUT"
```

`build` 支持 `--processor {bartlett,lfdmfp}`、`--env-file`（默认 `simulation/kraken/input_kraken.env`）、`--range-{min,max,step}-km`（`0.50` / `2.50` / `0.005`）、`--depth-{min,max,step}-m`（`4.0` / `100.0` / `2.0`）、`--lfd-max-delta-freq-hz`（`25.0`）与 `--points-per-wavelength`（`20.0`），在 `outputs/networks_results/<METHOD>/{rbd,scm}_{bartlett_mfp,lfdmfp}_range/` 下输出拷贝场参考库 `reference_outputs/<dataset>_reference_MMDD_HHMMSS.pt` 与摘要 `<dataset>_mfp_summary_MMDD_HHMMSS.json`。

LFDMFP另支持以下独立积分参数，均在 `build` 时指定并写入参考库；预测严格使用已验证参考库，不根据测试压力重新选择精度：

| CLI参数 / 工作流 `[mfp]` 字段 | 默认值 | 约束与行为 |
|---|---|---|
| `--lfd-integration-max-cell-m` / `lfd_integration_max_cell_m` | `2.0` | 正数初始最大单元宽度（m），每单元8个内部GL节点；每次细化单元减半 |
| `--lfd-integration-rtol` / `lfd_integration_rtol` | `1e-5` | `(0,1)`，全距离/参与频率/保留频对的算子差成本界除以H后须连续两次达标 |
| `--lfd-integration-max-refinements` / `lfd_integration_max_refinements` | `6` | `2..8`整数，超过预算仍未连续两次达标直接拒绝 |

`--depth-{min,max,step}-m` 的 `4..100 m/2 m` 仅定义辅助深度搜索，与完整水柱积分独立。v2固定模态解，开放GL8排除压力释放表面节点；参考库包含 `lfd_quadrature`、逐次矩阵差证据及complex128预积分算子。算法版本为 `song2024_eq3_5_11_pressure_gl8_operators_v2`，旧Hadamard及 `song2024_eq3_5_11_pressure_v1` 均须重建。离散规则差界不等于连续真误差保证，见[积分精度审计](../../report/02-academic-baselines-comparison-report.md#56-lfdmfp全水柱开放gl8算子与收敛证书)。

新神经模型训练先在隔离/抽稀后的有效训练标签与索引上执行 `configure_training`；续训恢复网格、`LD_Paper` 逐样本 epoch 状态及 `audio_ProtoKernelNet` / `complex_ConformerProtoNet` / `complex_BridgeProtoNet` 支持集原型状态，不重新拟合。验证不会修改 LD 标签或支持集原型，所有预测仍输出归一化 `[batch,1]` 再还原为 km。
