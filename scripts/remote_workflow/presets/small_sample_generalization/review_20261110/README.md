# 专题 03 审稿补充与组件消融预设集（`review_20261110`）

本目录存放专题 03 方案 2 的预注册补充实验预设（共 **4 组、48 份 TOML**），在不改动既有冻结预设（`presets/small_sample_generalization/protocols/*.toml` 与 `presets/academic_baselines/protocols/*.toml`）的前提下，补齐小样本 GRNN 周期分块验证隔离对照以及 `mtcl_Net` / `complex_FreqConformer_LD` 关键模块消融证据。

## 1. 目录结构与实验设计

| 子目录 | 文件数 | 派生基准 | 默认 `[experiment]` 范围 | 核心配置变更 |
| --- | :---: | --- | --- | --- |
| `grnn_periodic_blocked/` | 12 | `small_sample_generalization/protocols/q{1..4}_*_sub{50,25,12p5}_s2026.toml` | `SCM` / `["GRNN"]` | `[grnn]` 显式启用 `val_split_mode = "periodic_blocked"`、`val_fraction = 0.20`、`val_gap_s = 1.0`（Q1/Q2）或 `9.0`（Q3/Q4），保留原 `reference_subsample_stride = 2/4/8` 与 `sigma_candidates`，仅以训练子集构建最终核回归参考库 |
| `ablations/cl020_no_contrast/` | 12 | `academic_baselines/protocols/q{1..4}_*_s{2026,2027,2028}.toml`（100% 训练窗） | `SCM` / `["mtcl_Net", "complex_FreqConformer_LD"]` | `[training]` 设置 `mtcl_lambda_cl = 0.20`（与主干等权的距离核 KL 权重）与 `conformer_contrast_calibration = false`（关闭 `running_contrast` 跟踪与评估对比度校准），单次运行互不干扰并行评测两项消融 |
| `ablations/no_striation/` | 12 | 同上 12 份 `100%` 训练窗预设 | `SCM` / `["complex_FreqConformer_LD"]` | `[training]` 设置 `conformer_striation_branch = false`（关闭 Stage-0 频序条纹 Conformer 分支） |
| `ablations/no_hybrid_readout/` | 12 | 同上 12 份 `100%` 训练窗预设 | `SCM` / `["complex_FreqConformer_LD"]` | `[training]` 设置 `conformer_hybrid_readout = false`（关闭线性+LD 混合读出及 RBD/SCM 损失权重非对称，退化为纯高斯 LD 期望读出与统一权重 `kl_weight=0.15, lambda_cl=0.20`） |

## 2. 零重生成 HDF5 数据缓存契约

- 全部 48 份 TOML 的 `[dataset]`、`[rbd]`、`[scm]` 表与对应源 `protocols/*.toml` **逐字段完全一致**：保持 `manual_dataset_variant_tag = ""`，不添加任何 `supplemental_features`。
- 归一化后的 `generation_payload` 与既有 `protocols/` 预设逐字节相等，在远端 `haiqin` 上 **100% 直接命中既有 `SCM` / `RBD` HDF5 特征缓存**，零耗时跳过重复特征生成（切勿附加 `--no-cache`）。

## 3. 调度命令模板

`Q1–Q4` 直接按预设内默认 `[experiment]`（`SCM`）启动；`Q5`（`RBD` 窄带 `S1`，`before -> after`）通过 `--method RBD` 复用对应的 `q1_s1_before_*.toml`：

```bash
# 1) 小样本 GRNN periodic_blocked 对照（示例：50% 采样率）
# Q1-Q4 (SCM):
./scripts/run.sh base_pack --config scripts/remote_workflow/presets/small_sample_generalization/review_20261110/grnn_periodic_blocked/q1_s1_before_sub50_s2026.toml
# Q5 (RBD 复用 q1_s1_before):
./scripts/run.sh base_pack --config scripts/remote_workflow/presets/small_sample_generalization/review_20261110/grnn_periodic_blocked/q1_s1_before_sub50_s2026.toml --method RBD --network GRNN

# 2) 等权 mtcl_Net(lambda_cl=0.20) + complex_FreqConformer_LD(w/o ContrastCal) 联合消融
# Q1-Q4 (SCM):
./scripts/run.sh base_pack --config scripts/remote_workflow/presets/small_sample_generalization/review_20261110/ablations/cl020_no_contrast/q1_s1_before_s2026.toml
# Q5 (RBD 复用 q1_s1_before，注意多个 --network 以空格分隔或直接省略 --network 继承预设列表):
./scripts/run.sh base_pack --config scripts/remote_workflow/presets/small_sample_generalization/review_20261110/ablations/cl020_no_contrast/q1_s1_before_s2026.toml --method RBD --network mtcl_Net complex_FreqConformer_LD

# 3) complex_FreqConformer_LD(w/o StriationBranch) 消融
./scripts/run.sh base_pack --config scripts/remote_workflow/presets/small_sample_generalization/review_20261110/ablations/no_striation/q1_s1_before_s2026.toml
./scripts/run.sh base_pack --config scripts/remote_workflow/presets/small_sample_generalization/review_20261110/ablations/no_striation/q1_s1_before_s2026.toml --method RBD --network complex_FreqConformer_LD

# 4) complex_FreqConformer_LD(w/o HybridReadout) 消融
./scripts/run.sh base_pack --config scripts/remote_workflow/presets/small_sample_generalization/review_20261110/ablations/no_hybrid_readout/q1_s1_before_s2026.toml
./scripts/run.sh base_pack --config scripts/remote_workflow/presets/small_sample_generalization/review_20261110/ablations/no_hybrid_readout/q1_s1_before_s2026.toml --method RBD --network complex_FreqConformer_LD
```
