# 专题 04 音频小样本结构偏置与表示学习预设集（`topic04_audio_fewshot`）

本目录存放专题 04 的预注册实验预设（共 **3 大组、168 份 TOML**），在不改动任何既有冻结协议（`presets/academic_baselines/protocols/*.toml` 与 `presets/small_sample_generalization/protocols/*.toml`）的前提下，系统评测 `audio_FilterMixNet`、`audio_BCSubSpecNet`、`audio_SpecMAENet`、`audio_ProtoKernelNet` 四种小样本音频启发架构、四组件正交 Leave-One-Out 消融以及小样本批大小/梯度更新步数敏感性诊断。

## 1. 目录结构与实验设计

| 子目录 | 文件数 | 派生基准 | 默认 `[experiment]` 范围 | 核心配置设定 |
| --- | :---: | --- | --- | --- |
| `main_matrix/` | 48 | `academic_baselines/protocols/q{1..4}_*_s{2026,2027,2028}.toml`（12 份 `100%`）+ `small_sample_generalization/protocols/q{1..4}_*_sub{50,25,12p5}_s{2026,2027,2028}.toml`（36 份 `50%/25%/12.5%`） | `SCM` / `["audio_FilterMixNet", "audio_BCSubSpecNet", "audio_SpecMAENet", "audio_ProtoKernelNet"]` | 完全继承源协议 `[training]`（`epochs = 100`、`batch_size = 64`、`lr = 3e-4`、`weight_decay = 1e-4`、`loss_space = "km"`、`huber_beta = 0.5`、`normalize_input = false`、`val_split_mode = "periodic_blocked"`、`val_fraction = 0.20`、`val_gap_s = 1.0` 或 `9.0`；抽稀档含 `train_subsample_stride = 2/4/8`） |
| `ablations/wo_bc_backbone/` | 24 | `100%`（12 份）+ `sub12p5` `12.5%`（12 份） | `SCM` / `["audio_ProtoKernelNet"]` | `[training]` 设置 `proto_bc_backbone = false`（剥离广播残差子频带主干） |
| `ablations/wo_filter_mix/` | 24 | 同上 24 份（`100%` + `12.5%`） | `SCM` / `["audio_ProtoKernelNet"]` | `[training]` 设置 `proto_filter_mix = false`（关闭 FilterAugment + 连续距离近邻 MixStyle） |
| `ablations/wo_rnc_loss/` | 24 | 同上 24 份（`100%` + `12.5%`） | `SCM` / `["audio_ProtoKernelNet"]` | `[training]` 设置 `proto_rnc_loss = false`（关闭 Rank-N-Contrast 连续序数流形损失） |
| `ablations/wo_local_residual/` | 24 | 同上 24 份（`100%` + `12.5%`） | `SCM` / `["audio_ProtoKernelNet"]` | `[training]` 设置 `proto_local_residual = false`（关闭局部原型核回归 + 残差修正头） |
| `batch_sensitivity/` | 24 | `small_sample_generalization/protocols/q{1..4}_*_sub{25,12p5}_s{2026,2027,2028}.toml`（`25%` + `12.5%`） | `SCM` / `["complex_FreqResNet", "complex_FreqConformer_LD", "audio_ProtoKernelNet"]` | **仅将 `[training].batch_size` 从 `64` 改为 `16`**（`predict_batch_size = 64`、`epochs = 100`、`lr = 3e-4`、`train_subsample_stride = 4/8` 等全部冻结不变），使 `61–81` 窗极小样本下每轮梯度更新从 ~1–2 步恢复至 4–5 步，定量分离更新步数饥饿与架构归纳偏置效应（审计时严禁混入 `bs=64` 主表） |

## 2. 零重生成 HDF5 数据缓存契约

- 全部 **168 份 TOML** 的 `[dataset]`、`[rbd]`、`[scm]` 表与对应源协议 `protocols/*.toml` **逐字段完全一致**：保持 `manual_dataset_variant_tag = ""`，不请求任何 `supplemental_features`。
- 归一化后的 `generation_payload` 与源协议逐字节相等，在远端 `haiqin` 上 **100% 直接命中既有 `SCM` / `RBD` HDF5 特征缓存**，零耗时跳过重复数据生成（切勿附加 `--no-cache`）。
- 神经网络与同预算 `periodic_blocked GRNN` 严格共享保端点抽稀训练窗数：`Q1/Q5: 640 / 321 / 161 / 81`，`Q2/Q3: 560 / 281 / 141 / 71`，`Q4: 480 / 241 / 121 / 61`；测试集保持各象限全量窗口不变（`Q1=700, Q2=800, Q3=700, Q4=800, Q5=700`）。

## 3. 调度命令模板

`Q1–Q4` 直接按预设默认 `[experiment]`（`SCM`）启动；`Q5`（`RBD` 窄带 `S1`，`before -> after`）遵循全仓惯例，通过 `--method RBD` 复用对应的 `q1_s1_before_*.toml`：

```bash
# 1) 主矩阵四模型评测（示例：12.5% 采样率 s2026）
# Q1-Q4 (SCM):
./scripts/run.sh base_pack --config scripts/remote_workflow/presets/small_sample_generalization/topic04_audio_fewshot/main_matrix/q1_s1_before_sub12p5_s2026.toml
# Q5 (RBD 复用 q1_s1_before，省略 --network 即继承预设内全部 4 个 Topic 04 模型):
./scripts/run.sh base_pack --config scripts/remote_workflow/presets/small_sample_generalization/topic04_audio_fewshot/main_matrix/q1_s1_before_sub12p5_s2026.toml --method RBD

# 2) audio_ProtoKernelNet 四组件 LOO 正交消融（覆盖 100% 与 12.5%）
# 示例：w/o Rank-N-Contrast Loss
./scripts/run.sh base_pack --config scripts/remote_workflow/presets/small_sample_generalization/topic04_audio_fewshot/ablations/wo_rnc_loss/q1_s1_before_sub12p5_s2026.toml
./scripts/run.sh base_pack --config scripts/remote_workflow/presets/small_sample_generalization/topic04_audio_fewshot/ablations/wo_rnc_loss/q1_s1_before_sub12p5_s2026.toml --method RBD --network audio_ProtoKernelNet

# 3) 受控小样本批大小敏感性诊断（batch_size = 16，覆盖 25% 与 12.5%）
./scripts/run.sh base_pack --config scripts/remote_workflow/presets/small_sample_generalization/topic04_audio_fewshot/batch_sensitivity/q1_s1_before_sub12p5_s2026.toml
./scripts/run.sh base_pack --config scripts/remote_workflow/presets/small_sample_generalization/topic04_audio_fewshot/batch_sensitivity/q1_s1_before_sub12p5_s2026.toml --method RBD

# 4) 纯标准库交付汇总与窗口预算/开关审计
python3 -B scripts/remote_workflow/topic04_audio_summary.py \
    --ledger output/data/<topic04_dir>/ledger.json \
    --output-dir output/data/<topic04_dir>/summary
```
