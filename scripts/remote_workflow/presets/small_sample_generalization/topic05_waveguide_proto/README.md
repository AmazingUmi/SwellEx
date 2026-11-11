# 专题 05 波导条纹与支持集原型核融合预设集（`topic05_waveguide_proto`）

本目录存放专题 05 的预注册实验预设（共 **4 大分部、9 个叶目录、228 份冻结 TOML**，对应 `Q1–Q5` 共 **285 组运行槽位**）。全部预设在不改动任何既有冻结协议（`presets/academic_baselines/protocols/*.toml`、`presets/small_sample_generalization/protocols/*.toml` 与 `topic04_audio_fewshot/`）的前提下，围绕参考桥 **`Bridge A`**（`audio_ProtoKernelNet` 关闭 `proto_bc_backbone`）与全密度融合架构 **[`complex_ConformerProtoNet`](../../../../network_training/neural/models/complex_conformer_proto_net.py)** 系统检验全密度统一性（H1）、四组件正交因果剥离（H2）以及全局记忆序数对比与一阶切向外推消偏机制（H3）。

## 1. 四部分层目录与 228 TOML / 285 运行槽位对照

| 分部 | 子目录 | TOML 数 | 运行槽位数（含 `Q5`） | 派生基准 | 默认 `[experiment]` 范围 | `[training]` 关键设定 |
| :--- | :--- | :---: | :---: | :--- | :--- | :--- |
| **`Part A`**<br>方案 A 参考桥闭环 | `bridge_a/bs64/` | 24 | 30 | `small_sample_generalization/protocols/q{1..4}_*_sub{50,25}_s{2026,2027,2028}.toml`（`50%` + `25%`） | `SCM` / `["audio_ProtoKernelNet"]` | `batch_size = 64`、`predict_batch_size = 64`、`proto_bc_backbone = false`（结合专题 04 已跑 `100%` 与 `12.5%` 补齐四档 `bs=64` 曲线） |
| **`Part A`**<br>方案 A 小批步数恢复 | `bridge_a/bs16/` | 24 | 30 | `small_sample_generalization/protocols/q{1..4}_*_sub{25,12p5}_s{2026,2027,2028}.toml`（`25%` + `12.5%`） | `SCM` / `["audio_ProtoKernelNet"]` | `batch_size = 16`、`predict_batch_size = 64`、`proto_bc_backbone = false`（纳入专题 05 同一冻结 `source_sha256`） |
| **`Part B1`**<br>方案 B 四档主表 | `main_matrix/` | 48 | 60 | `academic_baselines/protocols/q{1..4}_*_s{2026,2027,2028}.toml`（12 份 `100%`）+ `small_sample_generalization/protocols/q{1..4}_*_sub{50,25,12p5}_s{2026,2027,2028}.toml`（36 份 `50%/25%/12.5%`） | `SCM` / `["complex_ConformerProtoNet"]` | 完全继承源协议 `[training]`（`epochs = 100`、`batch_size = 64`、`predict_batch_size = 64`、`lr = 3e-4`、`val_split_mode = "periodic_blocked"`；4 个 `cproto_*` 开关全部保持默认 `true`） |
| **`Part B2`**<br>四组件 LOO 消融 | `ablation_loo/wo_striation/` | 24 | 30 | `100%`（12 份）+ `sub12p5` `12.5%`（12 份） | `SCM` / `["complex_ConformerProtoNet"]` | `batch_size = 64`，设置 `cproto_striation_branch = false`（剥离 Stage-0 条纹 Conformer 分支与连续原型探针） |
| **`Part B2`**<br>四组件 LOO 消融 | `ablation_loo/wo_contrast/` | 24 | 30 | 同上 24 份（`100%` + `12.5%`） | `SCM` / `["complex_ConformerProtoNet"]` | `batch_size = 64`，设置 `cproto_contrast_calibration = false`（关闭相干度门控保护对比度校准） |
| **`Part B2`**<br>四组件 LOO 消融 | `ablation_loo/wo_memrnc/` | 24 | 30 | 同上 24 份（`100%` + `12.5%`） | `SCM` / `["complex_ConformerProtoNet"]` | `batch_size = 64`，设置 `cproto_memory_rnc = false`（关闭步内原型动量刷新与全局 `Memory-RnC`，回退批内 `RnC`） |
| **`Part B2`**<br>四组件 LOO 消融 | `ablation_loo/wo_mstangent/` | 24 | 30 | 同上 24 份（`100%` + `12.5%`） | `SCM` / `["complex_ConformerProtoNet"]` | `batch_size = 64`，设置 `cproto_multiscale_tangent = false`（关闭多尺度核注意力与一阶切向线性外推） |
| **`Part B3`**<br>步数与 `2×2` 记忆对比析因 | `batch_factorial/full_bs16/` | 24 | 30 | `small_sample_generalization/protocols/q{1..4}_*_sub{25,12p5}_s{2026,2027,2028}.toml`（`25%` + `12.5%`） | `SCM` / `["complex_ConformerProtoNet"]` | `batch_size = 16`、`predict_batch_size = 64`，4 个 `cproto_*` 开关全 `true` |
| **`Part B3`**<br>步数与 `2×2` 记忆对比析因 | `batch_factorial/wo_memrnc_bs16/` | 12 | 15 | `small_sample_generalization/protocols/q{1..4}_*_sub12p5_s{2026,2027,2028}.toml`（`12.5%`） | `SCM` / `["complex_ConformerProtoNet"]` | `batch_size = 16`、`predict_batch_size = 64`，设置 `cproto_memory_rnc = false`（与 `Part B1/B2` 在 `12.5%` 闭合 `(In-Batch RnC vs Memory-RnC) × (bs=64 vs bs=16)` `2×2` 正交析因表） |
| **合计** | **9 个子目录** | **228** | **285** | — | — | 叠加专题 03（`509` 槽）与专题 04（`450` 槽），跨专题同索引审计规模达 **`1,244` 槽位** |

## 2. 零重生成 HDF5 数据缓存契约

- 全部 **228 份 TOML** 的 `[dataset]`、`[rbd]`、`[scm]` 表与对应源协议 `protocols/*.toml` **逐字节严格一致**：保持 `manual_dataset_variant_tag = ""`，不请求任何 `supplemental_features`。
- 对任意方法集（`None`、`["SCM"]`、`["RBD"]`、`["RBD", "SCM"]`），归一化后的 `generation_payload` 与源协议逐字节相等，在远端 `haiqin` 上 **100% 命中既有 `SCM` / `RBD` HDF5 特征缓存**，零耗时跳过重复数据生成（严禁附加 `--no-cache`）。
- 神经网络与同预算 `periodic_blocked GRNN` 严格共享保端点抽稀训练窗数：`Q1/Q5: 640 / 321 / 161 / 81`，`Q2/Q3: 560 / 281 / 141 / 71`，`Q4: 480 / 241 / 121 / 61`；测试集保持各象限全量窗口不变（`Q1=700, Q2=800, Q3=700, Q4=800, Q5=700`）。
- 全部 285 组专题 05 正式运行必须在同一通过 `quick` 与 `smoke` 门禁的冻结代码摘要（单一 `source_sha256`）下完成。

## 3. 调度命令模板

`Q1–Q4` 直接按预设默认 `[experiment]`（`SCM`）启动；`Q5`（`RBD` 窄带 `S1`，`before -> after`）遵循全仓惯例，通过 `--method RBD` 复用对应的 `q1_s1_before_*.toml`：

```bash
# 1) Part A — Bridge A 参考桥补齐与小批步数闭环
# Q1-Q4 (SCM):
./scripts/run.sh base_pack --config scripts/remote_workflow/presets/small_sample_generalization/topic05_waveguide_proto/bridge_a/bs64/q1_s1_before_sub50_s2026.toml
./scripts/run.sh base_pack --config scripts/remote_workflow/presets/small_sample_generalization/topic05_waveguide_proto/bridge_a/bs16/q1_s1_before_sub12p5_s2026.toml
# Q5 (RBD 复用 q1_s1_before_*.toml):
./scripts/run.sh base_pack --config scripts/remote_workflow/presets/small_sample_generalization/topic05_waveguide_proto/bridge_a/bs64/q1_s1_before_sub50_s2026.toml --method RBD --network audio_ProtoKernelNet
./scripts/run.sh base_pack --config scripts/remote_workflow/presets/small_sample_generalization/topic05_waveguide_proto/bridge_a/bs16/q1_s1_before_sub12p5_s2026.toml --method RBD --network audio_ProtoKernelNet

# 2) Part B1 — complex_ConformerProtoNet 四档全密度主表（batch_size = 64）
./scripts/run.sh base_pack --config scripts/remote_workflow/presets/small_sample_generalization/topic05_waveguide_proto/main_matrix/q1_s1_before_sub12p5_s2026.toml
./scripts/run.sh base_pack --config scripts/remote_workflow/presets/small_sample_generalization/topic05_waveguide_proto/main_matrix/q1_s1_before_sub12p5_s2026.toml --method RBD --network complex_ConformerProtoNet

# 3) Part B2 — complex_ConformerProtoNet 四组件 LOO 正交消融（100% 与 12.5%，batch_size = 64）
./scripts/run.sh base_pack --config scripts/remote_workflow/presets/small_sample_generalization/topic05_waveguide_proto/ablation_loo/wo_memrnc/q1_s1_before_sub12p5_s2026.toml
./scripts/run.sh base_pack --config scripts/remote_workflow/presets/small_sample_generalization/topic05_waveguide_proto/ablation_loo/wo_memrnc/q1_s1_before_sub12p5_s2026.toml --method RBD --network complex_ConformerProtoNet

# 4) Part B3 — 步数预算与 2×2 记忆对比析因（batch_size = 16）
./scripts/run.sh base_pack --config scripts/remote_workflow/presets/small_sample_generalization/topic05_waveguide_proto/batch_factorial/full_bs16/q1_s1_before_sub12p5_s2026.toml
./scripts/run.sh base_pack --config scripts/remote_workflow/presets/small_sample_generalization/topic05_waveguide_proto/batch_factorial/wo_memrnc_bs16/q1_s1_before_sub12p5_s2026.toml --method RBD --network complex_ConformerProtoNet

# 5) 纯标准库 1,244 槽位跨专题交付汇总与一致性门禁审计
python3 -B scripts/remote_workflow/topic05_waveguide_proto_summary.py \
    --ledger output/data/<topic05_dir>/ledger.json \
    --output-dir output/data/<topic05_dir>/summary
```
