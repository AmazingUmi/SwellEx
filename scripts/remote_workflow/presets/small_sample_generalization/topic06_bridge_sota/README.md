# 专题 06 以 Bridge A 为基座的全密度与全象限 SOTA 预设集（`topic06_bridge_sota`）

本目录存放专题 06 的预注册实验预设（共 **4 大分部、7 个叶目录、216 份冻结 TOML**，对应 `Q1–Q5` 共 **270 组运行槽位**）。全部预设在不改动任何既有冻结协议（`presets/academic_baselines/protocols/*.toml`、`presets/small_sample_generalization/protocols/*.toml`、`topic04_audio_fewshot/` 与 `topic05_waveguide_proto/`）的前提下，围绕新一代波导桥接原型融合架构 **[`complex_BridgeProtoNet`](../../../../network_training/neural/models/complex_bridge_proto_net.py)** 系统检验标准批全满贯 SOTA（H1）、小批全密度步数恢复与批无关稳健性（H2）、四组件 Leave-One-Out 因果归因（H3）以及 `BatchRenorm × BatchSize` 尾批统计噪声机理闭环（H4）。

## 1. 四部分层目录与 216 TOML / 270 运行槽位对照

| 分部 | 子目录 | TOML 数 | 运行槽位数（含 `Q5`） | 象限 × 密度 (`f100,f050,f025,f012`) × 种子 (`2026,2027,2028`) | 默认 `[experiment]` 范围 | `[training]` 关键设定（显式声明 4 个 `bproto_*` 布尔开关） |
| :--- | :--- | :---: | :---: | :--- | :--- | :--- |
| **`Part A1`**<br>`bs=64` 四档全密度主表 | `main_bs64/` | 48 | 60 | `q{1..4}_f{100,050,025,012}_s{2026,2027,2028}.toml` | `q1`: `["RBD", "SCM"]`（产出 `Q1` 与 `Q5`）<br>`q2..q4`: `["SCM"]`<br>模型: `["complex_BridgeProtoNet"]` | `epochs = 100`、`batch_size = 64`、`predict_batch_size = 64`、`lr = 3e-4`、`val_split_mode = "periodic_blocked"`；`bproto_radial_clean = true`、`bproto_striation_product = true`、`bproto_hybrid_ld_readout = true`、`bproto_batch_renorm = true` |
| **`Part A2`**<br>`bs=16` 四档步数恢复主表 | `main_bs16/` | 48 | 60 | `q{1..4}_f{100,050,025,012}_s{2026,2027,2028}.toml` | 同上 | `batch_size = 16`、`predict_batch_size = 64`，4 个 `bproto_*` 开关全 `true` |
| **`Part B`**<br>四组件 LOO 正交消融 | `ablation_loo/wo_radial_clean/` | 24 | 30 | `q{1..4}_f{100,012}_s{2026,2027,2028}.toml`（`100%` + `12.5%`） | 同上 | `batch_size = 64`，设置 `bproto_radial_clean = false`，其余 3 个开关 `true`（剥离干净支持集同步与径向对数声压级核） |
| **`Part B`**<br>四组件 LOO 正交消融 | `ablation_loo/wo_striation_product/` | 24 | 30 | 同上 24 份（`100%` + `12.5%`） | 同上 | `batch_size = 64`，设置 `bproto_striation_product = false`，其余 3 个开关 `true`（剥离幂律对比度校准与 Stage-1 双流条纹乘积核） |
| **`Part B`**<br>四组件 LOO 正交消融 | `ablation_loo/wo_hybrid_ld/` | 24 | 30 | 同上 24 份（`100%` + `12.5%`） | 同上 | `batch_size = 64`，设置 `bproto_hybrid_ld_readout = false`，其余 3 个开关 `true`（关闭支持度自适应 `Proto + LD` 协同双读出） |
| **`Part B`**<br>四组件 LOO 正交消融 | `ablation_loo/wo_batch_renorm/` | 24 | 30 | 同上 24 份（`100%` + `12.5%`） | 同上 | `batch_size = 64`，设置 `bproto_batch_renorm = false`，其余 3 个开关 `true`（回退标准 `ComplexBatchNorm2d`） |
| **`Part C`**<br>`BatchRenorm × BatchSize` 析因 | `renorm_factorial/` | 24 | 30 | `q{1..4}_f{025,012}_s{2026,2027,2028}.toml`（`25%` + `12.5%`） | 同上 | `batch_size = 16`、`predict_batch_size = 64`，设置 `bproto_batch_renorm = false`，其余 3 个开关 `true`（与 `Part A1/A2/B` 在 `25%` 与 `12.5%` 闭合 `(BatchRenorm vs BatchNorm) × (bs=64 vs bs=16)` `2×2` 正交析因表） |
| **合计** | **7 个叶目录** | **216** | **270** | — | — | 叠加专题 03（`509` 槽）、专题 04（`450` 槽）与专题 05（`285` 槽），跨专题同索引审计总规模达 **`1,514` 槽位** |

## 2. 零重生成 HDF5 数据缓存契约

- 全部 **216 份 TOML** 的 `[dataset]`、`[rbd]`、`[scm]` 表与 `topic05_waveguide_proto/main_matrix/` 对应源协议 **逐字节严格一致**：保持 `manual_dataset_variant_tag = ""`，不请求任何 `supplemental_features`。
- 密度标签映射：`f100` 对应 `100%`（`stride = 1`），`f050` 对应 `50%`（`train_subsample_stride = 2`），`f025` 对应 `25%`（`train_subsample_stride = 4`），`f012` 对应 `12.5%`（`train_subsample_stride = 8`）。
- `q1_*` 默认声明 `methods = ["RBD", "SCM"]`，单次调度即可同时完成 `Q1 (SCM)` 与 `Q5 (RBD)` 双槽位训练与预测（亦可通过 `--method SCM` 或 `--method RBD` 独立运行单路）；对任意方法子集，归一化后的 `generation_payload` 与源协议逐字节相等，在远端 `haiqin` 上 **100% 命中既有 `SCM` / `RBD` HDF5 特征缓存**（严禁附加 `--no-cache`）。
- 神经网络与同预算 `periodic_blocked GRNN` 严格共享保端点抽稀训练窗数：`Q1/Q5: 640 / 321 / 161 / 81`，`Q2/Q3: 560 / 281 / 141 / 71`，`Q4: 480 / 241 / 121 / 61`；测试集保持各象限全量窗口不变（`Q1=700, Q2=800, Q3=700, Q4=800, Q5=700`）。
- 全部 270 组专题 06 正式运行槽位必须在同一通过 `quick` 与 `smoke` 门禁的冻结代码摘要（单一 `source_sha256`）下完成。

## 3. 调度命令模板

```bash
# 1) Part A1 — complex_BridgeProtoNet 标准批 (batch_size = 64) 四档全密度主表
# q1 同时产出 Q1 (SCM) 与 Q5 (RBD)：
./scripts/run.sh base_pack --config scripts/remote_workflow/presets/small_sample_generalization/topic06_bridge_sota/main_bs64/q1_f100_s2026.toml
# q2-q4 产出对应 SCM 象限：
./scripts/run.sh base_pack --config scripts/remote_workflow/presets/small_sample_generalization/topic06_bridge_sota/main_bs64/q2_f012_s2026.toml

# 2) Part A2 — complex_BridgeProtoNet 小批步数恢复 (batch_size = 16) 四档全密度主表
./scripts/run.sh base_pack --config scripts/remote_workflow/presets/small_sample_generalization/topic06_bridge_sota/main_bs16/q1_f012_s2026.toml
./scripts/run.sh base_pack --config scripts/remote_workflow/presets/small_sample_generalization/topic06_bridge_sota/main_bs16/q4_f025_s2026.toml

# 3) Part B — 四组件 Leave-One-Out 正交因果消融（100% 与 12.5%，batch_size = 64）
./scripts/run.sh base_pack --config scripts/remote_workflow/presets/small_sample_generalization/topic06_bridge_sota/ablation_loo/wo_radial_clean/q1_f012_s2026.toml
./scripts/run.sh base_pack --config scripts/remote_workflow/presets/small_sample_generalization/topic06_bridge_sota/ablation_loo/wo_striation_product/q2_f100_s2026.toml
./scripts/run.sh base_pack --config scripts/remote_workflow/presets/small_sample_generalization/topic06_bridge_sota/ablation_loo/wo_hybrid_ld/q4_f100_s2026.toml
./scripts/run.sh base_pack --config scripts/remote_workflow/presets/small_sample_generalization/topic06_bridge_sota/ablation_loo/wo_batch_renorm/q1_f012_s2026.toml

# 4) Part C — BatchRenorm × BatchSize 2×2 正交析因（25% 与 12.5%，batch_size = 16，bproto_batch_renorm = false）
./scripts/run.sh base_pack --config scripts/remote_workflow/presets/small_sample_generalization/topic06_bridge_sota/renorm_factorial/q1_f012_s2026.toml

# 5) 纯标准库 1,514 槽位跨专题交付汇总与一致性门禁审计
python3 -B scripts/remote_workflow/topic06_bridge_sota_summary.py \
    --ledger output/data/topic06-bridge-sota-summary/ledger.json \
    --output-dir output/data/topic06-bridge-sota-summary
```
