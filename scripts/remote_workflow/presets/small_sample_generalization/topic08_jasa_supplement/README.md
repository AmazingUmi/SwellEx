# 专题 08 JASA 投稿补强与析因闭环预设集（`topic08_jasa_supplement`）

本目录存放专题 08 的预注册 GPU 补充实验预设（共 **3 大任务、10 个叶目录、216 份冻结 TOML、270 个运行槽位**，实证结果与机理分析详见 [`doc/report/08-jasa-supplemental-mechanisms-report.md`](../../../../../doc/report/08-jasa-supplemental-mechanisms-report.md)）。全部预设在不改动任何既有冻结协议、`complex_bridge_proto_net.py` 与 `8` 个核心生成源码的前提下，补齐 `25% BatchRenorm × BatchSize` 2×2 交互单元（Task 8.1）、`bs=16` 高密度对比基线对齐（Task 8.2 Core/Ext）以及 `bs=16` 下四组件对称 LOO 消融（Task 8.3 Tier 2A/2B）。

---

## 1. 目录结构与 `216` TOML / `270` 运行槽位清单

- **象限与默认 `methods`**：每个叶目录按 `q{1..4}_<density>_s{2026,2027,2028}.toml` 命名；`q1_*` 声明 `methods = ["RBD", "SCM"]`（对应 `Q5` + `Q1` 共 `2` 槽位），`q2_*`/`q3_*`/`q4_*` 声明 `methods = ["SCM"]`（各 `1` 槽位），故每 `12` 份 TOML（`4` 象限 × `3` 种子）对应 **`15` 个运行槽位**。
- **密度与抽稀步长**：`f100` 对应 `100%`（省略 `training.train_subsample_stride` 与 `grnn.reference_subsample_stride`，等效步长 `1`）；`f050` / `f025` / `f012` 分别显式设置 `train_subsample_stride = reference_subsample_stride = 2 / 4 / 8`（对应 `50%` / `25%` / `12.5%`）。
- **验证防泄漏间隔**：`q1`/`q2`（`1s` 单帧）统一设置 `val_gap_s = 1.0`；`q3`/`q4`（`17×1s` 多快拍合成窗）统一设置 `val_gap_s = 9.0`。

| 任务分层 | 叶目录 | TOML 数 | 槽位数 | 密度 | 网络架构 (`networks`) | `batch_size` / `predict_batch_size` | `[training]` 开关约定 |
| :--- | :--- | :---: | :---: | :--- | :--- | :---: | :--- |
| **Task 8.1** | `task81_renorm_25pct_bs64/` | `12` | `15` | `f025` | `complex_BridgeProtoNet` | `64 / 64` | `bproto_radial_clean = true`、`bproto_striation_product = true`、`bproto_hybrid_ld_readout = true`、`bproto_batch_renorm = false` |
| **Task 8.2 Core** | `task82_bs16_dense_baselines/core/complex_freq_conformer_ld/` | `24` | `30` | `f100`, `f050` | `complex_FreqConformer_LD` | `16 / 64` | 无 `bproto_*` / `cproto_*` / `proto_*` 开关 |
| **Task 8.2 Core** | `task82_bs16_dense_baselines/core/bridge_a/` | `24` | `30` | `f100`, `f050` | `audio_ProtoKernelNet` | `16 / 64` | `proto_bc_backbone = false`（与 `topic05_waveguide_proto/bridge_a/` 一致，省略其余 `proto_*`） |
| **Task 8.2 Ext** | `task82_bs16_dense_baselines/ext/audio_proto_kernel_net/` | `24` | `30` | `f100`, `f050` | `audio_ProtoKernelNet` | `16 / 64` | Full 默认全开（与 `topic04_audio_fewshot/` 一致，省略 `proto_*`） |
| **Task 8.2 Ext** | `task82_bs16_dense_baselines/ext/complex_conformer_proto_net/` | `24` | `30` | `f100`, `f050` | `complex_ConformerProtoNet` | `16 / 64` | Full 默认全开（与 `topic05_waveguide_proto/` 一致，省略 `cproto_*`） |
| **Task 8.2 Ext** | `task82_bs16_dense_baselines/ext/complex_freq_resnet/` | `24` | `30` | `f100`, `f050` | `complex_FreqResNet` | `16 / 64` | 无 `bproto_*` / `cproto_*` / `proto_*` 开关 |
| **Task 8.3 Tier 2A** | `task83_bs16_loo_symmetry/tier2a_wo_radial_clean/` | `24` | `30` | `f100`, `f012` | `complex_BridgeProtoNet` | `16 / 64` | `bproto_radial_clean = false`，其余 3 个 `bproto_*` 为 `true` |
| **Task 8.3 Tier 2B** | `task83_bs16_loo_symmetry/tier2b_remaining_loo/wo_striation_product/` | `24` | `30` | `f100`, `f012` | `complex_BridgeProtoNet` | `16 / 64` | `bproto_striation_product = false`，其余 3 个 `bproto_*` 为 `true` |
| **Task 8.3 Tier 2B** | `task83_bs16_loo_symmetry/tier2b_remaining_loo/wo_hybrid_ld/` | `24` | `30` | `f100`, `f012` | `complex_BridgeProtoNet` | `16 / 64` | `bproto_hybrid_ld_readout = false`，其余 3 个 `bproto_*` 为 `true` |
| **Task 8.3 Tier 2B** | `task83_bs16_loo_symmetry/tier2b_remaining_loo/wo_batch_renorm/` | `12` | `15` | `f100` | `complex_BridgeProtoNet` | `16 / 64` | `bproto_batch_renorm = false`，其余 3 个 `bproto_*` 为 `true`（`f025`/`f012` 已在 `topic06_bridge_sota/renorm_factorial/` 完成） |
| **合计** | **10 个叶目录** | **216** | **270** | — | — | — | `Task 8.1 (15)` + `Task 8.2 (60+90)` + `Task 8.3 (30+75)` = **`270` 槽位** |

---

## 2. 100% `8` 文件缓存命中契约（零 HDF5 重生成）

全部 `216` 份 TOML 的 `[dataset]`、`[rbd]`、`[scm]` 表与 `topic06_bridge_sota` 逐字段一致，不请求 `supplemental_features` 且保持 `manual_dataset_variant_tag = ""`。在远端 `haiqin` 上必须 **100% 命中专题 07 重键后的 `5` 个活体 `8` 文件 `method_cache_key`**（`data_generation: SKIP`，**严禁附加 `--no-cache`**）：

- `Q1`（`q1` × `SCM`）：`f698683363a60709e8b35f632cc4cafa912df9ddb7376acd3b622fb1492c5879`
- `Q2`（`q2` × `SCM`）：`22e7e86fb5f7ae88ac24d9bf61b25c3c3f5c423eeca5951be768bca1959a2ee2`
- `Q3`（`q3` × `SCM`）：`7d0756ce09ef89f5eec4ba3f57f400949cced41a975f9317bb4435aa8e61a11b`
- `Q4`（`q4` × `SCM`）：`2ba63a9ae9b01a191beef0826dc725e77189ab4e33a6f02f02b6e934e8c85877`
- `Q5`（`q1` × `RBD`）：`58e8e1c3be535307fd7b3f2d9edf90a81d91f61362c5ce139839536ca0dcafbb`

---

## 3. 远端调度规则与单路拆分约定

- 对 **`q1_*`** 预设（默认 `methods = ["RBD", "SCM"]`），推荐在派发时显式按 **`--method SCM`**（产出 `Q1`）与 **`--method RBD`**（产出 `Q5`）拆分为单路独立执行，保持单路 `run_id` 粒度一致且便于断点续跑；对 **`q2_*`–`q4_*`** 直接省略 `--method` 即可（默认 `["SCM"]`）。

```bash
# Task 8.1 — 25% w/o BatchRenorm (bs=64), q1 拆单路示例 + q4 示例
./scripts/run.sh base_pack --config scripts/remote_workflow/presets/small_sample_generalization/topic08_jasa_supplement/task81_renorm_25pct_bs64/q1_f025_s2026.toml --method SCM
./scripts/run.sh base_pack --config scripts/remote_workflow/presets/small_sample_generalization/topic08_jasa_supplement/task81_renorm_25pct_bs64/q1_f025_s2026.toml --method RBD
./scripts/run.sh base_pack --config scripts/remote_workflow/presets/small_sample_generalization/topic08_jasa_supplement/task81_renorm_25pct_bs64/q4_f025_s2026.toml

# Task 8.2 Core — bs=16 高密度基线示例
./scripts/run.sh base_pack --config scripts/remote_workflow/presets/small_sample_generalization/topic08_jasa_supplement/task82_bs16_dense_baselines/core/complex_freq_conformer_ld/q1_f100_s2026.toml --method SCM
./scripts/run.sh base_pack --config scripts/remote_workflow/presets/small_sample_generalization/topic08_jasa_supplement/task82_bs16_dense_baselines/core/complex_freq_conformer_ld/q1_f100_s2026.toml --method RBD
./scripts/run.sh base_pack --config scripts/remote_workflow/presets/small_sample_generalization/topic08_jasa_supplement/task82_bs16_dense_baselines/core/bridge_a/q3_f050_s2026.toml

# Task 8.3 Tier 2A / 2B — bs=16 对称 LOO 示例
./scripts/run.sh base_pack --config scripts/remote_workflow/presets/small_sample_generalization/topic08_jasa_supplement/task83_bs16_loo_symmetry/tier2a_wo_radial_clean/q1_f012_s2026.toml --method SCM
./scripts/run.sh base_pack --config scripts/remote_workflow/presets/small_sample_generalization/topic08_jasa_supplement/task83_bs16_loo_symmetry/tier2a_wo_radial_clean/q1_f012_s2026.toml --method RBD
./scripts/run.sh base_pack --config scripts/remote_workflow/presets/small_sample_generalization/topic08_jasa_supplement/task83_bs16_loo_symmetry/tier2b_remaining_loo/wo_batch_renorm/q4_f100_s2026.toml

# 本地纯标准库全量校验（216 TOMLs / 270 slots / 5 组 Q1-Q5 缓存键不变量）
python3 -B -m unittest scripts/remote_workflow/tests/test_topic08_presets.py
```
