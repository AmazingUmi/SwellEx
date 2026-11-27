# 专题 10 冻结预设与计划：`topic10_complete_sparse`

本目录存放专题 10（完整领域方法跨密度对齐基准与 `CPK-Net` 同窗补跑）的冻结预设与 JSON 计划：

| 子目录 | 角色 | 文件数 | 说明 |
|---|---|---:|---|
| `cpk_aligned_toml/` | `CPK-Net` `Q1/Q2` 严格同窗对齐（`val_gap_s = 2.0`） | 24 | `SCM` / `complex_BridgeProtoNet` / `bs=16` / `4 密度 × 3 种子`（Wave 1 端点 12 + Wave 2 中间档 12） |
| `nativeq_gate_plans/` | Wave 0 Native-Q 稀疏门禁计划 | 3 | `ACA_Author` / `LD_Paper` / `MTCL_Paper` 在 `Q4 @ 12.5% (stride=8, N_train=61)` 单轮门禁 |
| `nativeq_formal_plans/` | Wave 1 + Wave 2 Native-Q 正式计划 | 108 | `3 模型 × Q1–Q4 × stride {2,4,8} × 3 种子`（Wave 1 `stride=8` 36 份 + Wave 2 `stride=2/4` 72 份） |

## 零重生成缓存与资产绑定

- `Q1` 活体 SCM 缓存键：`f698683363a60709e8b35f632cc4cafa912df9ddb7376acd3b622fb1492c5879`（全部 12 份 Q1 TOML 强制 `data_generation == SKIP`）
- `Q2` 活体 SCM 缓存键：`22e7e86fb5f7ae88ac24d9bf61b25c3c3f5c423eeca5951be768bca1959a2ee2`（全部 12 份 Q2 TOML 强制 `data_generation == SKIP`）
- Native-Q 迁移准备清单：`/mnt/SDD/project/SwellEx_validation/datasets/paper_studies/native_q/v1/manifest.json`（SHA256 `c80e5186cd75468115a28475e1c43ad295cc471a164801b824a27ab3f479ed22`）
- `LD_Paper` 仿真源权重：`20261109T050111Z-base-full-SCM-LD_Paper-97bcf12b`（`f7eac123...`）
- `MTCL_Paper` 仿真源权重：`20261109T022017Z-base-full-SCM-MTCL_Paper-deb220c0`（`23a62609...`）
- `ACA_Author`：`warm_start = null`（逐格从头训练）

## Wave 0 Native-Q 门禁锚点

| 模型 | Gate Run ID | Report SHA256 |
|---|---|---|
| `ACA_Author` | `20261126T183140Z-base-full-SCM-ACA_Author-85a78850` | `03f49e76f4892be39933021eec8269f41828609ac7c2b05029a1c190eba31ca4` |
| `LD_Paper` | `20261126T183128Z-base-full-SCM-LD_Paper-9fe50934` | `998647416304cbee6bca6601e5899d28ae4cb1d54572166f2329fdcad6d572b6` |
| `MTCL_Paper` | `20261126T183115Z-base-full-SCM-MTCL_Paper-1624202e` | `f99dda4b12baa7fb11fd4553151005f5a737e1a98ee15478cb4555626e6c90f4` |
