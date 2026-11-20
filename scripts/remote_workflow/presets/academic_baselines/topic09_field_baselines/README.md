# 专题 09 冻结实验预设：`topic09_field_baselines`

本目录存放专题 09（领域代表性神经基线全密度 `bs=16` 对齐矩阵）的 **60 份冻结 TOML 预设**（共 **60 个远端运行 / 204 个训练槽位**）。历史 `review_20261109/` 预设与专题 06/07/08 预设均保持只读不动。

## 目录结构与规模

| 子目录 | 任务组 | 载体与模型 | 密度 × 种子 | TOML / 运行数 | 训练槽位数 |
|---|---|---|---|---:|---:|
| `task91_scm_bs16/q1/` | Task 9.1 (Q1) | `SCM`: `NiuFNN`, `ACA_Paper`, `LD_Paper`, `MTCL_Paper` | `f100/f050/f025/f012` × `2026/2027/2028` | 12 | 48 |
| `task91_scm_bs16/q2/` | Task 9.1 (Q2) | `SCM`: `NiuFNN`, `ACA_Paper`, `LD_Paper`, `MTCL_Paper` | `f100/f050/f025/f012` × `2026/2027/2028` | 12 | 48 |
| `task91_scm_bs16/q3/` | Task 9.1 (Q3) | `SCM`: `NiuFNN`, `ACA_Paper`, `LD_Paper`, `MTCL_Paper` | `f100/f050/f025/f012` × `2026/2027/2028` | 12 | 48 |
| `task91_scm_bs16/q4/` | Task 9.1 (Q4) | `SCM`: `NiuFNN`, `ACA_Paper`, `LD_Paper`, `MTCL_Paper` | `f100/f050/f025/f012` × `2026/2027/2028` | 12 | 48 |
| `task92_rbd_q5_bs16/` | Task 9.2 (Q5) | `RBD`: `NiuFNN`（`ACA_Paper`/`LD_Paper`/`MTCL_Paper` 为 `SCM_ONLY_MODELS`，硬 `n/a`） | `f100/f050/f025/f012` × `2026/2027/2028` | 12 | 12 |
| **合计** | **必需主线** | — | — | **60** | **204** |

## 8 文件缓存键与既有活体缓存零覆盖契约

- Task 9.1 设定 `manual_dataset_variant_tag = ""` 与 `supplemental_features = ["aca"]`（剔除不用于神经基线的 `pressure` 旁路张量），在 `haiqin` 活体 `datasets/SCM/` 中新建 4 组独立缓存键，与专题 07/08 既有 4 组不含 `aca` 的活体 SCM 缓存键严格互不冲突：
  - `Q1`（SCM, `aca`）：`1b5ce94c8440694b5a46fff55ee00f14eef504541657defbe7290c2c95326274`（严格区别于既有 `f698683363a60709e8b35f632cc4cafa912df9ddb7376acd3b622fb1492c5879`）
  - `Q2`（SCM, `aca`）：`45953aa538564c6ffc420e9f8987d1547eb102c7af147e6b92f4759c81a08387`（严格区别于既有 `22e7e86fb5f7ae88ac24d9bf61b25c3c3f5c423eeca5951be768bca1959a2ee2`）
  - `Q3`（SCM, `aca`）：`db53089a6756cb599325648aeeee845bd8fdc6f78a754bde7456d0b02d3b85fd`（严格区别于既有 `7d0756ce09ef89f5eec4ba3f57f400949cced41a975f9317bb4435aa8e61a11b`）
  - `Q4`（SCM, `aca`）：`5bce8eb4a954beeafd9454c189c9bc8b954f711830e8ab9d9d634a3a54e53439`（严格区别于既有 `2ba63a9ae9b01a191beef0826dc725e77189ab4e33a6f02f02b6e934e8c85877`）
- Task 9.2 沿用专题 06/07/08 `Q1/Q5` RBD 活体契约（无 `supplemental_features`），全部 `12/12` 运行精确命中既有活体 RBD 缓存键并要求 `data_generation == "SKIP"`：
  - `Q5`（RBD）：`58e8e1c3be535307fd7b3f2d9edf90a81d91f61362c5ce139839536ca0dcafbb`

## 两阶段派发规范

1. **Wave 1（双冒烟 + 首跑预热）**：依次单独执行 `task91_scm_bs16/q4/q4_f012_s2026.toml`（冒烟 1）、`task92_rbd_q5_bs16/q5_f012_s2026.toml`（冒烟 2），再依次执行 `q1_f012_s2026.toml`、`q2_f012_s2026.toml`、`q3_f012_s2026.toml`，逐一确认新 `aca` 缓存落盘且既有 4 组不含 `aca` SCM 活体缓存零变动。
2. **Wave 2（批量全跑）**：派发剩余 44 个 Task 9.1 运行与 11 个 Task 9.2 运行，强制验收 `55/55` `data_generation == "SKIP"`。
