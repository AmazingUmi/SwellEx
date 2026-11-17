# 专题 07 第一组 `4×2×4×2` 全矩阵 SOTA 补测预设集（`topic07_full_matrix`）

本目录存放专题 07 针对 **[`complex_BridgeProtoNet`](../../../../network_training/neural/models/complex_bridge_proto_net.py)**（`Full` 四开关全开、`batch_size = 16`、`epochs = 100`、`lr = 3e-4`、`val_split_mode = "periodic_blocked"`）的预注册全矩阵补测预设，共 **9 个分组子目录、108 份冻结 TOML、132 组运行槽位**，精确补齐第一组 `4（时频尺度） × 2（方向） × 4（样本密度） × 2（特征路线）` 矩阵中尚未覆盖的 **11 个新数据集（7 个 `RBD` + 4 个 `SCM`）**。

与 [专题 06 `main_bs16`](../topic06_bridge_sota/main_bs16/)（`48` 份 TOML、`60` 组槽位、覆盖 `5` 个已有数据集）联合后，构成零重复、全平衡的 **`16` 个核心数据集（`8 RBD + 8 SCM`）、`192` 组运行槽位（`4 × 2 × 4 × 2 × 3`）**。

---

## 1. 9 个预设分组目录（108 TOML / 132 槽位）与 11 个新增数据集对照

每个分组子目录均包含 `12` 份 TOML，覆盖 4 档保端点等距抽稀密度与 3 个随机种子（`<group>_{f100,f050,f025,f012}_s{2026,2027,2028}.toml`）：

- 密度标签与步长映射：`f100` 对应 `100%`（省略 `training.train_subsample_stride` 与 `grnn.reference_subsample_stride`，等效步长 `1`）；`f050` / `f025` / `f012` 分别设置 `train_subsample_stride = reference_subsample_stride = 2 / 4 / 8`（对应 `50%` / `25%` / `12.5%`）。
- 验证防泄漏间隔：`s1`（`1s` 单帧）统一设置 `val_gap_s = 1.0`；`s9`（`9s` 长窗或 `17` 快拍合成窗）统一设置 `val_gap_s = 9.0`。

| 分组子目录 | TOML 数 | 槽位数 | 默认 `methods` | 频点模式 (`frequency_selection_modes`) | 窗长 / 步长 (`dur / step`) | `train_side` | `[scm]` `(ns, ov, norm_floor)` | `val_gap_s` | 对应新增数据集（共 11 个） |
| :--- | :---: | :---: | :--- | :--- | :---: | :---: | :---: | :---: | :--- |
| `f22_s1_after_rbd/` | 12 | 12 | `["RBD"]` | `["deep", "shallow"]`（22 频） | `1.0s / 1.0s` | `"after"` | `(1, 0, 1e-12)` | `1.0` | `RBD #1`: `(RBD, f22_s1, after)` |
| `f64_s1_before/` | 12 | 24 | `["RBD", "SCM"]` | `["mel"]`（64 频） | `1.0s / 1.0s` | `"before"` | `(1, 0, 1e-12)` | `1.0` | `RBD #2`: `(RBD, f64_s1, before)`<br>`SCM #1`: `(SCM, f64_s1, before)` |
| `f64_s1_after/` | 12 | 24 | `["RBD", "SCM"]` | `["mel"]`（64 频） | `1.0s / 1.0s` | `"after"` | `(1, 0, 1e-12)` | `1.0` | `RBD #3`: `(RBD, f64_s1, after)`<br>`SCM #2`: `(SCM, f64_s1, after)` |
| `f22_s9_before_scm/` | 12 | 12 | `["SCM"]` | `["deep", "shallow"]`（22 频） | `1.0s / 0.5s` | `"before"` | `(17, 15, 1e-12)` | `9.0` | `SCM #3`: `(SCM, f22_s9, before)` |
| `f22_s9_after_scm/` | 12 | 12 | `["SCM"]` | `["deep", "shallow"]`（22 频） | `1.0s / 0.5s` | `"after"` | `(17, 15, 1e-12)` | `9.0` | `SCM #4`: `(SCM, f22_s9, after)` |
| `f22_s9_before_rbd/` | 12 | 12 | `["RBD"]` | `["deep", "shallow"]`（22 频） | `9.0s / 1.0s` | `"before"` | `(1, 0, 1e-12)` | `9.0` | `RBD #4`: `(RBD, f22_s9, before)` |
| `f22_s9_after_rbd/` | 12 | 12 | `["RBD"]` | `["deep", "shallow"]`（22 频） | `9.0s / 1.0s` | `"after"` | `(1, 0, 1e-12)` | `9.0` | `RBD #5`: `(RBD, f22_s9, after)` |
| `f64_s9_before_rbd/` | 12 | 12 | `["RBD"]` | `["mel"]`（64 频） | `9.0s / 1.0s` | `"before"` | `(1, 0, 1e-12)` | `9.0` | `RBD #6`: `(RBD, f64_s9, before)` |
| `f64_s9_after_rbd/` | 12 | 12 | `["RBD"]` | `["mel"]`（64 频） | `9.0s / 1.0s` | `"after"` | `(1, 0, 1e-12)` | `9.0` | `RBD #7`: `(RBD, f64_s9, after)` |
| **合计（专题 07 补测）** | **108** | **132** | — | — | — | — | — | — | **11 个新数据集（7 `RBD` + 4 `SCM`）** |

---

## 2. `RBD` 9s 相干长窗 FFT 与 `SCM` 9s 非相干多快拍契约说明

1. **物理机制区分（须在汇报中显式披露）**：
   - **`SCM` 9s 多帧**（`segment_duration_s = 1.0, segment_step_s = 0.5, num_snapshots_per_segment = 17, snapshot_overlap_count = 15`）：先对每个 `1s` 快拍做 `1500` 点 Hann 加窗 FFT（频率分辨率 $\Delta f = 1\text{ Hz}$），再对连续 `17` 个快拍的单位范数复声压外积做非相干平均，核心增益来自**跨快拍方差抑制**。
   - **`RBD` 9s 长窗**（`segment_duration_s = 9.0, segment_step_s = 1.0`）：单窗采样点数为 $9.0 \times 1500 = 13500$ 点，单侧 Hann 加窗 FFT 频率步长为 $\Delta f = 1/9\text{ Hz}$；`select_frequency_bins` 将各目标中心频率（`deep+shallow` 22 频或 `mel64` 64 频）匹配到唯一最近 FFT bin，输出张量维度仍保持 `[N, 21, 22, 2]` / `[N, 21, 64, 2]`，核心增益来自**相干积分与更窄频率分辨率**。
2. **逐窗时间中心与步长严格对齐**：
   - `RBD` 9s 长窗起止 `[0, 9], [1, 10], ...` 的窗口中心为 `4.5s, 5.5s, ...`，步长 `1.0s`；
   - `SCM` 9s 合成窗（`17` 个 `1s` 窗以 `0.5s` 滑移，跨距 `(17-1)*0.5 + 1.0 = 9.0s`，外推步长 `(17-15)*0.5 = 1.0s`）起止同样为 `[0, 9], [1, 10], ...`，中心 `4.5s, 5.5s, ...`；
   - 两者因此享有完全一致的时间坐标、样本池规模（`before`: `800 / 700`、`after`: `700 / 800`）与 `periodic_blocked` 实际训练窗口数（`before s9: 560/281/141/71`；`after s9: 480/241/121/61`）。
3. **拆单路 TOML 的原因**：单个 TOML 仅能声明一组 `[dataset]` `segment_duration_s` / `segment_step_s`，故 `s9` 尺度的 `RBD`（`dur=9.0, step=1.0`）与 `SCM`（`dur=1.0, step=0.5, ns=17, ov=15`）分别置于独立目录（`*_rbd/` 与 `*_scm/`），而 `s1` 尺度下参数完全一致，可由 `f64_s1_{before,after}/` 单份 TOML 双路合跑。

---

## 3. 与专题 06 `main_bs16` 联合形成 192 平衡槽位

| 尺度 × 方向 | `SCM` 来源（`4×3 = 12` 槽/格） | `RBD` 来源（`4×3 = 12` 槽/格） | 小计 |
| :--- | :--- | :--- | :---: |
| `f22_s1` × `before` | 专题 06 [`main_bs16/q1_*`](../topic06_bridge_sota/main_bs16/)（复用 `12`） | 专题 06 [`main_bs16/q1_*`](../topic06_bridge_sota/main_bs16/)（复用 `12`） | 24 |
| `f22_s1` × `after` | 专题 06 [`main_bs16/q2_*`](../topic06_bridge_sota/main_bs16/)（复用 `12`） | 专题 07 `f22_s1_after_rbd/`（补测 `12`） | 24 |
| `f64_s1` × `before` | 专题 07 `f64_s1_before/`（补测 `12`） | 专题 07 `f64_s1_before/`（补测 `12`） | 24 |
| `f64_s1` × `after` | 专题 07 `f64_s1_after/`（补测 `12`） | 专题 07 `f64_s1_after/`（补测 `12`） | 24 |
| `f22_s9` × `before` | 专题 07 `f22_s9_before_scm/`（补测 `12`） | 专题 07 `f22_s9_before_rbd/`（补测 `12`） | 24 |
| `f22_s9` × `after` | 专题 07 `f22_s9_after_scm/`（补测 `12`） | 专题 07 `f22_s9_after_rbd/`（补测 `12`） | 24 |
| `f64_s9` × `before` | 专题 06 [`main_bs16/q3_*`](../topic06_bridge_sota/main_bs16/)（复用 `12`） | 专题 07 `f64_s9_before_rbd/`（补测 `12`） | 24 |
| `f64_s9` × `after` | 专题 06 [`main_bs16/q4_*`](../topic06_bridge_sota/main_bs16/)（复用 `12`） | 专题 07 `f64_s9_after_rbd/`（补测 `12`） | 24 |
| **总计** | **`96`（复用 `48` + 补测 `48`）** | **`96`（复用 `12` + 补测 `84`）** | **192（16 数据集）** |

所有 11 个新数据集与专题 06 `main_bs16` 的 5 个既有数据集在 `(method, normalized_dataset_config, normalized_estimator_config)` 空间完全正交、零重叠。

---

## 4. 远端调度说明（严禁附加 `--no-cache`）

全部 `108` 份预设必须在完成 [专题 07](../../../../../doc/report/07-full-matrix-bridge-proto-report.md) Phase 1 缓存键收紧与 `quick`/`smoke` 双门禁后，在同一冻结 `source_sha256` 下按组派发；同一数据集下的 12 份运行（4 密度 × 3 种子）首次生成后其余 11 次全部命中 `haiqin` 唯一 HDF5 缓存：

```bash
# 示例：双路 f64_s1 与单路 s9 补测
./scripts/run.sh base_pack --config scripts/remote_workflow/presets/small_sample_generalization/topic07_full_matrix/f64_s1_before/f64_s1_before_f100_s2026.toml
./scripts/run.sh base_pack --config scripts/remote_workflow/presets/small_sample_generalization/topic07_full_matrix/f22_s9_before_scm/f22_s9_before_scm_f050_s2026.toml
./scripts/run.sh base_pack --config scripts/remote_workflow/presets/small_sample_generalization/topic07_full_matrix/f22_s9_before_rbd/f22_s9_before_rbd_f025_s2027.toml
./scripts/run.sh base_pack --config scripts/remote_workflow/presets/small_sample_generalization/topic07_full_matrix/f64_s9_after_rbd/f64_s9_after_rbd_f012_s2028.toml
```
