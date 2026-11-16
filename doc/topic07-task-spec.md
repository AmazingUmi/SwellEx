# 专题 07 研发任务书：三大组数据集体系重构、缓存去重清理与 SOTA 模型（`complex_BridgeProtoNet`）`4×2×4×2` 全矩阵补测

> **文档状态**：**待执行（优先实施的基础建设任务：先完成工程与数据底座重构及门禁核验，再执行 `132` 槽位补测）**
> **承接基线**：专题 06 确立的全密度综合 SOTA 模型 [`complex_BridgeProtoNet`](../scripts/network_training/neural/models/complex_bridge_proto_net.py)（`Full` 四开关全开，`168,084` `SCM` / `167,844` `RBD` 参数，推荐配置 `batch_size = 16`, `epochs = 100`, `lr = 3e-4`, `val_split_mode = "periodic_blocked"`），以及对 `haiqin`（`/mnt/SDD/project/SwellEx_validation`）的只读盘点现状。
> **核心原则**：**历史 1,514 槽位冻结账本、归档配置与专题 06 已训检查点只读保留不删除**（为后续[专题 08 证据补做与重新设计](topic08-task-spec.md)留存检查点与 `Q1–Q5` 缓存底座）；先完成三大组数据集划分、命名、路径与缓存键重构，再补齐第一组 `4×2×4×2` 缺失的 `11` 个数据集并仅对缺失条件补测 `complex_BridgeProtoNet`。

---

## 1. 背景与远端数据盘点诊断

经 2026-11-17 对 `haiqin` 工作区 `/mnt/SDD/project/SwellEx_validation` 实测盘点（`/dev/nvme0n1p1` 已用 `901G / 1.8T`）：

1. **数据集缓存重复严重（`datasets/` 共 `25.22 GiB`，100 个目录）**：
   - 包含 `12` 个早期顶层哈希目录（`2.41 GiB`，10 月 9–16 日遗留）以及 `RBD/` 4 组、`SCM/` 15 组同名数据集的多副本（共 `57` 个目录、占 `20.65 GiB`，其中**多余副本浪费 `11.57 GiB`**）。
   - **直接根因**（见 [worker.py](../scripts/remote_workflow/worker.py#L294-L335)）：`method_identities` 将 `scripts/remote_workflow/validation/*.py`（含 `quick.py`、`review_parity.py`）和 `scripts/data_processing/*.py`（含无关的 `*_study.py`）全部纳入数据集缓存键哈希。每当新增模型或调整校验单测，即使数据生成配置与特征公式零改动，缓存键也会全量失效并重生成一模一样的数据集（抽检 `3.62 GiB` 副本，数组维度与采样字节均完全一致）。
2. **第一组正交因子尚不完备**：
   - 现有 `Q1–Q5` 仅覆盖 `SCM` 的 `(22频点单帧 正/反)`、` (64频点多帧 正/反)` 与 `RBD` 的 `(22频点单帧 正)`，**把“频点数（22 vs 64）”与“时间窗/快拍（单帧 vs 9s 多帧）”耦合在了一起**，且 `RBD` 缺少反向与其余 3 种尺度对照。
3. **第三组独立论文方法数据散乱**：
   - `.h5` 数据散落在 `runs/<run_id>/study/data/`（`63.22 GiB`，内含 82 个未硬链接 `.h5` 文件共 `51.25 GiB`）、`audits/`（`6.67 GiB`）与 `studies/`（`0.33 GiB`），且命名混用 `S5-fit.h5` / `target.h5` / `bank.h5` / `source.h5`，数据资产与一次性训练 `run` 强绑定，导致无法安全清理旧 `runs/`。

---

## 2. 三大组数据集全局划分与命名/路径规范

按照功能定位、物理契约与生命周期，将全部数据集正式固化为三大组：

| 组别 | 定位与生命周期 | 远端统一根路径（`/mnt/SDD/project/SwellEx_validation/` 下） | 处理策略 |
|---|---|---|---|
| **第一组：`group1_main`** | 当前及后续主线可控正交实验矩阵（`4×2×4×2`） | `datasets/{RBD,SCM}/<cache_key>/`（由精简后的确定性缓存键索引，逻辑视图对应 `16` 个标准数据集） | **补齐缺失 11 份数据集 + 固化划分策略 + 严格单份缓存** |
| **第二组：`group2_archive`** | 历史基线与专题 02 复核留档（`full_interleaved`、`train_before/after`、`review_20261109`） | `datasets/archive/{RBD,SCM}/`（或原缓存只保留最新唯一 1 份并标记归档） | **全部保留作为历史归档**；清理重复旧副本，不再向该组扩增常规实验 |
| **第三组：`group3_paper_studies`** | 独立完整论文复现与原生输入基线（`ld2022`、`mtcl2026`、`aca2025`、`native_q`、`niu2019`） | `datasets/paper_studies/<study>/<version>/` | **重构路径与统一命名 + 脱离 `runs/` 存放 + 清理远端冗余** |

---

### 2.1 第一组划分策略固化：`4 × 2 × 4 × 2` 正交全矩阵（`16` 个核心 HDF5）

保持统一底层数据来源与防泄漏契约（与专题 03–06 完全一致）：
- **原始海试**：SwellEx-96 VLA `Event S5`（`0–4499s`, `fs = 1500 Hz`；`RBD` 使用 `ctd_file = "i9605.prn"`）。
- **划分策略**：`split_strategy = "range_overlap"`，`half_duration_s = 800.0`，`gap_s = 15.0`，`test_step_s = 0.0`（继承有效步长 `1.0s`），`signal_centering = "per_window"`，`fft_window = "hann"`，`supplemental_features = []`。
- **验证集切分**：`val_split_mode = "periodic_blocked"`，`val_fraction = 0.20`；单帧（`1s` 窗）设 `val_gap_s = 1.0`，`9s` 多帧/长窗设 `val_gap_s = 9.0`（防止跨验证块时间重叠泄漏）。
- **4 档样本密度抽稀**：共用同一份 HDF5，训练期通过 `train_subsample_stride ∈ {1, 2, 4, 8}` 分别对应 `100% / 50% / 25% / 12.5%`（保首尾端点等距抽稀）。

四维正交因子为 **`4（2 频点 × 2 时间帧） × 2（方向） × 4（样本密度） × 2（SCM/RBD） = 64` 组评测条件**，对应 **`16` 个底层数据集**：

| 序号 | 时频尺度 (`4`) | 方向 (`2`) | 特征 (`2`) | 窗长 / 步长 / 快拍参数 | `val_gap_s` | 样本池（Train / Test） | 张量 Shape（Train） | 状态与动作 |
|---:|---|---|---|---|---:|---|---|---|
| 1 | `f22_s1`（`deep+shallow` 22频, 单帧） | `before` | `SCM` | `dur=1.0s, step=1.0s, ns=1, ov=0` | `1.0s` | `800 / 700`（实训 `640/321/161/81`） | `[800, 231, 22, 2]` | **已有（原 `Q1`）** |
| 2 | `f22_s1`（`deep+shallow` 22频, 单帧） | `after` | `SCM` | `dur=1.0s, step=1.0s, ns=1, ov=0` | `1.0s` | `700 / 800`（实训 `560/281/141/71`） | `[700, 231, 22, 2]` | **已有（原 `Q2`）** |
| 3 | `f22_s9`（`deep+shallow` 22频, 多帧） | `before` | `SCM` | `dur=1.0s, step=0.5s, ns=17, ov=15` | `9.0s` | `800 / 700`（实训 `560/281/141/71`） | `[800, 231, 22, 2]` | **新增生成** |
| 4 | `f22_s9`（`deep+shallow` 22频, 多帧） | `after` | `SCM` | `dur=1.0s, step=0.5s, ns=17, ov=15` | `9.0s` | `700 / 800`（实训 `480/241/121/61`） | `[700, 231, 22, 2]` | **新增生成** |
| 5 | `f64_s1`（`mel64` 64频, 单帧） | `before` | `SCM` | `dur=1.0s, step=1.0s, ns=1, ov=0` | `1.0s` | `800 / 700`（实训 `640/321/161/81`） | `[800, 231, 64, 2]` | **新增生成** |
| 6 | `f64_s1`（`mel64` 64频, 单帧） | `after` | `SCM` | `dur=1.0s, step=1.0s, ns=1, ov=0` | `1.0s` | `700 / 800`（实训 `560/281/141/71`） | `[700, 231, 64, 2]` | **新增生成** |
| 7 | `f64_s9`（`mel64` 64频, 多帧） | `before` | `SCM` | `dur=1.0s, step=0.5s, ns=17, ov=15` | `9.0s` | `800 / 700`（实训 `560/281/141/71`） | `[800, 231, 64, 2]` | **已有（原 `Q3`）** |
| 8 | `f64_s9`（`mel64` 64频, 多帧） | `after` | `SCM` | `dur=1.0s, step=0.5s, ns=17, ov=15` | `9.0s` | `700 / 800`（实训 `480/241/121/61`） | `[700, 231, 64, 2]` | **已有（原 `Q4`）** |
| 9 | `f22_s1`（`deep+shallow` 22频, 单帧） | `before` | `RBD` | `dur=1.0s, step=1.0s` | `1.0s` | `800 / 700`（实训 `640/321/161/81`） | `[800, 21, 22, 2]` | **已有（原 `Q5`）** |
| 10 | `f22_s1`（`deep+shallow` 22频, 单帧） | `after` | `RBD` | `dur=1.0s, step=1.0s` | `1.0s` | `700 / 800`（实训 `560/281/141/71`） | `[700, 21, 22, 2]` | **新增生成** |
| 11 | `f22_s9`（`deep+shallow` 22频, 长窗） | `before` | `RBD` | `dur=9.0s, step=1.0s`（长窗 FFT） | `9.0s` | `800 / 700`（实训 `560/281/141/71`） | `[800, 21, 22, 2]` | **新增生成** |
| 12 | `f22_s9`（`deep+shallow` 22频, 长窗） | `after` | `RBD` | `dur=9.0s, step=1.0s`（长窗 FFT） | `9.0s` | `700 / 800`（实训 `480/241/121/61`） | `[700, 21, 22, 2]` | **新增生成** |
| 13 | `f64_s1`（`mel64` 64频, 单帧） | `before` | `RBD` | `dur=1.0s, step=1.0s` | `1.0s` | `800 / 700`（实训 `640/321/161/81`） | `[800, 21, 64, 2]` | **新增生成** |
| 14 | `f64_s1`（`mel64` 64频, 单帧） | `after` | `RBD` | `dur=1.0s, step=1.0s` | `1.0s` | `700 / 800`（实训 `560/281/141/71`） | `[700, 21, 64, 2]` | **新增生成** |
| 15 | `f64_s9`（`mel64` 64频, 长窗） | `before` | `RBD` | `dur=9.0s, step=1.0s`（长窗 FFT） | `9.0s` | `800 / 700`（实训 `560/281/141/71`） | `[800, 21, 64, 2]` | **新增生成** |
| 16 | `f64_s9`（`mel64` 64频, 长窗） | `after` | `RBD` | `dur=9.0s, step=1.0s`（长窗 FFT） | `9.0s` | `700 / 800`（实训 `480/241/121/61`） | `[700, 21, 64, 2]` | **新增生成** |

> **关于 `RBD` 9s 长窗 FFT 的精确工程与物理约定**：
> 1. 当 `RBD` 使用 `segment_duration_s = 9.0, segment_step_s = 1.0` 时（见 [`feature_math.py`](../scripts/data_processing/feature_math.py#L28-L48) 与 [`generation_core.py`](../scripts/data_processing/generation_core.py#L294-L307)），每个窗口采样点数为 $9.0 \times 1500 = 13500$，单侧 FFT 频率步长为 $\Delta f = 1/9\text{ Hz}$；`select_frequency_bins` 自动匹配最接近 `deep+shallow`（22 个）或 `mel64`（64 个）中心频率的唯一 FFT bin，输出张量仍严格保持 `[N, 21, 22, 2]` / `[N, 21, 64, 2]`。
> 2. **时间对齐与边界检查**：`RBD` `9s` 窗起止 `[0, 9], [1, 10], ...` 中心时刻为 `4.5s, 5.5s, ...`，与 `SCM`（`dur=1s, step=0.5s, ns=17, ov=15`）合成后的 `9s` 窗中心时刻与有效步长（`1.0s`）**逐窗完全对齐**。由于单个 TOML 只能声明一组 `[dataset]` `segment_duration_s`/`segment_step_s`，**`f22_s9` 与 `f64_s9` 的 `RBD` 与 `SCM` 拆分为各自独立的 TOML 预设**（`s1` 仍可在同份 TOML 中双路合跑）。
> 3. **物理语义披露**：`SCM` 的 `9s` 多帧是对 17 个 `1s` 快拍做外积非相干平均（抑制快拍方差，保持 $1\text{ Hz}$ 频宽），而 `RBD` 的 `9s` 长窗是相干长时 FFT（提高频率分辨率至 $1/9\text{ Hz}$），两者的物理增益机制差异须在专题 07 最终报告中显式披露。

---

### 2.2 第二组处置方案：全量留作历史归档

保留 `full_interleaved_4_1`（`full.toml` 仍承担 `validate --suite smoke` 门禁及单测默认配置）、`train_before.toml`、`train_after.toml` 以及 `review_20261109`（`Q1–Q4` 带 `["pressure", "aca"]`）的完整配置与远端最新唯一副本作为历史归档，**仅清理同 `dataset_name` 下的多余重复副本**：
- 保留策略：每组 `(method, dataset_name)` 仅留最新 1 份已验证缓存，迁入归档标注或保持只读；
- 释放收益：仅 `review_20261109` 去重即可回收约 **`8.51 GiB`**（两份重复 `3.62 GiB` + 其余重复 `420 MiB` 副本）。

---

### 2.3 第三组重构方案：`paper-studies` 路径、命名统一与冗余清理

将散落在 `runs/<run_id>/study/data/`（`51.25 GiB` 独立 `.h5`）、`audits/` 与 `studies/` 的第三组数据资产全部脱离 `runs/` 目录，按统一结构归口管理：

```text
/mnt/SDD/project/SwellEx_validation/datasets/paper_studies/
├── ld2022/v1/
│   ├── source_kraken_9freq.h5          # 原 .../source/bank.h5
│   ├── s5_target.h5                    # 原 .../target.h5
│   └── manifest.json                   # 记录原 run_id、SHA256 与迁移映射
├── mtcl2026/v1/
│   ├── source_standard.h5              # 原 .../simulation/standard/bank.h5
│   ├── source_perturbed.h5             # 原 .../simulation/perturbed/bank.h5
│   ├── s5_target.h5                    # 原 .../target.h5
│   └── manifest.json
├── aca2025/v1/
│   ├── s5_fit.h5                       # 原 S5-fit.h5 (14.68 GiB)
│   ├── s5_heldout.h5                   # 原 S5-heldout.h5 (2.94 GiB)
│   ├── s59_fit.h5                      # 原 S59-fit.h5 (4.51 GiB)
│   ├── s59_heldout.h5                  # 原 S59-heldout.h5 (2.51 GiB)
│   └── manifest.json
├── native_q/v1/
│   ├── ld_source_kraken.h5             # 统一 Q 纯仿真源
│   ├── Q1/{ACA_Author,LD_Paper,MTCL_Paper}/{fit,heldout}.h5
│   ├── Q2/{ACA_Author,LD_Paper,MTCL_Paper}/{fit,heldout}.h5
│   ├── Q3/{ACA_Author,LD_Paper,MTCL_Paper}/{fit,heldout}.h5
│   └── Q4/{ACA_Author,LD_Paper,MTCL_Paper}/{fit,heldout}.h5
└── niu2019/v2/
    ├── source_sim_mag.h5               # 原 audits/topic02-niu2019-source-v2-.../source/source.h5
    ├── measured_events_mag.h5          # 原 audits/topic02-niu2019-source-v2-.../heldout/heldout.h5
    └── manifest.json
```

配套工程清理要点：
1. **更新白名单路径校验**：同步修改 [`paper_study_runtime.py`](../scripts/remote_workflow/paper_study_runtime.py#L139-L141) 与 [`paper_study_niu.py`](../scripts/remote_workflow/paper_study_niu.py#L31-L36)，将 `datasets/paper_studies/` 纳入允许的只读输入根目录，并更新 [`presets/academic_baselines/full_methods_20261109/`](../scripts/remote_workflow/presets/academic_baselines/full_methods_20261109/) 中的引用路径或保留兼容映射（历史 `report.json` 原样保留不改写）。
2. **数据迁移与同源去重核查**：
   - 使用 `mv` / 硬链接核验 + **全文件 SHA256 一致性校验**迁入 `datasets/paper_studies/`；
   - 核查 `native_q` 中 `Q1` 与 `Q3`、`Q2` 与 `Q4` 的 `ACA_Author/heldout.h5`（同为 `2743.2 MiB` 与 `3134.6 MiB`）及 `ld2022`、`aca2025` 多轮 `smoke` 产生的重复大文件，确认哈希一致的保留唯一 1 份（或硬链接），清除失败/重复 `study/data/` 冗余副本。
   - **安全清理旧 `runs/` 中的冗余 `study/data/`（保护已训检查点）**：迁移验证 `PASS` 后，清理 `runs/` 中冗余的 `.h5` 副本；**同时必须完整保留专题 06（`topic06_bridge_sota`）及前序冻结锚点 `runs/*/project/outputs/networks_results/` 下的已训检查点与报告元数据**，供后续[专题 08](topic08-task-spec.md) 纯推理导出与证据补做复用。

---

## 3. 工程前置改造：缓存键收紧与远端清理流程

### 3.1 收紧 `worker.py` 数据集缓存键（根治重复生成）

修改 [`scripts/remote_workflow/worker.py`](../scripts/remote_workflow/worker.py#L294-L335) 与 [`scripts/data_processing/generation_core.py`](../scripts/data_processing/generation_core.py#L53-L57)：
1. **精简 `generation_sources`**：将 `source_manifest()` 从通配 `scripts/data_processing/*.py` 收紧为**普通 RBD/SCM 数据集生成核心白名单**：
   - 保留：`generate.py`、`generation_config.py`、`generation_core.py`、`feature_math.py`、`input_contract.py`、`pressure_features.py`、`aca_features.py`、`aca_author_features.py`、`aca_author_contract.py`、`dataset_validation.py`、`reporting.py`、`scripts/network_training/common/h5_utils.py`；
   - 剔除：`ld2022_study.py`、`aca2025_study.py`、`aca2025_contract.py`、`mtcl2026_*.py`、`native_q_*.py`、`niu2019_*.py`、`kraken.py`、`simulation_bank.py`、`sio.py`、`fixtures.py`、`numerical_validation.py`、`validate.py`。
2. **剥离 `validator_sources`**：数据集缓存键仅取决于**数据输入、生成配置与特征生成源码**；`scripts/remote_workflow/validation/quick.py` 与 `review_parity.py` 等框架/模型校验脚本**不再参与数据集缓存键哈希**（校验脚本仍在执行期照常运行并门禁拒错，只是不再导致健康数据集反复重生成）。
3. **对齐既有 `Q1–Q5` 与归档缓存键**：缓存键收紧后会生成新一版确定性 `method_cache_keys`；在 Phase 2 清理时，通过核验后的迁移/重建把既有 `Q1–Q5` 5 份与 `full.toml` 门禁缓存一次性对齐到新键，确保此后专题 07 补测与后续专题 08 **100% 命中缓存、零重生成**。
4. **单测同步**：更新 `scripts/remote_workflow/tests/` 中对应缓存键构造单测，验证修改 `quick.py` 或 `niu2019_*.py` 后 `method_cache_keys` 保持不变，而修改 `feature_math.py` 或 `generation_core.py` 时缓存键仍能正确失效重算。

### 3.2 远端 `haiqin` 分步安全清理清单

1. **清理前审计快照**：在 `haiqin` 导出完整目录清单与 SHA256 清单（`maintenance/` 保存清理前账本）。
2. **清理 `datasets/` 遗留与重复**：
   - 删除 `datasets/` 顶层 12 个 10 月遗留哈希目录（`2.41 GiB`）；
   - 按 `(kind, dataset_name)` 保留最新 1 份（完成缓存键收紧后，对齐第一组已有 5 份与第二组归档最新各 1 份，删除多余旧副本，回收 `11.57 GiB`）。
3. **迁移并清理第三组冗余**：
   - 按 §2.3 结构将 `ld2022`、`mtcl2026`、`aca2025`、`native_q`、`niu2019` 正式数据资产归位至 `datasets/paper_studies/`；
   - 核验 SHA256 后移除 `runs/*/study/data/` 与 `audits/` 中的重复/废弃 `.h5` 副本（严禁误删神经网络检查点）。

---

## 4. 专题 06 SOTA 模型（`complex_BridgeProtoNet`）全矩阵补测方案

在完成 §2 与 §3（底座重构、远端清理、门禁通过并锁定单一 `source_sha256`）后，仅对第一组 `4 × 2 × 4 × 2` 矩阵中**尚未测过的 `11` 个数据集**执行 `complex_BridgeProtoNet` 补测。

### 4.1 补测模型与训练超参（严格对齐专题 06 SOTA 配置）

- **架构**：`complex_BridgeProtoNet`（`TOPIC06_NEURAL_MODELS`），四开关全开：`bproto_radial_clean = true`、`bproto_striation_product = true`、`bproto_hybrid_ld_readout = true`、`bproto_batch_renorm = true`。
- **主补测批次配置**：`batch_size = 16`、`predict_batch_size = 64`（专题 06 实证综合 SOTA 设定），`epochs = 100`、`lr = 3e-4`、`weight_decay = 1e-4`、`base_channels = 16`、`dropout = 0.15`、`loss_space = "km"`、`huber_beta = 0.5`、`normalize_input = false`、`val_split_mode = "periodic_blocked"`、`val_fraction = 0.20`（单帧 `val_gap_s = 1.0`，9s 窗 `val_gap_s = 9.0`）。
- **密度与随机种子**：`train_subsample_stride ∈ {1, 2, 4, 8}`（`100% / 50% / 25% / 12.5%`）× `seed ∈ {2026, 2027, 2028}`。

### 4.2 精准补测范围与预设规模（零重跑已有 60 槽位）

| 数据集子集 | 特征路线 | 方向 | 密度 × 种子 | 槽位数 | 说明 |
|---|---|---|---:|---:|---|
| `f22_s1` (`before`, 原 `Q1`/`Q5`) | `SCM` + `RBD` | `before` | `4 × 3` × 2路 | `24` | **已由专题 06 `main_bs16/q1_*` 完成（直接复用）** |
| `f22_s1` (`after`, 原 `Q2`) | `SCM` | `after` | `4 × 3` | `12` | **已由专题 06 `main_bs16/q2_*` 完成（直接复用）** |
| `f64_s9` (`before`/`after`, 原 `Q3`/`Q4`) | `SCM` | `before` / `after` | `4 × 3` × 2向 | `24` | **已由专题 06 `main_bs16/q3_*`,`q4_*` 完成（直接复用）** |
| **`f22_s1` (`after`, 新增补测)** | `RBD` | `after` | `4 × 3` | **`12`** | `12` 份 `RBD` 单路 TOML |
| **`f64_s1` (`before`/`after`, 新增补测)** | `SCM` + `RBD` | `before` / `after` | `4 × 3` × 2向 × 2路 | **`48`** | `24` 份 `["RBD", "SCM"]` 双路 TOML |
| **`f22_s9` (`before`/`after`, 新增补测)** | `SCM` | `before` / `after` | `4 × 3` × 2向 | **`24`** | `24` 份 `SCM` 单路 TOML（`dur=1s, step=0.5s, ns=17, ov=15`） |
| **`f22_s9` (`before`/`after`, 新增补测)** | `RBD` | `before` / `after` | `4 × 3` × 2向 | **`24`** | `24` 份 `RBD` 单路 TOML（长窗 FFT `dur=9.0s, step=1.0s`） |
| **`f64_s9` (`before`/`after`, 新增补测)** | `RBD` | `before` / `after` | `4 × 3` × 2向 | **`24`** | `24` 份 `RBD` 单路 TOML（长窗 FFT `dur=9.0s, step=1.0s`） |
| **合计** | `SCM` + `RBD` | 双方向 | `4 × 2 × 4 × 2 × 3` | **复用 `60` + 补测 `132` = `192`** | 新增预设 **108 份 TOML**（24 双路 + 84 单路），驱动 **`132` 个补测槽位** |

> 注：若后续需要同步补齐 `bs=64`（如对照 `Bridge A` 或在更大矩阵上对照），可在专题 07 底座之上并入[专题 08](topic08-task-spec.md) 重新设计。

---

## 5. 分阶段执行里程碑与验收标准

| 阶段 | 工作内容 | 验收标准 |
|---|---|---|
| **Phase 1：源码与缓存键改造** | 收紧 `worker.py` / `generation_core.py` 缓存键；统一 `group3_paper_studies` 路径白名单；编写第一组 `108` 份冻结补测 TOML 与全矩阵汇总脚本 | 本地全部单测 `PASS`；`haiqin` 上执行 `./scripts/run.sh base_pack validate --suite quick` 与 `smoke` 双门禁 `PASS` 并冻结唯一 `source_sha256` |
| **Phase 2：远端去重清理与数据归位** | 清理 `datasets/` 旧顶层及多副本冗余并将既有 `Q1–Q5` 对齐新键；将第三组数据资产校验迁移至 `datasets/paper_studies/` 并清理 `runs/*/study/data/` 冗余（**保护专题 06 检查点**）；生成第一组缺失的 `11` 份数据集 | 第一组 `16` 个核心数据集各仅存唯一 1 份；第二组留存归档；第三组全量 SHA256 迁移核验一致；`haiqin` 空闲空间显著释放 |
| **Phase 3：SOTA 补测执行（`132` 槽位）** | 按方向/尺度分批在 `haiqin` CUDA 环境派发 `108` 份 TOML（`132` 槽位），全程开启缓存复用（严禁 `--no-cache`） | `132` 个运行全部 `PASS`；`report.json` 中 11 个新数据集仅在首次生成，其余 `121` 次运行均 `SKIP` 命中缓存；同一 `source_sha256` 校验通过 |
| **Phase 4：全矩阵分析与报告交付** | 联合专题 06 既有 `60` 槽位构建完整 `192` 槽位（`4×2×4×2×3`）账本，输出专题 07 报告与多因子方差/增益分解图 | 定量解耦 **频点带宽（22 vs 64）**、**时间窗/快拍（1s vs 9s）**、**路线（SCM vs RBD）**、**方向（before vs after）** 与 **密度（100%–12.5%）** 五维效应 |
