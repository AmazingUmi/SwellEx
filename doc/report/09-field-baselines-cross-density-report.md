# 专题 09 实验报告：领域代表性基线全密度 `bs=16` 对齐矩阵（60 运行 / 204 槽位）与乘积核因子纯推理导出

- **实验日期**：`2026-11-20`（承接专题 08 终态基座 commit `5f96eb1`，见 [`08-jasa-supplemental-mechanisms-report.md`](08-jasa-supplemental-mechanisms-report.md)）
- **计算节点与冻结环境**：`haiqin`（`NVIDIA RTX A5000`，Python `3.14.4`、`torch 2.11.0+cu128`、`numpy 2.4.3`、`scipy 1.18.1`、`h5py 3.16.0`、`matplotlib 3.10.9`、`uv_lock_sha256 = fffb003561f1d581476a8f5cf7774a1c5e35e5377b3c7fd38d083c117c3fe45f`）
- **验证门禁与冻结源码摘要**：
  - Wave 0 训练前冻结双门禁：Quick Gate [`20261120T042000Z-base-full-all-all-93d5267e`](../../output/data/20261120T042000Z-base-full-all-all-93d5267e/report.json)（`PASS`）、Smoke Gate [`20261120T042403Z-base-full-all-all-db1576a1`](../../output/data/20261120T042403Z-base-full-all-all-db1576a1/report.json)（`PASS`，`data_generation: SKIP`，[`delivery-verification.json`](../../output/data/20261120T042403Z-base-full-all-all-db1576a1/delivery-verification.json) `PASS`）
  - 全部 `60` 个正式运行 / `204` 个训练槽位唯一冻结源码摘要：**`topic09_source_sha256 = 6d243bb0c1bf4b5782b473360b6816aa549b12caa7277eb34c0ac5a5d0537de0`**
  - Wave 4 绘图标签微调后复审闭环双门禁：Quick Gate [`20261120T114943Z-base-full-all-all-1564e8b3`](../../output/data/20261120T114943Z-base-full-all-all-1564e8b3/report.json)（`PASS`）、Smoke Gate [`20261120T115258Z-base-full-all-all-020d66dd`](../../output/data/20261120T115258Z-base-full-all-all-020d66dd/report.json)（`PASS`，`data_generation: SKIP`，[`delivery-verification.json`](../../output/data/20261120T115258Z-base-full-all-all-020d66dd/delivery-verification.json) `PASS`）
  - 独立审计修复后最终收口双门禁（覆盖最终 `topic09_field_baselines_{summary,plots}.py`、单测、重绘 4 图及全部修订文档，单一快照摘要 `dc80cebde9f7...`）：Quick Gate [`20261120T151301Z-base-full-all-all-3c8f89c1`](../../output/data/20261120T151301Z-base-full-all-all-3c8f89c1/report.json)（`PASS`）、Smoke Gate [`20261120T152204Z-base-full-all-all-f87b9795`](../../output/data/20261120T152204Z-base-full-all-all-f87b9795/report.json)（`PASS`，`data_generation: SKIP`，[`delivery-verification.json`](../../output/data/20261120T152204Z-base-full-all-all-f87b9795/delivery-verification.json) `PASS`）
- **预设与实验规模**：[`topic09_field_baselines/`](../../scripts/remote_workflow/presets/academic_baselines/topic09_field_baselines/README.md) 共 **`60` 份冻结 TOML / `60` 个远端运行 / `204` 个训练槽位**全部 `PASS`（Task 9.1 `SCM Q1–Q4 × 4 网 × 4 密度 × 3 种子 = 48 运行 / 192 槽位`；Task 9.2 `Q5 RBD × NiuFNN × 4 密度 × 3 种子 = 12 运行 / 12 槽位`），严格遵守两阶段派发（`4` 次新 `aca` 活体缓存首建 + `56/56` `data_generation == "SKIP"`；专题 07/08 既有 `10/10` 活体 `.h5` 文件 SHA256 前后零变动），并只读并表引用 `138` 条既有领域基准与 `complex_BridgeProtoNet` 参照行（独立落盘于 `reference_rows.csv`，不混入 `slot_metrics.csv`）
- **可选任务执行口径**：Task 9.3（`bs=64` 稀疏 36 运行扩展）按任务默认跳过；**Task 9.4（`6cee73f3` 逐支持槽乘积核因子纯推理导出，支撑论文 Fig. 4d）已完成**，在 `haiqin` 冻结 CUDA 环境导出 `5` 个代表性测试窗口 × `480` 支持槽的逐槽因子张量（`parity_max_abs_diff = 0.00e+00`，float32 顺序重构误差 `0.00e+00`，float64 重构误差 `1.31e-06`，softmax 权重误差 `2.67e-09`）
- **实证交付包与审计绘图代码**：[`output/data/topic09-field-baselines-summary/summary.json`](../../output/data/topic09-field-baselines-summary/summary.json)、[`ledger.json`](../../output/data/topic09-field-baselines-summary/ledger.json)、[`slot_metrics.csv`](../../output/data/topic09-field-baselines-summary/slot_metrics.csv)、[`reference_rows.csv`](../../output/data/topic09-field-baselines-summary/reference_rows.csv)、[`main_matrix_completed.csv`](../../output/data/topic09-field-baselines-summary/main_matrix_completed.csv) / [`.md`](../../output/data/topic09-field-baselines-summary/main_matrix_completed.md)、[`bs16_vs_bs64_sanity.csv`](../../output/data/topic09-field-baselines-summary/bs16_vs_bs64_sanity.csv) / [`.md`](../../output/data/topic09-field-baselines-summary/bs16_vs_bs64_sanity.md)、[`cache_audit.csv`](../../output/data/topic09-field-baselines-summary/cache_audit.csv) / [`.md`](../../output/data/topic09-field-baselines-summary/cache_audit.md)、[`fig4d_kernel_factors/6cee73f3_factor_logits.npz`](../../output/data/topic09-field-baselines-summary/fig4d_kernel_factors/6cee73f3_factor_logits.npz) 及纯标准库审计器 [`topic09_field_baselines_summary.py`](../../scripts/remote_workflow/topic09_field_baselines_summary.py)、绘图器 [`topic09_field_baselines_plots.py`](../../scripts/remote_workflow/topic09_field_baselines_plots.py)

**一句话结论**：专题 09 在零修改 `CORE_GENERATION_SOURCE_PATHS`（8 个核心生成文件）与模型训练源码、零覆写既有活体缓存及只读保护专题 02/06/07/08 汇总的前提下，以单一冻结源码摘要（`6d243bb0...`）圆满完成 `60` 个运行 / `204` 个训练槽位全密度 `bs=16` 领域代表性神经基线补齐与 `6cee73f3` 逐支持槽乘积核因子导出：在统一跨航段协议与 `bs=16` 下，仅含 `168k` 参数的 **`complex_BridgeProtoNet` 在 `SCM_Q1_Q4`（`80.17 / 80.55 / 86.72 / 92.05 m`）与 `Q1_Q5`（`83.22 / 83.50 / 89.96 / 95.99 m`）全部四档采样密度上全面、一致地（`3/3` 种子全胜）超越全部 7 类领域代表性基线**——较最接近的神经基线 `MTCL_Paper`（单域适应版，`12.35M–12.61M` 参数，`74×` 容量）全四档配对差达 **`-32.45 / -30.20 / -27.97 / -24.41 m`**，较 `NiuFNN`（适应版，`10.47M–30.34M`）配对差达 **`-47.72 ~ -35.19 m`**，较 `LD_Paper`（从头训练适应版，`30.03M–30.05M`）配对差达 **`-66.22 ~ -52.51 m`**，较 `ACA_Paper`（4 阵元紧凑适应版，`1.63M`）配对差达 **`-122.67 ~ -63.58 m`**，较同索引非神经 `GRNN (periodic_blocked)` 差值达 **`-40.19 ~ -27.97 m`**，较物理匹配场 `Bartlett_MFP`（`270.13 m`）与 `LFDMFP v2`（`577.83 m`）分别低 `189.96 m` 与 `497.66 m`；在 `Q5`（RBD）上，唯一合法的神经领域基线 `NiuFNN` 在 `12.5%` 极稀疏档发生剧烈崩塌（`122.67 -> 238.87 ± 15.48 m`，`+116.20 m`，Far 区 `436.56 m`），而 `complex_BridgeProtoNet` 稳守 `95.39 -> 111.73 m`（`12.5%` 配对差 **`-127.14 ± 7.92 m`**）；`100% @ bs=16` vs 专题 02 `100% @ bs=64` 健全性核查证实全部 4 个神经领域基线在 `bs=16` 下的 `SCM_Q1_Q4` 均值反而均优于各自 `bs=64`（`-0.85` 至 `-17.74 m`），排除了小批设置对领域基线不利的混杂；同时如实披露单象限边界（在正向宽带 `Q3` 上，`MTCL_Paper` 在 `25%` 均值 `71.47 ± 9.61 m` 略低于 `complex_BridgeProtoNet` 的 `72.64 ± 2.49 m`［`2/3` 种子胜出、跨种子 SD 扩大 `3.9×`］且在 `12.5%` 达 `71.13 ± 2.95 m` 优于 `79.38 ± 2.65 m`［`3/3` 种子胜出］；在窄带单快拍正向 `Q1` 与 `Q5` 上，密度无关物理方法 `Bartlett_MFP` 分别达 `89.58 m`［低于 `Q1` 全部四档］与 `96.75 m`［低于 `Q5 @ 25%/12.5%`］）与适应版命名红线。

> **统计口径与方法身份红线**：
> 1. 除非注明为 `n=1` 确定性方法（`GRNN`、`Bartlett_MFP`、`LFDMFP` 及专题 02 Q5 `bs=64` 单种子参照），全文 `mean ± SD` 均为 `n=3` 随机种子（`{2026, 2027, 2028}`）的无偏样本标准差（`ddof=1`）；跨象限宏平均（`SCM_Q1_Q4`、`Q1_Q5`）遵循先按同一种子求象限等权均值、再跨 3 种子求均值与 `ddof=1` SD 的统一口径。跨密度退化斜率 `Slope (m / halving)` 定义为逐种子在 $\log_2(\mathrm{stride}) \in \{0, 1, 2, 3\}$（对应 `100% / 50% / 25% / 12.5%`）上对测试 MAE 做最小二乘线性回归（OLS）所得斜率，再跨 3 种子汇总 `mean ± SD`（确定性 `n=1` 方法取单次 OLS 斜率）。
> 2. **严格方法命名隔离**：本专题全部 4 个神经领域基线均为**本文统一跨航段监督协议下的适应版本**——`NiuFNN`（adapted，单隐层 Sigmoid 64-bin 硬分类）、`ACA_Paper`（4-elem adapted，4 阵元紧凑 Log-Mel/GCC-PHAT Conformer，非 21 阵元 `ACA_Author`）、`LD_Paper`（from-scratch adapted，无仿真预训练，非完整 `LD-TL`）、`MTCL_Paper`（single-domain adapted，同域距离消融，非双环境迁移 `MTCL-Net`）。严禁与专题 02 报告 §6.1 的原生/预训练结果混写或互换。
> 3. **误差分解算法与符号约定**：本专题所有槽位的 `debiased_rmse_m`、`bias_energy_share` 及 `Near (<1.15 km) / Mid [1.15, 1.65) km / Far (>=1.65 km)` 三区误差与偏差均由 [`topic09_field_baselines_summary.py`](../../scripts/remote_workflow/topic09_field_baselines_summary.py) **直接导入并调用** [`topic07_full_matrix_summary.py`](../../scripts/remote_workflow/topic07_full_matrix_summary.py#L415-L451) 中的 `_zone_decomposition` 与 `compute_zone_metrics`，保证与专题 06/07/08 严格同口径可比。全文有符号偏差统一采用 `Bias = mean(pred - true)` 约定（正值表示高估、负值表示低估；近距为正、远距为负反映向训练集中心内缩的边界偏置）；正交恒等式 $\text{RMSE}^2 = \text{Debiased\_RMSE}^2 + \text{Bias}^2$ 严格在单槽（单象限 × 单种子）层面成立，跨象限宏平均表中的 `|Bias|` 为各槽绝对偏差 `abs_bias_m` 的宏平均而非宏平均偏差的绝对值。

---

## 1. 溯源、两阶段缓存审计与硬门禁校验

### 1.1 任务矩阵、只读隔离与零修改契约

专题 09 严格履行全部预注册工程红线：

1. **核心生成与训练源码零改动**：`CORE_GENERATION_SOURCE_PATHS`（8 个核心生成源文件）、`complex_bridge_proto_net.py`、`niu_fnn.py` 及 `paper_models/{aca,ld,mtcl}.py` 零改动；Task 9.4 仅在只读诊断脚本 [`diagnose_bridge_proto.py`](../../scripts/network_training/neural/diagnose_bridge_proto.py) 新增可选 `--save-factor-logits` / `--query-indices` 导出参数。
2. **只读保护历史汇总目录**：`topic02-review-20261109`、`topic06-bridge-sota-summary`、`topic07-full-matrix-summary`、`topic08-supplemental-summary` 全部列入 `PROTECTED_OUTPUT_DIRS` 拒绝写入；`slot_metrics.csv` 仅存专题 09 新跑 `204` 槽，全部 `138` 条既有参照行单独输出至 `reference_rows.csv`，杜绝下游论文绘图脚本 `swellex_data.py` 出现主键冲突。
3. **严格两阶段派发与活体缓存零覆写**：
   - Wave 1 先执行双冒烟（`q4_f012_s2026`、`q5_f012_s2026`）与 `q1/q2/q3_f012_s2026` 首跑预热，在 `haiqin` 活体 `datasets/SCM/` 中新建 `4` 组精简 `supplemental_features = ["aca"]`（剔除不用于神经基线的 5-D `pressure` 张量）8 文件缓存；
   - Wave 1 前后与 Wave 2 完成后实盘比对专题 07/08 既有 `4` 组不含 `aca` 活体 SCM 缓存及 `Q5` 活体 RBD 缓存共 **`10/10` 个 `.h5` 文件的 SHA256 哈希，前后完全字节一致（零覆写、零替换）**；
   - Wave 2 批量派发其余 `55` 个运行（`44` Task 9.1 + `11` Task 9.2），**`55/55` 全部 `data_generation == "SKIP"`**（叠加 Wave 1 `Q5` 冒烟 `SKIP`，全局 `56/60 SKIP` + `4/60` 首次生成）。

| 象限 | 载体 | 特征配置 | 专题 09 冻结 8 文件缓存键（SHA256） | 专题 07/08 既有活体键（零冲突对照） | 生成 / `SKIP` 分布 | 冻结 `test_indices_sha256` |
|---|---|---|---|---|---|---|
| `Q1` | `SCM` | `f22`, `1s`, `before`, `["aca"]` | `1b5ce94c8440694b...95326274` (`416M`) | `f698683363a60709...492c5879` | `1` 首建 + `11 SKIP` | `1f263cf0...fb81031` (`700`) |
| `Q2` | `SCM` | `f22`, `1s`, `after`, `["aca"]` | `45953aa538564c6f...81a08387` (`416M`) | `22e7e86fb5f7ae88...959a2ee2` | `1` 首建 + `11 SKIP` | `c56803fa...b2c2e854` (`800`) |
| `Q3` | `SCM` | `f64`, `9s`, `before`, `["aca"]` | `db53089a6756cb59...2d3b85fd` (`3.4G`) | `7d0756ce09ef89f5...8e61a11b` | `1` 首建 + `11 SKIP` | `3c0755de...c70d232e` (`700`) |
| `Q4` | `SCM` | `f64`, `9s`, `after`, `["aca"]` | `5bce8eb4a954beea...54e53439` (`3.4G`) | `2ba63a9ae9b01a19...4e8c85877` | `1` 首建 + `11 SKIP` | `7898aeee...1a2c1a0cf` (`800`) |
| `Q5` | `RBD` | `f22`, `1s`, `before`, 无旁路 | `58e8e1c3be535307...ca0dcafbb`（复用） | `58e8e1c3be535307...ca0dcafbb`（精确命中） | `0` 首建 + `12 SKIP` | `1f263cf0...fb81031` (`700`) |

### 1.2 逐槽参数量、样本量与预测文件唯一性审计

[`topic09_field_baselines_summary.py`](../../scripts/remote_workflow/topic09_field_baselines_summary.py) 在 `--require-single-source-sha256 --strict-cache-audit` 下对全部 `60` 运行 / `204` 槽位执行零容忍对账并输出 `PASS`：

- 全部 `204/204` 槽位精确匹配 `EXPECTED_PARAMETER_COUNTS`（`NiuFNN`：`10,474,560` / `30,344,256` / `1,012,800`；`ACA_Paper`：`1,628,809`；`LD_Paper`：`30,025,893` / `30,052,773`；`MTCL_Paper`：`12,351,491` / `12,614,915`）；
- 全部 `204/204` 槽位 `train_sample_count`（Q1/Q5 `640/321/161/81`、Q2/Q3 `560/281/141/71`、Q4 `480/241/121/61`）、`val_sample_count`（`160/140`）、`test_samples`（`700/800`）、`dropout = 0.5`、`epochs = 100`、`val_split_mode = periodic_blocked` 与 `test_indices_sha256` 100% 校验通过；
- 全部 `204/204` 槽位在 `test_outputs/` 下严格仅存在 **1 份 `*_predictions_*.csv`**（`len(hits) == 1`），表头包含 `source_segment_idx, window_center_s, true_range_km, pred_range_km`，逐行重算 `MAE / RMSE / Bias` 与 `report.json` 偏差均 `<= 1e-6`。

---

## 2. 全密度 `bs=16` 对齐主矩阵结果（Task 9.1 + Task 9.2 + Task 9.0 参照）

### 2.1 `SCM_Q1_Q4` 与 `Q1_Q5` 跨象限综合对比（MAE, m）

| Scope | 模型架构（口径限定） | 参数量 | `bs` | `100%` MAE | `50%` MAE | `25%` MAE | `12.5%` MAE | `Δ(12.5% - 100%)` | Slope (`m / halving`) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **`SCM_Q1_Q4`** | **`ComplexBridgeProtoNet (Full)`** | **`168.1k`** | `16` | **`80.17 ± 0.66`** | **`80.55 ± 1.82`** | **`86.72 ± 2.52`** | **`92.05 ± 2.88`** | `+11.88 ± 2.55` | `+4.18 ± 0.97` |
| `SCM_Q1_Q4` | `MTCL_Paper`（single-domain adapted） | `12.35M–12.61M` | `16` | `112.62 ± 3.40` | `110.75 ± 2.36` | `114.69 ± 8.77` | `116.46 ± 4.79` | `+3.84 ± 6.14` | `+1.54 ± 2.31` |
| `SCM_Q1_Q4` | `GRNN (periodic_blocked)` | 无参 | `n/a` | `117.90` | `120.74` | `120.50` | `120.02` | `+2.11` | `+0.61` |
| `SCM_Q1_Q4` | `NiuFNN`（adapted） | `10.47M–30.34M` | `16` | `127.32 ± 0.27` | `128.27 ± 0.14` | `127.08 ± 0.20` | `127.24 ± 0.64` | `-0.08 ± 0.42` | `-0.14 ± 0.14` |
| `SCM_Q1_Q4` | `LD_Paper`（from-scratch adapted） | `30.03M–30.05M` | `16` | `139.20 ± 7.07` | `146.77 ± 13.85` | `145.76 ± 5.35` | `144.56 ± 14.75` | `+5.35 ± 21.79` | `+1.51 ± 5.83` |
| `SCM_Q1_Q4` | `ACA_Paper`（4-elem adapted） | `1.63M` | `16` | `143.75 ± 27.98` | `160.21 ± 28.86` | `170.62 ± 37.21` | `214.72 ± 20.43` | `+70.97 ± 20.20` | `+22.33 ± 6.80` |
| `SCM_Q1_Q4` | `Bartlett_MFP`（物理非相干） | 无参 | `n/a` | `270.13` | — | — | — | — | — |
| `SCM_Q1_Q4` | `LFDMFP v2`（GL8 算子） | 无参 | `n/a` | `577.83` | — | — | — | — | — |
| **`Q1_Q5`** | **`ComplexBridgeProtoNet (Full)`** | **`167.8k–168.1k`** | `16` | **`83.22 ± 1.12`** | **`83.50 ± 2.19`** | **`89.96 ± 2.10`** | **`95.99 ± 3.35`** | `+12.77 ± 2.26` | `+4.48 ± 0.69` |
| `Q1_Q5` | `GRNN (periodic_blocked)` | 无参 | `n/a` | `119.80` | `122.11` | `122.48` | `121.00` | `+1.20` | `+0.40` |
| `Q1_Q5` | `NiuFNN`（adapted） | `1.01M–30.34M` | `16` | `126.39 ± 0.17` | `126.54 ± 0.29` | `126.81 ± 1.88` | `149.57 ± 2.59` | `+23.17 ± 2.72` | `+6.98 ± 0.66` |
| `Q1_Q5` | `Bartlett_MFP`（物理非相干） | 无参 | `n/a` | `235.46` | — | — | — | — | — |

同随机种子逐对净优势（`ComplexBridgeProtoNet - FieldBaseline`，负值表示本文模型 MAE 更低）：

| 对照方法（`bs=16`） | `100%` 配对差 (m) | `50%` 配对差 (m) | `25%` 配对差 (m) | `12.5%` 配对差 (m) | 3 种子同向一致性 |
|---|---:|---:|---:|---:|:---:|
| vs `MTCL_Paper` (`SCM_Q1_Q4`) | **`-32.45 ± 3.91`** | **`-30.20 ± 2.82`** | **`-27.97 ± 6.33`** | **`-24.41 ± 2.06`** | `12/12` 全胜 |
| vs `NiuFNN` (`SCM_Q1_Q4`) | **`-47.15 ± 0.89`** | **`-47.72 ± 1.83`** | **`-40.36 ± 2.65`** | **`-35.19 ± 3.25`** | `12/12` 全胜 |
| vs `LD_Paper` (`SCM_Q1_Q4`) | **`-59.03 ± 7.69`** | **`-66.22 ± 13.06`** | **`-59.04 ± 3.55`** | **`-52.51 ± 14.57`** | `12/12` 全胜 |
| vs `ACA_Paper` (`SCM_Q1_Q4`) | **`-63.58 ± 27.81`** | **`-79.66 ± 29.44`** | **`-83.90 ± 35.37`** | **`-122.67 ± 19.45`** | `12/12` 全胜 |
| vs `GRNN` (`SCM_Q1_Q4`) | **`-37.73`** | **`-40.19`** | **`-33.78`** | **`-27.97`** | 全四档领先 |
| vs `NiuFNN` (`Q5 RBD`) | **`-27.28 ± 4.93`** | **`-24.32 ± 3.93`** | **`-22.78 ± 12.74`** | **`-127.14 ± 7.92`** | `12/12` 全胜 |

### 2.2 逐象限 `Q1–Q5` 精细对照与真实边界披露（MAE, m）

> 注：下表按各象限逐档密度（`100% -> 12.5%` 对应 `stride = 1, 2, 4, 8`）在全部参评方法（含密度无关物理方法 `Bartlett_MFP`、`LFDMFP v2`）中加粗最低均值 MAE；`Bartlett_MFP` 在 `Q1` 全部四档及 `Q5` 的 `25%/12.5%` 低于神经模型均值，故相应位置加粗 `Bartlett_MFP`。

| 象限 | `ComplexBridgeProtoNet` | `MTCL_Paper` | `NiuFNN` | `LD_Paper` | `ACA_Paper` | `GRNN` | `Bartlett_MFP` | `LFDMFP v2` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **`Q1` (`100% -> 12.5%`)** | `90.51 / 90.81 / 92.67 / 98.23` | `123.91 / 128.87 / 125.33 / 129.03` | `180.00 / 181.65 / 179.85 / 175.99` | `152.99 / 152.48 / 157.03 / 160.98` | `154.45 / 117.24 / 132.99 / 190.92` | `163.09 / 163.27 / 163.12 / 163.01` | **`89.58`** | `211.48` |
| **`Q2` (`100% -> 12.5%`)** | **`106.91 / 103.73 / 112.95 / 117.09`** | `160.61 / 161.09 / 165.05 / 158.65` | `166.97 / 167.50 / 162.92 / 160.86` | `224.51 / 227.98 / 208.37 / 172.88` | `143.42 / 162.80 / 201.99 / 233.33` | `143.23 / 143.12 / 143.26 / 143.31` | `338.67` | `294.93` |
| **`Q3` (`100% -> 12.5%`)** | **`70.17 / 67.68`** / `72.64 / 79.38` | `70.74 / 68.40` / **`71.47 / 71.13`** | `82.36 / 84.31 / 85.00 / 90.76` | `89.47 / 93.18 / 95.05 / 112.35` | `106.17 / 166.76 / 166.49 / 224.57` | `83.01 / 82.95 / 82.59 / 81.81` | `306.60` | `917.66` |
| **`Q4` (`100% -> 12.5%`)** | **`53.10 / 59.99 / 68.62 / 73.51`** | `95.23 / 84.65 / 96.90 / 107.03` | `79.96 / 79.64 / 80.56 / 81.34` | `89.84 / 113.45 / 122.61 / 132.02` | `170.97 / 194.04 / 181.00 / 210.07` | `82.29 / 93.64 / 93.02 / 91.93` | `345.68` | `887.25` |
| **`Q5` RBD (`100% -> 12.5%`)** | **`95.39 / 95.30`** / `102.92 / 111.73` | `n/a` | `122.67 / 119.62 / 125.70 / 238.87` | `n/a` | `n/a` | `127.38 / 127.56 / 130.41 / 124.93` | **`96.75`** | `n/a` |

![专题 09 跨密度领域代表性基线 MAE 曲线（SCM Q1–Q4 宏平均、Q5 RBD 与 Q1–Q4 单象限）](figures/topic09-cross-density-field-baselines.png)

关键实证观察与如实边界：

1. **容量压缩 `9.7×–180×` 仍实现全密度全面领跑**：`complex_BridgeProtoNet` 仅 `168k` 参数，但在 4 档采样密度上将 `SCM_Q1_Q4` MAE 压低至 `80.17–92.05 m`，而参数量大 `62×–180×` 的 `MTCL_Paper`、`NiuFNN`、`LD_Paper` 均停留在 `110.75–146.77 m`，`ACA_Paper` 更退化至 `214.72 m`。
2. **`NiuFNN` 跨载体分叉与 `Q5`（RBD）极稀疏档剧烈崩塌**：`NiuFNN` 的 `SCM_Q1_Q4` 宏平均曲线表面高度平坦（`127.32 -> 127.24 m`，`Δ = -0.08 ± 0.42 m`），实为跨象限反向抵消所致——在宽带 `f64` 象限上 `NiuFNN` 实际随抽稀退化（`Q3 +8.40 m`、`Q4 +1.38 m`），而被窄带 `f22` 象限抽稀后轻微收窄的偏差（`Q1 -4.01 m`、`Q2 -6.11 m`）恰好抵消（`(-4.01 - 6.11 + 8.40 + 1.38)/4 = -0.085 m`）。但在单快拍低维 `RBD`（`21×22`、`1.01M` 参数）的 `Q5 @ 12.5%`（`N_train = 81`）上，`NiuFNN` 发生断崖崩塌——MAE 从 `25%` 的 `125.70 ± 8.63 m` 飙升至 **`238.87 ± 15.48 m`**（RMSE `389.28 ± 21.90 m`，远场 `Far >= 1.65 km` MAE 高达 **`436.56 ± 37.15 m`**、有符号偏差 `-424.77 ± 39.86 m`；`seed=2026` 预测坍缩至 64 桶中的仅 `17` 桶、中位数 `1.052 km`）。需注意该档触发的 `drop_last = True` 属于 `training.py` 的全局单样本尾批保护（`N_train % 16 == 1`，在 `Q5 @ 50%/25%`、`Q1 @ 50%/25%/12.5%` 与 `Q4 @ 50%` 均同样触发而未引发崩塌；即使 `Q4 @ 12.5%` 仅 `N_train = 61` 时 `SCM NiuFNN` 亦稳守 `81.34 m`），故崩塌真因是 64-bin 硬分类 `argmax` 读出在低维单快拍 RBD 极稀疏桶覆盖不足时的离散类别失稳；相比之下 `complex_BridgeProtoNet` 依托连续非参数支持集原型核与 `ComplexBatchRenorm2d`，在 `Q5 @ 12.5%` 仅小幅升至 `111.73 ± 7.58 m`。
3. **`ACA_Paper` 极稀疏崩溃与高跨种子方差**：4 阵元紧凑 `ACA_Paper` 在 `12.5%` 出现最陡峭的退化斜率（`+22.33 ± 6.80 m / halving`，`Δ = +70.97 ± 20.20 m`），且 `Q1 @ 100%`（`SD = 99.11 m`）与 `Q3 @ 50%`（`SD = 104.32 m`）表现出显著优化不稳定性。
4. **单象限与物理方法边界（如实披露）**：
   - 在正向宽带 `Q3 @ 25%` 与 `12.5%` 上，`MTCL_Paper` 依托 `12.61M` 完整 Hermitian SCM 2D ResNet18 + 80 m 邻域对比正则分别达到 **`71.47 ± 9.61 m`** 与 **`71.13 ± 2.95 m`**——其中 `Q3 @ 25%` 均值略低于 `complex_BridgeProtoNet`（`72.64 ± 2.49 m`，`2/3` 种子胜出，但跨种子 SD 为本文模型的 `3.9×`），`Q3 @ 12.5%` 则在 `3/3` 种子上稳定低于 `complex_BridgeProtoNet`（`79.38 ± 2.65 m`）；但在跨 CPA 反向 `Q4`（`53.10–73.51` vs `84.65–107.03 m`）与窄带 `Q1/Q2` 上均大幅落后于 `complex_BridgeProtoNet`。
   - 经典物理 `Bartlett_MFP` 与训练密度无关，在窄带单快拍正向 `Q1`（**`89.58 m`**，低于全部神经模型四档均值）与 `Q5`（**`96.75 m`**，略高于 `complex_BridgeProtoNet` 在 `100%/50%` 的 `95.39/95.30 m`、低于其在 `25%/12.5%` 的 `102.92/111.73 m`）上极具竞争力，但在反向 `Q2`（`338.67 m`）及宽带多快拍 `Q3/Q4`（`306.60 / 345.68 m`）发生严重环境失配退化；`LFDMFP v2` 在全部 `Q1–Q4`（`211.48–917.66 m`）均明显偏高。

---

## 3. 距离三区误差与正交 RMSE 分解（直接复用专题 07 分解引擎）

下表汇总 `SCM_Q1_Q4`（`bs=16`）在 `100%` 与 `12.5%` 密度下的正交误差分解（单槽层面严格满足 $\text{RMSE}^2 = \text{Debiased\_RMSE}^2 + \text{Bias}^2$，跨象限线性宏平均后受 Jensen 不等式制约 $\sqrt{\overline{\text{Debiased\_RMSE}}^2 + \overline{|\text{Bias}|}^2} \le \overline{\text{RMSE}}$；表中 `|Bias|` 为逐槽绝对偏差 `abs_bias_m` 的宏平均）与近/中/远距离三区（`Near < 1.15 km`、`Mid [1.15, 1.65) km`、`Far >= 1.65 km`）实测 MAE 与有符号偏差（`Bias = mean(pred - true)`）：

| 模型（`SCM_Q1_Q4`, `bs=16`） | 密度 | RMSE (m) | Debiased RMSE (m) | `|Bias|` (m) | `Bias²/RMSE²` | Near MAE (`Bias`) | Mid MAE (`Bias`) | Far MAE (`Bias`) |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| **`ComplexBridgeProtoNet`** | `100%` | **`91.66 ± 2.10`** | **`62.38 ± 5.40`** | **`61.56 ± 3.85`** | `46.24 ± 7.20%` | **`65.87`** (`+19.00`) | **`96.55`** (`+0.94`) | **`75.01`** (`-25.90`) |
| **`ComplexBridgeProtoNet`** | `12.5%` | **`113.32 ± 4.77`** | **`89.46 ± 7.60`** | **`61.98 ± 3.77`** | `33.38 ± 5.32%` | `76.28` (`+30.99`) | **`91.75`** (`-7.86`) | **`107.05`** (`-66.57`) |
| `MTCL_Paper`（adapted） | `100%` | `129.17 ± 5.00` | `79.81 ± 1.71` | `99.69 ± 6.57` | `59.10 ± 4.36%` | `80.08` (`+33.94`) | `139.70` (`+20.66`) | `114.80` (`-40.71`) |
| `MTCL_Paper`（adapted） | `12.5%` | `137.16 ± 10.23` | `93.57 ± 14.69` | `94.49 ± 12.11` | `52.63 ± 9.25%` | `78.12` (`+38.40`) | `141.71` (`+15.24`) | `127.32` (`-61.29`) |
| `NiuFNN`（adapted） | `100%` | `149.90 ± 0.30` | `87.90 ± 0.20` | `116.78 ± 0.32` | `55.94 ± 0.29%` | `72.66` (`+14.21`) | `172.47` (`+0.38`) | `132.68` (`-21.60`) |
| `NiuFNN`（adapted） | `12.5%` | `149.49 ± 0.67` | `89.22 ± 0.86` | `114.50 ± 0.24` | `54.74 ± 0.72%` | **`73.82`** (`+10.81`) | `167.15` (`-8.84`) | `137.58` (`-14.38`) |
| `LD_Paper`（adapted） | `100%` | `181.42 ± 12.64` | `131.09 ± 10.61` | `115.39 ± 7.60` | `38.77 ± 0.80%` | `107.97` (`+59.26`) | `136.01` (`+22.07`) | `172.76` (`-48.66`) |
| `LD_Paper`（adapted） | `12.5%` | `183.74 ± 27.34` | `136.71 ± 23.11` | `113.64 ± 18.89` | `40.63 ± 3.90%` | `93.91` (`+27.48`) | `163.45` (`+31.00`) | `175.73` (`-64.77`) |
| `ACA_Paper`（adapted） | `100%` | `198.88 ± 38.79` | `157.32 ± 23.94` | `119.94 ± 32.12` | `34.50 ± 5.07%` | `105.49` (`+68.88`) | `139.99` (`+48.55`) | `184.15` (`-86.21`) |
| `ACA_Paper`（adapted） | `12.5%` | `263.24 ± 27.32` | `182.71 ± 23.21` | `187.37 ± 23.61` | `50.81 ± 7.03%` | `118.20` (`+46.70`) | `293.72` (`+70.97`) | `223.75` (`-151.67`) |

![专题 09 距离三区误差与正交 RMSE 分解（SCM Q1–Q4, bs=16）](figures/topic09-zone-error-decomposition.png)

分解揭示了 `complex_BridgeProtoNet` 超越领域基线的核心物理几何机制：

1. **系统偏差与随机方差双维压制**：`complex_BridgeProtoNet` 在 `100%` 与 `12.5%` 下将跨 CPA 系统偏差 `|Bias|` 稳定压制在 `61.56 / 61.98 m`（较 `MTCL_Paper` 低 `32–38 m`、较 `NiuFNN`/`LD_Paper` 低 `52–55 m`、较 `ACA_Paper` 低 `58–125 m`），同时在 `100%` 将去偏随机方差 `Debiased RMSE` 压至 `62.38 m`（比领域基线低 `17–95 m`）。
2. **中远场优势尤为显著**：在 `Mid [1.15, 1.65) km` 与 `Far >= 1.65 km` 区域，`complex_BridgeProtoNet` 在 `100%` 取得 `96.55 m` / `75.01 m`、在 `12.5%` 保持 `91.75 m` / `107.05 m`，而领域基线在 `Mid` 高达 `136–294 m`、在 `Far` 高达 `115–224 m`。

---

## 4. `100% @ bs=16` vs 专题 02 `100% @ bs=64` 批量口径健全性对照

下表将专题 09 新跑 `100% @ bs=16` 与只读专题 02 复核账本（`topic02-review-20261109/final-59/slots.csv`，`100% @ bs=64`）逐格对账（**仅作健全性核查，不作跨批量正式优劣定论**）：

| Scope | Variant（适应版） | `bs=16` 100% MAE (m) | `bs=64` 100% MAE (m) | `Δ(bs=16 - bs=64)` (m) | 相对变化 |
|---|---|---:|---:|---:|---:|
| `SCM_Q1_Q4` | `MTCL_Paper` | `112.62 ± 3.40` | `118.15 ± 7.46` | `-5.53 ± 10.85` | `-4.68%` |
| `SCM_Q1_Q4` | `NiuFNN` | `127.32 ± 0.27` | `128.17 ± 0.36` | `-0.85 ± 0.57` | `-0.66%` |
| `SCM_Q1_Q4` | `LD_Paper` | `139.20 ± 7.07` | `150.30 ± 3.47` | `-11.09 ± 3.63` | `-7.38%` |
| `SCM_Q1_Q4` | `ACA_Paper` | `143.75 ± 27.98` | `161.49 ± 14.01` | `-17.74 ± 21.69` | `-10.98%` |
| `Q5` (`RBD`) | `NiuFNN` | `122.67 ± 0.97` | `123.39` (`n=1`) | `-0.71` | `-0.58%` |

![专题 09 `100% @ bs=16` vs `review_20261109 bs=64` 健全性对照与跨密度退化斜率](figures/topic09-bs16-vs-bs64-sanity-and-q5.png)

结果表明，将批量统一对齐至 `bs=16` 后，全部 4 个神经领域基线在 `100%` 下的 `SCM_Q1_Q4` 与 `Q5` 均值均略优于历史 `bs=64`（`-0.58%` 至 `-10.98%`），因此 `bs=16` 对齐矩阵未对任何领域基线造成批量口径劣势。

---

## 5. Task 9.4：`6cee73f3` 逐支持槽乘积核因子纯推理导出（支撑论文 Fig. 4d）

在不修改 `complex_bridge_proto_net.py` 的前提下，[`diagnose_bridge_proto.py`](../../scripts/network_training/neural/diagnose_bridge_proto.py) 在 `haiqin` 冻结 CUDA 环境中对 `Q4 @ 100%, bs=16, seed=2026` 最佳检查点（`20261112T062853Z-base-after-SCM-complex_BridgeProtoNet-6cee73f3`，`N_test = 800`, `M = 480` 支持槽，测试整体 `MAE = 53.1 m`）执行零侵入纯推理导出，按排序后真值距离分位数 `[0.05, 0.25, 0.50, 0.75, 0.95]` 确定性选取 5 个跨越 Near / Mid / Far 的代表性测试查询窗口（导出至 [`6cee73f3_factor_logits.npz`](../../output/data/topic09-field-baselines-summary/fig4d_kernel_factors/6cee73f3_factor_logits.npz) 与 [`.json`](../../output/data/topic09-field-baselines-summary/fig4d_kernel_factors/6cee73f3_factor_logits.json)）：

- **数值一致性零偏差验证**：
  - `parity_max_abs_diff = 0.00e+00`（`pred_norm` 与 `model(x)` 比特级完全一致）
  - `factor_reconstruction_f32_max_abs_diff = 0.00e+00`（与前向 float32 运算序逐元素完全一致）
  - `factor_reconstruction_max_abs_diff = 1.31e-06`（float64 重算差，源自 `|total_logits| > 16.0` 时 IEEE-754 float32 ULP `1.91e-6` 舍入）
  - `softmax_weights_max_abs_diff = 2.67e-09`

| Query Index | 距离分区 | 真值距离 (km) | 预测距离 (km) | 误差 (m) | `y_nw` / `y_proto` / `y_ld` (km) | `w_ld` | `ψ` | `γ_rad` |
|---:|:---:|---:|---:|---:|---|---:|---:|---:|
| `#759` | `Near` | `0.9178` | `0.9434` | `+25.6` | `0.9536 / 0.9435 / 0.9432` | `0.2512` | `0.3851` | `0.3532` |
| `#599` | `Near` | `1.0401` | `1.1481` | `+108.0` | `1.1488 / 1.1502 / 1.1418` | `0.2513` | `0.3851` | `0.3531` |
| `#399` | `Mid` | `1.3372` | `1.3584` | `+21.2` | `1.3554 / 1.3708 / 1.3214` | `0.2516` | `0.3849` | `0.3535` |
| `#200` | `Far` | `1.7166` | `1.6939` | `-22.6` | `1.6652 / 1.6830 / 1.7264` | `0.2518` | `0.3849` | `0.3536` |
| `#40` | `Far` | `2.0517` | `1.9963` | `-55.4` | `1.9718 / 1.9919 / 2.0096` | `0.2517` | `0.3846` | `0.3539` |

![专题 09 Task 9.4 (Fig. 4d) `6cee73f3` 逐支持槽乘积核因子与归一化注意力权重](figures/topic09-fig4d-product-kernel-factors.png)

沿排序后支持集距离轴（`480` 槽）可见：方向余弦项 `dir_logits` 与 Stage-1 条纹乘积项 `+str_logits_contrib` 在真值距离邻域同相叠加形成陡峭单峰，负径向对数声压罚项 `-rad_penalty` 进一步压低异距离远端旁瓣，使最终 `softmax` 权重精准聚焦于真值距离附近——按逆参与比（Inverse Participation Ratio）$N_{\mathrm{eff}} = (\sum_{j=1}^{480} w_j^2)^{-1}$ 度量，图 4(d) 所绘 3 个代表性查询（Near `#759` / Mid `#399` / Far `#200`）的有效支持度为 **`N_eff = 72–85 / 480`**（`#399`: `72.0`、`#759`: `80.0`、`#200`: `85.1`），上表全部 5 个导出查询的有效支持度为 **`N_eff = 56.5–93.0 / 480`**（`#40`: `56.5`、`#599`: `93.0`），为论文 Fig. 4(d) 提供了真实无伪造的逐槽实测数据支撑。

---

## 附录：专题 09 全部 60 组正式远端运行完整 `<run_id>` 溯源表

全部 60 个运行均锁定 `topic09_source_sha256 = 6d243bb0c1bf4b5782b473360b6816aa549b12caa7277eb34c0ac5a5d0537de0` 与 `uv_lock_sha256 = fffb003561f1d581476a8f5cf7774a1c5e35e5377b3c7fd38d083c117c3fe45f`，且 `delivery-verification.json == PASS`：

| # | Task | 象限 | 密度 (`stride`) | 种子 | `data_generation` | Run ID | 实测 MAE (m) |
|---:|---|---|---|---|---|---|---|
| 1 | `task91` | `Q1` | `100%` (`s=1`) | `2026` | `SKIP` | `20261120T060600Z-base-before-SCM-NiuFNN+ACA_Paper+LD_Paper+MTCL_Paper-29223ff3` | Niu `180.17` / ACA `268.90` / LD `151.24` / MTCL `124.74` |
| 2 | `task91` | `Q1` | `100%` (`s=1`) | `2027` | `SKIP` | `20261120T061335Z-base-before-SCM-NiuFNN+ACA_Paper+LD_Paper+MTCL_Paper-56101e15` | Niu `179.18` / ACA `97.04` / LD `152.32` / MTCL `125.83` |
| 3 | `task91` | `Q1` | `100%` (`s=1`) | `2028` | `SKIP` | `20261120T062116Z-base-before-SCM-NiuFNN+ACA_Paper+LD_Paper+MTCL_Paper-550aff02` | Niu `180.66` / ACA `97.42` / LD `155.40` / MTCL `121.15` |
| 4 | `task91` | `Q1` | `50%` (`s=2`) | `2026` | `SKIP` | `20261120T055005Z-base-before-SCM-NiuFNN+ACA_Paper+LD_Paper+MTCL_Paper-2fd7b526` | Niu `181.38` / ACA `134.20` / LD `150.03` / MTCL `133.59` |
| 5 | `task91` | `Q1` | `50%` (`s=2`) | `2027` | `SKIP` | `20261120T055518Z-base-before-SCM-NiuFNN+ACA_Paper+LD_Paper+MTCL_Paper-a0d1624f` | Niu `181.49` / ACA `131.86` / LD `156.15` / MTCL `131.83` |
| 6 | `task91` | `Q1` | `50%` (`s=2`) | `2028` | `SKIP` | `20261120T060045Z-base-before-SCM-NiuFNN+ACA_Paper+LD_Paper+MTCL_Paper-67baecae` | Niu `182.09` / ACA `85.66` / LD `151.26` / MTCL `121.19` |
| 7 | `task91` | `Q1` | `25%` (`s=4`) | `2026` | `SKIP` | `20261120T053617Z-base-before-SCM-NiuFNN+ACA_Paper+LD_Paper+MTCL_Paper-5595dea2` | Niu `179.42` / ACA `210.13` / LD `159.03` / MTCL `123.16` |
| 8 | `task91` | `Q1` | `25%` (`s=4`) | `2027` | `SKIP` | `20261120T054132Z-base-before-SCM-NiuFNN+ACA_Paper+LD_Paper+MTCL_Paper-b58445a0` | Niu `180.06` / ACA `106.23` / LD `157.75` / MTCL `132.44` |
| 9 | `task91` | `Q1` | `25%` (`s=4`) | `2028` | `SKIP` | `20261120T054552Z-base-before-SCM-NiuFNN+ACA_Paper+LD_Paper+MTCL_Paper-cee183fe` | Niu `180.08` / ACA `82.61` / LD `154.30` / MTCL `120.39` |
| 10 | `task91` | `Q1` | `12.5%` (`s=8`) | `2026` | `PASS` | `20261120T044636Z-base-before-SCM-NiuFNN+ACA_Paper+LD_Paper+MTCL_Paper-22e4140a` | Niu `175.49` / ACA `215.27` / LD `146.66` / MTCL `130.18` |
| 11 | `task91` | `Q1` | `12.5%` (`s=8`) | `2027` | `SKIP` | `20261120T052821Z-base-before-SCM-NiuFNN+ACA_Paper+LD_Paper+MTCL_Paper-c020658b` | Niu `175.74` / ACA `163.02` / LD `176.50` / MTCL `132.45` |
| 12 | `task91` | `Q1` | `12.5%` (`s=8`) | `2028` | `SKIP` | `20261120T053216Z-base-before-SCM-NiuFNN+ACA_Paper+LD_Paper+MTCL_Paper-e0ef7291` | Niu `176.75` / ACA `194.46` / LD `159.78` / MTCL `124.45` |
| 13 | `task91` | `Q2` | `100%` (`s=1`) | `2026` | `SKIP` | `20261120T070322Z-base-after-SCM-NiuFNN+ACA_Paper+LD_Paper+MTCL_Paper-eae989eb` | Niu `167.64` / ACA `139.45` / LD `230.58` / MTCL `159.32` |
| 14 | `task91` | `Q2` | `100%` (`s=1`) | `2027` | `SKIP` | `20261120T071019Z-base-after-SCM-NiuFNN+ACA_Paper+LD_Paper+MTCL_Paper-c1fee253` | Niu `166.37` / ACA `139.39` / LD `196.44` / MTCL `159.03` |
| 15 | `task91` | `Q2` | `100%` (`s=1`) | `2028` | `SKIP` | `20261120T071724Z-base-after-SCM-NiuFNN+ACA_Paper+LD_Paper+MTCL_Paper-c285ed01` | Niu `166.90` / ACA `151.42` / LD `246.53` / MTCL `163.49` |
| 16 | `task91` | `Q2` | `50%` (`s=2`) | `2026` | `SKIP` | `20261120T064814Z-base-after-SCM-NiuFNN+ACA_Paper+LD_Paper+MTCL_Paper-acf4e50f` | Niu `168.10` / ACA `151.83` / LD `206.05` / MTCL `152.79` |
| 17 | `task91` | `Q2` | `50%` (`s=2`) | `2027` | `SKIP` | `20261120T065321Z-base-after-SCM-NiuFNN+ACA_Paper+LD_Paper+MTCL_Paper-8510d9f9` | Niu `167.33` / ACA `136.43` / LD `240.49` / MTCL `166.99` |
| 18 | `task91` | `Q2` | `50%` (`s=2`) | `2028` | `SKIP` | `20261120T065818Z-base-after-SCM-NiuFNN+ACA_Paper+LD_Paper+MTCL_Paper-ca88527b` | Niu `167.07` / ACA `200.14` / LD `237.40` / MTCL `163.49` |
| 19 | `task91` | `Q2` | `25%` (`s=4`) | `2026` | `SKIP` | `20261120T063605Z-base-after-SCM-NiuFNN+ACA_Paper+LD_Paper+MTCL_Paper-25ac0987` | Niu `162.64` / ACA `191.13` / LD `235.21` / MTCL `186.39` |
| 20 | `task91` | `Q2` | `25%` (`s=4`) | `2027` | `SKIP` | `20261120T064006Z-base-after-SCM-NiuFNN+ACA_Paper+LD_Paper+MTCL_Paper-39757e7e` | Niu `162.74` / ACA `159.26` / LD `202.80` / MTCL `150.46` |
| 21 | `task91` | `Q2` | `25%` (`s=4`) | `2028` | `SKIP` | `20261120T064411Z-base-after-SCM-NiuFNN+ACA_Paper+LD_Paper+MTCL_Paper-1913c77c` | Niu `163.36` / ACA `255.58` / LD `187.08` / MTCL `158.29` |
| 22 | `task91` | `Q2` | `12.5%` (`s=8`) | `2026` | `PASS` | `20261120T045052Z-base-after-SCM-NiuFNN+ACA_Paper+LD_Paper+MTCL_Paper-3e506bb4` | Niu `161.44` / ACA `261.03` / LD `197.72` / MTCL `172.41` |
| 23 | `task91` | `Q2` | `12.5%` (`s=8`) | `2027` | `SKIP` | `20261120T062852Z-base-after-SCM-NiuFNN+ACA_Paper+LD_Paper+MTCL_Paper-48f19f82` | Niu `159.76` / ACA `222.98` / LD `164.93` / MTCL `155.04` |
| 24 | `task91` | `Q2` | `12.5%` (`s=8`) | `2028` | `SKIP` | `20261120T063221Z-base-after-SCM-NiuFNN+ACA_Paper+LD_Paper+MTCL_Paper-917e56ab` | Niu `161.39` / ACA `215.99` / LD `155.98` / MTCL `148.50` |
| 25 | `task91` | `Q3` | `100%` (`s=1`) | `2026` | `SKIP` | `20261120T084523Z-base-before-SCM-NiuFNN+ACA_Paper+LD_Paper+MTCL_Paper-2d468f71` | Niu `81.75` / ACA `112.14` / LD `88.63` / MTCL `73.32` |
| 26 | `task91` | `Q3` | `100%` (`s=1`) | `2027` | `SKIP` | `20261120T090414Z-base-before-SCM-NiuFNN+ACA_Paper+LD_Paper+MTCL_Paper-8f9ed24b` | Niu `82.33` / ACA `117.61` / LD `91.11` / MTCL `67.72` |
| 27 | `task91` | `Q3` | `100%` (`s=1`) | `2028` | `SKIP` | `20261120T092253Z-base-before-SCM-NiuFNN+ACA_Paper+LD_Paper+MTCL_Paper-06416c5a` | Niu `82.99` / ACA `88.77` / LD `88.68` / MTCL `71.18` |
| 28 | `task91` | `Q3` | `50%` (`s=2`) | `2026` | `SKIP` | `20261120T080821Z-base-before-SCM-NiuFNN+ACA_Paper+LD_Paper+MTCL_Paper-2a01ae1a` | Niu `84.41` / ACA `287.22` / LD `88.38` / MTCL `66.18` |
| 29 | `task91` | `Q3` | `50%` (`s=2`) | `2027` | `SKIP` | `20261120T082039Z-base-before-SCM-NiuFNN+ACA_Paper+LD_Paper+MTCL_Paper-f9972409` | Niu `83.83` / ACA `106.96` / LD `101.35` / MTCL `73.12` |
| 30 | `task91` | `Q3` | `50%` (`s=2`) | `2028` | `SKIP` | `20261120T083251Z-base-before-SCM-NiuFNN+ACA_Paper+LD_Paper+MTCL_Paper-dfd34086` | Niu `84.69` / ACA `106.10` / LD `89.82` / MTCL `65.91` |
| 31 | `task91` | `Q3` | `25%` (`s=4`) | `2026` | `SKIP` | `20261120T074007Z-base-before-SCM-NiuFNN+ACA_Paper+LD_Paper+MTCL_Paper-85a39c7d` | Niu `84.47` / ACA `188.38` / LD `96.25` / MTCL `79.95` |
| 32 | `task91` | `Q3` | `25%` (`s=4`) | `2027` | `SKIP` | `20261120T074933Z-base-before-SCM-NiuFNN+ACA_Paper+LD_Paper+MTCL_Paper-4b0f2745` | Niu `84.81` / ACA `128.55` / LD `101.98` / MTCL `73.42` |
| 33 | `task91` | `Q3` | `25%` (`s=4`) | `2028` | `SKIP` | `20261120T075858Z-base-before-SCM-NiuFNN+ACA_Paper+LD_Paper+MTCL_Paper-22e4a9cc` | Niu `85.72` / ACA `182.55` / LD `86.91` / MTCL `61.03` |
| 34 | `task91` | `Q3` | `12.5%` (`s=8`) | `2026` | `PASS` | `20261120T045511Z-base-before-SCM-NiuFNN+ACA_Paper+LD_Paper+MTCL_Paper-d8eace0d` | Niu `89.91` / ACA `243.85` / LD `96.75` / MTCL `68.54` |
| 35 | `task91` | `Q3` | `12.5%` (`s=8`) | `2027` | `SKIP` | `20261120T072420Z-base-before-SCM-NiuFNN+ACA_Paper+LD_Paper+MTCL_Paper-fd9b6fc8` | Niu `89.35` / ACA `205.27` / LD `151.54` / MTCL `74.34` |
| 36 | `task91` | `Q3` | `12.5%` (`s=8`) | `2028` | `SKIP` | `20261120T073221Z-base-before-SCM-NiuFNN+ACA_Paper+LD_Paper+MTCL_Paper-f0527303` | Niu `93.03` / ACA `224.60` / LD `88.76` / MTCL `70.52` |
| 37 | `task91` | `Q4` | `100%` (`s=1`) | `2026` | `SKIP` | `20261120T105336Z-base-after-SCM-NiuFNN+ACA_Paper+LD_Paper+MTCL_Paper-ea9a806f` | Niu `80.20` / ACA `183.00` / LD `92.30` / MTCL `101.55` |
| 38 | `task91` | `Q4` | `100%` (`s=1`) | `2027` | `SKIP` | `20261120T111011Z-base-after-SCM-NiuFNN+ACA_Paper+LD_Paper+MTCL_Paper-9561d03f` | Niu `80.20` / ACA `168.97` / LD `86.17` / MTCL `82.23` |
| 39 | `task91` | `Q4` | `100%` (`s=1`) | `2028` | `SKIP` | `20261120T112649Z-base-after-SCM-NiuFNN+ACA_Paper+LD_Paper+MTCL_Paper-de10f2b5` | Niu `79.47` / ACA `160.94` / LD `91.05` / MTCL `101.92` |
| 40 | `task91` | `Q4` | `50%` (`s=2`) | `2026` | `SKIP` | `20261120T102045Z-base-after-SCM-NiuFNN+ACA_Paper+LD_Paper+MTCL_Paper-38dc9e31` | Niu `78.55` / ACA `189.31` / LD `90.97` / MTCL `79.83` |
| 41 | `task91` | `Q4` | `50%` (`s=2`) | `2027` | `SKIP` | `20261120T103140Z-base-after-SCM-NiuFNN+ACA_Paper+LD_Paper+MTCL_Paper-c769bf18` | Niu `80.81` / ACA `157.66` / LD `147.57` / MTCL `78.59` |
| 42 | `task91` | `Q4` | `50%` (`s=2`) | `2028` | `SKIP` | `20261120T104235Z-base-after-SCM-NiuFNN+ACA_Paper+LD_Paper+MTCL_Paper-edfda874` | Niu `79.55` / ACA `235.14` / LD `101.81` / MTCL `95.53` |
| 43 | `task91` | `Q4` | `25%` (`s=4`) | `2026` | `SKIP` | `20261120T095547Z-base-after-SCM-NiuFNN+ACA_Paper+LD_Paper+MTCL_Paper-c85f3fbb` | Niu `81.25` / ACA `229.34` / LD `111.95` / MTCL `109.39` |
| 44 | `task91` | `Q4` | `25%` (`s=4`) | `2027` | `SKIP` | `20261120T100402Z-base-after-SCM-NiuFNN+ACA_Paper+LD_Paper+MTCL_Paper-d428c67a` | Niu `80.39` / ACA `129.73` / LD `124.05` / MTCL `77.69` |
| 45 | `task91` | `Q4` | `25%` (`s=4`) | `2028` | `SKIP` | `20261120T101223Z-base-after-SCM-NiuFNN+ACA_Paper+LD_Paper+MTCL_Paper-7a99964e` | Niu `80.06` / ACA `183.94` / LD `131.82` / MTCL `103.61` |
| 46 | `task91` | `Q4` | `12.5%` (`s=8`) | `2026` | `PASS` | `20261120T043546Z-base-after-SCM-NiuFNN+ACA_Paper+LD_Paper+MTCL_Paper-23de6174` | Niu `81.91` / ACA `211.18` / LD `116.99` / MTCL `112.14` |
| 47 | `task91` | `Q4` | `12.5%` (`s=8`) | `2027` | `SKIP` | `20261120T094147Z-base-after-SCM-NiuFNN+ACA_Paper+LD_Paper+MTCL_Paper-aa46e412` | Niu `81.68` / ACA `179.05` / LD `151.69` / MTCL `107.14` |
| 48 | `task91` | `Q4` | `12.5%` (`s=8`) | `2028` | `SKIP` | `20261120T094849Z-base-after-SCM-NiuFNN+ACA_Paper+LD_Paper+MTCL_Paper-eb859f77` | Niu `80.42` / ACA `239.99` / LD `127.38` / MTCL `101.82` |
| 49 | `task92` | `Q5` | `100%` (`s=1`) | `2026` | `SKIP` | `20261120T052416Z-base-before-RBD-NiuFNN-381464f2` | NiuFNN `121.61` |
| 50 | `task92` | `Q5` | `100%` (`s=1`) | `2027` | `SKIP` | `20261120T052529Z-base-before-RBD-NiuFNN-feb740df` | NiuFNN `123.52` |
| 51 | `task92` | `Q5` | `100%` (`s=1`) | `2028` | `SKIP` | `20261120T052659Z-base-before-RBD-NiuFNN-de272df9` | NiuFNN `122.89` |
| 52 | `task92` | `Q5` | `50%` (`s=2`) | `2026` | `SKIP` | `20261120T052045Z-base-before-RBD-NiuFNN-848f9773` | NiuFNN `118.64` |
| 53 | `task92` | `Q5` | `50%` (`s=2`) | `2027` | `SKIP` | `20261120T052209Z-base-before-RBD-NiuFNN-445d5413` | NiuFNN `120.31` |
| 54 | `task92` | `Q5` | `50%` (`s=2`) | `2028` | `SKIP` | `20261120T052312Z-base-before-RBD-NiuFNN-92829f95` | NiuFNN `119.90` |
| 55 | `task92` | `Q5` | `25%` (`s=4`) | `2026` | `SKIP` | `20261120T051646Z-base-before-RBD-NiuFNN-e7c601b6` | NiuFNN `119.65` |
| 56 | `task92` | `Q5` | `25%` (`s=4`) | `2027` | `SKIP` | `20261120T051802Z-base-before-RBD-NiuFNN-6f58cb09` | NiuFNN `121.89` |
| 57 | `task92` | `Q5` | `25%` (`s=4`) | `2028` | `SKIP` | `20261120T051924Z-base-before-RBD-NiuFNN-3b9542ab` | NiuFNN `135.58` |
| 58 | `task92` | `Q5` | `12.5%` (`s=8`) | `2026` | `SKIP` | `20261120T044521Z-base-before-RBD-NiuFNN-ca43a081` | NiuFNN `239.40` |
| 59 | `task92` | `Q5` | `12.5%` (`s=8`) | `2027` | `SKIP` | `20261120T050610Z-base-before-RBD-NiuFNN-66a7e63d` | NiuFNN `254.08` |
| 60 | `task92` | `Q5` | `12.5%` (`s=8`) | `2028` | `SKIP` | `20261120T051531Z-base-before-RBD-NiuFNN-a72be6c1` | NiuFNN `223.14` |
