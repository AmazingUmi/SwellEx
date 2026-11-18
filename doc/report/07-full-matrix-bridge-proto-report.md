# 专题七：`haiqin` 数据集重整归位与第一组 `4×2×4×2` 全矩阵（192 槽位）`complex_BridgeProtoNet` 实证报告

**实验日期**：`2026-11-16` 至 `2026-11-17`  
**工作流包**：`base_pack`（`haiqin` CUDA，`NVIDIA RTX A5000`，冻结依赖锁 `fffb003561f1d581476a8f5cf7774a1c5e35e5377b3c7fd38d083c117c3fe45f`）  
**`132` 槽位补测门禁与冻结源码摘要**：Quick `20261116T175631Z-base-full-all-all-1647efab`（`PASS`）、Smoke `20261116T175925Z-base-full-all-all-849a0974`（`PASS`，`delivery: PASS`）；全 `132` 组补测运行严格锁定单一源码摘要 `b9b55c465b659ddbc5be14355e2d60ca8874d2b520c7acdd8ce344c6092d8e15`  
**专题 06 复用基线源码摘要**：`f36d84402612f02c3f5679e255dd2a78e53d697400d7ba1eb695382bb7c59b7d`（`PartA2` `main_bs16` 既有 `60` 槽位，`Q1–Q5`）  
**复审修复与底座终态验证（`2026-11-17`）**：经独立交叉复审后，将 [`CORE_GENERATION_SOURCE_PATHS`](../../scripts/data_processing/generation_config.py#L16-L25) 进一步精简至 `generate.py` 的精确 `8` 文件 AST 闭包、修复三项 `paper_study` 迁移路径兼容契约与 `topic07_full_matrix_summary.py` 外部生产者严格门禁、提交 [`topic07_full_matrix_plots.py`](../../scripts/remote_workflow/topic07_full_matrix_plots.py) 并重绘 4 幅 300 DPI 诊断图、将 `haiqin` 全部 `50` 组（`18` 活体 + `32` 归档）缓存目录平滑重键至 `8` 文件哈希（`maintenance/topic07-rekey-20261117/`，`3,864 -> 3,870` 条软链接 `0` 断链），并在代码修复双门禁 `Quick 20261117T035803Z-base-full-all-all-0b694191`（`PASS`，`cdd59204...`）与 `Smoke 20261117T040727Z-base-full-all-all-ba19339f`（`PASS`，`data_generation: SKIP` 命中 `8` 文件缓存，`d242055b...`）后，于文档同步完成的最终冻结快照（`1640c53`，`source_sha256 = b0534f33be6d99c4ea56e83015591f81f6c3c2e77daea87ec18112ab1ec8150a`）再行复验通过最终双门禁 `Quick 20261117T043102Z-base-full-all-all-4d2f99f0`（`PASS`）与 `Smoke 20261117T043350Z-base-full-all-all-1a142f42`（`PASS`，`data_generation: SKIP` 命中 `8` 文件缓存，`delivery-verification` `15/15 PASS`），以及远端全套 `unittest`（`data_processing: 88/88 OK`，`remote_workflow: 219 OK / 3 skipped`，本地账本单测 `27/27 OK`）。  
**执行范围**：Phase 1（数据缓存键收紧、`paper_studies` 白名单与 `108` 份冻结 TOML / 纯标准库五因子分析器及复审修复）、Phase 2（`haiqin` 备份清单、第一/二组缓存重键去重、第三组正式数据迁入 `datasets/paper_studies/`、冗余清理与 `8` 文件再重键）、Phase 3–4（生成缺失 `11` 份核心数据集、完成 `132` 槽位 `complex_BridgeProtoNet` `bs=16` 补测，联合专题 06 `60` 槽位构成全平衡 **`192` 槽位 [`4×2×4×2×3`]** 账本、诊断图与五因子析因统计审计）。  
**汇总证据产物**：[`output/data/topic07-full-matrix-summary/`](../../output/data/topic07-full-matrix-summary/)（`ledger.json`、`summary.json`、`diagnostics.json`、`slot_metrics.csv`、`cell_summary.{csv,md}`、`marginal_summary.{csv,md}`、`anova_five_way.{csv,md}`、`paired_contrasts.{csv,md}`、`zone_decomposition.{csv,md}`、`cache_audit.{csv,md}`）。

---

## 1. 核心发现与工程闭环摘要

1. **缓存体系收敛与存储瘦身**：
   - 将特征生成身份白名单收紧至 [`CORE_GENERATION_SOURCE_PATHS`](../../scripts/data_processing/generation_config.py#L16-L25)（最终复审进一步精简为 `generate.py` 的精确 **`8` 个核心生成文件** AST 传递闭包：`aca_author_features.py`、`aca_features.py`、`feature_math.py`、`generate.py`、`generation_config.py`、`generation_core.py`、`input_contract.py`、`pressure_features.py`；初期 `132` 槽位运行时曾暂含 `aca_author_contract.py`、`dataset_validation.py`、`reporting.py`、`h5_utils.py` 共 `12` 项），彻底剥离 `scripts/remote_workflow/validation/*`（如 `quick.py`、`review_parity.py`）、`dataset_validation.py` / `fixtures.py` / `h5_utils.py` 与论文研究专用脚本（`niu2019_*`、`*_study.py`、`kraken.py` 等），同时 `dataset_validation.py` + `fixtures.py` 仍在每次运行通过 `dataset_contract` 照常校验。
   - 在完整落盘清理前清单（`haiqin` 端 `maintenance/topic07-cleanup-20261117/`）后，删除 `12` 个旧顶层哈希目录并将 `datasets/` 整理为第一组活体 `18` 目录（`9 RBD 155.53 MiB` + `9 SCM 1,001.99 MiB` = `1.131 GiB`、`36` 个 `.h5`）与第二组归档 `32` 目录（`6 RBD 787.16 MiB` + `26 SCM 9,656.13 MiB` = `10.20 GiB`、`64` 个 `.h5`），复审后在 `maintenance/topic07-rekey-20261117/` 校验下完成 `50/50` 缓存目录 `8` 文件再重键并全量重指 `3,864 -> 3,870` 条运行软链接（`0` 断链）；将第三组 `ld2022/v1`、`mtcl2026/v1`、`aca2025/v1`、`native_q/v1`、`niu2019/v2` 共 `77` 条迁移资产记录（`78` 个常规文件含顶层 `manifest.json`，`70` 个 `.h5`，`51.176 GiB`）逐文件 SHA256 核验迁入 `datasets/paper_studies/<study>/<version>/`，清理 `9` 处 `runs/*/study/data/` 与全部 `audits/*.h5`，**完整保留 `runs/` 下全部 `4,120` 个 `.pt` 检查点（含历史、专题 06 与专题 07 全部模型权重）、`audits/` JSON/`16` 个 `.pt`/`kraken.exe`/`field.exe` 与 `studies/.../J1341145.vla.21els.sio.gz`**，`haiqin` 可用磁盘空间维持 `780 GiB` 富余（`891G / 1.8T` 已用）。
2. **Wave 1 + Wave 2 严禁 `--no-cache` 全量闭合**：
   - Wave 1 率先针对缺失 `11` 份数据集（`7 RBD + 4 SCM`）各跑通 `f100_s2026` 首跑（`11/11` `PASS`、`reused=False`、`data_generation=PASS`），随后 Wave 2 跑完其余 `121` 个槽位（`121/121` `PASS`、`reused=True`、`data_generation=SKIP`）；全 `132` 槽位均匹配唯一 `source_sha256`（`b9b55c465b659ddbc5be14355e2d60ca8874d2b520c7acdd8ce344c6092d8e15`）且全部 `delivery-verification.json` 为 `PASS`。
3. **成功解耦专题 06 的“宽带–多快拍”混淆（五因子析因 ANOVA $R^2 = 88.13\%$）**：
   - 在专题 06 中，`Q3/Q4` 同时将频点从 `22` 增至 `64`（`mel`）并将时间窗从 `1s` 增至 `9s`（`17×1s` 快拍），导致宽带增益与长窗增益不可分。专题 07 在完全平衡的 **`192` 槽位**（`bandwidth × window × direction × method × stride × seed = 2×2×2×2×4×3`）上揭示了三个主导规律：
     1. **特征路线（`method`：`D`，占 MAE 总方差 `23.79%`，$\eta_p^2 = 0.667$）与窗长–路线交互（`window*method`：`B*D`，占 `15.02%`，$\eta_p^2 = 0.559$）主导精度格局**：`SCM` 总体显著优于 `RBD`（`94.73 ± 20.52 m` vs `121.48 ± 27.15 m`，配对差 `+26.75 m`、胜率 `83/96`、$p = 8.73\times 10^{-13}$）。但**仅在 `SCM × f64 × s9`（17 快拍非相干协方差平均）三因子协同条件下误差大幅坍落至全局冠军 `68.14 ± 9.57 m`**（且在小样本 `12.5%` 下仅从 `61.64 m` 退化至 `76.44 m`，全矩阵最抗退化）。
     2. **`1s` 短窗宽带下 `RBD` 与 `SCM` 几乎打平，但 `9s` 相干长窗 FFT 会剧烈损害移动声源下的 `RBD`**：在 `s1` 单帧、`f64` 宽带条件下，`RBD` 与 `SCM` 总体统计无显著差异（`102.82 m` vs `103.56 m`，配对差 `-0.74 m`, `95% CI [-6.66, +5.18]`, $p = 0.799$），且在全量 `100%` 监督下 **`f64_s1_after_RBD`（`62.29 ± 2.01 m`）与 `f64_s1_before_RBD`（`88.22 ± 7.07 m`）甚至略低于同条件 `SCM`（`67.55 m` / `96.79 m`）**。但当拉长至 `s9`（`9s` 相干长窗 Hann FFT，$\Delta f = 1/9\text{ Hz}$）时，`RBD` 在 `f22`（`+18.41 m`，`24/24` 例全部退化）与 `f64`（`+35.20 m`，`24/24` 例全部退化）上全线恶化；而 **`SCM` 若无宽带仅做 `f22 × s9`（`17×1s`）亦未见改善（`105.63 m` vs `101.61 m`，`+4.02 m`, $p=0.038$）**。
     3. **频带宽度（`bandwidth`：`A`）主导系统性边界偏置能占比（占 `bias_energy_share` 总方差 `74.79%`，$\eta_p^2 = 0.962$，保守细胞均值检验 $F_{1,16}=2439.22$）**：将窄带 `f22` 扩至宽带 `f64` 使 `Bias²/RMSE²` 由 **`57.70% ± 16.75%`** 骤降至 **`10.68% ± 9.80%`**（`96/96` 对全胜，均值差 `-47.0%`, $p=6.99\times 10^{-52}$），`|Bias|` 从 `96.31 m` 降至 `43.82 m`；但另一方面，高维 `64` 频单帧矩阵在 `s1` 小样本下的随机方差显著放大（`Debiased RMSE`：`f64 139.91 m` vs `f22 84.89 m`），唯有多快拍协方差平均（`SCM f64 s9`）能同时压低 `|Bias|`（`30.15 m`）与 `Debiased RMSE`（`79.51 m`）。

---

## 2. Phase 1–2：缓存架构重构与 `haiqin` 数据归位核验

### 2.1 缓存键白名单收紧与 `paper_studies` 路径支持

- 修改 [`generation_config.py`](../../scripts/data_processing/generation_config.py)、[`generation_core.py`](../../scripts/data_processing/generation_core.py) 与 [`worker.py`](../../scripts/remote_workflow/worker.py)：`source_manifest()` 与 `Worker.data_identity()` 均统一锚定 `CORE_GENERATION_SOURCE_PATHS`（复审最终收敛至 `generate.py` 的 `8` 份 AST 核心闭包源码），彻底移除 `data_identity.json` 与 `method_identities` 中的 `validator_sources` 字段；同步扩展 [`paper_study_runtime.py`](../../scripts/remote_workflow/paper_study_runtime.py) 与 [`paper_study_niu.py`](../../scripts/remote_workflow/paper_study_niu.py) 路径白名单以接纳 `datasets/paper_studies/`，并在复审中补齐 [`paper_study_q_data.py`](../../scripts/remote_workflow/paper_study_q_data.py#L80-L85)（允许指向 `datasets/archive/SCM/` 的 `review_20261109` 符号链接）、[`paper_study_q_target.py`](../../scripts/remote_workflow/paper_study_q_target.py#L56-L169)（支持读取迁移后的 `datasets/paper_studies/native_q/v<N>/` 并在当前运行目录重映射 `ACA_Author` 清单）与 [`paper_study_niu.py`](../../scripts/remote_workflow/paper_study_niu.py#L42-L246)（将已迁出 `audits/topic02-niu2019-*` 路径严格映射至 `datasets/paper_studies/niu2019/v<N>/` 且保持 SHA256 与盲测隔离）三项迁移兼容契约。
- 更新/新增单元测试 [`test_remote.py`](../../scripts/remote_workflow/tests/test_remote.py)、[`test_topic07_cache_and_allowlist.py`](../../scripts/remote_workflow/tests/test_topic07_cache_and_allowlist.py)（含 `generate.py` AST 闭包自动核验）、[`test_paper_study_{q,niu}.py`](../../scripts/remote_workflow/tests/test_paper_study_q.py)、[`test_topic07_full_matrix_summary.py`](../../scripts/remote_workflow/tests/test_topic07_full_matrix_summary.py)（补严 `--strict-cache-audit` 外部生产者拒绝逻辑）及绘图脚本 [`topic07_full_matrix_plots.py`](../../scripts/remote_workflow/topic07_full_matrix_plots.py)；`haiqin` 端 `data_processing`（`88/88 OK`）、`remote_workflow`（`219 OK, 3 skipped`；本地含 `output/data/` 账本单测 `27/27 OK`）及双门禁（`132` 槽位期 `1647efab`/`849a0974`；复审 `8` 文件修复后 `0b694191`/`ba19339f` `data_generation: SKIP`）均全项 `PASS`。

### 2.2 `haiqin` 存储清理、重键迁移与保留检查点审计

| 资产组别 | 清理/迁移前状态（`maintenance/topic07-cleanup-20261117/` 备份） | Phase 2 归位 / Phase 3 补齐及 `8` 文件再重键后状态 | 完整性与安全核验 |
|---|---|---|---|
| **第一组：主线核心 `4×2×4×2`（16 数据集 + `full`）** | `Q1–Q5` 存在多份重复旧缓存副本（`70` 个 `SCM` + `18` 个 `RBD` 中混杂重复），另加 `12` 个旧顶层目录 | 仅保留 `Q1–Q5` + `full` 唯一 `1` 份，Phase 3 补齐缺失 `11` 份后全 `18` 目录（`RBD 9` 目录 / `155.53 MiB`；`SCM 9` 目录 / `1,001.99 MiB`）已平滑重键至最终 `8` 文件哈希 | `16` 份核心数据集零重复；Wave 1 生成 `11` 次、Wave 2 复用 `121` 次，总 `132` 槽位均通过 `--strict-cache-audit`；`Smoke ba19339f` 复验 `8` 文件缓存 `SKIP` 命中 |
| **第二组：工程/外设/审查归档** | `full_interleaved`、`train_after`、`review_20261109`、`scm_multisnapshot`、`teststep1s` 等分散多份旧哈希目录 | 每类最新 `1` 份校验 SHA256 后归档至 `datasets/archive/{RBD,SCM}/<new_key>/`（`32` 组归档 / `64` 个 `.h5` / `10.20 GiB`；`6 RBD 787.16 MiB` + `26 SCM 9,656.13 MiB`）并连同 `7` 组迁移锚点（`39` 条记录）全量重键至 `8` 文件键 | `3,864 -> 3,870` 条 `runs/*/project/outputs/Datasets/` 软链接全量重指，`0` 断链、`0` 冗余非符号链接文件；旧顶层 `12` 目录彻底删除 |
| **第三组：完整论文方法研究数据** | `ld2022`、`mtcl2026`、`aca2025`、`native_q` 的 `.h5` 分散在 `runs/*/study/data/`，`niu2019` 等在 `audits/` | 全数校验迁入 `datasets/paper_studies/{ld2022/v1, mtcl2026/v1, aca2025/v1, native_q/v1, niu2019/v2}/`（`manifest.json` 登记 `77` 文件、顶层共 `78` 常规文件 / `70` 个 `.h5` / `51.176 GiB`）后清理 `9` 处 `runs/*/study/data/` 与全部 `audits/*.h5` | 实测 `native_q` `Q1/Q3`（`e4d66a80` vs `7ff24d43`）与 `Q2/Q4`（`5add16b8` vs `d1c26d34`）均逐文件保真独立存储；`runs/` 保留 **`4,120` 个 `.pt` 检查点**（`72.895 GiB`，`0` 断链），`audits/` 保留 JSON/`16` 个 `.pt`/`kraken.exe`/`field.exe`，`studies/` 保留 `J1341145.vla.21els.sio.gz` |

---

## 3. 实验设计对称性与物理机制边界说明

本专题 `108` 份新冻结预设（[`scripts/remote_workflow/presets/small_sample_generalization/topic07_full_matrix/`](../../scripts/remote_workflow/presets/small_sample_generalization/topic07_full_matrix/README.md)）驱动 **`132` 组补测槽位**（其中 `f64_s1_before/` 与 `f64_s1_after/` 按 `--method RBD` 与 `--method SCM` 分别独立运行，保持单路运行可追溯性），与专题 06 `PartA2`（`main_bs16`）的 **`60` 槽位**联合构成完整 `2 × 2 × 2 × 2 × 4 × 3 = 192` 平衡设计：

1. **物理尺度差异显式披露（`SCM 9s` vs `RBD 9s`）**：
   - **`SCM s9`（`ns=17, ov=15, dur=1.0s, step=0.5s`）**：先在 `1s` 短快拍（`1500` 点 Hann 窗，频率分辨率 $\Delta f = 1\text{ Hz}$）上提取单位范数复声压，再对跨度 `9.0s` 内的 `17` 个快拍外积 $\mathbf{p}_k\mathbf{p}_k^H$ 做**非相干协方差统计平均**；增益来自抑制快拍间随机相位起伏与背景噪声，不破坏 `1s` 尺度内的空间相干结构。
   - **`RBD s9`（`dur=9.0s, step=1.0s`）**：对长达 $9.0\times 1500 = 13500$ 点的单一长窗做**相干长窗 Hann FFT**（频率步长细化至 $\Delta f = 1/9\text{ Hz}$），再在每个最邻近频 bin 上做拷贝场/平面波波束形成并选取主峰波束 `bestbeam`。
   - **时间坐标对齐与样本预算 / 频格差异显式披露**：
     1. *同窗长跨路线对齐*：`RBD 9s`（`[0,9], [1,10], ...`）与 `SCM 9s` 共享完全相同的 `4,492` 个候选窗中心（`4.5s, 5.5s, ...`，步长 `1.0s`），因此同方向下 `RBD s9` 与 `SCM s9` 的实际训练集规模（`before`: `560 -> 281 -> 141 -> 71`；`after`: `480 -> 241 -> 121 -> 61`）、`periodic_blocked` 验证集（`before 160` / `after 140`）与测试集（`before 700` / `after 800`）100% 逐样本一致。
     2. *`s9` vs `s1` 的 `val_gap_s=9.0` 样本量与 `rho_sup` 伴随差异（Medium 级设计耦合）*：相较 `s1`（`val_gap_s=1.0`，`before 640->81` / `after 560->71`），`s9`（`val_gap_s=9.0`）为维持无重叠支持而在 `5` 个固定验证块两侧各额外剥离 `8` 窗（共 `80` 窗），使实际训练样本减少 **`-12.5%`**（`before`）和 **`-14.3%`**（`after`），`bs=16` 下 `steps_per_epoch` 同步降至 `35/18/9/5`（`before`）与 `30/15/8/4`（`after`），并使 `ComplexBridgeProtoNet._compute_rho_sup` 在 `50%`/`25%` 密度下调（`before`: `0.7676->0.6907` / `0.3690->0.2924`；`after`: `0.6907->0.6020` / `0.2924->0.2040`；`100%` 保持 `1.0`、`12.5%` 保持 `0.0`）。同时 `direction`（`before` vs `after`）评估互异测试航段（`700` 窗［Near/Mid/Far `220/256/224`］ vs `800` 窗［`287/278/235`］）。
     3. *`f64_s9`（`mel64`）跨路线 FFT 频格差异*：在 `mel64` 下，`SCM s9`（`1s` 快拍，$\Delta f=1\text{ Hz}$）吸附至整数 Hz 频格（最大偏移 `0.493868 Hz`、均值 `0.219992 Hz`，Hann ENBW `1.5 Hz`），而 `RBD s9`（`9s` 长窗，$\Delta f=1/9\text{ Hz}$）吸附至 `1/9 Hz` 频格（最大偏移 `0.055443 Hz`、均值 `0.026067 Hz`，Hann ENBW `~0.167 Hz`）。两者仅 **`11/64` 频点完全重合**（`53/64` 频点偏差最高达 `0.444444 Hz`，均值 `0.220486 Hz`；`dataset_validation.py:582-598` 在 `Ns!=1` 或单路线模式下跳过 `crossroute_check`）。
2. **网络容量与超参数锁定**：全部 `192` 槽位均为 Full `complex_BridgeProtoNet`（四项开关 `radial_clean`、`striation_product`、`hybrid_ld_readout`、`batch_renorm` 全开），`batch_size=16`、`epochs=100`、`lr=3e-4`、`dropout=0.15`；参数量 `SCM = 168,084`、`RBD = 167,844`（经 `summary.json` 逐槽实核无误）。

---

## 4. 五因子析因方差分析与全矩阵数值结果

### 4.1 平衡五因子固定效应 ANOVA（`192` 槽位，`df_total = 191`）

经纯标准库验证器 [`topic07_full_matrix_summary.py`](../../scripts/remote_workflow/topic07_full_matrix_summary.py) 检验，5 类正交指标的 `sum(all SS) - SS_total` 正交残差均 `< 1.2e-10`。随机种子主效应 `df_seed=2` 仅占总方差 `2.27%`（MAE）、`0.83%`（RMSE）、`0.24%`（`|Bias|`）与 `0.42%`（`Bias²/RMSE²`），模型解释率 $R^2$ 高达 **`88.13%`–`97.00%`**：

| 效应项 | 代码 | df | MAE 方差占比 ($\eta_p^2$, $p$) | RMSE 方差占比 ($\eta_p^2$, $p$) | Debiased RMSE 占比 ($\eta_p^2$, $p$) | `|Bias|` 占比 ($\eta_p^2$, $p$) | `Bias²/RMSE²` 占比 ($\eta_p^2$, $p$) |
|---|---|---:|---|---|---|---|---|
| `bandwidth` (`f22 vs f64`) | `A` | 1 | `3.29%` (`0.217`, `2.36e-08`) | `3.97%` (`0.338`, `4.19e-13`) | **`28.83%`** (`0.825`, `3.10e-50`) | **`45.81%`** (`0.908`, `3.53e-68`) | **`74.79%`** (`0.962`, `2.28e-92`) |
| `window` (`s1 vs s9`) | `B` | 1 | `1.02%` (`0.079`, `0.0012`) | `0.24%` (`0.029`, `0.0512`) | `0.04%` (`0.007`, `0.357`) | `0.61%` (`0.116`, `7.16e-05`) | `0.00%` (`0.000`, `0.988`) |
| `direction` (`before vs after`) | `C` | 1 | `0.17%` (`0.014`, `0.1735`) | `5.64%` (`0.420`, `8.08e-17`) | `0.19%` (`0.029`, `0.051`) | **`19.33%`** (`0.806`, `1.81e-47`) | **`11.20%`** (`0.789`, `4.64e-45`) |
| `method` (`RBD vs SCM`) | `D` | 1 | **`23.79%`** (`0.667`, `2.34e-32`) | **`22.83%`** (`0.746`, `7.44e-40`) | **`18.12%`** (`0.747`, `4.87e-40`) | `2.44%` (`0.344`, `2.22e-13`) | `1.53%` (`0.338`, `4.10e-13`) |
| `stride` (`1, 2, 4, 8`) | `E` | 3 | **`14.72%`** (`0.554`, `2.63e-22`) | **`11.68%`** (`0.600`, `2.48e-25`) | **`10.71%`** (`0.636`, `5.91e-28`) | `1.42%` (`0.234`, `1.80e-07`) | `1.74%` (`0.367`, `1.04e-12`) |
| `window*method` | `B*D` | 1 | **`15.02%`** (`0.559`, `1.78e-24`) | **`15.47%`** (`0.665`, `3.49e-32`) | **`11.48%`** (`0.652`, `4.03e-31`) | `2.36%` (`0.337`, `4.68e-13`) | `0.26%` (`0.081`, `0.0010`) |
| `bandwidth*direction` | `A*C` | 1 | `5.90%` (`0.332`, `7.44e-13`) | **`11.08%`** (`0.587`, `2.36e-26`) | **`11.59%`** (`0.654`, `2.67e-31`) | `5.76%` (`0.554`, `3.40e-24`) | `1.50%` (`0.334`, `5.95e-13`) |
| `bandwidth*stride` | `A*E` | 3 | `6.64%` (`0.359`, `2.52e-12`) | `2.99%` (`0.277`, `4.59e-09`) | `0.70%` (`0.103`, `0.0030`) | `1.88%` (`0.288`, `1.81e-09`) | `2.26%` (`0.430`, `1.50e-15`) |
| `bandwidth*window*method` | `A*B*D` | 1 | `6.57%` (`0.356`, `6.63e-14`) | `6.42%` (`0.452`, `2.11e-18`) | `4.21%` (`0.407`, `3.13e-16`) | `0.77%` (`0.143`, `9.31e-06`) | `0.06%` (`0.019`, `0.116`) |
| `4way+5way` 合并 | — | 16 | `1.54%` (`0.115`, `0.4206`) | `1.63%` (`0.173`, `0.0593`) | `0.71%` (`0.104`, `0.5413`) | `2.48%` (`0.348`, `1.29e-06`) | `0.49%` (`0.141`, `0.2014`) |
| **模型全效应合计** | **`MODEL`** | 63 | **`88.13%`** ($R^2$) | **`92.21%`** ($R^2$) | **`93.87%`** ($R^2$) | **`95.36%`** ($R^2$) | **`97.00%`** ($R^2$) |
| 组内纯种子残差 | `ERROR` | 128 | `11.87%` (`MS=133.9`) | `7.79%` (`MS=253.3`) | `6.13%` (`MS=241.3`) | `4.64%` (`MS=104.7`) | `3.00%` (`MS=0.0033`) |

> **保守 cell-mean 误差检验与固定划分种子残差说明**：组内误差项 `ERROR`（`df=128`）汇总同一 Event S5 固定划分上 `3` 个随机种子（其中存在轻微区组偏移：`Seed 2026=113.95 m` vs `2027=104.88 m`、`2028=105.50 m`，`SS_seed=3283.91` 占 MAE 总方差 `2.275%`、`F=14.928, p=1.52e-6`），故以高阶 `4/5-way`（`df=16`）作保守细胞均值检验误差分母更具抗伪重复性：MAE 主导效应 `D` ($F_{1,16}=246.71, p=3.82\times 10^{-11}$)、`B*D` ($F_{1,16}=155.77, p=1.16\times 10^{-9}$)、`E` ($F_{3,16}=50.89, p=2.09\times 10^{-8}$)、`A*B*D` ($F_{1,16}=68.17, p=3.67\times 10^{-7}$) 与 `Bias²/RMSE²` 上的 `A` ($F_{1,16}=2439.22, p=6.41\times 10^{-19}$)、`C` ($F_{1,16}=365.43, p=1.92\times 10^{-12}$) 均高度稳健。

![五因子 ANOVA 方差贡献分解](figures/topic07-five-way-variance-decomposition.png)

### 4.2 全 16 数据集 × 4 密度（64 评测单元）曲线与 8 层分解

![Topic 07 全矩阵 4x2x4x2 退化曲线](figures/topic07-full-matrix-degradation.png)

按 `(Method × Window × Bandwidth)` 对 `192` 槽位做 8 层聚合（每层包含 `2 方向 × 4 密度 × 3 种子 = 24` 个平衡槽位）：

| 路线 × 窗长 × 频带 | n | MAE (`m`) | RMSE (`m`) | Debiased RMSE (`m`) | Bias (`m`) | `|Bias|` (`m`) | Bias²/RMSE² | Near / Mid / Far MAE (`m`) | `100% -> 12.5%` MAE (`m`, Δ%) |
|---|---:|---:|---:|---:|---:|---:|---:|---|---|
| `SCM | s1 | f22` | 24 | `101.61 ± 10.61` | `114.58 ± 12.48` | `70.07 ± 21.79` | `-4.02 ± 90.77` | `88.68 ± 7.10` | `62.37%` | `82.57 / 105.34 / 115.23` | `98.71 -> 107.66` (`+9.1%`) |
| `SCM | s1 | f64` | 24 | `103.56 ± 22.48` | `152.34 ± 44.52` | `143.76 ± 39.65` | `-24.92 ± 49.13` | `45.18 ± 30.52` | `9.95%` | `78.55 / 100.76 / 131.13` | `82.17 -> 127.96` (`+55.7%`) |
| `SCM | s9 | f22` | 24 | `105.63 ± 6.01` | `116.73 ± 6.26` | `69.03 ± 16.56` | `-10.67 ± 94.30` | `92.04 ± 13.09` | `63.48%` | `77.90 / 109.47 / 128.82` | `107.70 -> 106.05` (`-1.5%`) |
| **`SCM | s9 | f64`** | **24** | **`68.14 ± 9.57`** | **`86.02 ± 13.93`** | `79.51 ± 14.09` | `-9.10 ± 32.14` | **`30.15 ± 13.07`** | `14.40%` | **`59.44 / 77.99 / 64.80`** | **`61.64 -> 76.44`** (`+24.0%`) |
| `RBD | s1 | f22` | 24 | `113.34 ± 14.95` | `130.99 ± 16.78` | `87.06 ± 25.92` | `-4.03 ± 97.92` | `95.49 ± 9.48` | `56.02%` | `95.86 / 110.40 / 132.08` | `106.95 -> 123.33` (`+15.3%`) |
| `RBD | s1 | f64` | 24 | `102.82 ± 24.60` | `151.67 ± 43.79` | `144.56 ± 40.38` | `-26.85 ± 41.64` | `38.77 ± 30.28` | **`8.44%`** | `76.33 / 92.93 / 140.59` | `75.25 -> 126.81` (`+68.5%`) |
| `RBD | s9 | f22` | 24 | `131.75 ± 12.04` | `159.21 ± 16.78` | `113.39 ± 24.94` | `-12.23 ± 111.97` | `109.02 ± 17.07` | `48.91%` | `83.45 / 128.49 / 185.49` | `127.35 -> 135.25` (`+6.2%`) |
| `RBD | s9 | f64` | 24 | `138.02 ± 35.27` | `205.71 ± 60.62` | `191.80 ± 46.35` | `-52.26 ± 66.68` | `61.18 ± 58.24` | `9.93%` | `78.81 / 119.01 / 221.51` | `102.97 -> 172.58` (`+67.6%`) |

![物理交互与配对对比诊断](figures/topic07-window-vs-bandwidth-interaction.png)

> 注：图 3 Panel A 误差棒表示各层 `n=8` 个评测单元均值（`2 方向 × 4 密度`）间的 `±1 SD`（例如 `RBD f64 s9` 为 `138.0 ± 30.09 m`），与上表按 `n=24` 槽位直接计算的样本标准差（`35.27 m`）口径不同，两者均已在图中与表内显式区分。

### 4.3 物理机理解析：为何“宽带 + 多快拍 SCM”独霸、而“长窗相干 FFT RBD”反向退化？

1. **短窗 `1s` 下波束幅度并非全无用武之地，全量宽带 `RBD s1` 曾局部微超 `SCM s1`**：
   - 在 `f64 × s1 × before` 上 `RBD vs SCM` 配对差为 `-3.9 m`（`RBD` 胜率 `8/12`），`f64 × s1 × after` 上为 `+2.4 m`（`5/12`）；在 `100%` 全量监督时，`f64_s1_after_RBD` 取得 **`62.29 ± 2.01 m`**（`20261116T183116Z` 达 `62.94 m`，低于同配比 `SCM` 的 `67.55 ± 4.94 m`）。说明只要单窗足够短（`1s`），宽带简正波波束主峰频谱同样包含高辨识度测距信息。
   - 但随样本从 `100%` 抽稀到 `12.5%`（`61–81` 个训练窗），单帧 `f64 s1` 无论 `SCM`（`+45.8 m`）还是 `RBD`（`+51.6 m`）都遭遇严重过拟合高方差（`Far MAE` 陡升、`Debiased RMSE` 达 `156.7–182.4 m`）。
2. **`9s` 时间扩张下的核心物理分岔（非相干快拍外积平均 vs 相干长窗 FFT）及 `s9` 样本量混淆方向检定**：
   - **声源运动导致的相干时间失配**：`SwellEx-96 S5` 事件中声源船以约 `5` 节（`~2.5 m/s`）运动，`9s` 内径向位移约 `22.5 m`（且声道垂直剖面传播相位按波数 $k_r \Delta r$ 剧烈旋转）。对单段 `9s` (`13,500` 点) 整体做单窗相干 FFT 会产生多普勒展宽与多模态干涉模糊；此外 `RBD` 仅取拷贝场最大幅度波束，丢失了阵元间复交叉谱的完整二阶相干结构与模态正交性，导致 **`s9 vs s1` 在 `RBD` 下全部 `48/48` 对一致恶化**（`f22`: `+18.41 m`，$p=5.12\times 10^{-10}$；`f64`: `+35.20 m`，$p=4.26\times 10^{-9}$；`Far MAE` 从 `140.6 m` 飙升至 `221.5 m`）。
   - **样本量/步数/`rho_sup` 混淆方向检定**：尽管 `s9`（`val_gap_s=9.0`）相对 `s1` 附带 `-12.5%`/`-14.3%` 训练样本减少、`steps/epoch` 下降及 `50%`/`25%` 密度 `rho_sup` 下调，使 ANOVA `window` 与 `s9_vs_s1` 统计严格而言捆绑了算子尺度与该样本预算差，但**两项方向性检验均证伪“仅因样本变少导致退化”**：(a) **`SCM f64 s9` 是在更少样本下依然逆势大幅降错 `-35.42 m`（`24/24` 全胜）**；(b) **`RBD s9 @ 100%`（`560`/`480` 训练窗）仍系统性劣于样本更少的 `RBD s1 @ 50%`（`321`/`281` 训练窗）**（`f64 after`: `87.02 vs 85.12 m`；`f64 before`: `118.91 vs 103.11 m`；`f22 after`: `136.91 vs 122.19 m`；`f22 before`: `117.78 vs 95.30 m`），确证相干长窗物理失配占据主导。
   - **`SCM 17×1s` 的两阶段统计协方差优势**：将窗切回 `1s` 保住短时平稳性后对 `17` 个快拍外积矩阵求和平均，既过滤零均值海洋环境噪声方差，又完整保留了跨水听器互谱相位–幅度矩阵。当其叠加 `64` 频波导条纹（`SCM × f64 × s9`）时，随机误差（`Debiased RMSE = 79.51 m`）与系统偏置（`|Bias| = 30.15 m`）同时受控，造就全场前二最优单元（`f64_s9_after_SCM`: `53.10 m @ 100%` 至 `73.51 m @ 12.5%`；`f64_s9_before_SCM`: `70.17 m` 至 `79.38 m`）。

### 4.4 边界系统偏置（`RMSE^2 = Debiased_RMSE^2 + Bias^2`）与距离三区解构

![正交偏置-方差分解与三区结构](figures/topic07-boundary-bias-and-zones.png)

> 注：图 4 Panel A 由 [`topic07_full_matrix_plots.py`](../../scripts/remote_workflow/topic07_full_matrix_plots.py) 按逐槽位平方均值 `mean(RMSE^2) = mean(Debiased_RMSE^2) + mean(Bias^2)`（`10^3 m^2`）精确绘制，条形总长与标签 `RMS = sqrt(mean(MSE))`、`Bias2 = mean(Bias^2)/mean(MSE)` 严格一致，Panel B 中区边界标注为 `[1.15, 1.65) km`。

- **方向符号反转与近/远场非对称性（`after vs before`）**：`before`（近向航迹）在全部 `96/96` 槽位均呈现**负向系统偏置**（`-87.11 ± 32.55 m`，Near MAE 仅 `50.03 m` 但 Far MAE 高达 `150.51 m`）；`after`（远离航迹）均值达 **`+51.09 ± 39.93 m`**，在 **`96/96` 配对上均满足 `bias_after > bias_before`**（`0/96` 例反向、$p=4.32\times 10^{-39}$），且在 **`87/96` 槽位为正向偏置**（仅 `9/96` 例宽带/稀疏槽位出现轻微负偏置 `-24.75` 至 `-0.16 m`，如 `f64_s9_after_RBD` `s=4/8`，整体 Near MAE 升至 `108.20 m` 而 Far 降至 `129.40 m`）。其根本原因是 `before`/`after` 各自训练距离分布处于测试侧的对向单边（训练集靠近最远端或最近端时，`after` 测试段进入最远边界前需穿过较近端，反之亦然），导致窄带 `f22` 下的模型倾向于把跨段测试样本回拉向训练集均心。
- **带宽彻底破除系统偏置、却留下小样本方差挑战**：从 `f22` 到 `f64`，不仅窄带 `Bias²/RMSE² = 57.70%` 崩落至 `10.68%`（`96/96` 全胜），而且方向交互项 `A*C`（`after - before`）发生**正负逆转**：在 `f22` 下全部四组皆表现为 `after` 比 `before` 差（`+5.2` 至 `+24.0 m`）；而在 `f64` 下全部四组皆转为 `after` 优于 `before`（`-5.3` 至 `-18.6 m`），这说明一旦 `64` 频波导条纹消除了跨 CPA 向内收缩偏置，`after` 测试段包含更多样本（`800` vs `700`）且近场/中场区频散特征清晰，优势随即显现。

---

## 5. 全链路验证、缓存溯源与专题 08 就绪确认

1. **Wave 1（`11` 份新建数据集首发 `run_id`，均 `reused=False`、`data_generation=PASS`；括号内为 Phase 3 `12` 文件版运行期缓存键，Phase B 已重键至 [`remote-dataset-layout.md`](../guides/data_processing/remote-dataset-layout.md) 的 `8` 文件键）**：
   - `f22_s1_after_rbd`: `20261116T181804Z-base-after-RBD-complex_BridgeProtoNet-6444138f`（键 `0b9b3ce8b644...`，MAE `123.75 m`）
   - `f22_s9_after_rbd`: `20261116T181810Z-base-after-RBD-complex_BridgeProtoNet-24c2d69e`（键 `0de80c79fc73...`，MAE `138.96 m`）
   - `f22_s9_after_scm`: `20261116T181816Z-base-after-SCM-complex_BridgeProtoNet-4340faae`（键 `bd0f92ff23d0...`，MAE `112.55 m`）
   - `f22_s9_before_rbd`: `20261116T182254Z-base-before-RBD-complex_BridgeProtoNet-93233458`（键 `1d3abed40f4e...`，MAE `121.98 m`）
   - `f22_s9_before_scm`: `20261116T182700Z-base-before-SCM-complex_BridgeProtoNet-fc69c948`（键 `ea63fff479f1...`，MAE `113.68 m`）
   - `f64_s1_after_rbd`: `20261116T183116Z-base-after-RBD-complex_BridgeProtoNet-131bb26c`（键 `f70f3cba27d6...`，MAE `62.94 m`）
   - `f64_s1_after_scm`: `20261116T183548Z-base-after-SCM-complex_BridgeProtoNet-a9726974`（键 `0bf5c2a9a07c...`，MAE `65.53 m`）
   - `f64_s1_before_rbd`: `20261116T184042Z-base-before-RBD-complex_BridgeProtoNet-36547d84`（键 `290774e014c2...`，MAE `80.06 m`）
   - `f64_s1_before_scm`: `20261116T184526Z-base-before-SCM-complex_BridgeProtoNet-83282053`（键 `d182e4f5fb64...`，MAE `88.42 m`）
   - `f64_s9_after_rbd`: `20261116T185046Z-base-after-RBD-complex_BridgeProtoNet-9bcee745`（键 `a47377e66bdf...`，MAE `108.35 m`）
   - `f64_s9_before_rbd`: `20261116T185557Z-base-before-RBD-complex_BridgeProtoNet-ea2747a7`（键 `639e63f22e95...`，MAE `115.54 m`）
   （全部 `192` 槽位完整 `run_id`、种子、参数量、各分区指标及缓存键明细载于 [`output/data/topic07-full-matrix-summary/ledger.json`](../../output/data/topic07-full-matrix-summary/ledger.json) 与 [`slot_metrics.csv`](../../output/data/topic07-full-matrix-summary/slot_metrics.csv)）。
2. **科学解释边界与专题 08 承接**：
   - 本报告仍限于单一 `SwellEx-96 S5` 事件内的时空划分区间对比，**不宣称跨海区/跨声速剖面外推泛化能力**；且 `s9` 下 `RBD`（9s 相干长窗 FFT）与 `SCM`（`17×1s` 非相干快拍外积平均）本质属于两种不同的短时平稳化算子，对比结论须显式绑定这一物理差别。
   - 随着专题 07 全部 Phase 1–4 闭环、`datasets/{RBD,SCM}/` 严格收口、`datasets/paper_studies/` 路径固化与专题 06 检查点 100% 留存，[专题 08（JASA 投稿补充实验与内部机理验证）](08-jasa-supplemental-mechanisms-report.md) 的前置条件已全面就绪（后续 `270` 个补充槽位已 100% 命中该 `8` 文件缓存并闭环完成）。
