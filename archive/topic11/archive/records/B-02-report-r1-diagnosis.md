# 专题 11 R2 阶段 1：第一轮数据离线诊断（最终收尾版）

> **历史记录** · [B-02 任务书](../../tasks/B-02.md) · [阶段索引](../../reports/README.md) · [当时的原件](../../../../output/data/topic11-jetson-supplement-r2/20261215T074500Z-topic11-r2/diagnosis/diagnosis.md) · [来源与摘要](../../reports/sources.csv)
> 本文保留当时的判定和建议。文中相对路径以原件为准，后续进度见[专题导航](../../README.md)。

`r2_id = 20261215T074500Z-topic11-r2`。本文件综合四个诊断组（A 来源与保真、B 时延、C 功率、D 资源与检索）以及阶段 1 收尾全量预测回连（`s08_pred_reconciliation.py`，于 `haiqin` 冻结 `uv` 环境独立运行）与对账汇总（`s11_stage1_finalize.py`）的离线复算结果。全程未接触 Jetson，未运行任何新模型推理或训练。证据等级明确区分为 `R1实测`、`R1重算` 与 `事后诊断`。R1 严格原方案判定永久固定为 **FAIL**。

## 0 基线与全量对账

| 项 | 结果 | 证据 |
| --- | --- | --- |
| Git 标签 `topic11-round1-measured` → 提交 | `c2e61c13a60f2d3b62149f76380a9fe599389515`（与 `HEAD` 一致） | `diagnosis/integrity_baseline.json` |
| 冻结文档（原计划、详细计划、资产表、R1 报告、三图）与标签 | 7/7 逐字节一致；`data_processing/`、`network_training/`、`uv.lock` 等 0 改动 | `diagnosis/integrity_closing_check.json` |
| R1 封存清单 SHA256 / 文件数 / 字节 | `c28e49a9…` 匹配；6,200 文件 / 487,842,352 B，缺失 0、失配 0 | `diagnosis/integrity_baseline.json` |
| 验收发现表 SHA256 | `978b3cbf…` 匹配；三棵只读树开工与收尾复核 100% 一致 | `diagnosis/integrity_closing_check.json` |
| 预期键对记录 / 标记 / 计划 / 汇总表双射 | 942 = 666 时延 + 276 功耗；与 `markers`、`records`、`raw/{15W,10W}/plan.json`(各 471) 及 4 份 R1 汇总 CSV（666/222/276/92）双向差集全为空 | `stage1/coverage_audit.json`、`diagnosis/coverage_diff.json` |
| 尝试台账与失效原件 | 945 次尝试 = 942 有效 + 3 条失效原件（15W r3 `cpu1` 功耗：`cpk_Q1_sparse`、`cpk_Q3_full`、`cpk_Q3_sparse`，`attempt=1` 独立隔离） | `diagnosis/attempts.csv`、`diagnosis/records.csv` |
| 正式保真与探针谱系 | 140 行 = 116 正式路径 + 24 探针，来源不明 0 条（80 换参考重判、40 沿用旧输出、20 重新测量） | `diagnosis/lineage.csv` |

> **证据边界**：封存哈希匹配仅证明文件与封存时刻一致，不证明封存前从未被重写。R1 中 3 条失效原件 `meta.json` 含 `original_status=PASS`、顶层 `raw/env_manifest.json` 与 `raw/15W/mode_check.json` 均为 `--resume` 覆盖后版本，历史原件已不可复原。

## 1 逐键复用裁决与预测回连总览

### 1.1 `reuse_decisions.csv` 逐键覆盖（S1-01 闭环）
- 总计 **7,449** 行唯一 `(scope, power_mode, round, kind, backend, config_id, attempt, metric)` 裁决，**0** 重复、**0** 未解冲突：
  - `KEEP_RELABEL`：**5,716**；`RECOMPUTE`：**1,459**；`UNVERIFIED_WITHDRAW`：**258**；`SUPPLEMENT_NEW`：**16**；`GROUP_RETEST`：**0**（条件触发登记在 `scope-v2.json`）；`FULL_RETEST`：**0**。
- **逐键完整性核验（`stage1/coverage_audit.json`）**：
  - **666 / 666** 有效时延键均在 `scope="key"` 下覆盖 5 项适用指标（`mean_wall_ms`、`p99_wall_ms_per_round`、`max_wall_ms_and_overrun`、`window_validation`、`prediction_reconciliation`），缺失 0。
  - **276 / 276** 有效功耗键均在 `scope="key"` 下覆盖 7 项适用指标（`sustained_vdd_in_w`、`sustained_total_energy_mj_per_window` [276 全标 `RECOMPUTE`]、`sustained_incremental_energy_mj_per_window`、`replay_1hz_vdd_in_w`、`replay_1hz_delta_w` [206 条 `<1 LSB` 与正文一致标 `UNVERIFIED_WITHDRAW`]、`replay_actual_hz`、`prediction_reconciliation`），缺失 0。
  - **预期（键 × 适用指标）= 5,262 / 5,262**（`666×5 + 276×7`），缺失 0、额外 0。
  - **3 条失效原件**以 `scope="invalid_attempt", attempt="1"` 独立隔离，不与有效 `attempt="2"` 冲突。
  - **合法跳过与零值严格分离**：18 条合法跳过 1 Hz 回放的记录在 3 项回放指标（共 54 行）上明确标记 `LEGAL_SKIP`，不填 0。
  - **组级显式成员映射**：`stage1/group_member_map.csv` 将全部 222 个时延组（666 键）、92 个功耗组（276 键）和 92 个时延+功耗配对组（552 键）显式关联至全部成员键。
  - **分母约束**：按指标分别核对分母（见 `stage1/coverage_audit.json`），严禁把多指标行数相加冒充尝试数。
  - **`SUPPLEMENT_NEW`（16 项）**：含 13 项 15W Q3 `power=1` 核心资产的独立进程运行内存（原 30 份 RSS 中其余 17 项非 Q3/非功耗主线资产明确划为 `UNVERIFIED_WITHDRAW`，不自动转入必测矩阵）、`q3_scm` 有效 ULP、`idle_reference_ambiguity_lsb`（每块前后基线）与条件专项固定权重检索；16 项指标行不等于 16 个正式测量单元。

### 1.2 全流预测回连与 1 Hz 唤醒时延离线核查（S1-02、`C-CHK-07`、`D-08`、`R2-P1-10` 闭环）
由独立脚本 `s08_pred_reconciliation.py` 在 `haiqin` 冻结 `uv` 环境从 R1 `raw/` 原始 CSV 直接复算（`stage1/prediction_reconciliation.csv`、`stage1/prediction_reconciliation_summary.json`）：
- **时延流（666 条 / 455,400 窗）**：0 非有限、0 TRT 引擎 SHA 失配；同路径直接比对（`cpu4`/`gpu_native`/`gpu_static`/`trt_fp32`/`trt_accel`）最大绝对差 **`0.715 mm`**；跨线程间接比对（`cpu1` 对 R1 4T `cpu_fp32`）最大绝对差 **`1.431 mm`**（`mtcl_ft_Q3_full`，仅证接近，不代证新 `cpu1` 路径保真）；跨轮（r1/r2/r3）与跨档（15W vs 10W）最大差 **`0.0 m`**；与 R1 验收 `latency_pred_vs_fidelity_666.csv` 差异 ≤ `5e-7 m`（6 位小数舍入）。
- **满载功耗流（279 条 = 276 有效 + 3 失效 / 910,215 窗）**：0 回绕错（`window_idx == seq_idx % 700`）、0 非有限、0 引擎失配；同路径最大差 **`0.239 mm`**，`cpu1` 差 **`0.0 m`**；Q3 回绕后首 10 窗（`prefill_15_snapshots` 后）最大差 **`0.119 mm`**。
- **1 Hz 回放流（279 条 = 261 实测 [15,660 窗] + 18 合法跳过）**：0 回绕错、0 非有限；同路径最大差 **`0.120 mm`**，`cpu1` 差 **`0.0 m`**。
- **快检流（18 条 / 180 窗）**：0 非有限；最大差 **`0.239 mm`**。
- **1 Hz 唤醒处理时延（`R2-P1-10` 已离线闭环，`stage1/r2_p1_10_onehz_wakeup_latency.csv`）**：在 258 条有效 1 Hz 回放（15,480 窗）中，**59.84%** 的唤醒窗比对应时延均值慢 >25%（比满载稳态均值慢 >25% 的占 **55.41%**），中位处理时延较时延均值偏慢 **+35.85%**（较满载稳态均值偏慢 **+28.52%**）。该结果离线证实 1 Hz 唤醒时延与背靠背满载/时延口径不可互换，阶段 7 单独披露。

## 2 五个研究问题：证据与剩余缺口

### C-E01 体积与内存
- 30 份静态占用对 R1（390/390）与 A（540/540）逐字节一致。4 个 CPK 推理张量载荷：原定义 0.6805–0.9236 MiB，修订定义（含非持久缓冲、去训练计数器）0.6861–0.9292 MiB，均 `<1 MiB`；但 full 密度 `model_state` 含训练累积器为 1.15/1.21 MiB，且全部实装文件 `>1 MiB`（`.pt` 2.48–2.98、`.onnx` 1.02–1.40、`.engine` 3.18–3.74 MiB）。“<1 MiB”严格限于注明定义的张量载荷。
- 30 份 R1 RSS：5/30 逐字节等于 795,951,104 B（0/30 低于此值），受父进程 `ru_maxrss` 继承及同进程 CPU+GPU 双加载污染，**全部 30 份仅作历史列，不可作为洁净部署峰值**。
- 剩余缺口与范围：仅将 **13 项 15W Q3 `power=1` 核心资产**纳入 R2 15W 独立进程启动与运行内存主线（`SUPPLEMENT_NEW`；注：D 组 0.62 h 占位估算不含空壳、冷却与退出恢复）；其余 17 项资产的 RSS 标为 `UNVERIFIED_WITHDRAW`，不默认安排 10W 内存重复测量。

### C-E02 实时性
- 666 条时延记录（455,400 窗）逐窗核验与预测回连 100% 通过；222 组 = 216 完整 700 窗组 + 6 抽样 100 窗 `cpu1` 组。三个分母分列：CPK 零超时 **48/48**（2,100 窗）、CV 通过 **47/48**（保留 15W `cpu4 cpk_Q3_sparse` 17.27% 失败）、1 Hz 回放安排 **32/48**。
- 合并 R7 P99 高于 R1 三轮均值 P99 的占 **196/222** 组（15W `cpu4 cpk_Q3_sparse`：逐轮 188.73/121.36/116.42 ms，均值 142.17 ms，合并 172.60 ms），修订主表以合并 R7 为主并保留旧列。
- 预热与截窗敏感性（末 300 窗合并 900 窗）：`|ΔMean|≥5%` 8 组、`|ΔP99|≥5%` 52 组、CV 门禁翻转 6/216 组（`B-NEW-04`）、1 s 时限改变 0 组；Stage A 在 `w99→w100` 出现中位 +2.4%..+3.0% 阶跃（`G C-06`）。
- 时延相 vs 功耗相偏移：单配置 `10W trt_accel cpk_Q3_sparse` 为均值 +0.25%、同口径合并 P99 +10.35%（G 报 +10.27% 为功耗均值 P99 对时延合并 P99）；按后端中位数，`cpu1` 均值 +5.9% / P99 +30.0%、`gpu_static` +5.1% / +16.1%，但无开关对照不能单独归因于遥测。`scope-v2.json` 已将预热触发与观测器触发完全解耦。

### C-E03 CPU 对比
- 222 组 CV 通过 210、失败 12，全部位于 `cpu4`（15W 5 组、10W 7 组；`cpu4` 12/46，非 `cpu4` 0/176）：8 组为成块慢状态片段（Stage C 约 2.6×），4 组（`ld_Q3_full`、`grnn_Q3_sparse` 各两档）为轮间水平偏移。
- 反例：46 对中 `cpu4` 有 16 对均值快于 `cpu1`；15W `cpk_Q1_full` 与 10W `cpk_Q1_sparse` 的 `cpu1` CV 高于 `cpu4`。撤回 `libgomp/schedutil` 唯一因果归因；CPU4 机制诊断默认关闭，保留全部 12 组原始失败。

### C-E04 密度与能耗
- 276 条有效功耗全部复现（与 R1 最大差 ≤5e-7）；满载功率 CV 92/92 `<10%`（最大 2.44%）。15W→10W 46 对：满载单窗增量能耗 **46/46** 下降，含空闲基座的满载单窗总能耗 **35/46** 上升。
- 1 Hz 低占空比：258 次有效回放中 102 次稳态仅 1 个寄存器档位；86 组中 68 组 `|Δ|<1 LSB`（206 次尝试已与报告一致在 `reuse_decisions.csv` 标 `UNVERIFIED_WITHDRAW`），撤回次 LSB 细微增量排序，同时声明 1 LSB（≈0.1587 W）为单步量化台阶而非绝对不可检测下界；冷却末 10 s 低于基线 `-0.5 LSB` 占 **228/276**（修正旧注 216，后者为 `<-0.10 W` 口径）。
- 1 Hz 实际节拍经相邻窗回归为 ~0.999 Hz（R1 0.99998 Hz 含栅栏误差）；新时间戳梯形积分较 R1 乘积定义偏高 +0.05%..+2.10%（主体为循环内记录开销，Q3 回绕预填占 ≤0.46%）；增量能耗 CV≥10% 的 11/92 组与总能耗 CV≥10% 的 7/92 组作为敏感性分析单列。
- 明确采纳 C 组提示写入 `scope-v2.json`：默认撤回 `cpu4` 定量能耗主张，若保留须对受影响 `cpu4` 比较组执行 `GROUP_RETEST`。不采纳 G 的多轴混合分桶 30/99/54/24/69，改用互斥类 C1..C6 + 独立标志。
- 检索混杂：full/sparse 358/363 张量重训、`rho_sup` 1→0、检索 MAC 占 0.36%/1.13%、22/24 配对落入轮间噪声内；固定权重检索先行 15W 计时分辨率探针，按实测分辨力决定是否立项。

### C-E05 保真
- **92 条 FP32**：严格历史 CSV **80 通过 / 12 失败**（4 资产 × 3 路径；下游关联 48 条性能记录全在 `mtcl_ft_Q3_full`，36 直接 + 12 间接）；对称补充参考严格 IEEE FP32 **92/92 通过**（禁止自动豁免，正式豁免须作者签署 `AuthorException`）。
- **24 条加速路径**：对同权重板端 GPU FP32 **24/24 通过**（最大 `|ΔMAE|` 0.363 m；另实列 2 次离散跳档 `ld_Q3_full` w43 57.93 m 与 `niu_Q1_full` w467 19.26 m，及 20/24 存在单窗差 >0.5 m）；**24 项探针**独立单列（23 过 1 败）。禁止称“104 条直接通过历史 CSV”。
- 49/49 TRT 构建 `--noTF32` 实证位于 `trt_builds/`，但 R1 审计器 TRT TF32 校验为死代码；0/25 `--fp16` 构建可证“纯 FP16”；MTCL 9 个保护请求仅 4 个节点可证 FP32；49/49 均在 `MAXN_SUPER`（1.173 GHz）构建。
- ULP 符号位缺陷复现（`+0/-0` 返回 2^32）；R1 `q3_scm.max_ulp_vs_h5` 无效且不回填；阶段 2 已修复符号位与跳窗 `max_abs`，并严格区分同环境（≤1 ULP）与跨平台 H5 比对。
- **新增路径验证红线**：R1 未变路径无需重测保真（`recheck_r1`），但一切新增/修改路径（新 `cpu1`、精简加载器、拆分检索读出、CPU4 干预）均须完整 700 窗 `execute_r2` 数值验证。

## 3 旧意见与分歧的 180 项完整闭环（S1-03）
- `stage1/findings_resolution.csv`（同步镜像 `diagnosis/findings_resolution.csv`）对 114 项 R1 检查 + 30 项发现 + 36 项 Gemini 建议共 **180 项**建立唯一规范裁决行（另有 35 项子组衍生编号归档于 `stage1/findings_extra_subagent_items.csv`）：
  - **0** 项推诿、**0** 项空/非标准决定码、**0** 项冲突残留（15 项多组差异已人工归并）、**100%** `evidence_path` 经磁盘存在性校验（0 通配符、0 缺失前缀、0 指向不存在文件）。
  - 去向分类：`RESOLVED_IN_STAGE1` 91、`PENDING_STAGE2_CODE` 42、`PENDING_STAGE7_REPORT` 16、`WITHDRAWN_CLAIM` 12、`PENDING_JETSON_HARDWARE` 9、`HISTORICAL_EVIDENCE_ABSENT` 8、`CITED_R1_ACCEPTANCE` 2。

## 4 无法离线判定的事项（留待 Jetson 实机或作者裁决）
1. INA3221 硬件 `samples`/`update_interval`/分流电阻及实际多档位采样开销与预热收敛时长。
2. Jetson 5.15 内核下 `ru_maxrss` 继承细节、UMA 下 VmRSS/PSS/nvmap/CUDA 可见性与已知脉冲检出率。
3. 15W/10W 4-SM 实态 SM 数与双档独立基线漂移。
4. `cpu4` 慢状态物理成因（默认关闭，不默认安排 108 条干预）。
5. 固定权重检索计时分辨率是否足以分辨缩库效应。
6. 作者对双参考正式豁免、双档能耗范围、跨平台 ULP 单指标补测与上板授权的最终签字。
