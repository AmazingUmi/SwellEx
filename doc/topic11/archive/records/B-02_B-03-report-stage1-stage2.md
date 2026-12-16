# 专题 11 Jetson Orin NX 边缘部署第二轮整改（阶段 1 & 阶段 2）最终总报告

> **历史记录** · [B-02 任务书](../../tasks/B-02.md) · [B-03 任务书](../../tasks/B-03.md) · [阶段索引](../../reports/README.md) · [当时的原件](../../../../output/data/topic11-jetson-supplement-r2/20261215T074500Z-topic11-r2/stage1-stage2-final-report.md) · [来源与摘要](../../reports/sources.csv)
> 本文保留当时的判定和建议。文中相对路径以原件为准，后续进度见[专题导航](../../README.md)。
> 指向当前代码或任务书的链接仅供定位。历史行号、版本与摘要以当时快照为准。

> **批次身份**：`r2_id = 20261215T074500Z-topic11-r2`<br>
> **工作目录**：`output/data/topic11-jetson-supplement-r2/20261215T074500Z-topic11-r2/`<br>
> **正式治理依据**：`doc/topic11-remediation-plan.md`<br>
> **第一轮冻结基线**：Git Tag `topic11-round1-measured` (`c2e61c13a60f2d3b62149f76380a9fe599389515`)<br>
> **最终离线快照摘要**：`source_sha256 = 852de6ff5bc2f1ee715590724952eaf3893a35d93f39c0961c2e478e946afeac`<br>
> **官方 `quick` 验证批次**：`20261215T101700Z-base-full-all-all-937d33cf`（`PASS`，退出码 `0`）<br>
> **实机边界声明**：**本次全程未登录、未探测、未连接、未向 Jetson 传输任何文件，未更改硬件或功耗档位，未执行 `smoke`/真实 `verification`/正式 `run`/模型训练；当前严格停在阶段 3 上板之前，等待作者审阅与授权。**

---

## 1. 执行摘要与总体判定

- **总体判定**：**阶段 1 与阶段 2 全部离线工作已完成并通过独立只读对抗性验收（`PASS`，0 离线阻断项、0 遗留观察项），阶段 3 轻量实机验证（`pilot-v2`）已具备开工条件，等待作者审阅并签发手写确认书。**
- **核心里程碑达成情况**：
  - **G1（阶段 1 离线诊断与收尾）**：`VERIFIED` — 补齐全部 666 条时延与 276 条功耗的逐键复用裁决（`7,449` 行唯一记录、0 重复、0 冲突、`5,262/5,262` 预期键×指标完整覆盖），在 `haiqin` 冻结 `uv` 环境中独立完成全流预测回连（666 时延 + 279 满载 + 261 实测/18 跳过 1 Hz + 18 快检，0 错误），180 项历史检查/发现/Gemini 建议零推诿闭环，冻结 `scope-v2.json` 并永久保留 R1 严格原方案 `FAIL`。
  - **G2（阶段 2 实验设计优化与全部代码实现）**：`VERIFIED` — 逐行审计并修缮 Sonnet 第一波全部模块，实现统一版本化单一事实源 `task_manifest`、`simulation`/`pilot`/`formal` 三域凭据强隔离、6 项标准 `--req-json -` 线协议打通 `edge_dispatch.py` ↔ `jetson_runner.py`、彻底清除 F05c 自动豁免与非夹具静默合成回退、修复信号处理器锁自死锁与 Stage A/B/C 负间隙计时缺陷、补齐真 `GpuPulseAdapter` 与精简加载器、全量关闭 31 项历史审计/绘图盲区及 `F14e` ULP 缺陷。
  - **G3（阶段 2 全量离线测试、68 项故障注入与工程验证）**：`VERIFIED` — `haiqin` 冻结 `uv` 环境下 14 套 R2 单元与浸泡测试 **486/486 通过**（0 失败、0 错误）；68 项历史故障注入 **68/68 精确命中目标检查编号**、**31/31 历史盲区关闭**、`F14e` 修复、干净基线 0 误报；真实 R1 6,200 文件只读回归 `real_batch_sanity_ok = true`（`r1_strict = FAIL`，`r2_engineering = PASS`，`engineering_count = 0`，精确保留 24 项纯科学失败）；3 幅 300-DPI 回归图重绘并逐图视觉复核零遮挡；官方 `./scripts/run.sh base_pack validate --suite quick` 在最终代码快照上一次性 **`PASS`**（`workflow.unit_tests = 767` / `120.3 s` << `240 s` 上限，全仓库 `1,031` 项单测与 38 路 CUDA 检查均通过）。
  - **G4（阶段 3 轻量实机验证方案 `pilot-v2`）**：`VERIFIED` — 彻底取代前版脱节的占位估算（每档 2.82 h / 上限 4 h），从唯一 `task_manifest`（`plan_id = 0bc75d3b...`）派生 P0–P3 渐进方案与分档硬上限（`15W` 推荐 `63.0 min` / 硬上限 `2.00 h`；`10W` 推荐 `44.4 min` / 硬上限 `1.50 h`；双档推荐板卡时间 `1.79 h` + 1 次人工切档 5–15 min）。
  - **G5（独立对抗性只读验收）**：`VERIFIED` — 由完全未参与编码的 I 组独立审阅全部 12 项验收域与 20 项 Goal 判据；首轮验收揪出 4 项实质离线阻断（`BLK-01`–`BLK-04`）与 5 项加固建议（`OBS-01`–`OBS-05`），整改后二轮独立复核 **12/12 域 `PASS`、0 离线阻断、0 遗留观察项**。

---

## 2. 接手时的实际状态

- **Git 与受保护基线核验**：接手时 `HEAD == topic11-round1-measured^{commit} == c2e61c13a60f2d3b62149f76380a9fe599389515`；R1 封存清单 SHA256（`c28e49a92d713c3fefa0952a0de3d6a795a8a79380a3088fc8c241e7640518d4`）、R1 独立验收 `findings.csv` SHA256（`978b3cbf7f0ff7e43be1f27600a8420970ad7acbccb4118d4caf650448c05c35`）及 7 份冻结文档/图件全部完整一致。
- **Sonnet 遗留工作资产盘点与可恢复快照**：接手时工作区包含 23 份未提交的源码/测试/计划改动（7 个新增业务模块、4 个已修改文件、9 个新增单测、2 个浸泡测试与 `doc/topic11/pilot-plan.json`）以及 160 份 R2 诊断产物。接手第一时间未删除任何文件，全部原样快照并记录 SHA256 至 [`goal/takeover_snapshot/takeover_manifest.json`](../../../../output/data/topic11-jetson-supplement-r2/20261215T074500Z-topic11-r2/goal/takeover_snapshot/takeover_manifest.json) 与 `takeover.git.diff`。
- **接手时识别的 5 项阶段 1 缺口与多处阶段 2 阻断**：
  - 阶段 1：逐键复用台账 636/666 时延键缺失、`C-CHK-07` 预测回连在 A/B/C 组间互相推诿、180 项历史意见按类别路由存在多组冲突/空路径、`scope-v1.json` 混杂硬判据与工具候选指标且 C-E02 触发条件耦合过宽。
  - 阶段 2：GPU 脉冲仅为 `not_run_stage2` 骨架、模拟设备可签发与实机同构 PASS 凭据、`pilot_expected.csv`（35 行手工）与 `expand_keys`（82 键/档）严重脱节、`edge_dispatch` 与 `jetson_runner` 6 项线协议完全断链、`jetson_runner.py` 仍残留 F05c 自动豁免与原位覆写历史记录、审计器与绘图器尚未整改（31 项历史盲区全数未关）。

---

## 3. 阶段 1 补充核验及最终结论

阶段 1 全部补齐工作已由独立脚本 `diagnosis/scripts/s08_pred_reconciliation.py`（`haiqin` 冻结 `uv`）与 `diagnosis/scripts/s11_stage1_finalize.py` 闭环，核心对账结果如下（详表见 [`stage1/stage1_acceptance_final.md`](B-02-acceptance-stage1.md)）：

| 编号 | 核验项 | 实测对账结果 | 证据路径 |
| --- | --- | --- | --- |
| **S1-01** | 逐键复用台账与分母审计 | `reuse_decisions.csv` 共 **7,449** 行唯一裁决、0 重复、0 未解冲突；**666/666** 时延键与 **276/276** 功耗键 100% 具 `scope="key"` 行（**5,262/5,262** 预期键×指标，0 缺 0 增）；3 条失效尝试原件隔离于 `scope="invalid_attempt"`；18 条合法跳过 1 Hz 回放以 `LEGAL_SKIP`（54 行）严格区隔于 0；显式组-成员映射表含 1,494 条关联；修复 Group C 216→228、全量 276 总能耗 `RECOMPUTE`、206 项 `<1 LSB` `UNVERIFIED_WITHDRAW` 及 30 项 RSS 切分（13 Q3 `SUPPLEMENT_NEW` + 17 `UNVERIFIED_WITHDRAW`） | [`stage1/coverage_audit.json`](../../../../output/data/topic11-jetson-supplement-r2/20261215T074500Z-topic11-r2/stage1/coverage_audit.json)、[`diagnosis/reuse_decisions.csv`](../../../../output/data/topic11-jetson-supplement-r2/20261215T074500Z-topic11-r2/diagnosis/reuse_decisions.csv)、[`stage1/group_member_map.csv`](../../../../output/data/topic11-jetson-supplement-r2/20261215T074500Z-topic11-r2/stage1/group_member_map.csv) |
| **S1-02** | 全流预测回连与 `R2-P1-10` 闭环 | 独立复算 **666** 时延（455,400 窗）、**279** 满载（910,215 窗）、**261 实测 + 18 跳过** 1 Hz（15,660 窗）、**18** 快检（180 窗）：0 非有限、0 回绕错（`window_idx == seq_idx % 700`）、0 TRT 引擎失配；同路径最大差 `0.715 mm`（时延）/ `0.239 mm`（满载）/ `0.120 mm`（1 Hz），跨线程 `cpu1` vs 4T 最大差 `1.431 mm`，Q3 回绕首 10 窗最大差 `0.119 mm`，跨轮/跨档差 `0.0 m`；`R2-P1-10` 离线闭环（59.84% 1 Hz 唤醒窗较时延均值慢 >25%，中位 +35.85%）；`A-COV-03` 双向双射 0 差 | [`stage1/prediction_reconciliation.csv`](../../../../output/data/topic11-jetson-supplement-r2/20261215T074500Z-topic11-r2/stage1/prediction_reconciliation.csv)、[`stage1/prediction_reconciliation_summary.json`](../../../../output/data/topic11-jetson-supplement-r2/20261215T074500Z-topic11-r2/stage1/prediction_reconciliation_summary.json)、[`stage1/r2_p1_10_onehz_wakeup_latency.csv`](../../../../output/data/topic11-jetson-supplement-r2/20261215T074500Z-topic11-r2/stage1/r2_p1_10_onehz_wakeup_latency.csv) |
| **S1-03** | 180 项历史检查/发现/建议闭环 | 全部 **114 + 30 + 36 = 180** 项规范编号唯一归口，0 推诿、0 冲突（15 项人工归并）、0 非标准码、0 断链（100% 证据路径经磁盘存在性校验）；35 项子组衍生编号另行归档，不污染 180 项主基线 | [`stage1/findings_resolution.csv`](../../../../output/data/topic11-jetson-supplement-r2/20261215T074500Z-topic11-r2/stage1/findings_resolution.csv)、[`stage1/findings_extra_subagent_items.csv`](../../../../output/data/topic11-jetson-supplement-r2/20261215T074500Z-topic11-r2/stage1/findings_extra_subagent_items.csv) |
| **S1-04** | 范围预登记 `scope-v2.json` | 原样保留 `diagnosis/scope-v1.json` 只读；严格切分 `hard_gates_immutable` / `mesoi_candidates` / `instrument_quality_targets_candidates`，解耦 C-E02 预热与观测器触发，明确 C-E05 新增路径强制全 700 窗验证，修正 1 LSB 非绝对不可测下界并补入 `cpu4` 能耗触发，澄清 33→16 项 `SUPPLEMENT_NEW` | [`stage1/scope-v2.json`](../../../../output/data/topic11-jetson-supplement-r2/20261215T074500Z-topic11-r2/stage1/scope-v2.json)、[`stage1/scope_v1_to_v2_diff.md`](../../../../output/data/topic11-jetson-supplement-r2/20261215T074500Z-topic11-r2/stage1/scope_v1_to_v2_diff.md) |
| **S1-05** | 谱系对账与 R1 `FAIL` 永久保留 | 942 有效记录 / 945 尝试 / 3 失效原件、116 正式保真（80 PASS / 12 FAIL / 24 加速 PASS）+ 24 探针（23 PASS / 1 FAIL）全量清晰对账；`diagnosis.md` 与 `gemini_review.md` 同步校勘（修复 10/15→15/15 P0 计数）；R1 严格原方案 `FAIL` 永久保留 | [`diagnosis/diagnosis.md`](B-02-report-r1-diagnosis.md)、[`diagnosis/gemini_review.md`](../../../../output/data/topic11-jetson-supplement-r2/20261215T074500Z-topic11-r2/diagnosis/gemini_review.md)、[`diagnosis/integrity_closing_check.json`](../../../../output/data/topic11-jetson-supplement-r2/20261215T074500Z-topic11-r2/diagnosis/integrity_closing_check.json) |

---

## 4. 第一轮数据复用、重算和补测裁决

依据 [`diagnosis/reuse_decisions.csv`](../../../../output/data/topic11-jetson-supplement-r2/20261215T074500Z-topic11-r2/diagnosis/reuse_decisions.csv) 与 [`diagnosis/reuse_decisions_summary.json`](../../../../output/data/topic11-jetson-supplement-r2/20261215T074500Z-topic11-r2/diagnosis/reuse_decisions_summary.json)，7,449 项唯一裁决分布如下：

| 处置结论 | 条目数 | 占比 | 典型覆盖内容与工程解释 |
| --- | ---: | ---: | --- |
| **`KEEP_RELABEL`**（保留并规范口径/边界） | **5,716** | 76.73% | 666 条时延逐键均值/逐轮 P99/超时/窗口校验/预测回连；276 条满载功耗与 1 Hz 总功率/预测回连；80 条历史 CSV 通过与 24 条加速保真；30 项静态活性张量载荷与 MACs；49 份 TRT 构建环境与 `--noTF32` 事实记录 |
| **`RECOMPUTE`**（基于 R1 原始文件离线重算） | **1,459** | 19.59% | 222 组时延合并 R7 P99 与 216 组尾 900 窗截断敏感性；92 组功耗期 vs 时延期均值/P99 对照（184 项）；276 条满载单窗总能耗与 114 条受影响单窗增量能耗（并列旧乘积公式与全跨度梯形积分）；258 条 1 Hz 实测频率；92 组增量/总能耗 CV 敏感性 |
| **`UNVERIFIED_WITHDRAW`**（撤回无据主张/标记不可用） | **258** | 3.46% | 206 条低于 1 LSB 尺度且缺基线标定的 1 Hz 细微增量排序；17 项非 Q3/非功耗主线的历史 `ru_maxrss`；12 条历史 CSV FP32 保真失败及 4 项无据 TF32 归因；12 组 `cpu4` CV 失败的单一因果归因；3 条失效原件尝试因果归因；2 项 Bartlett 扩展耗时；1 条 FP16 探针失败与 1 项 1 Hz 单阶平直宣称 |
| **`SUPPLEMENT_NEW`**（需阶段 3/后续新测补齐） | **16** | 0.21% | **13 项** 15 W 单档 Q3 核心资产（`power=1`）独立进程运行内存与启动；**1 项** `q3_scm` 同环境/跨平台分离 ULP 实测；**1 项** 空闲参照基线与 INA3221 寄存器/间隔标定；**1 项** 固定权重检索计时分辨率探针（仅探针先导，是否立项由实测决定） |

> 注：全部 16 项 `SUPPLEMENT_NEW` 是台账级条目，不直接等同于正式板卡测量单元数；具体任务数由单一事实源 `task_manifest`（如阶段 3 `pilot-plan.json` 的 83 项 P0–P3 任务，以及阶段 4 冻结的正式 `experiment-plan.json`）统一展开并校验。

---

## 5. 五个研究问题的证据及剩余缺口

| 研究问题 | 当前已验证可保留证据（R1 + 离线复算） | 必须撤回/严禁使用的表述 | 剩余缺口与触发条件（见 `scope-v2.json`） |
| --- | --- | --- | --- |
| **C-E01：CPK-Net 部署体积与内存** | 4/4 CPK 推理活性张量载荷 `< 1 MiB`（注明仅活性张量，不含框架与磁盘文件）；30 项静态载荷与 MACs 与原始记录完全一致 | 撤回“R1 `ru_maxrss` 作为洁净部署峰值”（全部 30 项字节级相同 `795,951,104 B`）；撤回未注明定义的“CPK 内存 `< 1 MiB`”；严禁 UMA 下 RSS+CUDA 直接相加 | 缺少洁净单进程启动峰值 `VmHWM`、稳态 RSS/PSS、CUDA 分配与启动至首窗耗时；由 **15 W 单档 Q3 核心资产主线（`SUPPLEMENT_NEW`）** 经空壳与 CPU 128 MiB / GPU 256 MiB 已知脉冲标定后实测补齐 |
| **C-E02：1 Hz 实时性** | CPK 48/48 组（2,100 窗）0 超时；CPK 47/48 组 CV `< 10%`；1 Hz 回放安排 32/48（三分子/分母分列）；全量 222 组补齐合并 R7 P99 主列与截窗敏感性；`R2-P1-10` 揭示 59.84% 1 Hz 唤醒窗慢 >25% | 撤回“末段稳定即稳频”；撤回“三轮均值 P99 为唯一口径”；更正 10 W CPK 最慢窗为 `full`（15.90 / 51.07 ms）而非 `sparse` | 预热是否足够与外部观测器是否扰动时延需在阶段 3 通过 **A/A 噪声 + AB/BA/BA/AB 平衡配对** 与 **从第 0 窗起的预热/频率轨迹** 实测确认；两条触发完全解耦，任一越界/改排序/改时限即对受影响完整比较组触发 `GROUP_RETEST` |
| **C-E03：CPK 与外部基线 CPU 对比** | 12/222 组 CV `>= 10%` 失败全部集中于 `cpu4`（`cpu4` 12/46，非 `cpu4` 0/176）；46 对中 16 对 `cpu4` 快于 `cpu1`；全部 12 项原始失败永久保留 | 撤回“100% 由 `libgomp`/线程屏障/`schedutil` 导致 `cpu4` 失败”；撤回“CPK 单线程在所有配置上均更稳定” | CPU4 机制诊断默认关闭（不默认安排 108 条干预）；若仅按同线程对比且保留原始失败记录，无强制补测项；若后续新增独立 `cpu1` 部署路径须经 700 窗数值保真验证 |
| **C-E04：密度、功耗档与能耗** | 满载功率 CV 92/92 全部 `< 10%`（最大 2.44%）；15 W→10 W 增量能耗 46/46 下降、总能耗 35/46 上升（并列全跨度梯形积分与旧乘积公式，注明混杂）；11/92 组增量能耗 CV `>= 10%` 作为敏感性分析单列 | 撤回“10 W 所有组合更省电”；撤回 1 Hz 次 LSB 细微增量排序；撤回“仅凭拟合断定 INA3221 AVG=64”；撤回“将 full/sparse 端到端差异直接归因于原型检索” | 需在阶段 3 实测确认 INA3221 硬件寄存器（`samples`/`update_interval`/分流电阻）、采样间隔（50/97/200 ms）、夹心空闲基线漂移及两档观测器开销；检索专项仅在 15 W 计时分辨率探针证实可辨识后才条件启动；默认撤回 `cpu4` 定量能耗主张 |
| **C-E05：降精度/导出后的测距保真** | 严格历史 CSV **80/92 PASS、12/92 FAIL**（4 配置 × 3 路径）；补充严格 IEEE FP32 参考 **92/92 PASS**；加速路径对板端 GPU FP32 **24/24 PASS**（最大 `\|ΔMAE\| = 0.363 m`，另披露 2 次离散跳档与 20/24 逐窗 `> 0.5 m`）；24 项 FP16 探针 **23 PASS / 1 FAIL** | 撤回“104 条直接通过历史 CSV”；撤回“TF32 是历史差异的已证实原因”；撤回“MTCL 头部 9 节点全 FP32 保护”；彻底清除未证实的“Pure FP16 引擎” | R1 既有未变更路径无需重测（`recheck_r1`）；但**任何 R2 新增/修改路径**（精简加载器、新 `cpu1`、检索拆分等）均须在 `verification` 执行全 700 窗 `execute_r2` 保真验证；`q3_scm` 同环境/跨平台 ULP 按修复后口径实测确认；12 项历史失败的正式豁免权留待作者书面裁决 |

---

## 6. Sonnet 遗留代码的质量审查与整改

对 Sonnet 第一波 7 个新增模块、4 个已修改文件及 12 份测试/计划进行逐行源码审计与交叉质询后，完整保留了可复用的正确算法骨架，并修复了全部关键缺陷（详表见 [`stage2/implementation_report.md`](../../../../output/data/topic11-jetson-supplement-r2/20261215T074500Z-topic11-r2/stage2/implementation_report.md)）：

1. **数值与精度（`precision_audit.py`, `streaming_frontends.py`, `pack_haiqin_bundle.py`, `export_wrappers.py`）**：统一 `AuthorException` schema（含 `origin` 防程序自签）；修复 `cudnn_conv_tf32=None` 静默放行，增补 `cudnn_rnn_tf32` 与 `TORCH_ALLOW_TF32_*_OVERRIDE=1` 冲突检测；补齐空格/重复 `trtexec` 标志解析；修复 `verify_q3_ring_vs_cold_1ulp` 跳窗 `max_abs` 漏更新，新增 `verify_q3_functional_sequence(0,1,2,57,698,699,0)` 与异构平台 `compare_ulp_cross_platform`；强制 `disable_tf32_ieee()`、非空 `fp32_layer_names` 与真实 `inspect_trt_layer_info`（零 `"Pure FP16"`）。
2. **计时与独立遥测（`timing_core.py`, `telemetry_collector.py`）**：补齐 `WindowTimer` Stage B（H2D+D2H）、CUDA Stage C 事件、`pred_range_km`/`window_center_s`、`wrap_flags` 与 `WarmupPolicy.evaluate()`；新增 `analyze_aa_noise` 与 `analyze_observer_ab_ba`（严禁无依据扣除观测开销）；**捕获并彻底修复 `telemetry_collector.py` 信号处理器内调用 `threading.Event.set()` 导致的非重入锁自死锁**（改为无锁 `_SignalFlag`，10×2 压测零死锁）；修复 `SIGINT`/`SIGTERM`/`PARENT_GONE` 覆写问题；新增多 `hwmon` 元数据与风扇采集；并行输出旧乘积与全跨度梯形积分能耗。
3. **运行内存与精简加载器（`memory_probe.py`, `deploy_loader.py`）**：彻底替换 `not_run_stage2` GPU 脉冲骨架，实现可插拔 `GpuPulseAdapter`（`TorchCudaGpuPulseAdapter` 实机写入/同步/释放 + `SimulatedGpuPulseAdapter` 离线测试）；持久化采样错误并拒绝缺字段放行；补齐 `LaunchHandshake`、重复测量 `(pid, start_ticks)` 唯一性、UMA 分层统计、`enforce_bartlett_last_order` 与 `check_post_exit_recovery`；修复 Linux `/proc` 真实测试中 `final_read` 线程数断言；完整实现 `export_slim_payload`/`load_slim_payload`、0-D 标量修复、严格 SHA256 绑定与 700 窗 `verify_numerical_equivalence`。
4. **计划清单、安全隔离与调度恢复（`edge_plan.py`, `edge_dispatch.py`, `pack_cli.py`, `remote.py`）**：建立单一事实源版本化 `task_manifest` 统一派生派发清单、`*_expected.csv`、分档硬上限预算（`total_max_s_by_mode: {"15W": 7200.0, "10W": 5400.0}`）与验收集合并自动验证相等；强制 `simulation` / `pilot` / `formal` 三域凭据隔离（模拟产物隔离于 `_simulated/`、`authorizes_real_device=False`；正式 `run` 强制校验全部 9 类摘要、磁盘非占位证据、V7 独立 `haiqin_verifier` 及必填 `verification_id` + `allowed_keys_digest` 的 `author_manual` 确认）；新增 `status`/`fetch` 子命令、`--include-conditional` 选项、指数退避、`DeviceDisconnected` 保护、补传零重测（`transfer_pending=True`）、`interrupts.jsonl` 与 PGID 精确清理；修复多档组合 `_check_bartlett_order`。
5. **板端执行器（`jetson_runner.py`）**：完整接通 6 项标准 `--req-json -` 线协议与 4 个 R2 独立 worker；彻底删除 F05c 自动豁免与 `_refresh_verified_fp32_record` 原位覆写；写入 TRT `--noTF32` 与构建审计元数据；强制 80/12/24 互斥分桶与续跑非覆写 `mode_check_resume_*.json`；**响应 I 组 `BLK-01` 彻底清除全部非夹具 `fixture_mode=True` 与静默合成回退**（缺真实输入一律 fail-closed，正式模式严禁夹具 `E_FORMAL_FIXTURE_FORBIDDEN`），并以 `_infer_one_window_timed` 修复非夹具 Stage A/B/C 计时边界（`gap_ns >= 0` 恒成立）及真实 `/proc/meminfo`+热区退出复核基线。
6. **审计器与绘图器（`topic11_jetson_edge_summary.py`, `topic11_jetson_edge_plots.py`）**：全量关闭 31/31 历史盲区（28 审计 + 3 绘图）及 `F14e`；实施四字段独立 R2 签核（永久保留 R1 `FAIL`）；将默认输出目录双双隔离至 `output/{data,figure}/topic11-r2-review/` 并对 R1 目录加写保护；修复图 1–3 全部科学表达与二维防重叠排布（含图 3 Panel b 外部图例与图 2 Panel c 柱内白字标注）。

---

## 7. 实验设计和实际代码修改清单

完整设计变更对照见 [`stage2/design_changes.md`](../../../../output/data/topic11-jetson-supplement-r2/20261215T074500Z-topic11-r2/stage2/design_changes.md)，文件级清单见 [`stage2/implementation_report.md`](../../../../output/data/topic11-jetson-supplement-r2/20261215T074500Z-topic11-r2/stage2/implementation_report.md)。

- **已修改的 Git 跟踪文件（仅 9 个，100% 位于 `scripts/remote_workflow/`）**：
  - `scripts/remote_workflow/edge_benchmark/export_wrappers.py`
  - `scripts/remote_workflow/edge_benchmark/jetson_runner.py`
  - `scripts/remote_workflow/edge_benchmark/pack_haiqin_bundle.py`
  - `scripts/remote_workflow/edge_benchmark/streaming_frontends.py`
  - `scripts/remote_workflow/pack_cli.py`
  - `scripts/remote_workflow/remote.py`
  - `scripts/remote_workflow/topic11_jetson_edge_summary.py`
  - `scripts/remote_workflow/topic11_jetson_edge_plots.py`
  - `scripts/remote_workflow/tests/test_topic11_edge_benchmark.py`
- **新增业务模块与冻结配置（8 个）**：`scripts/remote_workflow/edge_benchmark/{precision_audit,timing_core,telemetry_collector,memory_probe,deploy_loader}.py`、`scripts/remote_workflow/{edge_plan,edge_dispatch}.py`、`doc/topic11/pilot-plan.json`（`plan_id = 0bc75d3bfebeb3ee4e49c7a59a8344d952023ade06a8f6bb9dc3f1cce1e4db58`）。
- **新增自动化测试套件（13 个）**：10 个纳入 `quick` 的快速单测 `scripts/remote_workflow/tests/test_topic11_r2_*.py`，以及 3 个隔离于 `scripts/remote_workflow/tests_full/` 的长时浸泡与 68 项全量故障注入脚本。
- **三层架构隔离与零越界**：`scripts/data_processing/`、`scripts/network_training/`、`pyproject.toml`、`uv.lock`、`.python-version` 与 `doc/report/` **0 修改**。

---

## 8. `verification` / `run` 的真实调用链及使用说明

完整命令手册与 `--help` 实测签名见 [`stage2/commands.md`](../../../../output/data/topic11-jetson-supplement-r2/20261215T074500Z-topic11-r2/stage2/commands.md)，统一接口契约见 [`stage2/interface_contract.md`](../../../../output/data/topic11-jetson-supplement-r2/20261215T074500Z-topic11-r2/stage2/interface_contract.md)。

- **真实调用链**：`./scripts/run.sh base_pack edge-benchmark {verification,run,status,fetch}` → `pack_cli.py`（纯 stdlib 解析）→ `edge_dispatch.py`（计划冻结校验、本地独占锁、三域凭据校验、异步状态机与零重测补传）→ `edge_plan.py`（`task_manifest` 展开、预算与集合等价校验）→ `remote.py`（SSH 短请求封装，`SshDevice` 强制 `fixture_mode=False`）→ `jetson_runner.py` 6 项标准 `--req-json -` 线协议（`probe` / `verification-step` / `pilot-collect` / `run-dispatch` / `run-status` / `run-fetch`）→ 4 个独立进程 R2 worker（`_worker-r2-latency` / `_worker-r2-power` / `_worker-memory-startup` / `_worker-gpu-pulse`）与独立会话长任务 `_r2-run-worker`。
- **核心操作规程（获批进入阶段 3+ 后）**：
  1. 每次仅操作单一功耗档位（`15W` 或 `10W`）；脚本严禁自动切档或自动触发下一阶段。
  2. `verification --profile pilot` 仅用于阶段 3 轻量试跑与参数标定（默认运行推荐集，可显式附 `--include-conditional` 启用条件扩展），**永不生成正式放行凭据**。
  3. 正式 `verification`（V1–V7 + 独立 `haiqin` V7 复算）通过后自动退出，须作者审阅 `verification.json` 并签发绑定 `verification_id` 与 `allowed_keys_digest` 的 `author_confirmation.json` 后，方可显式运行 `run`。
  4. 网络中断或传输异常时，先以 `status` 查询状态，再以 `fetch` 零重测补传已封存产物，或以 `run --resume-run <run_id>` 仅补跑未完成键。

---

## 9. 全部测试、故障注入及 `quick` 结果

完整 20 项离线测试总表见 [`stage2/test_report.json`](../../../../output/data/topic11-jetson-supplement-r2/20261215T074500Z-topic11-r2/stage2/test_report.json)（**T01–T20 全部 20/20 `PASS`**）：

| 测试组 | 执行环境 | 规模与实测结果 | 证据路径 |
| --- | --- | --- | --- |
| **T01–T15：14 套 R2 单元、集成、隔离与浸泡测试** | `haiqin` 冻结 `uv`（PyTorch 2.11+cu128, NumPy 2.4, SciPy 1.18, Matplotlib 3.10, Linux `/proc`） | **486 运行，0 失败，0 错误**（3 项本地 R1 `trt_builds` 路径单测已在 Mac 实跑通过，总计零漏测） | [`stage2/haiqin_unit_and_soak_report.json`](../../../../output/data/topic11-jetson-supplement-r2/20261215T074500Z-topic11-r2/stage2/haiqin_unit_and_soak_report.json) |
| **T17–T18：68 项历史故障注入与 31 项盲区关闭** | `haiqin` 冻结 `uv`（最终定稿源码） | 干净基线 **`PASS`（0 误报）**；**68/68** 精确命中目标 `CHK-*`；**31/31** 历史盲区关闭（剩余 `0`）；`F14e` ULP 缺陷修复；`RD1`–`RD5` 真实批次差分全部命中 | [`stage2/fault_regression_68.csv`](../../../../output/data/topic11-jetson-supplement-r2/20261215T074500Z-topic11-r2/stage2/fault_regression_68.csv)、[`stage2/historical_blindspots_31.csv`](../../../../output/data/topic11-jetson-supplement-r2/20261215T074500Z-topic11-r2/stage2/historical_blindspots_31.csv)、[`stage2/fault_regression_68_summary.json`](../../../../output/data/topic11-jetson-supplement-r2/20261215T074500Z-topic11-r2/stage2/fault_regression_68_summary.json) |
| **T16：真实 R1 6,200 文件只读审计回归** | `haiqin` 冻结 `uv`（挂载真实 `bundle_audit` + `gates_evidence`） | **`real_batch_sanity_ok = true`**；`r1_strict_original_spec_status = FAIL`、`r2_engineering_status = PASS`、`engineering_count = 0`；`total_valid_records = 942`、`80/12/24` + `23/1`；精准保留 `24` 项纯科学失败（12 `cpu4` CV + 12 历史 CSV 保真） | [`stage2/real_batch_findings.csv`](../../../../output/data/topic11-jetson-supplement-r2/20261215T074500Z-topic11-r2/stage2/real_batch_findings.csv)、[`stage2/r1_audit_regression/summary.json`](../../../../output/data/topic11-jetson-supplement-r2/20261215T074500Z-topic11-r2/stage2/r1_audit_regression/summary.json) |
| **T19：R1 隔离回归绘图（3 × 300 DPI PNG）** | `haiqin` 冻结 `uv`（输出隔离于 `stage2/regression_figures/`） | 图 1（5124×2139）、图 2（5148×3439）、图 3（5057×3681）全量含真实原始时间序列、300 DPI、红底审阅横幅，逐图视觉核验零标签/图例遮挡（含图 3b 外部图例释放 `MTCL 1-dom Q3/Q1` 与图 2c 柱内白字） | [`stage2/regression_figures/`](../../../../output/data/topic11-jetson-supplement-r2/20261215T074500Z-topic11-r2/stage2/regression_figures/) |
| **T20：官方仓库 `validate --suite quick`** | Mac 根目录发起 → `haiqin` 冻结 `uv` + NVIDIA RTX A5000 CUDA | **`PASS`（退出码 `0`，耗时 `3m50s`）**；`run_id = 20261215T101700Z-base-full-all-all-937d33cf`；`source_sha256 = 852de6ff...` 与当前工作区精确一致；`workflow.unit_tests = 767`（`120.25 s` << `240 s`），全部 11 个 Topic 11 快速单测模块被发现并通过，`tests_full/` 严格排除；全仓库 8 组单测合计 **`1,031` 项 PASS** + 38 路神经模型 CUDA + `data_numerical` + `source_unchanged_after_validation` 均 PASS | [`stage2/quick_validation.json`](../../../../output/data/topic11-jetson-supplement-r2/20261215T074500Z-topic11-r2/stage2/quick_validation.json)、`output/data/20261215T101700Z-base-full-all-all-937d33cf/report.json` |

---

## 10. 独立验收结果

本次安排了完全未参与阶段 1/2 任何源码或文档编写的 **I 组独立只读对抗性验收智能体**，直接基于源码、原始 CSV/JSON、二进制 PNG 视觉检查、Git 哈希与本地活体对抗测试开展两轮闭环验收（详表见 [`stage2/acceptance/independent_acceptance_report.md`](../../../../output/data/topic11-jetson-supplement-r2/20261215T074500Z-topic11-r2/stage2/acceptance/independent_acceptance_report.md) 与 [`stage2/acceptance/acceptance_checklist.json`](../../../../output/data/topic11-jetson-supplement-r2/20261215T074500Z-topic11-r2/stage2/acceptance/acceptance_checklist.json)）：

- **第一轮独立验收（`FAIL`）**：精准识别出 4 项离线阻断项（`BLK-01` `jetson_runner.py` 非夹具路径存在硬编码 `fixture_mode=True`/合成回退及负 `gap_ns`；`BLK-02` `real_batch_findings.csv` 因误传父目录而非 `bundle_audit` 致基线失真；`BLK-03` 图 3 Panel b 图例遮挡 `MTCL 1-dom Q3/Q1`；`BLK-04` 10 W 硬上限 `7200/6300` 与 `5400` 脱节）及 5 项加固建议（`OBS-01`–`OBS-05`）。
- **整改与二轮独立对抗复核（`PASS`）**：逐项完成全部 4 项阻断与 5 项加固修复、重跑全量 `haiqin` 测试（486 项）与最终官方 `quick` 验证（`source_sha256 = 852de6ff...`）后，I 组经独立重测（175 项本地对抗用例 + 直接非夹具 fail-closed Python 探针 + 3 图视觉重检 + 1,817 文件 `source_sha256` 重算）确认：**全部 12 项技术验收域 12/12 `PASS`，4/4 阻断项清零，5/5 加固项关闭，0 未解离线阻断项，0 未解观察项。**

---

## 11. 尚未经过 Jetson 实机验证的事项（`DEFERRED_TO_JETSON`）

离线测试通过**绝不代表** Jetson 实机验证通过。以下 9 项硬件依赖事项已按单写者要求全部完成离线代码实现与仿真验证，明确标注为 **`DEFERRED_TO_JETSON`**，须待作者签署授权进入阶段 3 后逐项在实机验证（详细门禁见 [`goal/blockers.md`](../../../../output/data/topic11-jetson-supplement-r2/20261215T074500Z-topic11-r2/goal/blockers.md)）：

| 编号 | 待 Jetson 实机验证事项 | 阶段 3 实机验证方法 | 客观上板验收判据 |
| --- | --- | --- | --- |
| `JET-01` | Jetson Orin NX 实机 `nvpmodel -q`、默认模板、CUDA SM 数（8-SM/4-SM）、时钟与热区只读探测 | `P0` `hardware_precheck`（15 W & 10 W） | 档位/模板/SM 数与 `--mode` 精确一致，传感器读数有限，无锁冲突，只读零修改 |
| `JET-02` | INA3221 真实 sysfs/寄存器参数（`samples`/`update_interval`/分流电阻）、风扇与 50/97/200 ms 采样标定 | `P0`/`P2` `power_interval` 与 `baseline_drift`（15 W & 10 W） | 实际采样间隔抖动 `<= 2x`、`gap_limit_exceeded == 0`、SHA256 完整、基线漂移可量化 |
| `JET-03` | 实机外部观测器 A/A 噪声底噪与 AB/BA/BA/AB 平衡配对开销 | `P1`/`P2` `observer_aa` & `observer_ab`（15 W & 10 W） | 先确立 A/A 噪声，再给出无抵消 AB/BA 均值与 P99 区间，按 `scope-v2.json` 判定 C-E02 触发 |
| `JET-04` | Jetson 统一内存（UMA）下 CPU 128 MiB 触页与 GPU 256 MiB 写入/同步/释放已知脉冲可见性 | `P0`/`P1` `empty_shell` & `pulse_calibration`（15 W） | 目标最短台阶 3/3 全检出、增量误差达标、退出无泄漏，严禁 RSS+CUDA 相加 |
| `JET-05` | 实机从第 0 窗起的预热轨迹、冷却达标（`idle + 3 °C`，`<= 120 s`）与满载/1 Hz 双公式能耗 | `P2`/`P3` `warmup_traj` & `power_interval`（15 W & 10 W） | 预热与同期频率收敛，冷却在时限内回归，双公式能耗并列无假 0 W |
| `JET-06` | `existing_loader` 与 `slim_loader` 实机内存/启动分离、700 窗板端数值等价与 Bartlett 置尾退后复核 | `P2`/`P3` `memory_startup`（15 W，Bartlett 严格置尾） | 全 700 窗等价误差过门禁，重复 `(pid, start_ticks)` 唯一，Bartlett 退出后内存/温度回归基线 |
| `JET-07` | 15 W 固定权重检索计时分辨率探针 | `P2` `timing_resolution`（15 W） | 仅当分辨界限小于预期检索效应且需主张检索耗时时才触发 A.3 正式专项 |
| `JET-08` | 实机 TensorRT 引擎审计（`--noTF32`、层精度 JSON、非空 `fp32_layer_names`）与板端 Q3 7 窗功能序列 | `P1` `functional_check` 与正式 `verification` V3/V4 | `audit_engine_build` PASS、零 `"Pure FP16"`、同环境 Q3 序列 `<= 1 ULP` |
| `JET-09` | 实机端到端 Pilot、人工 15 W→10 W 切档、正式 `verification`（V1–V7）与正式单档 `run` | 阶段 3 → 阶段 5 → 阶段 6（逐阶段作者签核） | 全部受手写 `author_confirmation.json`、独占锁、原子封存与三端核验约束，零静默绕过 |

---

## 12. 阶段 3 最小、推荐与条件扩展方案（`pilot-v2`）

本轮彻底摒弃前版脱节估算，由唯一冻结计划 [`doc/topic11/pilot-plan.json`](../../../../scripts/remote_workflow/jetson_pack/configs/pilot-plan.json)（`plan_id = 0bc75d3bfebeb3ee4e49c7a59a8344d952023ade06a8f6bb9dc3f1cce1e4db58`）统一生成全部逐任务清单（[`stage2/pilot/pilot_expected.csv`](../../../../output/data/topic11-jetson-supplement-r2/20261215T074500Z-topic11-r2/stage2/pilot/pilot_expected.csv)）与预算（[`stage2/pilot/pilot_budget_and_protocol.md`](../../../../output/data/topic11-jetson-supplement-r2/20261215T074500Z-topic11-r2/stage2/pilot/pilot_budget_and_protocol.md)）：

- **P0 最小功能检查（9 任务：15 W 7 项 `8.0 min` / 10 W 2 项 `3.25 min`）**：只读硬件/档位/SM 数/INA3221 预检 → 空壳对照 → CPU 128 MiB / GPU 256 MiB 已知脉冲标定（仅 15 W）。任一 P0 硬检失败立即熔断，绝不进入 P1–P3。
- **P0–P3 推荐试跑范围（71 任务：15 W 45 项 `63.0 min` / 10 W 26 项 `44.4 min`）**：在 P0 基础上依次执行 P1 最小测量链路与 A/A 噪声 → P2 平衡 AB/BA 观测器配对、快路径预热轨迹、满载/1 Hz 功率采样间隔与夹心基线漂移、15 W 代表 Q3 资产内存/启动（Bartlett GPU 严格置尾）与 15 W 固定权重检索分辨率探针 → P3 独立确认轮（默认 `--include-conditional=False` 仅执行此推荐范围）。
- **P3 条件扩展（+12 任务：15 W +7 项 `+13.8 min` / 10 W +5 项 `+12.8 min`）**：仅在 P2/P3 触发必要扩展条件时通过 `--include-conditional` 显式激活（如重型模型限量扩展、次级采样间隔或第二轮候选确认；仍严格遵守最多 2 轮参数筛选上限，CPU4 干预与 4-SM 重建默认关闭）。

---

## 13. 15 W / 10 W 板卡预算和人工操作节点

全部机时直接由 `edge_plan.compute_plan_budget` 从单一事实源 `task_manifest` 计算并经 `edge_dispatch` 分档硬上限强制执行（详表见 [`stage2/pilot/pilot_budget_estimate.json`](../../../../output/data/topic11-jetson-supplement-r2/20261215T074500Z-topic11-r2/stage2/pilot/pilot_budget_estimate.json)）：

| 档位 | P0 最小功能检查 | P0–P3 推荐试跑 | 推荐含 25% 余量 | P3 条件扩展增量 | 全含条件+25% 余量 | 单项超时总和（极端最坏） | 硬停止上限（代码强执行） | 任务数（最小/推荐累计/条件/合计） |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| **15W** | 8.0 min (480 s) | 63.0 min (3,780 s) | 1.31 h | +13.8 min (830 s) | 1.60 h | 3.28 h | **2.00 h** (7,200 s) | 7 / 45 / 7 / 52 |
| **10W** | 3.25 min (195 s) | 44.4 min (2,665 s) | 0.93 h | +12.75 min (765 s) | 1.19 h | 2.23 h | **1.50 h** (5,400 s) | 2 / 26 / 5 / 31 |
| **双档合计** | **11.25 min** | **107.4 min (1.79 h)** | — | **+26.6 min** | **2.79 h** | — | **3.50 h** | **83** |

- **估时依据透明拆分**：15 W（`r1_measured = 1,815 s` [24 项]、`formula_estimate = 2,030 s` [13 项]、`pending_hardware_confirm = 765 s` [15 项]）；10 W（`r1_measured = 1,360 s` [18 项]、`formula_estimate = 2,070 s` [13 项]、`pending_hardware_confirm = 0 s`）。
- **人工操作与切档节点**：
  1. **节点 1（进入 15 W Pilot 前）**：作者审阅本报告、确认 Jetson 处于 `15W (MODE 2)` 并签发 `author_confirmation_pilot_15W.json`。
  2. **节点 2（15 W → 10 W 人工切档，共 1 次）**：15 W 全部 P0–P3 完成后，作者审阅 15 W 试跑结果，**人工切档至 `10W (MODE 1)`（必要时重启）并静置热平衡约 5–15 min**（单列不混入板卡计算时长），签发 `author_confirmation_pilot_10W.json` 后执行 10 W Pilot。
  3. **节点 3（阶段 3 结束后 → 阶段 4 冻结）**：作者依据双档实测标定结果裁决阶段 4 正式实验参数与补测集合，再分别签署后续阶段 5 `verification` 与阶段 6 `run`（对应估时公式见 `pilot_budget_estimate.json` `downstream_estimation_formulas`：例如 15 W 仅 13 项 Q3 内存与新 `cpu1` 路径的 `verification` 约 `15–35 min`，15 W 52 次内存启动主线 `run` 约 `0.8–1.3 h`，若触发 24 条双档功耗补测每档约 `0.55–0.75 h`）。

---

## 14. 当前 Git 工作区状态与受保护基线零篡改证明

经 [`stage2/closing_integrity_check.json`](../../../../output/data/topic11-jetson-supplement-r2/20261215T074500Z-topic11-r2/stage2/closing_integrity_check.json) 与 I 组独立核查（`PASS`）：

- **Git 提交与标签**：`HEAD == topic11-round1-measured^{commit} == c2e61c13a60f2d3b62149f76380a9fe599389515`，**未 `git commit`、未 `git push`、未修改任何 Git 标签**。
- **修改范围严格受控**：9 个修改的已跟踪文件全部位于 `scripts/remote_workflow/`；未跟踪源码/计划仅包含 `doc/topic11-remediation-plan.md`（接手前即存在）、`doc/topic11/`、`scripts/remote_workflow/{edge_plan,edge_dispatch}.py`、`scripts/remote_workflow/edge_benchmark/{precision_audit,timing_core,telemetry_collector,memory_probe,deploy_loader}.py`、`scripts/remote_workflow/tests/test_topic11_r2_*.py` 与 `scripts/remote_workflow/tests_full/`；无 macOS `._*` 残留。
- **受保护基线 100% 完整未动**：
  - 7 份冻结规范/报告/R1 正式图件与 `topic11-round1-measured` 逐字节一致；
  - R1 6,200 文件封存清单 SHA256 (`c28e49a9...`) 与 R1 验收 `findings.csv` SHA256 (`978b3cbf...`) 精确一致；
  - 3 棵 R1 只读目录（`6,254` 文件、`227` 文件、`94` 文件）文件数与总字节数 0 变化；
  - `scripts/data_processing/`、`scripts/network_training/`、`pyproject.toml`、`uv.lock`、`.python-version`、`AGENTS.md`、`doc/report/`、MATLAB 参考实现、原始海试数据及论文仓库（`/Volumes/exDateDisk/projects/papers/paper2026-CPK`）均为 0 变更。

---

## 15. 需要作者最终审阅和批准的事项

请作者审阅以下 4 类决策并给予书面确认，随后方可进入阶段 3 实机 Pilot：

1. **审阅六项默认设计方向并确认正式裁决口径**：
   - 是否批准采用**对称 IEEE FP32 补充参考**并决定是否对 12 条历史 CSV 保真失败签发独立 `AuthorException`（当前软件绝不自动豁免，永久保留 80/12/24 分列）；
   - 是否保留 **15 W / 10 W 双档定量能耗比较**（按受影响完整比较组条件补测）；
   - 是否批准 **`q3_scm` 同环境 `<= 1 ULP` 与跨平台 HDF5 比对分离**策略；
   - 是否确认 **固定权重检索先跑 15 W 分辨率探针、CPU4 机制诊断默认关闭、4-SM 引擎重建默认关闭**；
   - 是否确认 **运行内存采用 15 W 单档 13 项 Q3 核心资产为主线**（默认不重复测 10 W 内存）；
   - 是否批准保留当前经完整审计与修复后的 R2 源码实现。
2. **审阅阶段 3 轻量试跑方案 `pilot-v2` 与机时上限**：确认 [`doc/topic11/pilot-plan.json`](../../../../scripts/remote_workflow/jetson_pack/configs/pilot-plan.json)（`plan_id = 0bc75d3b...`）的 P0–P3 范围、15 W（推荐 `63.0 min` / 上限 `2.00 h`）与 10 W（推荐 `44.4 min` / 上限 `1.50 h`）预算及 1 次人工切档流程。
3. **签发阶段 3 上板前手写确认文件**：按 `topic11-edge-author-confirmation-v1` 协议手写并签署 `author_confirmation_pilot_15W.json`（及 15 W 试跑完成并人工切档后的 `author_confirmation_pilot_10W.json`），正式授权连接 Jetson Orin NX 执行 `verification --profile pilot`。
4. **Git 提交流程决策**：确认是否需在进入阶段 3 前由作者或经明确指令对当前未提交的阶段 1/2 整改代码与冻结 `doc/topic11/pilot-plan.json` 执行 `git commit`（本次严格遵守禁令，未做任何提交或推送）。

---

## 附：核心交付物统一索引（`output/data/topic11-jetson-supplement-r2/20261215T074500Z-topic11-r2/`）

- **总报告**：`stage1-stage2-final-report.md`
- **阶段 1（`stage1/` & `diagnosis/`）**：`stage1/stage1_acceptance_final.md`、`stage1/coverage_audit.json`、`stage1/group_member_map.csv`、`stage1/prediction_reconciliation.csv`、`stage1/prediction_reconciliation_summary.json`、`stage1/r2_p1_10_onehz_wakeup_latency.csv`、`stage1/findings_resolution.csv`、`stage1/findings_extra_subagent_items.csv`、`stage1/scope-v2.json`、`stage1/scope_v1_to_v2_diff.md`、`diagnosis/reuse_decisions.csv`、`diagnosis/reuse_decisions_summary.json`、`diagnosis/diagnosis.md`、`diagnosis/gemini_review.md`、`diagnosis/integrity_closing_check.json`
- **阶段 2（`stage2/`）**：`stage2/interface_contract.md`、`stage2/design_changes.md`、`stage2/implementation_report.md`、`stage2/commands.md`、`stage2/test_report.json`、`stage2/haiqin_unit_and_soak_report.json`、`stage2/fault_regression_68.csv`、`stage2/fault_regression_68_summary.json`、`stage2/historical_blindspots_31.csv`、`stage2/real_batch_findings.csv`、`stage2/r1_audit_regression/summary.json`、`stage2/quick_validation.json`、`stage2/closing_integrity_check.json`、`stage2/regression_figures/*.png`、`stage2/pilot/*`、`stage2/acceptance/{independent_acceptance_report.md,acceptance_checklist.json}`
- **Goal 状态与接手快照（`goal/`）**：`goal/goal_state.json`、`goal/task_checklist.csv`、`goal/progress.md`、`goal/decisions.md`、`goal/blockers.md`、`goal/verification_log.jsonl`、`goal/handoff.md`、`goal/takeover_snapshot/takeover_manifest.json`
