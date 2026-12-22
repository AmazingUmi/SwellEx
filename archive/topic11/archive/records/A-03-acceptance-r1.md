# SwellEx 专题 11（`20261212T171211Z-topic11`）独立多智能体验收报告

> **历史记录** · [A-03 任务书](../../tasks/A-03.md) · [验收索引](../../acceptance/README.md) · [当时的原件](../../../../output/data/topic11-acceptance-20261215T024812Z/acceptance.md) · [来源与摘要](../../reports/sources.csv)
> 本文保留当时的判定和建议。文中相对路径以原件为准，后续进度见[专题导航](../../README.md)。

- **验收批次**：`20261212T171211Z-topic11`（Git `HEAD = 2005494d4a85dc716198d23d7c3a7a8f5ef3949d`）
- **验收时间（UTC）**：`2026-12-15T02:48:12Z` – `2026-12-15T03:30Z`
- **验收目录**：`/Volumes/exDateDisk/projects/SwellEx/output/data/topic11-acceptance-20261215T024812Z/`
- **独立性声明**：本轮由主控（`coordinator`）组织 A–G 七个专业独立子代理通过共享消息板并行取证、独立在 `haiqin` 冻结 `uv` 环境（Python `3.14.4` / NumPy `2.4.3` / PyTorch `2.11.0+cu128`，`-B`）从原始文件重算（严禁导入原汇总器或绘图器），经 19 条组间直接交叉质询与主控独立复现裁决形成。全程严格只读，原始交付、代码、图件与板卡状态零改动。

---

## 首屏：十维独立验收总控裁决矩阵

> **基本验收原则**：**行政流程完结、工程四门禁通过、底层数据覆盖齐全、实验按原方案验收通过、下游论文可直接采用**是五个彼此独立的命题；**任何已知硬门槛 `FAIL` 均不得被其他 `PASS` 项抵消**。

| 编号 | 验收维度 | 独立裁决 | 核心实证结论与阻断/保留依据 | 关键证据路径 |
| :---: | --- | :---: | --- | --- |
| 1 | **工程四门禁**（Wave 0 & 收口 Quick/Smoke） | **PASS（附单测保留意见）** | 4 次官方门禁（`fa7de5ed`/`2e90d3b1`/`f466ce4d`/`ebfdde1c`）全 PASS；同阶段 `source_sha256` 一致（Wave 0 `2bfa67a5`、收口=当前本地 `992ef72d` 零漂移）；四次与 Jetson 244 份脚本 `code_sha256=2d237026` 一致；Smoke `data_generation=SKIP` 合法、保护目录 0 改动、19/19 专题单测均 `ok`。**保留意见**：`test_topic11_edge_benchmark.py:L750/L849/L1117` 存在负控错键（`cpu4` 代 `cpu_fp32`）与漏 `api` 缺陷，削弱单测实际保障力，且此前有 8 次早期门禁重试（含运行 PID 16951 的 `7711d3e8`） | [`recomputed/four_gates_audit.json`](../../../../output/data/topic11-acceptance-20261215T024812Z/recomputed/four_gates_audit.json), [`a-lineage/report.md`](../../../../output/data/topic11-acceptance-20261215T024812Z/a-lineage/report.md), [`g-adversarial/report.md`](../../../../output/data/topic11-acceptance-20261215T024812Z/g-adversarial/report.md) |
| 2 | **资产、来源、覆盖与操作流程** | **数据 `PASS` / 流程 `FAIL`** | **数据与封存全项 `PASS`**：3 份冻结规范全周期零改动；942 有效键（666 时延 + 276 功耗，另 3 条失效原件）15 层双向差集 0 误差；28 运行 / 30 资产 / 133 打包文件 / 三端 6,200 封存文件（`487,842,352 B`、`c28e49a9`）SHA256 全验零差。**流程 `FAIL`**：(a) PID 32028 `--resume` 原地覆写 PID 16951（`code=e51971f2`、`MAXN_SUPER`）的 100/116 正式记录、20/24 探针（缺失 `gate_basis` 1:1 实证）、30 静态与 49 引擎的 `bundle_manifest_sha256`；(b) `audit_15W_final` 已 `FAIL` 仍切 10 W，无磁盘书面批准且 `events.jsonl:L17` 误记 `exit_code=0`；(c) `15W/mode_check.json` 被 `--resume` 覆盖 | [`recomputed/coverage_expected_vs_actual_diffs.json`](../../../../output/data/topic11-acceptance-20261215T024812Z/recomputed/coverage_expected_vs_actual_diffs.json), [`recomputed/fidelity_provenance_140.csv`](../../../../output/data/topic11-acceptance-20261215T024812Z/recomputed/fidelity_provenance_140.csv), [`recomputed/utc_timeline_59.csv`](../../../../output/data/topic11-acceptance-20261215T024812Z/recomputed/utc_timeline_59.csv) |
| 3 | **原方案数值保真**（`§2.3` 严格历史 CSV 单参考） | **FAIL** | 116 条正式路径中仅 `80/92` FP32 直过历史 CSV（**并非报告所称 `104`**），`12/92`（4 份 `nativeq-target`：`aca_{Q1,Q3}_sparse`、`mtcl_ft_{Q1,Q3}_full`）超出 `0.50 m` 单窗硬阈值（`0.57–2.35 m`，`mtcl_ft_Q1_full` 聚合 `ΔMAE=0.361 m` 亦超 `0.05 m`），波及 `mtcl_ft_Q3_full` 的 **`48/942`** 性能记录（30 时延 + 18 功耗） | [`recomputed/fidelity_140_paths.csv`](../../../../output/data/topic11-acceptance-20261215T024812Z/recomputed/fidelity_140_paths.csv), [`b-fidelity/report.md`](../../../../output/data/topic11-acceptance-20261215T024812Z/b-fidelity/report.md) |
| 4 | **变更方案数值保真**（4 资产双参考 IEEE FP32） | **数值 `PASS` / 治理与规范 `FAIL`** | **数值等价 `PASS`**：全部 116 正式路径通过（12 路径对 `haiqin` 严格 IEEE FP32 `<=2.21 mm`；6 离散模型原始分数差 `3.87×10⁻⁷–5.72×10⁻⁶ <= 10⁻⁴` 零跳档；24 `trt_accel` 聚合 `ΔMAE <= 0.363 m <= 0.50 m`；5 前端 12 真实 H5×700 窗 `haiqin` 独立验过；49 引擎均传 `--noTF32` 且 0 TF32 tactic）。**治理与规范 `FAIL`**：(a) 磁盘零书面批准；(b) `pack_haiqin_bundle.py:L499-514` 违背 §2.3 L110 混用新旧 TF32 接口，且 320 格因子消融证明历史差异是 `cudnn_conv_tf32 × 历史 batch_size (32/200)` 耦合效应；(c) 违背附录 B.3 L413——`0/24` 引擎为纯 FP16，`mtcl_ft_Q1_full` 9 层保护仅前 2 块 Cask Conv+ReLU 实跑 FP32（Myelin Gemm 仍为 `Half`）；(d) `104 vs 80+12+24` 计数器 Bug；(e) ULP 符号位 Bug（`+0/-0 = 2³²`） | [`recomputed/dual_ref_factorial_ablation_320.csv`](../../../../output/data/topic11-acceptance-20261215T024812Z/recomputed/dual_ref_factorial_ablation_320.csv), [`recomputed/trt_engines_49.csv`](../../../../output/data/topic11-acceptance-20261215T024812Z/recomputed/trt_engines_49.csv), [`recomputed/frontends_and_ulp_audit.json`](../../../../output/data/topic11-acceptance-20261215T024812Z/recomputed/frontends_and_ulp_audit.json) |
| 5 | **时延重复性**（222 组三轮 `CV < 10%`） | **FAIL** | 精确复算 666 有效尝试 / 455,400 窗：`210/222` 通过，**`12/222` 失败**（100% 为 `cpu4`：15 W 5 组含 `cpk_Q3_sparse=17.27%`；10 W 7 组最高 `mtcl_1dom_Q3_full=38.48%`）；`176/176` 非 `cpu4` 与 `44/44 cpu1` 全部通过（`cpu1 <= 2.62%`）。另存在未披露 3 轮均值分位数低估合并 P99 达 `35.40 ms`（`15W cpu4 cpk_Q3_sparse` 低估 `30.44 ms`）与 49 份引擎 `MAXN_SUPER`（8-SM）构建拓扑混杂 | [`recomputed/latency_cv_failures_12.csv`](../../../../output/data/topic11-acceptance-20261215T024812Z/recomputed/latency_cv_failures_12.csv), [`recomputed/latency_aggregated_222_pooled_and_mor.csv`](../../../../output/data/topic11-acceptance-20261215T024812Z/recomputed/latency_aggregated_222_pooled_and_mor.csv), [`c-latency/report.md`](../../../../output/data/topic11-acceptance-20261215T024812Z/c-latency/report.md) |
| 6 | **实时性**（`< 1,000 ms` 零超时与抽样边界） | **PARTIAL（CPK 48/48 零超时 `PASS`，全矩阵受限）** | 三层口径严格分离：`208/222` 完整 2,100 窗零超时（`4` 组抽样 300 窗 `bartlett cpu1` 不可宣称完整 700 窗达标；`10` 组 `aca_Q3_full` 全线超时）；**`CPK-Net` `48/48` 完整 2,100 窗零超时**（全局最慢单窗 `238.76 ms`、`trt_accel <= 15.67 ms`、`cpu1 <= 50.15 ms`），但重复性合格为 **`47/48`**、实测 1 Hz 功耗回放覆盖 **`32/48`**（全部零超时）。软件回放不构成硬实时 WCET 证明 | [`recomputed/latency_cpk48.csv`](../../../../output/data/topic11-acceptance-20261215T024812Z/recomputed/latency_cpk48.csv), [`c-latency/report.md`](../../../../output/data/topic11-acceptance-20261215T024812Z/c-latency/report.md) |
| 7 | **功耗、能耗、热稳定与补测合法性** | **PARTIAL（底层数据 `PASS` / 归因与能耗波动 `FAIL`）** | **底层测量 `PASS`**：276 有效尝试 + 3 基线数值精确复现，0 重启、0 越限频率、0 冷却超时、926,055 窗回绕零错（`<=0.239 mm`）；`92/92` 满载 `VDD_IN` 功率 CV `<= 2.44%`；`18` 次 `aca_Q3_full` 1 Hz 跳过严格合规留空；3 项 15 W R3 `cpu1` 补测科学正当（原尝试使增量能耗虚高 `+25.2%–+33.4%`，且余下 276 有效尝试零漏检核峰）。**缺陷**：(a) **`11/92` 组单窗增量能耗 CV `>= 10%`**（7 个 `cpu4` Q3 + 4 个 10 W 8 mA 量化放大组）；(b) L150 推断核心电压下降与 EMC 降频无实测证据；(c) 10 W 仅单窗**增量**能耗 `46/46` 降，含空闲**总能耗 `35/46` 反升**；(d) 干扰始于 `22:12:27Z`（早于日志 42 s）且 D/W 未归档 `ps`/`journalctl`；(e) Q3 回绕 `prefill` 导致 `+1.76%–+2.10%` 绝对能耗偏置（0 方向翻转） | [`recomputed/power_aggregated_92.csv`](../../../../output/data/topic11-acceptance-20261215T024812Z/recomputed/power_aggregated_92.csv), [`recomputed/power_dual_mode_deltas_46.csv`](../../../../output/data/topic11-acceptance-20261215T024812Z/recomputed/power_dual_mode_deltas_46.csv), [`recomputed/power_invalid_vs_replacement_sensitivity.csv`](../../../../output/data/topic11-acceptance-20261215T024812Z/recomputed/power_invalid_vs_replacement_sensitivity.csv), [`recomputed/power_energy_cv_failures_11.csv`](../../../../output/data/topic11-acceptance-20261215T024812Z/recomputed/power_energy_cv_failures_11.csv) |
| 8 | **报告、三幅实图与部署资源公平性** | **FAIL** | **主报告与 3 索引 `FAIL`**：表 §4（L219）与表 §5.2（L267）因未转义竖线在 GFM 下损坏；`104 vs 80+12+24` 传播 3 份文档；3 处表格二次舍入、11 处正文实错、16 处索引不符；7 项过强因果断言（`libgomp/schedutil`、`ΔP∝CV²f`、L223 误称全用 9 s 窗、C-E04 隐去 11/24 CPK 变慢）。**3 张 PNG 全部 `FAIL`**：图 1(a) `15W cpu4` 2D 前沿 100% CV FAIL 无标记且图注写错档位/图例；图 2(d) `17/30` 柱形实心反色 + 印出 `4.92 (+-0.00)` 且遗漏 `cpu1`；图 3(a) 因 `_canonical_backend` 漏 `*_fp32` 静默丢弃 `PyTorch GPU FP32`、混用参考与聚合 0.50 m 线且图注虚构 3 项未绘内容。**资源 `FAIL`**：`0/30` `peak_rss_mib` 可用（`fork+execve` 继承 `759.078 MiB` + 同进程双载入优化器）；`0/4` 可部署 CPK 文件 `< 1 MiB`（漏列 ONNX `1.02–1.40 MiB`） | [`recomputed/report_table_reconciliation_1104.csv`](../../../../output/data/topic11-acceptance-20261215T024812Z/recomputed/report_table_reconciliation_1104.csv), [`recomputed/fig1_pareto_audit.json`](../../../../output/data/topic11-acceptance-20261215T024812Z/recomputed/fig1_pareto_audit.json), [`recomputed/fig2_audit.json`](../../../../output/data/topic11-acceptance-20261215T024812Z/recomputed/fig2_audit.json), [`recomputed/fig3_audit.json`](../../../../output/data/topic11-acceptance-20261215T024812Z/recomputed/fig3_audit.json), [`recomputed/static_footprint_30_assets.csv`](../../../../output/data/topic11-acceptance-20261215T024812Z/recomputed/static_footprint_30_assets.csv) |
| 9 | **整包验收状态与原审计器可靠性** | **整包 `FAIL` / 原审计器不可独用** | 整包按原预注册方案与现行交付件均判 **`FAIL`**（共有 12 项阻断验收问题、13 项影响结论问题、5 项文字图件问题）。G 组 68 项受控故障注入证实原审计器存在 **31 项重签后静默漏检盲区**（`--noTF32` 为 100% 死代码、不检窗序/预测值/45 s 黑洞/离散 `argmax`/清单缺失等），不可单独作为签收凭据；但本轮零导入独立全量复算证实**真实批次底层原始数据本身在这些项上全部干净** | [`findings.csv`](../../../../output/data/topic11-acceptance-20261215T024812Z/findings.csv), [`checks.csv`](../../../../output/data/topic11-acceptance-20261215T024812Z/checks.csv), [`recomputed/fault_injection_matrix_68.csv`](../../../../output/data/topic11-acceptance-20261215T024812Z/recomputed/fault_injection_matrix_68.csv), [`recomputed/real_batch_blindspot_audit.json`](../../../../output/data/topic11-acceptance-20261215T024812Z/recomputed/real_batch_blindspot_audit.json) |
| 10 | **下游论文可用性**（*Ocean Engineering* 附录 D） | **BLOCKED / PARTIAL** | 触发 [`doc/topic11-task-spec.md:L499`](../task-spec.md#L499) 硬门禁：在 `summary.json status == FAIL`、阻断报告/图件错误修复与作者就治理例外签字裁决前，下游论文仓 `/Volumes/exDateDisk/projects/papers/paper2026-CPK` **必须维持只读**。但在严格收窄口径、剔除 `peak_rss_mib`、改以 `cpu1` 与 `trt_accel` 为主后，`C-E01`–`C-E05` 各自的核心实证子集具有坚实底层原始数据支撑（见第 3 节保守引用句） | [`f-report/report.md`](../../../../output/data/topic11-acceptance-20261215T024812Z/f-report/report.md), [`e-resources/report.md`](../../../../output/data/topic11-acceptance-20261215T024812Z/e-resources/report.md) |

---

## 1. 对四项核心问题的直接回答

### 1.1 能否按原计划签收？
**不能（`FAIL`）。** 即使不计图文排版瑕疵，仅从原预注册方案（`doc/topic11-task-spec.md`、`doc/topic11-task-spec-detailed.md`）的硬门槛审查，本批次同时存在四类不可抵消的阻断事实：
1. **时延重复性硬门槛失败（`M-BLK-01`）**：`12/222` 组（全部在 `cpu4`，含 `CPK-Net` 核心部署配置 `15W cpu4 cpk_Q3_sparse` `CV = 17.27%`）未能通过三轮 `CV < 10.0%` 硬门禁，原交付 `summary.json` 本身已判 `FAIL`。
2. **原方案保真硬门槛失败且双参考缺书面批准（`M-BLK-02`）**：严格按原方案 §2.3 历史 CSV 单参考，12/116 正式 FP32 路径超出 `0.50 m` 单窗阈值（`0.57–2.35 m`）并波及 `48/942` 性能记录；事后启用的双参考虽在数值上证实板端与 `haiqin` 严格 IEEE FP32 一致（`<=2.21 mm`），但磁盘未存任何签署批准文件，且 `pack_haiqin_bundle.py:L499-514` 违反了 §2.3 L110 不混用新旧 TF32 接口的规定。
3. **跨代码/跨包 `--resume` 原地重盖与带 `FAIL` 切档（`M-BLK-03`, `M-BLK-04`）**：PID 32028 原地覆写了 PID 16951（`code=e51971f2`、`MAXN_SUPER`）100/116 正式记录、20/24 探针（致 `gate_basis` 缺失）、30 份静态资源与 49 份 TRT 引擎的 `bundle_manifest_sha256`；在 `audit_15W_final` 已判 `FAIL` 后未存书面豁免即切至 10 W，且 `events.jsonl:L17` 误记 `exit_code=0`。
4. **交付报告、三张 PNG 与表 5 内存指标均存在阻断性实错（`M-BLK-05`–`M-BLK-11`）**：`104 vs 80+12+24` 计数器 Bug、违反 B.3 L413 误标「纯 FP16」、两张 GFM 表格损坏、3/3 PNG 均含实质绘图或图注错误（图 2d `17/30` 柱反色、图 3a 丢 `PyTorch GPU FP32` 与 3 处图注幻觉、图 1a 100% CV-FAIL 前沿无标示）、`0/30` 可用 `peak_rss_mib`。

### 1.2 报告所称的 `FAIL` 是否准确且完整？
**结论方向（`FAIL`）准确，但原因清单既不完整，且自我评价遗漏了多项已证实的阻断性代码/图件/流程与统计实错。**
- **准确部分**：报告确认整包因 `12/222` 组 `cpu4` 时延 `CV >= 10%` 而判 `FAIL`，且 666 时延/276 功耗/116 保真/6,200 封存文件底层覆盖齐全、无篡改——本轮七组独立复算完全证实这些基础事实。
- **不完整与失实部分**：
  1. 报告把失败范围缩小为「仅 12 组 `cpu4` CV 波动」，未披露原方案保真失败与双参考/Option A 缺书面审批、`--resume` 原地重盖 PID 16951 产物、`events.jsonl:L17` 退出码误记、`15W/mode_check.json` 被覆盖以及 `11/92` 组单窗增量能耗 `CV >= 10%`。
  2. 报告将 `104/116` 误述为直接通过历史 CSV（实为 `80` 历史 + `12` 双参考 + `24` 对 Jetson GPU FP32），L261 甚至重复计数至 124。
  3. 报告把 30 项受 `fork+execve` 下限（`759.078 MiB`）与同进程双载入优化器污染的 `peak_rss_mib` 当作有效内存基线，且漏报 `.onnx` 文件大小（`1.02–1.40 MiB`）。
  4. 报告宣称「纯 FP16」（实为 `0/24`）、「9 层 FP32 保护」（实为前 2 块 Cask Conv+ReLU，Myelin Gemm 仍为 `Half`）、未披露 P99 为 3 轮均值（低估合并 P99 达 `35.40 ms`）、未披露 49 份引擎与 Bartlett 启动时间均在 `MAXN_SUPER` 下完成、且包含多处过强无消融因果断言（`100% libgomp/schedutil`、`ΔP∝CV²f`、`10W 全线更省能`、C-E04 原型数因果）。
  5. 报告内两张核心 Markdown 表在 GFM 下渲染损坏，3 张 PNG 均含阻断视觉/编码/图注缺陷，原审计器自身亦存在 31 项语义漏检盲区。

### 1.3 `CPK-Net` 哪些结论仍可信？（及不可信清单与保守论文引用句）

底层原始数据经三端 SHA256 与 455,400 时延窗 / 926,055 功耗窗独立重算证实真实洁净，因此 **`CPK-Net` 的核心部署优势子集仍然扎实可信，但必须剥离失实口径与过强归因**：

| 结论编号 | 裁决 | 严格可信子集 | 严禁引用 / 必须剔除部分 | 可直接进入论文的一句保守中文 |
| :---: | :---: | --- | --- | --- |
| **C-E01** | **PARTIAL** | 剥离优化器后的 FP32 活跃张量载荷 `0.68–0.92 MiB`（`168,084` 参数），较外部基线小 1–2 个数量级，规避 Bartlett Q3 `2.16 GiB` 展开表与 `8.86 GiB` 初始化峰值 | 严禁把 `peak_rss_mib`（0/30 有效）写入论文 Table 4；严禁笼统称磁盘部署文件 `<1 MiB`（`.onnx` `1.02–1.40 MiB`、`.pt` `2.48–2.98 MiB`、TRT `3.39–3.74 MiB`）；须注明 Bartlett `21.76 s` 展开测于 `MAXN_SUPER` | 在剥离训练优化器状态后的 FP32 活跃张量口径下，`CPK-Net` 四组部署配置的参数、常驻缓冲与原型记忆库合计占用 `0.68–0.92 MiB`（对应导出的 ONNX 文件为 `1.02–1.40 MiB`、TensorRT 加速引擎为 `3.39–3.74 MiB`），较外部参考基线的活跃权重或压缩参考库低 `1–2` 个数量级，并规避了固定网格 `Bartlett MFP`（`Q3` 展开查找表 `2.16 GiB`、`MAXN_SUPER` 初始化峰值 `8.86 GiB`）的大内存展开开销。 |
| **C-E02** | **PARTIAL** | `48/48` 完整 2,100 窗零超时（最慢窗 `238.76 ms`；`Q3 12.5%` `trt_accel` `14.58/15.21 ms`、`cpu1` `40.10/47.65 ms`）；`47/48` 通过三轮 `CV < 10%`；`32/48` 实测 1 Hz 功耗回放零超时；`ACA-Net (21-el)` 全线超时 | 严禁混淆零超时（48/48）、CV 合格（47/48，漏 `15W cpu4 cpk_Q3_sparse 17.27%`）与实测 1 Hz（32/48）；严禁宣称硬实时 WCET 保证或零声学滞后（Q3 具 `9 s` 窗与 `4.5 s` 中心滞后） | 在 Jetson Orin NX 16GB Super 的 15 W 与 10 W 双档软件在环回放（`B=1`、1 Hz 步进）中，`CPK-Net` 四组配置在全部 6 种后端上均实现 `2,100` 窗零超时（`Q3 12.5%` 下 `trt_accel` 均值 `14.58 / 15.21 ms`、最慢窗 `15.67 ms`；纯单线程 `cpu1` 均值 `40.10 / 47.65 ms`、最慢窗 `50.15 ms`），除 `15 W cpu4` 下的 `cpk_Q3_sparse` 未通过三轮 `CV < 10%` 门禁（`17.27%`）外其余 `47/48` 组合均满足重复性要求，而 `ACA-Net (21-el)` 因 21 阵元音频前端耗时超过 `1 s` 在全部实测后端均未能达到 1 Hz 吞吐。 |
| **C-E03** | **PARTIAL** | PyTorch GPU（`63.1–82.7 ms`）转 TensorRT 10.3.0（`7.65–15.21 ms`）提速 `4.57×–9.38×`；纯 CPU 下 `cpu1` 全面优于且稳于 `cpu4`（44/44 `cpu1` `CV <= 2.62%`）；在稳定后端（`cpu1`/`trt_accel`/`gpu_fp32`）3D `(MAE, Latency, Footprint)` 前沿中位于低体积高精度拐点 | 严禁以 `15W cpu4` 图 1(a) 作为稳定 CPU 前沿（2/2 2D 点均 CV FAIL）；严禁宣称「必须单线程」「必须 TensorRT 图融合」「100% 归因 `libgomp/schedutil`」或 3D 唯一占优；须注 TRT 引擎构于 `MAXN_SUPER` | 在本平台实测（PyTorch 2.5 与 `MAXN_SUPER` 构建的 TensorRT 10.3.0）中，将 `CPK-Net` 从 PyTorch Eager GPU（`63.1–82.7 ms`）导出至 TensorRT 加速引擎（`7.65–15.21 ms`）可获得 `4.57×–9.38×` 的端到端加速，而在纯 CPU 部署时单线程 `cpu1` 较默认 4 线程 `cpu4` 显著降低了 `CPK-Net Q3` 的时延与轮间波动（三轮 `CV <= 0.79%`）；尽管 `CPK-Net` 的绝对推理耗时高于若干实值或核检索基线，但结合 `Q3 12.5%` 历史测距精度、稳定端到端时延（`cpu1` / `trt_accel`）与亚兆字节活跃张量载荷，它位于精度–时延–体积三维非支配前沿的低体积高精度拐点。 |
| **C-E04** | **PARTIAL** | 15 W→10 W 时全部 `46/46` 组合满载单窗**增量**能耗下降（`-4.8% ~ -39.7%`，`CPK-Net Q3 12.5% trt_accel` `16.11 -> 12.43 mJ/窗`）；1 Hz 整板 `VDD_IN` 位于 `4.92 W` 空闲底噪附近；`GRNN Q3`（0% 权重变化）提供清晰的原型检索缩放因果（提速 `6.2×–6.6×`、增量能耗降 `5.0×–6.4×`）；`CPK-Net` 稀疏化缩减活跃张量 `24.5%–26.3%` | **严禁宣称 `CPK-Net` 证明了原型数→检索耗时因果**（未单测检索、全部 208 权重重训、`rho_sup 1->0`、TRT 层图改变、11/24 CPK 对在 12.5% 变慢）；严禁宣称「10 W 全线更省能」（总能耗 `35/46` 反升）或已证实 `ΔP ∝ C V² f` 降压 | 从 15 W 切换至 10 W 后，全部 `46/46` 实测组合的满载单窗增量能耗均有所下降（`-4.8%` 至 `-39.7%`，`CPK-Net Q3 12.5% trt_accel` 从 `16.11` 降至 `12.43 mJ/窗`，1 Hz 回放整板 `VDD_IN` 位于 `4.92 W` 空闲底噪附近，而含空闲底座的单窗总能耗在多数变慢组合上反而上升）；将标注密度从 `100%` 降至 `12.5%` 使 `CPK-Net` 的活跃张量体积缩减 `24.5%–26.3%` 而对端到端时延影响微弱且方向不一（与 `GRNN` `Q3` GPU 提速 `6.2×–6.6×`、单窗增量能耗降 `5.0×–6.4×` 的显式检索缩放形成对照）。 |
| **C-E05** | **PARTIAL** | 全 5 类流式前端全 700 窗与 12 份真实 H5 一致；30 资产板端 IEEE FP32 与 `haiqin` 严格 IEEE FP32 偏差 `<= 2.21 mm`（6 离散模型 `0.00 mm`、分数差 `3.87×10⁻⁷–5.72×10⁻⁶`）；24 份 TRT 加速引擎聚合 `\|ΔMAE\| <= 0.50 m`（`CPK-Net` `0.037–0.330 m`） | 严禁称 `104` 项直过历史 CSV（实为 `80`）；严禁称「纯 FP16」（`0/24`）或「固定 9 层 FP32」（仅 2 块 Cask Conv+ReLU）；严禁隐去 4 资产原方案失败与 `(cuDNN TF32 × 历史 batch_size)` 耦合及 `20/24` 加速单窗偏差 `> 0.50 m` | 全部 5 类流式声学前端在 S5 700 留出窗上与离线 HDF5 特征一致，全部 30 份冻结资产的板端 IEEE FP32 推理（禁用 TF32）与服务端严格 IEEE FP32 参考的逐窗偏差不超过 `2.21 mm`（其中 4 份历史 `nativeq-target` 产物因历史运行期默认开启 `cuDNN TF32` 与特定评测批量耦合而偏离严苛历史 CSV 阈值 `0.57–2.35 m`，经双参考复现溯源）；在 TensorRT `--fp16` 自动混合精度加速下，全部 24 份神经权重相对板端 GPU FP32 的聚合 `\|ΔMAE\|` 均满足 `<= 0.50 m`（`CPK-Net` 为 `0.037–0.330 m`，单窗最大偏差 `0.58–2.04 m`；`mtcl_ft_Q1_full` 初始探针为 `0.797 m`，经对 `/head_s/` 请求 FP32 保护约束回退后降至 `0.363 m`）。 |

### 1.4 是否需要再次手动设档或补测？
**视您的签收目标分两条路线——现有底层性能数据（666 时延 + 276 功耗 + 116 保真）已完整、无篡改、且 15 W R3 3 项补测合法有效，大部分问题无需动硬件即可通过「改文字 + 既有数据重算重绘 + 作者书面裁决」彻底解决：**
- **路线 A（不重跑板端、无需手动切档，最小成本闭环发表）**：**不需要任何手动设档或补测。** 只需：(1) 您书面确认接受 4 资产双参考例外与保留 12 组 `cpu4` 失败记录（论文 Table 4 改以 `cpu1` 与 `trt_accel` 为主，剔除被污染的 `peak_rss_mib` 列，并如实注明 `MAXN_SUPER` 构引擎与 Bartlett 启动口径）；(2) 修复汇总器/绘图器/单测代码 Bug，基于现有 6,200 份原始文件在 `haiqin` 重新汇总并重绘全部 3 张 PNG；(3) 全面勘正报告正文、两张损坏表格与 3 份索引文档后重新过收口门禁。
- **路线 B（若要求严格补齐以下任一硬件指标，才需另行授权补测/手动设档）**：
  1. **洁净部署峰值 RAM（论文 Table 4 若强制保留 `峰值 RAM` 列）**：需在 Jetson 上单模型独立新进程（仅加载剥离权重、禁用父进程 RSS 继承）轻量化补测 30 资产 RAM（无需切换功耗档位或仅在 15 W 下测，约数分钟）。
  2. **冲击整包 `summary.json == PASS`（解决 `12/222 cpu4 CV`）**：若不愿以豁免/改用 `cpu1` 结案，则须先修订 `jetson_runner.py`（如 `cpu4` 显式设 `num_interop_threads=1` / `OMP_WAIT_POLICY=PASSIVE` 并采同期温频），再分别手动设档 15 W 与 10 W 重测 `cpu4` 时延。
  3. **消除 `MAXN_SUPER` 8-SM→4-SM TRT 构建拓扑混杂**：仅在审稿人/作者强要求 4-SM/612 MHz 原生调优引擎时，才需手动设档 15 W/10 W 重建引擎并重测 `trt_accel` 与 Bartlett 启动耗时。

---

## 2. 按修复类型分类的完整缺陷统计（覆盖全部 30 项主发现 / 114 项检查）

完整明细见根目录 [`findings.csv`](../../../../output/data/topic11-acceptance-20261215T024812Z/findings.csv)（30 项去重主发现，无损映射全部 70 项分组发现，严格按 `1_阻断验收` → `2_影响结论` → `3_文字图件` 排序）与 [`checks.csv`](../../../../output/data/topic11-acceptance-20261215T024812Z/checks.csv)（114 项检查：A 15 + B 18 + C 13 + D 14 + E 9 + F 19 + G 18 + 主控 8）。

| 严重度层级 | 发现总数 | 只需改文字 | 既有数据可重算 | 需额外证据（含作者签批） | 确需另行授权补测（可选路线 B） |
| --- | :---: | :---: | :---: | :---: | :---: |
| **1_阻断验收** | **12** | 1 (`M-BLK-07`) | 6 (`M-BLK-03/05/06/08/09/10`) | 3 (`M-BLK-02/04/12`) | 2 (`M-BLK-01/11`) |
| **2_影响结论** | **13** | 4 (`M-IMP-02/03/06/07/10` 中 5 项含 10) → 见下精确列举 | 5 (`M-IMP-01/04/08/11/12` + `13` 盲区) | 2 (`M-IMP-05/09`) | 0 |
| **3_文字图件** | **5** | 4 (`M-TXT-01/03/04/05`) | 1 (`M-TXT-02`) | 0 | 0 |
| **合计** | **30** | **10** | **13** | **5** | **2** |

> 精确按 `findings.csv` `fix_category` 字段核计：`只需改文字` = `10`（`M-BLK-07`, `M-IMP-02/03/06/07/10`, `M-TXT-01/03/04/05`）；`既有数据可重算` = `13`（`M-BLK-03/05/06/08/09/10`, `M-IMP-01/04/08/11/12/13`, `M-TXT-02`）；`需额外证据` = `5`（`M-BLK-02/04/12`, `M-IMP-05/09`）；`确需另行授权补测` = `2`（`M-BLK-01/11`），总计 `30` 项。

### 严格区分「工具可能漏检（盲区）」与「正式数据/交付确有实错」
- **已证实的正式批次/交付/代码实错（`29` 项主发现，含 G 组 `G-REAL-01..11`）**：`12/222 cpu4 CV` 失败、原方案 `12/116` 保真失败、`--resume` 原地重盖 100/116 正式记录与 20/24 缺失 `gate_basis` 探针、`15W FAIL` 切 10 W 与 `events.jsonl:L17` 假 `exit_code=0`、`104 vs 80+12+24` 计数器 Bug、`0/24` 纯 FP16 违反 B.3 L413、`mtcl_ft_Q1_full` Myelin `Half` 权重、两张 GFM 损坏表、3 张 PNG 全部实错（图 3a 丢 `PyTorch GPU FP32` 与 3 处图注幻觉、图 2d `17/30` 柱反色 + `4.92 (+-0.00)`、图 1a 100% CV-FAIL 前沿无标记）、`0/30` 可用 `peak_rss_mib`、`11/92` 能耗 CV `>=10%`、`35/46` 总能耗反升、未披露 MoR vs 合并 P99、`pack_haiqin_bundle.py` 违背 §2.3 混用 TF32 接口、`streaming_frontends.py:L451` ULP 符号位 Bug、`summary.py:L964-970` `--noTF32` 100% 死代码、`test_topic11_edge_benchmark.py:L750/L849/L1117` 负控错键与漏 `api`、Q3 回绕 `prefill` ~2% 能耗偏置、20+ 处正文/表格/索引数值与强措辞错误。
- **审计工具语义盲区（`M-IMP-13` / G 组 `G-BLIND-01..04`，68 项测试中 31 项重签后静默 `PASS`，而真实正式数据本身洁净）**：原审计器在重签清单后无法拦截 45 s 内部遥测黑洞、1 s 稳态窗口劫持、200 s 冷却/空 `tegrastats`、0.2 s 或未来基线、0.022 Hz 假 1 Hz 回放、倒序窗与篡改 `pred_range_km`、离散 CSV 与 `argmax(scores.npy)` 冲突、空或跨配置共享 `engine_sha256`、删除 `results_manifest.json`、隐藏 `.attempt_2` 目录、内联伪造 `gates.json` 以及 IEEE-754 float64 精确 `CV=10%` 下舍入通过。经 A/B/C/D/G 零导入独立全量复算认证：**正式批次 `raw_final/` 在上述全部篡改/黑洞/窗序/引擎唯一性维度上零发生（真实底层数据洁净）**。

---

## 3. 未直接复算/无法实测项与证据边界明示

严格遵守验收纪律，以下项目因原始实验未采集或本轮禁止重跑硬件而**无法直接复算**，绝不用计划值或旧汇总冒充：
1. **无板端重跑、重推理、重编译引擎或重测功耗**：全部板端数值均由已落盘原始文件（`raw_final/`、Jetson 现存只读 `.engine`/`.onnx`、`journalctl`）独立重算核验；`15 W / 10 W` 下 Bartlett 实际启动耗时与 4-SM 调优 TRT 时延**未实测（`UNVERIFIED`）**。
2. **时延阶段无同期温度/CPU 频率/进程采样**：`jetson_runner.py:L3024-3046` 未记录时延同期遥测，因此 `cpu4` 12 组 `CV >= 10%` 的底层线程/调度单一根因**无法定论（`UNVERIFIED`）**，仅凭同期 `Stage A` 稳定反证全核热降频，凭非同期功耗阶段 100% 锁满上限频率反证 `schedutil` 降频说。
3. **无片上核心电压与 `EMC_FREQ` 实测**：INA3221 仅测 `~19.83 V` 整板输入母线，非特权 `tegrastats` 含 `0` 条 `EMC_FREQ` 记录，故 `ΔP ∝ C V² f` 降压归因与实采 EMC 频率**未实测（`UNVERIFIED`）**。
4. **D/W 未归档 `update-manager` 原始 `ps`/`journalctl` 快照**：仅靠本轮只读读取 Jetson 仍存的易失系统日志佐证 `22:13:02Z` `pkexec`/`update-notifier`，且遥测异常实始于 `22:12:27Z`；存档级进程归因置信度定为 `MEDIUM`。
5. **板端前端特征张量未全量落盘**：Jetson `frontend_checks.json` 仅存 50 连续窗 + 跳窗 57 的汇总统计（且每类仅 1 份代表 H5），未落盘 700 窗板端逐元素张量；B 组已在 `haiqin` 独立完整复算全 5 类前端 × 全 12 份唯一真实 H5 × 全 700 窗（0 ULP）补齐验证。
6. **无磁盘签署的双参考 / Option A 授权文件**：仅存 `W/events.jsonl` 单方日志叙述与物理 `nvpmodel` 切档时间线佐证。

---

## 4. 完整交付物索引与可追溯路径

- **主验收报告**：[`acceptance.md`](A-03-acceptance-r1.md)
- **统一全量检查表（114 项）**：[`checks.csv`](../../../../output/data/topic11-acceptance-20261215T024812Z/checks.csv)
- **主缺陷清单（30 项去重主发现，按阻断/结论/图文排序）**：[`findings.csv`](../../../../output/data/topic11-acceptance-20261215T024812Z/findings.csv)
- **跨组证据交换、争议裁决与主控复核台账**：[`cross_review.md`](../../../../output/data/topic11-acceptance-20261215T024812Z/cross_review.md)
- **独立复算汇总包**：[`recomputed/`](../../../../output/data/topic11-acceptance-20261215T024812Z/recomputed/)
  - 脚本文档与哈希/命令总清单（含零凭证泄漏扫描）：[`recomputed/manifest_and_commands.json`](../../../../output/data/topic11-acceptance-20261215T024812Z/recomputed/manifest_and_commands.json)
  - 异常定位实例总表（每项异常精确到文件+行号/窗号）：[`recomputed/anomaly_concrete_instances.csv`](../../../../output/data/topic11-acceptance-20261215T024812Z/recomputed/anomaly_concrete_instances.csv)
  - 主控 `haiqin` 独立复现脚本与结果：[`recomputed/scripts/coordinator_independent_repro.py`](../../../../output/data/topic11-acceptance-20261215T024812Z/recomputed/scripts/coordinator_independent_repro.py)、[`recomputed/coordinator_repro_haiqin.json`](../../../../output/data/topic11-acceptance-20261215T024812Z/recomputed/coordinator_repro_haiqin.json)
  - 各维度核心复算 CSV/JSON：覆盖差集 `coverage_expected_vs_actual_diffs.json`、保真 140 路径 `fidelity_140_paths.csv`、49 引擎 `trt_engines_49.csv`、320 格双参考消融 `dual_ref_factorial_ablation_320.csv`、时延 666/222 合并与 MoR 表 `latency_aggregated_222_pooled_and_mor.csv`、12 组 CV 失败 `latency_cv_failures_12.csv`、功耗 279/92/46/敏感性/11 组能耗 CV 表、30 资产资源与 60 组 C-E04 表、1,104 格报告对账与三图前沿表、68 项故障注入矩阵 `fault_injection_matrix_68.csv`。
- **七个独立小组完整报告与原始脚本**：[`a-lineage/report.md`](../../../../output/data/topic11-acceptance-20261215T024812Z/a-lineage/report.md)、[`b-fidelity/report.md`](../../../../output/data/topic11-acceptance-20261215T024812Z/b-fidelity/report.md)、[`c-latency/report.md`](../../../../output/data/topic11-acceptance-20261215T024812Z/c-latency/report.md)、[`d-power/report.md`](../../../../output/data/topic11-acceptance-20261215T024812Z/d-power/report.md)、[`e-resources/report.md`](../../../../output/data/topic11-acceptance-20261215T024812Z/e-resources/report.md)、[`f-report/report.md`](../../../../output/data/topic11-acceptance-20261215T024812Z/f-report/report.md)、[`g-adversarial/report.md`](../../../../output/data/topic11-acceptance-20261215T024812Z/g-adversarial/report.md)。
- **开工前后冻结基线与零改动复核证据**：[`coordinator/frozen_input_baseline.txt`](../../../../output/data/topic11-acceptance-20261215T024812Z/coordinator/frozen_input_baseline.txt)、[`coordinator/final_integrity_verification.txt`](../../../../output/data/topic11-acceptance-20261215T024812Z/coordinator/final_integrity_verification.txt)。
