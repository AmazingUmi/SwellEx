# 专题 11 阶段报告

[专题导航](../README.md) · [任务总表](../tasks/README.md#stages) · [验收索引](../acceptance/README.md) · [历史全文](../archive/records/README.md) · [来源与摘要](../reports/sources.csv)

按任务号查实施过程、实际交付和发现。首轮完整专题报告见[正式报告](../../../doc/report/11-jetson-edge-deployment-report.md)。旧 P2 试次见 [C-08 复测](C-08.md)，[C-09](C-09.md) 只有候选计划和离线记录。

工程维护另见 [2026-12-16 整改复核](governance/2026-12-16.md)，不计入实验批次。

## A　第一轮部署与测量

| 阶段报告 | 实施范围 | 同号材料 |
| --- | --- | --- |
| [A-01 第一轮资产与部署准备](A-01.md) | 30 份资产与三端环境 | [任务书](../tasks/A-01.md) · [验收](../acceptance/A-01.md) |
| [A-02 第一轮双档测量与报告](A-02.md) | 双档 945 次尝试与 942 条有效记录 | [任务书](../tasks/A-02.md) · [验收](../acceptance/A-02.md) |
| [A-03 第一轮独立验收](A-03.md) | 覆盖、计量与论文使用限制 | [任务书](../tasks/A-03.md) · [验收](../acceptance/A-03.md) |

## B　第二轮诊断与整改

| 阶段报告 | 实施范围 | 同号材料 |
| --- | --- | --- |
| [B-01 整改范围与计划审阅](B-01.md) | 整改初稿的审阅意见 | [任务书](../tasks/B-01.md) · [验收](../acceptance/B-01.md) |
| [B-02 第二轮阶段 1 历史证据对账](B-02.md) | 原件、失效记录与复用范围 | [任务书](../tasks/B-02.md) · [验收](../acceptance/B-02.md) |
| [B-03 第二轮阶段 2 软件整改与复验](B-03.md) | 软件复验和故障拒绝 | [任务书](../tasks/B-03.md) · [验收](../acceptance/B-03.md) |

## C　15 W 试跑与工程交接

| 阶段报告 | 实施范围 | 同号材料 |
| --- | --- | --- |
| [C-01 P0 功能试跑与独立复验](C-01.md) | 三次试跑与仪器可见性 | [任务书](../tasks/C-01.md) · [验收](../acceptance/C-01.md) |
| [C-02 P0 工程收尾与 P1 离线准备](C-02.md) | 试跑修订及离线回归 | [任务书](../tasks/C-02.md) · [验收](../acceptance/C-02.md) |
| [C-03 P1 连续试跑首试](C-03.md) | 第 13 项中止与证据缺口 | [任务书](../tasks/C-03.md) · [验收](../acceptance/C-03.md) |
| [C-04 交换空间标定与 P1 整批重试](C-04.md) | 交换空间专项和 16 项重试 | [任务书](../tasks/C-04.md) · [验收](../acceptance/C-04.md) |
| [C-05 Bartlett 退出恢复专项](C-05.md) | 系统可用内存与进程 RSS | [任务书](../tasks/C-05.md) · [验收](../acceptance/C-05.md) |
| [C-06 P2 连续初测](C-06.md) | 试次 5107 的 36 项记录 | [任务书](../tasks/C-06.md) · [验收](../acceptance/C-06.md) |
| [C-07 P2 离线整改与复测预算](C-07.md) | v2.2 至 v2.4 的判据与预算 | [任务书](../tasks/C-07.md) · [验收](../acceptance/C-07.md) |
| [C-08 P2 v2.4 整表复测与独立核对](C-08.md) | 试次 6676 的 41 项复测 | [任务书](../tasks/C-08.md) · [验收](../acceptance/C-08.md) |
| [C-09 P3 v2.5 候选计划与离线检查](C-09.md) | 旧版离线结果与现存候选差异 | [任务书](../tasks/C-09.md) · [验收](../acceptance/C-09.md) |
| [C-10 整理 Jetson 工程包与历史文档](C-10.md) | 脚本归位、路径表与快照 | [任务书](../tasks/C-10.md) · [验收](../acceptance/C-10.md) |
| [C-11 拆分任务书与统一交接](C-11.md) | 阶段编号与任务交接 | [任务书](../tasks/C-11.md) · [验收](../acceptance/C-11.md) |

<a id="phase-d"></a>

## D　范围与证据登记

| 阶段报告 | 实施范围 | 同号材料 |
| --- | --- | --- |
| [D-01 方案 B 研究范围登记](v01/D-01.md) | 五项研究问题、13 份候选资产的去向与拟测四条路径 | [任务书](../tasks/D-01.md) · [v01 签收单](../../../output/data/topic11-plan-b/v01/D-01/receipt.json) |
| [D-02 批次与证据来源盘点](v01/D-02.md) | R1 封存与有效键、两份 Q3 CPK 来源、P2 试跑及候选参数依据 | [任务书](../tasks/D-02.md) · [v01 签收单](../../../output/data/topic11-plan-b/v01/D-02/receipt.json) |

<a id="phase-e"></a>

## E　历史结果复核

本批 E-01 至 E-05 与 F-01 由 Grok CLI 分会话独立签收，交付均为 `PASS`。科学判定单列，R1 整包仍为 `FAIL`。每次复核的返回结果、退出状态及签收前后摘要见对应签收单同目录的 `reviews/`。

| 阶段报告 | 实施范围与科学判定 | 同号材料 |
| --- | --- | --- |
| [E-01 预测保真与前端](v01/E-01.md) | `FAIL`　历史 FP32 80/92。加速、探针及 IEEE 补充参照分列 | [任务书](../tasks/E-01.md) · [v01 签收单](../../../output/data/topic11-plan-b/v01/E-01/receipt.json) |
| [E-02 时限、重复性与唤醒](v01/E-02.md) | `PARTIAL`　CPK 48 组零超时，47 组 CV 达标，32 组有按秒实测 | [任务书](../tasks/E-02.md) · [v01 签收单](../../../output/data/topic11-plan-b/v01/E-02/receipt.json) |
| [E-03 静态体积与旧内存](v01/E-03.md) | `PARTIAL`　四个 CPK 配置的推理张量小于 1 MiB，30 份旧 RSS 仅供追溯 | [任务书](../tasks/E-03.md) · [v01 签收单](../../../output/data/topic11-plan-b/v01/E-03/receipt.json) |
| [E-04 功率与能耗](v01/E-04.md) | `PARTIAL`　92 组满载功率 CV 达标，1 Hz 增量不排名 | [任务书](../tasks/E-04.md) · [v01 签收单](../../../output/data/topic11-plan-b/v01/E-04/receipt.json) |
| [E-05 Q3 精度与同档比较](v02/E-05.md) | `PARTIAL`　11 项精度来源，六种全量代理排除在稀疏实测前沿之外 | [任务书](../tasks/E-05.md) · [v02 签收单](../../../output/data/topic11-plan-b/v02/E-05/receipt.json) |

[E-05 原报告](v01/E-05.md)及[原签收单](../../../output/data/topic11-plan-b/v01/E-05/receipt.json)保留首轮记录。v02 只更正比较表第 21 行及报告中的 Niu-FNN 跳档归属。Q1 全量第 467 窗一次，Q3 全量零次，LD 的 Q3 第 43 窗反例保留。

E-03 复核提到的计数器注释见 `git show topic11-round1-measured:scripts/remote_workflow/edge_benchmark/export_wrappers.py` 第 1054–1067 行。原循环按 `state_dict` 归类，实际计入计数器。

<a id="phase-f"></a>

## F　部署工程与离线验收

F-01 至 F-06 均已由 Grok CLI 分会话独立签收 `PASS`。F-06 在 `3d6561e` 基础上验收的 2,016 件文件已按原字节提交为 `b6cf665`。后续进度与导航更新单独提交，原始[清单](../../../output/data/topic11-plan-b/v01/F-06/source.json)和签收摘要保持不变。

首轮资产检查因缺少两份 Q3 引擎[退出 1](../../../output/data/topic11-plan-b/v01/F-06/20261217T040515Z-assets/exit.json)。按补充授权从 Jetson [只读取回原件](../../../output/data/topic11-plan-b/v01/F-06/retrieval/transfer.json)，在 haiqin 同一快照上[补验 16/16 件通过](../../../output/data/topic11-plan-b/v01/F-06/20261217T042018Z-engines/exit.json)。取件只核文件身份，未部署到 Jetson 或运行实机任务。后续设备实态与参数见 [G 阶段](#phase-g)。

| 阶段报告 | 实施范围与科学判定 | 同号材料 |
| --- | --- | --- |
| [F-01 迁移后调用链](v01/F-01.md) | `N/A`　38 项静态核查中 13 项现成、9 项待证、16 项需改。该卡仅作静态核查 | [任务书](../tasks/F-01.md) · [v01 签收单](../../../output/data/topic11-plan-b/v01/F-01/receipt.json) |
| [F-02 测量方法与预算](v01/F-02.md) | `N/A`　预登记 9 项确认、六条保真依赖和 12 次正式启动，分列阶段预算 | [任务书](../tasks/F-02.md) · [v01 签收单](../../../output/data/topic11-plan-b/v01/F-02/receipt.json) |
| [F-03 计划与调度](v01/F-03.md) | `N/A`　单档候选、冻结依据、V3 传输和有序恢复 | [任务书](../tasks/F-03.md) · [v01 签收单](../../../output/data/topic11-plan-b/v01/F-03/receipt.json) |
| [F-04 验证与启动测量](v01/F-04.md) | `N/A`　前端原数组、保真与四路径启动的离线验证 | [任务书](../tasks/F-04.md) · [v01 签收单](../../../output/data/topic11-plan-b/v01/F-04/receipt.json) |
| [F-05 独立复算与收件](v01/F-05.md) | `N/A`　V3–V5、单档启动与逐段收件，含[正反例清单](../../../output/data/topic11-plan-b/v01/F-05/cases.csv) | [任务书](../tasks/F-05.md) · [v01 签收单](../../../output/data/topic11-plan-b/v01/F-05/receipt.json) |
| [F-06 候选快照验收](v01/F-06.md) | `N/A`　[551 项单测与 7 项全链测试](../../../output/data/topic11-plan-b/v01/F-06/test-results.csv)全部通过，九条[离线验收条件](../../../output/data/topic11-plan-b/v01/F-06/readiness.json)均满足 | [任务书](../tasks/F-06.md) · [v01 签收单](../../../output/data/topic11-plan-b/v01/F-06/receipt.json) |

<a id="phase-g"></a>

## G　参数确认与计划冻结

v01 四项均由 Grok CLI 独立签收 `PASS`。签收范围止于准备验证，未签发正式凭据。

| 报告 | 结果与限制 | 同号材料 |
| --- | --- | --- |
| [G-01 必要参数确认](v01/G-01.md) | 九项一次收齐，三端 168 件相符，参数判读见下一卡 | [任务书](../tasks/G-01.md) · [v01 签收单](../../../output/data/topic11-plan-b/v01/G-01/receipt.json) |
| [G-02 确认数据独立判读](v01/G-02.md) | 四路内存参数满足预登记标准。GPU 分配器可见，RSS 不能证明设备物理驻留。功率周期未选 | [任务书](../tasks/G-02.md) · [v01 签收单](../../../output/data/topic11-plan-b/v01/G-02/receipt.json) |
| [G-03 键表与冻结范围](v01/G-03.md) | 12 个启动键、6 条新验依赖，凭据拟有效 24 小时 | [任务书](../tasks/G-03.md) · [v01 签收单](../../../output/data/topic11-plan-b/v01/G-03/receipt.json) |
| [G-04 准备门禁与封存](v01/G-04.md) | quick、smoke 同一快照通过。专题单测各跑 755 项，另 3 项隔离补验通过 | [任务书](../tasks/G-04.md) · [v01 签收单](../../../output/data/topic11-plan-b/v01/G-04/receipt.json) |

[G-03 v02 计划与传输预算](v02/G-03.md)（[签收单](../../../output/data/topic11-plan-b/v02/G-03/receipt.json)）和 [G-04 v02 重新冻结](v02/G-04.md)（[签收单](../../../output/data/topic11-plan-b/v02/G-04/receipt.json)）均已独立签收 PASS。执行分支保留原名，冻结件由新计划 ID 区分。

按[重测指令](../../../output/data/topic11-plan-b/v03/instruction.txt)，[G-03 修订计划](v03/G-03.md)（[签收单](../../../output/data/topic11-plan-b/v03/G-03/receipt.json)）和 [G-04 工程门禁与冻结](v03/G-04.md)（[签收单](../../../output/data/topic11-plan-b/v03/G-04/receipt.json)）已独立通过。仅正式 V5 和正式采集的系统 MemAvailable 降幅改为记录。

<a id="phase-h"></a>

## H　正式验证

[H-01 一次验证](v01/H-01.md) · [任务书](../tasks/H-01.md) · [v01 签收单](../../../output/data/topic11-plan-b/v01/H-01/receipt.json) · [逐步证据](../../../output/data/topic11-plan-b/v01/H-01/evidence.csv)

v01 板端 V1–V3 通过，V3 SSH 回包超过 60 秒分项硬限后停派。整次验证 FAIL，无有效凭据，未进行保真推理或正式采集。

[H-01 v02 完整验证](v02/H-01.md) · [签收单](../../../output/data/topic11-plan-b/v02/H-01/receipt.json) · [逐步证据](../../../output/data/topic11-plan-b/v02/H-01/evidence.csv) · [三端对账](../../../output/data/topic11-plan-b/v02/H-01/reconciliation.csv) · [自动签发凭据](../../../output/data/topic11-jetson-supplement-r2/topic11-plan-b-v01/verification/20261217T084135Z-verify-15W-4a0d6ea3-2893/verification.json)

v02 的 V1–V7 均通过，三个端点各 52 件共享原件一致。主机计时 860.084 秒，另有文件传输 189.696 秒。仅用于验证。

| v02 报告 | 独立复核结果 | 签收与数据 |
|---|---|---|
| [H-02 CPU1](v02/H-02.md) | 两份单线程新验均通过，逐窗最大差低于 0.14 m | [签收单](../../../output/data/topic11-plan-b/v02/H-02/receipt.json) · [复算](../../../output/data/topic11-plan-b/v02/H-02/cpu.csv) |
| [H-03 GPU 与 TensorRT](v02/H-03.md) | 两条 GPU FP32 和两条 TRT 加速路径均通过。TRT 逐窗差只作报告 | [签收单](../../../output/data/topic11-plan-b/v02/H-03/receipt.json) · [复算](../../../output/data/topic11-plan-b/v02/H-03/gpu-trt.csv) · [引擎](../../../output/data/topic11-plan-b/v02/H-03/engines.csv) |
| [H-04 凭据与允许键](v02/H-04.md) | 12 键，6 条依赖，18 个绑定，未启动采集 | [签收单](../../../output/data/topic11-plan-b/v02/H-04/receipt.json) · [核验结果](../../../output/data/topic11-plan-b/v02/H-04/release.json) · [绑定](../../../output/data/topic11-plan-b/v02/H-04/bindings.csv) |

**H-01 v02 签收说明**　首次复核在签收后达到会话轮次上限，CLI 退出 1。[独立只读复核](../../../output/data/topic11-plan-b/v02/H-01/reviews/65fd72e1-7873-42d0-8cb2-2c70f11bcbf5.json)正常结束，核定五条签收依据及 223 条路径摘要完整。原单保留。其 `blocked_scope` 中“6676 个功率区间”应读作“[试次 6676](C-08.md) 的两种功率周期”。满载周期未分辨，1 Hz 回放增量反号且未分辨，两周期均留空，仍排除功耗专项。

v03 新验证号 `20261217T114936Z-verify-15W-2c83ee4d-32bb`，四卡独立签收 PASS。三端各 52 件共享原件一致，计入机时 862.831 秒。

[H-01 完整验证](v03/H-01.md)（[签收单](../../../output/data/topic11-plan-b/v03/H-01/receipt.json)） · [H-02 CPU1](v03/H-02.md)（[签收单](../../../output/data/topic11-plan-b/v03/H-02/receipt.json)） · [H-03 GPU 与 TRT](v03/H-03.md)（[签收单](../../../output/data/topic11-plan-b/v03/H-03/receipt.json)） · [H-04 凭据与绑定](v03/H-04.md)（[签收单](../../../output/data/topic11-plan-b/v03/H-04/receipt.json)）

<a id="phase-i"></a>

## I　正式采集与资源复核

[I-01 v01](v01/I-01.md) 首段在第 11 键因系统可用内存恢复超限终止。原生有效 10/12，审计退出 1，禁止续测。见[尝试表](../../../output/data/topic11-plan-b/v01/I-01/attempts.csv)、[三端对账](../../../output/data/topic11-plan-b/v01/I-01/seg_001-files.csv)与[签收单](../../../output/data/topic11-plan-b/v01/I-01/receipt.json)。[Grok 独立复核](../../../output/data/topic11-plan-b/v01/I-01/reviews/8158c421-70ac-4e17-9bef-5f88c4758183.json)确认验收第 2、3 条未满足，未签收，下游未放行。

新号重测一次完成，三卡独立签收 PASS。

| 本次交付 | 原表 |
|---|---|
| [I-01 采集与封存](v02/I-01.md)（[签收单](../../../output/data/topic11-plan-b/v02/I-01/receipt.json)） | [attempts.csv](../../../output/data/topic11-plan-b/v02/I-01/attempts.csv) · [seg_001-files.csv](../../../output/data/topic11-plan-b/v02/I-01/seg_001-files.csv) |
| [I-02 启动与 RSS](v01/I-02.md)（[签收单](../../../output/data/topic11-plan-b/v01/I-02/receipt.json)） | [startups.csv](../../../output/data/topic11-plan-b/v01/I-02/startups.csv) · [resources.csv](../../../output/data/topic11-plan-b/v01/I-02/resources.csv) |
| [I-03 身份与资源](v01/I-03.md)（[签收单](../../../output/data/topic11-plan-b/v01/I-03/receipt.json)） | [validity.csv](../../../output/data/topic11-plan-b/v01/I-03/validity.csv) · [device.csv](../../../output/data/topic11-plan-b/v01/I-03/device.csv) |

**I-02 计时定位**　签收报告所链第 2596 行是 CUDA 分支入口。正式首输出计到 [runner.py 的 first_window_end](../../../scripts/remote_workflow/jetson_pack/benchmark/runner.py#L2613)，起点为[父进程发起](../../../scripts/remote_workflow/jetson_pack/benchmark/pilot_executors.py#L3890)。已核对原始时钟，数值不变。系统可用内存按启动前减退出后列示，正值表示下降。I-01 验交付，I-02 验计时和 RSS 重建，I-03 验身份与资源有效性。三张签收单的科学判定字段依次为 `UNVERIFIED`、`N/A`、`PASS`。

<a id="phase-j"></a>

## J　审阅表图、补充报告与收口

J-01 至 J-04 的 v01 均已独立签收 PASS。四项最终裁决只查 J-05 原单。表图与签收单须在保留原始 `output/` 的工作区查看。

| 阶段说明 | 交付 | 独立签收 |
|---|---|---|
| [J-01 主张与底表](v01/J-01.md) | [主张清单](../../../output/data/topic11-plan-b/v01/J-01/claims.csv) | [原单](../../../output/data/topic11-plan-b/v01/J-01/receipt.json) |
| [J-02 审阅导出](v01/J-02.md) | [主表](../../../output/data/topic11-plan-b/v01/J-02/table.md) · [图一](../../../output/figure/topic11-plan-b/v01/J-02/tradeoff.png) · [图二](../../../output/figure/topic11-plan-b/v01/J-02/replay.png) | [原单](../../../output/data/topic11-plan-b/v01/J-02/receipt.json) |
| [J-03 独立核图](v01/J-03.md) | [721 项核对](../../../output/data/topic11-plan-b/v01/J-03/visual-checks.csv) | [原单](../../../output/data/topic11-plan-b/v01/J-03/receipt.json) |
| [J-04 报告范围](v01/J-04.md) | [补充报告](../../../doc/report/11-jetson-plan-b-report.md) · [段落映射](../../../output/data/topic11-plan-b/v01/J-04/report-map.csv) | [原单](../../../output/data/topic11-plan-b/v01/J-04/receipt.json) |
| [J-05 工程收口](v01/J-05.md) | [运行引用](../../../output/data/topic11-plan-b/v01/J-05/run-ledger.json) · [论文资格](../../../output/data/topic11-plan-b/v01/J-05/paper-eligibility.csv) | [四项裁决](../../../output/data/topic11-plan-b/v01/J-05/receipt.json) |

D–J 按 `reports/<revision>/<卡号>.md` 归档，[签收单](../tasks/receipt.md)为唯一结论。进度见[总任务书](../tasks/README.md)。
