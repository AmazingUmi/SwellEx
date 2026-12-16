# 专题 11　15 W P0 工程收尾

> **历史记录** · [C-02 任务书](../../tasks/C-02.md) · [阶段索引](../../reports/README.md) · [当时的原件](../../../../output/data/topic11-jetson-supplement-r2/20261215T074500Z-topic11-r2/stage3-p0-closeout/final-report.md) · [来源与摘要](../../reports/sources.csv)
> 本文保留当时的判定和建议。文中相对路径以原件为准，后续进度见[专题导航](../../README.md)。
> 指向当前代码或任务书的链接仅供定位。历史行号、版本与摘要以当时快照为准。

**接收第三次 P0 的七项实测。建议作者单独批准下一次 15 W 连续前缀与 P1 九项。** 本轮未连接 Jetson、未重跑实机、未操作功耗或环境、未生成确认文件。尚未进入 P1。机器上没有新增试验授权、正式凭据或自动后续任务。

## 一　证据裁决

| 目标 | 结论和边界 | 可复核材料 |
|---|---|---|
| G1 | 复核 8a64、5f52、c15f，结果依次为 FAIL、FAIL、PILOT。首轮探针回包缺失不能补造。三次计费 451.818847165996 s，15 W 余 6,748.181152834004 s | [基线](../../../../output/data/topic11-jetson-supplement-r2/20261215T074500Z-topic11-r2/stage3-p0-closeout/baseline_manifest.json) · [三次独立复验](../../../../output/data/topic11-jetson-supplement-r2/20261215T074500Z-topic11-r2/stage3-p0-closeout/acceptance/p0_evidence.json) |
| G2 | 5f52 有 13/17 窗超出 2,100 ns，最大 4,000 ns，回放仍拒收。c15f 只修过功能采集。此次统一底层真实时钟，原生 CPU/GPU、适配器和隔离正式调用链通过 | [95 条边界记录](../../../../output/data/topic11-jetson-supplement-r2/20261215T074500Z-topic11-r2/stage3-p0-closeout/timing_boundary_matrix.csv) · [Linux 复验](../../../../output/data/topic11-jetson-supplement-r2/20261215T074500Z-topic11-r2/stage3-p0-closeout/tests/seal/timing/timing_report.json) |
| G3 | 只接收完整读取。启动 RSS 是下界。CUDA 计数不能代替 RSS。复核 144 条原始或降采样脉冲记录和 6 组空壳，无独立复验数值冲突 | [判据、相位及成本](../../../../output/data/topic11-jetson-supplement-r2/20261215T074500Z-topic11-r2/stage3-p0-closeout/memory_sampling_review.md) · [修订图](../../../../output/data/topic11-jetson-supplement-r2/20261215T074500Z-topic11-r2/stage3-p0-closeout/diagnosis/shells.png) |
| G4 | 修复 15 W 特判。两档统一检查模板、在线核、CPU/GPU/EMC、SM、风扇与 governor、INA 元数据以及 tegrastats 全链路，测试采用夹具 | [双档测试](../../../../output/data/topic11-jetson-supplement-r2/20261215T074500Z-topic11-r2/stage3-p0-closeout/tests/remote/dev5_hw.log) · [独立审查](../../../../output/data/topic11-jetson-supplement-r2/20261215T074500Z-topic11-r2/stage3-p0-closeout/acceptance/redcheck.md) |
| G5 | 实件重算依赖闭包、部署层摘要与资产。回包逐件关联状态、退出、任务、标记和实际文件，拒绝虚钟、重签篡改、克隆及跨任务复用，实测失败继续计费 | [112 个验收场景](../../../../output/data/topic11-jetson-supplement-r2/20261215T074500Z-topic11-r2/stage3-p0-closeout/tests/seal/h_mutations.json) · [问题表](../../../../output/data/topic11-jetson-supplement-r2/20261215T074500Z-topic11-r2/stage3-p0-closeout/issue_ledger.csv) |
| G6 | 独立审出 4 项最高级、5 项次级工程缺陷及 1 项采样建议，等级指缺陷优先级。工程修复已做，参数扩展留作者决定 | [逐项审查](../../../../output/data/topic11-jetson-supplement-r2/20261215T074500Z-topic11-r2/stage3-p0-closeout/p1_readiness_review.md) · [变更说明](../../../../output/data/topic11-jetson-supplement-r2/20261215T074500Z-topic11-r2/stage3-p0-closeout/implementation/change_summary.md) |
| G7 | 专题 570、三层隔离 5、浸泡 5、正式逻辑隔离 6 均通过，均零跳过。83 项全链及 8 项扰动与依赖通过。独立复验为历史 18、九项 34、实钟 16 个拒收反例 | [回归表](../../../../output/data/topic11-jetson-supplement-r2/20261215T074500Z-topic11-r2/stage3-p0-closeout/regression_report.json) · [失败和复跑](../../../../output/data/topic11-jetson-supplement-r2/20261215T074500Z-topic11-r2/stage3-p0-closeout/goal/attempts.md) · [复现命令](../../../../output/data/topic11-jetson-supplement-r2/20261215T074500Z-topic11-r2/stage3-p0-closeout/goal/commands.md) |
| G8 | 保留封存报告，另发勘误、修订图及计划交接。17 窗 13 个不同输入，同机 502,656 个元素最大 0 ULP，原始 HDF5 最大绝对差 9.305640608772937e-17，与 R1 三轮最大差约 4.73141304e-7 m | [修订版](C-01-report-p0-revised.md) · [复算输出](../../../../output/data/topic11-jetson-supplement-r2/20261215T074500Z-topic11-r2/stage3-p0-closeout/diagnosis/recalculated.json) · [计划书](../../tasks/remediation.md#handoff) |
| G9 | 独立复核完成，保留全部既有失败及测试记录，本地创建单个提交 | [独立验收](C-02-acceptance-p0-closeout.md) · [清理与版本对账](../../../../output/data/topic11-jetson-supplement-r2/20261215T074500Z-topic11-r2/stage3-p0-closeout/closing_integrity_check.json) |

## 二　关键工程判断

真实计时仅在系统两种单调时钟兼容时共享读数，每个端点各取一次。对齐与整窗的零差证明结构一致性。仍核原始端点、阶段和、非负 gap 与同步，未截断慢窗。Linux 压力 10,000 窗通过。独立程序还发现 A/A 第二遍变快时绝对差出现负数，已区分有符号差与绝对幅度，并为 AB/BA 添加反向及抵消反例。正式逻辑均在测试入口执行。

CPU 128 MiB 在 10 和 20 ms 各检出 9/9。20 ms 最短脉冲各只一个完整读数，50 ms 漏掉最短 3/3。GPU 256 MiB 由 CUDA 计数器检出 9/9，外部 10 ms 最短各两个完整读数，RSS 幅度检出 0/9。建议长稳态沿用 20 ms，短峰优先另测 10 ms。GPU 和 TRT 另批对照预计多 89 s，未纳入本次计划。

P1 九项离线复算包括四项 A/A、三项内存和两项检索。[六项真实时钟与真实权重](../../../../output/data/topic11-jetson-supplement-r2/20261215T074500Z-topic11-r2/stage3-p0-closeout/tests/seal/native_independent.json)用 haiqin 的 CPU 和 GPU，另三项 TRT 是[离线适配器](../../../../output/data/topic11-jetson-supplement-r2/20261215T074500Z-topic11-r2/stage3-p0-closeout/tests/isolated/p1_independent.json)。CPU 两组 A/A 均值变化约 +3.63% 和 −3.85%，P99 约 +4.79% 和 −10.59%，均覆盖 2% 噪声门槛。CPU4 / GPU static 内存的活动段各有 18 / 25 个完整读数，随后观察段为 482 / 475。不得把整段当作满载。此处没有 Jetson 性能结论。

共享系统可用内存曾使 Bartlett 恢复门禁暂停，原 32 MiB 未改，保留每次失败，隔离复跑通过。不能据此归因特定驱动或证明长期稳定。R1 全部 942 条记录工程异常 0，保留 12 项 CPU4 CV 和 12 项保真失败。历史 68/68、31/31 旧漏检及新增 9/9 关闭，详见[差分结果](../../../../output/data/topic11-jetson-supplement-r2/20261215T074500Z-topic11-r2/stage3-p0-closeout/tests/release/fault/fault_regression_68_summary.json)。R1 按原严格口径仍为 FAIL。

## 三　最终快测与版本

[quick](../../../../output/data/topic11-jetson-supplement-r2/20261215T074500Z-topic11-r2/stage3-p0-closeout/quick_validation.json) 运行号为 `20261215T161506Z-base-full-all-all-2b5fd7a6`，退出 0。发现 1124 项，通过 1116，失败 0、错误 0、跳过 8。workflow.unit_tests 用时 165.277 s。跳过原因为专题 04–06 各缺一份历史 ledger、08 两项缺同一历史汇总、11 三项缺 R1 trt_builds。后者已在带真实原件的专题回归中通过。全部 1833 个文件与 Mac 工作区一致。

| 身份范围 | 摘要 |
|---|---|
| 阶段 2 父提交 | `930b22c516e88d6a6e6bba0aad6579c198d17139` |
| P0 实测的板端 60 件 | `4ec52a23c10ea5c9903f80867b10412a54795ad281799cdae89dcc664ed6d83e` |
| 整改后 60 件部署候选，未部署 | `6b553c629462cfe2dd19e01396903f0497ed2619e20212650125c67bebb65511` |
| quick 项目快照 | `9c025f26e12698889bb302e2e2d47555b172aaea4e99e46b465fb38daf1f9b26` |
| 新本地提交 | `b72489fc3c320f5ca4d5975230f9c1c5e21a9586` |

Mac 仅移除本次临时拼接片段，haiqin 仅清理本轮两个可重建源码副本、复制的历史输入及故障临时目录。保留原始数据、复算脚本、日志和最终证据。复核 1,974 个历史清单项、6,203 件 R1 原件、1,654 件接管源码与 4169 件本轮保留材料，零差异。没有推送、建签或移动标签。

## 四　下一次授权

仅建议按[交接](../../../../output/data/topic11-jetson-supplement-r2/20261215T074500Z-topic11-r2/stage3-p0-closeout/handoff.md)审阅 15 W 连续前缀。P1 新增 496 s，当前 CLI 强制另跑 P0 前缀预计 480 s，共 976 s，预留 25% 后 1,220 s。旧 P0 无需为本次验收单独重测。待确认现场设备、引擎加载及精度、真实时钟和工作负载、热状态、内存与采样开销、超时余量。未通过则停派，成功亦停在 P1。P2、P3、10 W、正式验证及实验均须另行批准。
