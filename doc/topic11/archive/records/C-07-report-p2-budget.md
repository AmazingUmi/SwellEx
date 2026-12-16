# 阶段 3 · 15 W P2 复测准备与离线验收

> **历史记录** · [C-07 任务书](../../tasks/C-07.md) · [阶段索引](../../reports/README.md) · [当时的原件](../../../../output/data/topic11-jetson-supplement-r2/20261215T074500Z-topic11-r2/stage3-p2-budget/final-report.md) · [来源与摘要](../../reports/sources.csv)
> 本文保留当时的判定和建议。文中相对路径以原件为准，后续进度见[专题导航](../../README.md)。
> 指向当前代码或任务书的链接仅供定位。历史行号、版本与摘要以当时快照为准。

2026-12-16 · 批次 `20261215T074500Z-topic11-r2`

**前四项准备已完成，等待第 5 项实机授权和现场确认。** 按作者决定，本轮保留 41 项整表基线，累计机时只记账。未连接 Jetson，未开展分块专项、P3、10 W 或正式实验。

[现行交接](../../tasks/remediation.md#handoff) · [问题记录](../../tasks/p2-issues.md) · [v2.4 计划快照](../../../../output/data/topic11-jetson-supplement-r2/20261215T074500Z-topic11-r2/stage3-p2-budget/implementation/doc/topic11/pilot-plan-15w-p2-v2.4.json) · [41 项逐项参数](../../../../output/data/topic11-jetson-supplement-r2/20261215T074500Z-topic11-r2/stage3-p2-budget/results/pilot_expected.csv)

## 已解决的问题

| 项目 | 处置与验证 |
| --- | --- |
| Bartlett 退出判据 | [v2.3 判据复核](C-07-report-p2-policy.md)已统一文字。v2.4 的[实测回放](../../../../output/data/topic11-jetson-supplement-r2/20261215T074500Z-topic11-r2/stage3-p2-budget/results/replay.json)复现试次 5107 的原判定。系统可用内存仍低 1,700.129 MiB，交换空间恰增 1 MiB，温升 0.375 °C，双端未测 RSS。保留未恢复及告警，单独出现时不停派。并发硬性失败仍停派。 |
| 整表与分块 | [历史取证](../../../../output/data/topic11-jetson-supplement-r2/20261215T074500Z-topic11-r2/stage3-p2-remediation/diagnosis/report.md)中，haiqin 的 512 点分块使构造峰值降低 70.77%。本轮末项沿用整表，仅补采退出轨迹。分块另设专项，现有数据无法判断其对板端退出缺口的影响。 |
| 累计机时 | 计划把总上限及 15 W 分档上限都设为空，显式声明只记账。历史账本校验保留。使用已超出旧额度的模拟账本仍能进入首项，单项超时仍停，损坏的账本在探测前拒绝。旧版有限预算拒派测试继续通过。 |
| 清单与部署 | 绑定批次及任务清单，另核对所选计划是否在板端文件清单内。单独重算计划编号不能把例外沿用到新批次或不同任务集。缺失、替换计划均拒绝。详见[独立复核](../../../../output/data/topic11-jetson-supplement-r2/20261215T074500Z-topic11-r2/stage3-p2-budget/acceptance/scope/report.md)。 |

## 排期与执行边界

[七次账本复算和排期](../../../../output/data/topic11-jetson-supplement-r2/20261215T074500Z-topic11-r2/stage3-p2-budget/results/budget.json)计入失败及专项标定，历史实耗 4,469.575 秒。计划身份 `84c6b1105fad407151585233a2b26a702f98666c5a56aa0b463bf6cc9bcc5442`。旧确认不能复用。

| 连续阶段 | 任务数 | 预计用时 |
| --- | ---: | ---: |
| P0 | 7 | 8 分 00 秒 |
| P1 | 9 | 9 分 36 秒 |
| P2 | 25 | 57 分 28 秒 |
| 合计 | 41 | 75 分 04 秒 |
| 预留 25% 后 | 41 | 93 分 50 秒 |

部署和人工确认另计。14 项估时仍待实机核实。单任务按各自时限执行，最高 360 秒，时限合计 9,360 秒仅供估算。不得因取消累计上限而追加轮次。冷却、磁盘、交换空间、身份、设备状态、证据完整性和授权检查均保留。

## 验收证据

- [冻结环境回归](../../../../output/data/topic11-jetson-supplement-r2/20261215T074500Z-topic11-r2/stage3-p2-budget/logs/regression.log)通过 609 项专题测试、14 项相关测试、41 项离线连续任务和 3 项 Linux 时钟对照。对照覆盖两种功耗负载和 CPU1 AB。离线测试端点不能用于确定实机预热、观测开销和功耗参数。
- [独立结构检查](../../../../output/data/topic11-jetson-supplement-r2/20261215T074500Z-topic11-r2/stage3-p2-budget/acceptance/scope/final.log)核对 267 个摘要条目及 12 份原始快照。虚拟时钟覆盖启动前一次和退出后 0–120 秒的 11 个采样点。[七个反例](../../../../output/data/topic11-jetson-supplement-r2/20261215T074500Z-topic11-r2/stage3-p2-budget/logs/probe.log)均拒收。旧实测没有这组补采，未作回填。
- 复核[候选板端 66 份文件](../../../../output/data/topic11-jetson-supplement-r2/20261215T074500Z-topic11-r2/stage3-p2-budget/preflight/board.sha256)、[haiqin 1,874 份文件](../../../../output/data/topic11-jetson-supplement-r2/20261215T074500Z-topic11-r2/stage3-p2-budget/preflight/hq.sha256)、[回传和历史副本 341 份文件](../../../../output/data/topic11-jetson-supplement-r2/20261215T074500Z-topic11-r2/stage3-p2-budget/preflight/remote.sha256)及原试次 5107 的 1,073 份文件。未修改原件。draft 目录保留加固前草案的测试摘要，验收只采用本报告列明的终稿。
- [项目 quick](../../../../output/data/20261216T071356Z-base-full-all-all-61340489/report.json)退出码 0，发现 1,166 项，通过 1,158 项，跳过 8 项，失败和错误均为 0。工作流单测用时 172.955 秒。[分组与跳过详情](../../../../output/data/topic11-jetson-supplement-r2/20261215T074500Z-topic11-r2/stage3-p2-budget/quick_validation.json)记录专题 04–06 历史账本缺失 3 项、专题 08 汇总目录缺失 2 项、R1 TensorRT 构建原件缺失 3 项。最后三项在带原件的[专题回归](../../../../output/data/topic11-jetson-supplement-r2/20261215T074500Z-topic11-r2/stage3-p2-budget/logs/topic.log#L421)中另行通过。各套测试有重叠，不合并计数。
- quick 源码摘要为 `56526be3065cc1d9a1c4c4bc2eacd8673443bb65f30ed1ea31e9b72442db39f9`。1,849 份快照文件与工作区逐件一致，覆盖相对 v2.3 的全部 9 份变更。旧版和定稿的计划、记录分别封存。

## 下一步

上板前需单独取得本轮 15 W 复测授权，核对现场状态和部署文件，再取得绑定本批与本计划的 24 小时内作者确认。实机仍需判断 Bartlett 内存去向、延长预热后的稳态、CPU1 观测扰动和 1 Hz 功耗增量分歧。未能分辨时继续保留未决结论。执行到 P2 即停，另行独立验收。
