# 专题 11 · Bartlett 退出恢复整改与离线验收

> **历史记录** · [C-05 任务书](../../tasks/C-05.md) · [阶段索引](../../reports/README.md) · [当时的原件](../../../../output/data/topic11-jetson-supplement-r2/20261215T074500Z-topic11-r2/stage3-bartlett-recovery/final-report.md) · [来源与摘要](../../reports/sources.csv)
> 本文保留当时的判定和建议。文中相对路径以原件为准，后续进度见[专题导航](../../README.md)。

**2026-12-16，离线验收通过。** haiqin 完成 83 项基线、8 项参数扰动和两项 Linux 实时钟对照。两个 Bartlett 用例的可用内存下降量分别为 49.082 MiB、112.531 MiB，均记录告警，未阻断后续用例。两项的恢复状态仍为 false。没有连接 Jetson，未进入实机 P2，未切换 10 W，未产生正式凭据。下文涉及 P2、P3 和功耗模式的键名都属于离线测试计划。

[历史取证](../../../../output/data/topic11-jetson-supplement-r2/20261215T074500Z-topic11-r2/stage3-bartlett-recovery/acceptance/evidence/history.md) · [六组独立复算](../../../../output/data/topic11-jetson-supplement-r2/20261215T074500Z-topic11-r2/stage3-bartlett-recovery/acceptance/evidence/pairs.md) · [代码审查](../../../../output/data/topic11-jetson-supplement-r2/20261215T074500Z-topic11-r2/stage3-bartlett-recovery/acceptance/guard/report.md) · [全链独立验收](../../../../output/data/topic11-jetson-supplement-r2/20261215T074500Z-topic11-r2/stage3-bartlett-recovery/acceptance/chain/report.md) · [执行清单](../../../../output/data/topic11-jetson-supplement-r2/20261215T074500Z-topic11-r2/stage3-bartlett-recovery/execution_manifest.json)

## 两次失败的原因

[第一次](../../../../output/data/topic11-jetson-supplement-r2/20261215T074500Z-topic11-r2/stage3-p1-retry/logs/chain.log)在离线确认项 c1 报出 49.504 MiB，[第二次](../../../../output/data/topic11-jetson-supplement-r2/20261215T074500Z-topic11-r2/stage3-p1-retry/logs/chain2.log)在离线启动项 r1 报出 154.098 MiB。两次都超过原 32 MiB 停派线，触发恢复检查失败。历史结果保留。

- **可直接确认的触发机制。** 父进程在子进程启动前和退出后分别读取一次 Linux 的系统 MemAvailable。两次快照相减是整机读数。旧逻辑将这项差值和进程 RSS 共用 32 MiB 阈值。测试中 Bartlett 路径使用 CPU 测试端点和模拟温度，Linux 进程生命周期及全机内存变化真实发生。全机可用内存下降就能令全链中断。
- **支持该解释的复测。** 在与上批一致的 1,862 件源码快照上，独立重放 6 次，每次在退出后继续观察与该任务等长的一段空闲时间。6 个工作进程均正常退出，系统下降量均值 45.507 MiB，中位数 27.404 MiB，范围 −46.137 至 191.367 MiB。旧规则暂停 3 次，唯一触发码均为 MEM_RECOVERY_EXCEEDED。进程 RSS 采样峰值只在 516.543 至 516.676 MiB 之间，6 次交换空间占用峰增均为零。
- **无法定位的底层来源。** 其中 1 组在后续约 304 ms 回到 32 MiB 内，另 2 组在约 1.15 秒观察结束时仍分别下降 188.727 和 56.727 MiB。两组时序中 MemFree 与 MemAvailable 大致同步下降，匿名页已从任务期峰值回落。后续空闲窗仅用于观察回落。历史回放在临时目录清理前未保存失败原件，缺少可独立复算的端点和进程归属数据，不能判定具体后台任务、长期泄漏、驱动残留或 Jetson 行为。

![六组离线测试退出后及等长空闲期末的系统可用内存下降量](../../../../output/data/topic11-jetson-supplement-r2/20261215T074500Z-topic11-r2/stage3-bartlett-recovery/results/recovery.png)

橙色为子进程退出后的读数，绿色为随后观察期末。横坐标以每次启动前为基准，正值代表可用内存下降。[原始时序](../../../../output/data/topic11-jetson-supplement-r2/20261215T074500Z-topic11-r2/stage3-bartlett-recovery/diagnosis/)和[独立复算数据](../../../../output/data/topic11-jetson-supplement-r2/20261215T074500Z-topic11-r2/stage3-bartlett-recovery/results/pairs.json)均已封存。

## 现行处理规则

按作者批准的轻度放宽和只记录要求，本轮选用 40 MiB 作为 Bartlett Pilot 的系统可用内存告警线，比原线提高 8 MiB。它是工程选择，6 组样本不足以证明该值最优。两次历史差值按此规则仍会告警。

| 条件 | 处置 |
| --- | --- |
| 下降量 ≤32 MiB | 保留有符号原始差值 |
| 32 MiB < 下降量 ≤40 MiB | 标记超过原线，继续 |
| 下降量 >40 MiB 且无其他故障 | 在日志及原件写入 MEM_AVAILABLE_DROP，recovered=false，pause_next_round=false，继续 |
| 温升 >3 °C、交换空间增量 >1 MiB、提供的进程 RSS 增量 >32 MiB | 保留硬性暂停，即使同时出现可用内存告警 |
| 计数缺失或损坏、异常退出、轨迹无效、伪造回包、必测项跳过 | 拒收或暂停，保存已有证据 |

“恢复”仅表示符合相应的数值容差。单次交换空间轨迹超过 1 MiB 停派和批内累计超过 1 MiB 告警均未修改。正式任务继续沿用原恢复门限。执行器将两个端点先写入工作目录，再作轨迹分析。测试套件在回包失败、临时目录清理之前归档请求、响应、工作目录和摘要。若在第二个读数取得前中断，仍不能补造退出值。

## 回归与独立验收

| 检查 | 结果 | 证据 |
| --- | --- | --- |
| 冻结环境回归 | 580 个专题测试、14 个身份与隔离等测试、5 个浸泡测试通过 | [日志](../../../../output/data/topic11-jetson-supplement-r2/20261215T074500Z-topic11-r2/stage3-bartlett-recovery/logs/regression.log) |
| 计划全链 | 83/83 基线、8/8 扰动通过 | [逐项清单](../../../../output/data/topic11-jetson-supplement-r2/20261215T074500Z-topic11-r2/stage3-bartlett-recovery/chain/pilot/task_parameter_trace.csv) · [调度日志](../../../../output/data/topic11-jetson-supplement-r2/20261215T074500Z-topic11-r2/stage3-bartlett-recovery/logs/chain.log) |
| 恢复原件 | r1 和 c1 各 36 条采样，单项交换增量均为 0。退出后均告警，调度接收 | [回包与原件](../../../../output/data/topic11-jetson-supplement-r2/20261215T074500Z-topic11-r2/stage3-bartlett-recovery/chain/integration/recovery_evidence/) · [留证核对](../../../../output/data/topic11-jetson-supplement-r2/20261215T074500Z-topic11-r2/stage3-bartlett-recovery/results/receipts.json) |
| 定向反例 | 用两次历史日志的四舍五入差值构造新用例，告警并继续。叠加 4 °C 温升则暂停。另测跳过、回包不符、原件缺失、回包缺失、分析阶段异常 | [定向演练](../../../../output/data/topic11-jetson-supplement-r2/20261215T074500Z-topic11-r2/stage3-bartlett-recovery/logs/drills.log) · [故障检查](../../../../output/data/topic11-jetson-supplement-r2/20261215T074500Z-topic11-r2/stage3-bartlett-recovery/negative2/controls.json) |
| 独立验收器 | 核对 1,863 件源码与 678 件全链文件。两份恢复原件各验证 7 个边界用例，分别拒绝 19 个变异反例 | [复算结果](../../../../output/data/topic11-jetson-supplement-r2/20261215T074500Z-topic11-r2/stage3-bartlett-recovery/results/full_audit.json) · [验收器](../../../../output/data/topic11-jetson-supplement-r2/20261215T074500Z-topic11-r2/stage3-bartlett-recovery/acceptance/chain/verify.py) |

首版[专题测试](../../../../output/data/topic11-jetson-supplement-r2/20261215T074500Z-topic11-r2/stage3-bartlett-recovery/attempt1/topic.log)有一项失败，原因为只返回计划数量的内建模拟器没有实测原件。例外已限定到该模拟器且无恢复回包的路径。原件回放及 SSH 取证仍须完整验证。首版[跳过反例](../../../../output/data/topic11-jetson-supplement-r2/20261215T074500Z-topic11-r2/stage3-bartlett-recovery/logs/negative.log)因携带未恢复状态而先触发恢复拒收，调整反例分离两种错误后[复测通过](../../../../output/data/topic11-jetson-supplement-r2/20261215T074500Z-topic11-r2/stage3-bartlett-recovery/logs/negative2.log)。带理由跳过必测项仍会被拒收，错误文字沿用了通用的跳过理由提示。

以 [P1 重启源码](../../../../output/data/topic11-jetson-supplement-r2/20261215T074500Z-topic11-r2/stage3-p1-retry/preflight/hq.sha256)为比较基准，本次改动 8 件、新增测试 1 件，见[源码副本](../../../../output/data/topic11-jetson-supplement-r2/20261215T074500Z-topic11-r2/stage3-bartlett-recovery/implementation/)与[最终清单](../../../../output/data/topic11-jetson-supplement-r2/20261215T074500Z-topic11-r2/stage3-bartlett-recovery/preflight/hq.sha256)。[冻结环境](../../../../output/data/topic11-jetson-supplement-r2/20261215T074500Z-topic11-r2/stage3-bartlett-recovery/tools/frozen.sh)、[离线命令](../../../../output/data/topic11-jetson-supplement-r2/20261215T074500Z-topic11-r2/stage3-bartlett-recovery/tools/final.sh)、[诊断脚本](../../../../output/data/topic11-jetson-supplement-r2/20261215T074500Z-topic11-r2/stage3-bartlett-recovery/tools/diagnose.py)分别归档。复现时应使用新隔离目录，原诊断按旧快照复测，回归按修订快照执行。未修改历史原件或冻结 Pilot 计划。全部结论限定于离线工程验收。
