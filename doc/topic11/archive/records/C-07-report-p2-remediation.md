# 专题 11 第二轮 · 15 W P2 离线整改与独立验收

> **历史记录** · [C-07 任务书](../../tasks/C-07.md) · [阶段索引](../../reports/README.md) · [当时的原件](../../../../output/data/topic11-jetson-supplement-r2/20261215T074500Z-topic11-r2/stage3-p2-remediation/final-report.md) · [来源与摘要](../../reports/sources.csv)
> 本文保留当时的判定和建议。文中相对路径以原件为准，后续进度见[专题导航](../../README.md)。
> 指向当前代码或任务书的链接仅供定位。历史行号、版本与摘要以当时快照为准。

**停在 P2。** 此次仅在 Mac 整理代码、文档和摘要，在 haiqin 冻结环境取证及回归。沿用[原实机试次 5107](C-06-report-p2.md)，没有新上板、设备探测、P3 实机、10 W 切换、参数冻结或正式凭据。调整后的采样方案仍需硬件验证，现有机时不足以启动它。

[计划与交接](../../tasks/remediation.md#handoff) · [15 W 候选 v2.2](../../../../scripts/remote_workflow/jetson_pack/configs/pilot-plan-15w-p2-v2.2.json) · [证据清单](../../../../output/data/topic11-jetson-supplement-r2/20261215T074500Z-topic11-r2/stage3-p2-remediation/execution_manifest.json) · [代码和文档差量](../../../../output/data/topic11-jetson-supplement-r2/20261215T074500Z-topic11-r2/stage3-p2-remediation/preflight/delta.sha256)

## Bartlett 的 1,700 MiB 缺口

**已定位首窗前的高峰。退出后内存归属仍未确定。** [独立取证报告](../../../../output/data/topic11-jetson-supplement-r2/20261215T074500Z-topic11-r2/stage3-p2-remediation/diagnosis/report.md)复核了 2,515 个父端样本、36 项任务边界、首轮 138 条 15 W 轨迹和两次延迟快照。

- 参考库整表展开时，复数中间张量与结果表同时占用大量设备内存。系统可用内存在启动后 6.912 秒降至 3,924.90 MiB，首输出在约 38.32 秒。进程正常退出，系统可用内存比退出前末次采样回升 7,703.19 MiB，相对启动前仍少 **1,700.129 MiB**。约 413、512 秒后仍少 1,648.95、1,654.59 MiB。三个端点之间没有连续证据。
- 历史八项同配置比较中，排在 GPU Bartlett 后的系统 RAM 读数普遍偏高约 1,600 MB。另一些负载序列又回到较低水平。证据支持高峰改变了随后一段时间的系统内存状态。该读数与 MemAvailable 口径不同，旧基线缺匿名页、文件页及内核分项，现有证据不能在驱动缓存、页回收与其他进程之间定责，也不能确诊持续泄漏。
- [haiqin 同库对照](../../../../output/data/topic11-jetson-supplement-r2/20261215T074500Z-topic11-r2/stage3-p2-remediation/tools/expansion.py)用两个独立进程分别整表展开与每 512 个网格点分块展开。两张表的 SHA-256 分别相同，RTX A5000 的 CUDA 峰值从 [9,067.08 MiB](../../../../output/data/topic11-jetson-supplement-r2/20261215T074500Z-topic11-r2/stage3-p2-remediation/results/expansion-0.json)降至 [2,650.27 MiB](../../../../output/data/topic11-jetson-supplement-r2/20261215T074500Z-topic11-r2/stage3-p2-remediation/results/expansion-512.json)，降幅 70.77%。这是降低构造高峰的候选方案。活动模型未改，未把对照结果当作 Jetson 退出已恢复。
- [后续采样](../../../../output/data/topic11-jetson-supplement-r2/20261215T074500Z-topic11-r2/stage3-p2-remediation/implementation/scripts/remote_workflow/edge_benchmark/recovery_trace.py)在原即时检查之外，保存启动前和退出复查后 0 至 120 秒的 11 个采样点，记录 meminfo、换页、缺页及回收计数。逐点落盘并检查是否覆盖同一进程的 RSS 轨迹。原即时复查仍为未恢复告警。单项连续交换空间增量严格超过 1 MiB 停派，累计超过 1 MiB 告警。无连续采样的任务只检查边界。

## 三项测量整改

| 问题 | 5107 原件复核 | 新版处理 |
|---|---|---|
| 预热 | LD 原生 GPU、LD TensorRT、稀疏 CPK TensorRT 的 300 窗只覆盖 2.298、1.158、4.511 秒。9 个判定全部缺时 | 分别改为 4,200、5,600、1,400 窗。按原轨迹跨度比例估计 32.17、21.62、21.05 秒。实际不足 15 秒或各自预热后不足 5 秒均不选参。分三段，每段至少 100 窗及 3 个同步频率读数 |
| CPU1 观测 | 四对均值有符号平均 +0.785%，最坏 +2.748%，P99 最坏 +3.263%，两项区间均越过 2% 界限 | 两对 A/A 与 AB、BA、BA、AB 每段各 600 窗。两侧读起温与推理进程 CPU 时间，起温差上限 3 °C。B 只采 200 ms VDD_IN，核查采样缺口。证据不足时分测时延与功率，禁止扣除平均开销 |
| 功耗增量 | 1 Hz 下，50 ms 的四种基线增量为 +8.785 至 +15.873 mJ/周期，97 ms 为 −10.171 至 −3.037 mJ/周期，后者稳态 464 个读数全部相同 | 每个工况增加一次倒序移相复测。以完整周期梯形积分，分别扣前、后、均值、线性基线，保留负值及抽稀、恒值、漂移和相位检查。无法分辨时不选正式间隔 |

[旧数据回放](../../../../output/data/topic11-jetson-supplement-r2/20261215T074500Z-topic11-r2/stage3-p2-remediation/results/replay.json)保留全部五个功耗测点。满载每窗总能量约 234.67 至 237.88 mJ，97 ms 稳态同样出现恒值。首窗相位差只用来筛查起始错位，不能代表整段稳态去相关。两类负载均未确定正式周期。单轨对照测的是对推理的扰动，进程计时不含外部采集器自身 CPU，结论不能外推到多轨、其他周期或 tegrastats。

## 机时重算

[七次实耗与 41 项逐项预算](../../../../output/data/topic11-jetson-supplement-r2/20261215T074500Z-topic11-r2/stage3-p2-remediation/results/budget.json)包含三次失败及一次专项标定，按原批次累计，未清零。估算不含部署与人工核对。

| 15 W 范围 | 历史清单估算，秒 | v2.2 估算，秒 | 按 5107 速度推算，秒 |
|---|---:|---:|---:|
| P0 七项 | 480 | 480 | 201.49 |
| P1 九项 | 496 | 576 | 267.05 |
| P2 二十五项，旧版二十项 | 2,179 | 3,448 | 2,816.00 |
| 连续合计 | 3,155 | 4,504 | 3,357.26 |

实测速度列合计另外计入 5107 未分摊到单项的 72.71 秒。按旧均值外推 CPU 增窗、按旧跨度外推预热、加五次同条件功耗和 120 秒复查。单次推算会受热状态、换页、冷却和通信影响，不用作放行依据。

**原上限 7,200 秒，已用 4,469.575 秒，余额 2,730.425 秒。** 连续重测即使按上次速度估算也差 626.834 秒。按清单 4,504 秒加 25% 余量需 **5,630 秒（93 分 50 秒）**，缺 **2,899.575 秒**。若以后只批准一次这份 P2 连续复测，累计上限至少应覆盖 10,099.576 秒，可取整至 10,200 秒。该建议未生效。若仅作静态敏感性估算，旧 P3 非条件部分再加 1,015 秒，累计上限需约 11,368.33 秒，未计新方案适配或另一次重跑前缀，不是 P3 报价或授权。

[预算负测](../../../../output/data/topic11-jetson-supplement-r2/20261215T074500Z-topic11-r2/stage3-p2-remediation/implementation/scripts/remote_workflow/tests/test_topic11_p2_budget_guard.py)覆盖真实余额和仅差 1 秒余量的情形。两者都在探测前拒派，无新增试次，锁已释放。

## 离线全链与独立验收

在 haiqin 的独立目录中用[冻结环境](../../../../output/data/topic11-jetson-supplement-r2/20261215T074500Z-topic11-r2/stage3-p2-remediation/tools/frozen.sh)运行。首轮发现 [3 项层隔离失败](../../../../output/data/topic11-jetson-supplement-r2/20261215T074500Z-topic11-r2/stage3-p2-remediation/implementation/initial/topic.log)，已将共享统计放入[纯标准库证据校验器](../../../../output/data/topic11-jetson-supplement-r2/20261215T074500Z-topic11-r2/stage3-p2-remediation/implementation/scripts/remote_workflow/edge_artifacts.py)和[配对分析模块](../../../../output/data/topic11-jetson-supplement-r2/20261215T074500Z-topic11-r2/stage3-p2-remediation/implementation/scripts/remote_workflow/edge_artifacts_observer.py)。计时模块继续提供原有统计接口。原分层测试及容差均保留。

| 核验 | 结果及证据 |
|---|---|
| [专题及全链日志](../../../../output/data/topic11-jetson-supplement-r2/20261215T074500Z-topic11-r2/stage3-p2-remediation/logs/regression.log) | 602 项专题测试、14 项相关检查（含 6 项正式流程隔离）、5 项浸泡均通过。旧清单 83 项和 8 项扰动通过，P3 和 10 W 仅为旧版模拟覆盖 |
| [新版 41 项](../../../../output/data/topic11-jetson-supplement-r2/20261215T074500Z-topic11-r2/stage3-p2-remediation/revised/review.json) | 同批 P0 七项、P1 九项、P2 二十五项。模拟时钟过短的 9 个预热判定均拒选，恒功率输入均未获分辨。没有正式凭据 |
| [R1 原件及历史故障](../../../../output/data/topic11-jetson-supplement-r2/20261215T074500Z-topic11-r2/stage3-p2-remediation/faults/fault_regression_68_summary.json) | 68/68 精确命中，31/31 旧漏检关闭，9/9 新对照通过。[942 条原记录复核](../../../../output/data/topic11-jetson-supplement-r2/20261215T074500Z-topic11-r2/stage3-p2-remediation/faults/real_batch_findings.csv)保留 12 项时延变异系数失败及 12 项历史预测对比失败，R1 严格结论仍为 FAIL |
| [Linux 真实时钟](../../../../output/data/topic11-jetson-supplement-r2/20261215T074500Z-topic11-r2/stage3-p2-remediation/linux_extra/summary.json) | 含旧新版及补充对照共 7 组，隔离传感器。真实 CPU1 同进程处理 4,200 窗用时 34.312 秒，5 次回绕，各圈同窗最大预测差 0 km。重复输入只验证连续性。另测 A/A 与 A/B，B 段仅采一轨，经核验有 44 个同期点 |
| [独立复核一](../../../../output/data/topic11-jetson-supplement-r2/20261215T074500Z-topic11-r2/stage3-p2-remediation/acceptance/scope/report.md) | 历史账本、实机与离线证据边界、锁与预算、12 份快照和 RSS 包络一致。[7 个快照变体](../../../../output/data/topic11-jetson-supplement-r2/20261215T074500Z-topic11-r2/stage3-p2-remediation/results/revised_probe_scope.json)全部拒绝 |
| [独立复核二](../../../../output/data/topic11-jetson-supplement-r2/20261215T074500Z-topic11-r2/stage3-p2-remediation/acceptance/timing/report.md) | 逐窗、温度、进程身份和 B 段连续性通过。分别复核旧、新各 88 份与 Linux 对照 7 份文件。[6 个时序变体](../../../../output/data/topic11-jetson-supplement-r2/20261215T074500Z-topic11-r2/stage3-p2-remediation/results/revised_probe_timing.json)全部拒绝 |
| [独立复核三](../../../../output/data/topic11-jetson-supplement-r2/20261215T074500Z-topic11-r2/stage3-p2-remediation/acceptance/power/report.md) | 独立复算 5 个历史测点、10 项虚拟任务与 2 组实时时钟对照。[20 个功耗变体](../../../../output/data/topic11-jetson-supplement-r2/20261215T074500Z-topic11-r2/stage3-p2-remediation/results/revised_probe_power.json)全部拒绝 |

**归档范围。** [haiqin 源文件清单](../../../../output/data/topic11-jetson-supplement-r2/20261215T074500Z-topic11-r2/stage3-p2-remediation/preflight/hq.sha256)共 1,871 份，[候选板端文件清单](../../../../output/data/topic11-jetson-supplement-r2/20261215T074500Z-topic11-r2/stage3-p2-remediation/preflight/board.sha256)只作审阅。已核对[原始 5107 材料](../../../../output/data/topic11-jetson-supplement-r2/20261215T074500Z-topic11-r2/stage3-p2/review/pilot.sha256)共 1,073 份和[本轮回传材料](../../../../output/data/topic11-jetson-supplement-r2/20261215T074500Z-topic11-r2/stage3-p2-remediation/preflight/remote.sha256)共 1,125 份。试跑前两版诊断输出名称使用 trial 和 second，最终独立结果均以 revised 开头。候选板端清单未部署。

### 项目 quick 与复验

[首次 quick](../../../../output/data/20261216T055047Z-base-full-all-all-cf00645e/report.json)在其他回归同时运行期间，工作流测试组触及 240 秒上限，退出码 1。没有证据将超时唯一归因于并发。在其他测试结束后单独执行同一命令，两次源码清单逐件一致，未调整超时和验收阈值。

[最终 quick](../../../../output/data/20261216T055655Z-base-full-all-all-8574598d/report.json)退出码 0，工作流组用时 169.228 秒。[逐组清单](../../../../output/data/topic11-jetson-supplement-r2/20261215T074500Z-topic11-r2/stage3-p2-remediation/quick_validation.json)合计发现 1,159 项，通过 1,151 项，跳过 8 项，失败和错误均为 0。快照缺专题 04–06 历史账本、专题 08 汇总目录和 R1 TRT 构建原件，分别影响 3、2、3 项。最后 3 项已在带原件的[专题全套](../../../../output/data/topic11-jetson-supplement-r2/20261215T074500Z-topic11-r2/stage3-p2-remediation/logs/topic.log)执行通过。quick 的 1,846 份文件与工作区一致，包含本轮 14 份变更。不同测试套件有交集，不能合计为独立用例数。

**结论限于离线工程。** 下一项需要作者裁定的是是否增加本批 15 W 机时并另行授权复测。未改上限，未提交或推送 Git 变更。当前继续保持 P2 停点。
