# 专题 11 第二轮 · 15 W P2 实机验证与独立验收

> **历史记录** · [C-06 任务书](../../tasks/C-06.md) · [阶段索引](../../reports/README.md) · [当时的原件](../../../../output/data/topic11-jetson-supplement-r2/20261215T074500Z-topic11-r2/stage3-p2/final-report.md) · [来源与摘要](../../reports/sources.csv)
> 本文保留当时的判定和建议。文中相对路径以原件为准，后续进度见[专题导航](../../README.md)。
> 指向当前代码或任务书的链接仅供定位。历史行号、版本与摘要以当时快照为准。

**36 项实机采集及证据复核通过，保留资源告警。现有证据不足以冻结全部标定参数。已停在 P2。**

2026 年 12 月 16 日 12:39:23 至 13:15:37（新加坡时间），Jetson Orin NX Super 在 15 W 模式 2 执行一次连续 Pilot。试次 `20261216T043923Z-pilot-15W-4a8e0803-5107` 从 P0 首项开始，在 P2 的 Bartlett 退出复查后结束。未重试、跳项、启用条件项、进入 P3 或切换 10 W。调度退出码为 0，状态为 PILOT，`formal_credential=false`。

[逐项账本](../../../../output/data/topic11-jetson-supplement-r2/20261215T074500Z-topic11-r2/stage3-p2/task_checklist.csv) · [冻结计划](../../../../scripts/remote_workflow/jetson_pack/configs/pilot-plan.json) · [原始回包](../../../../output/data/topic11-jetson-supplement-r2/20261215T074500Z-topic11-r2/pilot/20261216T043923Z-pilot-15W-4a8e0803-5107/pilot_materials.json) · [板端原件](../../../../output/data/topic11-jetson-supplement-r2/20261215T074500Z-topic11-r2/pilot/20261216T043923Z-pilot-15W-4a8e0803-5107/board_raw/) · [验收日志](../../../../output/data/topic11-jetson-supplement-r2/20261215T074500Z-topic11-r2/stage3-p2/review/offline.log)

| 范围 | 独立复核 | 实测结论 |
|---|---:|---|
| [P0 与 P1 连续前缀](../../../../output/data/topic11-jetson-supplement-r2/20261215T074500Z-topic11-r2/stage3-p2/acceptance/prefix/report.md) | 7/7、9/9 | 原件、功能检查、同条件重复、启动和计时均通过。同批 A/A 均值与 P99 的最大绝对差均低于 2%。 |
| [P2 观测对照与预热](../../../../output/data/topic11-jetson-supplement-r2/20261215T074500Z-topic11-r2/stage3-p2/acceptance/perf/report.md) | 8/8、3/3 | TensorRT 扰动落在候选区间，CPU 单线程仍未确定。没有预热候选获得足够时长。 |
| [P2 功耗](../../../../output/data/topic11-jetson-supplement-r2/20261215T074500Z-topic11-r2/stage3-p2/acceptance/power/report.md) | 5/5 | 满载每窗总能量接近。1 Hz 扣空闲增量反号，无法判断方向，未选正式采样周期。 |
| [P2 启动与退出](../../../../output/data/topic11-jetson-supplement-r2/20261215T074500Z-topic11-r2/stage3-p2/acceptance/memory/report.md) | 4/4 | Bartlett 正常退出，系统可用内存仍低于启动前。保留未恢复告警。 |
| [独立工程审计](../../../../output/data/topic11-jetson-supplement-r2/20261215T074500Z-topic11-r2/stage3-p2/acceptance/ledger/report.md) | 36/36 | 顺序、身份、资产和摘要相符，设备锁逐项释放，控制锁已释放。 |

## 资源门限实际覆盖范围

![15 W 累计交换空间与 Bartlett 运行期间的系统可用内存](../../../../output/data/topic11-jetson-supplement-r2/20261215T074500Z-topic11-r2/stage3-p2/resources.png)

上图按 72 个任务边界记录系统交换空间相对首项启动前的净增。下图仅覆盖 Bartlett 父进程采样期，横轴从首次采样起算。启动前基线与退出后的两次延迟抽查分开计算，未对空档插值。[统计](../../../../output/data/topic11-jetson-supplement-r2/20261215T074500Z-topic11-r2/stage3-p2/resource_audit.json)和[作图程序](../../../../output/data/topic11-jetson-supplement-r2/20261215T074500Z-topic11-r2/stage3-p2/tools/resources.py)保留了口径。

- **连续采样。** 按[事前规则](../../../../output/data/topic11-jetson-supplement-r2/20261215T074500Z-topic11-r2/stage3-p2/method.md)，内存轨迹首次有效 SwapFree 减去最低值，严格超过 1 MiB 才暂停。Bartlett 的 2,515 个父端样本恰好达到 1 MiB。其余有此轨迹的任务未越线。
- **边界告警。** 从 P0 开始到 Bartlett 结束，交换空间占用净增 5 MiB，换出 1,191 页，换入 3 页，OOM 击杀计数未增加。首次告警在第 16 项结束时，累计 1.5 MiB。第 25 项 LD 原生 GPU 预热前后又增 2.5 MiB，累计达 4 MiB。该项未打开连续内存采样，单次硬停线未覆盖它。不能声称所有单项都在 1 MiB 内。41 次边界告警包含重复提醒。[启动核查](../../../../output/data/topic11-jetson-supplement-r2/20261215T074500Z-topic11-r2/stage3-p2/preflight/launch_device.log)至[事后核查](../../../../output/data/topic11-jetson-supplement-r2/20261215T074500Z-topic11-r2/stage3-p2/review/postflight.log)的更宽区间净增 6 MiB，包含首项前的 1 MiB。
- **Bartlett 退出。** [父端原件](../../../../output/data/topic11-jetson-supplement-r2/20261215T074500Z-topic11-r2/pilot/20261216T043923Z-pilot-15W-4a8e0803-5107/board_raw/15W__P2__memory_startup__bartlett_Q3_fixed__gpu_native__r1/_raw_work/recovery_observation.json)记录系统 MemAvailable 下降 1,700.129 MiB，超过 40 MiB 告警线。保留 `recovered=false`、`pause_next_round=false`。温升 0.375 °C，子进程退出码 0，未取得退出 RSS 漂移。该项位于末尾，实机未检验告警后继续派发的行为。
- **后续抽查。** [约 413 秒](../../../../output/data/topic11-jetson-supplement-r2/20261215T074500Z-topic11-r2/stage3-p2/review/immediate.log)和[约 512 秒](../../../../output/data/topic11-jetson-supplement-r2/20261215T074500Z-topic11-r2/stage3-p2/review/delayed.log)后，MemAvailable 仍较启动前低 1,648.95 和 1,654.59 MiB。两点之间缺少连续记录，不能判断期间是否曾恢复。运行中系统可用内存最低 3.83 GiB，首窗前 PyTorch CUDA 分配峰值已达 9,067.08 MiB。进程 VmHWM 为 696.29 MiB。统一内存口径重叠，不能相加。单次实验不能定位驱动或泄漏，也不足以将这次下降视作常规波动。

## 能支持哪些参数判断

1. **观测开销。** 同一稀疏 CPK 模型，各后端按 AB、BA、BA、AB 执行，A 关观测，B 同开外部采样及 tegrastats。CPU 均值变化从 −1.728% 至 +2.748%，P99 最坏 +3.263%。平均有符号变化只有 +0.785%，会掩盖单组偏差。TensorRT 均值、P99 最大绝对变化为 0.619%、0.438%，但 AB 均为负、BA 均为正，A 段也没有同期起温记录。保留候选，不把四对结果外推至其他模型。
2. **预热。** LD 原生 GPU、LD TensorRT、稀疏 CPK TensorRT 的 300 窗分别只覆盖 2.298、1.158、4.511 s。九次候选判定全部时长不足。第 25 项按实测时间对齐频率与按序号映射有 19 窗不同。若后续修订计划，建议按时间与窗数双条件采集，留足候选达标后的独立分段，按单调时间对齐频率。本次没有延长清单或自动补测。
3. **功耗与节拍。** VDD_IN 满载 60 s 取末 45 s，梯形积分每窗总量 234.67–237.88 mJ，扣空闲 37.59–38.10 mJ。两次 1 Hz 回放各 60 窗且无超时，50、97 ms 两种采样下的整周期总量为 4,936.83、4,917.54 mJ，扣空闲后为 +12.33、−6.60 mJ。97 ms 稳态读数全为 4.912384 W，低于两侧空闲均值，无法据负值推断节能。两次短回放不足以判定正式实时性。
4. **启动与预测。** Bartlett 从子进程启动到首输出约 38.32 s，热身后 9 窗中位数 49.32 ms。ACA CPU4 的 9 个热身后窗口每个均超过 1 s。这些短测分别反映启动成本和局部处理时延。按相同后端、相同索引比对 R1，仅检验输出一致性，不能替代对真实距离的精度评估。

## 复现、预算与停点

派发前发现部分 P2 执行路径未留存计划要求的逐窗预热和 tegrastats。本次在[执行器](../../../../output/data/topic11-jetson-supplement-r2/20261215T074500Z-topic11-r2/stage3-p2/implementation/pilot_executors.py.diff)和[工作进程](../../../../output/data/topic11-jetson-supplement-r2/20261215T074500Z-topic11-r2/stage3-p2/implementation/jetson_runner.py.diff)补齐原件，增加[测试](../../../../output/data/topic11-jetson-supplement-r2/20261215T074500Z-topic11-r2/stage3-p2/implementation/scripts/remote_workflow/tests/test_topic11_p2_evidence.py)。A/B 仅 B 段启动记录器，功耗记录覆盖两侧基线。保持计划身份、模式、窗口与整改门限。haiqin 冻结环境的[回归](../../../../output/data/topic11-jetson-supplement-r2/20261215T074500Z-topic11-r2/stage3-p2/logs/regression.log)通过 582 项专题测试、14 项相关检查、5 项浸泡、83 项离线全链和 8 项扰动。离线模拟覆盖的键不代表实机派发范围。

[源码](../../../../output/data/topic11-jetson-supplement-r2/20261215T074500Z-topic11-r2/stage3-p2/preflight/board.sha256)和[资产](../../../../output/data/topic11-jetson-supplement-r2/20261215T074500Z-topic11-r2/stage3-p2/preflight/bundle.sha256)独立部署，复用三份经核对的 R1 引擎。取回 [886 份板端原件](../../../../output/data/topic11-jetson-supplement-r2/20261215T074500Z-topic11-r2/stage3-p2/review/board_raw.sha256)，连同 184 份接收文件与 3 份调度文件共 [1,073 份](../../../../output/data/topic11-jetson-supplement-r2/20261215T074500Z-topic11-r2/stage3-p2/review/pilot.sha256)。haiqin 在独立目录复算，逐件验证[回传摘要](../../../../output/data/topic11-jetson-supplement-r2/20261215T074500Z-topic11-r2/stage3-p2/review/results/check.sha256)。初版工程验收器误要求 CSV 包含 JSON 专属字段，已在实机运行时按固定导出列纠正，并独立检查 Bartlett 退出要求，保留[差异](../../../../output/data/topic11-jetson-supplement-r2/20261215T074500Z-topic11-r2/stage3-p2/acceptance/ledger/projection.diff)。未改动运行中测量代码或原始材料。

[机时账本](../../../../output/data/topic11-jetson-supplement-r2/20261215T074500Z-topic11-r2/stage3-p2/summary.json)含前六次的 2,295.794 s。本次 2,173.781 s，累计 4,469.575 s，15 W 剩余 **2,730.425 s**。当前连续前缀入口下，P0 到 P3 非条件清单预计 4,170 s。即使以此次 P0 至 P2 实耗加 P3 估算 1,015 s，合计仍约 3,189 s。现有预算不足，未清零、未更改授权。后续应先解决内存告警解释、预热时长、CPU 扰动及回放增量的不确定性，再评估计划和预算。**本批止于 P2。**
