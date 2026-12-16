# 专题 11 · 15 W P1 重启与独立验收

> **历史记录** · [C-04 任务书](../../tasks/C-04.md) · [阶段索引](../../reports/README.md) · [当时的原件](../../../../output/data/topic11-jetson-supplement-r2/20261215T074500Z-topic11-r2/stage3-p1-retry/final-report.md) · [来源与摘要](../../reports/sources.csv)
> 本文保留当时的判定和建议。文中相对路径以原件为准，后续进度见[专题导航](../../README.md)。
> 指向当前代码或任务书的链接仅供定位。历史行号、版本与摘要以当时快照为准。

**本次 16/16 通过，已停在 P2 之前。** 2026 年 12 月 16 日 11:59:24 至 12:06:47（新加坡时间），试次 `20261216T035924Z-pilot-15W-4a8e0803-9e03`。同一试次连续执行 P0 七项和 P1 九项，没有拼接上一批记录。设备保持 15 W 模式 2、4 SM，无条件项、跳过、重试或后续派发。仅作 Pilot 验收，未产生正式凭据。上一轮 [P1 失败](C-03-report-p1.md)保留。

[16 项清单](../../../../output/data/topic11-jetson-supplement-r2/20261215T074500Z-topic11-r2/stage3-p1-retry/task_checklist.csv) · [调度原件](../../../../output/data/topic11-jetson-supplement-r2/20261215T074500Z-topic11-r2/pilot/20261216T035924Z-pilot-15W-4a8e0803-9e03/pilot_materials.json) · [实机原件](../../../../output/data/topic11-jetson-supplement-r2/20261215T074500Z-topic11-r2/pilot/20261216T035924Z-pilot-15W-4a8e0803-9e03/board_raw/) · [总清单](../../../../output/data/topic11-jetson-supplement-r2/20261215T074500Z-topic11-r2/stage3-p1-retry/execution_manifest.json) · [P0 独立验收](../../../../output/data/topic11-jetson-supplement-r2/20261215T074500Z-topic11-r2/stage3-p1-retry/acceptance/p0/report.md) · [P1 独立验收](../../../../output/data/topic11-jetson-supplement-r2/20261215T074500Z-topic11-r2/stage3-p1-retry/acceptance/p1/report.md) · [工程与账本独立验收](../../../../output/data/topic11-jetson-supplement-r2/20261215T074500Z-topic11-r2/stage3-p1-retry/acceptance/ledger/report.md)

## 交换空间的两个判据

按[事前口径](../../../../output/data/topic11-jetson-supplement-r2/20261215T074500Z-topic11-r2/stage3-p1-retry/method.md)，内存采样轨迹以首个有效 SwapFree 减去区间最小值，单次严格超过 1 MiB 即停派。15 W 实机 Pilot 新增批内累计告警，从第 01 项开始前计，在每个任务开始和退出后采样，按有符号净增严格超过 1 MiB 提醒复核。告警保留期间回落，不会触发自动停派。调度器在单项回包后判读该项两次快照。未更改计划、正式任务门限或 10 W 行为。

- **单次未触发。** 三个空壳和三项启动内存各自轨迹的峰值增量均为 0。第 13 项 GPU Static 留存 824 条父端读数，未复现历史 1.75 MiB。系统换出页计数在第 13 项仍增加 8 页。
- **批内未告警。** 32 个边界读数中，第 01 项增加 0.25 MiB，第 10 项再增 0.75 MiB，之后至第 16 项保持 1.00 MiB。峰值和终值均恰好等于门限。全批 pswpout 增加 230 页，pswpin 和 oom_kill 未增加。边界不能覆盖所有项内瞬变，也不能证明由某个进程导致。
- **扩大观察区间后需人工复核。** [启动前现场](../../../../output/data/topic11-jetson-supplement-r2/20261215T074500Z-topic11-r2/stage3-p1-retry/preflight/launch_device.log)到[结束后现场](../../../../output/data/topic11-jetson-supplement-r2/20261215T074500Z-topic11-r2/stage3-p1-retry/review/postflight.log)净增 **1.25 MiB**。其中 0.25 MiB 在[设备探针](../../../../output/data/topic11-jetson-supplement-r2/20261215T074500Z-topic11-r2/pilot/20261216T035924Z-pilot-15W-4a8e0803-9e03/probe_reply.json)读数时已经出现，时间早于本批首项基线。此项单列提示，保留原告警判定。详见[汇总复算](../../../../output/data/topic11-jetson-supplement-r2/20261215T074500Z-topic11-r2/stage3-p1-retry/summary.json)。

## 性能与计量结论

P0 空闲 151 点，平均输入功率 4.913 W。20 ms 下 CPU 脉冲 9/9 检出，GPU 脉冲 CUDA 读数 9/9，RSS 读数 0/9。GPU 内存需单列设备读数。功能检查 17 次，输入最大差 0 ULP，计时残差 0 ns。

| P1 项目 | 独立复算结果 | 解释 |
| --- | --- | --- |
| 08–09 CPU 单线程 A/A | 两对均值变化 −0.110%、−2.058%，P99 变化 +0.111%、−2.229% | 第 09 项自然波动覆盖 2% 目标，当前配对长度未能分辨该量级的观察者影响 |
| 10–11 TensorRT A/A | 两对均值变化 −1.549%、−0.450%，P99 变化 −1.855%、−0.853% | 本样本未触及 2%，两遍均未开启观察者 |
| 12–14 启动内存 | CPU4、GPU Static、TensorRT 首个标量分别耗时 3.864、4.381、3.865 s，稳态 RSS 中位数 426.570、942.477、650.984 MiB | 各 50 次预测。约 10 s 稳态观察内，活动段分别约 4.001、3.453、0.731 s，余下包含等待 |
| 15–16 固定查询检索 | 64 条一块时，CPU 单线程和 GPU Static 的每条分辨界限分别约 7.534、10.465 µs | 各后端使用各自的固定查询，摘要不同。结果仅供后端内部判别，未启用 A3 |

两种后端 A/A 共 1,600 窗，无单窗达到 1 秒。上述结果不构成硬实时保证。按[计划的观察者判定规则](../../tasks/remediation.md#L236)，CPU 单线程在后续另获授权时应延长配对段或分开采集。若仍无法区分，应继续标注未能分辨。对照[同后端 R1 三轮](../../../../output/data/topic11-jetson-supplement-r2/20261215T074500Z-topic11-r2/stage3-p1-retry/review/results/crosscheck.json)，本次 1,750 次匹配预测最大绝对差约 5.00 × 10⁻⁷ m，仅适用于所测窗口。

## 工程复核与未通过项

[离线专项](../../../../output/data/topic11-jetson-supplement-r2/20261215T074500Z-topic11-r2/stage3-p1-retry/logs/swap.log) 10 个测试通过。专题 577 个测试中 3 个需要历史构建原件，已校验六件原件并[补跑通过](../../../../output/data/topic11-jetson-supplement-r2/20261215T074500Z-topic11-r2/stage3-p1-retry/logs/r1.log)。另有 [14 个隔离与身份测试](../../../../output/data/topic11-jetson-supplement-r2/20261215T074500Z-topic11-r2/stage3-p1-retry/logs/other.log)和 [5 个浸泡测试](../../../../output/data/topic11-jetson-supplement-r2/20261215T074500Z-topic11-r2/stage3-p1-retry/logs/soak.log)通过。按原计划和 CLI 选择 P0→P1，[离线回放 16/16 通过](../../../../output/data/topic11-jetson-supplement-r2/20261215T074500Z-topic11-r2/stage3-p1-retry/logs/prefix.log)，再启动 Jetson。

**更广范围的 83 项离线全链未通过。** haiqin 的 Bartlett 退出恢复检查分别在[第一次](../../../../output/data/topic11-jetson-supplement-r2/20261215T074500Z-topic11-r2/stage3-p1-retry/logs/chain.log)和[第二次](../../../../output/data/topic11-jetson-supplement-r2/20261215T074500Z-topic11-r2/stage3-p1-retry/logs/chain2.log)观察到系统 MemAvailable 下降 49.504 和 154.098 MiB，均超过 32 MiB。具体来源未确定，未放宽判据。两个失败涉及离线 P3 和 P2 模拟用例，本次 16 项均不调用该恢复检查。未在 Jetson 运行后续阶段。后续涉及 Bartlett 前应单独排查。

以 `b72489fc3c320f5ca4d5975230f9c1c5e21a9586` 为基础，保留[未提交源码副本](../../../../output/data/topic11-jetson-supplement-r2/20261215T074500Z-topic11-r2/stage3-p1-retry/implementation/)、[板端 61 件清单](../../../../output/data/topic11-jetson-supplement-r2/20261215T074500Z-topic11-r2/stage3-p1-retry/preflight/board.sha256)和[冻结环境](../../../../output/data/topic11-jetson-supplement-r2/20261215T074500Z-topic11-r2/stage3-p1-retry/tools/frozen.sh)。验收器先登记摘要，取回后通过 [haiqin 复算](../../../../output/data/topic11-jetson-supplement-r2/20261215T074500Z-topic11-r2/stage3-p1-retry/review/offline.log)，P1 验收器拒绝 24 个反例，工程验收器拒绝 23 个反例。270 件板端原件、65 件接收文件及 3 件调度文件合计 338 件，[完整性清单](../../../../output/data/topic11-jetson-supplement-r2/20261215T074500Z-topic11-r2/stage3-p1-retry/review/pilot.sha256)一致。[释放记录](../../../../output/data/topic11-jetson-supplement-r2/20261215T074500Z-topic11-r2/stage3-p1-retry/review/release.log)对应 16 次退出 0，控制端和板端无遗留锁。

本次实耗 442.812 秒，含前五次的 15 W 累计用时 2,295.794 秒，剩余 4,904.206 秒，约 81 分 44 秒。未切换 10 W，未派发 P2 或正式测量。
