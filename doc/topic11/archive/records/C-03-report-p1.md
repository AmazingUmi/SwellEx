# 专题 11 · 15 W 连续 P0 与 P1 实机验证

> **历史记录** · [C-03 任务书](../../tasks/C-03.md) · [阶段索引](../../reports/README.md) · [当时的原件](../../../../output/data/topic11-jetson-supplement-r2/20261215T074500Z-topic11-r2/stage3-p1/final-report.md) · [来源与摘要](../../reports/sources.csv)
> 本文保留当时的判定和建议。文中相对路径以原件为准，后续进度见[专题导航](../../README.md)。
> 指向当前代码或任务书的链接仅供定位。历史行号、版本与摘要以当时快照为准。

**整批 FAIL，停在第 13 项。** 2026 年 12 月 16 日 01:07:53 至 01:14:27（新加坡时间），试次 `20261215T170753Z-pilot-15W-4a8e0803-60a0`。16 项预期，13 项派发，12 项接收，1 项工程失败，3 项未派发。未重试，未进入 P2，未切换 10 W，未产生正式凭据。

[逐项清单](../../../../output/data/topic11-jetson-supplement-r2/20261215T074500Z-topic11-r2/stage3-p1/task_checklist.csv) · [执行清单](../../../../output/data/topic11-jetson-supplement-r2/20261215T074500Z-topic11-r2/stage3-p1/execution_manifest.json) · [调度材料](../../../../output/data/topic11-jetson-supplement-r2/20261215T074500Z-topic11-r2/pilot/20261215T170753Z-pilot-15W-4a8e0803-60a0/pilot_materials.json) · [任务表](../../../../output/data/topic11-jetson-supplement-r2/20261215T074500Z-topic11-r2/pilot/20261215T170753Z-pilot-15W-4a8e0803-60a0/pilot_expected.csv) · [板端原件](../../../../output/data/topic11-jetson-supplement-r2/20261215T074500Z-topic11-r2/pilot/20261215T170753Z-pilot-15W-4a8e0803-60a0/board_raw/)

## 首个失败与证据边界

第 13 项为稀疏 Q3 的 GPU 静态包装启动内存。任务运行 18.692 s，硬限 150 s。子进程 PID 32024 有握手、113 条阶段事件、50 次有限预测和最终 ACK。父进程 PID 32023 在审查外部采样时返回 `E_MEMORY_TRACE`，唯一内部失败码为 `SWAP_GROWTH`。父端退出码 1，调度器拒收并停止。核对[失败回包](../../../../output/data/topic11-jetson-supplement-r2/20261215T074500Z-topic11-r2/pilot/20261215T170753Z-pilot-15W-4a8e0803-60a0/board_raw/15W__P1__memory_startup__cpk_Q3_sparse__gpu_static__r1/pilot_result.json)、[握手和锁](../../../../output/data/topic11-jetson-supplement-r2/20261215T074500Z-topic11-r2/stage3-p1/acceptance/ledger/stop.json)及[独立故障核查](../../../../output/data/topic11-jetson-supplement-r2/20261215T074500Z-topic11-r2/stage3-p1/review/results/failure.json)。

[采样判据](../../../../scripts/remote_workflow/jetson_pack/measurement/memory_probe.py)取有效采样中首个系统 SwapFree 值减去区间最低值。程序报告 1,835,008 B（1.75 MiB），超出 1,048,576 B 门槛 786,432 B。该口径不能解释为净增或某进程占用。停派后[系统记录](../../../../output/data/topic11-jetson-supplement-r2/20261215T074500Z-topic11-r2/stage3-p1/review/release.log)显示六个 zram 交换设备。前一 CPU4 试次与事后读数都不能代替失败窗口。缺少证据支持 GPU 进程导致换页、显存耗尽、模型推理失败或 ACK 缺失。

[父端实现](../../../../scripts/remote_workflow/jetson_pack/benchmark/pilot_executors.py)在分析不通过时先抛错，未到采样表渲染与导出。第 13 项完整取回 10 件材料，完成标记仅封存失败结果。缺少父端 rss_trace.csv，无法独立重算 1.75 MiB、最低值时刻、峰值和稳态覆盖。工作进程自身的零采样行不能代替外部采样。仅作诊断的 50 次预测与 R1 三轮同后端最大差约 4.96 × 10⁻⁷ m，不恢复内存条目的资格。

## 三组独立验收

| 范围 | 裁决 | 证据 |
|---|---|---|
| 01–07 连续前缀 | 七项通过。空闲 151 点，均值 4.913506 W。17 次前向涉及 13 个不同窗口，计时端点最大差 0 ns，同机 502,656 个输入值最大 0 ULP | [P0 独立报告](../../../../output/data/topic11-jetson-supplement-r2/20261215T074500Z-topic11-r2/stage3-p1/acceptance/p0/report.md) · [复算](../../../../output/data/topic11-jetson-supplement-r2/20261215T074500Z-topic11-r2/stage3-p1/review/results/p0.json) |
| 08–11 A/A | CPU 单线程两组均值变化 −0.574%、+1.588%，P99 变化 −0.989%、+1.531%。TRT 两组均值变化 −0.303%、−0.412%，P99 变化 −0.689%、−0.329% | [P1 独立报告](../../../../output/data/topic11-jetson-supplement-r2/20261215T074500Z-topic11-r2/stage3-p1/acceptance/p1/report.md) · [复算](../../../../output/data/topic11-jetson-supplement-r2/20261215T074500Z-topic11-r2/stage3-p1/review/results/p1.json) |
| 12 CPU4 内存 | 首个标量 3.719 s，首窗 167.447 ms。启动采样最大值下界 393.656 MiB，稳态中位 424.926 MiB。活动约 5.002 s、等待约 5.004 s，各 250 个完整读数 | [CPU4 实件](../../../../output/data/topic11-jetson-supplement-r2/20261215T074500Z-topic11-r2/pilot/20261215T170753Z-pilot-15W-4a8e0803-60a0/tasks/15W__P1__memory_startup__cpk_Q3_sparse__cpu4__r1/memory_startup_row.json) |
| 13–16 | 13 拒收。14 TRT 内存和 15–16 两项固定 full 权重检索计时均未派发，无分辨率结论 | [故障核查](../../../../output/data/topic11-jetson-supplement-r2/20261215T074500Z-topic11-r2/stage3-p1/review/results/failure.json) |
| 全程身份及停止 | 调度和设备锁均释放，13 次板端释放记录对应 12 次退出 0 和末次退出 1。未见残留试跑进程。208 件板端原件和 51 件接收文件摘要相符 | [工程独立报告](../../../../output/data/topic11-jetson-supplement-r2/20261215T074500Z-topic11-r2/stage3-p1/acceptance/ledger/report.md) · [设备状态](../../../../output/data/topic11-jetson-supplement-r2/20261215T074500Z-topic11-r2/stage3-p1/review/after.log) |

A/A 两遍均关闭观察者，共 1,600 窗，未见单窗达到 1 s。配对自然波动在此次样本中未触及 2%。没有开启观察者的对照臂，不能主张开销小于 2% 或作硬实时保证。与[同后端 R1 三轮](../../../../output/data/topic11-jetson-supplement-r2/20261215T074500Z-topic11-r2/stage3-p1/review/results/crosscheck.json)逐索引核对已接收的 1,650 次预测，最大差约 5.00 × 10⁻⁷ m，只适用于所测样本。P1 复算的辅助字段 ru_maxrss_crosscheck_bytes 因取旧字段名为空，[封存检查](../../../../output/data/topic11-jetson-supplement-r2/20261215T074500Z-topic11-r2/stage3-p1/review/close.py)另核实原字段 ru_maxrss_crosscheck_only_bytes、工作进程及 VmHWM 均为 445,566,976 B。

## 执行、复现与后续限制

依据[更新计划](../../tasks/remediation.md#handoff)和[交接手册](../../../../output/data/topic11-jetson-supplement-r2/20261215T074500Z-topic11-r2/stage3-p0-closeout/handoff.md)。运行前复核同批同档手签、摘要和启动 ID，板型 Orin NX Super，15 W 模式 2，4 SM，CUDA 12.6，TRT 10.3.0。沿用提交 `b72489fc3c320f5ca4d5975230f9c1c5e21a9586`，在新目录 closeout 部署经核对的 60 件源码及 6 件真实资产，未重建引擎。[探针](../../../../output/data/topic11-jetson-supplement-r2/20261215T074500Z-topic11-r2/pilot/20261215T170753Z-pilot-15W-4a8e0803-60a0/probe_reply.json)和[完整性清单](../../../../output/data/topic11-jetson-supplement-r2/20261215T074500Z-topic11-r2/stage3-p1/review/pilot.sha256)可核对。

本次实耗 394.372008 s，历史三次 451.818847 s，累计 846.190855 s，15 W 上限 7,200 s，剩余 6,353.809145 s。含失败尝试，未用单项时间之和替代调度总时长。原件仍保留在板端，Mac 和 haiqin 同步 262 件并复核摘要。haiqin 的隔离目录为 `/mnt/SDD/project/SwellEx_validation/topic11-r2/20261215T074500Z-topic11-r2/stage3-p1`。[冻结环境](../../../../output/data/topic11-jetson-supplement-r2/20261215T074500Z-topic11-r2/stage3-p1/review/frozen.sh)与[复算调用](../../../../output/data/topic11-jetson-supplement-r2/20261215T074500Z-topic11-r2/stage3-p1/review/offline.sh)只读原件，复算输出须另存，P1 检查退出 1 表示整段拒收。[失败诊断脚本](../../../../output/data/topic11-jetson-supplement-r2/20261215T074500Z-topic11-r2/stage3-p1/review/failure.py)的两个输入依次为本次 pilot 目录与同批 r1_inputs/topic11-jetson-edge-summary/raw。

**不建议放行 P2。** 后续建议保留 1 MiB 门槛，先让失败路径在抛错前保存父端逐行采样、分析明细与摘要，对超限反例验证失败仍停派且可独立复算。此次未改变生产程序、计划及阈值。再上板须另行授权并核对有效手签，按现有 CLI 需要重新跑连续前缀，不能拼接历史成功项。
