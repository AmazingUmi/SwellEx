# 专题 11 第二轮阶段 3 · 15 W 整表复测验收

> **历史记录** · [C-08 任务书](../../tasks/C-08.md) · [阶段索引](../../reports/README.md) · [当时的原件](../../../../output/data/topic11-jetson-supplement-r2/20261215T074500Z-topic11-r2/stage3-p2-v2.4-20261216T074420Z/final-report.md) · [来源与摘要](../../reports/sources.csv)
> 本文保留当时的判定和建议。文中相对路径以原件为准，后续进度见[专题导航](../../README.md)。
> 指向当前代码或任务书的链接仅供定位。历史行号、版本与摘要以当时快照为准。

2026-12-16 · Jetson Orin NX Super · v2.4 · 试次 `20261216T075408Z-pilot-15W-84c6b110-6676`

**实机采集与独立验收通过，41 项均有实测。** 预热有了可用候选。两种后端均继续分测时延和功耗。1 Hz 回放的正增量仍未分辨。Bartlett 在本次退出后没有重现历史可用内存缺口，旧缺口的原因仍未查明。

[逐项账本](../../../../output/data/topic11-jetson-supplement-r2/20261215T074500Z-topic11-r2/stage3-p2-v2.4-20261216T074420Z/task_checklist.csv) · [历史及新增机时](../../../../output/data/topic11-jetson-supplement-r2/20261215T074500Z-topic11-r2/stage3-p2-v2.4-20261216T074420Z/history.csv) · [原始试次](../../../../output/data/topic11-jetson-supplement-r2/20261215T074500Z-topic11-r2/pilot/20261216T075408Z-pilot-15W-84c6b110-6676/) · [验收输入与纠错记录](#audit) · [交付摘要](../../../../output/data/topic11-jetson-supplement-r2/20261215T074500Z-topic11-r2/stage3-p2-v2.4-20261216T074420Z/delivery.sha256)

## 本次实际执行

- 批次 `20261215T074500Z-topic11-r2`。唯一[计划](../../../../output/data/topic11-jetson-supplement-r2/20261215T074500Z-topic11-r2/stage3-p2-v2.4-20261216T074420Z/verify_inputs/pilot-plan-15w-p2-v2.4.json)的 `plan_id` 为 `84c6b1105fad407151585233a2b26a702f98666c5a56aa0b463bf6cc9bcc5442`。以 Git `b72489fc3c320f5ca4d5975230f9c1c5e21a9586` 及[当前工作区改动](../../../../output/data/topic11-jetson-supplement-r2/20261215T074500Z-topic11-r2/stage3-p2-v2.4-20261216T074420Z/preflight/git.log)为准。相对离线终稿只增加交接文档。[预检说明](../../../../output/data/topic11-jetson-supplement-r2/20261215T074500Z-topic11-r2/stage3-p2-v2.4-20261216T074420Z/preflight/README.md)是签署前的历史记录，状态以本报告为准。
- 已核对[本人确认与计划](../../../../output/data/topic11-jetson-supplement-r2/20261215T074500Z-topic11-r2/stage3-p2-v2.4-20261216T074420Z/deploy/check-local.log)、[签署所依据的现场](../../../../output/data/topic11-jetson-supplement-r2/20261215T074500Z-topic11-r2/stage3-p2-v2.4-20261216T074420Z/preflight/device-state.log)和[派发前状态](../../../../output/data/topic11-jetson-supplement-r2/20261215T074500Z-topic11-r2/stage3-p2-v2.4-20261216T074420Z/deploy/launch-device.log)。普通查询为模式 2，CPU 0–3 各 1,420,800 kHz，GPU 上限 612 MHz、4 SM。默认和实际模板相同，CUDA 12.6、TensorRT 10.3.0、计算能力 8.7。新目录内 [66 份源码](../../../../output/data/topic11-jetson-supplement-r2/20261215T074500Z-topic11-r2/stage3-p2-v2.4-20261216T074420Z/deploy/board-verified.log)和 [13 份资产](../../../../output/data/topic11-jetson-supplement-r2/20261215T074500Z-topic11-r2/stage3-p2-v2.4-20261216T074420Z/deploy/assets-verified.log)均核对通过，实际部署后可用 180,862,431,232 字节。沿用已验证引擎，未重建。
- [唯一派发参数](../../../../output/data/topic11-jetson-supplement-r2/20261215T074500Z-topic11-r2/stage3-p2-v2.4-20261216T074420Z/dispatch/argv.txt)限定 `--profile pilot --mode 15W --stop-after-phase P2`。UTC 07:54:08 至 08:50:05，[退出码 0](../../../../output/data/topic11-jetson-supplement-r2/20261215T074500Z-topic11-r2/stage3-p2-v2.4-20261216T074420Z/dispatch/exit-code)。[试次材料](../../../../output/data/topic11-jetson-supplement-r2/20261215T074500Z-topic11-r2/pilot/20261216T075408Z-pilot-15W-84c6b110-6676/pilot_materials.json)记录 `status=PILOT`、`physical_pilot=true`、`formal_credential=false`。预期、派发、接收均为相同有序的 41 个唯一键，失败、跳过、未派发均为 0。无模拟、虚拟时钟或条件项。
- [机时复核](../../../../output/data/topic11-jetson-supplement-r2/20261215T074500Z-topic11-r2/stage3-p2-v2.4-20261216T074420Z/review/closeout/summary.json)按调度器单调时钟记账。旧七次含失败和标定合计 4,469.575 秒，本次 3,356.958 秒，累计 7,826.533 秒。P0 七项、P1 九项、P2 二十五项的任务回包分别合计 201.634、268.586、2,810.133 秒，其余 76.606 秒为总时长与各回包之差，含探测、通信等，未另加到总账。累计无硬上限，全部单项时限及冷却保护保留。
- [28 次现场抽查](../../../../output/data/topic11-jetson-supplement-r2/20261215T074500Z-topic11-r2/stage3-p2-v2.4-20261216T074420Z/review/monitor.csv)核对 boot ID、进程 PID、启动时钟、温度、空间和 OOM。每次均与对应设备锁及其[释放记录](../../../../output/data/topic11-jetson-supplement-r2/20261215T074500Z-topic11-r2/stage3-p2-v2.4-20261216T074420Z/review/release.log)一致。41 个任务的设备锁均正常释放，本次[控制锁记录](../../../../output/data/topic11-jetson-supplement-r2/20261215T074500Z-topic11-r2/stage3-p2-v2.4-20261216T074420Z/verify_inputs/locks/)齐全。[结束现场](../../../../output/data/topic11-jetson-supplement-r2/20261215T074500Z-topic11-r2/stage3-p2-v2.4-20261216T074420Z/review/postflight.log)仍为 15 W、4 SM，无活动测量锁、残留测量进程或新增 OOM。抽查不能替代连续温度轨迹。
- 全批 82 个边界相对第一项前的交换空间最大净增为 0 MiB，末端净增 −0.25 MiB，无累计告警。12 项有 38 条独立有效连续轨迹，逐条按首个有效 SwapFree 减最低值复算，最大峰增 0 MiB。其余 29 项仅凭边界不能推断峰值。严格大于 1 MiB 才触发对应连续轨迹硬停或累计边界告警。无单项超时、冷却超时、脉冲门禁失败或停止项。

## 四项判定

### 1. Bartlett 退出后没有重现旧缺口

第 41 项仍用整表。子进程退出码 0，温升 0.781 °C，交换空间净增 0 MiB。即时 `MemAvailable` 较启动前**增加 65.004 MiB**，降幅为负，未触发 32 MiB 标记或 40 MiB 告警。原始判定 `recovered=true`、`pause_next_round=false`。两端都没有进程 RSS 基线，不能据此认定 RSS 恢复。[即时复查](../../../../output/data/topic11-jetson-supplement-r2/20261215T074500Z-topic11-r2/pilot/20261216T075408Z-pilot-15W-84c6b110-6676/tasks/15W__P2__memory_startup__bartlett_Q3_fixed__gpu_native__r1/post_exit_recovery.json)

[父进程原件](../../../../output/data/topic11-jetson-supplement-r2/20261215T074500Z-topic11-r2/pilot/20261216T075408Z-pilot-15W-84c6b110-6676/board_raw/15W__P2__memory_startup__bartlett_Q3_fixed__gpu_native__r1/_raw_work/)含启动前 1 份、首次补采起 0、1、2、5、10、20、30、45、60、90、120 秒共 11 份快照。首尾包围 2,489 笔父端采样，偏离计划最多 0.0301 秒。0 秒指首次补采，距父端最后一次读取结束约 1.644 秒。补采独立于即时判定。下表为相对启动前的变化，单位 MiB，正号表示增加。

| 时点 | 可用内存 | 空闲内存 | Cached | 匿名页 | Slab | SwapFree |
|---|---:|---:|---:|---:|---:|---:|
| 首次补采 | +65.004 | +2,104.270 | −2,073.551 | +2.449 | −5.633 | 0 |
| 120 秒 | +57.742 | +2,096.453 | −2,073.293 | +0.199 | −5.660 | 0 |

[分时变化](../../../../output/data/topic11-jetson-supplement-r2/20261215T074500Z-topic11-r2/stage3-p2-v2.4-20261216T074420Z/review/results/memory/system_changes.csv)显示 11 次补采的可用内存均高于基线，120 秒比首次低 7.262 MiB。任务外层两端增加 53.711 MiB，观察时点不同，不能替代即时复查。文件页活动与非活动列表合计减少 2,084.289 MiB，`pgsteal_file` 增 73,148，`pgsteal_anon`、`pswpout` 各增 37，`pswpin` 和 OOM 均无增量。交换空间净占用不变仍可伴随换出活动。

[独立交叉计算](../../../../output/data/topic11-jetson-supplement-r2/20261215T074500Z-topic11-r2/stage3-p2-v2.4-20261216T074420Z/review/closeout/memory.json)支持文件缓存减少和空闲内存增加同时发生。用可用内存变化减去空闲内存、文件页列表与可回收内核内存的变化，0 秒和 120 秒均余 +50.738 MiB 未由此简化对照解释。该差量不是内核精确恒等式，也不能认定为驱动占用。文件页列表与 Cached 重叠，计数变化不直接折算成缓存损失。无分进程归属证据。[旧试次 5107](C-06-report-p2.md)即时下降 1,700.129 MiB 的原因仍未归因。两次启动前系统状态不同，本轮只有一次整表运行，无法证明原因已消除、连续运行安全或 120 秒后的状态。

### 2. 三条预热轨迹均以至少 20 窗且满 5 秒为最短候选

| 轨迹 | 总窗数 | 跨度 s | 同期有效频率读数 | 实际舍弃窗数 | 可评价尾段 s |
|---|---:|---:|---:|---:|---:|
| LD 原生 GPU | 4,200 | 23.458 | 117 | 801 | 18.456 |
| LD TensorRT | 5,600 | 19.954 | 100 | 1,376 | 14.954 |
| 稀疏 CPK TensorRT | 1,400 | 20.603 | 103 | 335 | 15.593 |

[九个候选的分段复算](../../../../output/data/topic11-jetson-supplement-r2/20261215T074500Z-topic11-r2/stage3-p2-v2.4-20261216T074420Z/review/results/timing/report.md)均满足覆盖和稳定性门限。最短规则中的两个条件必须同时满足。20 窗且 5 秒与 100 窗且 5 秒在各自轨迹上舍弃了相同前缀，无法单独分辨两个窗数阈值的效果。每条仅一次启动，不能承诺其他工况同样稳定。

三条轨迹分别回绕 5、7、1 次，跨圈同窗预测一致。LD 使用[无跨窗状态的 1 秒前端](../../../../scripts/remote_workflow/jetson_pack/benchmark/streaming_frontends.py)，无需历史快拍。稀疏 CPK 的 Q3 环形前端在[回绕后的下一窗计时前重置并预填 15 快拍](../../../../scripts/remote_workflow/jetson_pack/benchmark/runner.py)。原件可核对窗序与间隙，无法拆出预填独占时长。

### 3. CPU1 和 TensorRT 均保留分测

[逐对数据与 95% t 区间](../../../../output/data/topic11-jetson-supplement-r2/20261215T074500Z-topic11-r2/stage3-p2-v2.4-20261216T074420Z/review/results/timing/report.md)覆盖每后端两对 A/A 和四对 AB、BA、BA、AB。按 100 × (B/A − 1) 算有符号变化，BA 仍以 A 为分母。各对起温差均在 3 °C 内。下列数据单位为 %。

| 后端与指标 | A/A 最大绝对差 | 四对均值 | 极值及 95% 区间合并范围 | 判定 |
|---|---:|---:|---:|---|
| CPU1 均值 | 2.669 | +0.782 | [−2.955, +4.518] | 基线噪声超容差，第 20 项 +4.285 |
| CPU1 P99 | 3.226 | +1.077 | [−2.352, +4.506] | 基线噪声超容差，第 20 项 +4.291 |
| TensorRT 均值 | 1.222 | +0.057 | [−0.730, +0.843] | 仅均值符合 |
| TensorRT P99 | 6.725 | +0.549 | [−1.499, +2.596] | 基线噪声超容差，第 22 项 +2.427 |

CPU1 的 B 段仅每 200 ms 采 VDD_IN，关闭 tegrastats，每段 600 窗。TensorRT 每段 200 窗，B 保留全量观测。单对出现超限，同时 A/A 本底已足以覆盖容差，无法把超限全归因于观测器。不扣平均开销，不把 CPU1 单轨结果外推至全量观测。

### 4. 1 Hz 回放正增量未分辨，功耗采样间隔留空

[十项总量、四种基线与相位复算](../../../../output/data/topic11-jetson-supplement-r2/20261215T074500Z-topic11-r2/stage3-p2-v2.4-20261216T074420Z/review/results/power/report.md)均从时间戳及 VDD_IN 原件积分，回放包含等待。下表为 mJ/周期，负值保留原符号。

| 项 | 间隔与遍次 | 总量 | 扣前 | 扣后 | 扣两侧均值 | 扣线性 |
|---|---|---:|---:|---:|---:|---:|
| 31 | 50 ms 第一遍 | 4935.299 | −12.178 | −8.536 | −10.357 | −10.498 |
| 32 | 97 ms 第一遍 | 4931.583 | −0.519 | +4.784 | +2.132 | +1.925 |
| 33 | 97 ms 移相 | 4926.879 | −6.264 | +0.409 | −2.928 | −3.187 |
| 34 | 50 ms 移相 | 4929.291 | −16.933 | −10.164 | −13.549 | −13.811 |

50 ms 两遍均为负，97 ms 每遍随基线选择跨零，扣两侧均值时两遍反号。四种基线合计范围为 −16.933 至 +4.784 mJ/周期。不能把负差解释成推理产生能量。筛查采用最小有符号差，非正值会自动无法超过正的电平台阶及抽稀阈值，不能据此推断负值绝对量低于仪器分辨率。

两类负载共五组移相的实测圆周分离均达到四分之一周期。十项均无漂移超过 0.1587 W。满载扣均值后为 +37.415 至 +39.406 mJ/窗，但第 36 项 97 ms 移相稳态 464 笔读数完全相同，满载整组仍未决。两组 `selected_interval_ms` 均为 `null`。脉冲标定选出的 20 ms 只用于 RSS。

## 其余验收与边界

[前缀复算](../../../../output/data/topic11-jetson-supplement-r2/20261215T074500Z-topic11-r2/stage3-p2-v2.4-20261216T074420Z/review/results/prefix/report.md)通过 16/16。静置 60.059 秒，空闲观测 30.334 秒。CPU 128 MiB 在选定 20 ms 间隔下最短脉冲命中 3/3，平台偏差最大 0.397%。50 ms 采样对 20 ms 脉冲无完整保持期读数，未选用。GPU 256 MiB 分配器计数命中 9/9，RSS 命中 0/9，二者不能互换。第 07 项 17 窗环形与冷算输入最大差 0 ULP。相对标签的最大绝对测距误差为 74.629 m，仅对应这组功能窗。第 15、16 项核对 64 查询及块长 16、32、64 各五组，未落盘查询张量，计数和摘要可比对，不能从张量重新散列或用块均值表示逐窗 P99。

[末四项启动复算](../../../../output/data/topic11-jetson-supplement-r2/20261215T074500Z-topic11-r2/stage3-p2-v2.4-20261216T074420Z/review/closeout/startup.csv)中，启动耗时从进程起点到首个标量。活动与收尾是预热后观察期内的两个区段。RSS 采样峰值为下界。

| 项 | 后端 | 启动至首输出 / 首窗 ms | 活动 / 收尾 s | 启动 RSS 采样峰值 / 稳态中位 MiB |
|---|---|---:|---:|---:|
| 38 | CPK full CPU4 | 3658.80 / 85.08 | 7.393 / 2.610 | 402.43 / 432.01 |
| 39 | CPK full TensorRT | 3840.35 / 125.63 | 0.739 / 9.266 | 511.88 / 654.40 |
| 40 | ACA CPU4 | 5958.93 / 1821.03 | 15.399 / <0.001 | 703.85 / 765.01 |
| 41 | Bartlett 原生 GPU | 37724.07 / 224.12 | 0.445 / 9.560 | 705.45 / 651.51 |

Bartlett 运行中系统可用内存最低 3,906.24 MiB，PyTorch CUDA 分配峰值 9,067.08 MiB。统一内存下，系统、RSS 和 CUDA 存在重叠，三者不得相加。ACA 的 9 个活动窗最短仍约 1.594 秒。P1 的 3,200 个 A/A 窗内无耗时达到 1 秒的窗口。这些样本不构成正式实时性验收。预测对照只核实同后端、同索引导出结果复现，不能代替真实测距精度评估。首轮 12 组 CPU4 时延波动和 12 项历史预测对比失败仍保留。

<a id="audit"></a>
## 验收输入与纠错记录

1. [板端摘要](../../../../output/data/topic11-jetson-supplement-r2/20261215T074500Z-topic11-r2/stage3-p2-v2.4-20261216T074420Z/review/board_raw.sha256)和[字节清单](../../../../output/data/topic11-jetson-supplement-r2/20261215T074500Z-topic11-r2/stage3-p2-v2.4-20261216T074420Z/review/board_raw.sizes)覆盖 1,052 份原件、38,452,781 字节，含 756 份 `_raw_work` 文件。加 214 份接收件及 3 份调度材料，共 [1,269 份](../../../../output/data/topic11-jetson-supplement-r2/20261215T074500Z-topic11-r2/stage3-p2-v2.4-20261216T074420Z/review/pilot.sha256)。[haiqin 输入清单](../../../../output/data/topic11-jetson-supplement-r2/20261215T074500Z-topic11-r2/stage3-p2-v2.4-20261216T074420Z/review/inputs.sha256)共 1,313 件，包含试次原件、初版复核工具及核验输入。冻结环境见[记录](../../../../output/data/topic11-jetson-supplement-r2/20261215T074500Z-topic11-r2/stage3-p2-v2.4-20261216T074420Z/deploy/hq-runtime.log)。
2. 独立复核者分别重算[前缀](../../../../output/data/topic11-jetson-supplement-r2/20261215T074500Z-topic11-r2/stage3-p2-v2.4-20261216T074420Z/acceptance/prefix/)、[时序与观测](../../../../output/data/topic11-jetson-supplement-r2/20261215T074500Z-topic11-r2/stage3-p2-v2.4-20261216T074420Z/acceptance/timing/)、[功耗](../../../../output/data/topic11-jetson-supplement-r2/20261215T074500Z-topic11-r2/stage3-p2-v2.4-20261216T074420Z/acceptance/power/)。主线程复核[账本](../../../../output/data/topic11-jetson-supplement-r2/20261215T074500Z-topic11-r2/stage3-p2-v2.4-20261216T074420Z/acceptance/ledger/)、[启动内存终版](../../../../output/data/topic11-jetson-supplement-r2/20261215T074500Z-topic11-r2/stage3-p2-v2.4-20261216T074420Z/acceptance/final/startup.py)和[退出轨迹](../../../../output/data/topic11-jetson-supplement-r2/20261215T074500Z-topic11-r2/stage3-p2-v2.4-20261216T074420Z/acceptance/memory/recovery.py)。复核者交换范围后独立比对时序与账本、功耗与前缀，另从父端记录单独复算[内存分项](../../../../output/data/topic11-jetson-supplement-r2/20261215T074500Z-topic11-r2/stage3-p2-v2.4-20261216T074420Z/acceptance/cross_memory/check.py)。数值验收均在 haiqin 上执行。复核脚本未调用被验程序的统计或判定函数。
3. [首次复核记录](../../../../output/data/topic11-jetson-supplement-r2/20261215T074500Z-topic11-r2/stage3-p2-v2.4-20261216T074420Z/review/results/exit-codes)中启动内存 4 项报 `r1.index`。我在适配旧校验器任务数时误把 R1 首窗 3602.5 秒改为 4102.5 秒。[原失败日志](../../../../output/data/topic11-jetson-supplement-r2/20261215T074500Z-topic11-r2/stage3-p2-v2.4-20261216T074420Z/review/results/memory.log)与[单行修正](../../../../output/data/topic11-jetson-supplement-r2/20261215T074500Z-topic11-r2/stage3-p2-v2.4-20261216T074420Z/review/startup.diff)均保留。对照原始轴后，终版逐轮核对 700 个索引，使用相同实机材料在 haiqin 离线复算，[4 项均通过](../../../../output/data/topic11-jetson-supplement-r2/20261215T074500Z-topic11-r2/stage3-p2-v2.4-20261216T074420Z/review/memory-final/result.json)。交叉检查另发现初版账本只遍历父端 JSONL，遗漏第 05 项 CSV 中的 27 条 CPU 轨迹。[终版合并脚本](../../../../output/data/topic11-jetson-supplement-r2/20261215T074500Z-topic11-r2/stage3-p2-v2.4-20261216T074420Z/acceptance/closeout/merge.py)按 PID 与启动时钟分开复算，逐条与前缀结果匹配。以上纠正均未改变计划、门限、测量程序或原始数据。
4. [最终账本](../../../../output/data/topic11-jetson-supplement-r2/20261215T074500Z-topic11-r2/stage3-p2-v2.4-20261216T074420Z/task_checklist.csv)的 `raw_path`、`received_path` 相对本报告所在目录，`peak_mib` 留空表示只有边界。启动内存复核以 [memory-final](../../../../output/data/topic11-jetson-supplement-r2/20261215T074500Z-topic11-r2/stage3-p2-v2.4-20261216T074420Z/review/memory-final/) 为准，退出复核另见[交叉结果](../../../../output/data/topic11-jetson-supplement-r2/20261215T074500Z-topic11-r2/stage3-p2-v2.4-20261216T074420Z/review/closeout/memory.json)。两台主机均保留本次独立目录 `stage3-p2-v2.4-20261216T074420Z`。板端位于 `/home/nvidia/cpk_edge_bench/r2/20261215T074500Z-topic11-r2/` 下，原件在其 `project/.r2_runner_state/20261215T074500Z-topic11-r2/pilot/20261216T075408Z-pilot-15W-84c6b110-6676/`。haiqin 位于 `/mnt/SDD/project/SwellEx_validation/topic11-r2/20261215T074500Z-topic11-r2/` 下。

**停点为阶段 3 的 15 W P2。** 建议保留上述预热候选、时延与功耗分测，功耗仅报告总量和有符号的基线敏感性。未进入 P3，未切换 10 W，未做分块专项、实机重跑、正式实验或 Git 提交与推送。
