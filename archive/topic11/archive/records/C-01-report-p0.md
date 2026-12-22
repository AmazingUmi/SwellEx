# 专题 11 第二轮 · 15 W P0 实机验证报告

> **历史记录** · [C-01 任务书](../../tasks/C-01.md) · [阶段索引](../../reports/README.md) · [当时的原件](../../../../output/data/topic11-jetson-supplement-r2/20261215T074500Z-topic11-r2/stage3-p0/final-report.md) · [来源与摘要](../../reports/sources.csv)
> 本文保留当时的判定和建议。文中相对路径以原件为准，后续进度见[专题导航](../../README.md)。

2026-12-15 UTC　｜　批次 `20261215T074500Z-topic11-r2`　｜　[证据索引](../../../../output/data/topic11-jetson-supplement-r2/20261215T074500Z-topic11-r2/stage3-p0/README.md)

**P0 PASS。** 第三次派发的 7 项均由独立脚本从实机原件复核通过。前两次失败分别停在探针和功能任务，原件及机时全部保留。CPU RSS 建议按 20 ms 采集。GPU 的 9 次 256 MiB 分配均被 CUDA 计数器记录，RSS 增量中位数却为 0 MiB。后续需分列进程、分配器和系统三类读数。**已停在 P0，等待作者审阅。**

## 1　目的与范围

验证原生动态调频下的功耗采集、独立进程内存测量、短脉冲可见性和单线程 CPK-Net 基础功能。下文“实测”指设备读数或事件，“复算”指从原件重新计算，“推断”与“未知”单列。主表均用第三次派发，第二次只作诊断和重复现象对照。P0 不支持完整部署性能、长期稳定性或论文正式验证结论。R1 严格判定仍为 FAIL，12 项 CPU4 CV 失败和 12 项历史 CSV 保真失败均保留，无豁免。

## 2　软件、源码与资产身份

- 接管时 main 为 `930b22c516e88d6a6e6bba0aad6579c198d17139`，R1 标签 topic11-round1-measured 指向 `c2e61c13a60f2d3b62149f76380a9fe599389515`。提交前 quick 运行 `20261215T142313Z-base-full-all-all-3a5ed638` 的源码摘要为 `687c3a5012518bf4519d964e8e164af73bb7f490370fe469173b7f72cde2121d`。[逐项比对](../../../../output/data/topic11-jetson-supplement-r2/20261215T074500Z-topic11-r2/stage3-p0/preflight/baseline_vs_head.json)确认与 HEAD 一致，核对期间两份已开始修改的文件另取 Git 对象复核。quick 仅覆盖提交基线。
- 本次使用未提交修复。第三次板端快照摘要为 `4ec52a23c10ea5c9903f80867b10412a54795ad281799cdae89dcc664ed6d83e`。板端 60 个文件和 haiqin 1,654 个文件分别按[板端清单](../../../../output/data/topic11-jetson-supplement-r2/20261215T074500Z-topic11-r2/stage3-p0/preflight/board.sha256)和[分析端清单](../../../../output/data/topic11-jetson-supplement-r2/20261215T074500Z-topic11-r2/stage3-p0/preflight/hq.sha256)核验。补丁、测试、环境锁、部署根目录和三次身份见[执行清单](../../../../output/data/topic11-jetson-supplement-r2/20261215T074500Z-topic11-r2/stage3-p0/execution_manifest.json)。计划 v2.1 的规范化 ID 为 `4a8e0803bffb1335cb4cf54793137c842228a7e5f4041653ac701d2f06b6fe3b`。
- 实测系统为 L4T 36.4.3、Python 3.10.12、CUDA 12.6、TensorRT 10.3.0、PyTorch 2.5.0a0+872d972e41.nv24.08。未装 JetPack 元包，精确版本未知。分析和绘图使用 haiqin 的 uv 冻结环境，离线运行，未同步依赖。
- 从板端已验签的 R1 文件解引用复制权重、压力切片、参考预测和资产清单至隔离目录，先 dry-run，数据和权重无需经 Mac 中转。权重 2,595,063 字节，SHA256 为 `f7ab82971f67176729283a64b974d7e01979dd2b3d072c3ec4aa1288bafc9f3a`。实测压力 21 × 1,062,000、float64、178,416,128 字节，SHA256 为 `21ec463d34db372e07e7a1d95561bf703e926abcf86e940134c37a8a79e8974f`。[资产表](../../../../output/data/topic11-jetson-supplement-r2/20261215T074500Z-topic11-r2/stage3-p0/preflight/asset-list.json)含 haiqin 侧 HDF5 和各文件原路径。[签名核验](../../../../output/data/topic11-jetson-supplement-r2/20261215T074500Z-topic11-r2/stage3-p0/preflight/signature.log)确认测试 HDF5 形状为 700 × 231 × 64 × 2，模型输入为 2 × 231 × 64，逐样本归一化关闭。未构建引擎、训练或再生成数据集。

## 3　硬件和档位

**实测。** Mac 通过 Tailscale 新会话核对 HQserver 和 nvidia-desktop。普通 nvpmodel -q 返回 15 W、ID 2，系统默认与生效配置均匹配 nvpmodel_p3767_0000_super.conf。在线 CPU 0–3 逐核上限 1,420,800 kHz，GPU 上限 612 MHz，TPC_PG_MASK 为 252，独立短命 CUDA 进程读到 4 SM。CPU 为 schedutil，GPU 为 nvhost_podgov。EMC 模板为 -1，实际 EMC 频率未知。作者确认绑定的[状态原件](../../../../output/data/topic11-jetson-supplement-r2/20261215T074500Z-topic11-r2/stage3-p0/hardware/device_state.txt)摘要为 `dbe699b4fd9895691e6cfc1af779bd15d9381b340c5493e0ba2f97f167a63ca2`，确认通过程序校验。

[环境记录](../../../../output/data/topic11-jetson-supplement-r2/20261215T074500Z-topic11-r2/stage3-p0/hardware/hardware_check.md)列出指纹、内存、散热和负载。第三次探针对应同一 boot_id，运行库、设备、输入、权重及参考摘要均与修复后预检相符。[结束检查](../../../../output/data/topic11-jetson-supplement-r2/20261215T074500Z-topic11-r2/stage3-p0/preflight/after_3.log)仍为 15 W，结温 52.187 °C，根分区可用 171 GiB，未见测量进程残留。未变更模式、风扇、频率、系统配置或驱动。

## 4　实际流程和七项任务

主控核对帮助、计划、历史材料及锁，部署后核验作者确认，通过公共入口 verification 指定 pilot、15W 和 P0。未启用条件任务。采集中仅由调度器操作板端，结束后另行按摘要回收。下表列第三次板端返回耗时，各项都在上限内。[完整任务 ID 和原件路径](../../../../output/data/topic11-jetson-supplement-r2/20261215T074500Z-topic11-r2/stage3-p0/goal/task_checklist.csv)与[派发材料](../../../../output/data/topic11-jetson-supplement-r2/20261215T074500Z-topic11-r2/pilot/20261215T150458Z-pilot-15W-4a8e0803-c15f/pilot_materials.json)可逐项核对。

| 序号 | 内容 | 计划估计 / 上限（s） | 板端（s） | 独立结论 | 核心证据 |
|---|---|---:|---:|---|---|
| 01 | 硬件与空闲 | 150 / 300 | 105.120 | PASS | 4 SM，151 次读数 |
| 02 | CPU 空壳 | 35 / 90 | 13.987 | PASS | CUDA 已屏蔽，626 行 |
| 03 | CUDA 空壳 | 35 / 90 | 14.337 | PASS | 真实 CUDA 初始化，643 行 |
| 04 | TensorRT 空壳 | 35 / 90 | 11.106 | PASS | Runtime 持续存活，509 行 |
| 05 | CPU 128 MiB | 93 / 240 | 33.370 | PASS | 27 次，选定 20 ms |
| 06 | GPU 256 MiB | 91 / 240 | 14.871 | PASS | 9 次，CUDA 增量全部准确 |
| 07 | CPK Q3 cpu1 | 41 / 120 | 6.458 | PASS | 17 次有限预测，前端 0 ULP |

## 5　空闲功耗与 INA3221

**实测。** 静置 60.054943 s 后记录 151 次，首末跨度 30.000054 s。INA3221 三路依次为 VDD_IN、VDD_CPU_GPU_CV、VDD_SOC。驱动字段 update_interval=1、samples=512。结温 51.312–51.718 °C，风扇 1,419–1,548 rpm，在线核最高实时频率 729.6–1,420.8 MHz，GPU 为 306 MHz。静置和空闲分别收到 289、146 条可解析 tegrastats 记录。

**复算。** 150 个间隔的均值 200.0004 ms，P5/P50/P95 为 199.9659/200.0003/200.0457 ms，无漏采。按 mV × mA ÷ 10⁶ 逐行重算 VDD_IN，均值 4.914114 W，样本标准差 0.017997 W，P5/P50/P95 为 4.910400/4.912384/4.912384 W，范围 4.910400–5.068800 W，极差 0.158400 W。后半段均值比前半段低 0.004114 W。仅有 3 个功率值，最小正间距 0.001984 W，连续相同 132/150（88%）。

**未知。** 请求的 200 ms 和实测读间隔只能说明读取节奏。离散与重复可能同时受量化、平均及负载影响，现有证据无法确定芯片刷新周期、真实平均次数、仪器分辨率或长期漂移。[统计口径](../../../../output/data/topic11-jetson-supplement-r2/20261215T074500Z-topic11-r2/stage3-p0/hardware/idle_metrics.md)与[分段统计](../../../../output/data/topic11-jetson-supplement-r2/20261215T074500Z-topic11-r2/stage3-p0/hardware/idle_power_analysis.csv)保留全部通道。

![空闲功耗、结温与采样间隔](../../../../output/data/topic11-jetson-supplement-r2/20261215T074500Z-topic11-r2/stage3-p0/hardware/idle_power_temperature.png)

## 6　三种空壳的内存成本

**实测与复算。** 三个子进程分别核对 PID、start_ticks、握手、末次读取确认和退出码 0。均按 20 ms 请求，每组观察期内 500 次采样。启动到就绪含启动开销，导入段含框架检查，设备阶段单列。CPU 未启用 CUDA，CUDA 未回退，TensorRT 初始化 Runtime，未反序列化引擎。

| 空壳 | 启动到就绪 / 导入段 / 设备段（ms） | 观察（s） | 启动峰值 RSS / 观察期中位 RSS / 末读 VmHWM（MiB） |
|---|---:|---:|---:|
| CPU | 3027.96 / 2479.20 / 不适用 | 10.010 | 347.359 / 347.641 / 347.641 |
| PyTorch CUDA | 3370.47 / 2480.13 / 15.66 | 10.010 | 373.383 / 373.383 / 373.395 |
| TensorRT | 689.15 / 68.82 / 72.71 | 10.009 | 98.074 / 100.008 / 100.008 |

CUDA 空壳 PyTorch 分配与保留峰值均为 0 MiB，驱动和上下文占用无法由此确定。TRT 引擎上下文内存未测。单次空壳只提供启动背景，不支持相减得到模型净内存，也不证明稳定性。详见[进程与采样表](../../../../output/data/topic11-jetson-supplement-r2/20261215T074500Z-topic11-r2/stage3-p0/memory/shell_comparison.csv)。

![独立进程的 RSS 和高水位](../../../../output/data/topic11-jetson-supplement-r2/20261215T074500Z-topic11-r2/stage3-p0/memory/shell_memory.png)

## 7　CPU 128 MiB 脉冲标定

**复算。** 逐页写入，每组 3 次。用分配前 RSS 中位数作基线，驻留峰值增量达到目标 80% 计检出，以驻留中位增量算偏差。表格为检出数与最大绝对增量偏差，峰值误差在本批有观测的格中与之相同。

| 采样间隔 ↓ / 保持时间 → | 20 ms | 50 ms | 200 ms |
|---|---|---|---|
| 10 ms | 3/3，0.397% | 3/3，0.397% | 3/3，0.397% |
| 20 ms | 3/3，0.397% | 3/3，0.397% | 3/3，0.397% |
| 50 ms | 0/3，误差缺测 | 3/3，0.397% | 3/3，0.397% |

选 **20 ms**。最短脉冲三次各有 1 个驻留读数，增量均为 128.5078125 MiB，偏差 0.39673%，空白极差均为 0 MiB。符合 3/3、偏差及空白波动均不超过 5% 的门槛。10 ms 也合格，20 ms 为合格者中最长周期，按计划减少读取次数。50 ms 的漏检全部保留。第二次也得到同一选择。单点覆盖对相位和负载敏感，尚不能保证任意 20 ms 瞬态都能捕获。[逐次记录](../../../../output/data/topic11-jetson-supplement-r2/20261215T074500Z-topic11-r2/stage3-p0/memory/cpu_pulse_analysis.csv)列出实际保持、分配、释放、采样与峰值，[矩阵](../../../../output/data/topic11-jetson-supplement-r2/20261215T074500Z-topic11-r2/stage3-p0/memory/cpu_pulse_matrix.csv)保留缺测。

![CPU 检出率与有读数时的增量偏差](../../../../output/data/topic11-jetson-supplement-r2/20261215T074500Z-topic11-r2/stage3-p0/memory/cpu_pulse_matrix.png)

## 8　GPU 256 MiB 脉冲与统一内存

按计划以 10 ms 采样，20、50、200 ms 各 3 次，保留逐次分配前后各 500 ms 空白、真实写入、同步与释放事件。结论以[分阶段数据](../../../../output/data/topic11-jetson-supplement-r2/20261215T074500Z-topic11-r2/stage3-p0/memory/gpu_phase_visibility.csv)、[逐次计数](../../../../output/data/topic11-jetson-supplement-r2/20261215T074500Z-topic11-r2/stage3-p0/memory/gpu_pulse_analysis.csv)和[可见性分析](../../../../output/data/topic11-jetson-supplement-r2/20261215T074500Z-topic11-r2/stage3-p0/memory/uma_visibility.md)为依据。

1. **分配器实测。** 9/9 次驻留时 allocated、reserved 和本次重置后的两个峰值均为 256 MiB。当前分配从 0 增至 256 MiB。峰值保留历史最高记录，不能据其释放后的值断定张量仍存活。
2. **进程复算。** 驻留段 RSS 中位数相对分配前的增量跨次中位数为 0，范围 0–19.754 MiB。按 CPU 同量级尺度作描述性对照，0/9 达到 80%。第一次 VmHWM 前、中、后为 388.348、408.102、408.387 MiB，末次为 408.645 MiB。累计高水位不随一次释放归零。
3. **系统复算。** MemAvailable 下降中位数为 0，范围 0–27.547 MiB，释放后相对分配前变化为 −27.688 至 +0.023 MiB。第二次派发对应的下降中位数为 0.246 MiB，最大达 211.902 MiB，RSS 增量中位数仍为 0。系统指标存在跨次波动，无法稳定归因于单个张量。
4. **短峰复算。** 20 ms 组 3/3 有完整落在驻留期内的外部读取，CUDA 峰值均为 256 MiB，RSS 峰值增量中位数仍为 0。外部采样覆盖时段，未可靠恢复分配幅度。同步的分配器峰值可检出这组短峰。
5. **释放实测。** 删除张量后 allocated 回到 0，reserved 仍为 256 MiB。释放本进程未用的 CUDA 缓存后 reserved 回到 0。前一阶段释放活跃张量，后一阶段归还分配器缓存，没有清理系统缓存。
6. **推断与建议。** 本机本负载的证据足以否定用 RSS 可靠替代 CUDA 分配量。物理页驻留、共享与记账机制尚未直接测定。独立报告进程 RSS、VmHWM，CUDA 两项当前值及两项峰值，MemAvailable 作系统背景，TRT 另需运行时可见的指标。禁止把 RSS 和 CUDA allocated 相加。

![九次 GPU 脉冲的驻留变化和释放状态](../../../../output/data/topic11-jetson-supplement-r2/20261215T074500Z-topic11-r2/stage3-p0/memory/gpu_visibility.png)

## 9　CPK-Net 功能与数值正确性

**实测。** cpk_Q3_sparse、cpu1、真实压力和权重。依次运行 0、1、2、57、698、699、0，再从 0 到 9。首窗预填，连续窗滑动，跳窗重建，699 回绕到 0，重复 0 重新构建。17 次前向覆盖 13 个不同窗，输出全部有限。[逐窗记录](../../../../output/data/topic11-jetson-supplement-r2/20261215T074500Z-topic11-r2/stage3-p0/functional/functional_windows.csv)保留操作、时刻、预测与参考值。

**复算。** 逐元素对比实际推理前端输入与同机独立冷算数组，最大 0 ULP，阈值 1 ULP。对齐 R1 同档 cpu1 三轮已保存输出，最大绝对差为 4.73141304 × 10⁻⁷ m，比较受 CSV 精度限制。与测试参考距离相比，最大绝对测距误差为 74.6285 m，出现在窗 698。前端一致性、跨轮输出差和真实测距误差是三个独立问题。窗口重复且刻意包含边界，不能估计全程精度。[功能报告](../../../../output/data/topic11-jetson-supplement-r2/20261215T074500Z-topic11-r2/stage3-p0/functional/functional_check.md)仅使用历史 700 窗记录作只读对照，未重跑完整推理。

## 10　异常、修复、重试与原件

- 上板前发现采集链缺少计划要求的 tegrastats、部分硬件字段与缺测处理不完整、TRT Runtime 过早释放、CPU 身份字段丢失、GPU 逐次空白期不完整、实际 17 窗输入缺乏可独立复算的对照。按原计划补齐并增加回归。注册表启动还需读取 16 份模块声明，补入所需源码，未启用额外模型。首次打印整个 CUDA 属性对象报解码异常，改为独立进程直读所需属性。[问题台账](../../../../output/data/topic11-jetson-supplement-r2/20261215T074500Z-topic11-r2/stage3-p0/goal/issue_ledger.csv)逐条给出证据。
- **第一次 FAIL。** [派发日志](../../../../output/data/topic11-jetson-supplement-r2/20261215T074500Z-topic11-r2/pilot/20261215T145520Z-pilot-15W-4a8e0803-8a64/pilot_materials.json)记录板端探针报 PASS、主控拒绝，未发出任务。首次探针完整载荷没有随失败材料保存。[事后同机复现](../../../../output/data/topic11-jetson-supplement-r2/20261215T074500Z-topic11-r2/stage3-p0/preflight/probe_diagnostic1.json)及[离线回放](../../../../output/data/topic11-jetson-supplement-r2/20261215T074500Z-topic11-r2/stage3-p0/preflight/offline_replay.log)表明，离线 CPU 4–7 的 1,984,000 kHz 被混入在线核上限。修复仅按在线集汇总，保留全部明细和逐核门禁。修复后探针与两次派发一致支持该诊断。
- **第二次 FAIL。** 前六项接收，第七项保留在[板端原件](../../../../output/data/topic11-jetson-supplement-r2/20261215T074500Z-topic11-r2/pilot/20261215T145815Z-pilot-15W-4a8e0803-5f52/board_raw/)，未补写接收目录。[独立诊断](../../../../output/data/topic11-jetson-supplement-r2/20261215T074500Z-topic11-r2/stage3-p0/attempts/02/diagnosis/independent_acceptance_report.md)及[逐窗分解](../../../../output/data/topic11-jetson-supplement-r2/20261215T074500Z-topic11-r2/stage3-p0/preflight/timing_2.log)显示阶段和加间隙与 wall 相同，但首尾重复读钟使 13/17 窗外部跨度偏差超过 2,100 ns，最大 4,000 ns。核对两种时钟均为 CLOCK_MONOTONIC 后，仅 P0 功能计时启用同源边界单次读取。第三次[逐窗复算](../../../../output/data/topic11-jetson-supplement-r2/20261215T074500Z-topic11-r2/stage3-p0/preflight/timing_3.log)全部为 0 ns，未调整阈值。
- 两个派发根因各修复并重试一次。公共入口按阶段前缀派发，修复后均复核预算和确认有效性，完整重跑 P0。haiqin 三轮针对性回归分别通过 [175](../../../../output/data/topic11-jetson-supplement-r2/20261215T074500Z-topic11-r2/stage3-p0/preflight/regression1.log)、[176](../../../../output/data/topic11-jetson-supplement-r2/20261215T074500Z-topic11-r2/stage3-p0/preflight/regression2.log)、[225](../../../../output/data/topic11-jetson-supplement-r2/20261215T074500Z-topic11-r2/stage3-p0/preflight/regression3.log) 项，集合重叠，不相加。第三次使用[板端核验](../../../../output/data/topic11-jetson-supplement-r2/20261215T074500Z-topic11-r2/stage3-p0/preflight/board_timer_verified.log)及[分析端核验](../../../../output/data/topic11-jetson-supplement-r2/20261215T074500Z-topic11-r2/stage3-p0/preflight/hq_timer_verified.log)对应的快照。原计划和科学门槛保持不变。
- 图件初审发现共用纵轴过早固定，截去 CUDA 稳态轨迹。调整绘图顺序后在 haiqin 读原件重绘，两次派发的复算表、分析正文和其余内存图均与原版逐字节一致。四幅交付图已核对坐标、图例、单位、缺测与边界。

## 11　机时和剩余预算

| 派发（UTC） | 结果 | 本次扣时（s） | 累计（s） |
|---|---|---:|---:|
| 14:55:20–14:55:32 | FAIL，未发任务 | 11.907 | 11.907 |
| 14:58:15–15:01:55 | FAIL，末项拒收 | 219.928 | 231.835 |
| 15:04:58–15:08:38 | PILOT，7 项接收 | 219.984 | 451.819 |

**复算。** 15 W 整档上限 7,200 s，余 **6,748.181 s**。按公共调度器实际耗时累计，包括连接、探测和传输，未重置。第三次板端七项返回时长合计 199.249 s。原估计 480 s 仅用于排期。部署、等待确认和离线分析另计，剩余额度不构成后续执行授权。

## 12　独立对抗性验收

独立验收组未参与生产代码或原始测量。[独立脚本](../../../../output/data/topic11-jetson-supplement-r2/20261215T074500Z-topic11-r2/stage3-p0/acceptance/independent.py)直接读取计划、CSV、JSON、JSONL、原始数组和握手记录，未导入生产统计与判定函数。逐项核对计划身份、实际参数、目录集合、文件类型、摘要、时间顺序、进程、采集覆盖、累计及单项预算。未发现模拟回退、漏项、越权任务或重复身份。空材料返回 BLOCKED，第二次缺少正式接收件仍判 FAIL，第三次原件满足全部七项。

第二、三次各回收 136 份板端文件，分别与[第二次清单](../../../../output/data/topic11-jetson-supplement-r2/20261215T074500Z-topic11-r2/stage3-p0/preflight/after_2.sha256)和[第三次清单](../../../../output/data/topic11-jetson-supplement-r2/20261215T074500Z-topic11-r2/stage3-p0/preflight/after_3.sha256)核对。第三次另核对 haiqin 副本。详见[独立报告](../../../../output/data/topic11-jetson-supplement-r2/20261215T074500Z-topic11-r2/stage3-p0/acceptance/independent_acceptance_report.md)、[逐项复核表](../../../../output/data/topic11-jetson-supplement-r2/20261215T074500Z-topic11-r2/stage3-p0/acceptance/acceptance_checklist.json)和[复算日志](../../../../output/data/topic11-jetson-supplement-r2/20261215T074500Z-topic11-r2/stage3-p0/goal/analysis_attempt3.log)。程序材料为 PILOT，未签发正式凭据。

## 13　可采用的参数

CPU 进程 RSS 建议 20 ms，按 PID 与 start_ticks 隔离并保留末读。GPU 脉冲的外部观察沿用 10 ms，同时在同步边界读取分配器当前值和重置后的峰值。空闲监测可沿用 200 ms 请求周期、60 s 静置与 30 s 记录，保留实际时间戳。后续计划如另有规定，以对应冻结任务为准。实际模型的观察开销尚待量化。

## 14　对论文测量定义的影响

内存按运行时、进程生命阶段和计量来源分列，分别注明启动峰值、稳态分布、进程高水位、活跃张量与缓存。未测的引擎指标标记缺测。功耗以 VDD_IN 表示板级输入，勿与子通道重复求和。后续能耗按真实时间积分，保留总量、前后空闲基线、漂移和扣基线增量。单次空闲均值不能替代负载能耗，88% 的重复读数提示需核验低占空比增量的可辨识性。

## 15　P1 条件与停点

**建议作者审阅后另行授权 15 W P1。** P0 基础条件满足，下一阶段应优先检验观察开销与真实启动峰值。当前公共入口仅支持从 P0 起的连续前缀，后续若批准到 P1 会重跑 P0，须重新核算前缀成本，保留三次历史扣时，重验设备、源码、P1 资产及作者确认有效性。参见[操作手册](../../../../output/data/topic11-jetson-supplement-r2/20261215T074500Z-topic11-r2/stage2-recheck/pilot/stage3_operator_manual.md)。本批未执行 P1、P2、P3、条件任务、10 W 或正式实验。已停止并等待审阅。
