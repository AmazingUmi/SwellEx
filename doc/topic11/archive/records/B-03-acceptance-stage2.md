# 专题 11 第二轮整改 · H 组独立离线验收

> **历史记录** · [B-03 任务书](../../tasks/B-03.md) · [验收索引](../../acceptance/README.md) · [当时的原件](../../../../output/data/topic11-jetson-supplement-r2/20261215T074500Z-topic11-r2/stage2-recheck/acceptance/independent_acceptance_report.md) · [来源与摘要](../../reports/sources.csv)
> 本文保留当时的判定和建议。文中相对路径以原件为准，后续进度见[专题导航](../../README.md)。

**结论为 PASS，限阶段 2 软件和离线证据。** H 组没有参与生产实现。最终 110 个异常或拒绝场景、2 个阳性对照通过，所测范围内未留下离线 P0 或 P1 阻断项。上一轮实验的严格科学结论仍为 FAIL。本文不构成上板、切档或正式实验授权。官方 quick、受保护树终检由主线程单独报告。

本轮按当前计划 `4a8e0803bffb1335cb4cf54793137c842228a7e5f4041653ac701d2f06b6fe3b` 核查。源码散列、逐案位置和验收时间见 [acceptance_checklist.json](../../../../output/data/topic11-jetson-supplement-r2/20261215T074500Z-topic11-r2/stage2-recheck/acceptance/acceptance_checklist.json)。H 组只在本机运行标准库脚本和隔离子进程，使用临时模拟记录，未连接 Jetson，也未登录 haiqin。下面的 Linux 数据来自主线程同步回的实测与适配器目录，H 组独立读取、重算。

## 1. 直接执行的反例

| 编号 | 检查方法与判定 |
| --- | --- |
| H001–H012 | 用临时无效引擎文件校验缺失、显式选择与自动选择的摘要。模拟凭据跨域、跨档、缺 V7、源码漂移均拒绝。破坏已完成记录后拒绝续跑。F04e 的无关缺件错误不能算目标命中。空结果回收不能报成功。 |
| H013–H022 | 直接在本机子进程执行生产 V7 脚本。700 行已知预测构造出 125 m MAE，两个 4 ms 窗配 3 W 负载与 1 W 空闲，分别得到 12、8 mJ/窗。变更档位、Q3 跳窗或 ULP、计时、空闲、功率、预测和演练状态均被拒绝。更新预测哈希后仍由 MAE 复算拦截。 |
| H023–H031 | 直接调用正式结果审计函数，使用临时 TEST_ONLY 标识和单窗正对照。拒绝缺原件、缺封印、缺环境、模拟冒充、验证身份漂移、均值不符。重算全部摘要后仍能拦截 4 ms 总窗配 800 ms 阶段及 4 ms 墙钟配 0.1 ms 时间戳间隔。 |
| H032–H040 | 本机真实子进程在 2 ms 剩余预算下由父进程终止，留下 TIMEOUT 和测量退出码 124。另由模拟设备注入 P0 失败、超时、预算耗尽、121 s 冷却、Bartlett 恢复失败、子进程 137、探针缺状态或模板漂移，逐案核查调度次数为 0 或 1。 |
| H041–H074 | 通过生产 Pilot 入口生成临时夹具，先要求原件合格，再逐项破坏。文件仍存在时更新原件摘要，以区分结构或语义失败与普通哈希失败。覆盖格式、缺件、重复或乱序、模式与计划、校准脉冲、功能窗、AB 顺序、1 Hz、内存预测、检索块、功耗边界和阶段耗时。 |
| H075–H092 | 正式环境拒绝虚拟时钟与自定义时钟。15 W、10 W 各自核对档号、在线核、频率上限、SM 与状态。检查引擎来源记录的哈希、大小、缺哈希。原子发布拒绝格式错配和克隆，损坏已发布成员能被复读发现。 |
| H093–H104 | 在临时目录调用真实分档预算入口，以关闭外部进程的本地传输替身记录探针数与派发上限。15 W 前后两个不同计划消耗 7100 s 和失败的 95 s，另有 10 W 用满 5400 s。剩余的 5 s 同时传给任务预算和单次超时，再失败一次后，下一次 15 W 启动在探针之前被拦截。缺记录、无效 JSON、未重签、重签后计时自相矛盾、错档、跨轮、模拟、布尔时长或负时长均在探针前拒绝。 |
| H105–H112 | 本机子进程直接复测 V7。保持最大 ULP 为 1，单行分别注入 −1、0.5、布尔值，另将摘要换成浮点值 1.0，均命中 Q3 ULP 拒绝。工作段和空闲段各试 0 W、−1 W，逐个断言命中对应 VDD_IN 非正值错误。空闲段同时调整另一点使均值维持 1 W，排除仅靠均值差异拒绝。 |

执行详见 [h_lab.py](../../../../output/data/topic11-jetson-supplement-r2/20261215T074500Z-topic11-r2/stage2-recheck/acceptance/h_lab.py)、[h_budget.py](../../../../output/data/topic11-jetson-supplement-r2/20261215T074500Z-topic11-r2/stage2-recheck/acceptance/h_budget.py) 与 [h_mutations.json](../../../../output/data/topic11-jetson-supplement-r2/20261215T074500Z-topic11-r2/stage2-recheck/acceptance/h_mutations.json)。编号按最终结果数组的 1 起始位置排列。前期失败按名字关联，不能累加为额外覆盖量。

## 2. 发现与复测

| 早期证据 | 曾被放行的异常 | 最终复测 |
| --- | --- | --- |
| [第 2 次留档](../../../../output/data/topic11-jetson-supplement-r2/20261215T074500Z-topic11-r2/stage2-recheck/acceptance/h_mutations_iteration2.json) | 自动选择引擎时传入矛盾摘要、探针模板变化、1 Hz 睡眠为零 | H003、H040、H063 拒绝 |
| [第 3 次留档](../../../../output/data/topic11-jetson-supplement-r2/20261215T074500Z-topic11-r2/stage2-recheck/acceptance/h_mutations_iteration3.json) | 全部脉冲漏检，预测配置错误或非有限标志，功耗窗索引和阶段用时错误 | H070–H074 重封后仍拒绝 |
| [第 4 次留档](../../../../output/data/topic11-jetson-supplement-r2/20261215T074500Z-topic11-r2/stage2-recheck/acceptance/h_mutations_iteration4.json) | 正式结果中阶段和、单调计时间隔与墙钟不相容，另含上行重复问题 | H030、H031 拒绝 |

跨次机时复核补充检查了顶层时长、材料时长和累计时长的交叉约束。该检查依赖同一调度工作区保留历次 Pilot 目录，没有验证整个历史目录丢失时的跨主机恢复。

阶段隔离、时钟与预算、缓存引擎、产物复读和正式结果身份的代码入口分别位于 `edge_plan.py`、`edge_dispatch.py`、`edge_benchmark/jetson_runner.py`、`edge_benchmark/pilot_executors.py`、`edge_artifacts.py` 和 `edge_haiqin_verifier.py`。静态追踪了受监护的进程组、残段回收和只补传路径。超时反例覆盖本地子进程启动期，未制造物理 SSH 断线或在 Jetson 上终止运行中 CUDA 任务。

## 3. 独立读取归档

[h_records.py](../../../../output/data/topic11-jetson-supplement-r2/20261215T074500Z-topic11-r2/stage2-recheck/acceptance/h_records.py) 不导入业务模块。它从 JSON、CSV 和单案原件交叉核对，输出 [h_records.json](../../../../output/data/topic11-jetson-supplement-r2/20261215T074500Z-topic11-r2/stage2-recheck/acceptance/h_records.json)。

- **计划与调用链。** 基线 15 W 52 项、10 W 31 项，包含条件项。83 项逐键比对计划、调度参数、运行器时间上限、执行参数和任务追踪表。扰动目录 8 项，其中 4 项改变了参数，余下 4 项用于依赖闭合。另有 2 组 Linux 真时钟短试。共 93 组，核对 527 份文件摘要。各任务清单自身的摘要另存。
- **功耗。** 在 19 组记录上分别按稳态时间跨度和逐窗墙钟重算两种能量。适配器提供 7.22 W 恒值，回放按最后一窗完整周期闭合，增量应接近零。Linux 真时钟回放和满载的采集进程、负载进程 PID 各自分离。恒值验证计算口径，不支持对 Jetson 真实功耗作推断。
- **内存。** 核对基线 CPU 27 次、GPU 9 次与扰动 CPU 27 次脉冲的大小和保持时长，检测计数见 JSON。另对归档加载器结果按 0–699 顺序复算全量与精简预测，最大绝对差为 0 m。该文件的实际来源路径和 SHA 已单列，不能替代板端 700 窗复核。
- **Bartlett 恢复。** [前轮日志](../../../../output/data/topic11-jetson-supplement-r2/20261215T074500Z-topic11-r2/stage2-recheck/tests/chain2.log) 记录系统可用内存下降 153.398 MiB，超过 32 MiB 时阻断。两份复跑的退出复核文件均保留 32 MiB 阈值，子进程已退出且恢复成功。系统可用内存变化无法归因到单个进程。
- **故障。** 逐案重读 68 个历史与 9 个追加病例，核对 96 条规则中的检查项、目标与原因，记录均无额外误报。历史盲区只统计 `MISSED_BLIND_SPOT` 31 条。另列的 F14e 是已确认 ULP 缺陷，已计入 68，不重复计数。
- **科学边界。** 对照 `real_batch_findings.csv` 头记录及余下 24 条失败，942 个有效记录、80/12/24 和 23/1 一致。12 条 cpu4 CV 与 12 条历史 CSV 保真失败原样保留。这次核对针对已交付的明细和证据，未在本机重新运行整套 R1 审计或推理。

## 4. 复核与后续边界

在仓库根目录按顺序运行以下命令。仅会写验收目录内的 H 组结果，以及操作系统临时目录中的隔离夹具。每次更改被审计源码或替换归档后都需重新运行。

```bash
A=output/data/topic11-jetson-supplement-r2/20261215T074500Z-topic11-r2/stage2-recheck/acceptance
python3 -B "$A/h_lab.py" &&
python3 -B "$A/h_records.py" &&
python3 -B "$A/h_checklist.py"
```

待实机确认项包括实际模板与 SM、INA 时间分辨率与动态功率、UMA 可见性、真实权重与 TRT 引擎、DVFS 与冷却、断线后的远端状态和正式凭据链。H 组未签发任何实机凭据，未改变 Git 状态。
