# 专题 11 · 15 W 交换空间专项标定

> **历史记录** · [C-04 任务书](../../tasks/C-04.md) · [阶段索引](../../reports/README.md) · [当时的原件](../../../../output/data/topic11-jetson-supplement-r2/20261215T074500Z-topic11-r2/stage3-swap-calibration/final-report.md) · [来源与摘要](../../reports/sources.csv)
> 本文保留当时的判定和建议。文中相对路径以原件为准，后续进度见[专题导航](../../README.md)。

**40 次独立进程采集全部通过，建议正式测量仍以单次超过 1 MiB 为暂停复核线。** 32 MiB 只用于本次探索。四组实测最高为 0.25 MiB，没有覆盖 1 到 32 MiB 区间。旧 P1 的 1.75 MiB 缺失外部轨迹，本次未复现，不能据此把它解释为无害的正常波动。既有 P1 失败按原结论保留。

## 运行范围

2026 年 12 月 16 日 01:49:00 至 02:05:47（新加坡时间），试次 `20261215T174901Z-pilot-15W-4a8e0803-0e76`。手签、设备状态摘要、启动 ID、模式 2、4 SM、CUDA 12.6、TensorRT 10.3.0 和部署内容均核对。使用独立 swap-calibration 命令和新目录，沿用同批 15 W 预算。未执行 P0、P1、P2、P3 或切换 10 W。结果为 DIAGNOSTIC，不能抵扣 P1 项目，不产生正式凭据。

按[事前口径](../../../../output/data/topic11-jetson-supplement-r2/20261215T074500Z-topic11-r2/stage3-swap-calibration/analysis/method.md)将四组顺序逐轮左移一位，共 10 轮。静置 60 秒后，空闲组监测等待输入的独立轻量 Python 进程约 18 秒，其 RSS 只描述对照进程。其余三组均为 cpk_Q3_sparse，独立加载、先测首窗、预热至少 10 窗且至少 2 秒，再测 49 窗，稳态观察至少 10 秒。外部采样请求间隔 20 ms。退出后取系统快照，5 秒后再取一次。各组观测时长略有不同，各次在同一系统连续完成，不能视为独立设备样本。

## 实测分布

每次计算首个有效 SwapFree 减去区间最低值，包含有效的最终读取。下表为 MiB，按每次启动等权，标准差采用样本标准差，P95 为 R7 经验分位数。

| 组别 | 次数 | 非零 | 均值 | 中位数 | 标准差 | P95 | 最大 | 5 秒后平均净增 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 空闲 | 10 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| CPU4 | 10 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| GPU Static | 10 | 2 | 0.050 | 0 | 0.1054 | 0.250 | 0.250 | 0.050 |
| TensorRT | 10 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |

各组严格超过 1、2、4、8、16、32 MiB 的次数均为 0/10。第 03、09 次为 GPU Static 第 1、3 轮，分别在首次采样后 4.080、4.340 秒首次观测到变化，前一事件均为首窗开始。两次各 0.25 MiB，退出 5 秒后仍保留。累计增量达到 0.50 MiB，随后 31 次未继续增长。两次启动之间的合计净变化为 0。上述数值反映系统级现象，无法据此把换页归因给该进程。

![逐次峰值、退出后净变化和累计净变化](../../../../output/data/topic11-jetson-supplement-r2/20261215T074500Z-topic11-r2/stage3-swap-calibration/results/analysis/swap.png)

GPU Static 有 8/10 次在进程观察期内系统 pswpout 增长，其中 6 次 SwapFree 峰值增量为零。应同时列出换出页数和交换区占用，不能用后者排除换页。未发生系统 oom_kill 计数上升。GPU Static 组峰值与全程采样 RSS 最大值、系统可用内存最低值、启动至首个标量时间的 Spearman 相关分别为 0.435、−0.087、0.174。仅两次非零，且均在早期轮次，不作因果推断。其余组峰值无变异，相关系数不可估计。

[逐次 CSV](../../../../output/data/topic11-jetson-supplement-r2/20261215T074500Z-topic11-r2/stage3-swap-calibration/results/analysis/trials.csv) · [详细统计](../../../../output/data/topic11-jetson-supplement-r2/20261215T074500Z-topic11-r2/stage3-swap-calibration/results/analysis/stats.json) · [统计复审](../../../../output/data/topic11-jetson-supplement-r2/20261215T074500Z-topic11-r2/stage3-swap-calibration/analysis/report.md) · [事件和 R1 对照](../../../../output/data/topic11-jetson-supplement-r2/20261215T074500Z-topic11-r2/stage3-swap-calibration/results/phase.json)

## 正式判据建议

1. 对本批相同 15 W 环境，正式测量单次严格超过 1 MiB 即保留原始数据并暂缓接收，核对换页、退出后残留及同期资源压力后再裁决。1 MiB 为原有工程判据，尚无数据证明更宽门槛可靠，也不能宣称它是最优分界。此次未改正式配置。
2. 在单次判据之外记录有符号退出净增、5 秒净增、全批累计变化、pswpin、pswpout 和可用内存。建议把批内累计净增超过 1 MiB 作为额外人工复核提示，单列趋势，不据此自动判定某个模型失败。该提示为后续建议，本次未作为采集判据。
3. 保持 OOM、错档、读数缺失、身份不一致或工作进程异常的停止规则。即使假设同组 10 次独立同分布，0 次超过 1 MiB 对应的单侧 95% 超限概率上界仍约为 25.9%。若未来需要放宽，应另行取得高于 1 MiB 的完整样本和同条件对照，比较恢复、时延和换页，再决定能否放行。

## 实现与独立验收

父端在分析前落盘原始行、阶段记录摘要、父子进程身份、退出状态及采样错误，判断失败仍保留分析明细。专项在当前启动采样完毕后判定，严格超过 1 MiB 告警，超过 32 MiB 停止后续派发。真实批次未发生超限，失败留证依据离线故障回放、超时与阈值边界测试验收。控制端与板端分别锁定，同一账本记账，失败时不补跑。

首次回归因新模块未纳入测量源码摘要而拒收。补入测量层后，haiqin 冻结环境专题 575 项、身份与隔离等 14 项、浸泡 5 项，以及 83 项离线链路和 8 项扰动通过。8 项专项测试也单独通过，已包含在 575 项中。真实试验只执行上述四种工况。[首轮日志](../../../../output/data/topic11-jetson-supplement-r2/20261215T074500Z-topic11-r2/stage3-swap-calibration/logs/regression1.log) · [最终日志](../../../../output/data/topic11-jetson-supplement-r2/20261215T074500Z-topic11-r2/stage3-swap-calibration/logs/regression2.log) · [专项测试](../../../../output/data/topic11-jetson-supplement-r2/20261215T074500Z-topic11-r2/stage3-swap-calibration/logs/regression/swap.log) · [传输负例](../../../../output/data/topic11-jetson-supplement-r2/20261215T074500Z-topic11-r2/stage3-swap-calibration/logs/coordinator_test.log)

板端 523 件原件和 Mac、haiqin 摘要一致。独立验收通过 40 项，拒收 226 个变异反例。三个模型组共 1,500 次预测按同一后端和索引对照 R1 三轮，最大差约 5.00 × 10⁻⁷ m。只验证 50 个匹配窗口的重复测试。核对设备锁和控制端锁均已释放。实耗 1,006.791 秒，15 W 累计 1,852.982 秒，余 5,347.018 秒。未修改既有档位和历史证据。

[独立工程验收](../../../../output/data/topic11-jetson-supplement-r2/20261215T074500Z-topic11-r2/stage3-swap-calibration/acceptance/report.md) · [逐件复核](../../../../output/data/topic11-jetson-supplement-r2/20261215T074500Z-topic11-r2/stage3-swap-calibration/results/audit.json) · [台账](../../../../output/data/topic11-jetson-supplement-r2/20261215T074500Z-topic11-r2/stage3-swap-calibration/acceptance/control.json) · [接收原件](../../../../output/data/topic11-jetson-supplement-r2/20261215T074500Z-topic11-r2/stage3-swap-calibration/raw/) · [派发材料](../../../../output/data/topic11-jetson-supplement-r2/20261215T074500Z-topic11-r2/pilot/20261215T174901Z-pilot-15W-4a8e0803-0e76/pilot_materials.json) · [板端摘要](../../../../output/data/topic11-jetson-supplement-r2/20261215T074500Z-topic11-r2/stage3-swap-calibration/logs/raw.sha256) · [设备收尾](../../../../output/data/topic11-jetson-supplement-r2/20261215T074500Z-topic11-r2/stage3-swap-calibration/logs/board_after.log)
