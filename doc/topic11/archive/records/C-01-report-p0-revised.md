# 15 W P0 实测报告修订版

> **历史记录** · [C-01 任务书](../../tasks/C-01.md) · [阶段索引](../../reports/README.md) · [当时的原件](../../../../output/data/topic11-jetson-supplement-r2/20261215T074500Z-topic11-r2/stage3-p0-closeout/p0-report-revised.md) · [来源与摘要](../../reports/sources.csv)
> 本文保留当时的判定和建议。文中相对路径以原件为准，后续进度见[专题导航](../../README.md)。

**七项实机通过，仅接收 c15f。** 本文是[原报告](C-01-report-p0.md)的勘误及补充。原件、旧验收、确认文件和原摘要均保留。本次只读复验未使用板端，也未复跑 P0。结论不扩展到 P1、10 W、正式验证、论文精度或端到端实时性。

## 1　身份与机时

[基线](../../../../output/data/topic11-jetson-supplement-r2/20261215T074500Z-topic11-r2/stage3-p0-closeout/baseline_manifest.json)记录阶段 2 提交 `930b22c516e88d6a6e6bba0aad6579c198d17139`、接管时的七个工作区改动和两个清单摘要。板端 60 个实际文件对应第三次快照 `4ec52a23c10ea5c9903f80867b10412a54795ad281799cdae89dcc664ed6d83e`。haiqin 的 1,654 件接管源码见 [source.json](../../../../output/data/topic11-jetson-supplement-r2/20261215T074500Z-topic11-r2/stage3-p0-closeout/baseline/source.json)。整改后的[下一次部署候选](../../../../output/data/topic11-jetson-supplement-r2/20261215T074500Z-topic11-r2/stage3-p0-closeout/implementation/board_candidate.json)从未部署到板端。最终 quick 是项目更大范围的独立文件集。

| 实际尝试 | 结果 | 计费秒 | 证据解释 |
|---|---|---:|---|
| [8a64](../../../../output/data/topic11-jetson-supplement-r2/20261215T074500Z-topic11-r2/pilot/20261215T145520Z-pilot-15W-4a8e0803-8a64/pilot_materials.json) | FAIL | 11.90702379099821 | 未派发，缺少原始完整探针回包。离线核频率污染有事后复现支持，无法还原当时每个字段 |
| [5f52](../../../../output/data/topic11-jetson-supplement-r2/20261215T074500Z-topic11-r2/pilot/20261215T145815Z-pilot-15W-4a8e0803-5f52/pilot_materials.json) | FAIL | 219.9280532499979 | 只接收 6 项。第七项局部数值结果通过，任务结果 FAIL、退出 1。17 窗中 13 窗超过 2,100 ns，最大 4,000 ns |
| [c15f](../../../../output/data/topic11-jetson-supplement-r2/20261215T074500Z-topic11-r2/pilot/20261215T150458Z-pilot-15W-4a8e0803-c15f/pilot_materials.json) | PILOT | 219.98377012499986 | 7 项接收。对齐跨度与整窗时长差 0 ns，分段与间隙守恒 |

累计 451.818847165996 s，15 W 上限 7,200 s，余额 6,748.181152834004 s。首轮没有可验证的完整探针。后两次各 136 件板端原始文件经复核。[独立验收](../../../../output/data/topic11-jetson-supplement-r2/20261215T074500Z-topic11-r2/stage3-p0-closeout/acceptance/p0_evidence.json)从源码和三次材料重复核对，18 个反例均被拒绝。haiqin 重新运行[原复算器](../../../../output/data/topic11-jetson-supplement-r2/20261215T074500Z-topic11-r2/stage3-p0-closeout/diagnosis/recalculate.py)生成的 [JSON](../../../../output/data/topic11-jetson-supplement-r2/20261215T074500Z-topic11-r2/stage3-p0-closeout/diagnosis/recalculated.json) 与原验收逐字节一致。

## 2　硬件和内存

模式 2、在线 CPU 0–3、4 SM。静置约 60.055 s，空闲 151 点覆盖 30.000054 s。电压乘电流均值 4.914114 W，样本标准差 0.017997 W。相邻 150 对中 132 对相同，不能把记录节拍当成传感器刷新率。

![空壳启动采样下界与稳态中位数](../../../../output/data/topic11-jetson-supplement-r2/20261215T074500Z-topic11-r2/stage3-p0-closeout/diagnosis/shells.png)

| 空壳 | 启动阶段采样最大 RSS（下界）MiB | 稳态 RSS 中位数 / P95 MiB | 全程 VmHWM MiB |
|---|---:|---:|---:|
| CPU | 347.359 | 347.641 / 347.641 | 347.641 |
| CUDA | 373.383 | 373.383 / 373.383 | 373.395 |
| TRT Runtime | 98.074 | 100.008 / 100.008 | 100.008 |

每组稳态 500 个完整读取。CUDA 全程采样最大值 391,520,256 B，末读 VmHWM 为 391,532,544 B。12,288 B 差额的发生阶段未知。内核高水位、采样统计、系统 MemAvailable 与 CUDA Allocated / Reserved 及各自 Peak 分开报告。不能叠加 RSS 和分配器计数，不能从统一内存的 RSS 推断全部物理驻留。TRT 空壳未加载引擎。

[脉冲与相位表](../../../../output/data/topic11-jetson-supplement-r2/20261215T074500Z-topic11-r2/stage3-p0-closeout/memory_sampling_review.md)按完整读取区间归段。128 MiB CPU 的 10、20 ms 各检出 9/9，幅度最大偏差约 0.397%。20 ms 最短三次各仅一个完整读数，50 ms 漏掉三次。历史 CPU 只记删除前事件，删除完成后的观测范围不确定。256 MiB GPU 的 CUDA 分配器检出 9/9，最短脉冲各有 2 个完整 10 ms 外部读取，RSS 增量中位 0 MiB、达 80% 者 0/9。两个 20 ms 降采样相位最短脉冲各剩一个完整读数，不能代替真实 20 ms 标定。保留原计划，建议另批 10/20 ms 对照。

## 3　输入、计时与后验整改

17 次前向涉及 13 个不同窗口。502,656 个 float32 输入值在板端环形与冷算间最大差 0 ULP。haiqin 与原始 HDF5 /X 比较有 3,570 个不同值，均为最后一频点的虚部，最大绝对差 9.305640608772937e-17。对 R1 三轮预测的最大差约 4.73141304e-7 m。选窗对历史 CSV 距离最大绝对误差 74.6285 m，两项比较对象不同，不能代替 700 窗 V3。

5f52 的分段加间隙与整窗本已相符，失败来自外部跨度。c15f 只对捕获功能输入的路径共享真实边界。此次把同源读取收敛到 WindowTimer，每端点只取一次时间，零差表示结构一致。保持 CUDA 同步、分段独立计量、显式 gap 和严格核验。详见[计时矩阵](../../../../output/data/topic11-jetson-supplement-r2/20261215T074500Z-topic11-r2/stage3-p0-closeout/timing_boundary_matrix.csv)。另修复双档遥测、完整读数覆盖、缺基线失败留档、实件绑定、A/A 重复、真实首窗与检索块证据。仅有[离线回归](../../../../output/data/topic11-jetson-supplement-r2/20261215T074500Z-topic11-r2/stage3-p0-closeout/regression_report.json)，板端能力见[九项审查](../../../../output/data/topic11-jetson-supplement-r2/20261215T074500Z-topic11-r2/stage3-p0-closeout/p1_readiness_review.md)。

## 4　勘误索引

| 原报告位置 | 本版裁决 |
|---|---|
| 概要及 §6 图表 | 原“启动峰值”统一按启动阶段采样最大 RSS 下界解释，改用上图及[原单位表](../../../../output/data/topic11-jetson-supplement-r2/20261215T074500Z-topic11-r2/stage3-p0-closeout/diagnosis/shell_read_summary.csv) |
| §7–8 | 区分采样完整性、RSS 幅度检出与设备计数，补充相位分析和观察者成本 |
| §9 | 补充异来源 HDF5 和 R1 三轮比较，标明不同误差单位与范围 |
| §10–11 及下一步 | 保留两次失败和历史代码身份，下一次必须重跑连续前缀，见[交接](../../../../output/data/topic11-jetson-supplement-r2/20261215T074500Z-topic11-r2/stage3-p0-closeout/handoff.md) |
