# 阶段 3 · 15 W P2 判据复核（v2.3）

> **历史记录** · [C-07 任务书](../../tasks/C-07.md) · [阶段索引](../../reports/README.md) · [当时的原件](../../../../output/data/topic11-jetson-supplement-r2/20261215T074500Z-topic11-r2/stage3-p2-policy/final-report.md) · [来源与摘要](../../reports/sources.csv)
> 本文保留当时的判定和建议。文中相对路径以原件为准，后续进度见[专题导航](../../README.md)。

2026-12-16 在 haiqin 独立目录按冻结环境离线复核。相对 v2.2 仅更新 Bartlett Pilot 退出说明和计划身份，保留 41 项、7,200 秒旧预算及其他停派条件。此处记录第 1 项处理时的快照，后续预算调整单独留档。

- [原记录回放](../../../../output/data/topic11-jetson-supplement-r2/20261215T074500Z-topic11-r2/stage3-p2-policy/results/replay.json)沿用 5107 身份。退出后系统可用内存仍低 1,700.129 MiB，温升 0.375 °C，交换空间净增恰好 1 MiB，双端未测 RSS。只有内存告警，未恢复且不停派。相同输入按严格分支会停派。未补造本次实机缺少的后续采样，缺口归属未知。
- [回归日志](../../../../output/data/topic11-jetson-supplement-r2/20261215T074500Z-topic11-r2/stage3-p2-policy/logs/regression.log)记录 9 项判据测试、14 项相关回归、41 项连续离线流程及 3 项 Linux 时钟对照均通过。旧限额下余额不足仍拒派。
- [反例](../../../../output/data/topic11-jetson-supplement-r2/20261215T074500Z-topic11-r2/stage3-p2-policy/logs/probe.log)中，跨次错配、布尔值替代时间、缺样、缺字段、计数为负、虚实时钟混用和改标时长均被拒。[结构复核](../../../../output/data/topic11-jetson-supplement-r2/20261215T074500Z-topic11-r2/stage3-p2-policy/acceptance/scope/final.log)核对 267 个摘要条目，12 份虚拟时钟快照与原件一致。
- [计划快照](../../../../output/data/topic11-jetson-supplement-r2/20261215T074500Z-topic11-r2/stage3-p2-policy/implementation/doc/topic11/pilot-plan-15w-p2-v2.3.json)与同期改动保存在 implementation 下。[远端清单](../../../../output/data/topic11-jetson-supplement-r2/20261215T074500Z-topic11-r2/stage3-p2-policy/preflight/remote.sha256)的 331 个数据和日志文件均已回验。未上板，未签发实机或正式凭据。
