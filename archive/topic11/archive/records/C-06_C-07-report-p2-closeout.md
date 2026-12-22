# 专题 11 第二轮阶段小结与复测准备核对

> **历史记录** · [C-06 任务书](../../tasks/C-06.md) · [C-07 任务书](../../tasks/C-07.md) · [阶段索引](../../reports/README.md) · [当时的原件](../../../../output/data/topic11-jetson-supplement-r2/20261215T074500Z-topic11-r2/stage3-p2-closeout.md) · [来源与摘要](../../reports/sources.csv)
> 本文保留当时的判定和建议。文中相对路径以原件为准，后续进度见[专题导航](../../README.md)。
> 指向当前代码或任务书的链接仅供定位。历史行号、版本与摘要以当时快照为准。

2026 年 12 月 16 日 · 批次 `20261215T074500Z-topic11-r2` · **阶段 3，15 W P2 停点**

**可以结束本轮离线整改，尚不能直接上板。** 已完成一次旧版 36 项连续实机试跑和新版 41 项离线回归。新版只具备复测基础，预热、观测开销和功耗参数仍未冻结。未进入 P3 实机、10 W 或阶段 4–7。本文只汇总现有证据，不改变已验收清单、预算或授权。

## 一、从首轮问题到本次停点

| 阶段 | 发生了什么 | 最终处理 |
|---|---|---|
| [阶段 1](B-02_B-03-report-stage1-stage2.md) 与[阶段 2 复核](B-03-report-stage2-recheck.md) | 对 666 条时延、276 条功耗记录逐项核对，区分预测一致性、时延重复性和实时性 | 完成证据追溯、调度与采集实现、故障回归，隔离模拟、试跑和正式凭据。保留[首轮严格 FAIL](../../../../output/data/topic11-jetson-supplement-r2/20261215T074500Z-topic11-r2/stage3-p2-remediation/faults/real_batch_findings.csv)，包括 12 项 CPU4 时延波动和 12 项历史预测对比失败 |
| [阶段 3 · P0](C-01-report-p0-revised.md) | 首次 8a64 预检未过且回包不全，第二次 5f52 有 13/17 窗计时跨度超差 | 第三次 c15f 七项通过，随后统一时钟边界、补强硬件预检和原件核验。功能短测不替代正式 700 窗验证 |
| [首次 P1](C-03-report-p1.md) | 60a0 第 13 项 GPU Static 报交换空间峰增 1.75 MiB，失败路径没有留下父端原始采样，无法独立复算 | 保留失败，改为先留存后判定。不能把系统换页归因于该 GPU 进程 |
| [交换空间标定](C-04-report-swap-calibration.md)及[P1 重跑](C-04-report-p1-retry.md) | 0e76 空闲、CPU4、GPU Static、TensorRT 各 10 次。只有 GPU Static 两次各增 0.25 MiB，组均 0.05 MiB，其余组为零 | 32 MiB 探索线未转正。9e03 重跑 P0 七项及 P1 九项，16/16 通过，未拼接旧记录 |
| [Bartlett 退出检查](C-05-report-bartlett-recovery.md) | haiqin 离线两次分别下降 49.504、154.098 MiB，系统可用内存与进程 RSS 共用 32 MiB 线导致停派 | 分开判断系统波动和进程异常。保留未恢复状态与即时记录，系统可用内存告警单独处理 |
| [15 W P2 实机](C-06-report-p2.md) | 5107 同批完成 P0 七项、P1 九项、P2 二十项。36/36 通过采集及证据验收，未签发正式凭据 | 保留交换空间和 Bartlett 告警。三项测量需整改，未选正式参数 |
| [P2 后工程整改](C-07-report-p2-remediation.md) | 修订测量程序，增加五项倒序移相功耗对照。P0、P1、P2 变为 7、9、25 项 | 完成离线回归和三组独立验收。新版尚未上板，旧实测不能替代新版结果 |

## 二、现行方案与仍需实测的部分

**内存。** [单次与累计规则](../../../../output/data/topic11-jetson-supplement-r2/20261215T074500Z-topic11-r2/stage3-p2/method.md)分别看有效连续轨迹中首次 SwapFree 到最低值的差、整批首项前到各任务边界的净增。单次严格超过 1 MiB 停派复核，累计严格超过 1 MiB 告警。5107 全批净增 5 MiB。第 25 项前后增加 2.5 MiB，未启用连续采样，不能推断所有单项都未越线。Bartlett 连续轨迹恰好 1 MiB，未超过停派线。

**Bartlett。** [取证](../../../../output/data/topic11-jetson-supplement-r2/20261215T074500Z-topic11-r2/stage3-p2-remediation/diagnosis/report.md)定位了首窗前整表展开的高峰。子进程正常退出后系统可用内存仍少 1,700.129 MiB，约 512 秒后仍少 1,654.59 MiB。同机历史顺序对照支持高峰改变后续系统状态，缺少退出前后同口径分项，不能确认驱动泄漏或认定为无害波动。当前仅对 Bartlett Pilot 将系统可用内存下降超过 40 MiB 记为告警，继续保留温升、交换空间、进程异常和证据完整性等硬性检查。新增启动前和退出复查后 0–120 秒的分项快照，不覆盖即时判定。

**分块方案仍是实验对照。** haiqin 的 RTX A5000 上按 512 个网格点分块后，两张结果表的摘要分别一致，CUDA 分配峰值由 9,067 降至 2,650 MiB。当前 41 项沿用整表实现，能补齐退出轨迹，无法回答分块能否消除板端缺口。若下一轮要检验分块效果，应另列同库同输入的配对对照，先核验等价性、启动与峰值，再单独估算机时。

| 测量 | 旧版未解决的问题 | 新版候选处理 |
|---|---|---|
| [预热](../../../../output/data/topic11-jetson-supplement-r2/20261215T074500Z-topic11-r2/stage3-p2-remediation/acceptance/timing/report.md) | 300 窗只覆盖 1.16–4.51 秒，九次判定均缺时 | LD GPU、LD TensorRT、稀疏 CPK TensorRT 分别取 4,200、5,600、1,400 窗。实际时长至少 15 秒，候选预热达标后另留至少 5 秒，分三段核对窗数及同期频率。采不足不选参 |
| [CPU1 观测](../../../../output/data/topic11-jetson-supplement-r2/20261215T074500Z-topic11-r2/stage3-p2-remediation/acceptance/timing/report.md) | 平均有符号变化 +0.785%，最坏均值 +2.748%、P99 +3.263%，平均值掩盖单对偏差 | 两对 A/A 加 AB、BA、BA、AB，每段 600 窗。B 仅采 200 ms VDD_IN，记录起温和推理进程 CPU 时间。保留 2% 界限，证据不足时分测时延与功耗，不向全量观测外推 |
| [功耗增量](../../../../output/data/topic11-jetson-supplement-r2/20261215T074500Z-topic11-r2/stage3-p2-remediation/acceptance/power/report.md) | 1 Hz 回放在 50、97 ms 采样下分别为 +12.329、−6.604 mJ/周期，换四种基线仍跨次反号 | 各工况加一次倒序移相复测。整周期积分，分别扣前、后、均值和线性基线，检查漂移、恒值、抽稀及相位。保留负值，不能分辨时不选正式周期 |

## 三、验收结论

- [全链日志](../../../../output/data/topic11-jetson-supplement-r2/20261215T074500Z-topic11-r2/stage3-p2-remediation/logs/regression.log)记录 602 项专题、14 项相关检查、5 项浸泡、旧版 83 项及 8 项扰动、新版 41 项通过。旧版 P3、10 W 路径仅在隔离环境模拟。
- [独立范围核查](../../../../output/data/topic11-jetson-supplement-r2/20261215T074500Z-topic11-r2/stage3-p2-remediation/acceptance/scope/report.md)、时序与功耗复核合计拒绝 33 个定向变体。[历史故障](../../../../output/data/topic11-jetson-supplement-r2/20261215T074500Z-topic11-r2/stage3-p2-remediation/faults/fault_regression_68_summary.json)精确命中 68 项，关闭 31 个旧漏检，另通过 9 个新对照。
- [Linux 实时时钟](../../../../output/data/topic11-jetson-supplement-r2/20261215T074500Z-topic11-r2/stage3-p2-remediation/linux_extra/summary.json)下真实 CPU1 连续处理 4,200 窗，五次回绕后同窗预测差为零。传感器为模拟输入，不能据此认定 Jetson 已稳频。
- [项目 quick](../../../../output/data/topic11-jetson-supplement-r2/20261215T074500Z-topic11-r2/stage3-p2-remediation/quick_validation.json)首次工作流组超时，同源码单独复跑通过，1,151 项通过、8 项跳过、零失败。跳过项涉及未装入 quick 快照的历史材料，专题 11 的三项已在带原件的专题测试中通过。各套件有重叠。
- 本次收尾复核了[整改交付摘要](../../../../output/data/topic11-jetson-supplement-r2/20261215T074500Z-topic11-r2/stage3-p2-remediation/delivery.sha256)及[当前工作区源码清单](../../../../output/data/topic11-jetson-supplement-r2/20261215T074500Z-topic11-r2/stage3-p2-remediation/preflight/hq.sha256)，均相符。P0 后的改动仍在本地工作区，不能只凭 Git 提交 b72489f 复原新版。

## 四、下一步放行清单

**建议先定稿 15 W P2 复测方案，维持 P3 前停点。** 下列事项尚未全部完成。

1. **明确范围。** 默认建议只复测现有 41 项，包含连续 P0、P1 前缀及末项 Bartlett。若增加分块对照，须重新评估范围、证据及预算。
2. **补齐机时。** [同批七次账本](../../../../output/data/topic11-jetson-supplement-r2/20261215T074500Z-topic11-r2/stage3-p2-remediation/results/budget.json)含三次失败和一次专项。上限 7,200 秒，已用 4,469.575 秒，余额 2,730.425 秒。按上次速度外推约需 3,357 秒。按清单 4,504 秒加 25% 余量需 5,630 秒，缺 2,899.575 秒。若只批准一次 41 项复测，建议累计上限为 **10,200 秒（170 分钟）**。未生效，不覆盖额外分块对照或后续 P3。
3. **消除计划冲突。** [v2.2 有效条件](../../../../scripts/remote_workflow/jetson_pack/configs/pilot-plan-15w-p2-v2.2.json#L218)和[停止条件](../../../../scripts/remote_workflow/jetson_pack/configs/pilot-plan-15w-p2-v2.2.json#L247)仍沿用未回落即停的旧文字。定稿时按[现行实现](../../../../scripts/remote_workflow/jetson_pack/measurement/memory_probe.py)写明系统可用内存单项告警、保留未恢复状态及其他硬停条件。旧[值守手册](../../../../output/data/topic11-jetson-supplement-r2/20261215T074500Z-topic11-r2/stage2-recheck/pilot/stage3_operator_manual.md)中的 v2.1 P0 命令仅供追溯，现行范围以[计划交接](../../tasks/remediation.md#handoff)为准。
4. **重验最终版本。** 如获批调额，同步总上限、15 W 分档上限与预算停止文字。任何正文改动都会改变[计划摘要](../../../../scripts/remote_workflow/jetson_pack/dispatch/plan.py)。保留现版作为历史，另行生成最终版本并复核任务、预算正反例、部署清单和执行入口，不能直接沿用旧版验收身份。
5. **取得实机授权及设备确认。** 在获准开展复测后，核实设备状态、资产和引擎、进程与锁、磁盘及初始基线。取得绑定最终计划与批次的 24 小时内 15 W 作者确认及对应设备状态文件。[旧确认](../../../../output/data/topic11-jetson-supplement-r2/20261215T074500Z-topic11-r2/stage3-p2/preflight/confirmation.json)仅绑定 v2.1。[候选部署清单](../../../../output/data/topic11-jetson-supplement-r2/20261215T074500Z-topic11-r2/stage3-p2-remediation/preflight/board.sha256)尚未上板核验。

复测完成后仍须独立复核各条原始轨迹、实耗、未恢复告警和未决参数，再决定是否申请 P3。当前未授权新实机、10 W 切档或正式流程。
