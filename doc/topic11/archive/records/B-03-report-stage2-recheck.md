# 专题 11 · 第二轮阶段 2 离线整改与验收报告

> **历史记录** · [B-03 任务书](../../tasks/B-03.md) · [阶段索引](../../reports/README.md) · [当时的原件](../../../../output/data/topic11-jetson-supplement-r2/20261215T074500Z-topic11-r2/stage2-recheck/final-report.md) · [来源与摘要](../../reports/sources.csv)
> 本文保留当时的判定和建议。文中相对路径以原件为准，后续进度见[专题导航](../../README.md)。

批次 `20261215T074500Z-topic11-r2`　｜　2026-12-15　｜　Mac mini 调度，haiqin 冻结环境验证

## 1　给作者的结论

**阶段 2 离线验收通过。建议下一次仅批准 15 W 的最小 P0 七项，估算 8 分钟，完成后停下来审阅。** 目前不需要切档。本次没有访问 Jetson，没有签发实机确认、豁免或正式凭据，没有执行 Git 提交、打标签或推送。R1 原方案严格结论仍为 **FAIL**。

| 需要判断的事 | 现有证据 | 适用范围 |
| --- | --- | --- |
| 程序是否按计划采集并检查原件 | 83 项全链路、4 项参数变化和 4 项依赖、2 组真时钟短试 | Linux 隔离环境，含硬件替身 |
| 能否识别已知故障 | 历史 68/68、新增 9/9 精确命中，独立验收 112/112 | 已执行的故障集合 |
| 精简载荷是否保留推理信息 | 真实 cpk_Q3_sparse 在 haiqin 上 700 窗最大绝对差 0 m | 单个检查点、CPU 路径 |
| 能否据此发表板端时延、能耗或内存结论 | 尚无本轮板端测量 | 等待 P0、标定、验证及正式实验 |

建议先看 [19 项值守手册](../../../../output/data/topic11-jetson-supplement-r2/20261215T074500Z-topic11-r2/stage2-recheck/pilot/stage3_operator_manual.md)、[机时预算](../../../../output/data/topic11-jetson-supplement-r2/20261215T074500Z-topic11-r2/stage2-recheck/pilot/pilot_budget_and_protocol.md) 和 [独立验收报告](B-03-acceptance-stage2.md)。

## 2　起点及证据保护

接管时 Wave 1 的本地单测已完成，实机和阶段 2 的远端复核尚未完成。保留 [原交接](../../../../output/data/topic11-jetson-supplement-r2/20261215T074500Z-topic11-r2/stage2-recheck/baseline/wave1_goal/handoff.md)、[30 件基线快照清单](../../../../output/data/topic11-jetson-supplement-r2/20261215T074500Z-topic11-r2/stage2-recheck/baseline/baseline_manifest.json)、原计划 v2 与原问题记录。Git HEAD 与 topic11-round1-measured 的提交均为 `c2e61c13a60f2d3b62149f76380a9fe599389515`。本次代码仍在工作区。

[终检](../../../../output/data/topic11-jetson-supplement-r2/20261215T074500Z-topic11-r2/stage2-recheck/acceptance/closing_integrity_check.json) 对 R1 封存的 6,200 文件逐件核验，失配 0。R1 交付、验收、审阅三棵树各含 6,254、227、94 文件，旧 R2 的 stage1、stage2、goal 分别 10、42、32 文件，接管前后摘要一致。交付目录计数和封存清单的范围不同。专项复测没有覆盖既存交付。

## 3　原问题与新增发现

[整改前复现记录](../../../../output/data/topic11-jetson-supplement-r2/20261215T074500Z-topic11-r2/stage2-recheck/diagnosis/pre_fix_reproduction_report.json) 证实五项 P0 和一项 P1。此前可用一份 JSON 冒充多种原件，计划参数被硬编码替换，内存测量和加载路径存在空测，预算和 P0 停止条件不足，独立复核未接通，故障审计可能命中错误对象。Wave 1 又扩查 18 项。接手后将 7 组补充修复单列为 NEW-19 至 NEW-25，便于追溯。

[问题表](../../../../output/data/topic11-jetson-supplement-r2/20261215T074500Z-topic11-r2/stage2-recheck/diagnosis/issue_ledger.csv) 共 31 条工程记录，包含表现、涉及函数、修复和测试。与历史故障注入中恰有 31 个盲区分开统计。各条的 VERIFIED_OFFLINE 只说明离线验证范围。

## 4　从计划到原始测量

[调用链](../../../../output/data/topic11-jetson-supplement-r2/20261215T074500Z-topic11-r2/stage2-recheck/diagnosis/call_chain.md) 与 [实现说明](../../../../output/data/topic11-jetson-supplement-r2/20261215T074500Z-topic11-r2/stage2-recheck/implementation/change_summary.md) 给出实际入口。公共 CLI 展开任务，核对模式、依赖、身份和剩余时间；板端运行器按请求选执行器，子进程写逐窗记录和观测值；调度端取回并按 [原始文件契约](../../../../output/data/topic11-jetson-supplement-r2/20261215T074500Z-topic11-r2/stage2-recheck/contracts/artifact_schema.md) 校验格式、内容、文件之间的对应关系和可复算性。缺文件、同内容克隆、时间矛盾、未完成先决任务均不能当作成功。

实际启动前，作者确认需绑定档位和当前计划。Pilot 只能产生试测材料。正式 verification 单独做 V1–V7 并退出，正式 run 还须验证允许键、凭据和部署身份。simulation、pilot、formal 互不借用结果。

## 5　Pilot v2.1 改动

候选 plan_id 为 `4a8e0803bffb1335cb4cf54793137c842228a7e5f4041653ac701d2f06b6fe3b`。[清单](../../../../output/data/topic11-jetson-supplement-r2/20261215T074500Z-topic11-r2/stage2-recheck/pilot/pilot_expected.csv) 保留 83 项的 ID 和顺序，15 W 52 项、10 W 31 项，含条件任务。六项 P3 功耗确认写明持续时间、稳态、冷却、相位与应有文件。两项持续确认撤掉与 60 s 冲突的 200 窗截断。A/A 两次重复分文件，AB/BA 记录观察顺序、前后空闲及 B 段遥测。

P3 相位候选按采样周期三分之二取整。精简加载器另做两次独立进程的 700 窗及回绕。该条件任务估算 184 s，原上限 150 s 不足，计划中暂改 300 s，待作者审阅。硬性科学标准与分档机时上限不变。候选参数须经实测筛选，不能用 P3 的预填值反证 P2 合格。

## 6　预算、暂停与再次启动

| 档位 | 最少 P0 | 推荐，含 P0 | 全部条件增量 | 含条件和 25% 余量 | 硬上限 |
| --- | ---: | ---: | ---: | ---: | ---: |
| 15 W | 7 项，480 s | 45 项，4,170 s | 7 项，975 s | 6,431.25 s | 7,200 s |
| 10 W | 2 项，191 s | 26 项，2,937 s | 5 项，752 s | 4,611.25 s | 5,400 s |

双档推荐合计 1 小时 58 分 27 秒，手动切档另计 5–15 分钟。估算来自 R1 平均整窗时间、计划时长与工程预留，未经本轮上板校准。[逐项估算](../../../../output/data/topic11-jetson-supplement-r2/20261215T074500Z-topic11-r2/stage2-recheck/pilot/task_costs.csv) 和 [生成器](../../../../output/data/topic11-jetson-supplement-r2/20261215T074500Z-topic11-r2/stage2-recheck/pilot/make_pilot_plan_v2_1.py) 可供核验。

**按当前 CLI，单独 P0 后再启动推荐流程会重复 P0。** 若仅 15 W 拆一次，双档推荐估算增加 8 分钟到 2 小时 6 分 27 秒，另计切档和等候。每档以实际已用时间扣减，包括失败尝试与修订前的计划。保留同一调度工作区的历史原件。缺记录不得重置。单项超时、模式不符、冷却超过 120 s 或退出后资源未恢复均须停止并复核。

## 7　离线全链路与参数扰动

快速 L2 从 remote.main 经 SshDevice 的本地传输替身进入真实运行器子进程，校验标准输入和返回文件。L3 用隔离 JSON 通路运行全部 83 个任务。见 [逐键追踪](../../../../output/data/topic11-jetson-supplement-r2/20261215T074500Z-topic11-r2/stage2-recheck/pilot/task_parameter_trace.csv)、[原始归档](../../../../output/data/topic11-jetson-supplement-r2/20261215T074500Z-topic11-r2/stage2-recheck/integration/execution_trace/) 和 [扰动明细](../../../../output/data/topic11-jetson-supplement-r2/20261215T074500Z-topic11-r2/stage2-recheck/integration/parameter_perturbation.json)。控制时钟仅用于缩短离线测试，传感器、TRT 及部分模型路径使用测试适配器。不能将这些耗时与恒定功率解释成板端数据。

改变窗口数 200→173、AB→BA、采样间隔 125 ms、满载 9 s 与稳态 7 s、脉冲 64 MiB 与 30/55/220 ms、检索块 13/23 与重复 4 次，并改变任务及档位上限。扰动清单共 8 行，实际变化 4 行，其余 4 行用于闭合依赖。另用 Linux 真实时钟短跑持续负载与 3 窗 1 Hz，复核独立采样器、实际休眠与完整周期。

最终快照又跑了一次完整链路。SSH 调度会话退出码 255，未取得可信的远端进程退出码。重连后 [远端原始日志](../../../../output/data/topic11-jetson-supplement-r2/20261215T074500Z-topic11-r2/stage2-recheck/tests/chainrelease.log) 末行明确为 OFFLINE PASS，隔离工程与官方清单中 scripts、doc 下 1,813 份文件逐一相符。取回[该次原件](../../../../output/data/topic11-jetson-supplement-r2/20261215T074500Z-topic11-r2/stage2-recheck/tests/final83/)后，主线程沿用 H 组的独立读取脚本，仅切换输入输出目录，[再次复算](../../../../output/data/topic11-jetson-supplement-r2/20261215T074500Z-topic11-r2/stage2-recheck/acceptance/final_replay_records.json) 通过。按原件判定测量逻辑通过，保留通信异常，未把 SSH 记作退出 0。

## 8　内存、加载器与精度

在 haiqin 冻结环境中用真实 cpk_Q3_sparse 检查点发现，早期精简导出丢掉内部支持集。修复后 [700 窗对照](../../../../output/data/topic11-jetson-supplement-r2/20261215T074500Z-topic11-r2/stage2-recheck/tests/remote/tests/slim_700.csv) 全量与精简 CPU 预测相同，最大绝对差 0 m，损坏支持集被拒绝。[检查点与查询摘要](../../../../output/data/topic11-jetson-supplement-r2/20261215T074500Z-topic11-r2/stage2-recheck/tests/remote/cpk.log) 供复现。固定读出分离查询准备和计时，不宣称检索差已能分辨。

独立验收核对基线 27 次 CPU、9 次 GPU 及扰动 27 次 CPU 脉冲。分开报告张量字节、进程 RSS、高水位、系统内存与 CUDA 分配，禁止相加。真实统一内存可见性、TRT 引擎执行和板端等价还要另验。

## 9　时序、功耗和失败尝试

观察者影响须用 A/A 噪声与 AB/BA 配对判读。空闲、满载、1 Hz 分开记录，核对整窗、分段、间隙、睡眠与完整周期。独立验收对 19 组记录复算两种能量公式。已知恒值输入仅检验积分和扣空闲的计算。逐行拒绝非正 VDD_IN，允许扣空闲得到负增量。

一次 [Bartlett 复跑](../../../../output/data/topic11-jetson-supplement-r2/20261215T074500Z-topic11-r2/stage2-recheck/tests/chain2.log) 在子进程退出后观测到系统 MemAvailable 下降 153.398 MiB，超过 32 MiB，按设计暂停。[原阈值重试](../../../../output/data/topic11-jetson-supplement-r2/20261215T074500Z-topic11-r2/stage2-recheck/tests/chain3.log) 通过。该读数反映整机状态，无法单独归因为进程泄漏或其他负载。保留失败原件，不据此调整阈值。

## 10　正式流程和故障恢复

[六项正式逻辑测试](../../../../output/data/topic11-jetson-supplement-r2/20261215T074500Z-topic11-r2/stage2-recheck/tests/remote/formalrelease.log) 使用隔离材料检查依赖、CPU 线程、原件、身份绑定与 V7。V7 读取原始 700 行预测、时间序列和供电轨迹，复算 MAE 和总能耗、增量能耗。负数、小数或布尔 ULP 即使不改变最大值也须拒绝。工作与空闲中的零或负功率即使不改变均值也须拒绝。

写任务不自动重发。单项有受监护的进程组；断线、超时或缺总表先核对任务与已完成单元。补传后验盘，续跑只允许缺项。现场 SSH 断线、真实 CUDA 子任务终止及多机部署一致性尚未在板端演练。

## 11　故障回归与 R1 原结论

[回归汇总](../../../../output/data/topic11-jetson-supplement-r2/20261215T074500Z-topic11-r2/stage2-recheck/fault_regression/fault_regression_68_summary.json) 显示带完整资产的干净对照 0 误报，缺资产的负对照被拒绝。历史 68/68 与新增 9/9 均命中目标检查、对象及原因，0 个无关发现用来替代目标。历史盲区 31/31 关闭。[盲区明细](../../../../output/data/topic11-jetson-supplement-r2/20261215T074500Z-topic11-r2/stage2-recheck/fault_regression/historical_blindspots_31.csv) 含 31 条原漏检和单列的 F14e ULP 缺陷，故数据行共 32。保留生成器原件。

[真实批次审计](../../../../output/data/topic11-jetson-supplement-r2/20261215T074500Z-topic11-r2/stage2-recheck/tests/real_batch_findings.csv) 记录 942 项有效结果，666 时延、276 功耗。三次失效尝试和 18 条合法跳过单列。工程异常 0，原方案科学失败仍有 24 项，即 12 项 cpu4 轮间 CV 和 12 项历史 CSV 保真。保真分组为 80 项直接通过、12 项历史不符、24 项加速路径对板端 GPU 通过。探针 23 通过、1 失败。CV 不能替代逐窗时限，严格 FP32 补充参考也不自动豁免历史不符。

## 12　haiqin 与官方 quick

[专项测试](../../../../output/data/topic11-jetson-supplement-r2/20261215T074500Z-topic11-r2/stage2-recheck/tests/test_report.json) 在 haiqin 冻结环境直接运行，专题 11 单测 534、层隔离 5、浸泡 5、正式逻辑 6，均零失败、零跳过。浸泡为调度 2 项和遥测 3 项，按实际日志更正交接时的 6 项计数。

[最终 quick](../../../../output/data/topic11-jetson-supplement-r2/20261215T074500Z-topic11-r2/stage2-recheck/tests/quick_validation.json) 批次 `20261215T132722Z-base-full-all-all-6ae2da23`，退出 0，五个环节通过。源码摘要 `dfb644b0099956c95a21a0fa63e927b499ffe1f422109050676c88e8a08a87e3`，对照当前工作区 1,825 个文件差异 0。workflow 824 项用时 148.926 s，低于 240 s 上限。全流程 1,088 项单测含 8 跳过，另有 38 项模型检查。跳过由快照不含历史输出引起，3 项专题 11 TRT 原件测试在独立目录逐项通过，另外 5 项属于早期专题。专项与 quick 有重叠，不叠加计数。

## 13　独立验收

[H 组清单](../../../../output/data/topic11-jetson-supplement-r2/20261215T074500Z-topic11-r2/stage2-recheck/acceptance/acceptance_checklist.json) 记录 110 个异常场景及 2 个阳性对照，112/112 通过。覆盖重封摘要后篡改原件、跨域凭据、超时、分段补传、跨次机时扣减和功耗异常等。独立读取 93 组归档和 527 份文件摘要。已修复验收中发现的预算字段矛盾、ULP 和功率逐行检查问题。没有遗留已知离线 P0/P1 阻断。

H 组的范围是软件和归档证据。官方 quick、Git 和受保护树由主线程另行核验，不能把所有工作都署为独立实机验收。

## 14　尚不能回答的实机问题

1. 默认 nvpmodel 模板与当前模式、CPU/GPU 上限、实际 4 SM、风扇及动态调频是否匹配。
2. INA3221 更新、平均与量化是否支持 1 Hz 增量分辨，采样器开销和漂移是否足够小。
3. UMA 上已知 CPU/GPU 脉冲能否被正确观测，Bartlett 退出后能否回落，预热和冷却是否可复现。
4. 精简加载器、实际 TensorRT 引擎及跨平台 Q3 前端是否保真，检索耗时是否高于噪声。
5. 全套跨机凭据、断线恢复、正式冻结范围与科学例外均未实机批准。遗留历史失败保持原判。

## 15　交接与下一个决定

本次止于阶段 2。[目标台账](../../../../output/data/topic11-jetson-supplement-r2/20261215T074500Z-topic11-r2/stage2-recheck/goal/task_checklist.csv)、[停点](../../../../output/data/topic11-jetson-supplement-r2/20261215T074500Z-topic11-r2/stage2-recheck/goal/handoff.md)、[未决事项](../../../../output/data/topic11-jetson-supplement-r2/20261215T074500Z-topic11-r2/stage2-recheck/goal/blockers.md) 与 [完整性检查](../../../../output/data/topic11-jetson-supplement-r2/20261215T074500Z-topic11-r2/stage2-recheck/acceptance/closing_integrity_check.json) 供交接。建议作者先审阅计划变化，尤其是条件任务的候选上限、P0 重复成本和硬预算。随后若决定上板，只授权 **15 W P0 七项**，由作者手动设档并提供绑定计划和现场证据的确认。值守者取回七项材料后暂停。10 W、条件扩展、正式 verification 与 run 均另行决定。
