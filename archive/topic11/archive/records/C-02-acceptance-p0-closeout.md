# 专题 11　G9 独立验收

> **历史记录** · [C-02 任务书](../../tasks/C-02.md) · [验收索引](../../acceptance/README.md) · [当时的原件](../../../../output/data/topic11-jetson-supplement-r2/20261215T074500Z-topic11-r2/stage3-p0-closeout/independent_acceptance_report.md) · [来源与摘要](../../reports/sources.csv)
> 本文保留当时的判定和建议。文中相对路径以原件为准，后续进度见[专题导航](../../README.md)。
> 指向当前代码或任务书的链接仅供定位。历史行号、版本与摘要以当时快照为准。

**G9 离线独立验收通过。清理前后保留证据的 SHA256 对账无差异、暂存范围与 19 件清单一致后，可提交本地 Git。** 在本次限定的 15 W P0 连续前缀及 P1 九项中，未发现还需先修改生产源码的确定性阻断。全项目 quick 结论见末节。真实板端能力保持 `DEFERRED_TO_JETSON`。这份审查不授予新一轮上板、功耗切档或正式运行权限。

审查者未参与生产程序、被测单测或全链路测试的编写。独立脚本在 haiqin 冻结环境取得数值结果。本次在 Mac 只读原件、源码和日志，用标准库复核文件、状态、调用关系与摘要。交叉参照[另一组审查](../../../../output/data/topic11-jetson-supplement-r2/20261215T074500Z-topic11-r2/stage3-p0-closeout/acceptance/redcheck.md)，并在其后重查变更，尤其是差值方向与缺失恢复基线。历史记录与结果以各自试次的版本为准。

## 1　证据版本与准入

| 身份 | 独立核对结果 |
|---|---|
| 阶段 2 Git 父版本 | 快照记录和检查时的 HEAD 都为 `930b22c516e88d6a6e6bba0aad6579c198d17139`。父提交不含其后未提交的 P0 工作区内容，另见[接管副本](../../../../output/data/topic11-jetson-supplement-r2/20261215T074500Z-topic11-r2/stage3-p0-closeout/baseline/source/) |
| P0 第三次板端 | 60 件，snapshot 为 `4ec52a23c10ea5c9903f80867b10412a54795ad281799cdae89dcc664ed6d83e`。三次分别重建，前两次摘要不同。对应的最终 haiqin 历史清单为 1,654 件 |
| 整改后专项 | [seal 清单](../../../../output/data/topic11-jetson-supplement-r2/20261215T074500Z-topic11-r2/stage3-p0-closeout/tests/seal.sha256)共 1,661 件，清单摘要 `3cc3fa2fce28a0cb3531d35a9449df7dcbc7ea6001262b46841b6e2233e58ed4`，与本机及 quick 全数相符 |
| 下一批板端候选 | 依[候选清单](../../../../output/data/topic11-jetson-supplement-r2/20261215T074500Z-topic11-r2/stage3-p0-closeout/implementation/board.sha256)从本机读取 60 件，用[独立脚本](../../../../output/data/topic11-jetson-supplement-r2/20261215T074500Z-topic11-r2/stage3-p0-closeout/acceptance/p0_evidence.py)的 AST 依赖闭包算法重算全部四层，和[候选摘要](../../../../output/data/topic11-jetson-supplement-r2/20261215T074500Z-topic11-r2/stage3-p0-closeout/implementation/board_candidate.json)一致。snapshot 为 `6b553c629462cfe2dd19e01396903f0497ed2619e20212650125c67bebb65511`。状态为 `NOT_DEPLOYED` |
| 当前提交范围 | [19 件清单](../../../../output/data/topic11-jetson-supplement-r2/20261215T074500Z-topic11-r2/stage3-p0-closeout/implementation/pending.json)与工作区、专项快照、quick 三方对应。候选板端含其中五件，分别是 edge_artifacts、jetson_runner、memory_probe、pilot_executors 和 timing_core。调度器 edge_dispatch 位于控制端。审查时 git diff --check 无报错 |

[冻结计划](../../../../scripts/remote_workflow/jetson_pack/configs/pilot-plan.json)的 plan_id 为 `4a8e0803bffb1335cb4cf54793137c842228a7e5f4041653ac701d2f06b6fe3b`。它与接管计划及历史重新计算的标识相符。P0 旧部署只有声压、资产表、sparse 权重和预测 CSV。下一批须从批准的新目录重新核对 [P1 五件绑定](../../../../scripts/remote_workflow/jetson_pack/configs/p1-asset-bindings.json)，包括 full 权重和 TRT 引擎。主机在探针阶段查实际文件内容和源码闭包，板端在 P1 每个任务前复读资产。引擎精度档位 fp16 对应含 FP32 层的 R1 记录。板型、计算能力和运行库相符仍不足以证明目标板本次能反序列化或运行。

## 2　历史证据与失败保留

重读[封存清单](../../../../output/data/topic11-jetson-supplement-r2/20261215T074500Z-topic11-r2/stage3-p0/execution_manifest.json)及其 55 件成员，核对三份材料、七项计划、状态向量、回包、退出码、标记、两个采集目录各 136 件板端文件及接收端逐件摘要。结构检查与 [haiqin 独立复算](../../../../output/data/topic11-jetson-supplement-r2/20261215T074500Z-topic11-r2/stage3-p0-closeout/acceptance/p0_evidence.json)相符。该结果拒收 18 个反例，复算脚本自身摘要匹配。

| 试次 | 原始结论 | 复审 |
|---|---|---|
| 8a64 | 探针阶段失败，接收 0 件 | 原始探针回包缺失，按缺失保留。整改版在判定前保留回包，传输失败记录错误 |
| 5f52 | 前六项接收 23 件，功能项工程失败 | 子报告 PASS 未覆盖整项 FAIL 和退出码 1。17 窗有 13 窗超过 2,100 ns，最大 4,000 ns，旧件继续拒收 |
| c15f | 七项接收 26 件 | 17 窗零超差。共享首尾端点消除了重复取时的结构差，零差不表明计时开销为零 |

三次实际扣账合计 451.818847165996 秒，余 6,748.181152834004 秒。下一批须经作者另行授权，沿用同一 R2 预算，从 P0 七项到 P1 九项连续执行并停止。失败或断联先查进程、原件和账本，不能用历史成功项拼补。

## 3　生产路径和反例

- **时钟与差值。** [WindowTimer](../../../../scripts/remote_workflow/jetson_pack/measurement/timing_core.py)检查原生时钟兼容性并共享读数。功能输入捕获开关不再决定测量边界。纯延迟、A/A、AB/BA 和功耗路径均可追到生产计时器。独立注入时钟保留双读反例，GPU 保留事件及同步并拒绝设备时段超出主机包围时间。检索保留真实块边界和空块对照。参见[计时证据](../../../../output/data/topic11-jetson-supplement-r2/20261215T074500Z-topic11-r2/stage3-p0-closeout/tests/seal/timing/timing_report.json)和[七项针对性测试](../../../../output/data/topic11-jetson-supplement-r2/20261215T074500Z-topic11-r2/stage3-p0-closeout/tests/remote/seal_target.log)。10,000 窗压力序列、GPU 原生路径与 TRT 适配器均限于 haiqin，TRT 未运行实机引擎。
- **反向变化。** [早期实钟拒收](../../../../output/data/topic11-jetson-supplement-r2/20261215T074500Z-topic11-r2/stage3-p0-closeout/tests/release/native_independent.json)定位到 `aa.pair.abs_delta_ms`。生产差值现在用 `delta_ms` 保留方向，`abs_delta_ms` 取幅度。A/A 对应两个数组，AB/BA 对应有符号均值与平均幅度。接收端从两份 CSV 重新检查 A/A 单对值及数组，反向单测覆盖正负抵消。AB/BA 的全部嵌套毫秒字段尚未逐项独立校验，属于后续阶段的证据限制。
- **内存缺读。** [真实 worker](../../../../scripts/remote_workflow/jetson_pack/benchmark/runner.py)在要求退场复核且由自身采样时，初始 meminfo 或温度基线缺失会在第一次读数前原子写入失败摘要，含零行、`E_MISSING_POST_EXIT_BASELINE` 和暂停标志。外部监控走独立握手、进程身份、末读和退场检查。原 [release 错误](../../../../output/data/topic11-jetson-supplement-r2/20261215T074500Z-topic11-r2/stage3-p0-closeout/tests/remote/release_unit.log)有留档，[最终单测](../../../../output/data/topic11-jetson-supplement-r2/20261215T074500Z-topic11-r2/stage3-p0-closeout/tests/remote/seal_unit.log)对应项通过。不能将这条自采分支的修复扩大解释为所有系统缺读都返回同一错误码。
- **实机与离线隔离。** [调度器](../../../../scripts/remote_workflow/jetson_pack/dispatch/cli.py)按真实设备和布局选择物理分支，检查部署、试次、boot_id、预算、原件及退出码。板端真实入口拒绝夹具、虚钟和模拟输入。P1 的 A/A 另核子进程身份和原件克隆，TRT 核引擎路径、摘要及载荷。LocalWire 测试虽可带 `execution_env=pilot`，材料和回包仍须为 `physical_pilot=false`。旧 P0 缺该新字段，按封存的板端原件对账。哈希可证明与既有清单一致，不能单独认证传感器、签字人或未记录的行为。

## 4　回归和误判风险

逐份检查 [regression_report.json](../../../../output/data/topic11-jetson-supplement-r2/20261215T074500Z-topic11-r2/stage3-p0-closeout/regression_report.json) 所列日志、退出结果及关联证据。专题 567 项加身份专项 3 项全部通过。分层 5 项、遥测和调度浸泡 5 项、正式逻辑隔离 6 项也通过。另核 [112 项对抗检查](../../../../output/data/topic11-jetson-supplement-r2/20261215T074500Z-topic11-r2/stage3-p0-closeout/tests/seal/h_mutations.json)，其中含正对照，不全是故障拒收。

1. [历史故障包](../../../../output/data/topic11-jetson-supplement-r2/20261215T074500Z-topic11-r2/stage3-p0-closeout/tests/release/fault/)共 68 个原有案例和 9 个新增案例。77 份逐案 JSON 与 CSV 的身份、状态、精确命中及无关发现相符。历史漏检表实有 32 行，其中 31 个 `MISSED_BLIND_SPOT` 和单列的 F14e 有符号零缺陷均已关闭。真实 R1 942 条保留严格审计 FAIL 与工程审计 PASS，不能消去 12 项 CV 与 12 项保真度问题。该包和[内存浸泡](../../../../output/data/topic11-jetson-supplement-r2/20261215T074500Z-topic11-r2/stage3-p0-closeout/tests/release/memory_soak/summary.json)来自 release，后者为 12 次重启及 3 次脉冲。与 seal 逐件比较仅四件变动，涉及接收器、worker、计时模块和计时测试。沿用项不充作这些改动的回归证据。
2. [第一次 seal 全链](../../../../output/data/topic11-jetson-supplement-r2/20261215T074500Z-topic11-r2/stage3-p0-closeout/tests/remote/seal_chain.log)在 P3 Bartlett 退场时因 MemAvailable 下降 93.445 MiB 超过 32 MiB 而停机。保留[此前各失败尝试](../../../../output/data/topic11-jetson-supplement-r2/20261215T074500Z-topic11-r2/stage3-p0-closeout/goal/attempts.md)。[隔离重跑](../../../../output/data/topic11-jetson-supplement-r2/20261215T074500Z-topic11-r2/stage3-p0-closeout/tests/isolated/chain/)从头执行，逐目录核 83 个唯一任务与冻结清单完全对应，另有 4 个变项和 4 个依赖。91 份轨迹的计划与下发参数、预期文件、各文件 SHA 和任务状态均一致。系统可用内存受共享负载影响，此次通过不足以证明消除了退场波动或定位了历史原因。
3. [P1 九项复算](../../../../output/data/topic11-jetson-supplement-r2/20261215T074500Z-topic11-r2/stage3-p0-closeout/tests/isolated/p1_independent.json)核 13 个进程及 34 个反例。[六项实钟复算](../../../../output/data/topic11-jetson-supplement-r2/20261215T074500Z-topic11-r2/stage3-p0-closeout/tests/seal/native_independent.json)核 8 个进程及 16 个反例。两套独立脚本、输入汇总及逐个原件摘要都与对应报告相符。前一套使用虚拟期限及部分测试端点，后一套使用真实 sparse 与 full 权重、声压及 CPU/GPU static，排除三项 TRT。详见[P1 九项审查](../../../../output/data/topic11-jetson-supplement-r2/20261215T074500Z-topic11-r2/stage3-p0-closeout/p1_readiness_review.md)。
4. haiqin CPU1 两组 A/A 均值变化约 +3.63% 和 −3.85%，P99 约 +4.79% 和 −10.59%，自然波动均覆盖 2% 容差。仅说明 haiqin 演练的分辨力，不能据此认定观察者影响在阈值内。CPU4 和 GPU static 各有 500 个完整稳态样本，其中活动段分别只有 18 和 25 个，其余为活动后驻留。已核 `active_burst` 从读取全长独立分段，10 秒整体 RSS 不代表连续推理，采样最大值仍是下界。

## 5　最终 quick

本次 [quick 清单](../../../../output/data/20261215T161506Z-base-full-all-all-2b5fd7a6/manifest.json) 的 run_id 为 `20261215T161506Z-base-full-all-all-2b5fd7a6`。已独立核对 1,833 个唯一路径、原始文件长度和 SHA256，重算总摘要为 `9c025f26e12698889bb302e2e2d47555b172aaea4e99e46b465fb38daf1f9b26`。19 件待提交变更均已纳入，未发现内容差异。收到结果后再次检查逐件 SHA 和长度，差异仍为 0。

[主报告](../../../../output/data/20261215T161506Z-base-full-all-all-2b5fd7a6/report.json)五项全部 PASS，退出码 0。快照完整性、冻结环境、Python quick、数据数值校验、验证结束后源码一致性均通过。环境为 haiqin 上的 NVIDIA RTX A5000，CUDA 可用。[原始 Python 记录](../../../../output/data/20261215T161506Z-base-full-all-all-2b5fd7a6/reports/python_quick.json)共有 62 个检查项，包括 38 项模型检查。逐组读取 unittest 输出，与[本次汇总](../../../../output/data/topic11-jetson-supplement-r2/20261215T074500Z-topic11-r2/stage3-p0-closeout/quick_validation.json)复核相符。

| unittest 组 | 发现 | 通过 | 跳过 |
|---|---:|---:|---:|
| workflow.unit_tests | 860 | 852 | 8 |
| visualization.unit_tests | 47 | 47 | 0 |
| network.contract_tests | 66 | 66 | 0 |
| network.paper_model_tests | 15 | 15 | 0 |
| network.transfer_tests | 11 | 11 | 0 |
| grnn.unit_tests | 26 | 26 | 0 |
| mfp.unit_tests | 11 | 11 | 0 |
| generation.identity_tests | 88 | 88 | 0 |
| **合计** | **1,124** | **1,116** | **8** |

失败 0，错误 0。workflow.unit_tests 任务耗时 165.277 秒，内部 unittest 计时 163.072 秒。8 个跳过均因 quick 快照未打包相应历史输出。专题 04、05、06 各缺一份账本，专题 08 的两项检查缺已审核汇总目录，专题 11 的 3 个 EngineAuditRealRoundOneTests 缺 R1 trt_builds。后 3 项在[含只读 R1 原件的专项运行](../../../../output/data/topic11-jetson-supplement-r2/20261215T074500Z-topic11-r2/stage3-p0-closeout/tests/remote/seal_unit.log)逐名通过，仍保留为本次 quick 的跳过项。主报告 SHA256 为 `c219891146cfe91dcddc0ba889279c53cac0ac6e12014082d2ada8471766bd4e`。

本裁决限于上述快照和证据。若提交前修改快照内源码或文档，需针对修改重新验证并重新执行 quick。清理、清理后对账、实际暂存及提交结果由主线程另记，本文不预签这些操作。
