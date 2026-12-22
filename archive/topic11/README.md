# 专题 11 · Jetson 边缘测距历史档案

[现行论文实验设计](../../doc/experiments/README.md#平台部署) · [正式报告](../../doc/report/README.md) · [归档总目录](../README.md)

这里保留 A–J 阶段的[总任务书](tasks/README.md)、[阶段报告](reports/README.md)和[历史验收](acceptance/README.md)。旧任务的授权、凭据和执行命令仅对应当时批次。

**核对旧签收单**　原 `doc/topic11/` 整体迁至 `archive/topic11/`，子路径不变。阅读版更新了链接和索引，原始签收单中的路径与摘要保持原样。查迁移前文件可用 `git show 26fdacd:doc/topic11/tasks/J-05.md`。更早批次按签收时的版本核对，见[版本与路径对照](archive/README.md)。

第一轮双档测量已完成，整包验收为 `FAIL`。第二轮 15 W P2 v2.4 的[试次 6676](reports/C-08.md) 完成 41 项试跑，1 Hz 功耗增量仍未分辨。P3 只有候选计划，方案 B 不续跑它。

**[方案 B 的 I 阶段已独立签收](reports/README.md#phase-i)。** 15 W 单档 12 次新进程启动，三端各 260 件原件一致。仅正式 V5 和本次采集的系统可用内存降幅改为记录。[I-01 v01](reports/v01/I-01.md) 原失败保留。

[方案 B 补充报告](../../doc/report/11-jetson-plan-b-report.md)给出首次出值、按秒更新、资源与保真结果。[J 阶段索引](reports/README.md#phase-j)列出审阅表图及核对依据。最终以 [J-05 签收单](../../output/data/topic11-plan-b/v01/J-05/receipt.json)为准。

## 从哪里接手

| 要找的内容 | 入口 |
| --- | --- |
| 研究问题、判据和上下游依赖 | [总任务书](tasks/README.md) · [签收单](tasks/receipt.md) |
| 测量方法与历史依据 | [测量与验收方法](tasks/remediation.md) · [原第二轮计划](archive/remediation-v1.md) · [P2 问题记录](tasks/p2-issues.md) |
| 方案 B 历史复核与工程验收 | [E-01 至 E-05 的报告与签收](reports/README.md#phase-e) · [F 阶段报告与签收](reports/README.md#phase-f) · [E-05 更正后的比较表](../../output/data/topic11-plan-b/v02/E-05/comparison.csv) |
| 方案 B 参数确认与计划冻结 | [四卡报告与签收](reports/README.md#phase-g) · [v03 冻结清单](../../output/data/topic11-jetson-supplement-r2/topic11-plan-b-v01/frozen/2c83ee4d4e1500fa03cf1c95c836525f1fdcd14cd34329168c34b469b192e62b/freeze_manifest.json) · [v03 正式计划](../../scripts/remote_workflow/jetson_pack/configs/formal-plan-b-v03.json) · [G 阶段任务与依赖](tasks/README.md#phase-g) · [F-06 就绪清单](../../output/data/topic11-plan-b/v01/F-06/readiness.json) · [15 W 九项确认计划](../../scripts/remote_workflow/jetson_pack/configs/pilot-plan-b-v01.json) · [分项预算](../../output/data/topic11-plan-b/v01/F-02/limits.csv) |
| 方案 B 正式验证 | [H 阶段报告与签收](reports/README.md#phase-h) · [v03 逐步证据](../../output/data/topic11-plan-b/v03/H-01/evidence.csv) · [H-04 核验](../../output/data/topic11-plan-b/v03/H-04/release.json) · [12 键绑定](../../output/data/topic11-plan-b/v03/H-04/bindings.csv) · [验证凭据](../../output/data/topic11-jetson-supplement-r2/topic11-plan-b-v01/verification/20261217T114936Z-verify-15W-2c83ee4d-32bb/verification.json) · [v01 失败原号](reports/v01/H-01.md) |
| 方案 B 正式采集与复核 | [采集与封存](reports/v02/I-01.md) · [逐次启动与 RSS](reports/v01/I-02.md) · [身份与设备资源](reports/v01/I-03.md) · [签收与原表](reports/README.md#phase-i) |
| 已完成的工作与当时的限制 | [阶段报告](reports/README.md) · [验收结论](acceptance/README.md) |
| 第一轮双档测量 | [原报告](../../doc/report/11-jetson-edge-deployment-report.md) · [独立验收 FAIL](acceptance/A-03.md) · [可复用范围](reports/B-02.md) |
| 旧命令、交接和路径 | [历史版本及路径对照](archive/README.md) |
| 可执行配置 | [资产表](../../scripts/remote_workflow/jetson_pack/configs/asset-plan.csv) · [P1 绑定](../../scripts/remote_workflow/jetson_pack/configs/p1-asset-bindings.json) · [P2 v2.4](../../scripts/remote_workflow/jetson_pack/configs/pilot-plan-15w-p2-v2.4.json) |

## 工程入口

[jetson_pack](../../scripts/remote_workflow/jetson_pack/) 是 `remote_workflow` 下的 Python 子包，沿用 `base_pack` 运行身份。仅查看帮助可在项目根目录执行 `./scripts/run.sh base_pack edge-benchmark --help`。

| 目录 | 职责及入口 |
| --- | --- |
| [dispatch](../../scripts/remote_workflow/jetson_pack/dispatch/) | [命令解析与派发](../../scripts/remote_workflow/jetson_pack/dispatch/cli.py)、[计划、快照和恢复](../../scripts/remote_workflow/jetson_pack/dispatch/plan.py)、[代码交付](../../scripts/remote_workflow/jetson_pack/dispatch/deliver.py) |
| [benchmark](../../scripts/remote_workflow/jetson_pack/benchmark/) | [板端入口](../../scripts/remote_workflow/jetson_pack/benchmark/runner.py)、加载、流式前端和试跑执行 |
| [measurement](../../scripts/remote_workflow/jetson_pack/measurement/) | 计时、遥测、内存、退出恢复与交换空间检查 |
| [verification](../../scripts/remote_workflow/jetson_pack/verification/) | 证据对账、观测开销、保真及 haiqin 复核 |
| [analysis](../../scripts/remote_workflow/jetson_pack/analysis/) | [J-02 一表两图](../../scripts/remote_workflow/jetson_pack/analysis/review_plots.py)、历史[汇总](../../scripts/remote_workflow/jetson_pack/analysis/summary.py)与[首轮三图](../../scripts/remote_workflow/jetson_pack/analysis/plots.py)函数 |
| [configs](../../scripts/remote_workflow/jetson_pack/configs/) | 资产、版本化计划、来源绑定及候选参数，历史计划逐字节保留 |
| [tests/unit](../../scripts/remote_workflow/jetson_pack/tests/unit/) · [tests/full](../../scripts/remote_workflow/jetson_pack/tests/full/) | 前者随 [quick](../../scripts/remote_workflow/validation/quick.py) 发现，完整链路、故障回归和浸泡测试单列 |

<a id="delivery"></a>

## 代码交付

先按[恢复规则](tasks/README.md#recovery)确认目标端空闲，再在本地仓库根目录执行对应命令。上板任务向两端各交付一次。[J 阶段](tasks/README.md#phase-j)仅向 `haiqin` 交付，跳过第二条。

```bash
python3 -m scripts.remote_workflow.jetson_pack.dispatch.deliver haiqin
python3 -m scripts.remote_workflow.jetson_pack.dispatch.deliver jetson
```

命令按[源码清单](../../scripts/remote_workflow/source_snapshot.py)传到该端固定的 `project/`，删除其中清单外的源码，再由远端逐文件复算 SHA-256。两边差集为空才退出 0。加 `--check` 只核对、不传输。固定目录须已存在。占用锁或目录被重定向时会拒绝执行。

禁止在远端改源或互传脚本。路径调整会改变快照，旧验证凭据不能沿用。

## 文件归属

- 脚本通过 `scripts.remote_workflow.jetson_pack.*` 导入，用小写下划线命名。版本、试次和时间写入配置与记录，不加到脚本名中。
- A–C 按同号[任务书](tasks/C-08.md)、[报告](reports/C-08.md)和[验收](acceptance/C-08.md)追溯。D–J 按[修订归档](tasks/README.md#handoff)，每卡只有签收单和报告。正式专题报告由 [doc/report](../../doc/report/README.md) 收录。
- 原始数据、日志和凭据按原批次保留在 `output/`，第二轮在 [20261215T074500Z-topic11-r2](../../output/data/topic11-jetson-supplement-r2/20261215T074500Z-topic11-r2/)。历史全文与摘要见[来源表](reports/sources.csv)，已清理的旧部署见[恢复索引](reports/C-10.md#cleanup)，已删除的旧脚本见[取回方法](archive/README.md#old-code)。
- 归档中的行号只适用于当时版本。C-04 的观测器判定查[原计划](archive/remediation-v1.md)第 3.3 节“观测器扰动”。P2 旧确认文件查[迁移前快照](archive/README.md)内 `scripts/remote_workflow/edge_plan.py` 的 `validate_author_confirmation`，仅供追溯。
