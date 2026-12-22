# 专题 11 历史版本与路径对照

[返回专题导航](../README.md) · [迁移清单](paths.csv) · [历史报告来源](../reports/sources.csv)

## 任务编号对照

[旧编号与阶段编号](task-ids.csv)对应最初拆出的 29 份待办任务书。历史工作按原报告补录到 A–C，不占用这 29 个编号。批次、试次、P0–P3、V1–V7 与 C-E01 至 C-E05 沿用原件标识。当前接手以[阶段总表](../tasks/README.md#stages)为准。

## 完整历史文档

[22 份历史阅读版](records/README.md)按任务号归档。署名、结论与旧试次身份沿用原文，导航和相对链接随目录调整。旧路径、旧摘要、新路径、新摘要与原始文件见[来源表](../reports/sources.csv)。跨任务记录按各自适用范围引用。

## 按批次查找

- 第一轮 `20261212T171211Z-topic11` 的[预注册方案](task-spec.md)、[执行手册](task-spec-detailed.md)和[正式报告](../../../doc/report/11-jetson-edge-deployment-report.md)保留历史表述。链接指向整理后的文件。逐字原件从本地标签 `topic11-round1-measured`（`c2e61c13a60f2d3b62149f76380a9fe599389515`）读取，例如 `git show topic11-round1-measured:doc/topic11-task-spec.md`。
- 第二轮 `20261215T074500Z-topic11-r2` 的 [P2 v2.4 交接](p2-v2.4-handoff.md)只记录当时的任务。试次 6676 的结果、来源和当时的工作区差异见[复测报告](records/C-08-report-p2-v2.4.md)。不要用历史授权文字重新派发。
- [原第二轮整改计划](remediation-v1.md)是 2026-12-16 精简前的全文，仅改了链接目标。原文 SHA-256 为 `f143c66b7de46bca1bdbaf7aa6a49f47ff2b401c3b6d39ce5a032e6731d114f3`。更早的迁移前版本为下述快照中的 `doc/topic11-remediation-plan.md`，SHA-256 为 `d103c5e722467b82686efe157d8e3c4c9ca74db2585cc2fd0677f6a2ca9abbb6`。其中代码链接的行号只对应当时版本。现行方法见[测量与验收方法](../tasks/remediation.md)。
- 历史数据包内的 `supplementary/topic11-asset-plan.csv` 是协议路径。当前仓库入口是 [configs/asset-plan.csv](../../../scripts/remote_workflow/jetson_pack/configs/asset-plan.csv)。历史包的文件名、运行 ID 和签名未改写。

<a id="old-code"></a>

## 已删除的旧脚本

首轮打包器 `bundle.py` 和 `runner.py` 的首轮子命令已从现行工程移除。历史实现位于标签 `topic11-round1-measured` 和提交 `b72489fc3c320f5ca4d5975230f9c1c5e21a9586` 的 `scripts/remote_workflow/edge_benchmark/`，可只读查看。迁移表仍保留移除前的路径。

```bash
git show topic11-round1-measured:scripts/remote_workflow/edge_benchmark/pack_haiqin_bundle.py
```

## 如何核对迁移

[paths.csv](paths.csv) 中的路径相对项目根目录。用旧路径查找当前文件，或用新路径反查 Git 历史。记录包括迁移的 71 个文件和原位更新的 9 个入口、索引及说明。第三列为迁移前工作区字节的 SHA-256，末列标识它与 `b72489fc3c320f5ca4d5975230f9c1c5e21a9586` 的关系。标为 `modified` 或 `untracked` 的内容不能只从该提交重建。

为保留整理前未提交的内容，本机另存[迁移前文件快照](../../../output/data/topic11-layout-20261216/before.tar.gz)，仅覆盖表内 80 个文件。归档 SHA-256 为 `2526056766333719290762fba1215471827a2a032963f4f4f715521b750d496e`。这是目录调整前的工作区副本，不能代替某次实测的源码凭据。可用以下只读命令核对单个文件。

```bash
tar -xOf output/data/topic11-layout-20261216/before.tar.gz scripts/remote_workflow/edge_dispatch.py | shasum -a 256
```

`output/` 属于本机证据目录，Git 检出不会带回这些原件。历史报告或日志中的旧命令仅适用于相应旧快照。
