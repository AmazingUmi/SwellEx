# 阶段 1 最终独立验收记录（`r2_id = 20261215T074500Z-topic11-r2`）

> **历史记录** · [B-02 任务书](../../tasks/B-02.md) · [验收索引](../../acceptance/README.md) · [当时的原件](../../../../output/data/topic11-jetson-supplement-r2/20261215T074500Z-topic11-r2/stage1/stage1_acceptance_final.md) · [来源与摘要](../../reports/sources.csv)
> 本文保留当时的判定和建议。文中相对路径以原件为准，后续进度见[专题导航](../../README.md)。

**总体判定：PASS（全部 S1-01 至 S1-05 缺口已闭环，R1 严格原方案状态永久保留为 `FAIL`）**

## 1 阶段 1 验收矩阵

| 编号 | 验收项 | 判定 | 实测对账结果 | 证据路径 |
| --- | --- | --- | --- | --- |
| S1-BASE | R1 标签、冻结文档、封存清单与三棵只读树完整性 | PASS | `HEAD == topic11-round1-measured^{commit}`（`c2e61c13…`）；7 份冻结文档逐字节一致；6,200 文件 / 487,842,352 B 匹配；`integrity_closing_check.json` 证实开工至阶段 1 收尾三棵只读树 0 变更、核心业务代码 0 改动 | `diagnosis/integrity_baseline.json`、`diagnosis/integrity_closing_check.json` |
| S1-KEYS | 942 有效记录 / 945 尝试 / 3 失效原件 + 计划/汇总表全双射 | PASS | 预期 942（666 时延 + 276 功耗）与 `markers`、`records`、`raw/{15W,10W}/plan.json`（各 471）及 R1 4 份汇总表（666/222/276/92）双向差集均为 0；3 条失效原件独立隔离 | `stage1/coverage_audit.json`、`diagnosis/coverage_diff.json`、`diagnosis/records.csv`、`diagnosis/attempts.csv` |
| S1-01 | 逐键复用台账与组级成员映射覆盖 | PASS | `reuse_decisions.csv` 共 7,449 行唯一裁决、0 重复、0 未解冲突；666/666 时延键与 276/276 功耗键 100% 在 `scope="key"` 覆盖（5,262/5,262 预期键×指标，0 缺 0 增）；18 条合法跳过 1 Hz 回放以 `LEGAL_SKIP`（54 行）严格区分于 0；`stage1/group_member_map.csv` 显式链接全部 222+92+92 组至成员键；已修复 Group C 的 216→228、总能耗 `RECOMPUTE`、`<1 LSB` 一致性与 30 RSS 切分（13 Q3 `SUPPLEMENT_NEW` + 17 `UNVERIFIED_WITHDRAW`） | `diagnosis/reuse_decisions.csv`、`diagnosis/reuse_decisions_summary.json`、`stage1/coverage_audit.json`、`stage1/group_member_map.csv` |
| S1-02 | 全流预测回连（`C-CHK-07`、`D-08`）与 `R2-P1-10` 离线闭环 | PASS | 在 `haiqin` 冻结 `uv` 环境独立复算 666 时延（455,400 窗）、279 满载（910,215 窗）、261 实测 + 18 跳过 1 Hz（15,660 窗）、18 快检（180 窗）：0 非有限、0 回绕错、0 TRT 引擎失配；同路径最大差 ≤0.715 mm，跨线程 `cpu1` 最大差 1.431 mm，Q3 回绕后首 10 窗最大差 0.119 mm，跨轮/跨档差 0.0 m；`R2-P1-10` 证实 59.84% 1 Hz 唤醒窗较时延均值慢 >25% | `stage1/prediction_reconciliation.csv`、`stage1/prediction_reconciliation_summary.json`、`stage1/r2_p1_10_onehz_wakeup_latency.csv` |
| S1-03 | 180 项历史检查/发现/建议唯一闭环 | PASS | `stage1/findings_resolution.csv`（同步镜像 `diagnosis/findings_resolution.csv`）覆盖全部 114+30+36=180 项，0 推诿、0 冲突残留（15 项人工归并）、0 空/非标准码、0 通配符/断链，100% 证据路径经磁盘存在性校验；35 项子组衍生项单列于 `stage1/findings_extra_subagent_items.csv` | `stage1/findings_resolution.csv`、`stage1/findings_extra_subagent_items.csv` |
| S1-04 | 范围预登记 `scope-v2.json` 与差异说明 | PASS | 保留 `diagnosis/scope-v1.json` 只读；`scope-v2.json` 严格分离 `hard_gates_immutable` / `mesoi_candidates` / `instrument_quality_targets_candidates`，解耦 C-E02 预热与观测器触发，明确 C-E05 新增路径强制全 700 窗验证，澄清 1 LSB 非绝对不可测下界并补入 `cpu4` 能耗 `GROUP_RETEST` 触发与功耗预热/基线/INA3221 规则，清晰切分 33→16 项 `SUPPLEMENT_NEW` | `stage1/scope-v2.json`、`diagnosis/scope-v2.json`、`stage1/scope_v1_to_v2_diff.md` |
| S1-05 | 116 正式保真 + 24 探针谱系及文档一致性 | PASS | 140 行谱系无未知项；`diagnosis.md` 与 `gemini_review.md` 全部数字与台账逐项一致；R1 严格原方案 `FAIL`（12 `cpu4` CV 失败、12 历史 CSV 保真失败）永久保留 | `diagnosis/lineage.csv`、`diagnosis/timeline.csv`、`diagnosis/diagnosis.md`、`diagnosis/gemini_review.md` |

## 2 与工作区阶段 2 代码的边界说明
- 接手前 Sonnet 已在工作区生成第一波阶段 2 编码（未提交，已完整备份于 `goal/takeover_snapshot/`），本阶段 1 验收仅依据 R1 只读原始数据与阶段 1 独立脚本作出，未将未验收的阶段 2 模块视为阶段 1 证据。
- 阶段 1 现已正式闭环，按总目标规范自动转入阶段 2 的统一契约冻结、代码整改集成、Pilot 重设计、全量离线测试与独立验收。
