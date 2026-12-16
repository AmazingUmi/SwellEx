# 专题 11 · 单任务签收单

[总任务书](README.md#handoff) · [执行记录与恢复](README.md#records)

D–J 每卡每修订只有一份 `receipt.json`，它是唯一结论。A–C 使用历史原件，不补造。

```json
{
  "revision": "v01",
  "task": "D-01",
  "task_spec_sha256": null,
  "upstream": [],
  "sources": [],
  "outputs": [],
  "checks": [],
  "status": "NOT_RUN",
  "scientific_verdict": "N/A",
  "accepted_scope": [],
  "blocked_scope": [],
  "issues": [],
  "resume": null,
  "next": [],
  "operator": null,
  "reviewer": null,
  "reviewed_utc": null
}
```

## 怎么填

- `task_spec_sha256` 记执行时的本卡摘要，签收后不因任务卡改动而回改。`upstream` 列直接上游及所取范围。
- `sources`、`outputs` 用路径和 SHA-256 引用原件，远端文件注明主机。纯文档卡不填运行号和退出码。
- `checks` 先记下达指令的原文和日期，再按标准编号列预期、实值、判定和依据。脚本退出码与业务判定分列，失败段保留原码。
- `status` 判交付。全部必需项满足才可 `PASS`。`PARTIAL` 只放行 `accepted_scope`。`NOT_RUN`、`IN_PROGRESS`、`BLOCKED`、`FAIL` 不放行。
- `scientific_verdict` 判研究结论，取 `PASS`、`FAIL`、`PARTIAL`、`UNVERIFIED` 或 `N/A`。例如 E-02 如实复现历史 CV 超限，交付可通过，原超限仍为失败。
- `operator` 填执行会话，最多把状态写到 `IN_PROGRESS`，在 `resume` 注明待复核。`reviewer` 填未参与执行的另一独立会话或本人，核对后才填 `PASS` 和 `reviewed_utc`。
- `next` 只列直接下游及其前提。

## 中断与修订

未完成时在 `resume` 写明任务记录位置、已核实步骤、最后错误和接手点，再按[恢复规则](README.md#recovery)处理。签收后有变更就开下一修订，引用可复用的原件，保留旧失败记录，只重核受影响部分。
