# 专题 11 总任务书 · Jetson 边缘部署

**2026-12-17 · 方案 B 的 [D 阶段](#phase-d)、[E 阶段](#phase-e)及 [F 阶段](#phase-f) 均已独立签收 PASS。** E-05 采用 v02 更正，其余为 v01。[G 阶段](../reports/README.md#phase-g)采用 G-01、G-02 v01 和 G-03、G-04 v03。[H 四卡 v03](../reports/README.md#phase-h)及 [I 三卡](../reports/README.md#phase-i)均已独立签收 PASS。[J 阶段](../reports/README.md#phase-j)已下达，J-01 至 J-04 独立签收 PASS。最终四项裁决见 [J-05 签收单](../../../output/data/topic11-plan-b/v01/J-05/receipt.json)。[单卡接手指令](#start) · [交接规则](#handoff) · [旧编号对照](../archive/task-ids.csv)

**这是科研验证。任务书定要求，脚本记录事实，逐项验收后才移交。** 接手时先查[当前记录](#records)，再按本卡标准核对。

<a id="stages"></a>

## 阶段总表

任务号由阶段字母和阶段内序号组成。方案 B 是本次选定的研究范围。原批次、试次、P0–P3、V1–V7 和研究问题编号保持不变。

| 阶段 | 项数 | 工作进度与交付边界 |
| --- | ---: | --- |
| [A 第一轮部署与测量](#phase-a) | 3 | 双档测量与独立验收完成，整包 FAIL |
| [B 第二轮诊断与整改](#phase-b) | 3 | 初稿审阅要求大修，历史对账与原快照离线复验通过 |
| [C 15 W 试跑与工程交接](#phase-c) | 11 | P2 复测完成，P3 止于准备。目录和任务书已整理 |
| [D 范围与证据登记](#phase-d) | 2 | v01 两项均已独立签收 PASS，仅覆盖范围登记与本地证据盘点 |
| [E 历史结果复核](#phase-e) | 5 | 五项历史复核交付 PASS，R1 整包 FAIL 不变 |
| [F 部署工程与离线验收](#phase-f) | 6 | 六项均已独立签收 PASS，[F-06](../../../output/data/topic11-plan-b/v01/F-06/receipt.json)仅确认离线候选就绪，未签发实机凭据 |
| [G 参数确认与计划冻结](#phase-g) | 4 | 四卡签收 PASS，已封存 15 W 单档正式计划，现用 G-03、G-04 v03 |
| [H 正式验证](#phase-h) | 4 | 四项独立签收 PASS，见 [H-04 交接](../reports/v03/H-04.md)。原 v01 失败保留 |
| [I 正式采集与资源复核](#phase-i) | 3 | I-01 v02、I-02 和 I-03 v01 独立签收 PASS。I-01 v01 失败保留 |
| [J 汇总、报告与签收](#phase-j) | 5 | [补充报告](../../../doc/report/11-jetson-plan-b-report.md)已交付，工程、冻结范围和论文资格分签 |

## 要回答的问题

专题 10 给出了 CPK-Net 在不同拟合密度下的测距误差。[第一轮](../../../doc/report/11-jetson-edge-deployment-report.md)在 Jetson Orin NX 16GB Super 上回放 SwellEx-96 S5 的 21 通道声压。专题 11 要判断模型迁移后能否按秒更新、保留预测精度，并量化实际部署成本。

**预期交付**为一份独立补充报告、一张 15 W Q3 主表、两幅图和逐条可追溯的结论。模型可以比基线慢。无法分辨的差异如实报告。必测项失败不得判为合格。

| 原研究问题 | 方案 B 保留的证据 | 判定边界 |
| --- | --- | --- |
| C-E01 体积与内存 | 旧静态载荷、实装文件，新进程首输出与稳态资源 | 小于 1 MiB 仅判注明定义的推理张量。R1 全部 30 份 RSS 不作洁净峰值 |
| C-E02 实时性 | R1 双档完整时延与独立 1 Hz 唤醒记录 | 三轮各 700 窗，整窗均 <1,000 ms。三轮均值样本 CV <10% 单判。Q3 等待 9 s、中心滞后 4.5 s 分列 |
| C-E03 后端比较 | 同档同后端的历史均值、合并 P99、最慢窗及失败 | CPU4 和抽样组单列。不追加线程归因试验 |
| C-E04 密度与能耗 | 历史配对、满载总量与增量、1 Hz VDD_IN 模组输入功率 | 保留符号、未分辨项和满载稳态功率 CV <10% 门槛。不新增功耗、检索或 10 W 采集 |
| C-E05 预测保真 | 逐窗核对历史参照和本次实际依赖 | 每条 700 窗。FP32 绝对 ΔMAE ≤0.05 m。连续输出另验最大逐窗差 ≤0.50 m，离散输出另验同权重分数或模糊面的最大绝对差 ≤1×10⁻⁴。加速相对板端 GPU FP32 绝对 ΔMAE ≤0.50 m |

### 工作边界

- **历史支线**复用 [B-02](B-02.md) 的[历史对账材料](../acceptance/B-02.md)，核对来源与适用范围。R1 批次 `20261212T171211Z-topic11` 整包仍为 `FAIL`。保留 12 组 CPU4 时延 CV 失败和 12 条历史 FP32 失败。历史数字是核对线索，不预填验收结果。
- **新增主线**仅限 15 W，`cpk_Q3_full` 与 `cpk_Q3_sparse`（100% 和 12.5%）各测 `cpu1`、`trt_accel`。每组合 3 次独立启动，共 **12 个正式内存键**。空壳与脉冲仅作仪器对照。GPU FP32 只作保真参照。六条数值依赖均已在 H v03 新验。
- **范围变更**只重开 B-02 原范围登记中受影响的部分。原 13 资产内存候选、旧 P3 自动续跑、CPU4 机制、Bartlett 分块、精简加载器、引擎重建、跨档能效重测、全量重跑均不在本版。扩大范围须另立修订，不能在失败后临时删键。
- **试跑证据**来自第二轮 `20261215T074500Z-topic11-r2` 的[15 W P2 v2.4](../reports/C-08.md)，试次 6676 已验收 41 项。功耗两种采样周期均未选定。[旧 P3](../../../scripts/remote_workflow/jetson_pack/configs/pilot-plan-15w-p3-v2.5.json)含 LD 和 Bartlett，未覆盖全部四条内存路径。[旧参数](../../../scripts/remote_workflow/jetson_pack/configs/recommended_parameters.json)只作候选。正式证据见[本批版本](#phase-j)。
- 通用方法与门槛见[测量与验收方法](remediation.md)。结论只限该板卡与 S5 回放，论文仓保持只读。

## 完成条件

- 历史五类问题逐项列明证据和例外。新增四条路径的保真、独立启动和资源结果须能按冻结键逐一复核。缺证时仅交付可核实部分。
- [J-01](J-01.md) 逐条裁决主张，[J-03](J-03.md) 独立复核一表两图，[J-04](J-04.md) 交付补充报告。[J-05](J-05.md) 分别签收历史原判、工程完整性、冻结范围和论文采用资格。只在工程与冻结范围均通过时宣布方案 B 验收通过。

## 历史工作与结论

A–C 按当时的报告、验收和交付清单追溯。上游表示工作来源，失败也可以成为后续整改的依据。归档不改变原判，不要求重新执行或补签。每行可直接打开同号报告和验收页。

<a id="phase-a"></a>

### A　第一轮部署与测量

| 子任务 | 历史状态 | 直接上游 | 报告与验收 |
| --- | --- | --- | --- |
| [A-01 第一轮资产与部署准备](A-01.md) | 已完成 | 无 | [报告](../reports/A-01.md) · [验收](../acceptance/A-01.md) |
| [A-02 第一轮双档测量与报告](A-02.md) | 已交付 | [A-01](A-01.md) | [报告](../reports/A-02.md) · [验收](../acceptance/A-02.md) |
| [A-03 第一轮独立验收](A-03.md) | 已验收，整包 FAIL | [A-02](A-02.md) | [报告](../reports/A-03.md) · [验收](../acceptance/A-03.md) |

<a id="phase-b"></a>

### B　第二轮诊断与整改

| 子任务 | 历史状态 | 直接上游 | 报告与验收 |
| --- | --- | --- | --- |
| [B-01 整改范围与计划审阅](B-01.md) | 审阅完成，初稿须大修 | [A-03](A-03.md) | [报告](../reports/B-01.md) · [验收](../acceptance/B-01.md) |
| [B-02 第二轮阶段 1 历史证据对账](B-02.md) | 对账通过 | [B-01](B-01.md) | [报告](../reports/B-02.md) · [验收](../acceptance/B-02.md) |
| [B-03 第二轮阶段 2 软件整改与复验](B-03.md) | 离线复验通过 | [B-02](B-02.md) | [报告](../reports/B-03.md) · [验收](../acceptance/B-03.md) |

<a id="phase-c"></a>

### C　15 W 试跑与工程交接

| 子任务 | 历史状态 | 直接上游 | 报告与验收 |
| --- | --- | --- | --- |
| [C-01 P0 功能试跑与独立复验](C-01.md) | 第三次通过，前两次失败 | [B-03](B-03.md) | [报告](../reports/C-01.md) · [验收](../acceptance/C-01.md) |
| [C-02 P0 工程收尾与 P1 离线准备](C-02.md) | 离线验收通过 | [C-01](C-01.md) | [报告](../reports/C-02.md) · [验收](../acceptance/C-02.md) |
| [C-03 P1 连续试跑首试](C-03.md) | 第 13 项失败，已停派 | [C-02](C-02.md) | [报告](../reports/C-03.md) · [验收](../acceptance/C-03.md) |
| [C-04 交换空间标定与 P1 整批重试](C-04.md) | 专项完成，重试通过 | [C-03](C-03.md) | [报告](../reports/C-04.md) · [验收](../acceptance/C-04.md) |
| [C-05 Bartlett 退出恢复专项](C-05.md) | 离线验收通过，归因未定 | [C-04](C-04.md) | [报告](../reports/C-05.md) · [验收](../acceptance/C-05.md) |
| [C-06 P2 连续初测](C-06.md) | 36 项通过，保留资源告警 | [C-05](C-05.md) | [报告](../reports/C-06.md) · [验收](../acceptance/C-06.md) |
| [C-07 P2 离线整改与复测预算](C-07.md) | v2.2–v2.4 离线准备完成 | [C-06](C-06.md) | [报告](../reports/C-07.md) · [验收](../acceptance/C-07.md) |
| [C-08 P2 v2.4 整表复测与独立核对](C-08.md) | 41 项通过，功耗周期未定 | [C-07](C-07.md) | [报告](../reports/C-08.md) · [验收](../acceptance/C-08.md) |
| [C-09 P3 v2.5 候选计划与离线检查](C-09.md) | 旧版离线通过，现存计划未获实机验收 | [C-08](C-08.md) | [报告](../reports/C-09.md) · [验收](../acceptance/C-09.md) |
| [C-10 整理 Jetson 工程包与历史文档](C-10.md) | 目录迁移完成 | [C-09](C-09.md) | [报告](../reports/C-10.md) · [验收](../acceptance/C-10.md) |
| [C-11 拆分任务书与统一交接](C-11.md) | 文档整理完成 | [C-10](C-10.md) | [报告](../reports/C-11.md) · [验收](../acceptance/C-11.md) |

## 方案 B 任务与依赖

**每项须核验本行全部直接上游。** D-02 后，E 的五项互相独立，也可与 F-01 并行。E 可单独交付。只整理历史材料时，J-01 至 J-04 仅可制作局部审阅稿，缺失的正式依赖逐项标明，不签整卡通过。

F-03 与 F-04 分目录开发。H-02 与 H-03、I-02 与 I-03 分别独立复核。相同设备和同一冻结快照只允许一个执行者。

<a id="phase-d"></a>

### D　范围与证据登记

v01 的 [D-01 签收单](../../../output/data/topic11-plan-b/v01/D-01/receipt.json)与 [D-02 签收单](../../../output/data/topic11-plan-b/v01/D-02/receipt.json)均为 `PASS`，科学判定均为 `N/A`。见[两项报告](../reports/README.md#phase-d)。R1 整包仍为 `FAIL`。四条路径及轮数待 G-03 定稿，远端实物尚未复验。

两份签收单记录了执行时的总任务书摘要。核对该版本可用 `git show 9ccfdb7:doc/topic11/tasks/README.md`。

| 子任务 | 工作类型 | 直接上游 |
| --- | --- | --- |
| [D-01 登记方案 B 边界](D-01.md) | 本地 | [B-02](B-02.md)、[C-08](C-08.md)、[C-11](C-11.md) |
| [D-02 盘点批次与原件](D-02.md) | 本地 | [D-01](D-01.md) |

<a id="phase-e"></a>

### E　历史结果复核

[E 阶段报告与签收单](../reports/README.md#phase-e)逐卡列出科学判定。五项交付均为 `PASS`。E-05 v02 已更正 Q3 Niu-FNN 的跳档标注，保留 v01 原签收。历史例外仍按原路径处理，未签发新验证凭据。

本批 E、F-01 执行时的总任务书和专题导航可用 `git show 822692b:doc/topic11/tasks/README.md` 与 `git show 822692b:doc/topic11/README.md` 核对。F-01 清单取自该干净基线，后续新增报告及导航更新不回写旧摘要。

| 子任务 | 工作类型 | 直接上游 |
| --- | --- | --- |
| [E-01 历史保真与前端](E-01.md) | 复核 | [D-02](D-02.md) |
| [E-02 历史时限与重复性](E-02.md) | 复核 | [D-02](D-02.md) |
| [E-03 静态体积与旧内存](E-03.md) | 复核 | [D-02](D-02.md) |
| [E-04 历史功耗与能耗](E-04.md) | 复核 | [D-02](D-02.md) |
| [E-05 基线与代理点](E-05.md) | 复核 | [D-02](D-02.md) |

<a id="phase-f"></a>

### F　部署工程与离线验收

[F-01 至 F-06 的报告与签收](../reports/README.md#phase-f)覆盖调用链、预登记、开发、独立复算与候选快照验收。[38 项对照表](../../../output/data/topic11-plan-b/v01/F-06/gap-checks.csv)列出 16 项整改、9 项待证的离线依据与实机边界，以及 13 项保留能力。F-06 首轮缺两份引擎，补充授权只读取件后在同一快照补验通过。未启动实机确认。

| 子任务 | 工作类型 | 直接上游 |
| --- | --- | --- |
| [F-01 追踪迁移后调用链](F-01.md) | 本地 | [D-02](D-02.md) |
| [F-02 确定测量方法与预算](F-02.md) | 本地 | [F-01](F-01.md) |
| [F-03 收窄计划与调度](F-03.md) | 开发 | [F-02](F-02.md) |
| [F-04 板端验证与执行](F-04.md) | 开发 | [F-02](F-02.md) |
| [F-05 独立审计与负例](F-05.md) | 开发 | [F-03](F-03.md)、[F-04](F-04.md) |
| [F-06 新快照工程验收](F-06.md) | 离线 | [F-05](F-05.md) |

<a id="phase-g"></a>

### G　参数确认与计划冻结

[四卡报告与签收](../reports/README.md#phase-g) · [v03 冻结清单](../../../output/data/topic11-jetson-supplement-r2/topic11-plan-b-v01/frozen/2c83ee4d4e1500fa03cf1c95c836525f1fdcd14cd34329168c34b469b192e62b/freeze_manifest.json) · [v03 正式计划](../../../scripts/remote_workflow/jetson_pack/configs/formal-plan-b-v03.json)。G 阶段只完成 15 W 参数确认和工程准备。H-01 另行下达后，按原任务要求重新核对现场、档位、两端交付和冻结身份。G 阶段执行时的总任务书可用 `git show 7dbc278:doc/topic11/tasks/README.md` 核对。准备快照后的报告及导航变动只涉及文档，不回写历史摘要。

接手时核对 [F-06 签收单](../../../output/data/topic11-plan-b/v01/F-06/receipt.json)、[就绪清单](../../../output/data/topic11-plan-b/v01/F-06/readiness.json)、[确认计划](../../../scripts/remote_workflow/jetson_pack/configs/pilot-plan-b-v01.json)与 [F-02 预算](../../../output/data/topic11-plan-b/v01/F-02/limits.csv)。F-06 验收快照对应提交 `b6cf665`。区分后续导航更新与执行文件变化，保留原快照摘要。G-01 已按一次性指令执行，禁止重派。

| 子任务 | 工作类型 | 直接上游 |
| --- | --- | --- |
| [G-01 必要参数独立确认](G-01.md) | 上板 | [F-06](F-06.md) |
| [G-02 确认数据独立判读](G-02.md) | 复核 | [G-01](G-01.md) |
| [G-03 定稿键表与冻结范围](G-03.md) | 本地 | [E-01](E-01.md)、[G-02](G-02.md) |
| [G-04 准备门禁与封存](G-04.md) | 离线 | [G-03](G-03.md) |

<a id="phase-h"></a>

### H　正式验证

**历史验证**　[v01 原号](../reports/v01/H-01.md) 在 V3 回包中断，整次 FAIL，保留[原签收单](../../../output/data/topic11-plan-b/v01/H-01/receipt.json)。[v02 原令](../../../output/data/topic11-plan-b/v02/instruction.txt)仅将文件复制从机时中分离，允许同号续传与重试。V7 上传单列，复算仍限 300 秒。实机计算只执行一次。新号 [H-01 v02](../reports/v02/H-01.md) 已签发凭据，H-02、H-03 仅使用同号原件。

**v03 正式验证**　按[重测指令](../../../output/data/topic11-plan-b/v03/instruction.txt)重新冻结。[H-04 签收单](../../../output/data/topic11-plan-b/v03/H-04/receipt.json) · [凭据核验](../../../output/data/topic11-plan-b/v03/H-04/release.json) · [逐键绑定](../../../output/data/topic11-plan-b/v03/H-04/bindings.csv)。验证号 `20261217T114936Z-verify-15W-2c83ee4d-32bb`。仅正式 V5 和同计划 I-01 的系统 MemAvailable 降幅记录原值与差值，不设判退上限。旧失败、交换、RSS、温度、采样及时间门槛保持不变。

**v03 身份**　[G-04 门禁](../reports/v03/G-04.md)与[签收单](../../../output/data/topic11-plan-b/v03/G-04/receipt.json)对应 2,037 件快照，H-01 两端交付 2,038 件，仅新增门禁报告。按[裁决](../../../output/data/topic11-plan-b/v03/G-03/decisions.csv)、[六条依赖](../../../output/data/topic11-plan-b/v03/G-03/verification_expected.csv)、[十二键](../../../output/data/topic11-plan-b/v03/G-03/run_expected.csv)和[预算](../../../output/data/topic11-plan-b/v03/G-03/budget.csv)核对。

**v01 历史记录**　[G-04 签收单](../../../output/data/topic11-plan-b/v01/G-04/receipt.json)和[门禁报告](../reports/v01/G-04.md)对应提交 `a03c425` 的 2,020 件快照。报告本身和后续导航在冻结之后写入。接手时按[重验规则](#snapshot)核对实际差异，保留原摘要。先读 [G-03 裁决](../../../output/data/topic11-plan-b/v01/G-03/decisions.csv)、[验证依赖](../../../output/data/topic11-plan-b/v01/G-03/verification_expected.csv)、[正式键表](../../../output/data/topic11-plan-b/v01/G-03/run_expected.csv)与[分项预算](../../../output/data/topic11-plan-b/v01/G-03/budget.csv)。

1. **派发前**　另行下达 H-01 后，先查[原记录与锁](#records)，按[固定目录交付](../README.md#delivery)核对两端源码和 16 件 `bundle/` 输入。另按冻结清单逐件核对 Jetson 的 2 个 `plan_files` 和 26 个 `parameter_files`。[板端 V1](../../../scripts/remote_workflow/jetson_pack/dispatch/plan.py) 会从 `project/` 按相对路径读取文件。其中 24 个参数文件位于 `output/data/`，不随源码交付。只将缺件从本地按原路径补至 Jetson 的 `project/output/data/`，复核大小与 SHA-256。遇符号链接、冲突或缺证即停，不覆盖原件。
2. **一次验证**　15 W 单档，V1–V7 共用一个验证号，期间保持三端交付版本不变。V4 对 Q3 全量、稀疏各按 CPU1、原生 GPU FP32、TRT 加速顺序新验，每路 700 窗，六路均为 `execute_r2`。V5 只验证四路径的窗口 300–349。整批从派发起计时，典型 1,480 秒、保守 4,780 秒、硬限 22,560 秒，含冷却、探针、SSH 收尾与 V7 交叉复核。各项时限同时生效。
3. **签发后**　H-01 签收后，H-02、H-03 可在 haiqin 并行独立复算同批封存预测，不再次推理。两支签收后 H-04 逐键回连六条依赖，按实际签发时刻核对 86,400 秒期限。分别列出人工等待、I-01 全流程余量和其中的 4,200 秒机时硬限。12 键只核绑定，正式采集须另行下达。

| 子任务 | 工作类型 | 直接上游 |
| --- | --- | --- |
| [H-01 一次完整验证 V1–V7](H-01.md) | 上板 | [G-04](G-04.md) |
| [H-02 CPU1 保真复核](H-02.md) | 复核 | [H-01](H-01.md) |
| [H-03 GPU 与 TensorRT 复核](H-03.md) | 复核 | [H-01](H-01.md) |
| [H-04 核验凭据与允许键](H-04.md) | 本地 | [H-02](H-02.md)、[H-03](H-03.md) |

<a id="phase-i"></a>

### I　正式采集与资源复核

**当前停点**　[原运行失败](../reports/v01/I-01.md)后，按新凭据另号完整重测。采用 [H-04 v03](../reports/v03/H-04.md) 和 [G-03 v03 预算](../../../output/data/topic11-plan-b/v03/G-03/budget.csv)。批次 `topic11-plan-b-v01`，运行 `20261217T122519Z-run-15W-2c83ee4d-09bf`，唯一段 seg_001。12 键一次通过。已封存，禁止重复派发。原件在 Git 之外。

[采集签收](../../../output/data/topic11-plan-b/v02/I-01/receipt.json) · [启动与 RSS 签收](../../../output/data/topic11-plan-b/v01/I-02/receipt.json) · [身份与资源签收](../../../output/data/topic11-plan-b/v01/I-03/receipt.json)。后续须另行下达 J，按[依赖表](#phase-j)核对 E 五卡、H-04 v03 及两支独立结果。以下保留操作依据。

1. **先查原作业和余期。** 按[任务记录](#records)和[恢复规则](#recovery)查三端 I-01 运行、进程、锁、封存与收件情况。已有作业按原号处理。新采集须按原凭据的 UTC 截止时刻重算余量，覆盖 I-01 全流程 20,400 秒和仍需等待的时间。最迟建议启动时刻见 [H-04 交接](../reports/v03/H-04.md)。时间不足或凭据失效，停止新派发，已封存原件仍可取回。
2. **核对两端。** 首次执行前确认空闲，按[固定目录交付](../README.md#delivery)重新核对两端代码。纯文档变动保留历史快照摘要。核对两端各 16 件输入、[15 W 实态](remediation.md#mode)及部署后三端各至少 8 GiB 空间。按同一验证号核实 Jetson 的 V4 步骤记录及预测、haiqin 的 H-01 任务记录及 V7 核过的 52 件原件。确认 haiqin 能以 `jetson` 别名非交互直连，三端可用 rsync。
3. **报告后派发。** 先报计划与凭据身份、当前余期、12 键顺序、设备实态、预算及停点。三轮各按全量 CPU1、全量 TRT、稀疏 CPU1、稀疏 TRT 执行，均为独立进程，`repeat=1`。机时典型 810 秒、保守 2,460 秒、累计硬限 4,200 秒。单键净时最多 180 秒、含冷却最多 300 秒，全运行协调最多 600 秒。含失败段及末段累计，恢复不重置。

本次实际执行命令如下，仅供按原号追溯。恢复条件见 [I-01](I-01.md#resume)。

```bash
PLAN_JSON=scripts/remote_workflow/jetson_pack/configs/formal-plan-b-v03.json
VERIFICATION_JSON=output/data/topic11-jetson-supplement-r2/topic11-plan-b-v01/verification/20261217T114936Z-verify-15W-2c83ee4d-32bb/verification.json
./scripts/run.sh base_pack edge-benchmark run --plan "$PLAN_JSON" --mode 15W --verification "$VERIFICATION_JSON"
```

**慢网与停点**　正常流程自动收件。[正式采集传回](../../../scripts/remote_workflow/jetson_pack/verification/collection.py)由 haiqin 直取 Jetson 封存件，再传回本地。当前 haiqin 收件与复算调用、本地 rsync 调用各限 300 秒，和 H-01 的文件重试机制分开。超时或断线先查 `status`、两端记录及收件进程，保留 haiqin 和本地的 `.partial/`。确认原段已封存、仅待传回且无活动收件时，才按原号 `fetch`。文件传输单列，不暂停凭据时钟。仅按 [I-01 的有序暂停条件](I-01.md#resume)补未测键。

I-01 独立签收后，I-02 与 I-03 在 haiqin 冻结环境并行复核，各自读取原件。I-03 先独立形成判定，不读 I-02 的汇总值。两卡分别独立签收后结束 I 阶段。J 阶段按后续指令单独下达。

| 子任务 | 工作类型 | 直接上游 |
| --- | --- | --- |
| [I-01 单档正式采集与封存](I-01.md) | 上板 | [H-04](H-04.md) |
| [I-02 逐次重建启动与 RSS](I-02.md) | 复核 | [I-01](I-01.md) |
| [I-03 独立查验身份与资源](I-03.md) | 复核 | [I-01](I-01.md) |

<a id="phase-j"></a>

### J　汇总、报告与签收

**接手顺序**　按下表从 J-01 到 J-05 逐卡独立签收，首次交付均用 `v01`。先查本地与 haiqin 已有记录和产物，按[交接规则](#handoff)核实原件摘要及实际签收范围。数据与图件在 Git 之外，沿用原工作区。J 只处理封存证据、审阅表图、补充报告与工程收口，不连接 Jetson，不派发验证或采集。

| 证据 | 本批采用版本与用途 |
| --- | --- |
| 历史结果 | [D-01 范围](../reports/v01/D-01.md)、[E-01 至 E-04 v01、E-05 v02](../reports/README.md#phase-e)。交付通过与科学判定分列，保留失败及受限项 |
| 计划和验证 | G-01、G-02 v01，[G-03、G-04 v03](../reports/README.md#phase-g)，[H 四卡 v03](../reports/README.md#phase-h)。以 H-04 的原凭据、绑定表及签收范围核实运行时身份 |
| 正式启动 | [I-01 v02、I-02 和 I-03 v01](../reports/README.md#phase-i)。只取上节新号的完整 12 键。H-01 v01 与 I-01 v01 均为历史失败 |

凭据按原派发时刻核查，离线复核不续签。按[固定目录](#records)核实 haiqin 空闲，按需只向 haiqin 交付并核验 `project/`，使用冻结 uv。J-02 只导出审阅材料。J-03 由未参与该版制图的线程独立核验。J-05 另核作者批准，未获批准不得宣称论文已获采用许可。

| 子任务 | 工作类型 | 直接上游 |
| --- | --- | --- |
| [J-01 合并主张与底表](J-01.md) | 复核 | [E-01](E-01.md)、[E-02](E-02.md)、[E-03](E-03.md)、[E-04](E-04.md)、[E-05](E-05.md)、[H-04](H-04.md)、[I-02](I-02.md)、[I-03](I-03.md) |
| [J-02 一表两图](J-02.md) | 复核 | [E-01](E-01.md)、[E-02](E-02.md)、[E-03](E-03.md)、[E-04](E-04.md)、[E-05](E-05.md)、[J-01](J-01.md) |
| [J-03 表图独立验收](J-03.md) | 复核 | [J-01](J-01.md)、[J-02](J-02.md) |
| [J-04 补充报告](J-04.md) | 本地 | [J-01](J-01.md)、[J-03](J-03.md) |
| [J-05 收口与论文资格分签](J-05.md) | 离线 | [J-01](J-01.md)、[J-04](J-04.md) |

<a id="permission"></a>

## 工作权限

- **下达任务即同意该卡内必要的测试、校验和代码交付。** G-01、H-01 各同意一次本卡的上板执行。下达 [I-01](I-01.md) 即同意本次正式采集、同次恢复与取回。都不另索确认，也不要求授权文件。记录原指令和日期即可。
- 验证指令不包含正式采集。要求暂停实验时，不启动新实验。旧指令和旧签收不放行新任务。
- 仅 G-01、H-01、I-01 上板。开发卡只改本卡负责的源码、配置与测试。数值复核和绘图在 haiqin 冻结环境进行。
- 脚本不锁频、不改系统、不清缓存、不结束其他进程。

<a id="records"></a>

## 固定目录与任务记录

| 执行端 | 固定根目录 |
| --- | --- |
| Jetson | `/home/nvidia/cpk_edge_bench/SwellEx-topic11/` |
| haiqin | `/mnt/SDD/project/SwellEx_validation/SwellEx-topic11/` |

- 脚本只在本地修改，按[交付命令](../README.md#delivery)传到相应执行端的 `project/`，并只从那里执行。不得改址，旧部署只供追溯。
- 输入放 `bundle/`，记录放 `records/`，结果放 `results/`。缺失输入按白名单由 haiqin 直传 Jetson。Jetson 各任务共用根目录的 `.r2_device.lock`。
- 临测用 `tmp/<本次测试>/`，先把 `TMPDIR` 设为该目录的绝对路径。无论成败，留下日志后立即清理并核实。断线重连后确认进程已退出再清理。不得删除原件、记录或 `.partial/`。公共 `validate` 仍用自己的运行目录。

| 卡号与定位字段 | Jetson | haiqin |
| --- | --- | --- |
| G-01　`pilot_id` + `item_id` | `records/pilot/<pilot_id>/<item_id>/job_state.json` | 由 G-02 按原件复核 |
| H-01　`verification_id` + `step` | `records/verification/<verification_id>/steps/<step>/job_state.json` | V7 取 `records/H-01/<verification_id>/task.json` |
| I-01　`run_id` + `job_id` | `records/runs/<job_id>/job_state.json` | `records/I-01/<job_id>/task.json` |
| J-02　`revision` | 不上板 | `records/J-02/<revision>/task.json` |

Jetson 原件在 `results/` 下的同名子目录。haiqin 的 H-01、I-01 原件在 `results/<卡号>/<验证号或作业号>/data/`。记录含任务码、主机、运行号、UTC 起止时间、源码摘要、退出码和产物摘要。`status` 与 `exit_code` 只说明脚本执行情况，业务判定看 `verdict` 或原始结果。

<a id="recovery"></a>

### 开始与恢复

| 现场 | 怎么做 |
| --- | --- |
| 各端均无记录、锁和相关进程，本地也无运行目录 | 按首次执行处理 |
| 有派发痕迹（运行目录、锁、进程或结果），但记录缺失或冲突 | 停下核查，不得假设未执行 |
| 仍在执行 | 跟踪原任务，不重复派发 |
| 已退出，产物齐全 | 逐条对照任务书。退出码 0 不自动放行 |
| G、H 中断 | 查原项后停。重新执行须新下达该卡，不拼接旧步骤 |
| I 断线、待补传或有序暂停 | 按 [I-01](I-01.md#resume) 恢复 |
| 执行异常或审计失败 | 保留失败记录，查原因，不补写成功 |

I-01 的 `status` 返回值如下。

| 状态 | 退出码 | 含义与动作 |
| --- | ---: | --- |
| `OK` | 0 | 查看完成数、待补传标记和远端状态 |
| `NOT_STARTED` | 0 | 板端无记录且锁空闲。可用原运行号 `--resume-run` 首次派发 |
| `INTERRUPTED`、`UNKNOWN` | 1 | 停派，核对原主机、进程、锁和日志 |
| `UNSEALED` | 1 | 缺封存清单或结果。停派核查，不补传 |
| `REMOTE_UNREACHABLE` | 1 | 恢复连接后再查，不重派 |

本地按 `Ctrl+C` 的后果不同。

| 卡号 | 后果 |
| --- | --- |
| G-01 | 请求中止板端试跑，该批停派 |
| H-01 | 记录本次验证失败。按[H-01 的时限与核查要求](H-01.md)先查验证号、对应步骤记录和锁，确认远端已退出 |
| I-01 | 轮询时请求中止板端作业，留下的段不能补缺。需要暂停时用[有序暂停](I-01.md#resume) |

<a id="handoff"></a>

## 交接与验收

1. 读本卡、[当前记录](#records)和直接上游的[签收单](receipt.md)。首个修订用 `v01`。A–C 引用历史原件，不补签。
2. 执行会话最多把状态写到 `IN_PROGRESS`，注明待复核。由未参与执行的另一独立会话或本人核对后，才可写 `PASS`。如实复现的失败结果也可签收，原科学判定不变。
3. 只移交已核验的范围。缺证、输入变化或异常退回责任卡，并标出受影响的下游。无签收不放行，签收后也不自行启动下一卡。

| 本地路径（仓库相对） | 用途 |
| --- | --- |
| `output/data/topic11-plan-b/<revision>/<卡号>/` | 卡内 `<卡号>/文件名` 的实际位置，存表和 `receipt.json` |
| `archive/topic11/reports/<revision>/<卡号>.md` | 过程、结果分析与局限，引用签收单 |
| `output/figure/topic11-plan-b/<revision>/` | 图件 |

`receipt.json` 是唯一结论，D–J 不另设验收页。原始数据和日志留在原位。任务卡不回填结果链接，未启动的任务不预建报告。

<a id="snapshot"></a>

### 冻结后哪些变化要重验

G-04 冻结后，执行代码、配置或输入有变化就重新核验，[失效规则](remediation.md#p5)列出范围。只改 `doc/` 不影响放行，重新交付即可。同一阶段的 quick 与 smoke 之间不改任何快照文件。

### 三次板端停点

G-01、H-01、I-01 各自下达、各自验收。派发前列出计划号、准确键数、预计与上限机时和退出条件，核对[15 W 实态](remediation.md#mode)、环境、空间、锁、温度和后台进程。身份不符、预算不足、缺证或已有活动任务时不派发。设档由本人完成。

<a id="start"></a>

## 单卡接手指令

```text
在 SwellEx 按方案 B 处理 <修订号> 的 <卡号>。按该卡范围开展必要测试和校验。
读 AGENTS.md、archive/topic11/tasks/README.md、同目录的 <卡号>.md 和 receipt.md。先查任务记录，再查本卡进度、直接上游的签收和可用范围。
已有有效签收则报告并停止。执行会话最多写 IN_PROGRESS，PASS 由未参与执行的独立会话或本人复核后填写。
遇到缺证、范围不足或已有运行时先记录停点，不重复启动。只交付本卡，逐条记录核对结果、未决项和可接手的下游，完成后停止。
```
