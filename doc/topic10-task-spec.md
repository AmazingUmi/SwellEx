# 专题 10 研发任务书：完整领域方法跨密度对齐基准与 `CPK-Net` 稀疏性能保持补强方案

> **文档状态**：**审阅修订稿（待确认执行档位，尚未启动）** — 承接专题 09 领域适应版全密度 `bs=16` 对齐矩阵闭环（commit `f1e61a1`，理论文档闭环 commit `deecc96`）与论文仓库 [`实验设计评估与补跑建议.md`](file:///Volumes/exDateDisk/projects/papers/paper2026-CPK/实验设计评估与补跑建议.md) 的三目标审视，将**三种完整领域方法的项目实现**（21 阵元 `ACA_Author`、KRAKEN 仿真预训练 `LD_Paper`、双环境仿真预训练 `MTCL_Paper`）与 `CPK-Net`（工程注册名 `complex_BridgeProtoNet`）纳入**严格同窗、跨密度、可审计**的统一实证体系。
>
> **承接实证底座**：
> - **常规 `base_pack` 跨专题账本**：专题 03–06（`1,514` 槽）+ 专题 07 补测（`132` 槽 / `192` 全平衡矩阵）+ 专题 08 JASA 补充与对称消融（`270` 槽 + `522` 检查点白盒探针）+ 专题 09 领域适应版全密度 `bs=16` 对齐（`204` 槽 + `6cee73f3` 逐槽核因子导出），全仓常规 `base_pack` 独立已验证槽位累计 **`2,120` 槽**；
> - **独立完整方法与统一 Q 资产底座（`datasets/paper_studies/`）**：专题 02 §6.1 已完成 `Q1–Q4 × {ACA_Author, LD_Paper, MTCL_Paper} × 3 种子` 共 **`36` 个 `100%` 全量正式运行**（`444` 份交付文件 SHA 验收 `PASS`，见 [`native-q-formal-report-20261109T094258Z/`](../output/data/topic02-full-methods-20261109/native-q-formal-report-20261109T094258Z/report/slots.md)）；`24` 份原生 `Q1–Q4` 目标/留出 HDF5 已归档于 `haiqin` 的 `datasets/paper_studies/native_q/v1/`（目录合计 `23.388 GiB`，含 LD 仿真源库与清单），两份纯仿真预训练源权重留存于既有 `runs/*/study/source/best.pt`（见 §2.1）。
> - **当前终态门禁锚点**：commit `f1e61a1` / `deecc96`（常规 `base_pack` 最终收口双门禁 Quick [`20261120T151301Z-base-full-all-all-3c8f89c1`](../output/data/20261120T151301Z-base-full-all-all-3c8f89c1/report.json) & Smoke [`20261120T152204Z-base-full-all-all-f87b9795`](../output/data/20261120T152204Z-base-full-all-all-f87b9795/report.json) 均 `PASS`，Smoke 的 `data_generation` 为 `SKIP`，`source_sha256 = dc80cebde9f71d22d61984fd58c1064702cb766ac551b8497f0ef8bfcb45a255`，`uv_lock_sha256 = fffb003561f1d581476a8f5cf7774a1c5e35e5377b3c7fd38d083c117c3fe45f`）。专题 10 正式训练以 §3.1 的顺序为准。先以三个 Native-Q 短门禁锁定 `topic10_code_sha256`，再落盘全部正式计划，最后以常规 `quick` 和 `smoke` 锁定 `topic10_source_sha256`。
> - **对应论文工作区**：`/Volumes/exDateDisk/projects/papers/paper2026-CPK`（只读参照；所有新增实验均在上游 `SwellEx` 工作区执行与审计，论文据审计终态更新主张与图表）。

---

## 1. 立项背景：现有实验对三项设计目标的满足度审计

对照论文现稿（[`02_formulation.tex`](file:///Volumes/exDateDisk/projects/papers/paper2026-CPK/texfile/sections/02_formulation.tex)、[`04_results.tex`](file:///Volumes/exDateDisk/projects/papers/paper2026-CPK/texfile/sections/04_results.tex)、[`05_discussion_conclusion.tex`](file:///Volumes/exDateDisk/projects/papers/paper2026-CPK/texfile/sections/05_discussion_conclusion.tex)、[`06_appendix.tex`](file:///Volumes/exDateDisk/projects/papers/paper2026-CPK/texfile/sections/06_appendix.tex)）及[`实验设计评估与补跑建议.md`](file:///Volumes/exDateDisk/projects/papers/paper2026-CPK/实验设计评估与补跑建议.md)，逐项盘点现有 `2,120` 个 `base_pack` 槽位与 `36` 个 `nativeq-target` 槽位的覆盖情况与关键缺口：

| 实验设计目标 | 现有实证覆盖 | 是否满足设计思路 | 核心缺口与审稿风险 | 专题 10 应对策略 |
|---|---|---|---|---|
| **目标一：完整领域方法比较** | 专题 09 覆盖 4 适应版神经基线 + GRNN + 2 MFP（全四档）；专题 02 §6.1 覆盖 3 完整方法（仅 `100%` 全量，`36` 槽） | **部分满足（存在窗口微差与层级倒置）** | 1. 完整 21 阵元 `ACA_Author`（`92.93 m`，Q1 `73.12 m`）与 KRAKEN 预训练 `LD_Paper`（`111.15 m`，Q2 `83.73 m`）远强于主表适应版（`143.75 / 139.20 m`），仅放附录 B 易受“弱化基线对照”质疑；<br>2. `Q1/Q2` 完整方法为满足 2 s MTCL 验证隔离，拟合窗比现有 `CPK-Net` 各少 10 个（`630/550` vs `640/560`），`80.17 vs 92.93 m` 非严格同窗配对差 | **Task 10.1b / 10.2b**：用 `val_gap_s = 2.0` 重跑 `CPK-Net` 在 `Q1/Q2` 的严格同窗基线（`Q3/Q4` 已同窗，直接复用）；将 3 完整方法升格为主比较序列，保留适应版作“实现方式敏感性”对照 |
| **目标二：训练样本稀疏后的性能保持** | 专题 08/09 完整覆盖 `CPK-Net`、等起点内部对照 `complex_FreqConformer_LD`（`80.20 -> 109.02 m`）与 7 适应/经典基线；**完整方法稀疏档为 0 槽** | **未满足（核心阻塞缺口）** | 1. 缺失 `ACA_Author`（`40.5M` 从头训练）、`LD_Paper`（`30.0M` 仿真预训练微调）、`MTCL_Paper`（`12.4M` 冻结骨干微调）在稀疏密度下的真实退化曲线，无法验证“从全量到最稀时，CPK-Net 相对完整领域方法的优势扩大、缩小还是反转”；<br>2. 固定 `100` 轮时，`CPK-Net` 的 `Q4` 从 `3,000` 降至 `400` 次更新（全量的 `1/7.5`），`MTCL_Paper` 在 `25%/12.5%` 每轮仅更新一次。最稀档拟合加验证标签仍为全量标签预算的 `30.4%–32.4%`，其中验证窗占当档已用标签的 `66.7%–69.7%` | **Task 10.1a（必需端点 `12.5%`）+ Task 10.2a（推荐扩展 `50%/25%`）** 补齐完整方法跨密度证据；**Task 10.3a/10.3b（可选增强）** 提供主表其余基线同窗对齐与 `12.5%` 更新步数匹配敏感性对照 |
| **目标三：网络模块消融** | 专题 06（`bs=64`, `120` 槽）+ 专题 08（`bs=16`, `105` 槽）+ 闭合 `25%/12.5%` `2×2` `SC-BRN × BatchSize` + `522` 检查点冻结读出探针 + `6cee73f3` 逐槽核因子 | **已满足（无需新增主线训练）** | 现稿已诚实限定 `CIPK` 开关同时包含频谱幅度、跨频共轭乘积、辅助损失与评估期对比度校准；在维持现有主张边界下无阻塞缺口 | **默认沿用现有消融证据（`0` 新增槽）**；仅将“仅频谱幅度 vs 仅滞后共轭乘积”子消融列为 **Task 10.3c 审稿预案** |

> **关键方法学解读红线（须写入专题 10 报告与论文新主表注脚）**：
> 1. **原生输入跨 `Q` 共享机制**：三种完整方法始终使用各自固定的原生声学输入（`ACA_Author`：`1 s` 21 阵元全频带 `0–750 Hz` Log-Mel + GCC-PHAT；`LD_Paper`：`1 s` 9 个浅源音调单快拍 SCM；`MTCL_Paper`：`2 s` 12 个深源音调 Kaiser 窗单快拍 SCM）。因此对三种完整方法而言，**`Q1` 与 `Q3` 共享完全相同的 700 个正向留出测试输入与标签，`Q2` 与 `Q4` 共享完全相同的 800 个反向留出测试输入与标签**，其 `Q1 vs Q3`、`Q2 vs Q4` 差异完全来源于训练拟合窗集合差异（`630 vs 560`、`550 vs 480` 及抽稀子集），**严禁将完整方法在 `Q3/Q4` 的指标解释为利用了 9 秒宽带多快拍输入**。
> 2. **完整方法对比的真实科学含义**：新主表评价的是**“在给定相同现场训练窗、验证窗与留出测试窗预算下，各完整方法体系（含各自原生输入特征、仿真预训练先验与各项目实现的冻结优化配置）的端到端跨航段测距精度与抗抽稀保持能力”**；必须分列**正向（`Q1/Q3`）、反向（`Q2/Q4`）与四配置等权均值**，如实保留对 `CPK-Net` 不利或被完整方法反超的单配置结果，并单列报告各方法的参数量、纯仿真预训练样本/轮数及各密度下的目标域梯度更新总步数。`ACA_Author` 为作者历史源码候选，LD 与 MTCL 为完整流程重建。原文披露范围见[专题 02 报告 §6](report/02-academic-baselines-comparison-report.md)。
> 3. **与专题 09 适应版主表的共存定位**：专题 09 的 204 槽适应版矩阵保持只读不改写，用于证明排名对实现方式（4 阵元 vs 21 阵元、从头训练 vs 仿真预训练、单域 vs 双域迁移、统一 `bs=16` vs 原生批大小）的敏感性，以及 `Q5`（窄带正向 RBD）独立列示。

---

## 2. 工程契约、零重生成复用与防破坏红线

### 2.1 既有远端资产盘点（100% 复用，零 HDF5 重生成、零 KRAKEN 重算）

经直接核验 [`remote-dataset-layout.md`](guides/data_processing/remote-dataset-layout.md)、[`native-q-data-manifest.json`](../output/data/20261109T023115Z-base-full-SCM-ACA_Author+LD_Paper+MTCL_Paper-33ba4966/reports/native-q-data-manifest.json) 与 [`independent-q-check.json`](../output/data/topic02-full-methods-20261109/native-q-formal-report-20261109T094258Z/independent-q-check.json)，下表列出历史验收时的数据与权重身份。远端现存文件以 Wave 0 只读预检为准：

| 资产角色 | 远端 `haiqin` 路径 / 缓存键 | 冻结 SHA256 / 规模 | 专题 10 复用方式 |
|---|---|---|---|
| **Native-Q 正式准备清单与 24 份 HDF5** | `datasets/paper_studies/native_q/v1/manifest.json`（原准备 run `20261109T023115Z-base-full-SCM-ACA_Author+LD_Paper+MTCL_Paper-33ba4966`） | `c80e5186cd75468115a28475e1c43ad295cc471a164801b824a27ab3f479ed22`（四个 Q × 三个模型，每组各一份 `target.h5` 和 `heldout.h5`，共 `24` 份） | `_resolve_prepared_manifest()` 按 SHA 定位迁移后的准备清单，worker 在对应拟合或留出阶段校验所读 HDF5 |
| **`LD_Paper` 纯仿真源权重（`0.5–10 km`, 165 类, 20 ep）** | `runs/20261109T050111Z-base-full-SCM-LD_Paper-97bcf12b/study/source/{best.pt,manifest.json}` | `best.pt`: `f7eac123f751da65d01d0c183b21cd5d9965e89e34b0b674a4b5ab2443bb387e`<br>`manifest.json`: `ed54f7e135260978d9f5ae2359cc128d2407af12d2b22002474b4569c3fb8265` | 直接作为 `warm_start` 加载；`47,817` 仿真拟合 / `5,313` 验证，零实测读取 |
| **`MTCL_Paper` 双环境仿真源权重（`1–10 km`, 200 ep）** | `runs/20261109T022017Z-base-full-SCM-MTCL_Paper-deb220c0/study/source/{best.pt,manifest.json}` | `best.pt`: `23a62609561d51fc766d6d6d5d77fb7512984efd3588003db05181c4c596fb08`<br>`manifest.json`: `3130ac3bd37ec1372603ef4a2a09e6baf32a6d5a2e89a506322310db1d40b56b` | 直接作为 `warm_start` 加载；冻结 ResNet18 骨干与 BN，仅微调 `head_s`（保留 `1 km` 低端轻度外推披露） |
| **`ACA_Author`（`40,502,545` 参数）** | `warm_start = null` | 无源权重（禁止使用见过全 S5 的源检查点） | 每 `(Q, stride, seed)` 独立从头训练 100 轮 |
| **`Q1` 活体 SCM 8 文件缓存（`CPK-Net` / `GRNN` / `Conformer_LD`）** | `datasets/SCM/f698683363a60709e8b35f632cc4cafa912df9ddb7376acd3b622fb1492c5879/` | `53.15 MiB`，`test_indices_sha256 = 1f263cf0...fb81031`（`700`） | `val_gap_s = 2.0` 不改变缓存键，强制 **`data_generation == "SKIP"`** |
| **`Q2` 活体 SCM 8 文件缓存（`CPK-Net` / `GRNN` / `Conformer_LD`）** | `datasets/SCM/22e7e86fb5f7ae88ac24d9bf61b25c3c3f5c423eeca5951be768bca1959a2ee2/` | `53.15 MiB`，`test_indices_sha256 = c56803fa...b2c2e854`（`800`） | `val_gap_s = 2.0` 不改变缓存键，强制 **`data_generation == "SKIP"`** |
| **`Q3/Q4` `CPK-Net` 全四档已有正式运行** | 专题 06 `PartA2`（`24` 个 `SCM` 运行，见 §2.2 精确样本核验） | `Q3`: `560/281/141/71`；`Q4`: `480/241/121/61`（与 `native_q` 零剔除完全重合） | **只读复用，零重跑**（按 §4.2 将现有行索引映射到物理 ID，核对训练、验证与留出身份） |
| **`Q1–Q4` `100%` 完整方法已有正式运行** | 专题 02 §6.1（`36` 个 `nativeq-target` 运行，冻结 `code_sha256 = 3523b8bc...`） | [`native-q-verified-delivery-ledger-v1.json`](../output/data/topic02-full-methods-20261109/native-q-verified-delivery-ledger-v1.json) `444` 文件 SHA `PASS` | **只读复用，零重跑**；与专题 10 新稀疏档在统一审计器中并表 |
| **`Bartlett_MFP` 与 `LFDMFP v2`** | 专题 02 正式验收结果（密度无关物理方法） | `Q1–Q4` 测试中心与标签同源一致 | **只读复用，零重跑** |

> **Wave 0 远端只读预检。** 在 `haiqin` 核对准备清单及其 24 份 HDF5、两份源权重及各自清单的常规文件身份和 SHA256。对 `Q1/Q2` 分别按冻结配置推导 `method_cache_keys.SCM`，核对表中完整键值、缓存 `provenance.json` 的 `pack/method/cache_key` 及 `files` 中的逐文件 SHA，登记两组各一份训练、一份测试 HDF5，共 `4` 份，作为派发前后比对基线。对 smoke 预设的 RBD/SCM 缓存也按各自键预检。缺失或不符即停止派发，避免 worker 在缓存未命中时自动生成数据。见[缓存复用与未命中处理](../scripts/remote_workflow/worker.py#L359-L425)。

### 2.2 同窗对齐与确定性抽稀的数学等价证明（已本地源码核验）

经在本地对照 [`h5_utils.py:periodic_blocked_split_indices`](../scripts/network_training/common/h5_utils.py#L132-L230)、[`training.py:subsample_train_bundle`](../scripts/network_training/neural/training.py#L33-L64) 与 [`native_q_study.py:_freeze_partition`](../scripts/data_processing/native_q_study.py#L142-L202) 逐行核算，验证得到以下精确契约：

1. **`Q1/Q2` 将 `val_gap_s` 设为 `2.0` 精确等价于 `native_q` 的 2 秒安全剔除**：
   - **`Q1`（`before -> after`, `N_fit_pool = 800`, `1 s` 窗）**：将 `val_gap_s` 从 `1.0` 调为 `2.0` 后，验证集仍为完全相同的 `160` 窗，训练集额外剔除的 10 个位置为 `[63, 96, 223, 256, 383, 416, 543, 576, 703, 736]`（对应 `source_segment_idx` `[2789, 2822, 2949, 2982, 3109, 3142, 3269, 3302, 3429, 3462]`），与 `native-q-data-manifest.json` 的 `purged_legacy_fit_positions` **逐元素完全一致**，保留 **`630`** 个共同安全拟合窗（时间中心 `2725.5–3524.5 s`）。
   - **`Q2`（`after -> before`, `N_fit_pool = 700`, `1 s` 窗）**：将 `val_gap_s` 从 `1.0` 调为 `2.0` 后，验证集仍为完全相同的 `140` 窗，额外剔除的 10 个位置为 `[55, 84, 195, 224, 335, 364, 475, 504, 615, 644]`（对应 `source_segment_idx` `[3658, 3687, 3798, 3827, 3938, 3967, 4078, 4107, 4218, 4247]`），与 `native-q-data-manifest.json` **逐元素完全一致**，保留 **`550`** 个共同安全拟合窗（时间中心 `3602.5–4301.5 s`）。
   - **`Q3` / `Q4`（`9 s` 窗，`val_gap_s = 9.0`）**：`native_q` 额外剔除数为 `0`，安全拟合窗维持 `560` / `480`，与专题 06 已有运行完全一致。
2. **统一保端点确定性抽稀规则**：
   - 对每一配置的安全拟合窗集合 $S_{\text{train}}$，严格按 `(window_center_s, legacy_source_segment_idx)` 升序排列得到有序列表 `ordered`，按步长 `stride ∈ {1, 2, 4, 8}` 取切片 `sub = ordered[::stride]`；若 `sub[-1] != ordered[-1]` 则追加 `ordered[-1]`（与 `subsample_train_bundle` 和 `subsample_grnn_bundle` 100% 一致）。
   - 下表给出全部 16 个 `(Q, stride)` 单元的精确拟合窗数、总标签占比（含固定验证集）、`CPK-Net` `ρ_sup` 先验及四种方法在各自冻结批大小下的每轮梯度更新步数与尾批余数审计结果：

| 配置 | 名义密度 (`stride`) | 安全拟合窗 $N_{\mathrm{tr}}$ | 验证 / 留出窗 | 总标签保留率 `(tr+val)/(全量tr+val)` | `CPK-Net` $\rho_{\mathrm{sup}}$ | `CPK-Net` (`bs=16`) 步/轮 (尾批) | `ACA_Author` (`bs=32`) 步/轮 (尾批) | `LD_Paper` (`bs=64`) 步/轮 (尾批) | `MTCL_Paper` (`bs=200`) 步/轮 (尾批) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **`Q1`** | `100%` (`1`) | `630` | `160 / 700` | `100.0%` (`790`) | `1.0000` | `40` (`6`) | `20` (`22`) | `10` (`54`) | `4` (`30`) |
| `Q1` | `50%` (`2`) | `316` | `160 / 700` | `60.3%` (`476`) | `0.7585` | `20` (`12`) | `10` (`28`) | `5` (`60`) | `2` (`116`) |
| `Q1` | `25%` (`4`) | `159` | `160 / 700` | `40.4%` (`319`) | `0.3618` | `10` (`15`) | `5` (`31`) | `3` (`31`) | **`1`** (`159`) |
| **`Q1`** | `12.5%` (`8`) | **`80`** | `160 / 700` | `30.4%` (`240`) | `0.0000` | `5` (`0`) | `3` (`16`) | `2` (`16`) | **`1`** (`80`) |
| **`Q2`** | `100%` (`1`) | `550` | `140 / 800` | `100.0%` (`690`) | `1.0000` | `35` (`6`) | `18` (`6`) | `9` (`38`) | `3` (`150`) |
| `Q2` | `50%` (`2`) | `276` | `140 / 800` | `60.3%` (`416`) | `0.6803` | `18` (`4`) | `9` (`20`) | `5` (`20`) | `2` (`76`) |
| `Q2` | `25%` (`4`) | `139` | `140 / 800` | `40.4%` (`279`) | `0.2841` | `9` (`11`) | `5` (`11`) | `3` (`11`) | **`1`** (`139`) |
| **`Q2`** | `12.5%` (`8`) | **`70`** | `140 / 800` | `30.4%` (`210`) | `0.0000` | `5` (`6`) | `3` (`6`) | `2` (`6`) | **`1`** (`70`) |
| **`Q3`** | `100%` (`1`) | `560` | `160 / 700` | `100.0%` (`720`) | `1.0000` | `35` (`0`) | `18` (`16`) | `9` (`48`) | `3` (`160`) |
| `Q3` | `50%` (`2`) | `281` | `160 / 700` | `61.2%` (`441`) | `0.6907` | `18` (`9`) | `9` (`25`) | `5` (`25`) | `2` (`81`) |
| `Q3` | `25%` (`4`) | `141` | `160 / 700` | `41.8%` (`301`) | `0.2924` | `9` (`13`) | `5` (`13`) | `3` (`13`) | **`1`** (`141`) |
| **`Q3`** | `12.5%` (`8`) | **`71`** | `160 / 700` | `32.1%` (`231`) | `0.0000` | `5` (`7`) | `3` (`7`) | `2` (`7`) | **`1`** (`71`) |
| **`Q4`** | `100%` (`1`) | `480` | `140 / 800` | `100.0%` (`620`) | `1.0000` | `30` (`0`) | `15` (`0`) | `8` (`32`) | `3` (`80`) |
| `Q4` | `50%` (`2`) | `241` | `140 / 800` | `61.5%` (`381`) | `0.6020` | `15` (`1`, `drop_last`) | `8` (`17`) | `4` (`49`) | `2` (`41`) |
| `Q4` | `25%` (`4`) | `121` | `140 / 800` | `42.1%` (`261`) | `0.2040` | `8` (`9`) | `4` (`25`) | `2` (`57`) | **`1`** (`121`) |
| **`Q4`** | `12.5%` (`8`) | **`61`** | `140 / 800` | `32.4%` (`201`) | `0.0000` | `4` (`13`) | `2` (`29`) | **`1`** (`61`) | **`1`** (`61`) |

`ρ_sup` 取自[模型的 `_compute_rho_sup`](../scripts/network_training/neural/models/complex_bridge_proto_net.py#L548-L550)，按实际拟合窗数计算 `clip(log(N_tr/85)/log(480/85), 0, 1)`，表中保留四位小数。最稀档的验证占比单独按 `val/(tr+val)` 计算，例如 Q1 为 `160/240 = 66.7%`，Q4 为 `140/201 = 69.7%`。

> **批大小边界安全预审结论**：
> - `ACA_Author`（含 `BatchNorm2d`，`bs=32`，`drop_last=False`）在全部 16 格中最小尾批大小为 `6`（零 `mod 32 == 1` 格点），不存在 PyTorch `BatchNorm` 单样本崩溃风险；
> - `LD_Paper`（无 BN 层，`bs=64`）与 `MTCL_Paper`（微调期骨干与 BN 冻结、仅 `_TaskHead` 可训且无 BN 层，`bs=200`）均无尾批崩溃风险；
> - `MTCL_Paper` 在 `25%` 与 `12.5%` 全部四配置、以及 `LD_Paper` 在 `Q4 @ 12.5%` 均自动退化为全批量单步（`1 step/epoch`，总 `100` 次参数更新），必须在交付表与报告中与各方法总更新步数一并透明披露。

### 2.3 源码绝对冻结红线与最小化增量改动范围

为确保 **(a) `8` 文件缓存键零失效**、**(b) `runner.py:146` 的 `model_source_sha256` 校验 100% 兼容既有 `LD_Paper`（`97bcf12b`）与 `MTCL_Paper`（`deb220c0`）仿真源检查点**、**(c) 既有 `4,120+` `.pt` 检查点零破坏**，确立以下严苛红线：

1. **严禁修改的文件（SHA256 必须与当前 HEAD `deecc96` 保持逐字节一致）**：
   - [`CORE_GENERATION_SOURCE_PATHS`](../scripts/data_processing/generation_config.py#L16-L25) 全部 `8` 个核心特征生成文件；
   - `scripts/network_training/neural/paper_models/{ld.py, mtcl.py, common.py, configs.py, aca_author.py, conformer_032.py, author_configs.py}`（其中 `{ld,mtcl,common,configs}.py` 直接参与 `runner.py:_model_source_hashes()`，改动任一字节将导致既有仿真源检查点拒绝加载）；
   - `scripts/network_training/neural/models/complex_bridge_proto_net.py` 与 `scripts/network_training/neural/models/heads.py`；
   - `scripts/network_training/neural/transfer/{runner.py, data.py, contracts.py, heldout.py, mtcl_heldout.py}`（`runner.py`、`contracts.py`、`data.py` 被计入 `runner_source_sha256`，保持不动以维持与专题 02 源/目标迁移引擎完全一致的数值语义）；
   - 全部历史预设目录与历史汇总产出目录：`output/data/{topic02-review-20261109, topic02-full-methods-20261109, topic06-bridge-sota-summary, topic07-full-matrix-summary, topic08-supplemental-summary, topic09-field-baselines-summary}/` 均列入只读 `PROTECTED_OUTPUT_DIRS`。
2. **Wave 0–2 的最小化源码扩展（均须保持 `stride=1` 默认向后兼容）**：
   - `scripts/data_processing/native_q_contract.py`（不在 `CORE_GENERATION_SOURCE_PATHS` 8 文件内）：新增纯标准库常量 `SUPPORTED_SUBSAMPLE_STRIDES = (1, 2, 4, 8)` 与确定性抽稀纯函数 `subsample_chronological_rows(rows, centers, ids, stride)`（按 `(center, id)` 排序取 `::stride` 并保尾点），同时保证被 `paper_study_q_target.py` 与 `aca_q_runner.py` 唯一调用；
   - `scripts/remote_workflow/paper_study_q_plan.py`：在 `validate_q_plan()` 的 `nativeq-target` 分支允许 `case` 携带可选整数键 `train_subsample_stride`（缺省视作 `1`，若显式提供则必须属于 `{1, 2, 4, 8}` 且为 `int` 非 `bool`；维持 `q_fit_policy()` 锁定模型与优化器/批大小/调度器不变，使得同一模型的 1 个 `gate` 运行可覆盖不同 `protocol / seed / train_subsample_stride`，同时约定门禁在最稀疏端 `Q4, stride=8` 上实测 `N_train=61`）；
   - `scripts/remote_workflow/paper_study_q_target.py`：在 `NativeQTargetWorker.prerequisites()` 对完整 `fit["train_rows"]` 完成既有 SHA/中心/标签校验后，依据 `case.get("train_subsample_stride", 1)` 计算 `self.active_train_rows` 并做非空/单调/首尾/与验证集时间支持不相交断言；`fit_target()` 将 `self.active_train_rows` 送入 `StageData`（LD/MTCL）或将 `train_subsample_stride` 传入 `run_aca_q()`（ACA），并在 `reports/study-artifacts.json` 记录 `train_subsample_stride`、`full_train_count`、`active_train_count`、`active_train_source_segment_idx`（及 SHA256）、`active_train_window_center_s_endpoints`；
   - `scripts/network_training/neural/transfer/aca_q_runner.py`：在 `run_aca_q()` 新增关键字参数 `train_subsample_stride: int = 1`（默认 `1` 与历史行为 100% 一致），对完整 `fit["train_rows"]` 执行 `_verify_rows()` 与全量隔离断言后，调用 `subsample_chronological_rows()` 截取 `active_train_rows`，将对应 `active_train_ids` 送入 `_fit()`，并在 `summary.json` 的 `identity` 与顶层记录 `train_subsample_stride`、`full_train_count`、`active_train_count` 与 `active_train_source_segment_idx_sha256`（以实际传给 `_fit` 的零基原始 ID 加一后计算，与 worker 导出的物理 ID 对照）；
   - 新增预设与纯标准库审计/绘图/测试模块：
     - `scripts/remote_workflow/presets/academic_baselines/topic10_complete_sparse/`（含 `nativeq_gate_plans/` 与 `nativeq_formal_plans/` JSON 计划、`cpk_aligned_toml/` TOML 预设与 `README.md`）；
     - `scripts/remote_workflow/topic10_complete_sparse_summary.py`（纯标准库审计汇总器，直接复用 `topic07_full_matrix_summary.py` 的 `_zone_decomposition` / `compute_zone_metrics` 计算 Near/Mid/Far 与正交 RMSE 分解，按 §4.2 消费远端样本身份证据、历史交付与逐样本预测）；
     - `scripts/remote_workflow/topic10_complete_sparse_plots.py`（纯标准库顶层、惰性导入 `matplotlib` 绘图器，渲染 `doc/report/figures/topic10-*.png`）；
     - `scripts/remote_workflow/tests/test_paper_study_q.py`（补充稀疏抽稀单测、与 `subsample_train_bundle` 等价性验证及 `ACA_Author`/`LD_Paper`/`MTCL_Paper` 隔离回归）+ `test_topic10_{presets,summary,plots}.py`。最小测试数据随 `scripts/remote_workflow/tests/fixtures/` 进入源码快照。远端逐样本核验另设只读提取入口，使用冻结环境的 HDF5 读取库输出 §4.2 的身份清单，供纯标准库汇总器读取。

---

## 3. 分级任务设计（Task 10.0 – Task 10.3）

### 3.1 Task 10.0（Wave 0，必需前置）：最小化代码扩展、预注册清单生成与双体系冻结门禁

- **正式训练槽位**：`0`（仅工程单测 + 短程验证门禁）。
- **核心交付项**：
  1. 完成 §2.3 所列 4 个文件的最小化稀疏抽稀扩展与向后兼容回归测试。在持有历史交付的工作区单独验证旧 36 份 `native-q-formal-plans/*.json` 仍全部通过 `validate_plan()`。
  2. 从[原生数据准备计划](../scripts/remote_workflow/presets/academic_baselines/full_methods_20261109/native_q/data-formal.json)绑定的历史拟合 HDF5 取完整 `800/700` 行时间网格与物理 ID 映射，从原生准备清单取已验证的训练/验证身份，两者的来源 SHA256 均随最小测试数据保存。`quick` 从源码快照的 `tests/fixtures/` 读取该数据。以同一网格和真实窗宽调用 `periodic_blocked_split_indices`、`subsample_train_bundle()` 与原生抽稀函数，在 `Q1–Q4 × stride {1,2,4,8}` 的 16 格核对有序物理 ID 与独立预期值。另在有[完整准备清单](../output/data/20261109T023115Z-base-full-SCM-ACA_Author+LD_Paper+MTCL_Paper-33ba4966/reports/native-q-data-manifest.json)的交付目录复核来源 SHA、测试数据和 16 格结果。
  3. 在 `scripts/remote_workflow/presets/academic_baselines/topic10_complete_sparse/` 先准备下列两组文件。预设生成器、身份提取、审计、绘图、测试等参与 `study_code_sha256` 的 Python 文件和环境文件均须在第一个 Native-Q 门禁前定稿。
     - `cpk_aligned_toml/`：`Q1` 与 `Q2`（仅 `methods = ["SCM"]`，`networks = ["complex_BridgeProtoNet"]`，`batch_size = 16`，`val_gap_s = 2.0`，其余 `[dataset]`/`[scm]`/`[training]` 与专题 06 `PartA2` 逐字一致）× `stride ∈ {1, 2, 4, 8}` × `seed ∈ {2026, 2027, 2028}` 共 `24` 份冻结 TOML（Wave 1 执行端点 `12` 份，Wave 2 执行中间档 `12` 份）；
     - `nativeq_gate_plans/` 放置 3 份 `profile = "gate"` 的计划，各覆盖一个完整方法。均采用 `Q4`、`train_subsample_stride = 8`、`seed = 2026`、`epochs = 1`。验收实际拟合窗数 `61`，目标域 HDF5 只打开 `target.h5`，LD/MTCL 另读取各自绑定的仿真源权重与清单。
  4. **依次预检、运行门禁和冻结计划。**
     1. 完成 §2.1 资产预检。用 `./scripts/run.sh base_pack paper-study --plan <gate.json>` 执行 3 个 Native-Q 门禁，要求 `3/3 PASS`、`heldout_evaluated == false`，并记录共同的 `topic10_code_sha256` 和每个门禁报告的 SHA256。
     2. 取得门禁报告后，在 `nativeq_formal_plans/` 一次生成并冻结 `108` 份正式 JSON（端点 `36` 份，中间两档 `72` 份）。每份引用本模型的 gate run ID 与报告 SHA、同一 `prepared` 清单及对应 `warm_start`。
     3. 门禁通过后只落盘上述正式 JSON。全部计划就位后运行 `./scripts/run.sh base_pack validate --suite quick` 和 `./scripts/run.sh base_pack validate --suite smoke`。两者均须 `PASS` 且 `source_sha256` 相同。另要求 smoke 的 `data_generation` 为 `SKIP`。以此摘要作为 `topic10_source_sha256` 后再派发正式运行。
     4. `base_pack` 的[快照清单](../scripts/remote_workflow/remote.py#L61-L101)包含 `scripts/` 下新增 JSON 和 `doc/` 的改动，Native-Q 的[可执行代码摘要](../scripts/remote_workflow/paper_study.py#L269-L274)只计入指定 Python 与环境文件。Wave 1/2 期间将运行台账、图件和中间报告留在 `output/`，两波使用相同的冻结快照。

### 3.2 Task 10.1（Wave 1，必需核心 · 端点对齐方案，共 48 次目标域拟合）

- **回答的核心问题**：**“在严格相同的安全拟合窗、验证窗与测试窗下，从 `100%` 全量抽稀至 `12.5%`（`61–80` 窗）时，三种完整领域方法与 `CPK-Net` 各自退化多少？`CPK-Net` 的领先或单配置落后幅度如何演变？”**
- **精确任务拆分（合计 `48` 次新拟合，复用 `48` 次已有拟合，构成 `96` 槽严格同窗端点闭环）**：
  - **Task 10.1a（`36` 次 `nativeq-target` 正式运行）**：
    - 模型：`ACA_Author`（21 阵元从头训练，`bs=32`, Adam `lr=1e-4`, `100 ep`）、`LD_Paper`（9 浅源音调 KRAKEN 预训练微调，`bs=64`, Adam `lr=1e-3`, `100 ep`）、`MTCL_Paper`（12 深源音调双环境预训练冻结骨干微调 `head_s`，`bs=200`, Adam `lr=1e-3` + StepLR `10/0.9`, `100 ep`）；
    - 矩阵：`3 模型 × 4 配置 (Q1, Q2, Q3, Q4) × 1 稀疏端点 (12.5%, stride=8) × 3 种子 (2026, 2027, 2028) = 36` 运行；
    - 复用锚点：只读并表专题 02 §6.1 已完成的 `36` 个 `100%` 全量正式运行。
  - **Task 10.1b（`12` 次常规 `base_pack` 正式运行，`100% SKIP` 缓存）**：
    - 模型：`complex_BridgeProtoNet`（Full，`bs=16`，`100 ep`，`val_gap_s = 2.0`）；
    - 矩阵：`SCM × 2 需对齐配置 (Q1, Q2) × 2 端点密度 (100% stride=1, 12.5% stride=8) × 3 种子 (2026, 2027, 2028) = 12` 运行；
    - 复用锚点：只读并表专题 06 `PartA2` 已完成的 `Q3/Q4 × {100%, 12.5%} × 3 种子 = 12` 运行（其训练窗 `560/71`、`480/61` 与 `native_q` 100% 相同）。
- **Wave 1 验收与决策检查点（Checkpoint Gate）**：
  - 全部 `48/48` 运行 `PASS`、`delivery-verification.json` / `paper-study-delivery.json` 校验 `PASS`；`12/12` `base_pack` 运行 `data_generation == "SKIP"`；对照 Wave 0 预检，`Q1/Q2` 这两组 SCM 缓存的 `4/4` 份训练/测试 HDF5 的 SHA256 均相同；
  - 由 `topic10_complete_sparse_summary.py --mode endpoints` 输出：
    1. 严格同窗 `100%` vs `12.5%` 主对比表（`Q1–Q4` 逐配置与等权均值、MAE / RMSE / `Debiased RMSE` / `|Bias|` / `Near/Mid/Far` 三区 MAE 与有符号偏差）；
    2. 双口径保持指标：绝对 MAE、相对本方法全量的退化量 $\Delta = \text{MAE}_{12.5\%} - \text{MAE}_{100\%}$、以及同种子下与各完整方法的配对差（`CPK-Net - Comparator`，给出 3 种子均值 ± SD 与同向一致性）；
    3. `Q1/Q2` 的窗口敏感性表按种子对齐 MAE，列出密度、旧窗数、新窗数、共有窗数和误差差值。全量比较 `640→630`、`560→550`，可衡量在既定训练流程中剔除这 10 个窗的影响。`stride=8` 时，Q1 旧 `81`、新 `80`、共有 `24` 个窗，Q2 旧 `71`、新 `70`、共有 `21` 个窗。稀疏档差值衡量安全间隔改变并从头按步长抽稀后的整体影响。
  - **收口范围。** 派发前按论文问题登记端点或四档方案。端点方案在 Wave 1 审计后报告全量至最稀档的变化；四档方案继续按同一冻结摘要执行 Wave 2，报告各档实际的领先、收窄或反转。

### 3.3 Task 10.2（Wave 2，推荐四档扩展 · 补齐中间两档，新增 84 次拟合，累计 132 次）

- **回答的核心问题**：**“相对完整领域方法，`CPK-Net` 的 MAE 配对差随抽稀怎样变化？若差值变号，出现在哪两个相邻的已测密度档之间？各完整方法的跨密度退化斜率（`m / halving`）是多少？”**
- **精确任务拆分（新增 `84` 次拟合，叠加 Wave 1 的 `48` 次合计 `132` 次新拟合，复用 `60` 次已有拟合，构成完整 `192` 槽四方法 × 四配置 × 四密度 × 三种子全平衡矩阵）**：
  - **Task 10.2a（`72` 次 `nativeq-target` 正式运行）**：`{ACA_Author, LD_Paper, MTCL_Paper} × {Q1, Q2, Q3, Q4} × {50% (stride=2), 25% (stride=4)} × {2026, 2027, 2028}`；
  - **Task 10.2b（`12` 次常规 `base_pack` 正式运行，`100% SKIP` 缓存）**：`complex_BridgeProtoNet (SCM, bs=16, val_gap_s=2.0)` × `{Q1, Q2} × {50% (stride=2), 25% (stride=4)} × {2026, 2027, 2028}`（联合只读复用专题 06 `PartA2` `Q3/Q4 × {50%, 25%}` 共 `12` 运行）。
- **Wave 2 验收产出**：
  - 由 `topic10_complete_sparse_summary.py --mode full4` 审计全 `192` 槽矩阵，输出完整四档曲线、$\log_2(\mathrm{stride}) \in \{0, 1, 2, 3\}$ 最小二乘退化斜率（`m / halving`）、逐配置逐密度配对差矩阵与排名演变表。§3.2 的窗口敏感性表扩展到 `stride=2/4`，照实给出新旧集合交集。

### 3.4 Task 10.3（Wave 3，可选增强与审稿预案 · 按论文主张按需触发）

Wave 3 在主实验之外单列。10.3a 可按模型和密度选择；10.3b 使用同窗的 100 轮端点基准，依赖关系如下。

1. **Task 10.3a（可选低成本：主表其余数据驱动基线 `Q1/Q2` 同窗补齐）**：
   - **动因**：若新主表将 `GRNN`、`NiuFNN`（以及内部等起点对照 `complex_FreqConformer_LD`）与三种完整方法及 `CPK-Net` 并列于同一张严格同窗表中，需消除它们在 `Q1/Q2` 上与完整方法存在的 10 窗差异（`640/560` vs `630/550`；`Q3/Q4` 已同窗，零重跑）；
   - **规模（均 `100% SKIP` 命中既有 8 文件活体缓存，零数据重生成）**：
     - `GRNN` 在 `[grnn]` 中设置 `val_split_mode = "periodic_blocked"`、`val_fraction = 0.20`、`val_gap_s = 2.0` 和对应的 `reference_subsample_stride`。`Q1/Q2` 两个端点需 `4` 次建库，四档需 `8` 次建库。
     - `NiuFNN (SCM, bs=16, val_gap_s=2.0)` 的端点需 `12` 次拟合，四档需 `24` 次拟合（均含 3 种子）。
     - 内部对照 `complex_FreqConformer_LD (SCM, bs=16, val_gap_s=2.0)` 的端点需 `12` 次拟合，四档需 `24` 次拟合。若 10.3b 纳入该模型，应先取得这里的 12 个同窗端点基准。
2. **Task 10.3b（可选：最稀档优化更新步数匹配）**
   - 对每个模型、Q 与种子，使用相同的安全窗和三个训练条件：全量 100 轮、最稀 100 轮、最稀且总更新数匹配全量。记录两种稀疏条件各自与全量基准的 MAE 差。原专题 06 的四配置 `+11.88 m` 只作历史参照。
   - `Q1/Q2/Q3/Q4` 全量每轮分别更新 `40/35/35/30` 次，100 轮的目标为 `4,000/3,500/3,500/3,000` 次。最稀档每轮更新 `5/5/5/4` 次，对应需 **`800/700/700/750` 轮**。核对每次实际 `optimizer.step()` 的累计数。
   - **匹配学习率与选模机会。** 严格对照逐更新重放对应全量 100 轮运行的学习率序列，在每完成总更新数的 `1%` 时验证一次，共 `100` 个候选，以验证 RMSE 选择最早最佳检查点。Q4 每 `30` 次更新验证一次，部分检查点落在四批一轮的轮内。当前[训练循环](../scripts/network_training/neural/training.py#L411-L449)按轮验证、更新余弦调度并选模。严格对照如启用，须在独立的 Wave 3 扩展中支持轮内只读验证，按实际更新步记录学习率、候选和所选权重，经单独门禁后使用。只改轮数的运行仅可作为总更新数匹配的敏感性结果。
   - **预算与解释。** `CPK-Net` 可复用 Wave 1 的全量/最稀 100 轮基准，新增 `12` 次长程拟合。加入内部 Conformer 再增 `12` 次长程拟合，其 Q1/Q2 的 12 个常规端点由 10.3a 提供或在此补齐并计费一次，若单独为两模型执行 10.3b，且这 12 个锚点尚未完成，合计 `36` 槽。Q3/Q4 引用既有同窗基准。重复遍历样本和按轮更新模型状态的次数仍随轮数变化，报告中需说明其对解释的限制。
3. **Task 10.3c（审稿预案，当前不执行）**：
   - **触发条件 1（`CIPK` 内部特征归因拆分）**：仅当审稿人明确要求将 `CIPK` 增益细拆为“仅频谱幅度统计（`mag_mean/mag_osc/mag_std`）”与“仅跨频滞后共轭乘积（$\ell_f \in \{1, 2\}$）”时触发；须通过新独立消融配置（保持 `complex_bridge_proto_net.py` 默认行为位级不变、严格对齐参数容量、辅助损失权重与评估期 `ContrastCal`）在 `Q3/Q4` 执行配对对照；
   - **触发条件 2（总标注成本联合分配）**：仅当审稿人明确要求将固定验证集（`160/140` 窗）随总标注预算一并抽稀时触发；须另立实验分支，禁止覆写现有固定验证集选模主线。

---

## 4. 派发编排、汇总审计与交付验收标准

### 4.1 分波次算力规模与执行顺序总览

| 波次 / 任务 | 执行入口 | 新增正式槽位 | 复用槽位 | 缓存与资产策略 | 核心交付与回答的问题 |
|---|---|---:|---:|---|---|
| **Wave 0（Task 10.0）** | `paper-study` gate → 正式计划落盘 → `validate` | `0`（3 个 1-ep gate + quick/smoke） | 全部既有资产 | 冻结 `topic10_source_sha256` 与 `topic10_code_sha256` | 代码扩展、16 格样本身份等价单测、远端资产 SHA 预检与双门禁 `PASS` |
| **Wave 1（Task 10.1，必需核心）** | `paper-study` (`36`) + `base_pack` (`12`) | **`48`** | `48`（`36` 完整 `100%` + `12` CPK `Q3/Q4`） | 100% 复用 `native_q/v1`、源权重与 8 文件缓存（`12/12 SKIP`） | **96 槽严格同窗端点闭环（`100%` vs `12.5%`）**：回答全量到最稀时各完整方法退化量及优势变化 |
| **Wave 2（Task 10.2，推荐扩展）** | `paper-study` (`72`) + `base_pack` (`12`) | **`84`**（累计 **`132`**） | `60`（`36` 完整 `100%` + `24` CPK `Q3/Q4`） | 沿用同一冻结源码摘要，100% 缓存复用（`24/24 SKIP`） | **192 槽四档全平衡闭环（`100%/50%/25%/12.5%`）**：报告配对差、发生变号的相邻实测档及退化斜率；无变号时照实记录 |
| **Wave 3（Task 10.3a/b，可选）** | `base_pack`，严格步数对照见 §3.4 | 10.3a 中 GRNN + NiuFNN 端点 `16`、四档 `32`，计入内部 Conformer 后分别为 `28`、`56`；10.3b 长程拟合 `12` 或 `24` 次 | Wave 1 端点及相应历史/10.3a 同窗基准 | 启用前逐 Q 核验缓存键和文件 SHA | 单选模型按 §3.4 计费。四档全选合计 **`80` 槽**（`8` 次 GRNN 建库 + `48` 次常规拟合 + `24` 次长程拟合）；重叠基准只计一次。 |

> **串行调度提醒**：`haiqin` 上 `NativeQTargetWorker` 与常规 `base_pack` 训练共用 GPU 排他锁 `validation.lock`，须按 **Wave 1 冒烟（先跑 `ACA_Author`/`LD_Paper`/`MTCL_Paper` 各 1 个 `Q4 @ 12.5% s2026` 确认交付与单运行耗时，再批量派发其余 33 个 `nativeq-target` 与 12 个 `base_pack`）→ 端点审计通过后按预登记档位收口或派发 Wave 2** 的顺序有序推进；每次远端任务完成后须经 `./scripts/run.sh base_pack fetch --run <run_id>` 拉取并自动核验 `delivery-verification.json` / `paper-study-delivery.json`。

### 4.2 独立汇总审计器（`topic10_complete_sparse_summary.py`）硬验收清单

新建纯标准库审计器 `scripts/remote_workflow/topic10_complete_sparse_summary.py`，输出独立落盘于 `output/data/topic10-complete-sparse-summary/`，严禁触碰任何历史专题汇总目录。必须全部通过以下硬校验才可输出 `status = "PASS"`：

1. **单一冻结源码与环境一致**：
   - Wave 1/2 新增 `nativeq-target` 正式运行须 `status == "PASS"`，`code_sha256` 等于 Wave 0 冻结值，`uv_lock_sha256` 与冻结环境一致。按模型核验其 1 轮 `PASS` 门禁的 run ID、报告 SHA、可执行摘要和输入身份。正式运行另验 `delivery-verification.json.status == "PASS"`、其中的 `manifest_sha256` 与 `paper-study-delivery.json` 文件 SHA 一致，且 `report.json` 的 `metrics.epochs == 100`、`metrics.heldout_evaluated == true`，以及 `reports/target-stage.json` 的 `history` 长度为 `100`。
   - Wave 1/2 新增 `base_pack` 运行须 `pack == "base_pack"`、`status == "PASS"`，`source_sha256` 等于两次常规门禁共同的冻结值。验收 `delivery-verification.json` 的 `status == "PASS"`、`report.json` 中 `checks[name=data_generation].status == "SKIP"` 和 `dataset_cache.reused == true`，按 `data_identity.json` 的 `method_cache_keys.SCM` 分别核验 §2.1 的 Q1/Q2 完整键。
   - 全部复用运行（专题 02 §6.1 `36` 槽与专题 06 `PartA2` `Q3/Q4` `12/24` 槽）通过只读账本交叉校验。历史缓存已重键时，按迁移账本和 HDF5 文件 SHA 绑定原运行与现存文件。复用槽位单独计数（单独分列 `new_slots.csv` 与 `reused_anchors.csv`，并产出严格对齐的 `complete_methods_matrix.csv`）。
2. **按样本核验原始身份与交付指标。**
   - **实际拟合行。** `base_pack` 用交付的 `*_summary_*.json` 的 `train_indices/val_indices` 映射到对应数据集的有效行。LD/MTCL 用 `reports/target-stage.json` 的 `train.rows/validation.rows` 映射 `target.h5`。新 ACA 按实际送入 `_fit` 的 ID 核对 §2.3 的导出。历史全量 ACA 用已验签准备清单的完整训练/验证行、绑定的数据文件和当时冻结的全量拟合入口回溯；账本注明证据来源。
   - **原始窗口身份。** 在 `haiqin` 从绑定的 HDF5 独立提取 `/split/source_segment_idx`、`/time/window_center_s` 和 `/y_range_km`。对同一 `(Q, stride)` 的四种方法，训练、验证、留出分别按 `(window_center_s, source_segment_idx)` 排序，数量、有序 ID、中心和标签须精确相等。ID 摘要使用紧凑 JSON 整数数组的 UTF-8 字节（无空格）；标签摘要使用连续小端 float32（`<f4`）字节。用准备清单 `partitions` 的 `legacy_source_segment_idx`、`window_center_s` 及 `label_float32_sha256` 核验完整分区，再用实际入选行计算稀疏摘要。将 run ID、HDF5 的 SHA256、有序分区摘要与映射来源登记到新交付目录。
   - **交付预测。** `heldout-predictions.csv` 或 `*_predictions_*.csv` 按已验留出顺序核对整数 ID、唯一性和样本数。CSV 为六位小数，中心时间容差为 `1.1e-6 s`，真实距离容差为 `1.1e-6 km`。
   - **误差复核。** 用 `预测 − 真值` 为残差，独立重算整体和 Near（`<1.15 km`）、Mid（`[1.15,1.65) km`）、Far（`≥1.65 km`）的 MAE、RMSE、有符号 Bias、绝对 Bias、去偏 RMSE 及偏差能量占比。两条通道均须对账样本数、整体 MAE 与 RMSE。Native-Q 的整体 MAE/RMSE 绝对容差为 `1.1e-6 km`；若报告含 ACA 的 `mse_km2`，其非负平方根也应在同一容差内吻合重算 RMSE。`base_pack` 的其余历史字段沿用[专题 07 复核规则](../scripts/remote_workflow/topic07_full_matrix_summary.py#L1234-L1297)。对 CSV 派生量，核验三区互斥且样本数之和等于总数，整体及各区分别满足 `RMSE² = 去偏 RMSE² + Bias²`（沿用专题 07 的浮点容差）。内部计算保留精度，最终距离指标换算为米。
3. **透明统计与负面结果保真**：
   - 四配置等权聚合严格遵循“同种子内先对 `Q1–Q4` 等权平均，再跨 `{2026, 2027, 2028}` 求均值 ± 样本 SD（`ddof=1`）”口径，同时分列正向均值（`Q1/Q3`）、反向均值（`Q2/Q4`）及逐配置明细；
   - 同时报告每方法的参数量、仿真预训练预算（样本数 / 轮数）、目标域每轮及总梯度更新步数、总标签保留率 `(tr+val)/(全量tr+val)` 及验证占当档标签比例 `val/(tr+val)`，以及同种子配对差（`CPK-Net - Comparator`）与完整方法反超 `CPK-Net` 的配置清单；严禁据留出误差删种子、改超参或隐藏反超项。

### 4.3 图件、报告与收口闭环清单

完成计算与审计后，按项目规范执行收口闭环：

1. **诊断图件（`topic10_complete_sparse_plots.py`，在 `haiqin` 冻结环境渲染 `300 DPI` PNG 同步至 `doc/report/figures/`）**：
   - `topic10-complete-methods-degradation.png`：`Q1–Q4` 等权均值及逐配置（`Q1/Q2/Q3/Q4`）下 `CPK-Net` 与 3 完整领域方法（及适应版对照虚线参考）的密度退化曲线与配对差；
   - `topic10-complete-zone-and-bias.png`：`100%` vs `12.5%` 下 `CPK-Net` 与 3 完整方法的 `Near/Mid/Far` 三区 MAE、有符号边界偏差与正交 RMSE 分解（`Debiased RMSE` vs `|Bias|`）；
   - `topic10-protocol-sensitivity-and-budget.png`：并列展示完整/适应实现的结果和优化/仿真预算。窗口面板按 §3.2 标出每档新旧窗数和交集，全量展示 10 窗剔除的影响，稀疏档展示改变间隔并重新抽样的整体协议差。
2. **正式报告与全仓文档同步**：
   - 撰写 `doc/report/10-complete-field-methods-sparse-report.md`（含全部新增 `<run_id>` 溯源表、门禁锚点、完整边界披露与反超记录）；
   - 收口 `quick` 与 `smoke` 均须 `PASS`，其中 smoke 另验 `data_generation: SKIP`。运行台账分别记录训练冻结摘要和纳入报告/图件后的收口快照摘要，并核验本地与远端单测；
   - 同步更新 `doc/project-progress.md`、`doc/README.md`、`doc/report/README.md`，核验无悬空链接后再归档清理本任务书；
   - 最后回到下游论文仓库 `/Volumes/exDateDisk/projects/papers/paper2026-CPK`，依据专题 10 审计通过的实测表与图件更新主表、正文结果与讨论边界。
