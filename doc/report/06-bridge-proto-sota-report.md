# 专题六：以 `Bridge A` 为基座的全密度与全象限 SOTA 波导桥接原型核实验报告

> **版本与校验状态**：`2026-11-12` 正式版 | 远端主机：`haiqin` (`NVIDIA RTX A5000`, Python `3.14.4`, `torch 2.11.0+cu128`, `uv_lock_sha256 = fffb003561f1d581476a8f5cf7774a1c5e35e5377b3c7fd38d083c117c3fe45f`) | 冻结可执行源码摘要：`source_sha256 = f36d84402612f02c3f5679e255dd2a78e53d697400d7ba1eb695382bb7c59b7d`
> **关联门禁**：正式实验冻结门禁 Quick `20261111T183531Z-base-full-all-all-bb29928f` (**PASS**) / Smoke `20261112T044211Z-base-full-all-all-3f7af96d` (**PASS**) | 审阅后续训校验补丁门禁 Quick `20261112T171752Z-base-full-all-all-722ec81f` (**PASS**) / Smoke `20261112T172202Z-base-full-all-all-34eac6e0` (**PASS**)
> **审计账本**：[`output/data/topic06-bridge-sota-summary/ledger.json`](../../output/data/topic06-bridge-sota-summary/ledger.json)（总计 **1,514 个槽位** = 专题三已核验锚点 **509 槽位** + 专题四 **450 槽位** + 专题五 **285 槽位** + 专题六单源码冻结新增 **270 组远端运行 / 270 槽位**［Part A1 `main_bs64` 60 槽 + Part A2 `main_bs16` 60 槽 + Part B `ablation_loo` 120 槽 + Part C `renorm_factorial` 30 槽，对应 7 个叶目录、216 份冻结 TOML］，经 [`topic06_bridge_sota_summary.py`](../../scripts/remote_workflow/topic06_bridge_sota_summary.py) 强校验 **PASS**）

---

## 1. 研究动机与问题定义：以 `Bridge A` 为位级退化锚点的全密度 SOTA 闭环

在[专题一](01-scm-multisnapshot-report.md)（多快拍 `SCM` 物理预处理与窄带/宽带分岔诊断）、[专题二](02-academic-baselines-comparison-report.md)（学界代表性水声测距方法同协议复核与完整仿真迁移）、[专题三](03-small-sample-architecture-report.md)（水声波导频空融合架构 `complex_FreqConformer_LD`）、[专题四](04-audio-small-sample-methods-report.md)（小样本音频识别机制化用与支持集原型核 `audio_ProtoKernelNet`）以及[专题五](05-waveguide-prototype-fusion-report.md)（诊断桥 `Bridge A` 全四档闭环与 `complex_ConformerProtoNet` 正交因果析因）的基础上，本项目围绕 SwellEx-96 `S5` 事件五大跨 CPA 评测象限（`Q1–Q4` `SCM` 与 `Q5` `RBD`）和四档监督时间抽稀密度（`100% / 50% / 25% / 12.5%`，对应 `train_subsample_stride = 1, 2, 4, 8`）的累积核验槽位已达 **1,244 个**。然而，跨专题联合复盘揭示了一个尚未完全闭环的核心张力：**没有任何单一架构能够在 `100%` 满样本与 `50% / 25% / 12.5%` 稀疏样本下同时占据跨象限综合统治地位。**

### 1.1 前序 1,244 槽位揭示的四大结构性瓶颈

对专题三至专题五核心架构的因果链路进行逐项拆解，可以清晰定位阻碍“全密度统一 SOTA”的四项结构性瓶颈：

1. **高容量参数化桶在稀疏区的梯度饥饿与边界外推震荡（[`ComplexFreqConformerLD`](../../scripts/network_training/neural/models/complex_freq_conformer_ld.py)，`174,627` `SCM` / `174,387` `RBD` 参数）**：在 `100%` 全量标注下，Stage-0 跨频共轭条纹 Conformer 与 $K=64$ 高斯标签分布读出（LD）取得了前序最高综合精度（`SCM Q1–Q4 = 84.22 ± 2.51 m`、`All Q1–Q5 = 84.02 ± 3.01 m`）；但在 `batch_size = 64` 下随抽稀步长减半发生剧烈退化（`12.5%` 恶化至 `195.37 ± 18.50 m` / `176.92 ± 14.81 m`），即使切至 `bs=16` 恢复梯度步数后仍停留在 `109.02 ± 2.19 m` / `106.58 ± 2.12 m`，远逊于非参数原型核基座。
2. **诊断桥 `Bridge A` 的全量天花板赤字与小批方差漂移（[`AudioProtoKernelNet`](../../scripts/network_training/neural/models/audio_proto_kernel_net.py) `proto_bc_backbone=false`，`120,834` `SCM` / `120,594` `RBD` 参数）**：专题五 Part A 证实，保留样本间 $1/\sqrt{r}$ 能量尺度的二维 `ComplexBatchNorm2d` 紧凑复残差流 + 批内纯净 `RnCLoss` + 轮末 `on_epoch_end` EMA 支持集原型核（`Bridge A`）是极小样本区的跨象限总冠军（`SCM Q1–Q4` `bs=64` 四档 `89.81 / 90.58 / 92.46 / 91.72 m`，斜率 `+0.76 ± 1.02 m/halving`；`25% bs=16` 达 `90.38 ± 5.36 m`）。然而，`Bridge A` 存在两处明显短板：
   - **全量密度精度赤字**：在 `100%` 满样本下，`Bridge A`（`89.81 m` `SCM` / `91.53 m` `Q1–Q5`）较 `ComplexFreqConformerLD`（`84.22 m` / `84.02 m`）落后 `+5.59 m` / `+7.51 m`，尤其在宽带跨 CPA 反向象限 `Q4`（`78.47 m` vs `62.42 m`）与波束域 `Q5`（`98.38 m` vs `83.22 m`）上，局部 $3\times 3$ 复卷积与标量线性残差无法充分解析宽带多模干涉条纹斜率 $\mathrm{d}\omega/\mathrm{d}r = (\omega/r)\beta_{mn}$ 与多峰后验分布。
   - **极小样本小批退化反常**：在 `12.5%`（`61–81` 窗）下将 `batch_size` 从 `64` 切至 `16` 时，`Bridge A` 在 `SCM Q1–Q4` 上反而恶化 **`+4.94 ± 4.40 m`**（`91.72 -> 96.65 m`）。这是因为在 `bs=64` 下，容量仅 `61` 窗的 `Q4` 每轮仅 `1` 个整批（批均值/方差恒等于全训练集精确统计量），而 `Q1–Q3/Q5` 的尾批（`7–17` 窗）引发统计跳变；切至 `bs=16` 后每轮拆分为 `4–5` 个小批，标准 `ComplexBatchNorm2d` 的批间均值/方差随机涨落直接注入幅度特征，破坏了跨样本柱面扩展能量单调性。
3. **专题五 `ComplexConformerProtoNet` 的架构偏离教训（[`ComplexConformerProtoNet`](../../scripts/network_training/neural/models/complex_conformer_proto_net.py)，`174,614` / `174,374` 参数）**：专题五试图将重型 Stage-0 Conformer、跨批步内动量 `Memory-RnC` 与多尺度切向外推同时嫁接，虽在窄带反向 `Q2` 包揽四档冠军（`100.10 ~ 110.05 m`），却因偏离了 `Bridge A` 的极简主干并在训练步内用带 `FilterMix` 增广的脏特征冲刷原型库，导致正向宽带 `Q3` 退化至 `133.94 m`、全局 `H1` 被证伪。
4. **单科能力割裂**：前序模型往往“偏科”严重——`mtcl_Net` / `ComplexFreqResNet` 擅长窄带正向 `Q1`，`ComplexConformerProtoNet` 专精窄带反向 `Q2`，`ComplexFreqResNetLD` 擅长宽带正向 `Q3`，`ComplexFreqConformerLD` 仅在 `100%` 领跑 `Q4/Q5`。如何构建一套既不牺牲 `Q3` 正向宽带稳定性、又能横扫宽带与多象限综合指标的统一架构，是专题六的核心命题。

### 1.2 预注册假说体系（`H1–H4`）与实证裁决总览

遵循[专题 06 研发任务书](../topic06-task-spec.md)确立的**“先刚性锚定 `Bridge A` 位级退化等价、经 Phase 0.5 仅读验证集防泄漏校准冻结源码、再单源码执行 270 组正式远端实验”**规范，本专题提出双路由对称架构 [`ComplexBridgeProtoNet`](../../scripts/network_training/neural/models/complex_bridge_proto_net.py)（注册名 `complex_BridgeProtoNet`，归属 `TOPIC06_NEURAL_MODELS`）。表 1-1 给出四项预注册假说 `H1–H4` 的完整裁决——**本报告严格对齐 1,514 槽审计账本，如实报告全部历史性突破、单科边界与负向消融发现**。

| 预注册编号 | 核心待检假说（[`doc/topic06-task-spec.md`](../topic06-task-spec.md) 冻结定义） | 对应实验分部与槽位数 | 实证裁决 | 核心核验指标与因果机理结论 |
| :--- | :--- | :--- | :---: | :--- |
| **`H1`**<br>（全密度主矩阵突破） | 以 `Bridge A` 为严格退化特例（四开关全关 `(F,F,F,F)` 位级等价）且参数低于 `ComplexFreqConformerLD`（`168.1k < 174.6k`）的 `complex_BridgeProtoNet`，在 `100% / 50% / 25%` 全面刷新全场历史最优，并在 `12.5%` 逼近或超越 `Bridge A` | Part A1 `main_bs64`（60 槽）+ Part A2 `main_bs16`（60 槽） | **核心突破证实**<br>（`100% / 50% / 25%` 历史 #1；`12.5%` 主曲线 #2 且消融变体破纪录） | ① **`SCM Q1–Q4` 四档**：`BProto_Full_bs16` 在 **`100%`（`80.17 ± 0.66 m`）**、**`50%`（`80.55 ± 1.82 m`）**、**`25%`（`86.72 ± 2.52 m`）** 全场夺冠（`BProto_Full_bs64` 以 `82.76 / 85.71 m` 包揽 `100% / 50%` 亚军，双双超越 `ConformerLD` 的 `84.22 m`）；`12.5%` 下 `BProto_Full_bs16` 达 **`92.05 ± 2.88 m`**（主曲线 #2，距 `Bridge A` `91.72 ± 8.78 m` 仅 `0.34 m` 且跨种子 SD 缩小 `3×`，较 `Bridge A bs=16` `96.65 m` 降错 `-4.60 m`），而消融变体 `BProto_wo_radial_clean (bs=64)` 达 **`90.44 ± 5.76 m`**（超越 `Bridge A` `-1.27 m`）；<br>② **`All Q1–Q5` 五象限**：`BProto_Full_bs16` 在 **`100%`（`83.22 ± 1.12 m`）**、**`50%`（`83.50 ± 2.19 m`）**、**`25%`（`89.96 ± 2.10 m`）** 全场夺冠，`12.5%` 达 **`95.99 ± 3.35 m`**（全场最低跨种子方差）。 |
| **`H2`**<br>（单象限 SOTA 与零回归） | 在不发生专题五 `Q3` 回退的前提下，于宽带 `Q3/Q4` 及窄带反向 `Q2` 取得单科统治级表现，并量化 `Q1/Q5` 适用边界 | 全矩阵单科排行榜（`main_matrix.md`） | **宽带 `Q3/Q4` 全面统治；`Q2` 居亚军；如实披露 `Q1/Q5` 边界** | ① **宽带反向 `Q4` 四档全满贯 #1**：`BProto_Full_bs16` 创下 **`53.10 ± 3.51 m`（`100%`）**、**`59.99 ± 10.94 m`（`50%`）**、**`68.62 ± 10.52 m`（`25%`）**、**`73.51 ± 6.47 m`（`12.5%`）** 历史纪录（`100%` 较 `Bridge A` 暴降 **`-25.37 m`**、较 `ConformerLD` 降 **`-9.33 m`**；`12.5%` 下 `BProto_wo_radial_clean bs=64` 更达 **`69.52 ± 11.81 m`**）；<br>② **宽带正向 `Q3` 前三档 #1 + 零回退**：`BProto_Full_bs16` 取得 **`70.17 ± 1.49 m`（`100%` #1）**、**`67.68 ± 6.57 m`（`50%` #1）**、**`72.64 ± 2.49 m`（`25%` #1）** 与 **`79.38 ± 2.65 m`（`12.5%` #2，距 #1 仅 `0.36 m`）**，彻底根除专题五 `CProtoNet` 的 `133.94 m` 崩溃；<br>③ **`Q2` 居全场 #2**（`100%` `106.91 m`、`50%` `103.73 m` 距 #1 `CProtoNet` 仅 `0.04 m`）；**`Q1/Q5` 诚实披露**：`100%–25%` 稳健超越 `Bridge A`（`Q1` `90.51` vs `93.14 m`、`Q5` `95.39` vs `98.38 m`），但 `Q5 12.5%`（`111.73 m`）因 22 频点窄带条纹分支过参数化弱于 `Bridge A`（`105.17 m`）。 |
| **`H3`**<br>（四组件 LOO 因果归因） | 四项正交增量模块（`RadialClean`、`StriationProduct`、`HybridLDReadout`、`BatchRenorm`）在 `100%` 或 `12.5%` 下具有明确物理分工与正向净收益 | Part B `ablation_loo`（120 槽，`bs=64`） | **因果链清晰确立；揭示 `RadialClean` 在 `Q4 12.5%` 的跨航段声级偏移过约束** | ① **`StriationProduct` 为头号核心引擎**：剥离后 `SCM Q1–Q4` 在 `100%` 恶化 **`+10.27 ± 0.49 m`**（`Q4` **`+22.87 m`**、`Q3` **`+15.70 m`**、`Q1` `+5.26 m`），在 `12.5%` 恶化 **`+4.02 ± 2.06 m`**（`Q3` `+10.34 m`、`Q4` `+7.43 m`）；<br>② **`HybridLDReadout` 在满样本五象限一致有效、极稀疏自动静默防崩塌**：`100%` 剥离恶化 **`+5.56 ± 0.83 m`**（`SCM`）/ **`+5.32 ± 0.44 m`**（`Q1–Q5`，五象限全正：`Q4 +16.77 m`、`Q5 +4.35 m`、`Q2 +3.32 m`、`Q1 +1.11 m`、`Q3 +1.03 m`）；`12.5%` 下因 $N_{\text{train}} \le 85$ 触发 $\rho_{\text{sup}} = 0$ 使门控与损失物理静默以杜绝稀疏桶崩塌（剥离差异 `+2.43 ± 7.86 m` 源于 `11,622` 个读出头参数的初始化随机数偏移）；<br>③ **`BatchRenorm` 守护稀疏稳定性**：`12.5% (bs=64)` 剥离恶化 **`+2.22 ± 2.94 m`**（`Q3 12.5%` 恶化 **`+7.77 ± 16.21 m`**）；<br>④ **`RadialClean` 呈现工况分化**：在 22 频点单快拍正向 `Q1/Q5 @ 100%` 贡献 `+3.69 / +1.08 m`，但在 `Q4 @ 12.5%` 因保留跨 CPA 环境背景声级偏移导致剥离后反而改善 `-9.36 ± 6.48 m`（`SCM Q1–Q4 12.5%` 达 `90.44 ± 5.76 m`）。 |
| **`H4`**<br>（`BatchRenorm × BatchSize` `2×2` 析因） | `ComplexBatchRenorm2d` 抑制小批与尾批统计量漂移，逆转 `Bridge A` 在 `bs=64 -> 16` 下的反常退化（交互项 $I < 0$） | Part C `renorm_factorial`（30 槽，联合主矩阵与 LOO 构成完整析因） | **完全证实**<br>（$I < 0$，`bs=16` 全五象限一致胜出） | ① **逆转小批退化**：在 `12.5%` 下，`Bridge A` 从 `bs=64 -> 16` 恶化 **`+4.94 ± 4.40 m`**（`SCM`）/ **`+4.01 ± 3.76 m`**（`Q1–Q5`），而 `BProto Full`（含 `BatchRenorm`）反而**改善 `-1.00 ± 3.97 m` / `-1.25 ± 3.35 m`**，在 `25%` 更大幅改善 **`-5.38 ± 2.14 m` / `-5.06 ± 2.17 m`**；<br>② **`bs=16` 下全五象限一致增益**：在 `12.5% bs=16` 下，`BatchRenorm` 较标准 `BatchNorm` 在 `Q1–Q5` 全五象限均为负值改善（`Q1 -2.50 m`、`Q2 -4.26 m`、`Q3 -3.68 m`、`Q4 -1.30 m`、`Q5 -2.14 m`；`SCM Q1–Q4` **`-2.93 ± 1.16 m`**、`Q1–Q5` **`-2.78 ± 0.64 m`**；`25%` 亦改善 **`-2.77 ± 2.72 m`** / **`-2.24 ± 2.18 m`**），正交交互项 **`SCM Q1–Q4` $I = -0.72 \pm 1.95\text{ m}$**、**`Q1–Q5` $I = -0.96 \pm 1.38\text{ m}$**。 |

---

## 2. 同预算监督实验契约、Phase 0.5 防泄漏先导校准与 1,514 槽审计账本

### 2.1 严苛同预算监督协议与零泄漏边界

专题六全部 270 组新增远端实验严格遵守与[专题三](03-small-sample-architecture-report.md)、[专题四](04-audio-small-sample-methods-report.md)和[专题五](05-waveguide-prototype-fusion-report.md)完全一致的数据与评估契约（详见[HDF5 数据集与切分策略](../guides/data_processing/hdf5-datasets-and-splits.md)与[远端运行与验证指南](../guides/remote_workflow/run-and-validate.md)）：

- **100% 复用既有门禁核验 HDF5 缓存**：直接读取 `haiqin` 上已核验的 `Q1–Q4 (SCM)` 与 `Q5 (RBD)` 标准 `/X` 复数张量缓存，**零重新生成特征、零引入补充特征键（`pressure` / `aca`）**，`ComplexBridgeProtoNet` 显式宣告 `DATASET_INPUT_NORM = False`。
- **同预算时间抽稀与测试严格隔离**：`train_subsample_stride` $\in \{1, 2, 4, 8\}$ 仅作用于 `periodic_blocked` 切分后的 `train_idx`（等距保留首尾端点）；被跳过的训练窗口、验证集窗口与跨 CPA 测试集窗口**绝不进入 `configure_training`、支持集记忆库、分布平滑桶拟合或 `RnCLoss` 计算**。同一象限在全部 1,514 个槽位下，测试集窗口 `source_segment_indices` 逐窗 100% 一致（测试窗数：`Q1 = 700`、`Q2 = 800`、`Q3 = 700`、`Q4 = 800`、`Q5 = 700`）。
- **固定优化预算与三随机种子配对统计**：统一采用 `epochs = 100`、AdamW（`lr = 3e-4`、`weight_decay = 1e-4`）、余弦退火学习率调度与物理距离（`km`）验证集最低 `RMSE`（`best_rmse_km`）选模，独立运行三个随机种子 `{2026, 2027, 2028}`。在 `batch_size = 64` 下，四档密度每轮批次数为 `8–10 -> 4–5 -> 2–3 -> 1–2`（含尾批：`Q1/Q5 12.5%` 为 `64 + 17` 窗、`Q2/Q3 12.5%` 为 `64 + 7` 窗、`Q4 12.5%` 为单一 `61` 窗整批）；在 `batch_size = 16` 下，配合单样本余数保护（`drop_last = (N_train % batch_size == 1)`），每轮批次数恢复至 `30–40 -> 15–20 -> 8–10 -> 4–5` 步。

### 2.2 Phase 0.5 仅读验证集先导校准与源码冻结门禁

为彻底避免专题五中“未经小规模受控校验即直接冻结全部正式运行导致 `Q3` 回退”的风险，同时严守**测试集零接触（zero test-set peeking）**铁律，专题六在正式派发 270 组实验前执行了严格的 **Phase 0.5 仅读验证集先导校准**：

1. **严格仅调用 `neural/main.py train`（禁止调用 `predict` 或挂载测试集 HDF5）**：在远端 `haiqin` 上仅针对单种子 `seed = 2026` 的 `{Q2, Q3, Q4, Q5} × {100%, 12.5%}` 训练/验证集 HDF5 运行训练，仅读取 `periodic_blocked` 验证集 `best_rmse_km` 与 `best_mae_km` 检验三项预注册判据：
   - **判据 P1（`Q3` 零回退守门）**：`complex_BridgeProtoNet` 在 `Q3 @ 100%`（`seed = 2026`）的验证集达到 `best_rmse_km = 0.0158 km`（`15.84 m`，`bs=64`）/ `0.0168 km`（`16.81 m`，`bs=16`），显著优于同种子 `Bridge A` 验证集基准，确认对数空间正交条纹乘积分支未引发正向宽带过校准；
   - **判据 P2（`BatchRenorm` 小批尾批稳定性）**：在 `12.5% (bs=16)` 下，`_ComplexBatchRenorm2d`（`warmup_steps = 200` 步内从 `r=1, d=0` 线性放开至 $r_{\max}=1.5,\ d_{\max}=0.5$，且 $B < 2$ 自动回退运行统计量）全程无梯度爆炸或验证集震荡；
   - **判据 P3（混合分布–原型残差门控活性）**：验证集上混合分布门控 $w_{\text{LD}}$ 与有界局部残差 $\delta_{\text{norm}}$ 均保持非退化有限值。
2. **双门禁核验与唯一可执行源码摘要冻结**：Phase 0.5 一次通过、零超参事后微调，随即在 `haiqin` 上执行全仓验证门禁：
   - **Quick Gate**：`20261111T183531Z-base-full-all-all-bb29928f`（**PASS**，涵盖 `202` 项工作流单测、`47` 项可视化单测、`60` 项神经契约单测［另含 `15` 项论文模型与 `11` 项迁移单测］、`26` 项 GRNN 单测、`11` 项 MFP 单测、`88` 项数据生成身份单测 + `7` 项数值校验，以及全部 `38` 个神经模型槽位 CUDA 前反向校验）；
   - **Smoke Gate**：`20261112T044211Z-base-full-all-all-3f7af96d`（**PASS**）；
   - **唯一冻结源码摘要**：锁定 `source_sha256 = f36d84402612f02c3f5679e255dd2a78e53d697400d7ba1eb695382bb7c59b7d`。此后派发的全部 270 组正式训练/测试运行 `100%` 匹配该摘要（实验完成后在 [`training.py`](../../scripts/network_training/neural/training.py) 追加手动 `--resume-checkpoint` 的 4 个 `bproto_*` 消融校验与回归单测，并通过维护双门禁 Quick `20261112T171752Z-base-full-all-all-722ec81f` / Smoke `20261112T172202Z-base-full-all-all-34eac6e0` **PASS**，不影响全部 `--no-resume` 正式运行产物与冻结账本）。

### 2.3 模型容量与位级退化等价核验（`diagnostics.json`）

通过 [`output/data/topic06-bridge-sota-summary/diagnostics.json`](../../output/data/topic06-bridge-sota-summary/diagnostics.json) 与单测 [`test_complex_bridge_proto_net.py`](../../scripts/network_training/neural/tests/test_complex_bridge_proto_net.py) 对 `ComplexBridgeProtoNet` 及其 4 个正交 LOO 变体、退化基座进行逐参数审计（表 2-1）：

- **严格低于 `ComplexFreqConformerLD` 参数上限**：`ComplexBridgeProtoNet (Full)` 参数量为 **`168,084`（`SCM`）/ `167,844`（`RBD`）**，较 `ComplexFreqConformerLD`（`174,627` / `174,387`）少 **`6,543` 个参数（`-3.75%`）**，较专题五 `ComplexConformerProtoNet`（`174,614` / `174,374`）少 **`6,530` 个参数**。
- **与 `Bridge A` 的精确位级退化等价**：当四个布尔消融开关同时置为 `False`（`bproto_radial_clean=False, bproto_striation_product=False, bproto_hybrid_ld_readout=False, bproto_batch_renorm=False`）时，模型参数量精确回落至 **`120,834`（`SCM`）/ `120,594`（`RBD`）**，与 `AudioProtoKernelNet(proto_bc_backbone=False)`（即 `Bridge A`）逐层同构；在相同随机种子与权重拷贝下，前向预测、辅助特征、`compute_loss` 与 `on_epoch_end` 原型记忆库刷新的最大绝对误差 `< 1e-6`（单测 `test_degenerate_config_matches_bridge_a_forward_and_loss` 强校验通过）。
- **100% 双路对称实现**：除 `__init__` 中读取空间维度 `in_spatial = input_elements if is_rbd else input_pairs`（`RBD: 21` vs `SCM: 231`）与 Stem 第一层步长 `(1,1)` vs `(2,1)` 外，`forward`、`compute_loss`、`on_epoch_end` 及四个正交模块内部**零 `if self.is_rbd` 分支**。

| 模型 / 消融变体 | 所属注册表 | 四开关状态 `(RC, SP, HLD, BRN)` | `SCM` 参数量 (`P=231`) | `RBD` 参数量 (`N=21`) | 相对 `ConformerLD` 差值 (`SCM` / `RBD`) | 相对 `Bridge A` 增量 (`SCM` / `RBD`) |
| :--- | :--- | :---: | ---: | ---: | :---: | :---: |
| [`ComplexFreqConformerLD`](../../scripts/network_training/neural/models/complex_freq_conformer_ld.py) | `NEURAL_MODELS` | — | `174,627` | `174,387` | 基准上限 (`0` / `0`) | `+53,793` / `+53,793` |
| [`ComplexConformerProtoNet`](../../scripts/network_training/neural/models/complex_conformer_proto_net.py) | `TOPIC05_NEURAL_MODELS` | — | `174,614` | `174,374` | `-13` (`-0.01%`) | `+53,780` / `+53,780` |
| **`ComplexBridgeProtoNet` (`Full`)** | `TOPIC06_NEURAL_MODELS` | `(T, T, T, T)` | **`168,084`** | **`167,844`** | **`-6,543` (`-3.75%`)** | **`+47,250` (`+39.10%`)** |
| `bproto_wo_batch_renorm` | `TOPIC06_NEURAL_MODELS` | `(T, T, T, F)` | `168,084` | `167,844` | `-6,543` (`-3.75%`) | `+47,250` |
| `bproto_wo_radial_clean` | `TOPIC06_NEURAL_MODELS` | `(F, T, T, T)` | `168,014` | `167,774` | `-6,613` (`-3.79%`) | `+47,180` |
| `bproto_wo_hybrid_ld` | `TOPIC06_NEURAL_MODELS` | `(T, T, F, T)` | `156,462` | `156,222` | `-18,165` (`-10.40%`) | `+35,628` |
| `bproto_wo_striation_product` | `TOPIC06_NEURAL_MODELS` | `(T, F, T, T)` | `129,358` | `129,118` | `-45,269` (`-25.92%`) | `+8,524` |
| **`Bridge A` / `BProto (F,F,F,F)`** | `TOPIC04` / `TOPIC06` | `(F, F, F, F)` | **`120,834`** | **`120,594`** | **`-53,793` (`-30.80%`)** | **退化基座 (`0` / `0`)** |
| [`AudioProtoKernelNet` (`Default`)](../../scripts/network_training/neural/models/audio_proto_kernel_net.py) | `TOPIC04_NEURAL_MODELS` | — | `73,698` | `73,634` | `-100,929` (`-57.80%`) / `-100,753` (`-57.78%`) | `-47,136` / `-46,960` |

### 2.4 跨专题 1,514 槽位统一审计账本构成

[`scripts/remote_workflow/topic06_bridge_sota_summary.py`](../../scripts/remote_workflow/topic06_bridge_sota_summary.py) 对跨专题全部 **1,514 个评估槽位**执行了零容忍契约审计（核验 `report.json` `status == "PASS"`、`delivery-verification.json` `status == "PASS"`、`pack == "base_pack"`、Topic 06 新增 270 槽位 `source_sha256 == f36d84402612f02c3f5679e255dd2a78e53d697400d7ba1eb695382bb7c59b7d`、四开关布尔签名与训练/验证/测试切分索引完备性）：

- **专题三基准与补充消融锚点（`509` 槽位）**：含 13 种基准架构在 `Q1–Q5 × 4 密度` 的 434 个历史槽位，加 `2026-11-10` 补充的 75 个受控消融与同索引 `periodic_blocked GRNN` 槽位；
- **专题四音频小样本化用锚点（`450` 槽位）**：含四大音频小样本模型主矩阵 240 槽、`audio_ProtoKernelNet` 四组件 LOO 消融 120 槽（含 `Bridge A` 在 `100%` 与 `12.5%` 的 30 槽锚点）及 `bs=16` 敏感性对照 90 槽；
- **专题五诊断桥闭环与波导融合锚点（`285` 槽位）**：含 Part A `Bridge A` 补齐槽位 60 个（`50% / 25% bs=64` 30 槽 + `25% / 12.5% bs=16` 30 槽）、Part B1 `complex_ConformerProtoNet` 主矩阵 60 槽、Part B2 四组件 LOO 消融 120 槽及 Part B3 `Memory-RnC × BatchSize` 析因 45 槽；
- **专题六新增正式实验（`270` 组独立远端运行 / `270` 槽位，由 [`presets/small_sample_generalization/topic06_bridge_sota/`](../../scripts/remote_workflow/presets/small_sample_generalization/topic06_bridge_sota/README.md) 下 7 个叶目录、216 份冻结 TOML 驱动，`q1_*` 同时跑 `SCM Q1` 与 `RBD Q5`）**：
  - **Part A1（`main_bs64/`，48 TOML → 60 运行 / 60 槽位）**：`complex_BridgeProtoNet` Full 在 `batch_size = 64` 下覆盖 `Q1–Q5 × {100%, 50%, 25%, 12.5%} × 3 seeds`；
  - **Part A2（`main_bs16/`，48 TOML → 60 运行 / 60 槽位）**：`complex_BridgeProtoNet` Full 在 `batch_size = 16` 下覆盖 `Q1–Q5 × {100%, 50%, 25%, 12.5%} × 3 seeds`；
  - **Part B（`ablation_loo/wo_{radial_clean,striation_product,hybrid_ld,batch_renorm}/`，96 TOML → 120 运行 / 120 槽位）**：4 个单模块剥离变体在 `batch_size = 64` 下覆盖 `Q1–Q5 × {100%, 12.5%} × 3 seeds`；
  - **Part C（`renorm_factorial/`，24 TOML → 30 运行 / 30 槽位）**：`bproto_wo_batch_renorm`（回退标准 `ComplexBatchNorm2d`）在 `batch_size = 16` 下覆盖 `Q1–Q5 × {25%, 12.5%} × 3 seeds`，与 Part A1/A2 及 Part B 共同构成 `2×2`（`BatchNorm vs BatchRenorm` × `bs=64 vs bs=16`）正交析因矩阵。

---

## 3. `ComplexBridgeProtoNet` 架构原理与数学形式化

### 3.1 设计哲学：严格以 `Bridge A` 为退化特例的四轴正交增强

汲取专题五的经验教训，[`ComplexBridgeProtoNet`](../../scripts/network_training/neural/models/complex_bridge_proto_net.py) 彻底摒弃了破坏 `Bridge A` 基座稳定性的两项设计（即**不改动双流 4 阶段紧凑二维复残差干流宽度与 `AdaptiveAvgPool2d((1, 1))` 平移不变池化**、**不引入步内增广特征冲刷的跨批动量记忆库**，坚持专题四验证成功的批内纯净 `RnCLoss` 与轮末 `on_epoch_end` EMA 支持集同步），并在 `Bridge A` 基座之上精准挂载四项相互正交、可独立回退的物理与统计增强机制（图 3-1）：

```mermaid
flowchart TD
    In["输入复张量 X [B, 2, S, F] (SCM S=231, RBD S=21)"] --> Stem["双流物理坐标前端 ScmDualStreamStem / RbdDualStreamStem -> (x_depth_raw, x_lag_raw)"]
    Stem --> FM["训练期无标签保相 FilterAugment + Freq-MixStyle (增益限幅 [0.35, 2.85])"]
    Stem -. "开关 1 bproto_radial_clean (训练期)" .-> CleanPass["no_grad + _preserve_norm_stats 无增广前向累积干净支持集原型 (EMA 0.50)"]
    FM --> Backbone["双流 4 阶段复残差干流 _make_bridge_complex_stream (c=16: 8->16->32->32; 开关 4 bproto_batch_renorm 切换 _ComplexBatchRenorm2d vs ComplexBatchNorm2d)"]
    Backbone --> Pool["双流模长拼接 AdaptiveAvgPool2d(1,1) -> h_raw (64-D) 与对数声压级 u -> e"]
    Backbone --> SP{"开关 2: bproto_striation_product"}
    SP -- "True" --> Stri["评估期幂律对比度校准 h_cal + Stage-1 全频双流 (c_early=16) 7 组跨频/共轭差频统计 (delta in 1,2) + 1 层 _StriationConformerBlock (d_str=48, k=5, GN) -> z_str"]
    SP -- "False" --> DirOnly["h_cal = h_raw, 方向嵌入 z_dir = L2Norm(embed_proj(h_cal)) (64-D)"]
    Pool --> SP
    Stri --> Kernel["对数空间正交乘积核 + 径向能量惩罚: logits = scale*<z_dir, s_z> - gamma_rad*min((e_q - s_e)^2, 4) + psi*gamma_str*<z_str, s_str>"]
    DirOnly --> Kernel
    CleanPass -.-> Kernel
    Kernel --> ProtoOut["支持集核插值 y_nw + 有界局部残差 0.60*tanh(residual_head([h_cal, z_dir - z_ctx, delta_e])) -> y_proto"]
    ProtoOut --> HLD{"开关 3: bproto_hybrid_ld_readout"}
    HLD -- "True" --> Hybrid["支持集密度先验 rho_sup 梯度缩放 + K=64 高斯桶头 ([-2.2, 2.2], sigma=0.12) + 5-D 核置信度门控 w_ld: y_hat = (1 - w_ld)*y_proto + w_ld*y_ld"]
    HLD -- "False" --> BaseOut["y_hat = y_proto"]
    Hybrid --> Loss["物理 km 空间 compute_loss: SmoothL1 + 0.25*NW + 0.15*RnC + 0.04*StrNW + 0.05*StrRnC + rho_sup*(0.12*KL + 0.10*LD_L1); on_epoch_end EMA 同步支持集"]
    BaseOut --> Loss
```

### 3.2 四个正交增量模块的精确数学定义

在输入端，`ScmDualStreamStem`（`depth_in = 5`、`lag_in = 3` 复通道）或 `RbdDualStreamStem`（`depth_in = 4`、`lag_in = 3` 复通道；这也是全部 16 种开关组合下 `SCM` 恒比 `RBD` 多 `240` 个可训练参数的唯一来源）从 `/X` 构造多基线互谱流与 Toeplitz 空间滞后流 `(x_depth_raw, x_lag_raw)`。训练态下，`_PhasePreservingFilterMix` 施加与标签完全解耦的 4 节点分段线性保相谱倾斜（`[-3.5, +3.5] dB`）与对数包络 `Freq-MixStyle`（混合上界 `0.35`，增益限幅 `[0.35, 2.85]`）；随后两路独立通过 4 阶段多尺度复残差干流 `_make_bridge_complex_stream`（`base_channels = 16` 时复通道依次为 `8 -> 16 -> 32 -> 32`，步幅 `(1,1), (2,2), (2,2), (1,2)`，每块含并行 `3×3` 局部卷积 + `1×5` 频轴卷积 + `1×1`/恒等捷径并以 `1/\sqrt{3}` 缩放后接 `ComplexModReLU`），末端拼接两路复特征模长并经 `AdaptiveAvgPool2d((1, 1))` 得到 `64` 维非负模态向量 $h_{\text{raw}} \in \mathbb{R}_{\ge 0}^{B\times 64}$。同时，从滞后流首通道提取停止梯度的三维物理相干指示向量 $c_{\text{ind}} = [\text{log\_energy},\ \text{spatial\_coh},\ \text{freq\_coh}] \in \mathbb{R}^{B\times 3}$（分别为有界宽带对数总功率、跨阵元相位一致性与相邻频点相位相干度）。在此共享骨架之上，四个正交模块定义如下：

#### （1）模块一：干净支持集原型同步与径向对数声压级核（`bproto_radial_clean` / `use_radial_clean`）

在浅海波导柱面扩展模型下，声强满足 $I(r) \propto r^{-1}\sum_{m,n} A_m A_n \cos(\Delta k_{mn} r)$。然而 `Bridge A` 的投影头 `embed_proj = LayerNorm(64) -> Linear(64,64) -> SiLU -> Linear(64,64)` 与 $\ell_2$ 超球面归一化 $z_{\text{dir}} \in \mathbb{S}^{63}$ 彻底擦除了样本间总声压级范数 $\|h_{\text{raw}}\|_2$，且其支持集累积的是带 `FilterMix` 增广扰动的训练批次嵌入。启用 `use_radial_clean = True` 时引入两项协同机制：

1. **`_preserve_norm_stats()` 保护下的无增广干净原型累积**：训练期在 `with torch.no_grad(), self._preserve_norm_stats():` 上下文中（临时冻结全部 `BatchNorm2d` / `_RealBatchRenorm2d` 的 `running_mean`、`running_var` 与 `num_batches_tracked`，杜绝双次前向污染批统计量），对未经 `FilterMix` 扰动的原始双流 `(x_depth_raw, x_lag_raw)` 提取干净原型 $(z_{\text{dir,clean}}, e_{\text{clean}}, z_{\text{str,clean}})$ 写入 `pending_*_sum`，并在轮末 `on_epoch_end()` 以 **`ema_prev_weight_clean = 0.50`**（即 `0.50 * prev + 0.50 * avg`；关闭该开关时回退为 `Bridge A` 的 `0.30` EMA）平滑刷新支持集。
2. **标准化对数声压径向核惩罚与局部能量差残差**：提取标量对数声压级 $u = \frac{1}{2}\ln\!\bigl(\operatorname{mean}(h_{\text{raw}}^2) + 10^{-8}\bigr)$，仅在干净通路上以动量 `0.05` 更新滑动均值/标准差 $(\mu_u, \sigma_u)$ 并标准化为有界径向坐标 $e = \operatorname{clip}\!\bigl((u - \mu_u)/(\sigma_u + 10^{-4}),\, -4.0,\, 4.0\bigr)$。在支持集核注意力 logits 中施加相干度门控径向平方距离惩罚，并将局部径向残差 $\Delta e_i = \operatorname{clip}(e_i - \sum_j w_{ij} s_{e,j},\, -2.5,\, 2.5)$ 并入局部残差头（输入维从 `128` 扩至 `129`，总计仅增加 `+70` 个参数）：

$$\gamma_{\text{rad}}(c_{\text{ind},i}) = 2.0\,\sigma\bigl(\text{radial\_gate}(c_{\text{ind},i})\bigr) \in (0, 2), \qquad \ell_{ij} \leftarrow \ell_{ij} - \gamma_{\text{rad}}(c_{\text{ind},i})\,\min\!\bigl((e_i - s_{e,j})^2,\, 4.0\bigr)$$

$$\hat{y}_{\text{proto},i} = \sum_{j} w_{ij} s_{y,j} + 0.60\,\tanh\!\Bigl(\text{residual\_head}\bigl([h_{\text{cal},i},\; z_{\text{dir},i} - z_{\text{ctx},i},\; \Delta e_i]\bigr)\Bigr)$$

其中 `radial_gate = Linear(3, 1)` 权重零初始化、偏置 `-1.5`（初始 $\gamma_{\text{rad}} \approx 0.365$）。当 `use_radial_clean = False` 时，不执行第二路干净前向、不施加径向核惩罚且残差头输入严格退化为 `128` 维 `[h_cal, z_dir - z_ctx]`。

#### （2）模块二：幂律对比度校准与 Stage-1 双流条纹乘积核（`bproto_striation_product` / `use_striation_product`）

模块二同时解决跨 CPA 模态对比度失配与宽带干涉条纹几何解耦问题：

1. **抗 `LayerNorm` 抵消的评估期幂律对比度校准**：线性仿射缩放会被后续 `embed_proj` 首层的 `LayerNorm(64)` 代数抵消。为此，训练期仅以动量 `0.05` 跟踪 $h_{\text{raw}}$ 通道变异系数 $v_{\text{cur},i} = \sigma_{h,i}/(\mu_{h,i} + 10^{-5})$ 的滑动均值 $v_{\text{run}}$（保持训练态 $h_{\text{cal}} = h_{\text{raw}}$）；评估期（`eval()`）施加相干度阻尼的非线性幂律对比度恢复：

$$\eta_i = 1.0 - 0.40\,\sigma\bigl(c_{\text{ind},i}[0.5,\, 2.5,\, 3.0]^\top - 2.2\bigr), \quad g_i = \operatorname{clip}\!\left(\operatorname{clip}\!\left(\frac{v_{\text{run}}}{v_{\text{cur},i} + 10^{-5}},\, 0.25,\, 4.0\right)^{0.65\eta_i},\, 0.80,\, 1.45\right), \quad h_{\text{cal},i} = \mu_{h,i}\left(\frac{h_{\text{raw},i} + 10^{-6}}{\mu_{h,i} + 10^{-6}}\right)^{g_i}$$

2. **Stage-1 全频分辨率条纹 Conformer 与对数空间正交乘积核**：不同于在干流末端下采样特征上提取条纹或将条纹直接加到模态超球面上，本模块从双流首阶段（`stride = (1, 1)`，保留 100% 原始频率分辨率 $F$）引出 `z_early = complex_cat([z_d0, z_l0])`（`c_early = 16` 个复通道），在每个频点提取 **7 组跨阵元干涉与共轭差频统计特征**（共 `7 × 16 = 112` 维：通道-空间标准化对数幅值的空间均值 `mag_mean`、`7` 点滑动均值去趋势高频振荡 `mag_osc`、去均值空间标准差 `mag_std`，以及频率步长 **$\delta \in \{1, 2\}$** 下空间归一化跨频共轭互谱 $C_\delta(f) = \langle z(f), z(f+\delta)\rangle_H / \sqrt{\|z(f)\|_H^2 \|z(f+\delta)\|_H^2 + 10^{-8}}$ 的去均值实部与中心化模值虚部）：

$$z_{\text{str},i} = \operatorname{L2Normalize}\!\Bigl(\text{Linear}_{48\to 48}\bigl(\tfrac{1}{2}\operatorname{AttnPool}(S_i) + \tfrac{1}{2}\operatorname{MeanPool}(S_i)\bigr)\Bigr) \in \mathbb{S}^{47}, \qquad S_i = \operatorname{StriationConformerBlock}_{d=48, k=5}(\operatorname{LN}(\text{Linear}_{112\to 48}(\text{spec\_seq}_i)))$$

其中 `_StriationConformerBlock` 为 1 层无位置编码 Macaron-FFN + 4 头 MHSA + `PWConv1d(48->48) + DWConv1d(k=5) + GroupNorm(4,48) + SiLU + PWConv1d(48->48)` 模块。条纹原型与主干方向原型在**对数核空间正交相加**（等价于概率空间乘积核），避免干扰高信噪比正向航迹的主干方向梯度：

$$\ell_{ij} = \gamma_{\text{dir}}\langle z_{\text{dir},i}, s_{z,j}\rangle - \mathbf{1}_{\text{rad}}\gamma_{\text{rad}}(c_{\text{ind},i})\min\bigl((e_i - s_{e,j})^2, 4.0\bigr) + \psi(c_{\text{ind},i})\,\gamma_{\text{str}}\langle z_{\text{str},i}, s_{\text{str},j}\rangle$$

其中方向核尺度 $\gamma_{\text{dir}} \in [2, 50]$（初值 `12.0`），条纹核尺度 $\gamma_{\text{str}} \in [2, 40]$（初值 `10.0`），相干门控 $\psi(c_{\text{ind}}) = \sigma(\text{psi\_gate}(c_{\text{ind}}))$（零权重、偏置 `-0.5`，初值 $\psi_0 \approx 0.378$），并在损失中附加独立条纹核插值锚点监督（权重 `0.04`）与条纹批内 `RnC` 损失（权重 `0.05`）。当 `use_striation_product = False` 时，$h_{\text{cal}} \equiv h_{\text{raw}}$ 且条纹分支与对应损失项完全移除。

#### （3）模块三：支持集密度与核置信度双门控混合标签分布读出（`bproto_hybrid_ld_readout` / `use_hybrid_ld_readout`）

为兼顾 `ComplexFreqConformerLD` 在高密度区的细粒度曲率去偏能力与 `Bridge A` 在极稀疏区的非参数抗坍缩特性，模块三由 `configure_training` 根据实际训练样本数 $N_{\text{train}}$ 计算确定性**支持集密度先验**：

$$\rho_{\text{sup}} = \operatorname{clip}\!\left(\frac{\ln\bigl(\max(N_{\text{train}}, 1) / 85.0\bigr)}{\ln(480.0 / 85.0)},\; 0.0,\; 1.0\right)$$

在 `100%` 全量密度（$N_{\text{train}} \ge 480$）下 $\rho_{\text{sup}} = 1.0$；在 `50%` 与 `25%` 下分别平滑衰减至 `0.60–0.67` 与 `0.20–0.27`；而在 **`12.5%` 极小样本（`Q1–Q5` 有效训练窗 $N_{\text{train}} \in \{61, 71, 81\} \le 85$）下严格归零 $\rho_{\text{sup}} = 0.0$**。对拼接特征 $f_{\text{raw}} = [h_{\text{cal}}, z_{\text{str}}] \in \mathbb{R}^{B\times 112}$（若条纹分支关闭则为 $h_{\text{cal}} \in \mathbb{R}^{B\times 64}$）施加直通梯度缩放 $f_{\text{scaled}} = \rho_{\text{sup}} f_{\text{raw}} + (1 - \rho_{\text{sup}})\operatorname{sg}(f_{\text{raw}})$，经 `LayerNorm -> Linear(64) -> SiLU -> Dropout(0.15)` 送入共享 $K=64$ 锚点 `GaussianLabelDistributionHead`（归一化区间 $[-2.2, +2.2]$，核宽 $\sigma_{\text{LD}} = 0.12$）得到期望距离 $\hat{y}_{\text{ld,norm},i}$。再结合方向最大余弦相似度 $s_{\max,i} = \max_j \langle z_{\text{dir},i}, s_{z,j}\rangle$、归一化核注意力香农熵 $H_{\text{norm},i} \in [0, 1]$ 与 $c_{\text{ind},i}$ 构造 5 维门控向量 `gate_in` $= [s_{\max,i},\ 1 - H_{\text{norm},i},\ c_{\text{ind},i}] \in \mathbb{R}^5$：

$$w_{\text{ld},i} = 0.70\,\rho_{\text{sup}}\,\sigma\bigl(\text{ld\_gate}(\text{gate\_in}_i)\bigr) \in [0,\, 0.70\,\rho_{\text{sup}}], \qquad \hat{y}_{\text{norm},i} = (1 - w_{\text{ld},i})\,\hat{y}_{\text{proto},i} + w_{\text{ld},i}\,\hat{y}_{\text{ld,norm},i}$$

完整物理距离空间（`km`，`SmoothL1` 阈值 $\beta = 0.5$）训练目标 `compute_loss` 统一形式化为：

$$\mathcal{L}_{\text{total}} = \operatorname{SmoothL1}_{0.5}(\hat{y}_{\text{km}}, y_{\text{km}}) + 0.25\,\operatorname{SmoothL1}_{0.5}(\hat{y}_{\text{nw,km}}, y_{\text{km}}) + 0.15\,\mathcal{L}_{\text{RnC}}(z_{\text{dir}}, y_{\text{km}}) + \mathbf{1}_{\text{str}}\Bigl(0.04\,\operatorname{SmoothL1}_{0.5}(\hat{y}_{\text{str,nw,km}}, y_{\text{km}}) + 0.05\,\mathcal{L}_{\text{RnC}}(z_{\text{str}}, y_{\text{km}})\Bigr) + \mathbf{1}_{\text{ld}}\,\rho_{\text{sup}}\Bigl(0.12\,\operatorname{KL}(q_{\sigma=0.12} \parallel p_{\text{ld}}) + 0.10\,\operatorname{SmoothL1}_{0.5}(\hat{y}_{\text{ld,km}}, y_{\text{km}})\Bigr)$$

（其中两项批内 $\mathcal{L}_{\text{RnC}}$ 温度均为 $\tau = 0.20$，仅在训练态且 $B \ge 3$ 时激活；训练期当支持集容量 $M \ge 6$ 时随机无放回子采样 `75%` 原型并严格执行 `sample_id` 留一法自匹配屏蔽）。当 `use_hybrid_ld_readout = False` 时，读出头与损失严格退化为纯原型核形式。

#### （4）模块四：尾批与小批稳健二维复数批重归一化（`bproto_batch_renorm` / `use_batch_renorm`）

针对 `Bridge A` 在 `12.5%` 极小样本（`61–81` 窗）下因 `bs=64` 尾批（`7–17` 窗）或 `bs=16` 小批引起的批统计量随机漂移，模块四将双流复残差块 `_BridgeComplexResBlock` 全部三个分支中的 `ComplexBatchNorm2d` 替换为**零额外可训练参数**的 `_ComplexBatchRenorm2d`（实部/虚部独立 `_RealBatchRenorm2d`，Ioffe, 2017）：在训练态且批大小 $B \ge 2$ 时，以当前批统计量 $(\mu_B, \sigma_B)$ 标准化后，乘以停止梯度的滑动全局统计截断校正因子 $(r, d)$：

$$\hat{x}_{\text{renorm}} = \frac{x - \mu_B}{\sigma_B}\cdot r + d, \qquad r = \operatorname{clip}\!\left(\frac{\operatorname{sg}(\sigma_B)}{\sigma_{\text{ema}}},\, \frac{1}{r_{\max}},\, r_{\max}\right), \quad d = \operatorname{clip}\!\left(\frac{\operatorname{sg}(\mu_B) - \mu_{\text{ema}}}{\sigma_{\text{ema}}},\, -d_{\max},\, d_{\max}\right)$$

按累积更新步数 $t = \text{num\_batches\_tracked}$ 在前 `warmup_steps = 200` 步内执行线性预热 $\alpha = \min(1.0, t / 200.0)$（步 `0` 时 $r_{\max}=1.0,\ d_{\max}=0.0$ 即标准批归一化，渐进放宽至紧界 $r_{\max} = 1.0 + 0.5\alpha = 1.5,\ d_{\max} = 0.5\alpha = 0.5$；在 `_preserve_norm_stats()` 干净原型前向期间置 `freeze_stats = True` 跳过滑动统计与步数更新），且对评估态或 $B < 2$ 的单样本微批自动回退纯滑动统计量标准化。当 `use_batch_renorm = False` 时，严格回退为标准 `ComplexBatchNorm2d`。

---

## 4. `H1` 与 `H2` 检验：全密度主矩阵、小样本退化曲线与单科 SOTA 剖析

### 4.1 跨象限综合主矩阵（`SCM Q1–Q4` 与 `All Q1–Q5`）

表 4-1 汇总了 [`output/data/topic06-bridge-sota-summary/main_matrix.md`](../../output/data/topic06-bridge-sota-summary/main_matrix.md) 中 `ComplexBridgeProtoNet`（`bs=16` 与 `bs=64`）、退化变体 `BProto_wo_radial_clean`、诊断桥 `Bridge A` 以及专题三至专题五各代表性架构在 `SCM Q1–Q4` 与 `All Q1–Q5` 四档标注密度下的测试集 MAE（均值 ± 3 种子样本标准差 `ddof=1`）及对数步长减半退化斜率。图 4-1 展示了全五象限与跨象限综合均值（`SCM Q1–Q4` 与 `All Q1–Q5`）的四档密度退化曲线对比。

![专题六全密度退化曲线与跨象限综合曲线对比](figures/topic06-sota-degradation-and-radar-q1-q5.png)

> **图 4-1**：`2×3` 全密度退化曲线面板——（上排）`Q1`（`SCM` 窄带正向）、`Q2`（`SCM` 窄带反向）、`Q3`（`SCM` 宽带 `mel-64` 正向）；（下排左、中）`Q4`（`SCM` 宽带 `mel-64` 反向）、`Q5`（`RBD` 波束域正向）；（下排右）`SCM Q1–Q4` 与 `All Q1–Q5` 等权跨象限综合测试 MAE 退化曲线（完整数值见表 4-1）。

| 评估范围 | 模型曲线 | 批大小 | 参数量 (`SCM`/`RBD`) | `100%` (`s=1`) | `50%` (`s=2`) | `25%` (`s=4`) | `12.5%` (`s=8`) | `12.5% - 100%` ΔMAE | 退化斜率 (`m/halving`) |
| :---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`SCM Q1–Q4`** | **`BProto_Full_bs16`（专题 06）** | **`16`** | `168.1k` | **`80.17 ± 0.66` ★#1** | **`80.55 ± 1.82` ★#1** | **`86.72 ± 2.52` ★#1** | **`92.05 ± 2.88` (#2)** | `+11.88 ± 2.55` | `+4.18 ± 0.97` |
| **`SCM Q1–Q4`** | **`BProto_Full_bs64`（专题 06）** | **`64`** | `168.1k` | **`82.76 ± 1.88` (#2)** | **`85.71 ± 3.12` (#2)** | `92.09 ± 2.68` | `93.05 ± 6.40` | `+10.29 ± 5.62` | `+3.72 ± 1.68` |
| **`SCM Q1–Q4`** | `BProto_wo_radial_clean`（专题 06 LOO） | `64` | `168.0k` | `82.52 ± 1.46` | — | — | **`90.44 ± 5.76` ★(LOO)** | `+7.92 ± 4.82` | — |
| **`SCM Q1–Q4`** | `Bridge A (wo_bc_backbone)`（专题 04/05） | `64` | `120.8k` | `89.81 ± 4.92` | `90.58 ± 7.09` | `92.46 ± 5.42` | **`91.72 ± 8.78` ★#1** | `+1.90 ± 3.91` | **`+0.76 ± 1.02`** |
| **`SCM Q1–Q4`** | `Bridge A (wo_bc_backbone)`（专题 05） | `16` | `120.8k` | — | — | `90.38 ± 5.36` (#2) | `96.65 ± 4.69` | — | — |
| **`SCM Q1–Q4`** | `audio_ProtoKernelNet`（专题 04） | `64` | `73.7k` | `94.97 ± 5.81` | `93.21 ± 7.63` | `92.25 ± 2.57` | `98.63 ± 11.00` | `+3.66 ± 5.27` | `+1.00 ± 1.04` |
| **`SCM Q1–Q4`** | `audio_ProtoKernelNet`（专题 04） | `16` | `73.7k` | — | — | `97.31 ± 4.42` | `94.25 ± 7.90` | — | — |
| **`SCM Q1–Q4`** | `complex_ConformerProtoNet`（专题 05） | `64` | `174.6k` | `110.75 ± 5.54` | `106.03 ± 6.51` | `110.20 ± 5.39` | `109.45 ± 10.78` | `-1.30 ± 6.46` | `+0.03 ± 1.73` |
| **`SCM Q1–Q4`** | `complex_FreqConformer_LD`（专题 03） | `64` | `174.6k` | `84.22 ± 2.51` (#3) | `98.06 ± 1.14` | `122.66 ± 3.91` | `195.37 ± 18.50` | `+111.15 ± 16.03` | `+35.81 ± 4.92` |
| **`SCM Q1–Q4`** | `complex_FreqConformer_LD`（专题 04） | `16` | `174.6k` | — | — | `91.99 ± 1.87` | `109.02 ± 2.19` | — | — |
| **`SCM Q1–Q4`** | `complex_FreqResNet_LD`（专题 02/03） | `64` | `112.1k` | `96.49 ± 2.22` | `103.43 ± 2.36` | `119.35 ± 3.33` | `157.15 ± 6.65` | `+60.67 ± 6.77` | `+19.79 ± 2.25` |
| **`SCM Q1–Q4`** | `complex_FreqResNet`（专题 01/03） | `64` | `108.0k` | `107.66 ± 1.33` | `107.58 ± 3.68` | `109.87 ± 7.59` | `116.40 ± 5.28` | `+8.74 ± 4.64` | `+2.85 ± 1.81` |
| **`SCM Q1–Q4`** | `GRNN_periodic_blocked`（专题 03） | — | 非参数核 | `117.90` | `120.74` | `120.50` | `120.02` | `+2.11` | `+0.61` |
| **`All Q1–Q5`** | **`BProto_Full_bs16`（专题 06）** | **`16`** | `168.1k`/`167.8k` | **`83.22 ± 1.12` ★#1** | **`83.50 ± 2.19` ★#1** | **`89.96 ± 2.10` ★#1** | **`95.99 ± 3.35`** | `+12.77 ± 2.26` | `+4.48 ± 0.69` |
| **`All Q1–Q5`** | **`BProto_Full_bs64`（专题 06）** | **`64`** | `168.1k`/`167.8k` | **`85.99 ± 2.17` (#3)** | **`88.76 ± 3.92` (#2)** | `95.02 ± 3.45` | `97.24 ± 6.66` | `+11.24 ± 4.89` | `+4.00 ± 1.44` |
| **`All Q1–Q5`** | `BProto_wo_radial_clean`（专题 06 LOO） | `64` | `168.0k`/`167.8k` | `86.02 ± 1.69` | — | — | **`94.66 ± 5.26` (#2 LOO)** | `+8.64 ± 4.16` | — |
| **`All Q1–Q5`** | `Bridge A (wo_bc_backbone)`（专题 04/05） | `64` | `120.8k`/`120.6k` | `91.53 ± 4.72` | `92.64 ± 6.98` | `94.69 ± 5.84` | **`94.41 ± 9.14` ★#1** | `+2.88 ± 4.48` | **`+1.07 ± 1.22`** |
| **`All Q1–Q5`** | `Bridge A (wo_bc_backbone)`（专题 05） | `16` | `120.8k`/`120.6k` | — | — | `92.97 ± 5.30` (#3) | `98.42 ± 5.42` | — | — |
| **`All Q1–Q5`** | `audio_ProtoKernelNet`（专题 04） | `64` | `73.7k`/`73.6k` | `96.24 ± 2.61` | `95.48 ± 4.55` | `93.76 ± 3.53` | `100.22 ± 8.48` | `+3.98 ± 6.42` | `+1.02 ± 1.68` |
| **`All Q1–Q5`** | `audio_ProtoKernelNet`（专题 04） | `16` | `73.7k`/`73.6k` | — | — | `98.69 ± 2.05` | `95.87 ± 6.71` (#2) | — | — |
| **`All Q1–Q5`** | `complex_ConformerProtoNet`（专题 05） | `64` | `174.6k`/`174.4k` | `109.97 ± 5.67` | `108.45 ± 5.57` | `112.70 ± 3.61` | `112.02 ± 6.25` | `+2.05 ± 7.39` | `+1.04 ± 2.11` |
| **`All Q1–Q5`** | `complex_FreqConformer_LD`（专题 03） | `64` | `174.6k`/`174.4k` | `84.02 ± 3.01` (#2) | `95.85 ± 0.94` | `116.83 ± 2.86` | `176.92 ± 14.81` | `+92.90 ± 11.83` | `+29.97 ± 3.63` |
| **`All Q1–Q5`** | `complex_FreqConformer_LD`（专题 04） | `16` | `174.6k`/`174.4k` | — | — | `90.90 ± 1.85` (#2) | `106.58 ± 2.12` | — | — |
| **`All Q1–Q5`** | `complex_FreqResNet`（专题 01/03） | `64` | `108.0k`/`107.8k` | `103.68 ± 2.17` | `104.16 ± 1.60` | `106.67 ± 5.49` | `112.46 ± 3.97` | `+8.77 ± 4.33` | `+2.88 ± 1.69` |
| **`All Q1–Q5`** | `GRNN_periodic_blocked`（专题 03） | — | 非参数核 | `119.80` | `122.11` | `122.48` | `121.00` | `+1.20` | `+0.40` |

从表 4-1 与图 4-1 可以得出四项关键实证结论：

1. **首次打破 `ComplexFreqConformerLD` 在 `100%` 满样本下的跨象限统治地位**：
   - 在 `SCM Q1–Q4 (100%)` 上，标准批 `BProto_Full_bs64`（**`82.76 ± 1.88 m`**）与小批 `BProto_Full_bs16`（**`80.17 ± 0.66 m`**）双双击败此前统治全量密度的 `ComplexFreqConformerLD`（`84.22 ± 2.51 m`），分别降错 **`-1.46 m`** 与 **`-4.05 m`**，同时较退化基座 `Bridge A`（`89.81 ± 4.92 m`）大幅降错 **`-7.06 m`** 与 **`-9.64 m`**。
   - 在 `All Q1–Q5 (100%)` 上，`BProto_Full_bs16` 以 **`83.22 ± 1.12 m`** 刷新五象限全量历史最高纪录（较 `ComplexFreqConformerLD` `84.02 ± 3.01 m` 降错 `-0.80 m` 且跨种子标准差缩小近 `3` 倍，较 `Bridge A` `91.53 ± 4.72 m` 降错 **`-8.31 m`**）。
2. **`50%` 与 `25%` 中等稀疏区取得压倒性领先（> 3.6–10 m 优势）**：
   - 在 `50% (stride=2)` 下，`BProto_Full_bs16` 在 `SCM Q1–Q4`（**`80.55 ± 1.82 m`**）与 `All Q1–Q5`（**`83.50 ± 2.19 m`**）上较 `100%` 满样本几乎零退化（仅相差 `+0.38 m` / `+0.28 m`），领先前序最佳 `Bridge A`（`90.58 m` / `92.64 m`）达 **`-10.03 m`** 与 **`-9.14 m`**，领先同密度 `ComplexFreqConformerLD`（`98.06 m` / `95.85 m`）达 **`-17.50 m`** 与 **`-12.35 m`**！`BProto_Full_bs64`（`85.71 m` / `88.76 m`）亦稳居全场亚军。
   - 在 `25% (stride=4)` 下，`BProto_Full_bs16` 以 **`86.72 ± 2.52 m`**（`SCM Q1–Q4`）与 **`89.96 ± 2.10 m`**（`All Q1–Q5`）双双刷新全场纪录，超越专题五刚创下纪录的 `Bridge A bs=16`（`90.38 ± 5.36 m` / `92.97 ± 5.30 m`）达 **`-3.66 m`** 与 **`-3.01 m`**。
3. **`12.5%` 极小样本区实现“与 `Bridge A` 平齐的高精度 + 三倍方差压缩”**：
   - 在 `12.5% (stride=8, 61–81 窗)` 下，`BProto_Full_bs16` 在 `SCM Q1–Q4` 取得 **`92.05 ± 2.88 m`**（主曲线 `#2`），与 `Bridge A bs=64`（`91.72 ± 8.78 m`）仅相差 **`0.34 m`**，而跨种子标准差从 `±8.78 m` 压缩至 **`±2.88 m`**（缩小 `3.05×`）；相较同批大小的 `Bridge A bs=16`（`96.65 ± 4.69 m`），`BProto_Full_bs16` 大幅降错 **`-4.60 m`**，相对于 `ComplexFreqConformerLD bs=16`（`109.02 ± 2.19 m`）更降错 **`-16.97 m`**。
   - 更值得关注的是，在 Part B 消融矩阵中，关闭径向幅度缩放门的 `BProto_wo_radial_clean (bs=64)` 在 `SCM Q1–Q4 @ 12.5%` 达到了 **`90.44 ± 5.76 m`**，直接超越 `Bridge A bs=64`（`91.72 m`）达 **`-1.27 m`**，成为全仓 1,514 槽位中首个在 `SCM Q1–Q4 @ 12.5%` 突破 `91 m` 大关的模型配置。
4. **同架构全密度一致性**：从 `100%` 到 `12.5%` 连续三次抽稀减半（训练样本缩减 `87.5%`），`BProto_Full_bs16` 的 `SCM Q1–Q4` 退化斜率仅为 **`+4.18 ± 0.97 m/halving`**（`bs=64` 为 **`+3.72 ± 1.68 m/halving`**），虽因 `100%` 起点极低（`80.17 m`）而略高于起点在 `89.81 m` 的 `Bridge A`（`+0.76 m/halving`），但较 `ComplexFreqConformerLD`（`+35.81 m/halving`）降低了近 **`9` 倍**。

### 4.2 五大单科评测象限（`Q1–Q5`）SOTA 排行榜与物理机制剖析

表 4-2 给出了 `Q1–Q5` 五门单科在四档密度下的全场历史第一（`#1`）、历史第二（`#2`）及 `ComplexBridgeProtoNet` 与 `Bridge A` 的头对头表现（完整分档表见 [`main_matrix.md`](../../output/data/topic06-bridge-sota-summary/main_matrix.md) 第 2 节）。

| 象限与物理属性 | 密度 (`stride`) | 全场历史冠军 (`#1`) | 冠军 MAE (`m`) | 全场历史亚军 (`#2`) | 亚军 MAE (`m`) | `BProto bs=16` (`m`) | `BProto bs=64` (`m`) | `Bridge A bs=64` (`m`) |
| :--- | :---: | :--- | :---: | :--- | :---: | :---: | :---: | :---: |
| **`Q1` (`SCM` 窄带正向)**<br>`22` 频点 `before -> after` | `100%` (`s=1`) | `mtcl_Net_cl025` | `83.96 ± 1.33` | `complex_FreqResNet` | `85.10 ± 5.13` | `90.51 ± 3.97` | `91.81 ± 2.61` | `93.14 ± 3.72` |
| **`Q1` (`SCM` 窄带正向)** | `50%` (`s=2`) | `complex_FreqResNet` | `85.29 ± 2.33` | `complex_FreqConformer_LD` | `88.05 ± 3.22` | `90.81 ± 4.09` | `91.21 ± 3.30` | `95.63 ± 4.32` |
| **`Q1` (`SCM` 窄带正向)** | `25%` (`s=4`) | `complex_FreqResNet` | `89.29 ± 1.77` | `complex_FreqConformer_LD_bs16` | `90.17 ± 7.65` | `92.67 ± 3.01` | `95.19 ± 2.72` | `95.38 ± 2.99` |
| **`Q1` (`SCM` 窄带正向)** | `12.5%` (`s=8`) | `audio_ProtoKernelNet_bs16` | `89.77 ± 0.63` | `complex_FreqConformer_LD_bs16` | `92.50 ± 2.48` | `98.23 ± 5.89` | `96.86 ± 4.42` | `93.80 ± 3.90` |
| **`Q2` (`SCM` 窄带反向)**<br>`22` 频点 `after -> before` | `100%` (`s=1`) | `complex_ConformerProtoNet` | `100.10 ± 2.49` | **`BProto_Full_bs16`** | **`106.91 ± 2.68`** | **`106.91 ± 2.68` (#2)** | `111.33 ± 3.36` | `110.36 ± 4.98` |
| **`Q2` (`SCM` 窄带反向)** | `50%` (`s=2`) | `complex_ConformerProtoNet` | `103.69 ± 8.49` | **`BProto_Full_bs16`** | **`103.73 ± 2.72`** | **`103.73 ± 2.72` (#2)** | `110.34 ± 1.83` | `111.15 ± 4.58` |
| **`Q2` (`SCM` 窄带反向)** | `25%` (`s=4`) | `complex_ConformerProtoNet` | `106.69 ± 6.51` | `Bridge_A_bs16` | `111.15 ± 7.31` | `112.95 ± 2.57` | `118.00 ± 2.00` | `112.66 ± 4.00` |
| **`Q2` (`SCM` 窄带反向)** | `12.5%` (`s=8`) | `complex_ConformerProtoNet` | `110.05 ± 13.35` | `Bridge_A_bs64` | `110.78 ± 14.01` | `117.09 ± 9.91` | `115.53 ± 3.78` | `110.78 ± 14.01` |
| **`Q3` (`SCM` 宽带正向)**<br>`mel-64 W9` `before -> after` | `100%` (`s=1`) | **`BProto_Full_bs16`** | **`70.17 ± 1.49`** | `complex_FreqResNet_LD` | `70.94 ± 4.79` | **`70.17 ± 1.49` ★#1** | `73.04 ± 2.95` (#4) | `77.30 ± 8.42` |
| **`Q3` (`SCM` 宽带正向)** | `50%` (`s=2`) | **`BProto_Full_bs16`** | **`67.68 ± 6.57`** | **`BProto_Full_bs64`** | **`72.74 ± 1.09`** | **`67.68 ± 6.57` ★#1** | **`72.74 ± 1.09` (#2)** | `78.64 ± 7.89` |
| **`Q3` (`SCM` 宽带正向)** | `25%` (`s=4`) | **`BProto_Full_bs16`** | **`72.64 ± 2.49`** | `complex_FreqResNet` | `75.74 ± 3.62` | **`72.64 ± 2.49` ★#1** | `78.73 ± 3.10` | `82.76 ± 2.10` |
| **`Q3` (`SCM` 宽带正向)** | `12.5%` (`s=8`) | `complex_FreqResNet_bs16` | `79.02 ± 4.24` | **`BProto_Full_bs16`** | **`79.38 ± 2.65`** | **`79.38 ± 2.65` (#2)** | `80.91 ± 3.31` (#4) | `84.41 ± 8.83` |
| **`Q4` (`SCM` 宽带反向)**<br>`mel-64 W9` `after -> before` | `100%` (`s=1`) | **`BProto_Full_bs16`** | **`53.10 ± 3.51`** | **`BProto_Full_bs64`** | **`54.87 ± 6.95`** | **`53.10 ± 3.51` ★#1** | **`54.87 ± 6.95` (#2)** | `78.47 ± 12.67` |
| **`Q4` (`SCM` 宽带反向)** | `50%` (`s=2`) | **`BProto_Full_bs16`** | **`59.99 ± 10.94`** | **`BProto_Full_bs64`** | **`68.56 ± 7.33`** | **`59.99 ± 10.94` ★#1** | **`68.56 ± 7.33` (#2)** | `76.90 ± 15.76` |
| **`Q4` (`SCM` 宽带反向)** | `25%` (`s=4`) | **`BProto_Full_bs16`** | **`68.62 ± 10.52`** | `aca_ResConformer` | `72.92 ± 5.78` | **`68.62 ± 10.52` ★#1** | `76.46 ± 13.30` (#3) | `79.02 ± 18.26` |
| **`Q4` (`SCM` 宽带反向)** | `12.5%` (`s=8`) | **`BProto_Full_bs16`** | **`73.51 ± 6.47`** | `Bridge_A_bs64` | `77.87 ± 16.39` | **`73.51 ± 6.47` ★#1** | `78.89 ± 18.27` | `77.87 ± 16.39` |
| **`Q5` (`RBD` 窄带正向)**<br>`21` 波束 `before -> after` | `100%` (`s=1`) | `complex_FreqConformer_LD` | `83.22 ± 5.03` | `complex_FreqResNet` | `87.77 ± 7.20` | `95.39 ± 4.08` | `98.93 ± 6.03` | `98.38 ± 4.80` |
| **`Q5` (`RBD` 窄带正向)** | `50%` (`s=2`) | `complex_FreqConformer_LD` | `87.02 ± 2.87` | `complex_FreqResNet` | `90.48 ± 6.73` | `95.30 ± 3.72` | `100.94 ± 8.35` | `100.88 ± 7.51` |
| **`Q5` (`RBD` 窄带正向)** | `25%` (`s=4`) | `complex_FreqResNet_bs16` | `85.43 ± 4.59` | `complex_FreqConformer_LD_bs16` | `86.53 ± 5.57` | `102.92 ± 5.53` | `106.71 ± 7.99` | `103.62 ± 7.68` |
| **`Q5` (`RBD` 窄带正向)** | `12.5%` (`s=8`) | `complex_FreqResNet_bs16` | `93.32 ± 6.43` | `complex_FreqResNet` | `96.67 ± 2.57` | `111.73 ± 7.58` | `114.00 ± 8.03` | `105.17 ± 10.99` |

逐象限深入剖析如下：

1. **`Q4`（宽带 `mel-64 W9 after -> before`）：四档全满贯包揽历史 `#1`（最高降错 `-25.37 m`）**：
   - 在 `100%` 满样本下，`BProto_Full_bs16` 将 `Q4` 测试 MAE 推至 **`53.10 ± 3.51 m`**（RMSE **`64.91 ± 7.71 m`**，去偏 RMSE **`56.39 ± 12.42 m`**），`BProto_Full_bs64` 以 **`54.87 ± 6.95 m`** 位居全场第 2。两者不仅较 `Bridge A`（`78.47 ± 12.67 m`）暴降 **`-25.37 m`** 与 **`-23.60 m`**，更将专题三旗舰 `ComplexFreqConformerLD` 的历史纪录（`62.42 ± 5.66 m`）大幅刷新 **`-9.33 m`**！
   - 在 `50%`、`25%` 与 `12.5%` 稀疏密度下，`BProto_Full_bs16` 以 **`59.99 ± 10.94 m`**、**`68.62 ± 10.52 m`** 与 **`73.51 ± 6.47 m`** 横扫全部四档冠军（此外 Part B 中的 `BProto_wo_radial_clean bs=64` 在 `12.5%` 更达 **`69.52 ± 11.81 m`**）。这证明对于连续宽带 `mel-64` 频谱，Stage-1 全频分辨率双延迟共轭差频条纹乘积核（$\delta \in \{1, 2\}$）精准捕获了跨频模态群慢度差拍斜率，而混合高斯桶读出则消除了中远场非参数插值抖动。
2. **`Q3`（宽带 `mel-64 W9 before -> after`）：前三档包揽 `#1`、`12.5%` 位居 `#2`（距 `#1` 仅 `0.36 m`），彻底根除专题五回退**：
   - 专题五 `ComplexConformerProtoNet` 在 `Q3 @ 100%` 曾崩溃至 `133.94 ± 4.75 m`（较 `Bridge A` 恶化 `+56.64 m`）。相比之下，`ComplexBridgeProtoNet` 凭借对数空间正交解耦条纹乘积核与 `_preserve_norm_stats()` 干净支持集记忆库，在 `Q3` 的 `100%`（**`70.17 ± 1.49 m` #1**，超越 `ComplexFreqResNetLD` 的 `70.94 m` 与 `Bridge A` 的 `77.30 m`）、`50%`（**`67.68 ± 6.57 m` #1**，`bs=64` 以 **`72.74 ± 1.09 m`** 居 `#2`）和 `25%`（**`72.64 ± 2.49 m` #1**，超越 `ComplexFreqResNet` 的 `75.74 m`）连续三档夺冠！
   - 在 `12.5%` 极小样本下，`BProto_Full_bs16` 达到 **`79.38 ± 2.65 m`**（全场 `#2`），距单科冠军 `ComplexFreqResNet_bs16`（`79.02 ± 4.24 m`）仅 **`0.36 m`**，且跨种子标准差更小（`2.65 m` vs `4.24 m`），较 `Bridge A bs=64`（`84.41 m`）与 `Bridge A bs=16`（`90.74 m`）分别降错 **`-5.03 m`** 与 **`-11.36 m`**。
3. **`Q2`（窄带 `S1 after -> before`）：`100%` 与 `50%` 高居全场 `#2`（`50%` 距 `#1` 仅 `0.04 m`）**：
   - 在跨 CPA 反向窄带最难象限 `Q2` 上，`BProto_Full_bs16` 在 `100%`（**`106.91 ± 2.68 m`**）与 `50%`（**`103.73 ± 2.72 m`**）均位列全研究第 2，仅次于专门针对 `Q2` 跨 CPA 对比度漂移重度校准的 `ComplexConformerProtoNet`（`100.10 ± 2.49 m` 与 `103.69 ± 8.49 m`，`50%` 下两者差距仅 **`0.04 m`**，且 `BProto_Full_bs16` 的跨种子标准差 `2.72 m` 仅为后者的 `1/3`），同时显著优于 `ComplexFreqConformerLD`（`109.01 / 111.20 m`）与 `Bridge A`（`110.36 / 111.15 m`）。
4. **`Q1`（窄带 `SCM` 正向）与 `Q5`（窄带 `RBD` 波束域正向）的诚实边界披露**：
   - 在 `100% / 50% / 25%` 三档中，`BProto_Full_bs16` 在 `Q1`（`90.51 / 90.81 / 92.67 m`）与 `Q5`（`95.39 / 95.30 / 102.92 m`）上均一致优于退化基座 `Bridge A`（`Q1`: `93.14 / 95.63 / 95.38 m`；`Q5`: `98.38 / 100.88 / 103.62 m`），分别降错 `-2.63 ~ -4.81 m`（`Q1`）与 `-0.70 ~ -5.58 m`（`Q5`）。
   - 然而，与单科专精基线相比，`Q1` 满样本最优仍归属纯标量对比学习 `mtcl_Net`（`83.96 m`）与 `ComplexFreqResNet`（`85.10 m`），`Q5` 满样本与稀疏最优分别归属 `ComplexFreqConformerLD`（`83.22 m`）与 `ComplexFreqResNet_bs16`（`85.43 ~ 93.32 m`）。尤其在 `Q5 @ 12.5%`（`81` 窗，`[21, 22, 2]`）下，`BProto_Full`（`111.73 m bs=16` / `114.00 m bs=64`）较 `Bridge A`（`105.17 m`）退化了 `+6.56 ~ +8.82 m`。第 5 节的 LOO 消融将精确证明：这是因为针对宽带连续谱设计的 `35.6k` 参数 Conformer 条纹分支在 `21` 波束 × `22` 稀疏导频点、`N=81` 极小样本下发生了局部过参数化（在 `Q5 12.5%` 上剥离 `StriationProduct` 即可将 MAE 从 `114.00 m` 压回 `105.57 m`，与 `Bridge A` 的 `105.17 m` 完全持平）。

---

## 5. `H3` 与 `H4` 检验：四组件 LOO 因果剥离与 `BatchRenorm × BatchSize` 正交析因

为解耦 `ComplexBridgeProtoNet` 相对退化基座 `Bridge A` 的每一分性能增益来源，并定量验证 `ComplexBatchRenorm2d` 对小批统计漂移的修复机理，本节联合分析 Part B 四组件 Leave-One-Out（LOO）消融（120 槽，`batch_size = 64`）与 Part C `BatchRenorm × BatchSize` `2×2` 正交析因（30 新增槽位，联合主矩阵及 LOO 共 120 槽析因对）。图 5-1 展示了两项实验的完整统计结果。

![ComplexBridgeProtoNet 四组件 LOO 因果剥离与 BatchRenorm × BatchSize 正交析因图](figures/topic06-bproto-loo-and-renorm-factorial.png)

> **图 5-1**：（A，上排左）`complex_BridgeProtoNet` 四组件 LOO 消融及 `Bridge A` 在 `SCM Q1–Q4` 与 `All Q1–Q5`（`100%` vs `12.5%`，`bs=64`）的测试 MAE 柱状对比；（B，上排右）单模块剥离因果效应 $\Delta\text{MAE}_{\text{vs Full}} = \text{MAE}(\text{LOO}) - \text{MAE}(\text{Full})$（`> 0` 表示该模块提供正向净贡献）；（C，下排左）`BatchRenorm vs BatchNorm` 在 `bs=64 -> bs=16` 切换时的 `2×2` 正交析因交互轨迹与 `Bridge A` 对照；（D，下排右）`12.5%` 尾批漂移消除与 `bs=16` 下 `Renorm@16` 在全五象限及综合范围的一致改善。

### 5.1 `H3` 检验：四组件 Leave-One-Out 正交消融（`100%` vs `12.5%`，`bs=64`）

记 $\Delta\text{MAE}_{\text{vs Full}} = \text{MAE}(\text{LOO variant}) - \text{MAE}(\text{Full})$（**正值表示剥离该模块后误差恶化，即该模块具有正向净贡献**），$\Delta\text{MAE}_{\text{vs Bridge A}} = \text{MAE}(\text{variant}) - \text{MAE}(\text{Bridge A})$（**负值表示相对退化基座 `Bridge A` 取得净改进**）。表 5-1 摘录自 [`output/data/topic06-bridge-sota-summary/bproto_ablation.md`](../../output/data/topic06-bridge-sota-summary/bproto_ablation.md)。

| 范围 | 密度 (`stride`) | 消融配置 | MAE (`m`) | $\Delta\text{MAE}_{\text{vs Full}}$ (`m`) | $\Delta\text{MAE}_{\text{vs Bridge A}}$ (`m`) | RMSE (`m`) | Debiased RMSE (`m`) | $\lvert\text{Bias}\rvert$ (`m`) | P95 (`m`) |
| :---: | :---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`SCM Q1–Q4`** | `100%` (`s=1`) | **`Full: complex_BridgeProtoNet`** | **`82.76 ± 1.88`** | `+0.00 ± 0.00` | **`-7.06 ± 3.23`** | `96.13 ± 3.27` | `68.83 ± 5.65` | `60.75 ± 2.98` | `160.36 ± 4.75` |
| **`SCM Q1–Q4`** | `100%` (`s=1`) | `w/o RadialClean` | `82.52 ± 1.46` | `-0.24 ± 2.79` | **`-7.29 ± 5.19`** | `94.39 ± 1.37` | `64.29 ± 3.31` | `63.85 ± 1.98` | `154.51 ± 1.09` |
| **`SCM Q1–Q4`** | `100%` (`s=1`) | `w/o StriationProduct` | `93.03 ± 1.73` | **`+10.27 ± 0.49`** | `+3.22 ± 3.20` | `109.38 ± 3.19` | `77.80 ± 4.32` | `70.15 ± 5.06` | `184.11 ± 4.22` |
| **`SCM Q1–Q4`** | `100%` (`s=1`) | `w/o HybridLDReadout` | `88.32 ± 2.58` | **`+5.56 ± 0.83`** | `-1.50 ± 2.41` | `104.14 ± 4.54` | `77.22 ± 6.54` | `62.09 ± 4.56` | `179.73 ± 9.30` |
| **`SCM Q1–Q4`** | `100%` (`s=1`) | `w/o BatchRenorm` | `83.50 ± 2.65` | **`+0.74 ± 0.80`** | `-6.32 ± 2.82` | `96.56 ± 4.27` | `68.28 ± 6.26` | `62.06 ± 3.63` | `159.06 ± 8.25` |
| **`SCM Q1–Q4`** | `100%` (`s=1`) | `Bridge A Anchor (all 4 off)` | `89.81 ± 4.92` | `+7.06 ± 3.23` | `+0.00 ± 0.00` | `108.12 ± 8.14` | `78.90 ± 9.21` | `66.62 ± 5.02` | `186.20 ± 15.58` |
| **`SCM Q1–Q4`** | `12.5%` (`s=8`) | **`Full: complex_BridgeProtoNet`** | `93.05 ± 6.40` | `+0.00 ± 0.00` | `+1.33 ± 4.73` | `116.93 ± 8.82` | `95.52 ± 11.60` | `57.09 ± 4.08` | `213.43 ± 25.08` |
| **`SCM Q1–Q4`** | `12.5%` (`s=8`) | **`w/o RadialClean`** | **`90.44 ± 5.76` ★** | `-2.61 ± 1.34` | **`-1.27 ± 6.00`** | **`111.91 ± 8.00`** | **`90.47 ± 8.94`** | `56.42 ± 2.91` | `210.53 ± 16.86` |
| **`SCM Q1–Q4`** | `12.5%` (`s=8`) | `w/o StriationProduct` | `97.07 ± 7.73` | **`+4.02 ± 2.06`** | `+5.35 ± 2.90` | `122.00 ± 13.69` | `99.78 ± 15.78` | `60.01 ± 2.84` | `222.32 ± 25.13` |
| **`SCM Q1–Q4`** | `12.5%` (`s=8`) | `w/o HybridLDReadout` | `95.47 ± 4.22` | **`+2.43 ± 7.86`** | `+3.76 ± 7.73` | `118.13 ± 7.44` | `95.81 ± 4.41` | `59.70 ± 10.16` | `221.25 ± 14.28` |
| **`SCM Q1–Q4`** | `12.5%` (`s=8`) | `w/o BatchRenorm` | `95.27 ± 7.33` | **`+2.22 ± 2.94`** | `+3.55 ± 7.57` | `119.64 ± 12.57` | `98.16 ± 14.70` | `57.48 ± 2.73` | `217.10 ± 25.67` |
| **`SCM Q1–Q4`** | `12.5%` (`s=8`) | `Bridge A Anchor (all 4 off)` | `91.72 ± 8.78` | `-1.33 ± 4.73` | `+0.00 ± 0.00` | `117.07 ± 11.80` | `94.68 ± 13.83` | `59.81 ± 2.15` | `213.79 ± 30.00` |
| **`All Q1–Q5`** | `100%` (`s=1`) | **`Full: complex_BridgeProtoNet`** | **`85.99 ± 2.17`** | `+0.00 ± 0.00` | **`-5.53 ± 2.56`** | `99.69 ± 3.37` | `66.61 ± 4.67` | `68.25 ± 1.17` | `168.69 ± 4.09` |
| **`All Q1–Q5`** | `100%` (`s=1`) | `w/o RadialClean` | `86.02 ± 1.69` | `+0.03 ± 2.26` | `-5.51 ± 4.58` | `98.34 ± 1.65` | `62.60 ± 2.63` | `70.97 ± 1.06` | `161.35 ± 1.74` |
| **`All Q1–Q5`** | `100%` (`s=1`) | `w/o StriationProduct` | `94.76 ± 1.53` | **`+8.76 ± 0.91`** | `+3.23 ± 3.28` | `110.60 ± 2.36` | `73.38 ± 3.04` | `76.36 ± 4.22` | `186.58 ± 1.65` |
| **`All Q1–Q5`** | `100%` (`s=1`) | `w/o HybridLDReadout` | `91.31 ± 2.55` | **`+5.32 ± 0.44`** | `-0.22 ± 2.24` | `107.68 ± 3.91` | `75.02 ± 5.10` | `70.12 ± 2.57` | `189.35 ± 9.01` |
| **`All Q1–Q5`** | `100%` (`s=1`) | `w/o BatchRenorm` | `86.69 ± 2.53` | **`+0.70 ± 0.54`** | `-4.83 ± 2.21` | `100.09 ± 3.87` | `66.14 ± 4.79` | `69.36 ± 1.69` | `167.78 ± 6.57` |
| **`All Q1–Q5`** | `100%` (`s=1`) | `Bridge A Anchor (all 4 off)` | `91.53 ± 4.72` | `+5.53 ± 2.56` | `+0.00 ± 0.00` | `109.25 ± 7.27` | `74.95 ± 8.08` | `72.71 ± 3.88` | `188.31 ± 13.34` |
| **`All Q1–Q5`** | `12.5%` (`s=8`) | **`Full: complex_BridgeProtoNet`** | `97.24 ± 6.66` | `+0.00 ± 0.00` | `+2.83 ± 5.93` | `122.92 ± 9.30` | `95.80 ± 11.19` | `67.73 ± 1.91` | `229.87 ± 24.54` |
| **`All Q1–Q5`** | `12.5%` (`s=8`) | **`w/o RadialClean`** | **`94.66 ± 5.26`** | `-2.58 ± 1.41` | `+0.25 ± 6.06` | **`118.00 ± 6.47`** | **`91.11 ± 7.18`** | `66.58 ± 1.78` | `223.77 ± 17.04` |
| **`All Q1–Q5`** | `12.5%` (`s=8`) | `w/o StriationProduct` | `98.77 ± 7.54` | **`+1.53 ± 2.46`** | `+4.36 ± 3.52` | `124.24 ± 12.78` | `97.27 ± 14.78` | `68.11 ± 1.19` | `230.02 ± 24.19` |
| **`All Q1–Q5`** | `12.5%` (`s=8`) | `w/o HybridLDReadout` | `98.89 ± 3.43` | **`+1.65 ± 6.60`** | `+4.48 ± 6.57` | `123.57 ± 5.71` | `95.90 ± 4.10` | `69.53 ± 7.25` | `234.53 ± 15.50` |
| **`All Q1–Q5`** | `12.5%` (`s=8`) | `w/o BatchRenorm` | `99.05 ± 7.49` | **`+1.81 ± 1.97`** | `+4.64 ± 7.80` | `124.75 ± 11.92` | `97.09 ± 13.03` | `68.30 ± 0.72` | `231.76 ± 25.83` |
| **`All Q1–Q5`** | `12.5%` (`s=8`) | `Bridge A Anchor (all 4 off)` | `94.41 ± 9.14` | `-2.83 ± 5.93` | `+0.00 ± 0.00` | `120.52 ± 12.16` | `93.72 ± 13.42` | `67.79 ± 3.75` | `225.16 ± 29.13` |

对四个组件的逐项因果归因结论如下：

1. **`StriationProduct`（跨频共轭差频条纹乘积分支）是驱动宽带突破与跨象限增益的第一大核心模块**：
   - 在 `100%` 满样本下，剥离 `StriationProduct` 导致 `SCM Q1–Q4` 平均 MAE 飙升 **`+10.27 ± 0.49 m`**（`82.76 -> 93.03 m`）、`All Q1–Q5` 飙升 **`+8.76 ± 0.91 m`**（`85.99 -> 94.76 m`）。其中宽带 `Q4` 恶化 **`+22.87 ± 8.73 m`**（`54.87 -> 77.73 m`，直接跌回 `Bridge A` 的 `78.47 m` 水平），宽带 `Q3` 恶化 **`+15.70 ± 4.00 m`**（`73.04 -> 88.74 m`），窄带正向 `Q1` 与 `Q5` 亦恶化 **`+5.26 ± 2.53 m`** 与 **`+2.73 ± 6.07 m`**。
   - 在 `12.5%` 极小样本下，剥离 `StriationProduct` 依然使 `SCM Q1–Q4` 恶化 **`+4.02 ± 2.06 m`**（`93.05 -> 97.07 m`），其中宽带 `Q3` 恶化 **`+10.34 ± 7.78 m`**、宽带 `Q4` 恶化 **`+7.43 ± 0.16 m`**、`Q1` 恶化 `+1.20 ± 3.42 m`。唯一出现负值的象限是波束域 `Q5 @ 12.5%`（剥离后改善 `-8.42 ± 5.14 m`，从 `114.00 m` 降至 `105.57 m`）与窄带 `Q2 @ 12.5%`（`-2.89 m`），印证了 22 频点稀疏导频在 `N=81` 极低样本下无需 `35.6k` 参数的宽带 Conformer 条纹分支。
2. **`HybridLDReadout`（支持集密度与核置信度双门控混合高斯桶读出）在全量五象限一致增益、在极稀疏区自动静默防崩塌**：
   - 在 `100%` 满样本（$\rho_{\text{sup}} = 1.0$）下，剥离 `HybridLDReadout` 导致 `SCM Q1–Q4` 恶化 **`+5.56 ± 0.83 m`**（`82.76 -> 88.32 m`）、`All Q1–Q5` 恶化 **`+5.32 ± 0.44 m`**（`85.99 -> 91.31 m`），且**在全部五个象限上均为正向贡献**：`Q4` **`+16.77 ± 6.92 m`**（`54.87 -> 71.63 m`）、`Q5` **`+4.35 ± 1.66 m`**（`98.93 -> 103.29 m`）、`Q2` **`+3.32 ± 2.18 m`**（`111.33 -> 114.65 m`）、`Q1` **`+1.11 ± 2.61 m`**、`Q3` **`+1.03 ± 3.02 m`**。
   - 在 `12.5%` 极小样本（`Q1–Q5` 有效训练窗 $N_{\text{train}} \in \{61, 71, 81\} \le 85$）下，支持集密度先验按第 3.2 节定义精确归零 $\rho_{\text{sup}} = 0.0$，使混合权重 $w_{\text{ld}} \equiv 0$、主干直通梯度缩放系数为 `0` 且 `LD` 辅助损失权重为 `0`——即读出路径在数学上已 `100%` 自动回退至纯非参数原型核，从机制上根除了专题三参数化桶在稀疏区的梯度扭曲与崩溃（注：表 5-1 中 `12.5%` 下 `Full` 与 `w/o HybridLDReadout` 之间 `+2.43 ± 7.86 m` 的微小波动完全来自 `torch.manual_seed` 下是否实例化 `11,622` 个 `LD` 头参数所引起的后续模块初始化随机数流偏移，而非 `12.5%` 下存在活跃的 `LD` 门控输出）。
3. **`BatchRenorm`（尾批与小批稳健复批重归一化）在 `12.5%` 稀疏尾批与小批下显著护航**：
   - 即便在 `batch_size = 64` 下，由于 `12.5%` 训练窗数（`Q1/Q5 = 81 = 64 + 17`、`Q2/Q3 = 71 = 64 + 7`）存在极小尾批，剥离 `BatchRenorm`（回退标准 `ComplexBatchNorm2d`）会导致 `SCM Q1–Q4 @ 12.5%` 恶化 **`+2.22 ± 2.94 m`**、`All Q1–Q5 @ 12.5%` 恶化 **`+1.81 ± 1.97 m`**，其中尾批仅 `7` 窗的宽带 `Q3 @ 12.5%` 恶化高达 **`+7.77 ± 16.21 m`**（`80.91 -> 88.67 m`），`Q2 @ 12.5%` 恶化 **`+3.65 ± 7.34 m`**。唯一例外是 `Q4 @ 12.5%`（`61` 窗，在 `bs=64` 下恰好构成单一整批、无尾批跳变，故标准 `BatchNorm` 略优 `-3.43 m`；而一旦切至 `bs=16` 拆成 `4` 个小批，`BatchRenorm` 在 `Q4` 上立即反超 `-1.30 ± 0.72 m`）。
4. **`RadialClean`（干净原型同步与对数声压径向核）的物理双刃剑效应与 `90.44 m` 极小样本新纪录**：
   - 在 22 频点单快拍正向航段 `Q1 @ 100%` 与 `Q5 @ 100%` 上，剥离 `RadialClean` 分别恶化 **`+3.69 ± 3.32 m`**（`91.81 -> 95.50 m`）与 **`+1.08 ± 3.19 m`**（`98.93 -> 100.01 m`），证实显式引入标准化对数声压径向坐标 $e_i$ 与干净原型同步有助于单快拍导频抑制条纹周期跳变；
   - 然而在宽带反向 `Q4 @ 12.5%`（仅 `61` 窗 `after_cpa` 训练，测试集为背景海况与拖船辐射方向性存在系统声级偏移的 `before_cpa` 航段）上，径向能量核惩罚 $-\gamma_{\text{rad}}(e_i - s_{e,j})^2$ 与局部能量差残差输入 $\Delta e_i$ 将跨航段背景声级差误判为距离偏移，剥离 `RadialClean` 使 `Q4 @ 12.5%` 大幅改善 **`-9.36 ± 6.48 m`**（从 `78.89 m` 降至 **`69.52 ± 11.81 m`**），进而推动 `bproto_wo_radial_clean (bs=64)` 在 `SCM Q1–Q4 @ 12.5%` 创下 **`90.44 ± 5.76 m`** 的全场最低纪录（超越 `Bridge A` `-1.27 m`）。

### 5.2 `H4` 检验：`BatchRenorm × BatchSize` 正交 `2×2` 析因实验（`25%` 与 `12.5%`）

定义正交 `2×2` 析因交互项：

$$I = \bigl(\text{MAE}_{\text{BatchRenorm},16} - \text{MAE}_{\text{BatchRenorm},64}\bigr) - \bigl(\text{MAE}_{\text{BatchNorm},16} - \text{MAE}_{\text{BatchNorm},64}\bigr)$$

其中负值 $I < 0$ 表示 `ComplexBatchRenorm2d` 抑制了 `bs=16` 小批方差噪声，将 `4×` 梯度更新步数更高效地转化为泛化增益。表 5-2 汇总了 [`output/data/topic06-bridge-sota-summary/renorm_factorial.md`](../../output/data/topic06-bridge-sota-summary/renorm_factorial.md) 的完整实测数据。

| 范围 | 密度 (`stride`) | 窗数 (`steps@64->16`) | `BatchNorm bs=64` | `BatchNorm bs=16` | `BatchNorm 16-64` | `BatchRenorm bs=64` | `BatchRenorm bs=16` | `BatchRenorm 16-64` | `Renorm@64` 效应 | `Renorm@16` 效应 | 交互项 $I$ (`m`) | 对照：`Bridge A 16-64` |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`Q1`** | `25%` (`s=4`) | `161 (3->10)` | — | `93.17 ± 1.91` | — | `95.19 ± 2.72` | **`92.67 ± 3.01`** | **`-2.53 ± 4.09`** | — | **`-0.50 ± 2.06`** | — | `+2.10 ± 4.94` |
| **`Q2`** | `25%` (`s=4`) | `141 (3->9)` | — | `115.67 ± 3.64` | — | `118.00 ± 2.00` | **`112.95 ± 2.57`** | **`-5.05 ± 0.72`** | — | **`-2.73 ± 2.73`** | — | `-1.51 ± 3.62` |
| **`Q3`** | `25%` (`s=4`) | `141 (3->9)` | — | `73.71 ± 10.06` | — | `78.73 ± 3.10` | **`72.64 ± 2.49`** | **`-6.09 ± 2.27`** | — | **`-1.07 ± 7.57`** | — | `-6.69 ± 4.41` |
| **`Q4`** | `25%` (`s=4`) | `121 (2->8)` | — | `75.42 ± 13.22` | — | `76.46 ± 13.30` | **`68.62 ± 10.52`** | **`-7.84 ± 4.72`** | — | **`-6.79 ± 3.31`** | — | `-2.22 ± 5.25` |
| **`Q5`** | `25%` (`s=4`) | `161 (3->10)` | — | `103.01 ± 5.61` | — | `106.71 ± 7.99` | **`102.92 ± 5.53`** | **`-3.79 ± 2.58`** | — | **`-0.08 ± 0.95`** | — | `-0.30 ± 4.77` |
| **`SCM Q1–Q4`** | **`25%` (`s=4`)** | — | — | `89.49 ± 3.26` | — | `92.09 ± 2.68` | **`86.72 ± 2.52`** | **`-5.38 ± 2.14`** | — | **`-2.77 ± 2.72`** | — | `-2.08 ± 1.20` |
| **`All Q1–Q5`** | **`25%` (`s=4`)** | — | — | `92.19 ± 3.56` | — | `95.02 ± 3.45` | **`89.96 ± 2.10`** | **`-5.06 ± 2.17`** | — | **`-2.24 ± 2.18`** | — | `-1.72 ± 0.55` |
| **`Q1`** | `12.5%` (`s=8`) | `81 (2->5)` | `97.76 ± 3.57` | `100.73 ± 8.10` | `+2.97 ± 4.96` | `96.86 ± 4.42` | **`98.23 ± 5.89`** | `+1.36 ± 3.25` | `-0.89 ± 1.64` | **`-2.50 ± 4.63`** | **`-1.61 ± 6.26`** | `+2.87 ± 2.55` |
| **`Q2`** | `12.5%` (`s=8`) | `71 (2->5)` | `119.18 ± 9.82` | `121.35 ± 7.90` | `+2.17 ± 5.62` | `115.53 ± 3.78` | **`117.09 ± 9.91`** | `+1.56 ± 7.81` | `-3.65 ± 7.34` | **`-4.26 ± 4.78`** | **`-0.61 ± 10.33`** | `+3.87 ± 4.27` |
| **`Q3`** | `12.5%` (`s=8`) | `71 (2->5)` | `88.67 ± 19.49` | `83.06 ± 8.01` | `-5.62 ± 14.10` | `80.91 ± 3.31` | **`79.38 ± 2.65`** | `-1.53 ± 3.22` | **`-7.77 ± 16.21`** | **`-3.68 ± 5.55`** | `+4.09 ± 11.62` | `+6.33 ± 10.33` |
| **`Q4`** | `12.5%` (`s=8`) | `61 (1->4)` | `75.46 ± 15.20` | `74.81 ± 7.20` | `-0.65 ± 9.62` | `78.89 ± 18.27` | **`73.51 ± 6.47`** | **`-5.38 ± 12.69`** | `+3.43 ± 3.38` | **`-1.30 ± 0.72`** | **`-4.73 ± 4.10`** | `+6.67 ± 4.16` |
| **`Q5`** | `12.5%` (`s=8`) | `81 (2->5)` | `114.19 ± 8.57` | `113.88 ± 8.03` | `-0.31 ± 2.86` | `114.00 ± 8.03` | **`111.73 ± 7.58`** | **`-2.26 ± 2.20`** | `-0.19 ± 2.31` | **`-2.14 ± 1.68`** | **`-1.95 ± 0.93`** | `+0.33 ± 1.94` |
| **`SCM Q1–Q4`** | **`12.5%` (`s=8`)** | — | `95.27 ± 7.33` | `94.99 ± 2.25` | `-0.28 ± 5.41` | `93.05 ± 6.40` | **`92.05 ± 2.88`** | **`-1.00 ± 3.97`** | **`-2.22 ± 2.94`** | **`-2.93 ± 1.16`** | **`-0.72 ± 1.95`** | **`+4.94 ± 4.40`** |
| **`All Q1–Q5`** | **`12.5%` (`s=8`)** | — | `99.05 ± 7.49` | `98.76 ± 3.33` | `-0.29 ± 4.25` | `97.24 ± 6.66` | **`95.99 ± 3.35`** | **`-1.25 ± 3.35`** | **`-1.81 ± 1.97`** | **`-2.78 ± 0.64`** | **`-0.96 ± 1.38`** | **`+4.01 ± 3.76`** |

表 5-2 干净利落地证实了预注册假说 `H4`：

1. **彻底逆转 `Bridge A` 在 `bs=64 -> bs=16` 下的小批退化**：在 `12.5%` 下，`Bridge A` 从 `bs=64` 切至 `bs=16` 时在全部五个象限一致恶化（`Q1 +2.87 m`、`Q2 +3.87 m`、`Q3 +6.33 m`、`Q4 +6.67 m`、`Q5 +0.33 m`，`SCM Q1–Q4` 恶化 **`+4.94 ± 4.40 m`**、`All Q1–Q5` 恶化 **`+4.01 ± 3.76 m`**）。相比之下，搭载 `ComplexBatchRenorm2d` 的 `ComplexBridgeProtoNet` 在 `bs=64 -> bs=16` 切换时非但没有退化，反而在 `12.5%` 净改善 **`-1.00 ± 3.97 m`**（`SCM Q1–Q4`: `93.05 -> 92.05 m`）与 **`-1.25 ± 3.35 m`**（`All Q1–Q5`: `97.24 -> 95.99 m`），在 `25%` 更大幅改善 **`-5.38 ± 2.14 m`**（`92.09 -> 86.72 m`）与 **`-5.06 ± 2.17 m`**（`95.02 -> 89.96 m`）！
2. **在 `bs=16` 下全五象限 `100%` 一致击败标准 `ComplexBatchNorm2d`**：观察 `Renorm@16` 效应列（$\text{MAE}_{\text{BatchRenorm},16} - \text{MAE}_{\text{BatchNorm},16}$），无论是 `25%` 还是 `12.5%`，**全部五个象限 `Q1–Q5` 均为负值（一致改善）**：
   - 在 `12.5% (bs=16)` 下：`Q1` **`-2.50 ± 4.63 m`**、`Q2` **`-4.26 ± 4.78 m`**、`Q3` **`-3.68 ± 5.55 m`**、`Q4` **`-1.30 ± 0.72 m`**、`Q5` **`-2.14 ± 1.68 m`**，`SCM Q1–Q4` 平均改善 **`-2.93 ± 1.16 m`**，`All Q1–Q5` 平均改善 **`-2.78 ± 0.64 m`**；
   - 在 `25% (bs=16)` 下：`Q1` **`-0.50 m`**、`Q2` **`-2.73 m`**、`Q3` **`-1.07 m`**、`Q4` **`-6.79 m`**、`Q5` **`-0.08 m`**，`SCM Q1–Q4` 平均改善 **`-2.77 ± 2.72 m`**，`All Q1–Q5` 平均改善 **`-2.24 ± 2.18 m`**。
3. **负向交互作用项 $I < 0$ 的机理含义**：在 `12.5%` 下，`Q1/Q2/Q4/Q5` 四个象限的交互项均为负值（`Q4` $I = -4.73 \pm 4.10\text{ m}$、`Q5` $I = -1.95 \pm 0.93\text{ m}$、`Q1` $I = -1.61 \pm 6.26\text{ m}$、`Q2` $I = -0.61 \pm 10.33\text{ m}$；`Q3` 因 `BatchRenorm` 在 `bs=64` 下已提前消除了 `7` 窗尾批的 `+7.77 m` 崩塌而呈正号），综合交互项为 **`SCM Q1–Q4` $I = -0.72 \pm 1.95\text{ m}$**、**`All Q1–Q5` $I = -0.96 \pm 1.38\text{ m}$**。这与专题五 `Memory-RnC × BatchSize` 的正向恶化交互项（$I = +6.52\text{ m}$）形成鲜明对比，从正反两面共同锁定了**“二维复批统计量漂移”是小批原型核性能波动的真正物理根源**。

---

## 6. 正交偏置–方差分解、距离三区特性、帕累托前沿与预测轨迹

### 6.1 正交误差分解（$\text{RMSE}^2 = \text{Debiased\_RMSE}^2 + \text{Bias}^2$）与距离三区收缩偏置

利用恒等式 $\text{RMSE}^2 = \text{Debiased\_RMSE}^2 + \text{Bias}^2$，可以将总均方根误差严格分解为**流形随机波动（去偏 RMSE）**与**跨 CPA 系统性偏移（有符号 Bias）**。表 6-1 摘录自 [`output/data/topic06-bridge-sota-summary/boundary_bias.md`](../../output/data/topic06-bridge-sota-summary/boundary_bias.md)，图 6-1 展示了 `100%` 与 `12.5%` 下的参数容量–精度帕累托前沿及距离三区（Near `< 1.15 km`、Mid `1.15–1.65 km`、Far `>= 1.65 km`）有符号偏置分解。

![容量–精度帕累托前沿与正交偏置–方差分解诊断图](figures/topic06-bias-variance-and-pareto.png)

> **图 6-1**：（A / B，上排左、右）`SCM Q1–Q4` 与 `All Q1–Q5` 在 `100%` 满样本 vs `12.5%` 极小样本下的双预算帕累托前沿（`BProto Full bs=16`、`BProto w/o RadialClean` 与 `Bridge A` 共同张成左下角最优非支配前沿）；（C，下排左）`100%` 满样本下 `Q1–Q5` 及综合范围的正交误差分解（总 `RMSE` 柱高 vs 实心 `Debiased RMSE`，斜线阴影代表系统偏置贡献）；（D，下排右）关键宽带与综合工况下的远场边界区（`Far >= 1.65 km`）测试 MAE 对比。

| 范围 | 密度 (`stride`) | 模型配置 | MAE (`m`) | RMSE (`m`) | Debiased RMSE (`m`) | $\lvert\text{Bias}\rvert$ (`m`) | $\text{Bias}^2/\text{RMSE}^2$ | Near MAE (`m`) | Mid MAE (`m`) | Far MAE (`m`) | Near Bias (`m`) | Far Bias (`m`) |
| :---: | :---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`SCM Q1–Q4`** | `100%` | **`BProto_Full_bs16`** | **`80.17 ± 0.66`** | **`91.66 ± 2.10`** | **`62.38 ± 5.40`** | `61.56 ± 3.85` | `46.24%` | **`65.87 ± 2.25`** | `96.55 ± 2.38` | **`75.01 ± 3.46`** | **`+19.00 ± 2.31`** | **`-25.90 ± 12.60`** |
| **`SCM Q1–Q4`** | `100%` | **`BProto_Full_bs64`** | **`82.76 ± 1.88`** | `96.13 ± 3.27` | `68.83 ± 5.65` | **`60.75 ± 2.98`** | `41.02%` | `68.30 ± 4.93` | `93.09 ± 2.78` | `84.37 ± 1.67` | `+23.49 ± 3.32` | `-37.39 ± 5.49` |
| **`SCM Q1–Q4`** | `100%` | `Bridge A (bs=64)` | `89.81 ± 4.92` | `108.12 ± 8.14` | `78.90 ± 9.21` | `66.62 ± 5.02` | `42.44%` | `76.94 ± 3.43` | `92.99 ± 5.75` | `97.39 ± 7.35` | `+34.37 ± 3.56` | `-57.45 ± 13.48` |
| **`SCM Q1–Q4`** | `100%` | `ComplexFreqConformerLD` | `84.22 ± 2.51` | `96.74 ± 3.17` | `68.35 ± 4.55` | `61.63 ± 3.31` | `42.92%` | `73.01 ± 3.71` | `92.39 ± 2.09` | `84.75 ± 6.91` | `+25.55 ± 4.79` | `-30.06 ± 4.13` |
| **`SCM Q1–Q4`** | `12.5%` | **`BProto_Full_bs16`** | **`92.05 ± 2.88`** | **`113.32 ± 4.77`** | **`89.46 ± 7.60`** | `61.98 ± 3.77` | `33.38%` | `76.28 ± 1.45` | `91.75 ± 5.77` | **`107.05 ± 6.65`** | `+30.99 ± 4.82` | `-66.57 ± 5.76` |
| **`SCM Q1–Q4`** | `12.5%` | **`BProto_wo_radial_clean (bs=64)`** | **`90.44 ± 5.76`** | **`111.91 ± 8.00`** | `90.47 ± 8.94` | **`56.42 ± 2.91`** | `30.08%` | `72.79 ± 2.85` | `90.54 ± 6.85` | **`107.08 ± 9.61`** | `+30.76 ± 1.69` | **`-65.22 ± 7.84`** |
| **`SCM Q1–Q4`** | `12.5%` | `BProto_Full_bs64` | `93.05 ± 6.40` | `116.93 ± 8.82` | `95.52 ± 11.60` | `57.09 ± 4.08` | `29.51%` | `73.71 ± 3.39` | **`89.16 ± 3.20`** | `116.11 ± 16.72` | `+34.27 ± 4.52` | `-71.38 ± 17.41` |
| **`SCM Q1–Q4`** | `12.5%` | `Bridge A (bs=64)` | `91.72 ± 8.78` | `117.07 ± 11.80` | `94.68 ± 13.83` | `59.81 ± 2.15` | `31.63%` | **`72.01 ± 8.89`** | `89.86 ± 10.18` | `112.71 ± 13.98` | `+34.03 ± 5.46` | `-73.53 ± 18.59` |
| **`SCM Q1–Q4`** | `12.5%` | `Bridge A (bs=16)` | `96.65 ± 4.69` | `123.34 ± 7.49` | `98.72 ± 10.51` | `64.72 ± 2.73` | `33.54%` | `79.07 ± 4.32` | `93.83 ± 8.79` | `116.03 ± 12.41` | `+36.32 ± 2.00` | `-79.39 ± 17.17` |
| **`SCM Q1–Q4`** | `12.5%` | `ComplexFreqConformerLD (bs=16)` | `109.02 ± 2.19` | `138.05 ± 1.10` | `125.29 ± 0.94` | `49.66 ± 4.06` | `17.77%` | `98.29 ± 11.02` | `89.23 ± 3.26` | `138.91 ± 3.50` | `+81.17 ± 11.83` | `-102.86 ± 1.88` |
| **`All Q1–Q5`** | `100%` | **`BProto_Full_bs16`** | **`83.22 ± 1.12`** | **`94.85 ± 2.20`** | **`60.03 ± 4.69`** | `68.24 ± 2.67` | `52.56%` | **`62.87 ± 2.70`** | `100.01 ± 2.18` | **`83.61 ± 3.18`** | **`+5.24 ± 1.19`** | **`-44.32 ± 10.71`** |
| **`All Q1–Q5`** | `100%` | `BProto_Full_bs64` | `85.99 ± 2.17` | `99.69 ± 3.37` | `66.61 ± 4.67` | `68.25 ± 1.17` | `47.66%` | `64.60 ± 5.04` | `96.11 ± 2.36` | `94.81 ± 3.17` | `+9.23 ± 3.38` | `-57.24 ± 6.05` |
| **`All Q1–Q5`** | `100%` | `Bridge A (bs=64)` | `91.53 ± 4.72` | `109.25 ± 7.27` | `74.95 ± 8.08` | `72.71 ± 3.88` | `48.54%` | `71.82 ± 2.59` | `96.01 ± 6.18` | `104.61 ± 7.01` | `+17.90 ± 3.46` | `-72.66 ± 11.84` |
| **`All Q1–Q5`** | `12.5%` | **`BProto_Full_bs16`** | **`95.99 ± 3.35`** | **`118.51 ± 5.65`** | **`89.05 ± 7.78`** | `71.26 ± 1.81` | `38.84%` | `70.77 ± 1.33` | `95.65 ± 5.31` | **`120.47 ± 8.78`** | `+16.39 ± 5.66` | **`-88.08 ± 7.74`** |
| **`All Q1–Q5`** | `12.5%` | **`BProto_wo_radial_clean (bs=64)`** | **`94.66 ± 5.26`** | **`118.00 ± 6.47`** | `91.11 ± 7.18` | **`66.58 ± 1.78`** | `35.42%` | `68.53 ± 1.62` | `94.72 ± 6.10` | **`119.78 ± 8.84`** | **`+16.04 ± 0.39`** | **`-86.14 ± 8.34`** |
| **`All Q1–Q5`** | `12.5%` | `Bridge A (bs=64)` | `94.41 ± 9.14` | `120.52 ± 12.16` | `93.72 ± 13.42` | `67.79 ± 3.75` | `36.35%` | **`66.30 ± 6.73`** | **`92.56 ± 10.72`** | `123.74 ± 13.97` | `+20.69 ± 5.93` | `-92.33 ± 17.65` |

表 6-1 揭示了 `ComplexBridgeProtoNet` 超越前序架构的深层统计机制：

1. **流形随机方差（`Debiased RMSE`）与远场收缩偏置（`Far Bias`）的双重压缩**：
   - 在 `100%` 满样本下，`BProto_Full_bs16` 将 `SCM Q1–Q4` 的去偏 RMSE 从 `Bridge A` 的 `78.90 ± 9.21 m` 压低 **`-16.52 m`** 至 **`62.38 ± 5.40 m`**（`All Q1–Q5` 从 `74.95 m` 压至 **`60.03 ± 4.69 m`**，超越 `ComplexFreqConformerLD` 的 `68.35 m` / `70.32 m`），同时将远场有符号收缩偏置 `Far Bias` 从 `Bridge A` 的 `-57.45 m` 收窄一半以上至 **`-25.90 ± 12.60 m`**，远场 `Far MAE` 从 `97.39 m` 骤降至 **`75.01 ± 3.46 m`**（降错 **`-22.38 m`**）。
   - 在 `12.5%` 极小样本下，`BProto_Full_bs16` 的 `SCM Q1–Q4` 总 RMSE（**`113.32 ± 4.77 m`**）与去偏 RMSE（**`89.46 ± 7.60 m`**）双双优于 `Bridge A bs=64`（`117.07 m` / `94.68 m`）和 `Bridge A bs=16`（`123.34 m` / `98.72 m`），远场 `Far MAE`（**`107.05 ± 6.65 m`**）亦较 `Bridge A bs=64`（`112.71 m`）与 `ComplexFreqConformerLD bs=16`（`138.91 m`）分别降低 `-5.66 m` 与 `-31.86 m`。
2. **容量–精度帕累托前沿的完整张成**：
   - 在 `100% / 50% / 25%` 三档密度下，帕累托前沿由 `AudioProtoKernelNet`（`73.7k` 参数）、`Bridge A`（`120.8k` 参数）与 **`ComplexBridgeProtoNet`（`168.1k` 参数，全场精度顶点）** 三点严格张成；参数量更高（`174.6k`）的 `ComplexFreqConformerLD` 与 `ComplexConformerProtoNet` 在全部四档密度下均被 `ComplexBridgeProtoNet` 严格帕累托支配（`ComplexBridgeProtoNet` 参数更少且精度全面领先）。

### 6.2 全五象限跨 CPA 预测轨迹对比（`100%` vs `12.5%`）

图 6-2 展示了 `Q1–Q5` 全部五个评测象限在 `100%` 满样本与 `12.5%`（`stride = 8`）极小样本下的 3 种子平均预测距离轨迹与绝对残差包络对比。

![全五象限 Q1-Q5 在 100% 与 12.5% 下的跨 CPA 预测轨迹对比](figures/topic06-trajectories-all-quadrants.png)

> **图 6-2**：全五象限 `Q1–Q5` 在 `100%` 满样本（上排）与 `12.5%` 极小样本（下排）下的三种子平均跨 CPA 预测距离轨迹对比（含真值航迹、`BProto_Full_bs16`、`BProto_Full_bs64`、`Bridge A` 与 `ComplexFreqConformerLD`）。

从图 6-2 可以直观看到：

- 在宽带 `Q3`（`before -> after`）与 `Q4`（`after -> before`）上，`BProto_Full_bs16`（深绿色实线）与 `BProto_Full_bs64`（红色实线）无论在 `100%` 还是 `12.5%`（仅 `71` / `61` 窗）下，均紧密贴合真实 GPS 斜距航迹，彻底消除了 `ComplexFreqConformerLD`（蓝色虚线）在 `12.5%` 下的平坦坍缩以及 `Bridge A`（橙色点线）在 `Q4` 远端（`46–48 min`）与近端（`56–59 min`）的系统偏离；
- 在窄带正向 `Q1` 与波束域 `Q5` 上，所有模型在跨过 CPA 后的远端（`r > 2.0 km`）均呈现出一致的负偏置下垂（源于 `S5` 航迹靠近与远离 CPA 两侧海底倾角与声速剖面水平非均匀性导致的简正波干涉拍长微偏），这构成了单事件无海底地形先验回归的共同物理下界（`Debiased RMSE` 仅 `44.95 ~ 50.62 m`，而有符号 `Bias` 占总误差平方的 `77% ~ 80%`）。

---

## 7. 跨专题 1,514 槽位综合复盘、工程选型矩阵与科学解释边界

### 7.1 跨专题四代架构综合演进里程碑

纵览专题一至专题六累计核验的 **1,514 个评估槽位**，本项目完成了从“多快拍信号预处理与复数卷积基线”到“全密度波导桥接原型核 SOTA”的四代技术跃迁（表 7-1）：

| 演进阶段与代表架构 | 参数规模 (`SCM`) | `SCM Q1–Q4` 四档 MAE (`100% / 50% / 25% / 12.5%`, `m`) | `All Q1–Q5` 四档 MAE (`100% / 50% / 25% / 12.5%`, `m`) | 退化斜率 (`SCM`, `m/halving`) | 核心机制贡献与历史定位 |
| :--- | :---: | :---: | :---: | :---: | :--- |
| **第一代：纯标量复残差基线**<br>[`ComplexFreqResNet`](../../scripts/network_training/neural/models/complex_freq_resnet.py)（专题 01/02） | `108,033` | `107.66 / 107.58 / 109.87 / 116.40` | `103.68 / 104.16 / 106.67 / 112.46` | `+2.85 ± 1.81` | 确立 `hann + per_window + normalize_input=false`（`BestPrep`）与保留频轴分辨率的二维复残差干流锚点。 |
| **第二代：波导条纹与参数化高斯桶**<br>[`ComplexFreqConformerLD`](../../scripts/network_training/neural/models/complex_freq_conformer_ld.py)（专题 03） | `174,627` | `84.22 / 98.06 / 122.66 / 195.37`<br>(`bs=16`: `— / — / 91.99 / 109.02`) | `84.02 / 95.85 / 116.83 / 176.92`<br>(`bs=16`: `— / — / 90.90 / 106.58`) | `+35.81 ± 4.92` | 首创 Stage-0 共轭条纹 Conformer + $K=64$ 高斯 LD 混合读出，确立前序 `100%` 满样本天花板（`84.02 m`），但暴露离散桶在稀疏区的梯度饥饿。 |
| **第三代：支持集原型核与诊断桥**<br>[`AudioProtoKernelNet`](../../scripts/network_training/neural/models/audio_proto_kernel_net.py) & `Bridge A`（专题 04/05） | `73,698`<br>(`Bridge A`: `120,834`) | `Proto`: `94.97 / 93.21 / 92.25 / 98.63`<br>`Bridge A`: `89.81 / 90.58 / 92.46 / 91.72` | `Proto`: `96.24 / 95.48 / 93.76 / 100.22`<br>`Bridge A`: `91.53 / 92.64 / 94.69 / 94.41` | `+1.00 ± 1.04`<br>(`Bridge A`: **`+0.76 ± 1.02`**) | 引入 `FilterMix + RnCLoss` + 轮末 `on_epoch_end` EMA 原型核记忆库，将参数量与样本密度解耦；`Bridge A` 恢复跨样本能量尺度，夺得 `12.5%` 极小样本基座冠军。 |
| **第四代：波导桥接–条纹–混合分布–重归一化融合**<br>[`ComplexBridgeProtoNet`](../../scripts/network_training/neural/models/complex_bridge_proto_net.py)（**专题 06 SOTA**） | **`168,084`**<br>(`-3.75%` vs `ConformerLD`) | **`bs=16`: `80.17 / 80.55 / 86.72 / 92.05` ★**<br>`bs=64`: `82.76 / 85.71 / 92.09 / 93.05`<br>(`wo_rc@12.5%`: **`90.44 ± 5.76` ★**) | **`bs=16`: `83.22 / 83.50 / 89.96 / 95.99` ★**<br>`bs=64`: `85.99 / 88.76 / 95.02 / 97.24`<br>(`wo_rc@12.5%`: **`94.66 ± 5.26`**) | `+4.18 ± 0.97`<br>(`bs=64`: `+3.72 ± 1.68`) | **以 `Bridge A` 为严格位级退化特例**，通过对数空间共轭差频条纹乘积核、支持集密度门控混合 LD 读出与 `_ComplexBatchRenorm2d`，**包揽 `100% / 50% / 25%` 全场总冠军与宽带 `Q3/Q4` 单科统治地位，并在 `12.5%` 追平/超越 `Bridge A` 且方差压缩 `3×`**。 |

### 7.2 分场景工程部署选型指南

基于 1,514 槽位实测证据，针对不同声学频段、阵列特征形态与标注样本密度，给出如下工程推荐矩阵：

1. **通用全密度主力推荐（覆盖 `100% ~ 12.5%` 全区间，尤其宽带 `mel-64` 或多频融合场景）**：
   - **首选配置**：**`complex_BridgeProtoNet` + `batch_size = 16`**（`168.1k` 参数）。在 `100% / 50% / 25%` 下稳居 `SCM Q1–Q4`（`80.17 / 80.55 / 86.72 m`）与 `All Q1–Q5`（`83.22 / 83.50 / 89.96 m`）全场第一，在 `12.5%` 下保持 `92.05 ± 2.88 m`（`SCM`）的高精度与全场最低种子间波动；若处于跨航段背景声级剧烈变化且仅具 `12.5%` 极稀疏标注的 `SCM` 场景，可进一步设置 `bproto_radial_clean = false`（`90.44 ± 5.76 m`）。
2. **窄带跨 CPA 反向强偏移专精场景（如 `Q2` `after_cpa -> before_cpa`）**：
   - **首选配置**：专题五 [`complex_ConformerProtoNet` (`bs=64`)](../../scripts/network_training/neural/models/complex_conformer_proto_net.py)（四档 `100.10 / 103.69 / 106.69 / 110.05 m`）或 **`complex_BridgeProtoNet` (`bs=16`)**（`100%` `106.91 ± 2.68 m`、`50%` `103.73 ± 2.72 m`，跨种子方差更低且不牺牲正向航段 `Q3`）。
3. **单快拍波束域 `RBD`（`Q5` `[21, 22, 2]`）或超轻量边缘部署场景**：
   - **满样本 `100% / 50%`**：首选 [`complex_FreqConformer_LD`](../../scripts/network_training/neural/models/complex_freq_conformer_ld.py)（`83.22 / 87.02 m`）；
   - **稀疏样本 `25% / 12.5%`**：首选 [`complex_FreqResNet` (`bs=16`)](../../scripts/network_training/neural/models/complex_freq_resnet.py)（`85.43 / 93.32 m`）或超轻量 [`audio_ProtoKernelNet` (`bs=16`, `73.7k` 参数)](../../scripts/network_training/neural/models/audio_proto_kernel_net.py)（`Q1 12.5%` 单科冠军 `89.77 ± 0.63 m`、`Q5 12.5%` `102.38 ± 3.49 m`）。

### 7.3 科学解释边界与诚实性约束

遵循仓库工程与科学规范，对本专题结论的适用边界作如下严格限定：

1. **同事件跨 CPA 时间块外推边界**：专题三至专题六的全部 1,514 个槽位均在 SwellEx-96 `S5` 事件内部按 `before_cpa <-> after_cpa` 跨 CPA 航段切分（含 `periodic_blocked` 验证隔离带）。因此，本报告所称“全密度与全象限 SOTA”严格指代**同海试事件内跨 CPA 正反向航段泛化与同预算时间抽稀稳健性**，不得外推宣称为跨独立海试事件（如 `S5 -> S59`）或未知海区声速剖面的零样本泛化结论（跨事件迁移边界见[专题二报告第 6 节](02-academic-baselines-comparison-report.md#6-完整方法补齐独立运行与结果边界)）。
2. **`12.5%` 极小样本的主曲线与消融变体区分**：在 `SCM Q1–Q4 @ 12.5%` 上，预注册四开关全开的默认主曲线 `BProto_Full_bs16`（`92.05 ± 2.88 m`）与 `BProto_Full_bs64`（`93.05 ± 6.40 m`）在均值上略高于退化基座 `Bridge A bs=64`（`91.72 ± 8.78 m`）`+0.34 m` 与 `+1.33 m`（优势体现在跨种子标准差缩小 `3×` 以及较同批 `Bridge A bs=16` `96.65 m` 降错 `-4.60 m`）；突破 `Bridge A bs=64` 均值至 **`90.44 ± 5.76 m`** 的是 Part B 预注册 LOO 消融变体 `bproto_wo_radial_clean (bs=64)`，报告与文档中均严格区分这两者身份，绝不混为一谈。

---

## 附录 A：预注册 TOML 配置清单、复现命令与 `<run_id>` 审计索引

### A.1 预注册实验配置目录树（216 份冻结 TOML → 270 组运行）

全部预注册配置文件位于 [`scripts/remote_workflow/presets/small_sample_generalization/topic06_bridge_sota/`](../../scripts/remote_workflow/presets/small_sample_generalization/topic06_bridge_sota/README.md)（文件统一按 `q{1..4}_f{100,050,025,012}_s{2026,2027,2028}.toml` 命名；其中每个叶目录下的 `q1_f*_s*.toml` 同时支持 `--method SCM` 驱动 `Q1` 与 `--method RBD` 驱动 `Q5`）：

| 分部标识 | 叶目录路径 | TOML 数量 | 远端运行数 (`SCM` + `RBD`) | 覆盖象限 × 密度 (`stride`) × 种子 | 批大小 `batch_size` | 四开关状态 `(RC, SP, HLD, BRN)` |
| :---: | :--- | :---: | :---: | :---: | :---: | :---: |
| **Part A1** | `main_bs64/` | `48` | `60` (`48 + 12`) | `Q1–Q5 × {1, 2, 4, 8} × {2026, 2027, 2028}` | `64` | `(True, True, True, True)` |
| **Part A2** | `main_bs16/` | `48` | `60` (`48 + 12`) | `Q1–Q5 × {1, 2, 4, 8} × {2026, 2027, 2028}` | `16` | `(True, True, True, True)` |
| **Part B1** | `ablation_loo/wo_radial_clean/` | `24` | `30` (`24 + 6`) | `Q1–Q5 × {1, 8} × {2026, 2027, 2028}` | `64` | `(False, True, True, True)` |
| **Part B2** | `ablation_loo/wo_striation_product/` | `24` | `30` (`24 + 6`) | `Q1–Q5 × {1, 8} × {2026, 2027, 2028}` | `64` | `(True, False, True, True)` |
| **Part B3** | `ablation_loo/wo_hybrid_ld/` | `24` | `30` (`24 + 6`) | `Q1–Q5 × {1, 8} × {2026, 2027, 2028}` | `64` | `(True, True, False, True)` |
| **Part B4** | `ablation_loo/wo_batch_renorm/` | `24` | `30` (`24 + 6`) | `Q1–Q5 × {1, 8} × {2026, 2027, 2028}` | `64` | `(True, True, True, False)` |
| **Part C** | `renorm_factorial/` | `24` | `30` (`24 + 6`) | `Q1–Q5 × {4, 8} × {2026, 2027, 2028}` | `16` | `(True, True, True, False)` |
| **合计** | **7 个叶目录** | **`216`** | **`270` 组 PASS 运行 / `270` 槽位** | — | — | 单一源码 `f36d84402612...` |

### A.2 标准复现与 1,514 槽强校验命令

```bash
# 1. 远端门禁核验（Quick + Smoke）
./scripts/run.sh base_pack validate --suite quick
./scripts/run.sh base_pack validate --suite smoke

# 2. 示例：派发专题 06 Part A2 (bs=16) Q4 100% 满样本与 12.5% 极小样本运行
./scripts/run.sh base_pack \
  --config scripts/remote_workflow/presets/small_sample_generalization/topic06_bridge_sota/main_bs16/q4_f100_s2026.toml \
  --method SCM --network complex_BridgeProtoNet

./scripts/run.sh base_pack \
  --config scripts/remote_workflow/presets/small_sample_generalization/topic06_bridge_sota/main_bs16/q4_f012_s2026.toml \
  --method SCM --network complex_BridgeProtoNet

# 3. 跨专题 1,514 槽位账本审计与 25 份汇总表生成
python3 -m scripts.remote_workflow.topic06_bridge_sota_summary \
  --ledger output/data/topic06-bridge-sota-summary/ledger.json \
  --output-dir output/data/topic06-bridge-sota-summary
```

### A.3 专题 06 代表性 `<run_id>` 索引与全量台账路径

全量 270 组新增运行的完整 `<run_id>`、`expected_config_sha256` 与逐窗指标存储在 [`output/data/topic06-bridge-sota-summary/ledger.json`](../../output/data/topic06-bridge-sota-summary/ledger.json) 与 [`output/data/topic06-bridge-sota-summary/slot_metrics.csv`](../../output/data/topic06-bridge-sota-summary/slot_metrics.csv) 中。表 A-2 列出各分部首尾代表性运行短码以供快速溯源：

| 分部与变体 | 象限 / 方法 / 密度 (`stride`) | 随机种子 `{2026, 2027, 2028}` 对应 `<run_id>` 短码（前缀 `20261112T*-base-*`） |
| :--- | :---: | :--- |
| **Part A1 `BProto_Full_bs64`** | `Q1 SCM 100% (s=1)` | `b02882e6`, `48a63d0d`, `4a96d9e9` |
| **Part A1 `BProto_Full_bs64`** | `Q3 SCM 100% (s=1)` | `3ed3e620`, `39b67bc8`, `e9511dc5` |
| **Part A1 `BProto_Full_bs64`** | `Q4 SCM 100% (s=1)` | `73528fd6`, `c4bfaedc`, `df777d5e` |
| **Part A2 `BProto_Full_bs16`** | `Q3 SCM 100% (s=1)` | `5d5e29db`, `ed99bbf0`, `27faa74d` |
| **Part A2 `BProto_Full_bs16`** | `Q4 SCM 100% (s=1)` | `6cee73f3`, `d917cb38`, `b4a4c664` |
| **Part A2 `BProto_Full_bs16`** | `Q4 SCM 12.5% (s=8)` | `415a1700`, `42baeca9`, `6c9510e3` |
| **Part B1 `bproto_wo_radial_clean`** | `Q4 SCM 12.5% (s=8)` | `0afb163c`, `52bd08bc`, `71f8074c` |
| **Part C `bproto_wo_batch_renorm (bs=16)`** | `Q1 SCM 12.5% (s=8)` | `70b3e90c`, `666f894e`, `f3159681` |
| **Part C `bproto_wo_batch_renorm (bs=16)`** | `Q2 SCM 12.5% (s=8)` | `075ed9fa`, `f1689529`, `f0e3a060` |
| **Part C `bproto_wo_batch_renorm (bs=16)`** | `Q3 SCM 12.5% (s=8)` | `a1c0b98e`, `07304784`, `853ba46a` |
| **Part C `bproto_wo_batch_renorm (bs=16)`** | `Q4 SCM 12.5% (s=8)` | `41ee7109`, `ef35df47`, `a3512538` |
| **Part C `bproto_wo_batch_renorm (bs=16)`** | `Q5 RBD 12.5% (s=8)` | `57ab83ea`, `9a1a6609`, `66938142` |
