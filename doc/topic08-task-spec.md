# 专题 08 研发任务书：JASA 论文投稿支撑、析因闭环、内部机理解析与专题 07 成果并入方案

> **文档状态**：**已定稿（待执行）** — 专题 07 数据集重构、`8` 文件 AST 闭包缓存收紧、`haiqin` `50/50` 重键及 `192` 槽位 `4×2×4×2` 全矩阵补测与复审修复已全面闭环（见[`07-full-matrix-bridge-proto-report.md`](report/07-full-matrix-bridge-proto-report.md) 与[`remote-dataset-layout.md`](guides/data_processing/remote-dataset-layout.md)），本任务书已按专题 07 最终底座与 JASA 手稿交叉审计完成定稿。
> **承接实证底座（双账本合并 `1,646` 槽位）**：
> - **专题 03–06 主矩阵与消融账本**：`1,514` 槽位（专题 03 `509` + 专题 04 `450` + 专题 05 `285` + 专题 06 `270`，见 [`output/data/topic06-bridge-sota-summary/`](../output/data/topic06-bridge-sota-summary/) 与 [`06-bridge-proto-sota-report.md`](report/06-bridge-proto-sota-report.md)）；
> - **专题 07 第一组 `4×2×4×2` 全矩阵补测账本**：新增 **`132` 槽位**（`108` 份冻结 TOML，联合专题 06 `PartA2` `60` 槽位构成 `192` 平衡槽位，见 [`output/data/topic07-full-matrix-summary/`](../output/data/topic07-full-matrix-summary/) 与 [`07-full-matrix-bridge-proto-report.md`](report/07-full-matrix-bridge-proto-report.md)）；
> - **全仓累计独立已验证槽位**：**`1,646` 槽位（`1,514 + 132`）**；`haiqin` 端已完整留存 `4,120` 个历史及专题 06/07 模型 `.pt` 检查点（`72.895 GiB`，`3,870` 条数据集软链接零断链）。
> **专题 07 终态门禁锚点**：commit `1640c53`（`Quick 20261117T043102Z-base-full-all-all-4d2f99f0` & `Smoke 20261117T043350Z-base-full-all-all-1a142f42` 均 `PASS`，`source_sha256 = b0534f33be6d99c4ea56e83015591f81f6c3c2e77daea87ec18112ab1ec8150a`，`uv_lock_sha256 = fffb003561f1d581476a8f5cf7774a1c5e35e5377b3c7fd38d083c117c3fe45f`）。在完成文档收尾与专题 08 新增脚本/预设编写后、**启动任何 GPU 批跑前，须再执行一轮 `quick` + `smoke` 门禁冻结专题 08 唯一执行 `source_sha256`**。
> **对应论文工作区**：`/Volumes/exDateDisk/projects/papers/paper2026-complex_BridgeProtoNet`（含 `texfile/` JASA LaTeX 初稿、`figure/jasa_templates/` 7+1 定稿矢量 SVG 模板及 `SUPPLEMENTAL_EXPERIMENTS.md`）。

---

## 1. 总体定位、Tier 0 完备性核查与论文–实验库交叉审计

经核对 [`topic06-bridge-sota-summary`](../output/data/topic06-bridge-sota-summary/)（`1,514` 槽位）、[`topic07-full-matrix-summary`](../output/data/topic07-full-matrix-summary/)（`192` 槽位 / 新增 `132` 槽位）、逐窗预测 CSV、SWellEx-96 Event S5 原始声学数据（`S5_VLA_NO_1..21.mat`）与环境/航迹元数据（`i9605.prn`、`SproulToVLA.S5.txt`），**当前 JASA 论文初稿既有插图所需数据已具备 100% 实测支撑，无阻塞性缺口（Tier 0）**。专题 08 的核心使命是在专题 07 固化底座之上，完成**手稿公式/SVG 硬纠偏与专题 07 五因子成果并入（Task 8.0）**、**极低成本纯推理内部机理诊断（Task 8.4）**，以及**面向审稿防线的精确析因/对称性补跑（Task 8.1–8.3 与预案 8.5）**。

### 1.1 既有 `1,646` 槽位实证矩阵精确缺口盘点

1. **Part C（`BatchRenorm × BatchSize` 正交 `2×2` 析因表）在 `25%` 密度缺 `1` 个单元格**：
   - `12.5% (stride=8)` 下 4 个单元已全部完成（[`renorm_factorial.csv`](../output/data/topic06-bridge-sota-summary/renorm_factorial.csv) 显示 `complete_2x2 = True`）；
   - **`25% (stride=4)`** 下 `renorm_factorial.csv` 显示 **`complete_2x2 = False`**：已完成 `renorm_bs64`、`renorm_bs16`、`batchnorm_bs16`，仅缺少 **`batchnorm_bs64`**（`complex_BridgeProtoNet` 设 `bproto_batch_renorm = false`、`batch_size = 64`、`train_subsample_stride = 4`）。
2. **`bs=16` 高密度（`100%` 与 `50%`）对比基线留白**：
   - 目前仅 `complex_BridgeProtoNet` 完成 `bs=16` 全 4 档密度（`100%, 50%, 25%, 12.5%`，`60` 槽）；
   - 对比基线（`complex_FreqConformer_LD`、`audio_ProtoKernelNet` `wo_bc_backbone`［`Bridge A`］、`audio_ProtoKernelNet`、`complex_ConformerProtoNet`、`complex_FreqResNet`）的 `bs=16` 运行仅覆盖 `25%` 与 `12.5%`（每模型每密度 `15` 槽，见 [`batch_sensitivity.md`](../output/data/topic06-bridge-sota-summary/batch_sensitivity.md)）。
3. **`bs=16` 下四组件 LOO 消融对称性（`105` 槽缺口）**：
   - 专题 06 已完成 `bs=64` 下四组件 LOO（`100%` 与 `12.5%`，`120` 槽）；`bs=16` 下仅覆盖 `wo_batch_renorm`（`25%` 与 `12.5%`，`30` 槽），缺少 `wo_radial_clean`、`wo_striation_product`、`wo_hybrid_ld`（`100%` 与 `12.5%`，`90` 槽）及 `wo_batch_renorm`（`100%`，`15` 槽）。
4. **`topic03` 历史基线槽位非对称事实备案（只读约束，不补跑不改写）**：
   - `LFDMFP` 仅在 `SCM`（`Q1–Q4`，`4` 槽）报告，`Bartlett_MFP` 为 `5` 槽（`Q1–Q5`），`GRNN_periodic_blocked` 为 `100%: 6` 槽 / `{50%, 25%, 12.5%}: 5` 槽；
   - `complex_CNN` 在 `Part03_A2`（`{50%, 25%, 12.5%}`）每密度仅 `3` 槽（仅覆盖 `Q5`），论文引用 `complex_CNN` 须严格限于 `100%` 完整 `5` 象限 × `3` 种子（`15` 槽）基准。
5. **GPU 任务 `8.1–8.3` 锚定 `Q1–Q5`（`5` 个数据集）而非扩至专题 07 全部 `16` 数据集的边界说明**：
   - 专题 07 新增的 `11` 个核心数据集（`7 RBD + 4 SCM`）仅评估了 `complex_BridgeProtoNet` Full（`bs=16`），**缺乏 `bs=64` 全系列对比基线（`Conformer_LD`、`Bridge A`、`FreqResNet` 等）历史对照锚点**；
   - 若将 Task 8.1–8.3 扩至全部 `16` 个数据集，GPU 训练量将放大 **`3.2×`**（Task 8.1–8.3 合计由 `270` 槽膨胀至 `864` 槽），且在缺乏 `bs=64` 基线的 `11` 组数据集上无法产生多模型对比增量；
   - 因此，**GPU 训练任务 8.1–8.3 精准锚定 `Q1–Q5`（`5` 数据集）**，而 **零训练成本的 Task 8.4（纯推理诊断导出）同步覆盖专题 06 `Q1–Q5` 与专题 07 `4×2×4×2` 全部 `16` 数据集的既有检查点**。

### 1.2 论文手稿（`paper2026-complex_BridgeProtoNet`）交叉审计诊断与整合策略

经直接核验 `/Volumes/exDateDisk/projects/papers/paper2026-complex_BridgeProtoNet/` 源码、SVG 模板与 `SwellEx` 上游 [`complex_bridge_proto_net.py`](../scripts/network_training/neural/models/complex_bridge_proto_net.py) / [`heads.py`](../scripts/network_training/neural/models/heads.py)，识别出三类必须纳入专题 08 的手稿–实验库同步项：

1. **手稿版本与图件编号分化（尚未合并）**：
   - [`texfile/`](file:///Volumes/exDateDisk/projects/papers/paper2026-complex_BridgeProtoNet/texfile/README.md)（commit `06c5c7c`）当前正文仅接入 **`6` 张图**：[`03_methodology.tex`](file:///Volumes/exDateDisk/projects/papers/paper2026-complex_BridgeProtoNet/texfile/sections/03_methodology.tex) 引用 `Figure1`（整体架构）、`Figure2`（内部机制），[`04_results.tex`](file:///Volumes/exDateDisk/projects/papers/paper2026-complex_BridgeProtoNet/texfile/sections/04_results.tex) 引用 `Figure3`（退化曲线）、`Figure4`（LOO 与析因）、`Figure5`（Pareto 与分解）、`Figure6`（轨迹）；
   - [`figure/jasa_templates/`](file:///Volumes/exDateDisk/projects/papers/paper2026-complex_BridgeProtoNet/figure/README.md)（commit `cfa36ce`）在最前端新增了 [`Figure1_waveguide_protocol_striations.svg`](file:///Volumes/exDateDisk/projects/papers/paper2026-complex_BridgeProtoNet/figure/jasa_templates/Figure1_waveguide_protocol_striations.svg)，构成 **`7+1` 英文矢量模板**（`Figure1`–`Figure7` 顺延 `+1` + `SuppPub1`），尚未导出 PDF 合并入 `texfile/`；
   - **已核实 SVG 硬缺陷**：[`Figure5_loo_ablation_and_factorial.svg`](file:///Volumes/exDateDisk/projects/papers/paper2026-complex_BridgeProtoNet/figure/jasa_templates/Figure5_loo_ablation_and_factorial.svg#L96-L100) Panel (c)（`Renorm × Batch Size (Q1-Q4 @ 12.5%)`）横轴副标错印为 **`(2-3 steps/ep)` / `(10-11 steps/ep)`**——经 `effective_steps_per_epoch` 核实，`12.5%`（`Q1/Q5=81, Q2/Q3=71, Q4=61`）实为 **`(1-2 steps/ep)`**（`bs=64`: `2/2/2/1`）与 **`(4-5 steps/ep)`**（`bs=16`: `5/5/5/4`），`25%`（`161/141/141/121`）才是 `3/3/3/2` 与 `10/9/9/8`。此外，Panel (c) 的 `Q4 BB @ 25%` 内嵌子图（`#L286-L292`）当前仅绘制了 `Bridge A` 与 `Full` 的双点连线及一个紧贴 `Bridge A (76.80 m)` 菱形下沿的无连线/无标注孤立 `BN_16` 方块（`x=234, y_center=196.29`，对应 `75.42 m`），尚缺 `BN_64` 左端点、`BN` 连线与显式数值标签（须待 Task 8.1 补齐 `batchnorm_bs64` 后重绘并消除遮挡）。
2. **方法论公式与结构事实纠偏（零实验成本，直接对照源码与专题 06 报告）**：
   - **Eq. (3) `eq:radial_clean`（[`03_methodology.tex#L61-L66`](file:///Volumes/exDateDisk/projects/papers/paper2026-complex_BridgeProtoNet/texfile/sections/03_methodology.tex#L61-L66)）**：手稿误写成超球单位方向向量 $\mathbf{u} \in \mathbb{S}^{63}$ 投影与 $\sigma(w_{\mathrm{rad}})$ 矢量重归一化；源码实际（[`complex_bridge_proto_net.py#L809-L829`](../scripts/network_training/neural/models/complex_bridge_proto_net.py#L809-L829)、[`#L993-L997`](../scripts/network_training/neural/models/complex_bridge_proto_net.py#L993-L997)、[`#L1027-L1031`](../scripts/network_training/neural/models/complex_bridge_proto_net.py#L1027-L1031)）为标量对数幅度 $u = \tfrac{1}{2}\ln(\mathrm{mean}(h_{\mathrm{raw}}^2) + 10^{-8})$ 经干净通路运行统计量（`running_u_mean`, `running_u_std`, momentum `0.05`）标准化得 $e_q \in [-4, 4]$，通过 $\gamma_{\mathrm{rad}}(c_{\mathrm{ind}}) = 2.0\,\sigma(\text{radial\_gate}(c_{\mathrm{ind}}))$ 对原型 logits 施加 $-\gamma_{\mathrm{rad}}\min((e_q - s_e)^2, 4.0)$ 惩罚，并将 $\Delta e = \mathrm{clip}(e_q - e_{\mathrm{ctx}}, -2.5, 2.5)$ 拼接进 **`129-D`** `residual_head`；
   - **Eq. (5)–(6) `eq:rho_sup`, `eq:hybrid_blend`（[`03_methodology.tex#L89-L98`](file:///Volumes/exDateDisk/projects/papers/paper2026-complex_BridgeProtoNet/texfile/sections/03_methodology.tex#L89-L98)）**：手稿误写成逐样本核密度 $Z_i = \sum_j \exp(a_{ij})$ 的 $\rho_{\mathrm{sup}}(i)$ 与 $\min(\sigma(g_i), 0.70\,\rho_{\mathrm{sup}}(i))$；源码实际（[`#L547-L550`](../scripts/network_training/neural/models/complex_bridge_proto_net.py#L547-L550)、[`#L613`](../scripts/network_training/neural/models/complex_bridge_proto_net.py#L613)、[`#L1052-L1070`](../scripts/network_training/neural/models/complex_bridge_proto_net.py#L1052-L1070)）为基于训练集样本数 $N_{\mathrm{train}}$ 的确定性标量缓冲区 `_compute_rho_sup`（`85 -> 480` 映射至 `[0, 1]`）与乘性融合门控 $w_{\mathrm{ld}} = (0.70\,\rho_{\mathrm{sup}})\,\sigma(\text{ld\_gate}([s_{\max}, 1-H_{\mathrm{norm}}, c_{\mathrm{ind}}]))$，并由 $w_{\mathrm{ld}}$ 混合 `y_proto`（含 `0.60*tanh(residual_head)` 修正，`#L1035-L1036`）与 `y_ld_norm`；
   - **主干 stage 数、`embed_proj` 与 `lag` 流命名（[`03_methodology.tex#L16`](file:///Volumes/exDateDisk/projects/papers/paper2026-complex_BridgeProtoNet/texfile/sections/03_methodology.tex#L16)）**：主干实为 **4** 阶段 `_BridgeComplexResBlock`（`8->16->32->32`，步幅 `(1,1), (2,2), (2,2), (1,2)`，[`#L259-L272`](../scripts/network_training/neural/models/complex_bridge_proto_net.py#L259-L272)），非 3 阶段；`embed_proj` 实为 `LayerNorm -> Linear -> SiLU -> Linear`（[`#L451-L456`](../scripts/network_training/neural/models/complex_bridge_proto_net.py#L451-L456)），不含 `ReLU` 与 `Dropout(0.15)`；`lag_in = 2` 为 Toeplitz **空间滞后**双复通道（线性与平方根压缩，[`heads.py#L176-L283`](../scripts/network_training/neural/models/heads.py#L176-L283)），非“frequency-lag difference channels”；
   - **条纹分支、输出球面维度与评估期 `ContrastCal` 遗漏（[`03_methodology.tex#L70-L79`](file:///Volumes/exDateDisk/projects/papers/paper2026-complex_BridgeProtoNet/texfile/sections/03_methodology.tex#L70-L79)、[`06_appendix.tex#L28`](file:///Volumes/exDateDisk/projects/papers/paper2026-complex_BridgeProtoNet/texfile/sections/06_appendix.tex#L28)）**：`7 × 16 = 112` 通道实为 `mag_mean`、`mag_osc`（7 点滑窗去趋势）、`mag_std` 与 $\delta \in \{1, 2\}$ 空间归一化跨频共轭互谱实/模虚部（不含 `c_ind`）；`_StriationConformerBlock` 为 **1 层**（非 2 层）、`seq_proj` 为 `Linear(112->48)->LayerNorm(48)`、双池化 `0.5*(attn_pool + mean_pool)`（[`#L804-L807`](../scripts/network_training/neural/models/complex_bridge_proto_net.py#L804-L807)）投影至 **$z_{\mathrm{str}} \in \mathbb{S}^{47}$**（`d_str=48`，非 $\mathbb{S}^{63}$）；且正文遗漏评估期幂律对比度校准 `ContrastCal`（[`#L835-L864`](../scripts/network_training/neural/models/complex_bridge_proto_net.py#L835-L864)，`running_cv` 动量 `0.05`、$\eta_i$ 阻尼及幂律增益 $g_i \in [0.80, 1.45]$）；
   - **`BatchRenorm` 预热斜坡（[`03_methodology.tex#L110`](file:///Volumes/exDateDisk/projects/papers/paper2026-complex_BridgeProtoNet/texfile/sections/03_methodology.tex#L110)）**：源码自步 `0` 起按 `alpha = min(1.0, num_batches_tracked / 200.0)` 线性放宽（[`#L162-L164`](../scripts/network_training/neural/models/complex_bridge_proto_net.py#L162-L164)），不存在 `(s - 10) / 190` 延迟斜坡。
3. **专题 07 `192` 槽位成果并入 JASA 正文策略**：
   - 当前 `texfile/` 与 `SUPPLEMENTAL_EXPERIMENTS.md` 尚未纳入专题 07 成果；手稿 §V.B（[`05_discussion_conclusion.tex#L7-L9`](file:///Volumes/exDateDisk/projects/papers/paper2026-complex_BridgeProtoNet/texfile/sections/05_discussion_conclusion.tex#L7-L9)）仅基于 `Q1/Q2/Q5` vs `Q3/Q4` 定性讨论“窄带线谱 vs 宽带条纹”，**无法剥离 `Q3/Q4` 同时将频点从 `22` 扩至 `64`（`mel`）与将时间窗从 `1s` 拉长至 `9s`（`17×1s`）造成的两因素混淆**；
   - 专题 08 规划将专题 07 的 **`192` 槽位全平衡五因子析因（`bandwidth × window × direction × method × stride`，MAE $R^2 = 88.13\%$）** 作为独立实验节并入 **§IV.E（新增五因子析因与机制解耦小节）** 与 **§V.B（深化讨论）**，与 `Q1–Q5` 主基准表正交互补——定量阐明 `bandwidth` 解释 `bias_energy_share` 总方差 `74.79%`（压降 `Bias²/RMSE²` `57.70% -> 10.68%`）、仅 `SCM × f64 × s9` 非相干多快拍协同斩获 `68.14 ± 9.57 m`、`1s` 短窗宽带下 `RBD` 与 `SCM` 无显著差异（`102.82 vs 103.56 m`, $p=0.799$）而 `RBD 9s` 相干长窗 FFT 因移动声源相位旋转全线退化（`+18.41 / +35.20 m`），同时完整披露 `val_gap_s=9.0` 样本数/步数/`rho_sup` 耦合及 `f64_s9` 跨路线频格差异（仅 `11/64` 频点重合）。

---

## 2. 工程边界、缓存命中与独立审计契约

1. **100% 命中专题 07 统一 `8` 文件缓存（零 HDF5 重生成）**：
   - 专题 08 全部新增 GPU 训练 TOML 须与专题 06 `Q1–Q5` 的 `[dataset]`、`[rbd]`、`[scm]` 配置逐字段一致，严禁附加 `--no-cache` 或修改 [`CORE_GENERATION_SOURCE_PATHS`](../scripts/data_processing/generation_config.py#L16-L25) 内 `8` 个核心生成文件（`aca_author_features.py`、`aca_features.py`、`feature_math.py`、`generate.py`、`generation_config.py`、`generation_core.py`、`input_contract.py`、`pressure_features.py`）；
   - 五大目标象限在 `haiqin` 上已完成 `8` 文件重键的活体 `method_cache_key`（见 [`remote-dataset-layout.md#L74-L100`](guides/data_processing/remote-dataset-layout.md#L74-L100)）如下，全部专题 08 训练必须 100% 命中对应缓存并记录 `data_generation: SKIP`：
     - `Q1`（`SCM`, `f22_s1 before`）：`f698683363a60709e8b35f632cc4cafa912df9ddb7376acd3b622fb1492c5879`
     - `Q2`（`SCM`, `f22_s1 after`）：`22e7e86fb5f7ae88ac24d9bf61b25c3c3f5c423eeca5951be768bca1959a2ee2`
     - `Q3`（`SCM`, `f64_s9 before`）：`7d0756ce09ef89f5eec4ba3f57f400949cced41a975f9317bb4435aa8e61a11b`
     - `Q4`（`SCM`, `f64_s9 after`）：`2ba63a9ae9b01a191beef0826dc725e77189ab4e33a6f02f02b6e934e8c85877`
     - `Q5`（`RBD`, `f22_s1 before`）：`58e8e1c3be535307fd7b3f2d9edf90a81d91f61362c5ce139839536ca0dcafbb`
2. **源码冻结、检查点零破坏与单门禁序列**：
   - 先完成 Task 8.0（手稿/SVG 纠偏）、Task 8.4 只读诊断导出脚本与 Task 8.1–8.3 预设/汇总器编写，并在本地与 `haiqin` 上执行一轮 **`quick` + `smoke` 门禁冻结专题 08 唯一执行 `source_sha256`** 后再启动正式 GPU 批跑；
   - **严禁修改 [`complex_bridge_proto_net.py`](../scripts/network_training/neural/models/complex_bridge_proto_net.py)**（保持与 `haiqin` 已留存 `4,120` 个 `.pt` 检查点的 `model_state` / `extra_state` 100% 位级兼容，避免因改动模型文件引起多余门禁周期）；严禁以测试集误差反向调参。
3. **独立汇总审计器契约（`topic08_supplemental_summary.py`）**：
   - 既有 [`topic06_bridge_sota_summary.py`](../scripts/remote_workflow/topic06_bridge_sota_summary.py#L78-L84) 硬锁 `EXPECTED_TOPIC06_SLOTS = 270`（`EXPECTED_TOTAL_SLOTS = 1,514`）与专题 06 单源码摘要 `f36d84402612f02c3f5679e255dd2a78e53d697400d7ba1eb695382bb7c59b7d`；既有 [`topic07_full_matrix_summary.py`](../scripts/remote_workflow/topic07_full_matrix_summary.py#L71-L79) 硬锁 `EXPECTED_TOTAL_SLOTS = 192` 平衡五因子矩阵并严拒外部 `producer_run_id`；
   - 因此，专题 08 须新建纯标准库审计汇总器 `scripts/remote_workflow/topic08_supplemental_summary.py`：
     1. 强制校验专题 08 新增运行全部匹配单一冻结 `topic08_source_sha256`、`pack == "base_pack"`、`status == "PASS"`、`delivery-verification.json` `PASS` 与 `data_generation == "SKIP"`（100% 缓存命中上述 5 组 `8` 文件键，零数据重生成）；
     2. 以**只读引用**方式联合 [`output/data/topic06-bridge-sota-summary/ledger.json`](../output/data/topic06-bridge-sota-summary/ledger.json)（`1,514` 槽）与 [`output/data/topic07-full-matrix-summary/ledger.json`](../output/data/topic07-full-matrix-summary/ledger.json)（`192` 槽），自动重算闭合后的 `25% BatchRenorm × BatchSize` 2×2 交互表、`bs=16` 全四档核心基线对齐表与 `bs=16` 对称 LOO 归因表；
     3. 所有汇总产出独立写入 `output/data/topic08-supplemental-summary/`，**绝不改写或覆盖专题 06 与专题 07 已冻结历史账本**。

---

## 3. 完整分级任务设计（Task 8.0 – Task 8.5）

### 3.1 Task 8.0（Tier 0+，零 GPU）：前置手稿公式/SVG 硬纠偏与专题 07 成果并入稿件撰写

- **实验与算力规模**：`0` 份训练 TOML / `0` GPU 时长（纯手稿、SVG 矢量模板与 LaTeX 工程同步）。
- **核心任务清单**：
  1. **方法论源码对齐纠偏**：修订 [`03_methodology.tex`](file:///Volumes/exDateDisk/projects/papers/paper2026-complex_BridgeProtoNet/texfile/sections/03_methodology.tex) 与 [`06_appendix.tex`](file:///Volumes/exDateDisk/projects/papers/paper2026-complex_BridgeProtoNet/texfile/sections/06_appendix.tex) 中的 5 处已查明偏差（4 阶段主干 `8->16->32->32`、`embed_proj` `LayerNorm->Linear->SiLU->Linear`、Toeplitz 空间滞后 `lag` 流、Eq. (3) 标量对数幅度径向惩罚与 `129-D` `residual_head`、1 层 `d_str=48` $\mathbb{S}^{47}$ 条纹 Conformer 与 112 通道定义、评估期幂律 `ContrastCal`、Eq. (5)–(6) 数据集级 `_compute_rho_sup` 与 $w_{\mathrm{ld}} = 0.70\rho_{\mathrm{sup}}\sigma(\cdot)$、以及从步 `0` 起线性放宽的 `BatchRenorm` 预热）。
  2. **统一 `7+1` 英文矢量插图流水线**：将 [`figure/jasa_templates/`](file:///Volumes/exDateDisk/projects/papers/paper2026-complex_BridgeProtoNet/figure/README.md) 全部 `7+1` SVG 无损导出矢量 PDF 至 `texfile/figures/Figure1.pdf`–`Figure7.pdf`（及 `SuppPub1.pdf`），同步顺延更新 `texfile/sections/*.tex` 全部 `\includegraphics` 与 `\ref{fig:...}` 引用编号（消弭 `6` 图 vs `7+1` 图分裂）。
  3. **SVG 硬缺陷先期修复**：将 [`Figure5_loo_ablation_and_factorial.svg#L96-L100`](file:///Volumes/exDateDisk/projects/papers/paper2026-complex_BridgeProtoNet/figure/jasa_templates/Figure5_loo_ablation_and_factorial.svg#L96-L100) Panel (c) 横轴 `12.5%` 副标由 `(2-3 steps/ep)` / `(10-11 steps/ep)` 更正为 **`(1-2 steps/ep)` / `(4-5 steps/ep)`**；待 Task 8.1 完成后再在 `Q4 BB @ 25%` inset（`#L286-L292`）补入 `BN_64` 与完整 `BN` 曲线及 `BN_16 (75.42 m)` 显式标注。
  4. **专题 07 五因子解耦并入稿件块**：面向论文 **§IV.E（新增）** 与 **§V.B（扩展）** 撰写专题 07 `192` 槽位五因子析因解析文本、Table 与矢量图接入方案（严格披露 `SCM 17×1s` vs `RBD 9s` 算子物理差异、`val_gap_s=9.0` 样本量/步数/`rho_sup` 耦合及 `f64_s9` 仅 `11/64` 频格重合边界）。

### 3.2 Task 8.1（Tier 1A，高优先级 GPU）：闭合 `25%` 密度 `BatchRenorm × BatchSize` `2×2` 正交析因

- **实验规模**：`12` 份 TOML（若按单路拆分则 `q1` 拆为 `RBD`/`SCM` 共 `15` 份 TOML）/ **`15` 个模型槽位**（GPU 训练）。
- **科学目标**：使 `25%` 密度（`steps/epoch = 3/3/3/2 vs 10/9/9/8`）与 `12.5%` 密度（`steps/epoch = 2/2/2/1 vs 5/5/5/4`）同步实现 `complete_2x2 = True`，给出 `25%` 下的严格正交交互项 $I_{\mathrm{MAE}}$ 与 $I_{\mathrm{RMSE}}$，完善 `Table VI` 与 `Figure 5(c)`（含 `Q4 BB @ 25%` inset 的完整 `BN_64 -> BN_16 (75.42 m)` 线段）。
- **配置模板与工程契约**：
  - 预设目录建议落位于 `scripts/remote_workflow/presets/small_sample_generalization/topic08_jasa_supplement/task81_renorm_25pct_bs64/`；
  - 模板既可基于 [`topic06_bridge_sota/renorm_factorial/q{1..4}_f025_s{2026,2027,2028}.toml`](../scripts/remote_workflow/presets/small_sample_generalization/topic06_bridge_sota/renorm_factorial/)（仅修改 `batch_size = 16 -> 64`），也可基于 [`topic06_bridge_sota/ablation_loo/wo_batch_renorm/q{1..4}_f012_s{2026,2027,2028}.toml`](../scripts/remote_workflow/presets/small_sample_generalization/topic06_bridge_sota/ablation_loo/wo_batch_renorm/)（修改 `train_subsample_stride = 8 -> 4` 与 `grnn.reference_subsample_stride = 8 -> 4`）；
  - **`[grnn]` 必填契约与执行隔离**：[`config.py#L81-L92`](../scripts/remote_workflow/config.py#L81-L92) 强制校验 TOML 包含完整 `[grnn]` 表（建议同步设 `reference_subsample_stride = 4`），但在 `model_plan("selected")`（[`model_plan.py#L34-L36`](../scripts/remote_workflow/model_plan.py#L34-L36)）且 `networks = ["complex_BridgeProtoNet"]` 时不会执行 GRNN；
  - **单路调度建议**：`q1` 默认为双路 `["RBD", "SCM"]`（产出 `Q1 + Q5`），推荐在派发时拆按 `--method SCM` 与 `--method RBD` 独立运行（或拆为单路 TOML），与专题 07 单路 `run_id` 溯源惯例保持一致：
    ```toml
    [experiment]
    methods = ["RBD", "SCM"]   # q1 建议按 --method SCM / --method RBD 拆单路跑；q2..q4 用 ["SCM"]
    networks = ["complex_BridgeProtoNet"]

    [training]
    epochs = 100
    batch_size = 64
    predict_batch_size = 64
    train_subsample_stride = 4       # 对应 25% 密度 (Q1/Q5=161, Q2/Q3=141, Q4=121 窗)
    bproto_radial_clean = true
    bproto_striation_product = true
    bproto_hybrid_ld_readout = true
    bproto_batch_renorm = false      # 回退标准 ComplexBatchNorm2d

    [grnn]
    reference_subsample_stride = 4   # 仅满足 schema 校验，selected 计划下不运行 GRNN
    ```

### 3.3 Task 8.4（提升至最高 ROI 并列 Tier 1A，零训练成本）：已训检查点纯推理内部门控与注意力诊断导出

- **实验规模**：`0` 份训练 TOML / **`0` GPU 训练轮次**（在远端 `haiqin` `/mnt/SDD/project/SwellEx_validation` 直接加载专题 06 `Q1–Q5` 与专题 07 `4×2×4×2` 已留存的 Full `complex_BridgeProtoNet` 收敛 `.pt` 检查点执行单次 `torch.no_grad()` 前向推理）。
- **科学目标**：将手稿内部机制说明与讨论从“宏观误差比较 + 架构框图”升级为**逐样本激活实证曲线与注意力热力图**，在不花 1 分钟训练算力的前提下直接回答核心物理争议。
- **源码现状与严格实现契约核验（[`complex_bridge_proto_net.py`](../scripts/network_training/neural/models/complex_bridge_proto_net.py)）**：
  - 关键内部位置索引：`_RealBatchRenorm2d` / `_ComplexBatchRenorm2d`（`#L122-L200`）、`_compute_rho_sup`（`#L547-L550`）、`_coherence_indicators`（`#L714-L747`）、`_encode_stream_pass`（`#L814-L870`，含评估期 `ContrastCal` `#L848-L862`）、`_encode_features`（`#L872-L968`）、`_query_support_readout`（`#L970-L1071`）、`forward_with_aux`（`#L1073-L1220`）、`get_extra_state` / `set_extra_state`（`#L1388-L1483`）；
  - **显式指出当前 `forward_with_aux()` 缺口**：在 `eval()` 分支（`#L1209-L1220`）中，`forward_with_aux()` **当前仅返回** `pred_norm`, `y_nw`, `z`, `z_str`, `y_str_nw`, `y_ld_norm`, `ld_logits` 共 7 个键，**尚未导出** `weights`, `y_proto`, `gamma_rad`, `psi`, `w_ld`, `c_ind`, `e_q`, `s_max`, `h_norm`, `delta_norm`, `delta_e`, `eta`, `gain`；此外，支持集记忆库保存于 **`model._support_state`**（含 `"ids"`, `"y_km"`, `"y_norm"`, `"embeds"`, `"radial_e"`, `"str_embeds"`, `"valid"` 等 12 项，经 `extra_state` 序列化），**不存在** `memory_keys` / `memory_targets` 属性。
- **非侵入式纯推理诊断导出器规范**（建议新增只读脚本 `scripts/network_training/neural/diagnose_bridge_proto.py`）：
  1. **严格加载与零修改原则**：调用 [`validate_checkpoint`](../scripts/network_training/neural/checkpoints.py#L11-L33) + `model.load_state_dict(checkpoint["model_state"], strict=True)` + `model.eval()`；**不修改 `complex_bridge_proto_net.py`**，确保对既有 `4,120` 个 `.pt` 检查点零破坏；
  2. **测试集与训练集源窗口安全解析**：因 [`training.py#L450-L485`](../scripts/network_training/neural/training.py#L450-L485) 保存的神经 `.pt` 仅记录 `source_h5_paths`、`train_indices`、`val_indices` 而**不存 `test_indices`**，诊断脚本须从 `checkpoint["source_h5_paths"]` 同目录（参照 [`prediction.py#L63-L72`](../scripts/network_training/neural/prediction.py#L63-L72) 与 [`dataset_test_glob`](../scripts/network_training/common/paths.py#L44-L45)，若传入运行期重键后的等价路径则核验 `input_signature`）解析唯一 `*_test.h5` 与 `*_train.h5` 并强制执行 `require_matching_input_signature` 与 `native_input_signature` 校验；
  3. **逐样本全量诊断量导出**：在 `torch.no_grad()` 下依次复用 `self.stem`、`_coherence_indicators`、`_encode_features` 及与 `_encode_stream_pass` / `_query_support_readout` 完全等价的计算逻辑导出：
     - 物理相干与对比度校准量：`c_ind`（`[log_energy, spatial_coh, freq_coh]`）、`v_cur`、`v_run`、`eta`、`gain`、`e_q`；
     - 四门控与置信统计量：`gamma_rad`、`psi`、`w_ld`、`rho_sup`、`s_max`、`h_norm`、`1 - h_norm`、`delta_e`、`delta_norm`；
     - 双分支解耦输出：`y_nw_km`、`y_str_nw_km`、`y_proto_km`、`y_ld_km`、`pred_km` 与真实标签 `target_km`；
     - 支持集软注意力矩阵 `weights [N_test, M_valid]`，并将列索引经 `state["ids"][state["valid"]]` 精确映射回 `*_train.h5` 的原始时间窗坐标（`source_segment_idx`, `window_center_s`, `y_km`）。
- **核心科学检验清单（5 项）**：
  1. **外推边界与支持度下的双分支分工**：检验近/中/远距离带及高 `1 - H_norm` / 低 `s_max` 测试窗上 `w_ld` 是否自发升起、以及 `y_proto` 与 `y_ld_norm` 在边界误差（`Near > 0, Far < 0`）上的各自贡献；
  2. **直击手稿 §V.D 的 `Q4@12.5%` vs `Q1@100%` `RadialClean` 机理对比**：直接抽取 `e_q`、支持集 `s_e`、`gamma_rad`、核惩罚项 `gamma_rad * sq_diff_e` 及局部能量差 `delta_e`，检验在跨 CPA 反向宽带稀疏区（`Q4@12.5%`, `61` 窗）中，`RadialClean` 是否因跨航段背景声级偏移对真实近邻施加过高径向惩罚（解释为何剥离 `RadialClean` 后误差下降 `-9.36 ± 6.48 m`），而在同向窄带 `Q1@100%` 下提供有效距离判别（`+3.69 m`）；
  3. **`ContrastCal` 与 `psi` 在 `f22 vs f64`、`s1 vs s9` 下的跨尺度响应**：联合提取专题 07 `16` 数据集检查点，对比窄带/宽带与短窗/长窗下 `v_cur / v_run`、`eta`、`gain` 与 `psi` 的激活差异，检验条纹分支在 `Q5`/`f22` 稀疏区过参数化时的门控行为；
  4. **`100% vs 12.5%` 支持集软注意力权重矩阵 `weights` 集中度与凸包内缩**：量化保端点抽稀下支持集有效检索熵 $H_{\mathrm{norm}}$、加权支持集距离区间覆盖与两端测试样本的核重心向内回拉幅度；
  5. **跨 `s1` vs `s9` 检查点比较时的样本预算与 `rho_sup` 先验控制**：横向对比专题 07 `s1`（`val_gap_s=1.0`）与 `s9`（`val_gap_s=9.0`）检查点的 `w_ld` 分布时，必须显式控制中间密度（`50%`/`25%`）下因 `val_gap_s=9.0` 减少 `80` 个训练窗引起的 `rho_sup` 确定性先验偏移（`before`: `0.7676 -> 0.6907`［`50%`］ / `0.3690 -> 0.2924`［`25%`］；`after`: `0.6907 -> 0.6020`［`50%`］ / `0.2924 -> 0.2040`［`25%`，精确值 `0.203993`］；`100%` 保持 `1.0`、`12.5%` 保持 `0.0`），避免将样本数变化误判为声学特征置信度变化。

### 3.4 Task 8.2（Tier 1B，高优先级 GPU）：`bs=16` 高密度（`100%` 与 `50%`）基线对齐

- **实验规模**：**核心版 `48` 份 TOML / `60` 槽位**；**扩展版 `+72` 份 TOML / `+90` 槽位**（全量合计 `120` TOML / `150` 槽位，GPU 训练）。
- **科学目标**：直接回应审稿人可能质疑——“*`complex_FreqConformer_LD` 或 `Bridge A` 在 `100%` 与 `50%` 高密度上改用 `bs=16` 后，是否也能达到 `80.17–80.55 m` 的误差下界*”；补齐手稿 `Table III`（[`04_results.tex#L31-L52`](file:///Volumes/exDateDisk/projects/papers/paper2026-complex_BridgeProtoNet/texfile/sections/04_results.tex#L31-L52)）中的 `---` 空缺，并将 `Figure 4` SVG 图层 [`04b_Optional_bs16_Baselines`](file:///Volumes/exDateDisk/projects/papers/paper2026-complex_BridgeProtoNet/figure/jasa_templates/Figure4_cross_density_degradation.svg#L335) 从 `{25%, 12.5%}` 两点延伸为全四档连续曲线。
- **核心优先级（`48` TOML / `60` 槽）**：
  - 模型：`complex_FreqConformer_LD` 与 `audio_ProtoKernelNet`（设 `proto_bc_backbone = false`，即 `Bridge A`）；
  - 密度：`100%`（`stride = 1`）与 `50%`（`stride = 2`）；
  - 范围：`Q1`（`RBD + SCM`）与 `Q2–Q4`（`SCM`）× `seed ∈ {2026, 2027, 2028}`，`batch_size = 16, predict_batch_size = 64`。
- **扩展优先级（`+72` TOML / `+90` 槽）**：
  - 算力充裕时，同规格补跑 `audio_ProtoKernelNet`（Full，`proto_bc_backbone = true`）、`complex_ConformerProtoNet`、`complex_FreqResNet`。
- **预设落位**：`scripts/remote_workflow/presets/small_sample_generalization/topic08_jasa_supplement/task82_bs16_dense_baselines/{core,ext}/`。

### 3.5 Task 8.3（Tier 2，分档拆分优化算力 ROI）：`bs=16` 对称四组件 LOO 消融

- **实验规模**：**Tier 2A `24` TOML / `30` 槽** + **Tier 2B `60` TOML / `75` 槽** = 合计 `84` 份 TOML / `105` 槽位（GPU 训练）。
- **科学目标**：证明 `RadialClean`、`StriationProduct`、`HybridLDReadout`、`BatchRenorm` 四项组件在 `bs=16` 小批机制下与 `bs=64` 同样保持因果独立贡献（服务 `batch_size` 正交解耦论证），同时通过 Tier 2A/2B 分层率先低成本检验手稿 §V.D 核心悬念。
- **分层明细**：
  - **Tier 2A（优先快速检验，`24` TOML / `30` 槽）**：`bproto_wo_radial_clean`（`bproto_radial_clean = false`）在 `batch_size = 16` × `{100% (stride=1), 12.5% (stride=8)}` × `Q1–Q5` × `3 seeds`——**直接检验“在 `bs=64 @ 12.5%` 剥离 `RadialClean` 将误差降至 `90.44 m` 后，在 `bs=16` 下禁用 `RadialClean` 是否继续压低 `92.05 m` 纪录”**；
  - **Tier 2B（完整对称闭合，`60` TOML / `75` 槽）**：
    - `bproto_wo_striation_product`、`bproto_wo_hybrid_ld` 在 `batch_size = 16` × `{100%, 12.5%}`（`2 × 24 = 48` TOML / `60` 槽）；
    - `bproto_wo_batch_renorm` 在 `batch_size = 16` × `100%`（`12` TOML / `15` 槽；`25%` 与 `12.5%` 已在专题 06 `Part C` 完成）。
- **预设落位**：`scripts/remote_workflow/presets/small_sample_generalization/topic08_jasa_supplement/task83_bs16_loo_symmetry/{tier2a_wo_radial_clean,tier2b_remaining_loo}/`。

### 3.6 Task 8.5（Tier 4，审稿预案）：可控失配合成声场对照

- **触发条件**：仅当审稿人明确要求在可控信噪比（SNR）恶化、声速剖面（SSP）失配或海底沉积层参数扰动下对比神经网络与匹配场物理界限时启用；**当前投稿初稿无需运行**。
- **隔离约束与已核实技术前置条件**：
  - 严禁将合成对照结果与 SWellEx-96 Event S5 实测指标混入同一主表；
  - **技术前置约束核实**：当前 [`simulation_bank.py`](../scripts/data_processing/simulation_bank.py#L8-L10)（分区约束 [`#L74-L91`](../scripts/data_processing/simulation_bank.py#L74-L91)、生成逻辑 [`#L250-L297`](../scripts/data_processing/simulation_bank.py#L250-L297)）**仅支持无噪 FIELD 复声压**（明确拒绝自定义 SNR、加噪模型与测试分组）且只生成单快拍（`K=1`）`SCM`（无 `RBD`、无 `17×1s` 多快拍、`partition_groups` 仅允许 `train_group_ids` 与 `validation_group_ids` 且不含 `/time` 字段）；
  - 若未来审稿触发该预案，须基于 [`mtcl2026_physics.py`](../scripts/data_processing/mtcl2026_physics.py) 与 [`simulation/`](../simulation/) 增设独立隔离的合成测试与加噪适配器（构造与 `22` / `64` 频轴及 `21` 阵元一致的物理签名），并通过独立验证单测后再执行。

---

## 4. 执行优先级与分阶段验收标准（Wave 0 – Wave 3）

| 优先级 | 任务编号 | 新增 TOML 数 | 新增运行槽位 | 执行方式 | 直接服务论文模块与核心目标 |
| :---: | :--- | :---: | :---: | :---: | :--- |
| **Tier 0** | 既有 `1,646` 槽（`1,514 + 132`）+ S5 原声数据 | `0` | `0` | 已就绪 | 全部 `7+1` 图件、主表与五因子析因数据已完备 |
| **Tier 0+** | **Task 8.0**：手稿纠偏、`7+1` 图号合并与专题 07 并入 | `0` | `0` | 本地手稿/SVG | `03_methodology.tex` 公式对齐、`Figure5` 步数修正、§IV.E/V.B 并入 |
| **Tier 1A** | **Task 8.1**：`25%` `wo_batch_renorm` (`bs=64`) | `12`（拆单路 `15`） | `15` | `haiqin` GPU | `Table VI` 与 `Figure 5(c)`（含 `Q4 BB @ 25%`）2×2 全闭合 |
| **Tier 1A-Eq** | **Task 8.4**（提级至高 ROI）：检查点纯推理门控/注意力导出 | `0` | `0` | `haiqin` **纯推理** | 直击 `RadialClean` `Q4@12.5%`、双分支切换、`weights` 与 `s1 vs s9` |
| **Tier 1B** | **Task 8.2**：`bs=16` 高密度（`100%`/`50%`）基线对齐 | `48`（扩展 `+72`） | `60`（扩展 `+90`） | `haiqin` GPU | 填补 `Table III` `---` 与 `Figure 4` `04b_Optional_bs16_Baselines` |
| **Tier 2A** | **Task 8.3 (2A)**：`bproto_wo_radial_clean` (`bs=16`) | `24` | `30` | `haiqin` GPU | 快速检验 `bs=16` 下禁用 `RadialClean` 是否刷新 `92.05 m` |
| **Tier 2B** | **Task 8.3 (2B)**：其余 3 组 `bs=16` LOO 对称补全 | `60` | `75` | `haiqin` GPU | 证明 4 组件 LOO 排序与 `batch_size` 完全正交解耦 |
| **Tier 4** | **Task 8.5**：可控 SNR / SSP / 海底失配合成对照 | 按需 | 按需 | 独立仿真适配器 | 审稿人极端环境/失配质疑预案（需补合成测试/加噪契约） |

### 分阶段推进与验收门禁（Wave 0 – Wave 3）

- **Wave 0（手稿清理、只读工具开发与源码冻结门禁）**：
  1. 完成 Task 8.0：修订 `03_methodology.tex` / `06_appendix.tex`、修复 `Figure5` SVG `(1-2)/(4-5) steps/ep`、无损导出 `7+1` 矢量 PDF 至 `texfile/figures/`、起草论文 §IV.E/V.B 专题 07 文本块；
  2. 完成专题 08 新增脚本与预设落盘：`scripts/network_training/neural/diagnose_bridge_proto.py`（纯推理只读诊断导出器，附带单元测试）、`scripts/remote_workflow/topic08_supplemental_summary.py`（纯标准库审计汇总器，附带单元测试），以及 Task 8.1–8.3 冻结 TOML 目录（不修改 `complex_bridge_proto_net.py` 与 8 个核心生成文件）；
  3. **验收门禁**：在 `SwellEx` 根目录执行 `./scripts/run.sh base_pack validate --suite quick` 与 `smoke`，双门禁均为 `PASS` 且 `data_generation: SKIP`（100% 命中 `8` 文件缓存），锁定唯一的 **`topic08_source_sha256`**。
- **Wave 1（零风险高回报首波：Task 8.1 + Task 8.4）**：
  1. 在 `haiqin` 上派发 **Task 8.1**（`15` 槽位，约 20–30 分钟 GPU 批跑，严禁 `--no-cache`）；
  2. 同步在 `haiqin` 执行 **Task 8.4**（`0` GPU 训练，复用 `4,120` 既有检查点导出专题 06 `Q1–Q5` 与专题 07 `4×2×4×2` 门控与注意力权重矩阵）；
  3. **验收门禁**：Task 8.1 `15/15` 槽位 `PASS`、`delivery-verification.json` `PASS`、源码匹配 `topic08_source_sha256`、`data_generation == "SKIP"`；产出 `25%` 完整 2×2 交互项与 Task 8.4 内部机理诊断图/表，更新 `Figure 5(c)` `Q4 BB @ 25%` inset 及论文讨论。
- **Wave 2（核心基线与关键悬念消融：Task 8.2 Core + Task 8.3 Tier 2A）**：
  1. 派发 **Task 8.2 Core**（`48` TOML / `60` 槽：`Conformer_LD` + `Bridge A` at `bs=16 × {100%, 50%}`）与 **Task 8.3 Tier 2A**（`24` TOML / `30` 槽：`bproto_wo_radial_clean` at `bs=16 × {100%, 12.5%}`）；
  2. **验收门禁**：全部 `90` 槽位 `PASS` 且 100% 命中 `8` 文件缓存；以实测数字填补 `Table III` `---` 与 `Figure 4` `04b_Optional_bs16_Baselines`，并裁决 `bs=16` 下 `RadialClean` 的小批净效应。
- **Wave 3（可选全满贯扩展：Task 8.2 Ext + Task 8.3 Tier 2B）与最终闭环审计**：
  1. 视 GPU 算力余量与投稿节奏派发 **Task 8.2 Ext**（`+90` 槽）与 **Task 8.3 Tier 2B**（`+75` 槽）；
  2. 运行最终聚合验收命令，核验全部专题 08 新增槽位及跨专题联合台账均 **`PASS`**（不改动历史 `topic06-bridge-sota-summary` 与 `topic07-full-matrix-summary` 账本）：
     ```bash
     python3 -B scripts/remote_workflow/topic08_supplemental_summary.py \
         --ledger output/data/topic08-supplemental-summary/ledger.json \
         --topic06-ledger output/data/topic06-bridge-sota-summary/ledger.json \
         --topic07-ledger output/data/topic07-full-matrix-summary/ledger.json \
         --output-dir output/data/topic08-supplemental-summary \
         --require-single-source-sha256
     ```
  3. 同步更新 JASA 论文手稿正文、表格与 PDF 图件，执行最终本地 `latexmk` 编译与投稿前逐页审校（若后续审稿明确要求，再按需启动 Task 8.5 合成失配预案）。
