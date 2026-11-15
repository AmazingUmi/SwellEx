# 专题 07 研发任务书：JASA 论文投稿支撑、析因闭环与内部机理解析补充实验

> **文档状态**：**待执行可选强化（Tier 0 零阻塞，Tier 1–3 按投稿与审稿需求分级派发）**
> **承接基线**：专题 03（`509` 槽位）+ 专题 04（`450` 槽位）+ 专题 05（`285` 槽位）+ 专题 06（`270` 槽位），合计 **`1,514` 个已验证远端模型槽位**（汇总台账见 [`output/data/topic06-bridge-sota-summary/`](../output/data/topic06-bridge-sota-summary/)，实测主报告见 [`doc/report/06-bridge-proto-sota-report.md`](report/06-bridge-proto-sota-report.md)）。
> **对应论文工作区**：`/Volumes/exDateDisk/projects/papers/paper2026-complex_BridgeProtoNet`（7+1 定稿插图 SVG 模板与 `SUPPLEMENTAL_EXPERIMENTS.md`）。

---

## 1. 总体定位与 Tier 0 完备性核查

经核对 `topic06-bridge-sota-summary` 账本（`1,514` 槽位）、逐窗预测 CSV、SWellEx-96 Event S5 原始声学数据（`S5_VLA_NO_1..21.mat`）与环境/航迹元数据（`i9605.prn`、`SproulToVLA.S5.txt`），**当前 JASA 论文初稿所需的全部 7 张正文插图 + 1 张补充材料图（`Figure 1`–`Figure 7` + `SuppPub1`）已具备 100% 实测数据支撑，不存在阻塞性缺口（Tier 0）**。

本任务书将投稿前可选加固、析因表单元格闭合及内部机理深度解析整理为 **Tier 1 – Tier 4** 分级任务，供在 `haiqin` 上按优先级调度执行：

### 1.1 既有 `1,514` 槽位精确缺口盘点

1. **Part C（`BatchRenorm × BatchSize` 正交析因表）在 `25%` 密度缺少 1 个单元格**：
   - `12.5% (stride=8)` 下 4 个单元全部完成（`complete_2x2 = True`）；
   - **`25% (stride=4)`** 下 `renorm_factorial.csv` 显示 `complete_2x2 = False`：已完成 `renorm_bs64`、`renorm_bs16`、`batchnorm_bs16`，仅缺少 **`batchnorm_bs64`**（`complex_BridgeProtoNet` 设 `bproto_batch_renorm = false`、`batch_size = 64`、`train_subsample_stride = 4`）。
2. **`bs=16` 高密度（`100%` 与 `50%`）基线对比留白**：
   - 目前仅 `complex_BridgeProtoNet` 完成 `bs=16` 全 4 档密度（`100%, 50%, 25%, 12.5%`，`60` 槽）；
   - 核心对比基线（`complex_FreqConformer_LD`、`audio_ProtoKernelNet` `wo_bc_backbone`［Bridge A］、`audio_ProtoKernelNet`、`complex_ConformerProtoNet`、`complex_FreqResNet`）的 `bs=16` 运行仅覆盖 `25%` 与 `12.5%`。
3. **`bs=16` 下四组件 LOO 消融对称性**：
   - 专题 06 已完成 `bs=64` 下四组件 LOO（`100%` 与 `12.5%`，`120` 槽）；`bs=16` 下仅覆盖 `wo_batch_renorm`（`25%` 与 `12.5%`，`30` 槽）。
4. **`topic03` 历史基线槽位非对称事实备案（只读约束，不补跑不改写）**：
   - `LFDMFP` 仅在 `SCM`（`Q1–Q4`，`4` 槽）报告，`Bartlett_MFP` 为 `5` 槽，`GRNN_periodic_blocked` 为 `100%: 6` 槽 / `{50%, 25%, 12.5%}: 5` 槽；
   - `complex_CNN` 在 `Part03_A2`（`{50%, 25%, 12.5%}`）每密度仅 `3` 槽，论文引用 `complex_CNN` 须严格限于 `100%` 完整 5 象限 × 3 种子基准。

---

## 2. 工程边界与公平对比契约

1. **零 HDF5 重生成（100% 命中远端缓存）**：
   - 所有新增 TOML 必须逐字节复用 [`scripts/remote_workflow/presets/small_sample_generalization/topic06_bridge_sota/`](../scripts/remote_workflow/presets/small_sample_generalization/topic06_bridge_sota/) 中的 `[dataset]`、`[rbd]`、`[scm]` 配置（`periodic_blocked` 隔离带、保端点抽稀），严禁改动频率轴、阵元深度或切分规则。
2. **源码冻结与远端验证门禁**：
   - 本任务书全部 Tier 1–3 任务均**不修改模型架构代码**；执行前须通过 [远端运行与验证指南](guides/remote_workflow/run-and-validate.md) 规定的冻结 `uv` + CUDA 门禁（`./scripts/run.sh base_pack validate --suite quick` / `smoke`），并严禁以测试集误差反向调参。
3. **`source_sha256` 汇总校验**：
   - 新增运行完成后，须使用统一汇总脚本重新审计账本，确保新增槽位与既有 `1,514` 槽位处于一致源码摘要下：
     ```bash
     ./scripts/run.sh base_pack --config <YOUR_NEW_PRESET.toml>
     python3 -B scripts/remote_workflow/topic06_bridge_sota_summary.py \
         --ledger output/data/topic06-bridge-sota-summary/ledger.json \
         --output-dir output/data/topic06-bridge-sota-summary
     ```

---

## 3. 分级任务清单（Tier 1 – Tier 4）

### 3.1 Task 7.1（Tier 1A，高优先级）：闭合 `25%` 密度 `BatchRenorm × BatchSize` 2×2 正交析因

- **实验规模**：`12` 份 TOML / `15` 个模型槽位（GPU 训练）。
- **科学目标**：使 `25%` 密度（`steps/epoch = 3/3/3/2 vs 10/9/9/8`）与 `12.5%` 密度同步实现 `complete_2x2 = True`，给出 `25%` 下的严格交互项 $I_{\mathrm{MAE}}$ 与 $I_{\mathrm{RMSE}}$，直接完善 Figure 5(c) 与正文机理表。
- **配置模板**：基于 `topic06_bridge_sota/ablation_loo/wo_batch_renorm/q{1..4}_f012_s{2026,2027,2028}.toml` 复制修改以下 `[experiment]` 与 `[training]` / `[grnn]` 字段（`q1` 用 `["RBD", "SCM"]` 产出 `Q1 + Q5`；`q2..q4` 用 `["SCM"]`）：
  ```toml
  [experiment]
  methods = ["RBD", "SCM"]   # q1 用 ["RBD", "SCM"]；q2..q4 用 ["SCM"]
  networks = ["complex_BridgeProtoNet"]

  [training]
  epochs = 100
  batch_size = 64
  predict_batch_size = 64
  train_subsample_stride = 4       # 对应 25% 密度
  bproto_radial_clean = true
  bproto_striation_product = true
  bproto_hybrid_ld_readout = true
  bproto_batch_renorm = false      # 回退标准 ComplexBatchNorm2d

  [grnn]
  reference_subsample_stride = 4
  ```

### 3.2 Task 7.2（Tier 1B，高优先级）：`bs=16` 高密度（`100%` 与 `50%`）核心基线对齐

- **实验规模**：核心版 `48` 份 TOML / `60` 槽位；扩展版 `120` 份 TOML / `150` 槽位（GPU 训练）。
- **科学目标**：回应审稿人关于“*`complex_FreqConformer_LD` 或 `Bridge A` 在 `100%`/`50%` 上改用 `bs=16` 后是否也能达到 `80.17–80.55 m` 误差下界*”的潜在质疑，补齐 Figure 4 与 Figure 6(a)/(b) 的高密度小批对照。
- **核心优先级（`48` TOML / `60` 槽）**：
  - 模型：`complex_FreqConformer_LD` 与 `audio_ProtoKernelNet`（设 `proto_bc_backbone = false`，即 `Bridge A`）；
  - 密度：`100%`（`stride = 1`）与 `50%`（`stride = 2`）；
  - 范围：`Q1`（`RBD + SCM`）与 `Q2–Q4`（`SCM`）× `seed ∈ {2026, 2027, 2028}`，`batch_size = 16, predict_batch_size = 64`。
- **扩展优先级（`+72` TOML / `+90` 槽）**：
  - 算力充裕时，同规格补跑 `audio_ProtoKernelNet`（Full）、`complex_ConformerProtoNet`、`complex_FreqResNet`。

### 3.3 Task 7.3（Tier 2，可选加固）：`bs=16` 对称四组件 LOO 消融

- **实验规模**：`84` 份 TOML / `105` 个模型槽位（GPU 训练）。
- **科学目标**：证明 `RadialClean`、`StriationProduct`、`HybridLDReadout`、`BatchRenorm` 四项组件在 `bs=16` 小批机制下与 `bs=64` 同样保持因果独立贡献（服务 Figure 5 消融与 `batch_size` 正交解耦论证）。
- **缺口明细**：
  - `bproto_wo_radial_clean`、`bproto_wo_striation_product`、`bproto_wo_hybrid_ld` 在 `batch_size = 16` × `{100% (stride=1), 12.5% (stride=8)}`（`3 × 24 = 72` 份 TOML / `90` 槽）；
  - `bproto_wo_batch_renorm` 在 `batch_size = 16` × `100% (stride=1)`（`12` 份 TOML / `15` 槽；`25%` 与 `12.5%` 已在 Part C 完成）。

### 3.4 Task 7.4（Tier 3，零训练成本）：检查点纯推理内部门控与注意力诊断导出

- **实验规模**：`0` 份训练 TOML / `0` GPU 训练轮次（在远端 `haiqin` `/mnt/SDD/project/SwellEx_validation` 加载已收敛 Full `complex_BridgeProtoNet` 检查点执行单次前向推理钩子）。
- **科学目标**：将 Figure 3 / Figure 7 从“结构示意图 + 预测轨迹对比”进一步升级为内部机制实证曲线，直接检验外推边界上双分支切换假说。
- **采集变量**（对应 [`complex_bridge_proto_net.py#L993-L1070`](../scripts/network_training/neural/models/complex_bridge_proto_net.py#L993-L1070)）：
  1. 三项自适应物理门控标量随距离 $r$ 与置信特征 $c_{\mathrm{ind}}$ 的分布：
     - 径向约束门控 $\gamma_{\mathrm{rad}}(c_{\mathrm{ind}}) = 2\,\sigma(W_{\mathrm{rad}} c_{\mathrm{ind}} + b_{\mathrm{rad}})$；
     - 条纹乘积核调制权重 $\psi(c_{\mathrm{ind}}) = \sigma(W_\psi c_{\mathrm{ind}} + b_\psi)$；
     - 双分支融合门控 $w_{\mathrm{LD}} = 0.70\,\rho_{\mathrm{sup}}\,\sigma(W_{\mathrm{LD}}\,[s_{\max},\,1-H_{\mathrm{norm}},\,c_{\mathrm{ind}}] + b_{\mathrm{LD}})$。
  2. 双分支解耦输出对比：`y_proto`、`y_ld_norm` 与融合输出 `pred_norm` 在近/中/远距离带及边界误差上的分担比例。
  3. 支持集软注意力权重矩阵（`weights`）：抽取测试窗口 $q$ 在 `100%` vs `12.5%` 下对训练支持集样本 $i$ 的检索分布，验证保端点非塌缩记忆库在稀疏密度下的有效近邻检索行为。

### 3.5 Task 7.5（Tier 4，审稿预案）：可控失配合成声场对照

- **触发条件**：仅当审稿人明确要求在可控 SNR 恶化、声速剖面（SSP）失配或海底沉积层参数扰动下对比神经网络与匹配场物理界限时启用；**当前投稿初稿无需运行**。
- **隔离约束**：严格基于 [`simulation/`](../simulation/) 独立仿真库构造合成对照，严禁与 Event S5 实测海试指标混入同一主表。

---

## 4. 执行优先级汇总

| 优先级 | 任务编号 | 新增 TOML 数 | 新增运行槽位 | 执行方式 | 直接服务论文模块 |
| :---: | :--- | :---: | :---: | :---: | :--- |
| **Tier 0** | 既有 `1,514` 槽 + S5 原始数据 | `0` | `0` | 已完备 | **全部 `Figure 1–7` + `SuppPub1` 已就绪** |
| **Tier 1A** | Task 7.1：`25%` `wo_batch_renorm` (`bs=64`) | `12` | `15` | `haiqin` GPU 训练 | Figure 5(c) 与 `BatchRenorm × BatchSize` 2×2 全闭合 |
| **Tier 1B** | Task 7.2：`bs=16` 下 `100%`/`50%` 核心基线 | `48`（扩展 `120`） | `60`（扩展 `150`） | `haiqin` GPU 训练 | Figure 4 & 6(a)/(b) 消除 `bs=16` 高密度对比留白 |
| **Tier 2** | Task 7.3：`bs=16` 对称四组件 LOO 消融 | `84` | `105` | `haiqin` GPU 训练 | Figure 5 证明消融排序与 `batch_size` 正交解耦 |
| **Tier 3** | Task 7.4：已训检查点门控与注意力权重导出 | `0` | `0` | `haiqin` **纯推理** | Figure 3 / 7 / Discussion 内部激活实证解析 |
| **Tier 4** | Task 7.5：可控 SNR / SSP / 海底失配合成对照 | 按需 | 按需 | `simulation/` 独立仿真 | 审稿人极端环境/失配质疑预案 |
