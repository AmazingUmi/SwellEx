# 专题 06 研发任务书：以 Bridge A 为基座的全密度与全象限 SOTA 被动测距方法

> **文档状态声明（2026-11-12 已完成并归档）**：本任务书所定义的 **`complex_BridgeProtoNet`**（`TOPIC06_NEURAL_MODELS`）架构、Phase 0.5 纯验证集先导门禁以及冻结源码摘要 `source_sha256 = f36d84402612f02c3f5679e255dd2a78e53d697400d7ba1eb695382bb7c59b7d`（Quick `bb29928f` / Smoke `3f7af96d`）下的 **270 组远端 `haiqin` 正式实验（216 份 TOML）** 已全部执行完毕，并与专题 03（`509` 槽位）、专题 04（`450` 槽位）、专题 05（`285` 槽位）合计 **1,514 个模型槽位** 通过 [`topic06_bridge_sota_summary.py`](../scripts/remote_workflow/topic06_bridge_sota_summary.py) 闭环校验。以下保留预注册设计规约供溯源对照（注：预注册草案中按双倍通道记法书写的 `128-D` 池化 / `32` 早期复通道，在冻结源码与 `Bridge A` 共享的 `base_channels = 16` 紧凑复残差流 `h1=8, h2=16, h3=32` 中精确对应 `feat_dim = 64`、`c_early = 16` 与 `d_str = 48`）；完整实测结果、假设 H1–H4 逐项裁决、负向/中性效应披露及 `<run_id>` 台账请以正式报告 [`doc/report/06-bridge-proto-sota-report.md`](report/06-bridge-proto-sota-report.md) 与汇总交付目录 [`output/data/topic06-bridge-sota-summary/`](../output/data/topic06-bridge-sota-summary/) 为准。

---

## 1. 演进定位与冲刺“综合总分 + 单科满贯 SOTA”的源码级诊断（03 → 04 → 05 → 06）

### 1.1 跨专题演进脉络与当前 SOTA 割裂现状

经过专题 01–05 共 `1,244` 个运行槽位的同索引对照（详见 [`05-waveguide-prototype-fusion-report.md`](report/05-waveguide-prototype-fusion-report.md) 与 [`output/data/topic05-waveguide-proto-summary/main_matrix.md`](../output/data/topic05-waveguide-proto-summary/main_matrix.md)），当前最优模型在不同标注密度与不同声学航迹象限（“单科”）上呈现明显的**三足割裂**：

| 对比维度 | 当前综合/单科冠军 | 实测指标（3 种子均值 ± SD，MAE `m`） | **Bridge A**（`audio_ProtoKernelNet` `wo_bc_backbone`，`120.8k`）现值 | Bridge A 差距与结构成因 |
| :--- | :--- | :---: | :---: | :--- |
| **综合总分：`100%` 密集预算**<br>(`SCM Q1–Q4` / `All Q1–Q5`) | [`ComplexFreqConformerLD`](../scripts/network_training/neural/models/complex_freq_conformer_ld.py) (`174.6k`) | **`84.22 ± 2.51`** / **`84.02 ± 3.01`** | `89.81 ± 4.92` / `91.53 ± 4.72` | 落后 `+5.59` / `+7.51 m`：纯单尺度余弦核在密集近邻区过度平滑，缺乏 `K=64` 细粒度高斯分布（`LD`）曲率分辨力 |
| **综合总分：`50%` 中密度预算**<br>(`SCM Q1–Q4` / `All Q1–Q5`) | **Bridge A** (`bs=64`) | **`90.58 ± 7.09`** / **`92.64 ± 6.98`** | **当前全场 #1** | 已反超 `ConformerLD`（`98.06 / 95.85 m`），但受 `Q2` 与 `Q5` 单科拖累仍未破 `90 m` |
| **综合总分：`25%` 稀疏预算**<br>(`SCM Q1–Q4` / `All Q1–Q5`) | **Bridge A** (`bs=16`) | **`90.38 ± 5.36`** / **`92.97 ± 5.30`** | **当前全场 #1** | 小批恢复 `4×` 梯度步数创 `25%` 最低纪录，但 `Q2`（`111.15 m`）与 `Q5`（`103.32 m`）单科偏高 |
| **综合总分：`12.5%` 极低预算**<br>(`bs=64` / `bs=16`) | `bs=64`: **Bridge A**<br>`bs=16`: [`AudioProtoKernelNet`](../scripts/network_training/neural/models/audio_proto_kernel_net.py) | `bs=64`: **`91.72`** / **`94.41`**<br>`bs=16`: **`94.25`** / **`95.87`** | `bs=64`: `91.72` / `94.41`<br>`bs=16`: `96.65` / `98.42` | `bs=16` 下 `ComplexBatchNorm2d` 尾批统计噪声扰动 $1/\sqrt{r}$ 能量尺度，导致反退化 `+4.94 m` |
| **单科 `Q1`**（`SCM` 22f 正向） | `100%`: [`ComplexFreqResNet`](../scripts/network_training/neural/models/complex_freq_resnet.py)<br>`12.5%`: `ProtoKernel (bs=16)` | `100%`: **`85.10`**<br>`12.5%`: **`89.77`** | `100%`: `93.14`<br>`12.5%`: `93.80 (bs64)` / `96.67 (bs16)` | `embed_proj` 首层 `LayerNorm` 擦除样本间总声压级 $\|h\|_2$，丢失窄带能量衰减锚点 |
| **单科 `Q2`**（`SCM` 22f 反向，最难） | [`ComplexConformerProtoNet`](../scripts/network_training/neural/models/complex_conformer_proto_net.py) (`Full`) | `100%`: **`100.10 ± 2.49`**<br>`12.5%`: **`110.05 ± 13.35`** | `100%`: `110.36 ± 4.98`<br>`12.5%`: `110.78 ± 14.01` | 缺少跨频共轭相位差波导条纹分支与跨时段对比度校准，`Bias` 达 `+88.38 m` |
| **单科 `Q3`**（`SCM` 64f 正向宽带） | `100%`: `ConformerLD` / **Bridge A**<br>`25%/12.5%`: `FreqResNet` / **Bridge A** | `100%`: **`76.69`** (`77.30`)<br>`25%`: **`75.74`** (`76.08 bs16`) | `100%`: `77.30`<br>`25% bs16`: **`76.08`** | Bridge A 凭借 `AvgPool(1,1)` 平移不变性已居第一梯队（专题 05 `Full` 因 `Memory-RnC` 与 `(4,2)` 展平恶化至 `133.94 m`） |
| **单科 `Q4`**（`SCM` 64f 反向宽带） | `100%`: `ConformerLD`<br>`50%–12.5%`: **Bridge A** | `100%`: **`62.42 ± 5.66`**<br>`12.5%`: **`77.87 ± 16.39`** | `100%`: `78.47 ± 12.67`<br>`12.5%`: **`77.87 ± 16.39` (#1)** | `100%` 落后 `+16.05 m`：缺少 Stage-1 全频双流条纹编码与密集区细粒度 `LD` 读出 |
| **单科 `Q5`**（`RBD` 22f 正向波束） | `100%–25%`: `ConformerLD`<br>`12.5%`: `FreqResNet (bs=16)` | `100%`: **`83.22 ± 6.53`**<br>`12.5%`: **`93.32 ± 6.43`** | `100%`: `98.38 ± 4.80`<br>`12.5%`: `105.17 ± 10.99` | `LayerNorm` 抹杀 `RBD` 波束域最纯净的 $\lvert p \rvert \propto 1/\sqrt{r}$ 能量范数，单科白丢 `11.9–15.2 m` |

### 1.2 专题 05 经验教训与 Bridge A 四大源码级病灶拆解

逐行比对 [`audio_proto_kernel_net.py`](../scripts/network_training/neural/models/audio_proto_kernel_net.py)、[`complex_freq_resnet.py`](../scripts/network_training/neural/models/complex_freq_resnet.py)、[`complex_freq_conformer_ld.py`](../scripts/network_training/neural/models/complex_freq_conformer_ld.py) 与 [`complex_conformer_proto_net.py`](../scripts/network_training/neural/models/complex_conformer_proto_net.py)，可精确定位为何专题 05 新模型在 `Q3` 回退，以及为何 **Bridge A** 综合最强却丢掉部分单科冠军：

1. **为什么专题 05 `ComplexConformerProtoNet` 在 `Q3` 塌方，而 Bridge A 稳如磐石？**
   - **池化平移不变性破坏**：Bridge A 与 `ComplexFreqConformerLD` 均采用全局 `AdaptiveAvgPool2d((1, 1))`，对跨 CPA 频移与谱倾斜具备平移不变性；而 `ComplexConformerProtoNet` 改用 `AdaptiveAvgPool2d((4, 2)) + AdaptiveMaxPool2d((4, 2))` 展平 `128d` 网格，记忆了局部频带绝对索引。
   - **步内增广脏写污染**：`Memory-RnC` 以 `0.50` 步内动量将 `_PhasePreservingFilterMix` 随机扭曲后的嵌入直接写入全局记忆并 `detach`，在单调正向宽带 `Q3` 引发 `+39.16 m` 过平滑；即便在 Bridge A 中，`pending_sum` 累积的仍是训练期带 `FilterMix` 噪声的特征，造成测试期“干净查询 vs 增广原型”的流形偏移。
2. **病灶一（导致 `Q1` 与 `Q5` 单科落后 `8–15 m`）：`embed_proj` 首层 `LayerNorm` 100% 抹除柱面扩展声压级范数**
   - `ComplexFreqResNet` 与 Bridge A 共享完全相同的 `DualStreamStem + make_compact_complex_stream + AdaptiveAvgPool2d((1, 1))` 主干，但 `ComplexFreqResNet` 直接用无归一化 `Linear(128, 128) -> ReLU -> Linear(128, 1)` 保留了总能量范数 $\|\mathbf{h}\|_2$（在 `Q1/Q5` 拿到 `85.10 / 87.74 m`），而 Bridge A 在 `embed_proj` 首层施加 `nn.LayerNorm(128)` 后再做 $L_2$ 超球面归一化，**彻底丢弃了标量对数声压级 $\log\|\mathbf{h}\|_2$**。在仅 22 个频点的窄带 `Q1/Q5` 中，缺少声压级径向约束会导致干涉条纹周期跳变（Cycle Skipping）。
3. **病灶二（导致 `Q2` 落后 `10.3 m`、`Q4@100%` 落后 `16.1 m`）：缺乏正交解耦的 Stage-1 全频双流条纹锚点与非线性对比度校准**
   - `ComplexFreqConformerLD` 之所以在宽带 `Q4@100%` 取得 `62.42 m`，关键在于其条纹分支并非作用于原始 2 通道 `x_lag`，而是作用于 **Stage-1 `stride=(1,1)` 全频分辨率学习特征 `z_early = complex_cat([z_d0, z_l0])`（双流共 32 复通道）**。
   - 同时，若在单球面上将条纹向量与主模态向量直接线性相加（专题 05 做法），会在高信噪比 `Q3` 干扰主模态方向梯度；改为**独立超球面上的对数核相加（乘积核 Product Kernel）**即可实现梯度正交解耦。此外，采用**幂律对比度校准** $\tilde{\mathbf{h}}_i = (\mathbf{h}_i / (\mu_{h,i} + \epsilon))^{g_i}$ 可在 $g_i = 1$ 时与原特征严格恒等，在 $g_i \neq 1$ 时产生非线性通道锐化，绝不会被后续 `LayerNorm` 代数抵消！
4. **病灶三（导致 `100%` 总分落后 `7.5 m` 与 `bs=16` 退化 `+4.94 m`）：单一核读出曲率平滑与 `ComplexBatchNorm2d` 尾批方差噪声**
   - 密集标注（`480–640` 窗）下，细粒度 `K=64` 高斯标签分布头（`LD`）拟合高频干涉曲率显著优于余弦核平滑；稀疏标注（`61–81` 窗）下，`LD` 空桶漂移污染主干梯度，必须按**有效训练支持集密度先验 $\rho_{\text{sup}}$ 与核匹配配置信度**平滑门控 `LD` 预测权重与 `KL` 损失权重（`12.5%` 自动衰减至近 `0`）。
   - 小批 `bs=16`（如 `Q4` `61 mod 16 = 13` 尾批）下，标准 `ComplexBatchNorm2d` 的批均值/标准差随机波动破坏了跨步能量尺度一致性；引入**零额外可训练参数的复数批重归一化（`ComplexBatchRenorm2d`）**即可在保持 `bs=64` 行为不变的同时锁定运行期全局统计量，释放 `bs=16` 的 `4×` 梯度步数红利。

### 1.3 专题 06 SOTA 目标靶标（预注册评估基准）

本专题旨在以单一架构 `complex_BridgeProtoNet`（参数量严格控制在 `≤ 174.6k`，与 `ComplexFreqConformerLD` 等容量或更轻）同时冲击综合总分与五门单科前沿：

- **综合总分预期目标**：
  - `100%`：`SCM Q1–Q4` 与 `All Q1–Q5` 逼近或突破 **`84.0 m`**（弥合 Bridge A 与 `ComplexFreqConformerLD` 的 `5.6–7.5 m` 鸿沟）；
  - `50% / 25%`：全面压入 **`86.0–89.5 m`**（刷新 Bridge A `90.38–92.97 m` 现纪录）；
  - `12.5%`：在稳健批配置下首次将 `SCM Q1–Q4` 与 `All Q1–Q5` 推向 **`≤ 90.0 m`** 区间，减半退化斜率保持平坦（`< +2.5 m`/减半）。
- **单科优势预期目标**：在严守 **`Q3` 零回退护栏（`100% ≤ 77.5 m`、`12.5% ≤ 82.0 m`）** 的前提下，同步拉升 `Q5`（目标 `100% ≤ 86 m`、`12.5% ≤ 95 m`）、`Q2`（目标 `100% ≤ 101 m`、`12.5% ≤ 109 m`）与 `Q4`（目标 `100% ≤ 66 m`、`12.5% ≤ 77 m`）。
- *(科学诚信原则：以上靶标作为架构设计驱动力与对照标尺；Phase 1–2 冻结开盲盒后，无论各象限最终是否全部击穿靶标，均须 100% 原样落盘汇报，严禁挑拣种子或事后用测试集指标调参。)*

---

## 2. 严格公平对比与工程边界契约

1. **输入、切分与样本预算 100% 一致（零 HDF5 重生成）**：
   - 严格消费 `haiqin` 既有 `Q1–Q4 (SCM)` 与 `Q5 (RBD)` 的 `/X` 复数张量缓存，`[dataset]`、`[rbd]`、`[scm]` 与 `protocols/*.toml` 逐字节一致，复用完全相同的 `periodic_blocked` 验证切分与保端点抽稀步长 `stride = 1, 2, 4, 8`（训练窗数：`Q1/Q5 = 640/321/161/81`、`Q2/Q3 = 560/281/141/71`、`Q4 = 480/241/121/61`；测试窗数：`700/800/700/800/700`）。
2. **严格容量上界与 1:1 公平对比**：
   - `complex_BridgeProtoNet`（`Full`）的可训练参数量须满足 **`≤ 174,627`（`SCM`）/ `≤ 174,387`（`RBD`）**（目标区间 `165k–174.5k`），严禁通过突破专题 03/05 参数上限换取性能。
3. **100% 双路由对称公式（严禁 `if self.is_rbd:` 超参分支）**：
   - 除 `__init__` 中依据 `input_elements` 或 `input_pairs` 选择 `RbdDualStreamStem`（`depth_in_channels=4`）或 `ScmDualStreamStem`（`depth_in_channels=5`）外，全部特征编码、对比度校准、乘积核、支持度先验 $\rho_{\text{sup}}$、损失权重与读出门控在 `RBD` 与 `SCM` 下必须 **100% 逐项对称**。
4. **精确退化恒等桥（Constructive Bridge Equivalence）**：
   - 当 4 个正交布尔开关全部设为 `False` 时，模型在网络拓扑、归一化层（标准 `ComplexBatchNorm2d`）、池化层（`AdaptiveAvgPool2d((1,1))`）、`embed_proj`、单温度余弦核、局部残差头（`b_max=0.60`）、批内 `RnC`（`temp=0.20, weight=0.15`）及轮末 EMA（`ema_prev_weight=0.30`）上**严格退化为 Bridge A**（`audio_ProtoKernelNet` 设 `proto_bc_backbone = false`，可训练参数量精确等于 `120,834 / 120,594`）。
5. **独立目录注册与历史预设零扰动**：
   - 在 [`scripts/network_training/catalog.py`](../scripts/network_training/catalog.py) 新增独立字典：
     ```python
     TOPIC06_NEURAL_MODELS: dict[str, str] = {
         "complex_BridgeProtoNet": "complex_bridge_proto_net_range",
     }
     ```
     并入 `ALL_NEURAL_MODELS` 并追加至 `ARCHITECTURES` 末尾；保持 `NEURAL_MODELS`（10 架构 / 26 槽位）、`PAPER_NEURAL_MODELS`、`TOPIC04_NEURAL_MODELS`、`TOPIC05_NEURAL_MODELS` 及顶层预设不变。全部注册扩展为 **24 种架构 / 44 个槽位**（其中神经模型 **38 个：RBD 17、SCM 21**）。
   - 显式声明字面量类属性 `DATASET_INPUT_NORM: bool = False`，在 [`native_data.py`](../scripts/network_training/neural/native_data.py) 绑定 `IndexedScmDataset` 与 `IndexedRbdDataset`。
6. **验证集先导校准防泄漏铁律（Phase 0.5 Guardrail）**：
   - 冻结 `source_sha256` 前允许在 `haiqin` 执行小规模先导训练验证，但**只允许运行 `train` 子命令并读取 `periodic_blocked` 验证集指标（`best_rmse_km`、`val_mae_km`）**，严禁在先导调优阶段对留出测试集（`test` HDF5）执行 `predict` 或依据测试集误差筛选超参数。

---

## 3. 核心架构规范：`complex_BridgeProtoNet`

新建模型文件：`scripts/network_training/neural/models/complex_bridge_proto_net.py`。

### 3.1 总体数据流与四组件正交架构图

```mermaid
flowchart TD
    subgraph Stem["共享物理双流前端 (RBD/SCM 100% 路由对称)"]
        X["/X 复数张量"] --> DS["DualStreamStem: Depth-Freq + Lag-Freq [E, F]"]
        DS --> FM["训练查询路: PhasePreservingFilterMix | 支持原型路(开关1): Clean 无增广直通"]
    end

    FM --> S1["Stage-1 复残差块 stride=(1,1) (开关4 bproto_batch_renorm: ComplexBatchRenorm2d)"]
    S1 --> S24["Stage 2-4 复残差干 + AdaptiveAvgPool2d((1,1)) -> h_modal [B, 128]"]
    S1 --> STR["开关2a (bproto_striation_product): Stage-1 z_early 1L StriationConformer -> z_str (48d)"]

    S24 --> RAD["开关1 (bproto_radial_clean): 干净原型同步 + 对数声压级范数 e_i = norm_log(||h_modal||)"]
    S24 --> GAMMA["开关2b (bproto_striation_product): 相干保护幂律对比度校准 (h / mu)^g_i"]
    GAMMA --> PROJ["Bridge A 方向投影 embed_proj (LayerNorm -> MLP -> L2Norm) -> z_dir (64d)"]

    PROJ --> PK["正交多分量对数核: gamma_d <z_dir, s_dir> - gamma_r(c) (e_i - s_e)^2 + psi(c) gamma_s <z_str, s_str>"]
    RAD --> PK
    STR --> PK

    PK --> PROTO["原型核 + 能量/切向残差读出 y_proto"]
    GAMMA --> LD["开关3 (bproto_hybrid_ld_readout): K=64 高斯分布头 y_LD (权重与 KL 随支持密度 rho_sup 自适应衰减)"]
    STR --> LD
    PROTO --> GATE["核置信度与支持密度门控融合: y_hat = (1 - w_LD) y_proto + w_LD y_LD"]
    LD --> GATE
```

### 3.2 四大核心正交模块数学与实现细节

1. **基座骨架与模块四（`use_batch_renorm: bool = True`）：尾批稳健复数批重归一化主干**
   - 保持 `Bridge A` 的 4 级双流复残差拓扑（`h1=16, h2=32, h3=64`，步幅 `(1,1) -> (2,2) -> (2,2) -> (1,2)`）与全局池化 `AdaptiveAvgPool2d((1, 1))`，输出非负模态响应 $\mathbf{h}_i \in \mathbb{R}_{+}^{128}$。
   - 当 `use_batch_renorm == False` 时，内部归一化层为标准 [`ComplexBatchNorm2d`](../scripts/network_training/neural/models/heads.py)。
   - 当 `use_batch_renorm == True` 时，替换为零额外可训练参数的 **`ComplexBatchRenorm2d`**（实部、虚部分别维护 `running_mean`、`running_var` 与步计数器 `num_batches_tracked`）：
     - `eval()` 模式与标准 `BatchNorm2d` 完全一致；
     - `train()` 模式在预热步数内从 $(r_{\max}=1.0, d_{\max}=0.0)$ 平滑线性放开至 $(r_{\max}=1.5, d_{\max}=0.5)$，按 $r = \operatorname{clamp}(\sigma_B / \sigma_{\text{ema}}, 1/r_{\max}, r_{\max})^{\text{detach}}$、$d = \operatorname{clamp}((\mu_B - \mu_{\text{ema}})/\sigma_{\text{ema}}, -d_{\max}, d_{\max})^{\text{detach}}$ 执行修正归一化 $\frac{x - \mu_B}{\sigma_B}\cdot r + d$（当 `batch_size < 2` 时安全直通运行统计量），彻底消除 `bs=16` 及尾批统计抖动对样本间声压尺度的破坏。

2. **模块一（`use_radial_clean: bool = True`）：干净支持集原型同步 + 径向声压衰减保真核**
   - **干净支持集同步（Clean-Support Refresh）**：
     - 训练前向时，查询分支对 `(x_depth, x_lag)` 施加 `_PhasePreservingFilterMix` 得到带梯度 $\mathbf{z}_{\text{dir},i}$；同时在 `with torch.no_grad():` 下冻结归一化运行统计更新（暂存并恢复或使用只读统计辅助前向），对**未增广干净 `(x_depth, x_lag)`** 计算干净原型向量 $\mathbf{z}_{\text{dir},i}^{\text{clean}}$（及对数能量 $u_i^{\text{clean}}$、条纹向量 $\mathbf{z}_{\text{str},i}^{\text{clean}}$）累加入 `state["pending_sum"]`，于 `on_epoch_end()` 执行确定性同步（首轮直接写入，后续保留率 `0.50`）。验证与测试阶段严格只读，绝不更新任何状态。
     - 当 `use_radial_clean == False` 时，回退为 `Bridge A` 逻辑（直接将增广后的 `z_dir.detach()` 累加入 `pending_sum`，保留率 `0.30`）。
   - **径向对数声压级核与残差补偿**：
     - 提取总声压级对数范数 $u_i = \frac{1}{2}\log\!\left(\frac{1}{128}\sum_{k=1}^{128} h_{i,k}^2 + 10^{-8}\right)$，训练期用干净特征以 `0.05` 动量维护 `running_u_mean` 与 `running_u_std`，标准化为径向能量坐标 $e_i = \frac{u_i - \mu_u}{\sigma_u + 10^{-4}}$ 并存入支持集缓冲 `state["radial_e"]`（`[N_sup, 1]`）。
     - 在核注意力对数空间叠加相干门控有界径向高斯惩罚：
       $$S_{\text{rad},ij} = -\gamma_{\text{rad}}(\mathbf{c}_{\text{ind},i}) \cdot \min\!\big((e_i - e_j)^2,\, 4.0\big), \qquad \gamma_{\text{rad}}(\mathbf{c}_{\text{ind},i}) = 2.0\,\sigma(\mathbf{w}_r^\top \mathbf{c}_{\text{ind},i} + b_r)$$
       （初始化 $b_r = -1.5$ 使初始径向权重温和约 `0.36`），并将局部能量差 $\Delta e_i = \operatorname{clamp}(e_i - \sum_j w_{ij} e_j, -2.5, 2.5)$ 作为额外标量特征拼入局部残差头输入，恢复窄带 `Q1 / Q5` 丢失的 $1/\sqrt{r}$ 距离锚定力。

3. **模块二（`use_striation_product: bool = True`）：相干保护幂律对比度校准 + Stage-1 双流条纹乘积核**
   - **无 `LayerNorm` 抵消的幂律对比度校准（Power-Law Contrast Calibration）**：
     - 对 $\mathbf{h}_i \in \mathbb{R}_{+}^{128}$ 计算逐样本变异系数 $v_i = \sigma_{h,i} / (\mu_{h,i} + 10^{-5})$，训练期无梯度更新 `running_cv`（初值 `0.60`，动量 `0.05`），训练前向保持恒等 $\tilde{\mathbf{h}}_i = \mathbf{h}_i$。
     - `eval()` 时计算高相干阻尼门 $\eta_i = 1 - 0.40\,\sigma(\mathbf{w}_\eta^\top \mathbf{c}_{\text{ind},i} + b_\eta)$ 与幂指数 $g_i = \operatorname{clamp}\!\big((v_{\text{run}} / (v_i + 10^{-5}))^{0.65\,\eta_i},\, 0.80,\, 1.45\big)$，执行**非线性幂律校准**：
       $$\tilde{\mathbf{h}}_i = \mu_{h,i} \cdot \left(\frac{\mathbf{h}_i + 10^{-6}}{\mu_{h,i} + 10^{-6}}\right)^{g_i}$$
       当 $g_i = 1$ 时严格还原 $\mathbf{h}_i$；当 $g_i > 1$ 时非线性拉大模态峰谷比且**不会被 `embed_proj` 首层 `LayerNorm` 代数抵消**。
   - **Stage-1 全频分辨率双流条纹乘积核**：
     - 取双流第 1 级（`stride=(1,1)`，完整保留频轴点数 $F$）输出 `z_early = complex_cat([z_d0, z_l0])`（共 `32` 个复通道），提取中心化对数能量谱、频轴 7 点平滑去趋势振荡 `mag_osc`、阵元维标准差及滞后 $\delta \in \{1, 2\}$ 跨频共轭相位内积（`7 * 32 = 224` 维频轴序列），送入 1 层轻量 `StriationConformerBlock`（`d_str = 48, num_heads = 4, ffn_dim = 64, conv_kernel = 5`）与注意力+均值双池化，经线性投影与 $L_2$ 归一化得到独立超球面条纹嵌入 $\mathbf{z}_{\text{str},i} \in \mathbb{S}^{47}$（同步维护 `state["str_embeds"]`）。
     - 在核对数空间以**正交乘积核**形式叠加（绝不污染 `z_dir` 主向量）：
       $$\operatorname{logits}_{ij} = \gamma_{\text{dir}} \langle \mathbf{z}_{\text{dir},i}, \mathbf{z}_{\text{dir},j} \rangle + S_{\text{rad},ij} + \psi(\mathbf{c}_{\text{ind},i})\,\gamma_{\text{str}} \langle \mathbf{z}_{\text{str},i}, \mathbf{z}_{\text{str},j} \rangle$$
       其中 $\psi(\mathbf{c}_{\text{ind},i}) = \sigma(\mathbf{w}_s^\top \mathbf{c}_{\text{ind},i} + b_s)$，$\gamma_{\text{str}} = \exp(\text{logit\_str\_scale}) \in [2.0, 40.0]$；训练期对 $\mathbf{z}_{\text{str}}$ 施加轻量独立批内序数对比 `0.05 * RnC(z_str)` 与连续原型探针监督 `0.04 * SmoothL1(y_str_nw, y)`。

4. **模块三（`use_hybrid_ld_readout: bool = True`）：支持度与核置信度自适应门控的 `Proto + LD` 协同双读出**
   - **零泄漏训练支持密度先验 $\rho_{\text{sup}}$**：
     - 在 `configure_training(train_labels, ...)` 中仅依据实际训练子集样本数 $N_{\text{train}}$ 计算固定缓冲标量：
       $$\rho_{\text{sup}} = \operatorname{clamp}\!\left(\frac{\log(\max(N_{\text{train}}, 1) / 85.0)}{\log(480.0 / 85.0)},\; 0.0,\; 1.0\right)$$
       因此：在 `100%`（$N_{\text{train}} \in [480, 640]$）下 $\rho_{\text{sup}} = 1.0$；在 `50%`（$241–321$）下 $\rho_{\text{sup}} \approx 0.60–0.77$；在 `25%`（$121–161$）下 $\rho_{\text{sup}} \approx 0.20–0.37$；**在 `12.5%`（$61–81 \le 85$）下 $\rho_{\text{sup}} \equiv 0.0$**！
   - **细粒度高斯标签分布分支与梯度隔离保护**：
     - 构建 `K = 64` 锚点（区间 `[-2.2, 2.2]`，$\sigma_{\text{LD}} = 0.12$）的 `GaussianLabelDistributionHead`，输入特征对主干施加**支持密度梯度缩放** $\mathbf{f}_{\text{LD}} = \rho_{\text{sup}}\,\mathbf{f} + (1 - \rho_{\text{sup}})\,\mathbf{f}^{\text{detach}}$（其中 $\mathbf{f}$ 为 `LayerNorm(tilde_h)` 与可选 `z_str` 特征），保证在 `12.5%` 极低样本下空桶分类头实现 **100% 零主干梯度污染**。
   - **核近邻置信度动态融合**：
     - 计算核注意力最大余弦相似度 $s_{\max,i}$ 与归一化熵 $\tilde{H}_i \in [0, 1]$，动态门控权重为：
       $$w_{\text{LD},i} = 0.70\,\rho_{\text{sup}} \cdot \sigma\!\big(\mathbf{w}_g^\top [s_{\max,i},\, 1 - \tilde{H}_i,\, \mathbf{c}_{\text{ind},i}] + b_g\big), \qquad \hat{y}_i = (1 - w_{\text{LD},i})\,\hat{y}_{\text{proto},i} + w_{\text{LD},i}\,\hat{y}_{\text{LD},i}$$
     - 当 `use_hybrid_ld_readout == False` 时，不构建 `LD` 分支，$\hat{y}_i \equiv \hat{y}_{\text{proto},i}$。

### 3.3 统一训练损失与配置类/CLI/TOML 参数契约

- **完整目标函数（`compute_loss`）**：
  $$\mathcal{L} = \operatorname{SmoothL1}(\hat{y}_{\text{km}}, y_{\text{km}}) + 0.25\,\operatorname{SmoothL1}(\hat{y}_{\text{NW,km}}, y_{\text{km}}) + 0.15\,\mathcal{L}_{\text{RnC}}(\mathbf{z}_{\text{dir}}, y) + \mathcal{L}_{\text{str}} + \mathcal{L}_{\text{LD}}$$
  - 当 `use_striation_product == True` 时，$\mathcal{L}_{\text{str}} = 0.04\,\operatorname{SmoothL1}(\hat{y}_{\text{str,NW,km}}, y_{\text{km}}) + 0.05\,\mathcal{L}_{\text{RnC}}(\mathbf{z}_{\text{str}}, y)$，否则为 `0`；
  - 当 `use_hybrid_ld_readout == True` 且 $\rho_{\text{sup}} > 0$ 时，$\mathcal{L}_{\text{LD}} = \rho_{\text{sup}}\big(0.12\,\mathcal{L}_{\text{KL}}(\mathbf{p}_{\text{LD}}, \mathbf{q}_y) + 0.10\,\operatorname{SmoothL1}(\hat{y}_{\text{LD,km}}, y_{\text{km}})\big)$，否则为 `0`；
  - 当 4 个开关全为 `False` 时，$\mathcal{L}$ 各项系数（`1.0 + 0.25 SmoothL1_NW + 0.15 InBatch_RnC`, `beta=0.5`, `rnc_temp=0.20`）与 `Bridge A` 完全相等。

- **配置类、CLI 与 TOML 字段统一命名表**：

| 机制维度 | 模型 Config 字段（`Rbd/ScmComplexBridgeProtoNetConfig`） | `neural/cli.py` 负向开关参数 | 工作流 TOML `[training]` 字段 | 默认值 |
| :--- | :--- | :--- | :--- | :---: |
| 干净原型同步 + 径向声压核 | `use_radial_clean: bool` | `--no-bproto-radial-clean` | `bproto_radial_clean` | `true` |
| 幂律对比度 + Stage-1 条纹乘积核 | `use_striation_product: bool` | `--no-bproto-striation-product` | `bproto_striation_product` | `true` |
| 支持密度自适应 `Proto+LD` 双读出 | `use_hybrid_ld_readout: bool` | `--no-bproto-hybrid-ld-readout` | `bproto_hybrid_ld_readout` | `true` |
| 尾批稳健复数批重归一化 `BatchRenorm` | `use_batch_renorm: bool` | `--no-bproto-batch-renorm` | `bproto_batch_renorm` | `true` |

---

## 4. 专题 06 预注册正式实验矩阵（共 270 组运行 / 216 份冻结 TOML）

专题 03/04/05 已落盘并核验全部基线与 **Bridge A** 共 `1,244` 个槽位，专题 06 无需重跑历史模型，所有新增预设统一生成于 `scripts/remote_workflow/presets/small_sample_generalization/topic06_bridge_sota/`：

| 分部与子目录 | 实验角色 | 模型与 `[training]` 覆盖项 | 象限 × 密度 × 种子 (`2026,2027,2028`) | TOML 数 | 运行数（槽位数） | 核心检验假说与科学目的 |
| :--- | :--- | :--- | :---: | :---: | :---: | :--- |
| **`Part A1`**<br>`main_bs64/` | `bs=64` 四档全密度主表 | `complex_BridgeProtoNet`<br>(`Full`: 4 开关全 `true`, `bs=64, epochs=100, lr=3e-4`) | `Q1–Q5` × `{100%, 50%, 25%, 12.5%}` × `3` | `48` | **`60`** | **H1（标准批全满贯检验）**：在标准 `bs=64` 下与历史全部 11 款神经/核基线同台比对综合总分与五门单科表现。 |
| **`Part A2`**<br>`main_bs16/` | `bs=16` 四档步数恢复主表 | `complex_BridgeProtoNet`<br>(`Full`: 4 开关全 `true`, `bs=16, predict_batch_size=64`) | `Q1–Q5` × `{100%, 50%, 25%, 12.5%}` × `3` | `48` | **`60`** | **H2（全密度批无关稳健性）**：检验 `ComplexBatchRenorm2d` 能否消除 `Bridge A` 在 `12.5% bs=16` 的 `+4.94 m` 退化并刷新全密度 SOTA 前沿。 |
| **`Part B`**<br>`ablation_loo/` | 四组件 LOO 正交因果消融 | `complex_BridgeProtoNet` (`bs=64`)：<br>1. `wo_radial_clean` (`bproto_radial_clean=false`)<br>2. `wo_striation_product` (`bproto_striation_product=false`)<br>3. `wo_hybrid_ld` (`bproto_hybrid_ld_readout=false`)<br>4. `wo_batch_renorm` (`bproto_batch_renorm=false`) | `4 变体` × `Q1–Q5` × `{100%, 12.5%}` × `3` | `96` | **`120`** | **H3（单科与全密度因果归因）**：逐一量化径向干净核对 `Q1/Q5`、条纹乘积核对 `Q2/Q4`、混合 `LD` 对 `100%` 上限的独立净贡献及 `Q3` 零回退验证。 |
| **`Part C`**<br>`renorm_factorial/` | `BatchRenorm × BatchSize` 正交析因 | `complex_BridgeProtoNet`<br>(`bproto_batch_renorm=false`, `bs=16`) | `Q1–Q5` × `{25%, 12.5%}` × `3` | `24` | **`30`** | **H4（尾批统计噪声机理闭环）**：与 `Part A1/A2/B` 在 `25%` 与 `12.5%` 闭合 `(BatchRenorm vs BatchNorm) × (bs=64 vs bs=16)` **`2×2` 正交析因表**（共 120 槽位对照）。 |
| **合计** | — | — | — | **`216`** | **`270`** | 叠加专题 03（`509`）、专题 04（`450`）与专题 05（`285`），跨专题同索引审计总规模达 **`1,514` 槽位**。 |

---

## 5. 执行实施清单（Step-by-Step Execution Checklist）

执行本任务书时，须先阅读 [`AGENTS.md`](../AGENTS.md) 与 [`extension-guide.md`](guides/network_training/extension-guide.md)，按 **Single-Writer 并行子线程规范**分 4 个阶段闭环推进：

### Phase 0：代码接入、单元测试与 Bridge A 退化恒等校验
1. **核心模型与单测（子线程 A 独占写入）**：
   - 实现 `scripts/network_training/neural/models/complex_bridge_proto_net.py` 与 `scripts/network_training/neural/tests/test_complex_bridge_proto_net.py`：
     - 验证 `Full` 模型参数量严格 `≤ 174,627`（`SCM`）/ `≤ 174,387`（`RBD`），且 `(False, False, False, False)` 全关变体参数量精确等于 `Bridge A`（`120,834` / `120,594`）；
     - 验证 16 种布尔开关组合前向/反传有限性、`RBD/SCM` 对称性、无 `_last*` 缓存属性、`state_dict` / `extra_state` 重载前后 `eval()` 逐元素一致（误差 `< 1e-6`），以及训练支持步绝不污染验证期缓冲区且干净原型同步不篡改 `BatchNorm/BatchRenorm` 运行统计。
2. **预设生成与 `1,514` 槽位汇总审计器（子线程 B 独占写入）**：
   - 生成 `scripts/remote_workflow/presets/small_sample_generalization/topic06_bridge_sota/` 下的 `216` 份冻结 TOML 与 `README.md`；
   - 实现纯标准库汇总与门禁脚本 `scripts/remote_workflow/topic06_bridge_sota_summary.py` 及单测 `scripts/remote_workflow/tests/test_topic06_bridge_sota_summary.py`（自动聚合历史 `1,244` 槽位与新增 `270` 槽位，输出全密度总表、单科排行榜、四组件 LOO 消融表、`BatchRenorm × BatchSize` `2×2` 析因表与距离分段偏置分解表）。
3. **注册表、CLI、远程工作流与 `quick` 静态校验同步（主线程统筹）**：
   - 同步更新 `catalog.py`、`configs.py`、`model.py`、`native_data.py`、`cli.py`、`training.py`、`remote_workflow/config.py`、`remote_workflow/worker.py` 与 `remote_workflow/validation/quick.py`（槽位断言更新为 `RBD: 16 → 17`、`SCM: 20 → 21`）。

### Phase 0.5：仅基于验证集的 `haiqin` 先导稳定性与单科护栏校准（严禁接触测试集）
- 在远端 `haiqin` 冻结 `uv` 环境上，仅调用 `neural/main.py train`（不运行 `predict`，不读取任何留出 `test` HDF5）在代表性试金石 `Q2 / Q3 / Q4 / Q5 × {100%, 12.5%} × seed=2026` 上核查训练收敛曲线与 `periodic_blocked` 验证集 `best_rmse_km` / `val_mae_km`：
  1. 确认 `Q3` 验证误差相较 `(F,F,F,F)` 无异常退化；
  2. 确认 `ComplexBatchRenorm2d` 在 `12.5% bs=16` 下训练损失与验证 RMSE 平稳收敛；
  3. 若验证集暴露出超参尺度失衡（如 $\gamma_{\text{rad}}$ 或 $\gamma_{\text{str}}$ 初值过大），仅依据验证集修复完成后，执行正式门禁：
     ```bash
     ./scripts/run.sh base_pack validate --suite quick
     ./scripts/run.sh base_pack validate --suite smoke
     ```
     两个门禁全部 `PASS` 后**立即冻结工作树源码（锁定唯一 `source_sha256`）**，此后进入正式实验阶段严禁再修改任何受跟踪业务代码。

### Phase 1–2：远端 `haiqin` 270 组正式实验派发与 `1,514` 槽位闭环审计
- 在同一冻结 `source_sha256` 下按 `Part A1 (60) → Part A2 (60) → Part B (120) → Part C (30)` 调度全部 `270` 组任务，拉取产物至本地 `output/data/<run_id>/`，运行 `topic06_bridge_sota_summary.py` 完成 `1,514` 槽位一致性与科学指标核验并落盘至 `output/data/topic06-bridge-sota-summary/`。

### Phase 3：出版级 300-DPI 图件、专题 06 报告与全仓文档同步
1. 在 `haiqin` 生成并视觉核验 4 幅 300-DPI 诊断图件落盘至 `doc/report/figures/`（同步 `output/figure/topic06-bridge-sota-summary/`）：
   - `topic06-sota-degradation-and-radar-q1-q5.png`（四档全密度退化曲线 + `Q1–Q5` 五门单科 SOTA 雷达/柱状对照）；
   - `topic06-bproto-loo-and-renorm-factorial.png`（四组件 LOO 因果效应 + `BatchRenorm × BatchSize` `2×2` 析因交互图）；
   - `topic06-bias-variance-and-pareto.png`（正交偏置–方差分解对比 + 参数量–全量精度–`12.5%` 精度 Pareto 前沿）；
   - `topic06-trajectories-all-quadrants.png`（代表性象限测试集连续测距轨迹对比）。
2. 撰写正式报告 [`doc/report/06-bridge-proto-sota-report.md`](report/06-bridge-proto-sota-report.md)，更新本任务书顶部归档状态，并同步更新 `AGENTS.md`、`README.md`、`doc/README.md`、`doc/project-progress.md`、`doc/report/README.md`、`doc/guides/network_training/{neural-models,neural-cli,extension-guide}.md`、`doc/guides/remote_workflow/{workflow-config,run-and-validate}.md` 与 `output/data/README.md`，通过全量相对链接检查与 `git status` 白名单审计。
