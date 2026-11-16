# `ComplexBridgeProtoNet` 架构理论与数学原理总览

> **定位与契约**：本目录（`doc/theorys/`）系统阐述 SwellEx-96 垂直线列阵（VLA）小样本跨 CPA 被动测距 SOTA 架构 [`ComplexBridgeProtoNet`](../../scripts/network_training/neural/models/complex_bridge_proto_net.py)（注册名 `complex_BridgeProtoNet`，归属 `TOPIC06_NEURAL_MODELS`）的物理建模、数学推导、源码逐行实现与原论文差异边界。  
> **核心源码**：[`complex_bridge_proto_net.py`](../../scripts/network_training/neural/models/complex_bridge_proto_net.py)、[`heads.py`](../../scripts/network_training/neural/models/heads.py)、[`configs.py`](../../scripts/network_training/neural/models/configs.py)、[`input_contract.py`](../../scripts/data_processing/input_contract.py)、[`training.py`](../../scripts/network_training/neural/training.py)、[`training_utils.py`](../../scripts/network_training/neural/training_utils.py)  
> **实证与审计基准**：[专题六正式实验报告](../report/06-bridge-proto-sota-report.md)（1,514 槽跨专题统一审计账本）、[`diagnostics.json`](../../output/data/topic06-bridge-sota-summary/diagnostics.json)、[`bproto_ablation.md`](../../output/data/topic06-bridge-sota-summary/bproto_ablation.md)、[架构参考论文索引](../papers_reference/architecture_papers/README.md)

> [!NOTE]
> **架构原创性与物理命名边界**：`ComplexBridgeProtoNet` 是面向浅海垂直阵跨 CPA 测距任务的**项目组合设计架构**，以专题四/五验证的 `Bridge A`（[`AudioProtoKernelNet`](../../scripts/network_training/neural/models/audio_proto_kernel_net.py) `proto_bc_backbone=False`）为严格位级退化特例，在其上正交挂载四项可独立关闭的机制，并非任何单一外部论文的 1:1 复现。文档中的物理组件命名反映工程设计动机，不构成未经跨海区/跨事件实验认证的物理不变量证明。

---

## 1. 端到端数据流架构图与模块级参数分解

### 1.1 端到端前向、支撑刷新与损失流图

```mermaid
flowchart TD
    X["输入复张量 X [B, 2, S, F] (SCM S=231 / RBD S=21, DATASET_INPUT_NORM=False)"] --> Stem["01: 双流物理坐标前端 ScmDualStreamStem / RbdDualStreamStem"]
    Stem --> RawStreams["原始双流 (x_depth_raw [B, 2C_d, 21, F], x_lag_raw [B, 4, 21, F])"]

    RawStreams --> FM["03: 训练期查询侧 _PhasePreservingFilterMix (4节点FA + 对数包络MixStyle, 限幅 [0.35, 2.85])"]
    RawStreams -. "开关1 use_radial_clean (训练期 no_grad)" .-> CleanBranch["04 & 06: _preserve_norm_stats() 冻结BN/BRN统计 -> 干净原型 (z_sup, e_sup, z_str_sup) & (mu_u, std_u)"]

    FM --> Coh["01 & 05: 无梯度 3维相干指示向量 _coherence_indicators -> c_ind [B, 3]"]
    FM --> ResNet["02 & 04: 双流 4阶段多尺度复残差干流 (3x3 + 1x5 + 1x1, 1/sqrt(3), ComplexModReLU; 开关4切换 _ComplexBatchRenorm2d)"]

    ResNet -- "Stage-1 全频复特征 z_early [B, 32, 21, F]" --> StriBranch{"开关2: use_striation_product"}
    ResNet -- "Stage-4 末端模长全局池化" --> ModalPool["02: AdaptiveAvgPool2d(1,1) -> h_raw [B, 64] & 对数声压 u -> e_q"]

    ModalPool --> Calib{"开关2: 评估期幂律校准"}
    Calib -- "True (eval)" --> Hcal["05: h_cal = mu_h * (h_raw / mu_h)^g_i"]
    Calib -- "False / train" --> Hraw["h_cal = h_raw"]
    Hcal --> EmbedProj["02 & 06: embed_proj -> z_dir [B, 64] (L2归一化)"]
    Hraw --> EmbedProj

    StriBranch -- "True" --> StriConf["05: 7组差频统计 [B, F, 112] -> 1层无位置编码 Conformer (d_str=48, k=5, GN) -> z_str [B, 48]"]
    StriBranch -- "False" --> SkipStri["无条纹支路"]

    EmbedProj --> KernelAttn["05 & 06: 对数空间正交乘积核 + 径向惩罚 logits = scale*<z_dir,s_z> - gamma_rad*min((e_q-s_e)^2,4) + psi*gamma_str*<z_str,s_str>"]
    StriConf --> KernelAttn
    CleanBranch -. "on_epoch_end EMA (0.50 / 0.30)" .-> SupportMem["06: 训练支持集记忆库 (embeds, radial_e, str_embeds, LOO掩码, 75%子采样)"]
    SupportMem --> KernelAttn

    KernelAttn --> ProtoReadout["06: y_nw + 0.60*tanh(residual_head([h_cal, z_dir - z_ctx, delta_e])) -> y_proto [B, 1]"]
    ProtoReadout --> HybridGate{"开关3: use_hybrid_ld_readout"}

    HybridGate -- "True" --> LDHead["07: rho_sup 直通缩放 f_scaled -> K=64 高斯LD头 -> y_ld_norm & 5维置信度门控 w_ld"]
    StriConf --> LDHead
    LDHead --> FinalPred["07: 混合预测 y_norm = (1 - w_ld)*y_proto + w_ld*y_ld_norm"]
    HybridGate -- "False" --> ProtoOnly["y_norm = y_proto"]

    FinalPred --> Loss["06 & 07: compute_loss 物理km空间 7项联合损失 (SmoothL1 + 0.25 NW + 0.15 RnC + Str + rho_sup*LD)"]
    ProtoOnly --> Loss
```

### 1.2 模块级可训练参数量精确分解（默认 `base_channels = 16`）

以 SwellEx-96 基准 `SCM`（$P=231$）与 `RBD`（$E=21$）为例，全部模块参数量与 [`diagnostics.json`](../../output/data/topic06-bridge-sota-summary/diagnostics.json) 逐个参数对齐：

| 归属模块与理论文档 | 源码组件（默认 `c = 16`） | `SCM` 参数量 | `RBD` 参数量 | 所属开关 / 退化定位 |
| :--- | :--- | ---: | ---: | :--- |
| **前端与增广**（[01](01-dual-stream-physical-stem.md), [03](03-phase-preserving-filter-mix-augmentation.md)） | `ScmDualStreamStem` / `RbdDualStreamStem` + `_PhasePreservingFilterMix` | `0` | `0` | 固定共享前端与无参增广 |
| **双流复残差干流**（[02](02-complex-multiscale-residual-backbone.md), [04](04-batch-renormalization-and-clean-stats.md)） | `depth_backbone`（`52,264` / `52,024`）+ `lag_backbone`（`51,544`） | `103,808` | `103,568` | `Bridge A` 基座（开关 4 仅切换归一化算法，`+0` 参数） |
| **方向投影与核尺度**（[06](06-prototype-kernel-radial-and-rnc-loss.md)） | `embed_proj`（`8,448`）+ `logit_scale`（`1`） | `8,449` | `8,449` | `Bridge A` 基座 |
| **基础局部残差头**（[06](06-prototype-kernel-radial-and-rnc-loss.md)） | `residual_head`（`128 -> 64 -> 1` 基座部分） | `8,577` | `8,577` | `Bridge A` 基座 |
| **退化基座小计 `(F,F,F,F)`** | **等价于 `Bridge A`（`AudioProtoKernelNet`, `wo_bc_backbone`）** | **`120,834`** | **`120,594`** | **全关退化基准（`SCM - RBD = 240`）** |
| **模块一增量**（[06](06-prototype-kernel-radial-and-rnc-loss.md)） | `radial_gate`（`4`）+ `residual_head` 首层增扩至 `129` 维（`+66`） | `+70` | `+70` | `use_radial_clean`（开关 1） |
| **模块二增量**（[05](05-striation-conformer-and-contrast-calibration.md)） | `seq_proj`（`5,472`）+ `conformer`（`26,928`）+ `attn_pool`（`801`）+ `str_proj`（`2,352`）+ `psi_gate`（`4`）+ `logit_str_scale`（`1`） | `+35,558` | `+35,558` | `use_striation_product`（开关 2） |
| **模块三增量**（[07](07-hybrid-label-distribution-readout.md)） | `ld_feat_norm`（`224`）+ `ld_mlp`（`7,232`）+ `ld_head`（`4,160`）+ `ld_gate`（`6`）（含与模块二耦合的 `64->112` 扩维 `+3,168`） | `+11,622` | `+11,622` | `use_hybrid_ld_readout`（开关 3；若 `SP=False` 则为 `+8,454`） |
| **全网合计 `(T,T,T,T)`** | **`ComplexBridgeProtoNet` (`Full`)** | **`168,084`** | **`167,844`** | **较 `ComplexFreqConformerLD`（`174,627`/`174,387`）少 `6,543`（`-3.75%`）** |

---

## 2. `01`–`07` 理论文档导航与源码锚点速查

| 编号与文档 | 核心覆盖机制与关键公式 | 核验源码路径与精确行号锚点 |
| :--- | :--- | :--- |
| **[01. 双流物理坐标前端](01-dual-stream-physical-stem.md)** | 上三角列主序映射 `elements_from_pairs` / `build_pair_map`；无偏 Toeplitz 滞后 `build_lag_tables`；保相平方根压缩 `complex_sqrt_compress`；双流 `x_depth`（`5`/`4` 复通道）与 `x_lag`（`2` 复通道）；无梯度 3 维相干指示 `c_ind` | [`input_contract.py#L7-L98`](../../scripts/data_processing/input_contract.py#L7-L98)、[`heads.py#L16-L77`](../../scripts/network_training/neural/models/heads.py#L16-L77)、[`heads.py#L176-L284`](../../scripts/network_training/neural/models/heads.py#L176-L284)、[`complex_bridge_proto_net.py#L356, L713-L748`](../../scripts/network_training/neural/models/complex_bridge_proto_net.py#L713-L748) |
| **[02. 复值多尺度残差主干](02-complex-multiscale-residual-backbone.md)** | Channel-split 复拼接 `complex_cat`；复卷积 `ComplexConv2d`（`50%` 参数效率）；保相 `ComplexModReLU`；`_BridgeComplexResBlock` 三分支（`3x3 + 1x5 + 1x1` 与 $1/\sqrt{3}$ 缩放）；4 阶段金字塔 `8->16->32->32`（`RF_h=17 < 21`, `RF_w=33`）与末端 `AdaptiveAvgPool2d((1,1))` 提取 $h_{\text{raw}}$ | [`heads.py#L56-L174`](../../scripts/network_training/neural/models/heads.py#L56-L174)、[`heads.py#L286-L295`](../../scripts/network_training/neural/models/heads.py#L286-L295)、[`complex_bridge_proto_net.py#L203-L272`](../../scripts/network_training/neural/models/complex_bridge_proto_net.py#L203-L272)、[`#L444-L450`](../../scripts/network_training/neural/models/complex_bridge_proto_net.py#L444-L450)、[`#L750-L753`](../../scripts/network_training/neural/models/complex_bridge_proto_net.py#L750-L753)、[`#L822-L830`](../../scripts/network_training/neural/models/complex_bridge_proto_net.py#L822-L830) |
| **[03. 保相频带包络混合增广](03-phase-preserving-filter-mix-augmentation.md)** | `_PhasePreservingFilterMix`：4 节点零均值分段线性 FilterAugment（`db_range=3.5`）+ 沿频轴对数 RMS 包络 Freq-MixStyle（`max_mix_lam=0.35`, `max_delta_log=0.80`）+ 联合增益限幅 `[0.35, 2.85]`；单频/跨阵元零相位畸变及 `spatial_coh` 不变性证明 | [`complex_bridge_proto_net.py#L55-L120`](../../scripts/network_training/neural/models/complex_bridge_proto_net.py#L55-L120)、[`#L443`](../../scripts/network_training/neural/models/complex_bridge_proto_net.py#L443)、[`#L894-L930`](../../scripts/network_training/neural/models/complex_bridge_proto_net.py#L894-L930)；对照 [`audio_proto_kernel_net.py#L55-L120`](../../scripts/network_training/neural/models/audio_proto_kernel_net.py#L55-L120)、[`audio_filter_mix_net.py#L108-L181`](../../scripts/network_training/neural/models/audio_filter_mix_net.py#L108-L181) |
| **[04. 尾批/小批批重归一化与干净统计隔离](04-batch-renormalization-and-clean-stats.md)** | `_RealBatchRenorm2d` / `_ComplexBatchRenorm2d`（24 复 / 48 实实例，零额外参数）；`warmup_steps=200` 线性放开 $(r_{\max}, d_{\max}) \in [1.0,1.5]\times[0.0,0.5]$；`B<2` 回退；`_preserve_norm_stats()` 冻结统计与单步 `+1` 计数器隔离 | [`complex_bridge_proto_net.py#L122-L201`](../../scripts/network_training/neural/models/complex_bridge_proto_net.py#L122-L201)、[`#L618-L669`](../../scripts/network_training/neural/models/complex_bridge_proto_net.py#L618-L669)、[`#L901-L940`](../../scripts/network_training/neural/models/complex_bridge_proto_net.py#L901-L940)、[`heads.py#L95-L105`](../../scripts/network_training/neural/models/heads.py#L95-L105)、[`training.py#L274-L282`](../../scripts/network_training/neural/training.py#L274-L282)、[`test_complex_bridge_proto_net.py#L388-L459`](../../scripts/network_training/neural/tests/test_complex_bridge_proto_net.py#L388-L459) |
| **[05. 幂律对比度校准与条纹乘积核](05-striation-conformer-and-contrast-calibration.md)** | `LayerNorm(64)` 对线性对比度拉伸的代数抵消证明；评估期相干度阻尼幂律校准 $h_{\text{cal}}$；Stage-1 全频 7 组跨频/共轭差频（$\delta\in\{1,2\}$）干涉统计；1 层无位置编码 `_StriationConformerBlock`（`GN(4,48), k=5`）；对数空间乘积核 $\psi\gamma_{\text{str}}\langle z_{\text{str}}, s_{\text{str}}\rangle$ | [`complex_bridge_proto_net.py#L275-L350`](../../scripts/network_training/neural/models/complex_bridge_proto_net.py#L275-L350)、[`#L475-L508`](../../scripts/network_training/neural/models/complex_bridge_proto_net.py#L475-L508)、[`#L755-L868`](../../scripts/network_training/neural/models/complex_bridge_proto_net.py#L755-L868)、[`#L999-L1020`](../../scripts/network_training/neural/models/complex_bridge_proto_net.py#L999-L1020)、[`#L1302-L1310`](../../scripts/network_training/neural/models/complex_bridge_proto_net.py#L1302-L1310) |
| **[06. 原型记忆库、径向核与 RnC 损失](06-prototype-kernel-radial-and-rnc-loss.md)** | `configure_training` 严格分区排序；`memory_subsample_ratio=0.75` 与 LOO 自匹配屏蔽；`on_epoch_end` 轮末 EMA（`0.50`/`0.30`）；标准化对数声压径向坐标 $e_i$ 与惩罚 $-\gamma_{\text{rad}}\min((e_i-s_{e,j})^2,4)$；有界局部残差 `0.60*tanh(...)`；批内无尺度 `_inbatch_rnc_loss` | [`complex_bridge_proto_net.py#L552-L616`](../../scripts/network_training/neural/models/complex_bridge_proto_net.py#L552-L616)、[`#L809-L812`](../../scripts/network_training/neural/models/complex_bridge_proto_net.py#L809-L812)、[`#L970-L1037`](../../scripts/network_training/neural/models/complex_bridge_proto_net.py#L970-L1037)、[`#L1073-L1483`](../../scripts/network_training/neural/models/complex_bridge_proto_net.py#L1073-L1483)、[`heads.py#L317-L349`](../../scripts/network_training/neural/models/heads.py#L317-L349) |
| **[07. 混合标签分布读出与 7 项联合损失](07-hybrid-label-distribution-readout.md)** | 支持集密度先验 $\rho_{\text{sup}}$（`N<=85` 归零、`N>=480` 饱和）；直通梯度缩放 $f_{\text{scaled}}$；$K=64$ `GaussianLabelDistributionHead`（`[-2.2, 2.2]`, `sigma=0.12`）；5 维核置信度门控 $w_{\text{ld}}$；物理 `km` 空间 7 项 `compute_loss` 与四开关 16 组合/LOO 消融总表 | [`complex_bridge_proto_net.py#L359-L368`](../../scripts/network_training/neural/models/complex_bridge_proto_net.py#L359-L368)、[`#L510-L550`](../../scripts/network_training/neural/models/complex_bridge_proto_net.py#L510-L550)、[`#L1038-L1071`](../../scripts/network_training/neural/models/complex_bridge_proto_net.py#L1038-L1071)、[`#L1245-L1320`](../../scripts/network_training/neural/models/complex_bridge_proto_net.py#L1245-L1320)、[`heads.py#L352-L400`](../../scripts/network_training/neural/models/heads.py#L352-L400)、[`configs.py#L271-L292`](../../scripts/network_training/neural/models/configs.py#L271-L292)、[`training_utils.py#L99-L112`](../../scripts/network_training/neural/training_utils.py#L99-L112) |

---

## 3. 跨文档全局符号与张量维度统一表

为保证跨 `01`–`07` 文档的数学推导无缝衔接，表 3-1 统一固定全部核心符号的物理含义、值域及张量维度（SwellEx-96 基准：$E=21$，$P=231$，$F \in \{22, 64\}$，$c=16$）：

| 符号 | 源码变量 / 属性名 | 张量形状 / 值域 | 物理与数学定义（跨文档唯一口径） | 定义所在文档 |
| :--- | :--- | :---: | :--- | :---: |
| $X$ | `features` | `[B, 2, S, F]` | 原始复数输入张量（`SCM` $S=231$，`RBD` $S=21$；通道 `[Re, Im]`，`DATASET_INPUT_NORM=False`） | [01](01-dual-stream-physical-stem.md) |
| $x_{\text{depth}}$ | `x_depth_raw` / `x_depth_q` | `[B, 2C_d, 21, F]` | 深度–频率物理流（`SCM`: $C_d=5$ 偏移 `(0,1,2,4,8)`；`RBD`: $C_d=4$ 波场加 `(1,2,4)`） | [01](01-dual-stream-physical-stem.md), [03](03-phase-preserving-filter-mix-augmentation.md) |
| $x_{\text{lag}}$ | `x_lag_raw` / `x_lag_q` | `[B, 4, 21, F]` | Toeplitz 空间滞后流（`C_l=2` 复通道：`[lag_r, lag_sr, lag_i, lag_si]`） | [01](01-dual-stream-physical-stem.md), [03](03-phase-preserving-filter-mix-augmentation.md) |
| $g_{\text{d}}, g_{\text{l}}$ | `gain_d`, `gain_l` | `[B, 1, 1, F]`, $[0.35, 2.85]$ | `_PhasePreservingFilterMix` 训练查询通路实值正谱包络乘性增益（零相位畸变） | [03](03-phase-preserving-filter-mix-augmentation.md) |
| $c_{\text{ind}}$ | `c_ind` | `[B, 3]` | 滞后流首通道提取的无梯度三维相干指示向量 `[log_energy, spatial_coh, freq_coh]` | [01](01-dual-stream-physical-stem.md), [05](05-striation-conformer-and-contrast-calibration.md) |
| $r_c, d_c$ | `r`, `d` | `[C]`, $[1/1.5, 1.5] \times [-0.5, 0.5]$ | `_RealBatchRenorm2d` 在 `warmup_steps=200` 线性预热下的批重归一化截断校正因子 | [04](04-batch-renormalization-and-clean-stats.md) |
| $z_{\text{early}}$ | `z_early` (`complex_cat([z_d0, z_l0])`) | `[B, 32, 21, F]` | 双流 Stage-1（`stride=(1,1)`，`100%` 频率分辨率）`16` 复通道特征 | [02](02-complex-multiscale-residual-backbone.md), [05](05-striation-conformer-and-contrast-calibration.md) |
| $h_{\text{raw}}$ | `h_raw` | `[B, 64]`, $\mathbb{R}_{>0}^{B\times 64}$ | 双流 Stage-4 复特征逐点求模长并经 `AdaptiveAvgPool2d((1,1))` 聚合的非负模态向量 | [02](02-complex-multiscale-residual-backbone.md), [05](05-striation-conformer-and-contrast-calibration.md) |
| $v_{\text{cur}}, v_{\text{run}}$ | `v_cur`, `running_cv` | `[B, 1]` / 标量 | 样本通道变异系数 $\sigma_h / (\mu_h + 10^{-5})$ 及其训练查询态滑动均值（初值 `0.60`） | [05](05-striation-conformer-and-contrast-calibration.md) |
| $h_{\text{cal}}$ | `h_cal` | `[B, 64]`, $\mathbb{R}_{\ge 0}^{B\times 64}$ | 评估期经相干阻尼 $\eta_i$ 幂律校准 $\mu_h((h_{\text{raw}}+10^{-6})/(\mu_h+10^{-6}))^{g_i}$ 后的模态向量 | [05](05-striation-conformer-and-contrast-calibration.md) |
| $z_{\text{dir}}$ | `z_dir` | `[B, 64]`, $\mathbb{S}^{63}$ | `embed_proj(h_cal)` 经 $\ell_2$ 归一化后的主干方向原型嵌入 | [02](02-complex-multiscale-residual-backbone.md), [06](06-prototype-kernel-radial-and-rnc-loss.md) |
| $u_i, e_i$ | `u`, `e_q` / `e_clean` | `[B, 1]`, $e_i \in [-4.0, 4.0]$ | 标量对数声压级 $u = \frac{1}{2}\ln(\text{mean}(h_{\text{raw}}^2)+10^{-8})$ 及其干净统计标准化有界径向坐标 | [06](06-prototype-kernel-radial-and-rnc-loss.md) |
| $z_{\text{str}}$ | `z_str` | `[B, 48]`, $\mathbb{S}^{47}$ | 7 组跨频/共轭差频统计经 1 层无位置编码 `_StriationConformerBlock` 编码的 $\ell_2$ 条纹嵌入 | [05](05-striation-conformer-and-contrast-calibration.md) |
| $\gamma_{\text{dir}}, \gamma_{\text{rad}}, \psi, \gamma_{\text{str}}$ | `scale`, `gamma_rad`, `psi`, `gamma_str` | 标量 / `[B, 1]` | 方向核逆温度 $[2,50]$、相干径向核权重 $(0,2)$、条纹相干门控 $(0,1)$、条纹核逆温度 $[2,40]$ | [05](05-striation-conformer-and-contrast-calibration.md), [06](06-prototype-kernel-radial-and-rnc-loss.md) |
| $\hat{y}_{\text{nw}}, \hat{y}_{\text{proto}}$ | `y_nw`, `y_proto` | `[B, 1]`（归一化单位） | 纯核注意力插值预测及叠加有界局部残差 $0.60\tanh(\cdot)$ 后的原型分支预测 | [06](06-prototype-kernel-radial-and-rnc-loss.md) |
| $\rho_{\text{sup}}$ | `rho_sup` | 标量 $\in [0, 1]$ | 支持集密度先验 $\operatorname{clip}(\ln(\max(N_{\text{train}},1)/85)/\ln(480/85), 0, 1)$ | [07](07-hybrid-label-distribution-readout.md) |
| $s_{\max}, H_{\text{norm}}, w_{\text{ld}}$ | `s_max`, `h_norm`, `w_ld` | `[B, 1]`, $w_{\text{ld}} \in [0, 0.70\rho_{\text{sup}}]$ | 最高支持方向相似度、归一化核注意力香农熵及 5 维门控输出混合分布读出权重 | [07](07-hybrid-label-distribution-readout.md) |
| $\hat{y}_{\text{ld,norm}}, \hat{y}_{\text{norm}}$ | `y_ld_norm`, `pred_norm` | `[B, 1]`（归一化单位） | $K=64$ 高斯锚点期望预测与最终凸组合输出（经 $\sigma_y\cdot + \mu_y$ 映射至物理距离 `km`） | [07](07-hybrid-label-distribution-readout.md) |

---

## 4. 四大布尔消融开关联动总表与核心实证边界

### 4.1 四开关正交配置与联动矩阵

四个开关在 [`configs.py#L271-L292`](../../scripts/network_training/neural/models/configs.py#L271-L292) 中独立声明（全 `True` 为默认完整构型；全 `False` 严格位级退化至 `Bridge A`，误差 `< 1e-6`；全 $2^4 = 16$ 种组合均通过 [`test_complex_bridge_proto_net.py#L274-L362`](../../scripts/network_training/neural/tests/test_complex_bridge_proto_net.py#L274-L362) 校验）：

| 配置开关 / CLI 剥离参数 | 开关控制核心模块 | 联合损失 / EMA 联动 | `100%` LOO $\Delta\text{MAE}_{\text{vs Full}}$ (`SCM Q1–Q4`) | `12.5%` LOO / 析因实证效应 (`bs=64` & `bs=16`) |
| :--- | :--- | :--- | :---: | :--- |
| **`bproto_radial_clean`**<br>`--no-bproto-radial-clean` | `_preserve_norm_stats()` 干净原型通道、标准化径向坐标 $e_i$、核惩罚 $-\gamma_{\text{rad}}\min((e_i-s_{e,j})^2,4)$ 与 $\Delta e_i$ | `on_epoch_end` EMA 权重从 `0.30` 切换为 `0.50`；其余损失项权重不变 | `-0.24 ± 2.79 m`<br>（`Q1` 有益 `+3.69 m`，`Q3/Q4` 轻微负偏移） | **`-2.61 ± 1.34 m`**（剥离后 **`90.44 ± 5.76 m`**，在 `Q4 @ 12.5%` 改善 `-9.36 m`） |
| **`bproto_striation_product`**<br>`--no-bproto-striation-product` | 评估期幂律对比度校准 + Stage-1 全频 7 组统计 + 1 层 Conformer + 对数乘积核 | 启闭项 `(4)` `0.04 * StrNW` 与项 `(5)` `0.05 * StrRnC`；联动 `ld_in_dim` (`112 <-> 64`) | **`+10.27 ± 0.49 m`**<br>（`Q4 +22.87 m`, `Q3 +15.70 m`） | **`+4.02 ± 2.06 m`**（`Q3 +10.34 m`, `Q4 +7.43 m`；唯 `Q5` 边界 `-8.42 m`） |
| **`bproto_hybrid_ld_readout`**<br>`--no-bproto-hybrid-ld-readout` | $\rho_{\text{sup}}$ 直通缩放 + `ld_mlp` + $K=64$ 高斯头 + 5 维门控 $w_{\text{ld}}$ | 启闭项 `(6)` `0.12*rho_sup*KL` 与项 `(7)` `0.10*rho_sup*LD_L1` | **`+5.56 ± 0.83 m`**<br>（`All Q1–Q5` `+5.32 m`，五象限全正） | $\rho_{\text{sup}}=0.0$ 数学静默（仅 `+2.43 m` 随机种子流波动） |
| **`bproto_batch_renorm`**<br>`--no-bproto-batch-renorm` | 24 个 `_ComplexBatchRenorm2d`（`200` 步预热）vs `ComplexBatchNorm2d` | 零额外参数、损失函数形式不变 | `+0.74 ± 0.80 m` | `bs=64` 改善 **`+2.22 ± 2.94 m`**；`bs=16` **全五象限一致净增益 `-2.93 m`** (`I = -0.72 m`) |

### 4.2 专题 06 核心成果与科学解释边界索引

- **全密度 SOTA 主曲线（`BProto_Full_bs16`, `168.1k` / `167.8k` 参数）**：在 `SCM Q1–Q4` 四档密度分别取得 **`80.17 ± 0.66 m`（`100%` #1）**、**`80.55 ± 1.82 m`（`50%` #1）**、**`86.72 ± 2.52 m`（`25%` #1）** 与 **`92.05 ± 2.88 m`（`12.5%` #2）**（`All Q1–Q5`: `83.22 / 83.50 / 89.96 / 95.99 m`）；其中宽带反向 `Q4` 四档全满贯（`53.10 / 59.99 / 68.62 / 73.51 m`），宽带正向 `Q3` 前三档夺冠（`70.17 / 67.68 / 72.64 m`）且 `12.5%` 达 `79.38 m`（距 #1 仅 `0.36 m`），彻底根除专题五 `Q3` 崩溃。
- **四项诚实性科学边界**（详见[专题六报告第 4.2, 5.1, 7.3 节](../report/06-bridge-proto-sota-report.md#73-科学解释边界与诚实性约束)）：
  1. **事件内跨 CPA 外推边界**：全部 1,514 槽实测基于 SwellEx-96 `S5` 航段内 `before_cpa <-> after_cpa` 切分，不直接等同于跨独立海试事件（如 `S5 -> S59`）零样本泛化；
  2. **`12.5%` 主曲线与 LOO 变体严格区分**：在 `SCM Q1–Q4 @ 12.5%` 上，`BProto_Full_bs16`（`92.05 ± 2.88 m`）将 `Bridge A`（`±8.78 m`）方差压缩 `3.05×` 且大幅击败同批 `Bridge A bs=16`（`96.65 m`），而超越 `Bridge A bs=64` 均值至 **`90.44 ± 5.76 m`** 的是剥离 `RadialClean` 的 LOO 变体 `bproto_wo_radial_clean (bs=64)`；
  3. **`RadialClean` 在 `Q4 @ 12.5%` 的声级偏移过约束**：保留绝对对数声压级在无背景声级校准的跨 CPA 极稀疏宽带反向工况下会误判声级差；
  4. **`StriationProduct` 在 `Q5 @ 12.5%` 的过参数化边界**：波束域 `21` 阵元×`22` 离散窄带频点、`N=81` 极低样本下，`35.6k` 条纹 Conformer 参数呈轻微过参数化（`114.00 m`，剥离即回 `105.57 m`）。

---

## 5. 完整参考文献总映射表

本目录严格区分**已下载并逐页核验的 16 篇本地 PDF**（全部位于 `doc/papers_reference/architecture_papers/`）与**未附本地 PDF 的 5 篇补充/经典文献**（严禁编造未见页码或公式号）。

### 5.1 本地 PDF 已核验文献（16 篇，100% 覆盖 `architecture_papers/`）

| 参考文献 | 本地 PDF 链接 | 核验章节 / 页码 / 公式范围 | 对应理论文档 |
| :--- | :--- | :--- | :---: |
| **Niu, Reeves, & Gerstoft (2017)**, *JASA* 142(3), 1176–1188 | [Source localization in an ocean waveguide using supervised machine learning.pdf](<../papers_reference/architecture_papers/Source localization in an ocean waveguide using supervised machine learning.pdf>) | Sec. II.A, p. 1177, Eqs. (1)–(3); Sec. IV.B, p. 1183 | [01](01-dual-stream-physical-stem.md) |
| **Trabelsi et al. (2018)**, *ICLR* (`arXiv:1705.09792v4`) | [Deep Complex Networks.pdf](<../papers_reference/architecture_papers/Deep Complex Networks.pdf>) | Sec. 3.1–3.7, pp. 4–8, Eqs. (1)–(10); Sec. 4.1, pp. 8–9, Tables 1–2; Sec. 6.2–6.7, pp. 15–19, Eqs. (11)–(14) | [02](02-complex-multiscale-residual-backbone.md), [04](04-batch-renormalization-and-clean-stats.md) |
| **Arjovsky, Shah, & Bengio (2016)**, *ICML* (`arXiv:1511.06464v4`) | [Unitary Evolution Recurrent Neural Networks.pdf](<../papers_reference/architecture_papers/Unitary Evolution Recurrent Neural Networks.pdf>) | Sec. 4.1–4.2, pp. 3–4, Eqs. (7)–(8) (`modReLU`) | [02](02-complex-multiscale-residual-backbone.md) |
| **Nam, Kim, & Park (2022)**, *ICASSP* (`arXiv:2110.03282v4`) | [FilterAugment An Acoustic Environmental Data Augmentation Method.pdf](<../papers_reference/architecture_papers/FilterAugment An Acoustic Environmental Data Augmentation Method.pdf>) | Sec. 2–3, pp. 2–3, Figs. 1(c), 2(b) (Linear Type 5 步算法); Sec. 4.2, p. 4 | [03](03-phase-preserving-filter-mix-augmentation.md) |
| **Zhou, Yang, Qiao, & Xiang (2021)**, *ICLR* (`arXiv:2104.02008v1`) | [Domain Generalization with MixStyle.pdf](<../papers_reference/architecture_papers/Domain Generalization with MixStyle.pdf>) | Sec. 2.1–2.2, pp. 2–3, Eqs. (1)–(7), Fig. 2(b); Appendix A.1 Algorithm 1, p. 13 | [03](03-phase-preserving-filter-mix-augmentation.md) |
| **Kim et al. (2022)**, *Interspeech* (`arXiv:2206.12513v1`) | [Domain Generalization with Relaxed Instance Frequency-wise Normalization for Multi-device Acoustic Scene Classification.pdf](<../papers_reference/architecture_papers/Domain Generalization with Relaxed Instance Frequency-wise Normalization for Multi-device Acoustic Scene Classification.pdf>) | Sec. 2–3, pp. 1–3, Eqs. (1)–(2), Figs. 1–2; Sec. 4.3 & Table 2, pp. 3–4 (`Freq-MixStyle`) | [03](03-phase-preserving-filter-mix-augmentation.md) |
| **Ioffe (2017)**, *NeurIPS* (`arXiv:1702.03275v2`) | [Batch Renormalization Towards Reducing Minibatch Dependence in Batch-Normalized Models.pdf](<../papers_reference/architecture_papers/Batch Renormalization Towards Reducing Minibatch Dependence in Batch-Normalized Models.pdf>) | Sec. 1–3, Algorithm 1, pp. 1–4 (含零空间投影); Sec. 4, Figs. 2–3, pp. 4–6 | [04](04-batch-renormalization-and-clean-stats.md) |
| **Gulati et al. (2020)**, *Interspeech* (`arXiv:2005.08100v1`) | [Conformer Convolution-augmented Transformer for Speech Recognition.pdf](<../papers_reference/architecture_papers/Conformer Convolution-augmented Transformer for Speech Recognition.pdf>) | Sec. 2, Figs. 1–4, Eq. (1), pp. 1–3; Table 1, p. 3; Sec. 3.4 & Tables 3–7, pp. 3–4 | [05](05-striation-conformer-and-contrast-calibration.md) |
| **Vo et al. (2025)**, *EUSIPCO*, pp. 236–240 (`arXiv:2506.17409`) | [Adaptive control attention network for underwater acoustic localization and domain adaptation.pdf](<../papers_reference/architecture_papers/Adaptive control attention network for underwater acoustic localization and domain adaptation.pdf>) | Sec. II.A–B, Fig. 1, Eqs. (1)–(2), pp. 237–238; Table I, p. 238; Sec. V.B, Eq. (8), p. 239 | [05](05-striation-conformer-and-contrast-calibration.md) |
| **Jang & Meyer (2023)**, *FUSION*, pp. 1–8 (`arXiv:2306.06426v1`) | [Navigation in shallow water using passive acoustic ranging.pdf](<../papers_reference/architecture_papers/Navigation in shallow water using passive acoustic ranging.pdf>) | Sec. II.A, Eqs. (1)–(2), pp. 2–3; Sec. II.B, Fig. 2, Eqs. (4), (6)–(9), pp. 3–4; Sec. IV.B, Fig. 6, pp. 6–7 | [05](05-striation-conformer-and-contrast-calibration.md) |
| **Snell, Swersky, & Zemel (2017)**, *NeurIPS* (`arXiv:1703.05175v2`) | [Prototypical Networks for Few-shot Learning.pdf](<../papers_reference/architecture_papers/Prototypical Networks for Few-shot Learning.pdf>) | Sec. 2.2, Eqs. (1)–(2), p. 2; Sec. 2.3, Eqs. (3)–(6), p. 3; Sec. 2.4, Eqs. (7)–(8), p. 4; Sec. 2.6 & Table 5, pp. 4, 13 | [06](06-prototype-kernel-radial-and-rnc-loss.md) |
| **Vinyals et al. (2016)**, *NeurIPS* (`arXiv:1606.04080v2`) | [Matching Networks for One Shot Learning.pdf](<../papers_reference/architecture_papers/Matching Networks for One Shot Learning.pdf>) | Sec. 2.1, Eq. (1), p. 3; Sec. 2.1.1–2.2, Eq. (2), pp. 3–4; Sec. 5, p. 8 | [06](06-prototype-kernel-radial-and-rnc-loss.md) |
| **Zha et al. (2023)**, *NeurIPS* (`arXiv:2210.01189v2`) | [Rank-N-Contrast Learning Continuous Representations for Regression.pdf](<../papers_reference/architecture_papers/Rank-N-Contrast Learning Continuous Representations for Regression.pdf>) | Sec. 3, Eqs. (1)–(3), pp. 3–4; Sec. 4, Def. 1 & Thms. 1–3, pp. 4–5; Sec. 5 & Table 6, pp. 6, 9; App. A–B & G.3, pp. 14–17, 21 | [06](06-prototype-kernel-radial-and-rnc-loss.md) |
| **Zhao et al. (2026)**, *Remote Sens.* 18(9), 1343 | [MTCL-Net A multi-task contrastive learning network for underwater acoustic source ranging.pdf](<../papers_reference/architecture_papers/MTCL-Net A multi-task contrastive learning network for underwater acoustic source ranging.pdf>) | Sec. 2.1–2.4, Eqs. (5)–(9), pp. 3–8; Sec. 3.2.2 (边界单侧相邻支持分析), p. 13 | [06](06-prototype-kernel-radial-and-rnc-loss.md) |
| **Geng (2016)**, *IEEE TKDE* (`arXiv:1408.6027v2`) | [Label Distribution Learning.pdf](<../papers_reference/architecture_papers/Label Distribution Learning.pdf>) | Sec. 1, pp. 1–3; Sec. 3, Eq. (1), p. 4; Sec. 4.2–4.3, Eqs. (5)–(7), pp. 4–6; Sec. 5.1, Fig. 3, pp. 6–7 | [07](07-hybrid-label-distribution-readout.md) |
| **Ge et al. (2022)**, *JASA* 151(6), 4140–4149 | [Label distribution-guided transfer learning for underwater source localization.pdf](<../papers_reference/architecture_papers/Label distribution-guided transfer learning for underwater source localization.pdf>) | Sec. I–II.C, Eqs. (4)–(13), pp. 4140–4143; Sec. III.A–B, Table II, pp. 4143–4146 | [07](07-hybrid-label-distribution-readout.md) |

### 5.2 未附本地 PDF 的补充与经典参考文献（5 篇）

| 参考文献 | 出版信息 / DOI | 状态声明与在体系中的参照位置 |
| :--- | :--- | :--- |
| **Yang, Wu, Jiang, & Duan (2025)** (`ADCRN`) | *J. Acoust. Soc. Am.*, 158(4), 3017–3035 (`10.1121/10.0039579`) | **未附本地 PDF**（付费出版物）；作为水声复值残差网络先行实践背景参照（[文档 02](02-complex-multiscale-residual-backbone.md#5-与参考文献的对照及工程适配总结)） |
| **Rakotonarivo & Kuperman (2012)** | *J. Acoust. Soc. Am.*, 132(4), 2218–2223 | **未附本地 PDF**；无模型声场差分原理（由 Jang & Meyer 2023 Sec. II.A 综述引用，[文档 05](05-striation-conformer-and-contrast-calibration.md#6-参考文献)） |
| **Yan et al. (2026)** | *J. Acoust. Soc. Am.*, 160(2), 1314–1327 (`10.1121/10.0044566`) | **未附本地 PDF**（付费出版物）；水声线谱增强与物理+Transformer 背景参照（[文档 05](05-striation-conformer-and-contrast-calibration.md#6-参考文献)） |
| **Nadaraya (1964)** | *Theory Probab. Appl.*, 9(1), 141–142 | **未附本地 PDF**；经典非参数核平滑回归公式原型（[文档 06](06-prototype-kernel-radial-and-rnc-loss.md#6-参考文献)） |
| **Watson (1964)** | *Sankhyā Ser. A*, 26(4), 359–372 | **未附本地 PDF**；经典非参数核平滑回归公式原型（[文档 06](06-prototype-kernel-radial-and-rnc-loss.md#6-参考文献)） |
