# 06. 支持集原型记忆库、径向声压核、有界局部残差与批内无尺度 RnC 损失

> **对应源码模块**：[`scripts/network_training/neural/models/complex_bridge_proto_net.py`](../../scripts/network_training/neural/models/complex_bridge_proto_net.py)（[`configure_training`](../../scripts/network_training/neural/models/complex_bridge_proto_net.py#L552-L616)、[`_standardize_radial`](../../scripts/network_training/neural/models/complex_bridge_proto_net.py#L809-L812)、[`_encode_features`](../../scripts/network_training/neural/models/complex_bridge_proto_net.py#L872-L968)、[`_query_support_readout`](../../scripts/network_training/neural/models/complex_bridge_proto_net.py#L970-L1071)、[`forward_with_aux`](../../scripts/network_training/neural/models/complex_bridge_proto_net.py#L1073-L1220)、[`_inbatch_rnc_loss`](../../scripts/network_training/neural/models/complex_bridge_proto_net.py#L1225-L1243)、[`compute_loss`](../../scripts/network_training/neural/models/complex_bridge_proto_net.py#L1245-L1320)、[`on_epoch_end`](../../scripts/network_training/neural/models/complex_bridge_proto_net.py#L1322-L1386)）与 [`scripts/network_training/neural/models/heads.py`](../../scripts/network_training/neural/models/heads.py#L317-L349)
> **消融开关**：`use_radial_clean`（配置/CLI 开关名 `bproto_radial_clean`，默认 `True`）
> **实证基准参照**：[`doc/report/06-bridge-proto-sota-report.md`](../report/06-bridge-proto-sota-report.md)、[`output/data/topic06-bridge-sota-summary/bproto_ablation.md`](../../output/data/topic06-bridge-sota-summary/bproto_ablation.md)、[`scripts/network_training/neural/tests/test_complex_bridge_proto_net.py`](../../scripts/network_training/neural/tests/test_complex_bridge_proto_net.py)

---

## 1. 设计动机与小样本非参数几何背景

### 1.1 参数化回归头坍缩与超球面尺度丢失

当监督样本被时间抽稀至 `12.5%`（`stride = 8`，`S5` 各象限仅余 `61–81` 个训练窗）时，端到端参数化回归头或离散软标签分类头（如 [`ComplexFreqConformerLD`](../../scripts/network_training/neural/models/complex_freq_conformer_ld.py)）面临每轮梯度步数骤减与稀疏锚点外推震荡的双重打击（`12.5% bs=64` 下测试 MAE 退化至 `195.37 m`）。其深层原因正如 Zhao et al. (2026, Sec. 3.2.2, p. 13) 对水声有限距离区间测距边界误差的诊断：处于区间两端（近距与远距）的样本在距离维度上**仅具有单侧相邻样本支持（one-sided adjacent sample support）**，而在稀疏采样的中段也可能缺乏足够密度支撑，致使纯参数映射向训练均值收缩。

小样本非参数度量方法——Matching Networks（Vinyals et al., 2016, Sec. 2.1, Eq. (1), p. 3）与 Prototypical Networks（Snell et al., 2017, Sec. 2.2, Eq. (1)–(2), p. 2）——通过**情景式支持集查询（episodic support-query attention）**与基于距离/相似度的 Nadaraya–Watson 核平滑回归（Nadaraya, 1964; Watson, 1964，均未附本地 PDF）将预测能力由“记忆在千百个全连接权重中”转化为“检索训练支持集邻域并做局部残差修正”，大幅降低了样本密度依赖。然而将其落地到水声连续测距任务仍须解决三大核心难题：

1. **超球面投影抹除柱面扩展能量尺度 $1/\sqrt{r}$**：在浅海波导中，非归一化宽带平均模态幅值 $h_{\text{raw}}$ 保留了声强随距离的柱面扩展衰减趋势 $I(r) \propto r^{-1}$；然而在经过 `embed_proj` 与 $\ell_2$ 超球面投影 $z_{\text{dir}} \in \mathbb{S}^{63}$ 后，总声压级幅值信息被完全消去。如何在维持方向核余弦可微几何的同时，可控地恢复径向声压级坐标？
2. **数据增广扰动冲刷原型记忆与批统计污染**：训练期 `_PhasePreservingFilterMix` 对频带施加了 `[-3.5, +3.5] dB` 与包络混合扰动（增益限幅 `[0.35, 2.85]`）。专题五 [`ComplexConformerProtoNet`](../../scripts/network_training/neural/models/complex_conformer_proto_net.py) 在训练步内直接用经过增广的特征刷新记忆库，引入系统性原型噪声；若简单增加一次无增广前向，又会重复触发 `BatchNorm2d` / `_RealBatchRenorm2d` 更新，破坏统计量与 `200` 步预热计数。
3. **Nadaraya–Watson 凸包收缩偏置与脆弱的距离核带宽**：纯凸组合 $\hat{y}_{\text{nw}} = \sum_j w_{ij} s_{y,j}$ 的输出值域被严格限制在支持集标签 $[\min_j s_{y,j},\, \max_j s_{y,j}]$ 的凸包内部（近场正偏置、远场负偏置收缩）；同时，嵌入空间若未按物理距离严格保序，即使近邻检索也会因特征碎片化（Zha et al., 2023, Fig. 1, p. 1–2）导致检索错位。

---

## 2. `Bridge A` 支持集原型记忆库、`on_epoch_end` EMA 同步与留一法查询

[`ComplexBridgeProtoNet`](../../scripts/network_training/neural/models/complex_bridge_proto_net.py) 继承了专题四验证成功的 `Bridge A`（[`AudioProtoKernelNet`](../../scripts/network_training/neural/models/audio_proto_kernel_net.py#L513-L756) `use_bc_backbone=False`）非参数原型记忆范式，并通过样本 ID 严格绑定、轮末 EMA 同步与留一法自匹配屏蔽实现零泄漏情景化训练。

### 2.1 分区零泄漏契约与支持集数据结构 (`configure_training`)

在训练开始前，[`training.py#L334-L336`](../../scripts/network_training/neural/training.py#L334-L336) 仅传入实际训练子集标签与索引调用 [`configure_training`](../../scripts/network_training/neural/models/complex_bridge_proto_net.py#L552-L616)：
- 强制校验 `train_labels` 有限且 $N_{\text{train}} \ge 2$、`train_indices` 为互异非负整数；按升序排序 `ids` 并同步重排 `y_km` 与归一化标签 $y_{\text{norm}} = (y_{\text{km}} - \mu_y)/\sigma_y$。
- 在内存字典 `self._support_state`（[`L599-L612`](../../scripts/network_training/neural/models/complex_bridge_proto_net.py#L599-L612)）中按训练样本建立固定槽位：
  - 持久化支持原型槽位：`embeds` $[N, 64]$（`proj_dim=64`）、`radial_e` $[N, 1]$、`str_embeds` $[N, 48]$（`d_str=48`）及有效性掩码 `valid` $[N]$（初始全 `False`）；
  - 轮内延迟累积缓冲区：`pending_sum` $[N, 64]$、`pending_e_sum` $[N, 1]$、`pending_str_sum` $[N, 48]$、`pending_count` $[N]$ 与轮次计数 `epochs_updated`。
- 在每次训练批次的 [`_positions`](../../scripts/network_training/neural/models/complex_bridge_proto_net.py#L688-L711) 与 [`compute_loss`](../../scripts/network_training/neural/models/complex_bridge_proto_net.py#L1271-L1280) 中执行双重门禁校验：通过 `torch.searchsorted` 确认所有批样本 `sample_id` 均属于训练分区，且 `torch.allclose(state["y_km"][pos], y_km_col, rtol=1e-4, atol=1e-5)` 严格匹配真实距离标签，从代码层面杜绝任何验证集或测试集样本混入支持集。

### 2.2 训练期混合支持集、75% 随机子采样与留一法（LOO）屏蔽

在训练态 [`forward_with_aux`](../../scripts/network_training/neural/models/complex_bridge_proto_net.py#L1095-L1177) 中，当前批次 $B$ 个样本先被直接放入支持集前端（拥有实时可微梯度，对应 Matching Networks 的情景训练匹配原则，Vinyals et al., 2016, Sec. 2.2, Eq. (2), p. 4）：
$$S_{\text{batch}} = \Bigl\{\bigl(z_{\text{dir},i},\; y_{\text{norm},i},\; e_{\text{sup},i},\; z_{\text{str},i},\; \text{id}_i\bigr)\Bigr\}_{i=1}^B$$
若历史轮次已经同步过有效原型（`state["valid"].any()`），则提取不在当前批次内的有效原型集合 $\mathcal{M}_{\text{out}} = \{m \mid \text{valid}_m \land m \notin \text{pos}\}$；为兼顾大训练集查询开销（Vinyals et al., 2016, Sec. 5, p. 8）并注入情景结构正则化，以 **`memory_subsample_ratio = 0.75`**（[`L368, L1117-L1122`](../../scripts/network_training/neural/models/complex_bridge_proto_net.py#L1117-L1122)）无放回随机抽取 $K_{\text{mem}} = \max\bigl(1,\, \operatorname{round}(0.75\,|\mathcal{M}_{\text{out}}|)\bigr)$ 个历史冻结原型拼接到支持集尾部：
$$S = S_{\text{batch}} \;\Vert\; S_{\text{mem}}, \qquad |S| = B + K_{\text{mem}}$$

**留一法自匹配屏蔽（Leave-One-Out Self-Masking）**（[`L1140-L1142`](../../scripts/network_training/neural/models/complex_bridge_proto_net.py#L1140-L1142)）：
构造样本身份匹配矩阵 $\text{same\_id}_{i,j} = \mathbb{I}(\text{id}_i = s_{\text{id},j})$。若直接允许 $i$ 匹配自身，因为 $\langle z_{\text{dir},i}, z_{\text{dir},i}\rangle = 1$ 且 $(e_i - e_i)^2 = 0$，softmax 将把绝大部分权重坍缩至 $w_{ii} \to 1$，使模型沦为恒等自复制器。因此系统屏蔽自身槽位：
$$\text{has\_other}_i = \bigvee_{j=1}^{|S|} (\neg\text{same\_id}_{i,j}), \qquad \text{effective\_mask}_{i,j} = \text{same\_id}_{i,j} \wedge \text{has\_other}_i$$
在核计算前将 `effective_mask == True` 处的 logits 置为 $-\infty$（[`L1014-L1015, L1021-L1022`](../../scripts/network_training/neural/models/complex_bridge_proto_net.py#L1021-L1022)），强迫每个训练样本仅依据**其他支持集样本**来插值预测自身距离；当极端情况下整个支持集仅含同一 ID 时，`has_other_i == False` 会保护性跳过屏蔽，防止产生全 $-\infty$ 的 `NaN` 梯度。

### 2.3 轮内延迟累积、轮末 `on_epoch_end` EMA 同步与评估只读性

1. **轮内只累积、不覆盖（Epoch-Consistent Memory）**：在 [`compute_loss`](../../scripts/network_training/neural/models/complex_bridge_proto_net.py#L1282-L1295) 中，将脱离计算图的原型表征（`z_sup`、可选 `e_sup` 与 `z_str_sup`）经 $\ell_2$ 归一化并转移至 CPU `float32`，按 `pos` 索引累加进 `pending_sum`、`pending_e_sum`、`pending_str_sum` 与 `pending_count`。当前轮次内 `state["embeds"]` 保持静止，使同轮所有批次面对相同的历史支持集几何，消除了专题五步内刷新导致的同轮非平稳漂移。
2. **轮末 EMA 同步 (`on_epoch_end`)**（[`L1322-L1386`](../../scripts/network_training/neural/models/complex_bridge_proto_net.py#L1322-L1386)）：
   每个 epoch 结束后由 [`training.py#L423-L424`](../../scripts/network_training/neural/training.py#L423-L424) 统一触发 `on_epoch_end()`。对本轮被观测到的样本（`pending_count > 0`），先计算轮内均值：
   $$\bar{z}_j = \operatorname{L2Normalize}\!\left(\frac{\text{pending\_sum}_j}{\text{pending\_count}_j}\right), \quad \bar{e}_j = \operatorname{clip}\!\left(\frac{\text{pending\_e\_sum}_j}{\text{pending\_count}_j},\, -4.0,\, 4.0\right), \quad \bar{z}_{\text{str},j} = \operatorname{L2Normalize}\!\left(\frac{\text{pending\_str\_sum}_j}{\text{pending\_count}_j}\right)$$
   设旧原型保留系数为 $\alpha_{\text{ema}}$（开启 `use_radial_clean` 时 `ema_prev_weight_clean = 0.50`；关闭时 `ema_prev_weight_base = 0.30`，与 `Bridge A` 严格一致，[`L369-L370, L1330-L1334`](../../scripts/network_training/neural/models/complex_bridge_proto_net.py#L1330-L1334)）：
   - 若原型此前未初始化（`valid_j == False`），直接以 $\bar{z}_j, \bar{e}_j, \bar{z}_{\text{str},j}$ 初始化；
   - 若已有效（`valid_j == True`），则执行球面线性混合再归一化（及标量线性 EMA）：
     $$s_{z,j}^{\text{new}} = \operatorname{L2Normalize}\!\bigl(\alpha_{\text{ema}}\,s_{z,j}^{\text{old}} + (1 - \alpha_{\text{ema}})\,\bar{z}_j\bigr), \qquad s_{e,j}^{\text{new}} = \operatorname{clip}\!\bigl(\alpha_{\text{ema}}\,s_{e,j}^{\text{old}} + (1 - \alpha_{\text{ema}})\,\bar{e}_j,\, -4.0,\, 4.0\bigr)$$
   随后置 `valid_j = True`、清零全部 `pending_*` 并递增 `epochs_updated`。
3. **评估只读与状态序列化**：在评估期（`self.training == False`，[`L1179-L1220`](../../scripts/network_training/neural/models/complex_bridge_proto_net.py#L1179-L1220)），模型严格只读已同步的训练原型 `state["valid"]`，**不使用同批其他测试样本、不屏蔽样本 ID、不向 `pending_*` 写入**，从而满足严格的**单样本置换不变性与批切分无关性**（[`test_complex_bridge_proto_net.py#L504-L522`](../../scripts/network_training/neural/tests/test_complex_bridge_proto_net.py#L504-L522)）。完整支持状态通过 [`get_extra_state`](../../scripts/network_training/neural/models/complex_bridge_proto_net.py#L1388-L1395) / [`set_extra_state`](../../scripts/network_training/neural/models/complex_bridge_proto_net.py#L1397-L1483) 随检查点 `state_dict` 持久化并在续训/推理时执行形状、递增 ID 与有限性校验。

---

## 3. 无增广干净原型同步、径向声压核与 `use_radial_clean`

### 3.1 `_preserve_norm_stats()` 统计隔离下的无增广干净前向

当 `use_radial_clean = True` 且处于训练态时（[`L901-L940`](../../scripts/network_training/neural/models/complex_bridge_proto_net.py#L901-L940)），[`_encode_features`](../../scripts/network_training/neural/models/complex_bridge_proto_net.py#L872-L968) 对同一批前端流执行**两次分工明确的前向编码**：

1. **干净支持集通路（`with torch.no_grad(), self._preserve_norm_stats():`，[`L902-L925`](../../scripts/network_training/neural/models/complex_bridge_proto_net.py#L902-L925)）**：
   以未经 `_PhasePreservingFilterMix` 扰动的原始双流 `(x_depth_raw, x_lag_raw)` 为输入（`is_clean_pass=True`），提取无增广干净原型表征 $(z_{\text{dir,clean}}, e_{\text{clean}}, z_{\text{str,clean}})$。
   - **为什么需要 `_preserve_norm_stats()`**（[`L618-L669`](../../scripts/network_training/neural/models/complex_bridge_proto_net.py#L618-L669)）：在 `train()` 模式下执行前向，PyTorch 的 `nn.BatchNorm2d` 与自定义 [`_RealBatchRenorm2d`](../../scripts/network_training/neural/models/complex_bridge_proto_net.py#L122-L187) 会自动累加 `running_mean`、`running_var` 与 `num_batches_tracked`。若放任干净通路修改这些缓冲区，不仅会让干净统计与增广统计互相污染，还会使 `BatchRenorm` 的 `200` 步预热计数器以 $2\times$ 速率提前放开。`_preserve_norm_stats()` 上下文管理器在进入前克隆所有 `nn.BatchNorm2d` 与 `_RealBatchRenorm2d` 的 `(running_mean, running_var, num_batches_tracked)` 并置 `_RealBatchRenorm2d.freeze_stats = True`，在 `finally:` 中无梯度原位恢复，保证每步 `num_batches_tracked` 严格只随查询通路递增 `+1`（已由单测 [`test_clean_support_refresh_norm_stat_preservation_and_ema_retention`](../../scripts/network_training/neural/tests/test_complex_bridge_proto_net.py#L388-L440) 验证）。
   - 同时，[`_encode_stream_pass`](../../scripts/network_training/neural/models/complex_bridge_proto_net.py#L840) 内检查 `if not is_clean_pass:`，确保干净通路也不会更新对比度统计 `running_cv`。
2. **增广查询通路（[`L927-L930`](../../scripts/network_training/neural/models/complex_bridge_proto_net.py#L927-L930)）**：
   以经过 `FilterMix` 增广的 `(x_depth_q, x_lag_q)` 为输入执行正常带梯度前向，得到查询侧表征 $(h_{\text{cal}}, z_{\text{dir}}, e_q, z_{\text{str}})$ 并正常更新批归一化与 `running_cv`。
3. **支持集赋值分工（[`L1108, L1164, L1282-L1295`](../../scripts/network_training/neural/models/complex_bridge_proto_net.py#L1282-L1295)）**：
   特别注意源码对“实时批次支持集”与“持久原型记忆库”的精确区分：
   - 存入 `pending_*_sum` 进而通过 `on_epoch_end` (`ema_prev_weight_clean = 0.50`) 固化进支持集记忆库、并在评估时供测试查询的是**干净原型** `z_sup = z_dir_clean.detach()`、`e_sup = e_clean`、`z_str_sup = z_str_clean.detach()`；
   - 在训练步内实时参与对当前批次其他样本的查询支持集时，方向/条纹流使用带梯度的 `s_z = z_dir`、`s_str = z_str`（保持批内端到端支撑可微性），而批内径向坐标使用干净的 `s_e = e_sup = e_clean`（避免 `FilterMix` 施加的随机 $\pm 3.5\text{ dB}$ 增益扭曲支持集基准声压级！），而查询侧径向坐标仍使用增广后的 `e_q`，迫使查询读出与局部残差对合法的包络扰动具备鲁棒性。

### 3.2 标准化对数声压径向坐标 $e_i$ 与相干门控径向核惩罚

在双流复残差末端，对未归一化非负模态幅值向量 $h_{\text{raw}} \in \mathbb{R}_{\ge 0}^{B \times 4C}$ 提取标量对数声压级（[`L829`](../../scripts/network_training/neural/models/complex_bridge_proto_net.py#L829)）：
$$u_i = \frac{1}{2}\ln\!\left(\frac{1}{4C}\sum_{d=1}^{4C} h_{\text{raw},i,d}^2 + 10^{-8}\right)$$
在训练期干净通路上（[`L907-L925`](../../scripts/network_training/neural/models/complex_bridge_proto_net.py#L907-L925)），若 `radial_ready == False`（首个训练批），直接用 `batch_u_mean`（以及当 $B > 1$ 时的 `batch_u_std = clamp_min(sqrt(var(u_clean, correction=0) + 1e-6), 1e-3)`）初始化缓冲区 `running_u_mean` 与 `running_u_std` 并置 `radial_ready = True`；后续批次以动量 `radial_momentum = 0.05` 执行平滑 EMA 更新。任意传入样本的标准化径向坐标定义为（[`_standardize_radial`, `L809-L812`](../../scripts/network_training/neural/models/complex_bridge_proto_net.py#L809-L812)）：
$$e_i = \operatorname{clip}\!\left(\frac{u_i - \mu_u}{\sigma_u + 10^{-4}},\; -4.0,\; 4.0\right) \in [-4.0, +4.0]$$

在 [`_query_support_readout`](../../scripts/network_training/neural/models/complex_bridge_proto_net.py#L993-L997) 中，当 `use_radial_clean = True` 时，利用 [`radial_gate`](../../scripts/network_training/neural/models/complex_bridge_proto_net.py#L468-L471)（`nn.Linear(3, 1)`，零权重初始化、偏置 `-1.5`，初值 $\gamma_{\text{rad},0} = 2\sigma(-1.5) \approx 0.3649$）基于物理相干指示向量计算非负径向惩罚权重，并在核 logits 中减去截断平方径向距离：
$$\gamma_{\text{rad}}(c_{\text{ind},i}) = 2.0\,\sigma\bigl(\text{radial\_gate}(c_{\text{ind},i})\bigr) \in (0, 2.0), \qquad \ell_{ij} \leftarrow \ell_{ij} - \gamma_{\text{rad}}(c_{\text{ind},i})\,\min\!\bigl((e_i - s_{e,j})^2,\, 4.0\bigr)$$
从概率密度视角看（参考 Snell et al., 2017, Sec. 2.3, Eq. (3)–(6), p. 3 对正则 Bregman 散度与指数族混合密度的对应分析），主干 $\langle z_{\text{dir},i}, s_{z,j}\rangle$ 对应单位超球面 $\mathbb{S}^{63}$ 上的方向特征匹配（等价于球面上 $-\frac{1}{2}\|z_{\text{dir},i} - s_{z,j}\|_2^2 + 1$），而 $-\gamma_{\text{rad}}(e_i - s_{e,j})^2$ 恰好补齐了正交一维径向流形 $\mathbb{R}$ 上的**平方欧氏高斯核因子** $\exp\bigl(-\gamma_{\text{rad}}(e_i - s_{e,j})^2\bigr)$（并将极端离群差值截断于 $4.0$ 以防梯度锁死）。

### 3.3 `use_radial_clean` 的参数预算与跨航段声级偏移双刃剑消融分析

启用 `use_radial_clean = True` 仅引入 **`+70` 个可训练参数**（`radial_gate`: $3 \times 1 + 1 = 4$；残差头输入从 `128` 扩至 `129` 导致首层 `LayerNorm` 多 `+2`、首层线性层 `Linear(129, 64)` 多 `+64`；见 [`diagnostics.json`](../../output/data/topic06-bridge-sota-summary/diagnostics.json) `168,084 - 168,014 = 70`）。

然而，专题六 Part B 消融实验（[`bproto_ablation.md`](../../output/data/topic06-bridge-sota-summary/bproto_ablation.md) 与 [`06-bridge-proto-sota-report.md`](../report/06-bridge-proto-sota-report.md#51-h3-检验四组件-leave-one-out-正交消融100-vs-125bs64)）忠实揭示了径向声压核的**物理工况分化（双刃剑效应）**：
- **正向同侧导频航段受益（`Q1 @ 100%`、`Q5 @ 100%`）**：在 `22` 频点单快拍正向 `before -> after` 航段上，剥离 `RadialClean` 使 `Q1` 恶化 **`+3.69 ± 3.32 m`**（`91.81 -> 95.50 m`），`Q5` 恶化 **`+1.08 ± 3.19 m`**（`98.93 -> 100.01 m`），表明在信噪比与背景海况相对稳定的航段，径向声压坐标 $e_i$ 有效消除了窄带周期多解跳变。
- **跨 CPA 极稀疏宽带反向航段过约束（`Q4 @ 12.5%`）**：在仅含 `61` 个 `after_cpa` 训练窗的 `Q4 @ 12.5%` 中，训练段与 `before_cpa` 测试段之间存在系统性背景噪声级与拖船辐射方向性声级差；`RadialClean` 将该跨航段声级偏移误判为距离差异，导致剥离 `RadialClean` 后 `Q4 @ 12.5%` 误差暴降 **`-9.36 ± 6.48 m`**（`78.89 -> 69.52 ± 11.81 m`），推动 `bproto_wo_radial_clean (bs=64)` 在 `SCM Q1–Q4 @ 12.5%` 达到 **`90.44 ± 5.76 m`**（全库首次在极稀疏区突破 `91 m` 并超越 `Bridge A` `-1.27 m`）。

---

## 4. 有界局部残差补偿 `0.60 * tanh(...)`

为打破 Nadaraya–Watson 核加权平均 $\hat{y}_{\text{nw},i} = \sum_j w_{ij} s_{y,j}$ 的凸包边界收缩偏置（如 Zhao et al., 2026, p. 13 指出的近/远距端单侧支撑退化，以及 [`06-bridge-proto-sota-report.md`](../report/06-bridge-proto-sota-report.md#61-正交误差分解textrmse2--textdebiased_rmse2--textbias2与距离三区收缩偏置) Table 6-1 中的远场负偏置），[`_query_support_readout`](../../scripts/network_training/neural/models/complex_bridge_proto_net.py#L1023-L1037) 首先利用核权重提取支持集上下文方向质心与上下文径向能量坐标：
$$y_{\text{nw},i} = \sum_{j} w_{ij} s_{y,j}, \qquad z_{\text{ctx},i} = \sum_{j} w_{ij} s_{z,j}, \qquad e_{\text{ctx},i} = \sum_{j} w_{ij} s_{e,j}$$
接着计算查询嵌入相对于最近邻支持质心的局部差分向量 $z_{\text{dir},i} - z_{\text{ctx},i} \in \mathbb{R}^{64}$（以及当 `use_radial_clean = True` 时的截断局部能量残差 $\Delta e_i = \operatorname{clip}(e_{q,i} - e_{\text{ctx},i},\, -2.5,\, 2.5) \in [-2.5, 2.5]$），并与校准模态向量 $h_{\text{cal},i}$ 拼接输入 [`residual_head`](../../scripts/network_training/neural/models/complex_bridge_proto_net.py#L459-L466)：
$$\text{res\_in}_i = \begin{cases} \bigl[h_{\text{cal},i},\; z_{\text{dir},i} - z_{\text{ctx},i},\; \Delta e_i\bigr] \in \mathbb{R}^{129}, & \text{use\_radial\_clean}=\text{True} \\ \bigl[h_{\text{cal},i},\; z_{\text{dir},i} - z_{\text{ctx},i}\bigr] \in \mathbb{R}^{128}, & \text{use\_radial\_clean}=\text{False} \end{cases}$$
$$\text{residual\_head}: \quad \operatorname{LayerNorm}(D_{\text{res}}) \to \operatorname{Linear}(D_{\text{res}}, 64) \to \operatorname{SiLU} \to \operatorname{Dropout}(0.15) \to \operatorname{Linear}(64, 1)$$
其输出经双曲正切限幅并与核均值相加得到原型分支最终预测（归一化目标单位）：
$$\delta_{\text{norm},i} = 0.60\,\tanh\bigl(\text{residual\_head}(\text{res\_in}_i)\bigr) \in (-0.60, +0.60), \qquad \hat{y}_{\text{proto},i} = \hat{y}_{\text{nw},i} + \delta_{\text{norm},i}$$

**设计机理与锚点约束**：
1. **局部泰勒一阶修正**：在支持集内部区域 $z_{\text{dir},i} \approx z_{\text{ctx},i}$、$\Delta e_i \approx 0$，残差头依据高维非负幅值模态 $h_{\text{cal},i}$ 与方向偏移 $z_{\text{dir},i} - z_{\text{ctx},i}$ 消除核离散化台阶误差；在支持集近/远边界外侧，非零位移向量 $(z_{\text{dir},i} - z_{\text{ctx},i}, \Delta e_i)$ 明确指向外推方向（如 $e_i < e_{\text{ctx},i}$ 意味着比最远支持原型声压更弱、距离更远），从而修正凸包收缩。
2. **有界安全阀与双损失协同**：`residual_bound = 0.60` 严格将残差外推幅值限制在 $\pm 0.60\sigma_y$ 以内，避免在 `12.5%` 极小样本下因参数头过拟合导致灾难性外推发散；同时，[`training_utils.py`](../../scripts/network_training/neural/training_utils.py#L99-L112) 检测到 `compute_loss` 后不再叠加外部默认准则，而是由 [`compute_loss`](../../scripts/network_training/neural/models/complex_bridge_proto_net.py#L1268-L1269) 在物理 `km` 空间（$\hat{y}_{\text{km}} = \hat{y}_{\text{norm}}\sigma_y + \mu_y$，使用物理千米误差而非无量纲误差）直接监督最终预测与纯核锚点：
   $$\mathcal{L}_{\text{reg}} = \operatorname{SmoothL1}_{\beta=0.5}(\hat{y}_{\text{km}},\, y_{\text{km}}) + 0.25\,\operatorname{SmoothL1}_{\beta=0.5}(\hat{y}_{\text{nw,km}},\, y_{\text{km}})$$
   其中 `nw_anchor_weight = 0.25` 确保 `residual_head` 无法“架空”嵌入空间原型核，必须首先保证 $z_{\text{dir}}$ 检索出的 $\hat{y}_{\text{nw}}$ 本身就准确贴合真值。

---

## 5. 批内无尺度连续排序对比损失 `_inbatch_rnc_loss`

### 5.1 精确数学形式与算法性质

[`_inbatch_rnc_loss`](../../scripts/network_training/neural/models/complex_bridge_proto_net.py#L1225-L1243) 对单位超球面嵌入 $z \in \mathbb{R}^{B \times d}$（$z_{\text{dir}} \in \mathbb{S}^{63}$ 与可选 $z_{\text{str}} \in \mathbb{S}^{47}$）施加连续有序表征约束。当批大小 $B < 3$ 时（无法构成至少一对有序三元组比较），直接返回标量零 `z.sum() * 0.0`；当 $B \ge 3$ 时，先取停止梯度的物理距离成对差矩阵 $d_{ik} = |y_{\text{km},i} - y_{\text{km},k}|$（[`L1234-L1235`](../../scripts/network_training/neural/models/complex_bridge_proto_net.py#L1234-L1235)）与温度缩放余弦相似度矩阵 $s_{ij} = \langle z_i, z_j\rangle / \tau$（默认温度 $\tau = 0.20$，[`L1236`](../../scripts/network_training/neural/models/complex_bridge_proto_net.py#L1236)）。对每个锚点 $i$ 与正样本候选 $j \neq i$，定义排位不近于 $j$ 的分母样本集（含 $10^{-6}$ 浮点容差）：
$$\mathcal{S}_{i,j} = \Bigl\{k \in \{1,\dots,B\}\setminus\{i\} \;\Big|\; d_{ik} \ge d_{ij} - 10^{-6}\Bigr\}$$
则批内 Rank-N-Contrast 损失定义为对全部 $B(B-1)$ 个有序样本对的负对数似然平均（[`L1237-L1243`](../../scripts/network_training/neural/models/complex_bridge_proto_net.py#L1237-L1243)）：
$$\mathcal{L}_{\text{RnC}}(z, y_{\text{km}}) = \frac{1}{B(B-1)} \sum_{i=1}^{B} \sum_{\substack{j=1 \\ j \neq i}}^{B} \left[ \operatorname{logsumexp}_{k \in \mathcal{S}_{i,j}}\!\bigl(s_{ik}\bigr) - s_{ij} \right] = \frac{1}{B(B-1)} \sum_{i=1}^{B} \sum_{\substack{j=1 \\ j \neq i}}^{B} -\ln \frac{\exp\bigl(\langle z_i, z_j\rangle / \tau\bigr)}{\sum_{k \in \mathcal{S}_{i,j}} \exp\bigl(\langle z_i, z_k\rangle / \tau\bigr)}$$

**理论保序保障（Zha et al., 2023, Sec. 4, pp. 4–5）**：
Zha et al. (2023) 在 Definition 1 与 Theorems 1–3（p. 5；证明见 Appendix A, pp. 14–17）中证明：$\mathcal{L}_{\text{RNC}}$ 存在由相等标签距离重数 $n_{i,m}$ 决定的严格紧下界 $L^\star$；当 $\mathcal{L}_{\text{RNC}}$ 逼近 $L^\star + \epsilon$ 时，嵌入空间必然达到 $\delta$-有序（$\delta$-ordered）状态——即对任意 $d_{ij} < d_{ik}$，必有 $s_{ij} > s_{ik} + 1/\delta$，并可通过 Rademacher 复杂度降低回归器泛化误差上界（Appendix B, p. 17）。将其引入水声测距后，即使在 `12.5%` 抽稀样本下，任何从“近 $\to$ 远”排序的批样本都会在超球面 $\mathbb{S}^{63}$ 上按物理距离单调排布，避免嵌入空间碎片化并提升对未见中间距离的连续插值能力（Zha et al., 2023, Sec. 5.2, Fig. 5 & Table 5, pp. 8–9）。

### 5.2 与 Zha et al. (2023)、Zhao et al. (2026) 及项目早期对比损失的工程差异对照

| 对比维度 | Zha et al. (2023) 原论文 `RnC` | Zhao et al. (2026) `MTCL-Net` / 项目早期 [`mtcl_contrastive_loss`](../../scripts/network_training/neural/models/heads.py#L317-L349) | 本项目 `_inbatch_rnc_loss`（专题 04/06） |
| :--- | :--- | :--- | :--- |
| **监督形式与物理尺度依赖** | 按连续标签距离排序的 Listwise 对比（Eq. (1)–(3), pp. 3–4），**无距离核带宽超参** | `MTCL-Net` 原文：二元矩形窗阈值（$\Delta r = 30\text{ m}, \Delta d = 25\text{ m}$）+ Siamese margin 损失（Sec. 2.3, Eq. (5)–(6), pp. 6–7）；项目历史 `mtcl_contrastive_loss`：指数核软标签 $\exp(-|d_{ij}|/\tau_r)$ 对 KL 散度，**强依赖物理带宽 $\tau_r = 0.08\text{ km}$** | **无尺度连续排序对比**：仅依赖序关系 $d_{ik} \ge d_{ij} - 10^{-6}$；从 `100%` 抽稀至 `12.5%` 间距倍增时无需重调物理带宽 $\tau_r$ |
| **特征相似度度量** | 原论文主实验使用**负 $L_2$ 距离** $-\|v_i - v_j\|_2$（Sec. 5, p. 6; Table 6b, p. 9），因普通线性回归头需同时利用方向与模长 | `MTCL-Net`：欧氏距离 $D_i$；项目 `mtcl_contrastive_loss`：单位球面余弦相似度 `/ tau_f` | **单位球面余弦相似度** $\langle z_i, z_j\rangle / \tau$（$\tau = 0.20$）：使对比度量空间与原型核注意力 $\gamma_{\text{dir}}\langle z_{\text{dir},i}, s_{z,j}\rangle$ 完全同构，而把模长信号独立解耦至径向声压核 $e_i$ |
| **视图与采样范围** | 双视图增广批 $2N$ 样本，Eq. (3) 除以 $2N(2N-1)$（p. 3–4；Appendix G.3 Table 10, p. 21 证实单视图/无增广亦有效） | `MTCL-Net`：跨标准/扰动仿真域配对；项目专题五 `Memory-RnC`：批内 + 步内脏原型缓存混合计算 | **批内单视图（$B$ 个样本）**：除以 $B(B-1)$（$B \ge 3$），主干权重 `0.15` + 条纹权重 `0.05`；摒弃专题五跨批 `Memory-RnC`，确保所有对比特征来自同一步实时参数与纯净梯度流 |
| **训练范式** | 两阶段（先 $\mathcal{L}_{\text{RNC}}$ 预训练冻结编码器，再线性探测微调；Sec. 3 p. 3 & Table 6c, p. 9） | 多任务联合端到端训练（Eq. (9), p. 8） | **单阶段联合端到端训练**：与物理空间 SmoothL1、NW 锚点（`0.25`）及混合 LD 头同步优化，实现超球面序结构与原型核逆温度的协同演化 |

---

## 6. 参考文献

1. **Snell, J., Swersky, K., & Zemel, R. (2017).** Prototypical networks for few-shot learning. *Advances in Neural Information Processing Systems (NeurIPS)* (`arXiv:1703.05175v2`). 本地 PDF：[Prototypical Networks for Few-shot Learning.pdf](../papers_reference/architecture_papers/Prototypical%20Networks%20for%20Few-shot%20Learning.pdf)（重点核对 Section 2.2, Eq. (1)–(2), p. 2；Section 2.3, Eq. (3)–(6), p. 3；Section 2.4, Eq. (7)–(8), p. 4；Section 2.6 & Table 5, pp. 4, 13）。
2. **Vinyals, O., Blundell, C., Lillicrap, T., Kavukcuoglu, K., & Wierstra, D. (2016).** Matching networks for one shot learning. *Advances in Neural Information Processing Systems (NeurIPS)* (`arXiv:1606.04080v2`). 本地 PDF：[Matching Networks for One Shot Learning.pdf](../papers_reference/architecture_papers/Matching%20Networks%20for%20One%20Shot%20Learning.pdf)（重点核对 Section 2.1, Eq. (1), p. 3；Section 2.1.1–2.2, Eq. (2), pp. 3–4；Section 5 支持集扩展复杂度讨论, p. 8）。
3. **Zha, K., Cao, P., Son, J., Yang, Y., & Katabi, D. (2023).** Rank-N-Contrast: Learning continuous representations for regression. *Advances in Neural Information Processing Systems (NeurIPS 2023)* (`arXiv:2210.01189v2`). 本地 PDF：[Rank-N-Contrast Learning Continuous Representations for Regression.pdf](../papers_reference/architecture_papers/Rank-N-Contrast%20Learning%20Continuous%20Representations%20for%20Regression.pdf)（重点核对 Section 3, Eq. (1)–(3), pp. 3–4；Section 4, Definition 1 & Theorems 1–3, pp. 4–5；Table 6 & Section 5.3, p. 9；Appendix A–B, pp. 14–17；Appendix G.3 Table 10, p. 21）。
4. **Zhao, J., Qin, Z., Ma, B., Lan, W., & Pang, S. (2026).** MTCL-Net: A multi-task contrastive learning network for underwater acoustic source ranging. *Remote Sensing*, 18(9), 1343. DOI: `10.3390/rs18091343`. 本地 PDF：[MTCL-Net A multi-task contrastive learning network for underwater acoustic source ranging.pdf](../papers_reference/architecture_papers/MTCL-Net%20A%20multi-task%20contrastive%20learning%20network%20for%20underwater%20acoustic%20source%20ranging.pdf)（重点核对 Section 2.1–2.4, Eq. (5)–(9), pp. 3–8；Section 3.2.2 边界样本单侧相邻支持缺失分析, p. 13）。
5. **Nadaraya, E. A. (1964).** On estimating regression. *Theory of Probability and Its Applications*, 9(1), 141–142.（**未附本地 PDF**）。
6. **Watson, G. S. (1964).** Smooth regression analysis. *Sankhyā: The Indian Journal of Statistics, Series A*, 26(4), 359–372.（**未附本地 PDF**）。
