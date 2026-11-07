# SwellEx-96 下一阶段研发任务书：面向小样本跨航段泛化的物理频空融合架构（Phase R2+）

> [!IMPORTANT]
> **任务核心目标**：在不引入外部多环境仿真预训练数据、100% 复用既有零泄漏海试缓存 HDF5 的前提下，以当前 `SCM` 四象限综合冠军 [`ComplexFreqResNetLD`](../scripts/network_training/neural/models/complex_freq_resnet_ld.py#L22-L58)（均 `MAE 96.5 m`）为基座，攻克其在 `480` 窗小样本宽带反向象限 `Q4`（`97.3 m` vs `aca_ResConformer` `70.0 m`）的频轴坍缩短板、`Q1` 窄带方差与 `Q5`（`RBD` 波束域 `101.2 m`）偏移；**所有网络结构优化与小样本退化曲线评测（`100% -> 50% -> 25% -> 12.5%`）均硬性跑满 `Q1–Q5` 全部五个标准象限**，定量确立本文方法在小样本跨 CPA 测距上的 SOTA 优势。

---

## 一、现状诊断与科学假设

基于专题二报告 [`02-academic-baselines-comparison-report.md`](report/02-academic-baselines-comparison-report.md) 的 122 组实测证据，当前模型在 `Q1–Q5` 五大象限呈现清晰的正交互补格局：

| 现存架构 | 参数量 (`SCM`) | `Q1` 窄带正向 | `Q2` 窄带反向 | `Q3` 宽带正向 | `Q4` 宽带反向 (`480` 窗) | `Q1–Q4` 均 `MAE` | `Q5` 波束域正向 (`RBD`) | 核心长板与结构性短板诊断 |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| `complex_CNN`（历史对照） | `125.2k` | `92.2 ± 7.5` | `156.1 ± 10.3` | `101.9 ± 4.2` | `91.3 ± 3.1` | `110.3` | **`74.9`** | 受益于 `RBD` 波束预聚焦；原始 `SCM` 上受列优先跳变限制 |
| `complex_FreqResNet` | `108.0k` | `85.1 ± 5.1` | `136.5 ± 5.1` | `77.5 ± 4.1` | `131.5 ± 6.7` | `107.7` | `79.7` | 双流复残差 `SCM/RBD` 一致性强；标量头在 `Q4` 首尾坍缩 |
| `mtcl_Net` (`+MTCL`) | `116.4k` | **`84.0 ± 1.3`** | `139.0 ± 7.5` | `76.6 ± 4.1` | `129.6 ± 9.2` | `107.3` | `85.2` | 连续距离对比显著压低方差；仍受标量读出限制 |
| `complex_FreqResNet_LD` (`+LD`) | `112.1k` | `89.4 ± 3.7` | **`128.3 ± 2.6`** | **`70.9 ± 4.8`** | `97.3 ± 2.2` | **`96.5`** | `101.2` | 消除 `Q4` 边界坍缩；但 [`AdaptiveAvgPool2d((1,1))`](../scripts/network_training/neural/models/complex_freq_resnet_ld.py#L44) 抹平跨频条纹且 `Q5` 偏置偏大 |
| `aca_ResConformer` (`P3`) | `156.5k` | `129.0 ± 8.0` | `138.7 ± 9.8` | `135.8 ± 6.2` | **`70.0 ± 4.2`** | `118.4` | `135.7` | 逐频 `AGC` + 频域 `Conformer` 制霸 `Q4`；但提前空间 `mean` 毁掉 `Q1/Q3/Q5` |

**待验证的三条核心工程假设**：

1. **输出端与隐空间正交协同（`H1`）**：在同一物理双流复残差编码器上同时挂载 [`GaussianLabelDistributionHead`](../scripts/network_training/neural/models/heads.py#L293-L334) 与超球面连续距离对比损失（[`MtclNet`](../scripts/network_training/neural/models/mtcl_net.py#L24-L60)），可兼具 `Q1` 的低种子方差与 `Q2–Q4` 的无坍缩动态范围。
2. **保模态残差条纹注意力（`H2`）**：不破坏既有双流复残差全局模态池化通路（保住窄带非均匀导频 `Q1/Q2` 与正向远场），以零初始化残差门控并联一条**去除舰首/舰尾辐射谱斜率偏置的保频轴跨频干涉 Conformer 分支**，可在 `480` 窗小样本 `Q4` 上追回宽带波导不变量增益。
3. **极少标注窗（Few-Shot）退化韧性（`H3`）**：当单侧实测标注窗由 `100%`（`480–640` 窗）均匀抽稀至 `25%`（`120–160` 窗）与 `12.5%`（`60–80` 窗，采样间隔 `8 s`）时，非参核记忆 [`GrnnRegressor`](../scripts/network_training/grnn/model.py) 与高维展平 [`NiuClassifierRange`](../scripts/network_training/neural/models/niu_classifier.py) 将因流形稀疏而显著退化，而受限于 `~155k` 参数的物理双流 + 对比流形 + 软标签架构能保持平缓退化斜率。

---

## 二、架构设计与单变量消融阶梯

遵循 [`extension-guide.md`](guides/network_training/extension-guide.md) 规范，保持既有 8 个神经架构源码冻结不变，增量构建两级严格受控的新模型，形成完整的演进证据链：

```mermaid
flowchart LR
    Base["冻结锚点 1: complex_FreqResNet\n双流复残差 + 标量头 (108.0k)"] --> MTCL["冻结锚点 2: mtcl_Net\n+ 连续距离对比正则 (116.4k)"]
    Base --> LD["冻结锚点 3: complex_FreqResNet_LD\n+ K=64 高斯软标签头 (112.1k)"]
    MTCL --> Step1["新增消融模型 A: complex_FreqResNet_LD_MTCL\n双流复残差 + LD 软标签 + MTCL 对比 (约 120.5k)"]
    LD --> Step1
    Step1 --> Step2["新增主力架构 B: complex_FreqConformer_LD\n模态全局流 + 谱去偏保频条纹 Conformer 残差流\n+ LD 软标签 + MTCL 对比 (约 156k)"]
```

### 2.1 消融模型 A：`complex_FreqResNet_LD_MTCL`（纯双约束头正交验证）

- **定位**：零主干改动，补齐 `{标量, LD} × {无对比, MTCL}` 的 $2 \times 2$ 正交消融表。
- **结构与契约**：
  - 显式声明 `DATASET_INPUT_NORM: bool = False`，复用 [`ScmDualStreamStem`](../scripts/network_training/neural/models/heads.py#L171-L226) / [`RbdDualStreamStem`](../scripts/network_training/neural/models/heads.py#L229-L278) 与 [`make_compact_complex_stream`](../scripts/network_training/neural/models/heads.py#L281-L290)。
  - 全局模值池化得到 `pooled`（`[B, 4C]`）：一路经 `projector` 输入 `GaussianLabelDistributionHead(K=64, sigma=0.12)` 输出期望距离 `pred_norm`（`[B, 1]`）；另一路经两层 `Linear -> GELU -> Linear` 并 $\ell_2$ 归一化投射至单位超球面 $\mathbb{S}^{63}$。
  - 通过无状态 [`forward_with_aux`](../scripts/network_training/neural/training_utils.py#L86-L107) 返回 `(pred_norm, {"logits": logits, "proj": u})`；`auxiliary_loss` 累加 `0.15 * L_KL_LD + 0.20 * L_MTCL`（当 `B >= 4` 时生效，$\tau_r = 0.08\text{ km}, \tau_f = 0.15$）。

### 2.2 主力架构 B：`complex_FreqConformer_LD`（模态-条纹双通路融合网络）

- **设计红线（防跨 CPA 过拟合）**：
  1. **严禁使用绝对频点位置编码（Absolute Positional Encoding）或展平全连接频轴映射**：防止网络死记 `before`（舰首向）与 `after`（舰尾螺旋桨向）的辐射谱高低频斜率差异（见 [`project-progress.md`](project-progress.md#L36) 历史教训）。
  2. **参数预算严格锁定在 `135k–175k`**：与 `aca_ResConformer`（`156.5k`）同量级，杜绝过参数化记忆。
  3. **模态通路优先的零初始化残差门控**：确保在 `F = 22` 非均匀导频（深浅双源混排）下不破坏既有垂直模态选择性。
- **数据流与算子细节**：
  1. **前端与双流复残差前两阶段共享**：输入经 `ScmDualStreamStem` / `RbdDualStreamStem` 生成深度互谱流 `x_depth` 与空间滞后 Toeplitz 流 `x_lag`。拆分为前两级高频分辨率阶段（步幅 `(1, 1)` 与 `(2, 1)`，空间维降为 `11`、**频率维保持 `100%` 原始分辨率 $F$**）与后两级模态汇聚阶段（步幅 `(2, 2)` 与 `(1, 2)`）。
  2. **通路一：垂直模态全局汇聚流 `h_modal`（`[B, 4C]`）**：后两级复残差输出取复模长并经 `AdaptiveAvgPool2d((1, 1))` 得到保留垂直简正波正交投影的模态表征 `h_modal`。
  3. **通路二：谱斜率去偏保频条纹流 `h_striation`（`[B, 4C]`）**：
     - 从第二级保频复特征 $Z \in \mathbb{C}^{B \times 2C \times E' \times F}$ 出发，提取两类平移协变频域特征：
       - **逐频去均值对数模谱**：沿通道与空间维对每个频点做样本内中心化标准化，剥离未知声源级与平滑谱斜率；
       - **邻频软白化共轭差频特征**：计算步长 $\delta \in \{1, 2\}$ 的跨频干涉项 $\operatorname{soft\_whiten}(Z(f+\delta)Z^*(f))$ 并沿空间维聚合，显式编码波导不变量条纹局部相位梯度。
     - 拼接投影为频域序列 `[B, F, D]`（`c=16` 时 `D = 48`），送入 **2 层无绝对位置编码的轻量 Conformer 块**（Macaron-FFN + 4 头自注意力 + `kernel=5` 深度可分离 `1D` 卷积），最后由**注意力加权池化 + 均值池化**汇聚为固定维向量 `h_striation`。
  4. **残差门控融合与双约束读出**：
     $$h_{\text{fused}} = \operatorname{LayerNorm}\big(h_{\text{modal}} + \tanh(\alpha) \cdot h_{\text{striation}}\big)$$
     其中可学习标量门控参数 $\alpha$ 初始化为 `0.0`（初始态精确等价于纯模态双流编码器），随后连接与模型 A 完全一致的 `GaussianLabelDistributionHead` + `MTCL` 超球面对比头。

---

## 三、小样本泛化评测协议设计（零重生成 HDF5）

为在不修改 `DatasetBundle` 字段契约、不重新生成任何 HDF5 的前提下系统评估小样本标注效率，引入确定性训练子集抽稀机制：

1. **轻量级配置扩展**：
   - 在 [`config.py`](../scripts/remote_workflow/config.py) 的 `[training]` 表新增可选字段 `train_subsample_stride`（默认 `1`，正整数；旧 TOML 缺省时自动取 `1` 保持 100% 向后兼容），同步透传至 [`neural/cli.py`](../scripts/network_training/neural/cli.py)（`--train-subsample-stride`）与 [`worker.py`](../scripts/remote_workflow/worker.py)。
   - 在 [`grnn/cli.py`](../scripts/network_training/grnn/cli.py) 侧同步支持可选 `reference_subsample_stride`（默认 `1`），使 `GRNN` 与神经网络在完全相同的稀疏采样密度下公平同台。
2. **保端点均匀抽稀规则**：
   - 先按既有 `periodic_blocked`（含 `val_gap_s` 双侧隔离带）切分出固定的 `train_idx` 与 `val_idx`；
   - 当 `stride > 1` 时，仅对 `train_idx` 执行有序步长抽样 `sub = train_idx[::stride]`，若 `train_idx[-1]` 未包含则并入末位端点，保证训练距离凸包上下界 `[r_min, r_max]` 不随抽稀而萎缩，同时 **`val_idx`（验证选模集）与 `test.h5`（跨侧盲测集）保持逐样本恒定**。
   - 检查点中的 `train_indices` 自然记录实际进入优化器的子集索引，断点续训校验契约天然闭环。
3. **四档样本规模梯度（硬性覆盖 `Q1–Q5` 全部五个标准象限）**：
   - `100%`（`stride = 1`）：`480–640` 训练窗（`1.0 s` 采样间隔，已落盘基线直接复用，仅跑新增架构或缺失种子）
   - `50%`（`stride = 2`）：`240–320` 训练窗（等效 `2.0 s` 稀疏轨迹）
   - `25%`（`stride = 4`）：`120–160` 训练窗（等效 `4.0 s` 稀疏轨迹）
   - `12.5%`（`stride = 8`）：`60–80` 训练窗（等效 `8.0 s` 极稀疏标注，贴合真实海试稀疏打标场景）

---

## 四、实施步骤、并行分工与验证门禁

严格遵循 [`AGENTS.md`](../AGENTS.md) 三层隔离与**单写者（Single-Writer）并行子线程规范**，按四个阶段推进：

### 阶段 1：代码实现与契约单测（本地并行编辑）

| 执行单元 | 独占写入文件范围（互不重叠） | 具体交付内容 |
|---|---|---|
| **子线程 W1（神经模型层）** | `scripts/network_training/neural/models/{heads.py,configs.py,complex_freq_resnet_ld_mtcl.py,complex_freq_conformer_ld.py}` | 抽取共享 `mtcl_contrastive_loss` 至 `heads.py`；实现消融模型 A 与主力架构 B；校验 `RBD/SCM` 及 `F=22/64` 参数预算（`<= 180k`）与无状态辅助损失契约 |
| **子线程 W2（训练抽稀与 GRNN 对齐）** | `scripts/network_training/neural/{cli.py,training.py,tests/test_network_contracts.py}`、`scripts/network_training/grnn/{cli.py,tests/test_grnn_contracts.py}` | 实现 `--train-subsample-stride` 与 `--reference-subsample-stride` 保端点抽稀逻辑；补充参数量上限、形状不变性与抽稀边界单元测试 |
| **主线程（全局注册表、调度与预设）** | `scripts/network_training/{catalog.py,neural/model.py}`、`scripts/remote_workflow/{config.py,worker.py,validation/quick.py,tests/test_run.py,presets/}` | 注册 2 个新架构（单路 `10` 神经 / `13` 总架构，双路 `26` 槽位）；更新 `quick.py` 与 `test_run.py` 槽位断言；生成小样本协议预设 `presets/small_sample_generalization/` |

### 阶段 2：远端 `haiqin` 门禁校验（硬性前置条件）

在发起任何正式实验前，主线程在 `haiqin` 执行全套静态、数值与 GPU 前反向门禁：

```bash
./scripts/run.sh base_pack validate --suite quick
```

要求全部语法、三层隔离、20 个神经模型实例（`RBD/SCM × 10`）CUDA 前向/反向梯度及无状态辅助损失检查 `100% PASS`。

### 阶段 3：两批次远端受控实验矩阵（最低必跑范围：`Q1–Q5` 全五象限）

**实验覆盖铁律**：任何网络结构优化版本及小样本对比实验，**至少须完整跑满 `Q1–Q5` 全部五个标准象限**（`Q1` 窄带正向 `SCM`、`Q2` 窄带反向 `SCM`、`Q3` 宽带正向 `SCM`、`Q4` 宽带反向 `SCM`、`Q5` 窄带正向 `RBD`），严禁仅挑局部优势象限评测。

1. **Batch 1 — 全量单侧（`100%` 标注窗）`Q1–Q5` 全五象限架构消融定型（100% 命中缓存 HDF5，预计耗时 `~35 min`）**：
   - 使用 [`presets/academic_baselines/protocols/`](../scripts/remote_workflow/presets/academic_baselines/protocols/) 既有协议，对 `complex_FreqResNet_LD_MTCL` 与 `complex_FreqConformer_LD` 完整执行 **`Q1–Q4`（`SCM` × 3 种子 `{2026, 2027, 2028}`）+ `Q5`（`RBD` × 3 种子 `{2026, 2027, 2028}`，每模型 `15` 组）**；同时为对比锚点补齐 `Q5` 的 `{2027, 2028}` 种子，使五象限全部具备严格的 3 种子统计均值与标准差。
   - **阶段准出判据**：
     - `complex_FreqConformer_LD` 的 `SCM` 四象限（`Q1–Q4`）综合平均 `MAE` 须由 `96.5 m` 进一步压降至 **`< 90.0 m`**（目标区间 **`80–88 m`**）；
     - 宽带反向 `Q4` 平均 `MAE` 须由 `97.3 m` 压降至 **`< 85.0 m`**，同时 `Q1/Q2/Q3` 相对 `complex_FreqResNet_LD` 不出现显著退化（退步 `<= 2.5 m`）；
     - 波束域辅线 `Q5`（`RBD`）平均 `MAE` 须较 `complex_FreqResNet_LD`（`101.2 m`）显著回落改善（目标 **`<= 88.0 m`**，验证双通道架构普适性）。
   - *注：若 Batch 1 中保频 Conformer 分支在 `Q1–Q5` 任一象限出现异常，凭模型 A 与模型 B 单变量消融直接定位超参（门控初值、层数 `1 vs 2` 或差频步长），调优仅限 `periodic_blocked` 验证集 `RMSE` 选模，严禁触碰 `test.h5` 调参。*
2. **Batch 2 — `Q1–Q5` 全五象限小样本标注效率退化曲线基准（`50% / 25% / 12.5%`）**：
   - 在 **`Q1`、`Q2`、`Q3`、`Q4`（`SCM`）与 `Q5`（`RBD`）全部五个象限**上执行 `50% / 25% / 12.5%` 三档抽稀评测（神经模型每档 3 种子，抽稀后单次训练仅 `15–30 s`；确定性 `GRNN` 每档单次运行仅 `~3.5 s`）。
   - 参评对象（6 模型）：`complex_FreqConformer_LD`、`complex_FreqResNet_LD`、`complex_FreqResNet`（标量对照）、`aca_ResConformer`（前沿实值注意力对照）、`niu_Classifier`（MLP 软分类对照）及 `GRNN`（核记忆对照；`RBD` 同步纳入 `complex_CNN` 历史对照）。

> [!NOTE]
> **预留可选扩展（Phase R2.5 物理频谱伸缩增广）**：若完成 Batch 1–2 后希望在纯单侧数据下进一步削减窄带 `Q1/Q2` 的跨 CPA 海底斜坡系统偏差 `Bias`（`-88 m / +108 m`），可单独开启基于波导不变量比例重采样 $f' = (1 + \eta)f$ 的训练时物理频谱增广实验；默认先不混入本轮纯架构对比，确保架构净收益归因绝对干净。

### 阶段 4：专题三报告与全仓文档同步

- 产出 `doc/report/03-small-sample-architecture-report.md` 及配套 `300 DPI` 诊断图件（`Q1–Q5` 五象限架构消融对比图、`Q4/Q5` 轨迹修复对比图、`Q1–Q5` 全象限 `100%–12.5%` 小样本退化曲线图、残差门控权重与频域注意力可视化）。
- 同步更新 [`project-progress.md`](project-progress.md)、[`doc/README.md`](README.md)、[`neural-models.md`](guides/network_training/neural-models.md)、[`AGENTS.md`](../AGENTS.md)，并一并修正 `[31]` Ge et al. (*JASA*, 2022, 151(6), 4140) 的期刊引文笔误。

---

## 五、待确认决策项

`Q1–Q5` 全五象限覆盖已设为硬性必跑基线，仅剩以下两项细化确认：

1. **新增架构注册策略**：
   - **默认方案（推荐）**：同时注册消融过渡模型 `complex_FreqResNet_LD_MTCL` 与主力融合模型 `complex_FreqConformer_LD`（共新增 2 个架构），使论文 $2 \times 2 + 1$ 消融表永久可复现；
   - **精简备选**：仅正式注册主力模型 `complex_FreqConformer_LD`（通过配置开关验证内部消融），保持模型目录更紧凑。
2. **`Q5`（`RBD` 波束域）随机种子粒度**：
   - **默认方案（推荐）**：将 `Q5` 从前序报告的单种子 `{2026}` 升级为与 `Q1–Q4` 完全对齐的 **3 种子 `{2026, 2027, 2028}`**（连同核心对照锚点补齐仅增数分钟耗时），消除单种子波动；
   - **最小兼容备选**：`Q5` 仅跑历史单种子 `{2026}` 与专题二报告表 7 直接对齐。
