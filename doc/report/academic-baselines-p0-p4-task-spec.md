# SwellEx-96 学界代表性方法同协议复刻与对比实验任务书（P0–P4）

> [!IMPORTANT]
> **任务定位与边界声明**
> - **核心目标**：在不改动现有历史对照 [`ComplexRangeCNN`](../../scripts/network_training/neural/models/complex_cnn.py) 与新主干 [`ComplexFreqResNet`](../../scripts/network_training/neural/models/complex_freq_resnet.py) 实现的前提下，一次性完成 **P0–P4 五级学界代表性方法**在完全相同 HDF5 特征、`BestPrep` 预处理与零泄漏跨 CPA 双向协议下的复刻与对比评测。
> - **P0–P4 梯队映射说明**：前序讨论将可复现基线划分为 `P0–P3` 四级，本任务书结合 [文献汇编](../papers_reference/README.md) 与 [技术演进路线图](next-stage-roadmap.md) `Phase R2`，将 2026 年代表性的**多任务位置对比学习范式（MTCL-Net `[35]`）**补齐为 **`P4`**，完整覆盖“实值深层残差 / 核回归（`P0`）→ 经典物理匹配场（`P1`）→ 离散分类与高斯软标签分布（`P2`）→ 实值能量-相位解耦与自注意力（`P3`）→ 连续距离对比正则（`P4`）”五大主流技术路线。
> - **执行环境**：本地仅编辑代码、配置与文档；所有单元验证、拷贝场数值计算、GPU 训练、预测与图件渲染均通过 `./scripts/run.sh base_pack ...` 在远端 `haiqin` 冻结 `uv` CUDA 环境中执行。未经用户明确要求，不执行 `git commit` 或 `git push`。

---

## 一、已完成基线坐标与 P0–P4 总体规划

### 1.1 已落盘冻结锚点（严禁重复跑或篡改）

以下基准已在远端 `haiqin` 完成验证并回传至本地 `output/data/`，直接作为本次对比表的固定参照列（指标详见 [project-progress.md](../project-progress.md) 与 [scm-multisnapshot-report.md](scm-multisnapshot-report.md)）：

1. **历史对照 `complex_CNN`（[`ComplexRangeCNN`](../../scripts/network_training/neural/models/complex_cnn.py)，`125.2k` 参数）**：
   - 窄带 `deep+shallow S1`（`BestPrep`，`SCM`，3 种子）：`before -> after` **MAE `92.2 ± 7.5 m` / RMSE `123.1 ± 8.5 m` / Bias `-90.0 ± 9.0 m`**；`after -> before` **MAE `156.1 ± 10.3 m` / RMSE `174.9 ± 11.4 m` / Bias `+110.7 ± 4.5 m`**。
   - 宽带 `mel-64 W9`（`BestPrep`，`SCM`，3 种子）：`before -> after` **MAE `101.9 ± 4.2 m` / RMSE `132.4 ± 3.0 m` / Bias `-97.6 ± 5.2 m`**；`after -> before` **MAE `91.3 ± 3.1 m` / RMSE `112.4 ± 2.6 m` / Bias `+70.4 ± 4.6 m`**。
2. **新主干模型 `complex_FreqResNet`（[`ComplexFreqResNet`](../../scripts/network_training/neural/models/complex_freq_resnet.py)，`108.0k` 参数）**：
   - 窄带 `deep+shallow S1`（`BestPrep`，`SCM`，3 种子 `{74f8631a, f99c8e78, d13141f7}` / `{e70accff, 81121017, 37a34b06}`）：`before -> after` **MAE `85.1 ± 5.1 m` / RMSE `120.4 ± 0.2 m` / Bias `-77.4 ± 5.6 m`**；`after -> before` **MAE `136.5 ± 5.1 m` / RMSE `166.1 ± 9.4 m` / Bias `+95.4 ± 6.7 m`**。
   - 宽带 `mel-64 W9`（`BestPrep`，`SCM`，3 种子 `{20244ab1, 9922d627, 07eaaa61}` / `{9a0e8704, 6d86a9e6, fc09421d}`）：`before -> after` **MAE `77.5 ± 4.1 m` / RMSE `118.9 ± 3.5 m` / Bias `-42.2 ± 10.5 m`**；`after -> before` **MAE `131.5 ± 6.7 m` / RMSE `155.1 ± 9.0 m` / Bias `+24.8 ± 8.5 m`**（中场 RMSE `75.5 ± 10.1 m`，首尾受 `480` 训练窗边界压缩影响）。
3. **经典核回归 `GRNN`（[`GrnnRegressor`](../../scripts/network_training/grnn/model.py)，对标 Wang & Peng *JASA* 2018 `[4]`）**：
   - 已完成 `SCM` 路 `S1 before -> after`（`MAE 176.6 m / RMSE 194.5 m`）、`mel-64 W9 before -> after`（`MAE 82.8 m / RMSE 103.5 m`）与 `mel-64 W9 after -> before`（`MAE 96.4 m / RMSE 115.7 m`）；仅需在 `P0` 补齐缺失象限。

### 1.2 P0–P4 复刻任务全景矩阵

```mermaid
flowchart LR
    P0["P0 内置基线拉齐\nResNet18 / ResNet50 / GRNN"] --> P1["P1 经典物理匹配场\nBartlett MFP & LFDMFP"]
    P1 --> P2["P2 分类与软标签范式\nNiu 2017 & Ge 2022 LD"]
    P2 --> P3["P3 能量-相位解耦注意力\nACA-Net 风格 ResConformer"]
    P3 --> P4["P4 位置对比学习范式\nZhao 2026 MTCL-Net"]
    P4 --> Report["统一汇总诊断与报告落盘\ndoc/report/"]
```

**表 1：P0–P4 复刻模块、对标文献与核心科学问题总表**

| 阶段 | CLI / 模块标识（建议） | 对标代表性文献（引自 [papers_reference](../papers_reference/README.md)） | 核心算子特征 | 旨在回答的核心审稿问题 |
|---|---|---|---|---|
| **`P0`** | `ResNet18`, `ResNet50`, `GRNN`（仓库已内置） | Niu et al. (*JASA* 2019) `[7]`；Wang & Peng (*JASA* 2018) `[4]` | `11M/23M` 参数实值 2D-ResNet；5 折 CV 寻优高斯核回归 | 大参数通用实值残差网络与无参核回归在最新零泄漏协议下的真实水位是多少？ |
| **`P1`** | `Bartlett_MFP`, `LFDMFP`（非训练物理评估流） | Musil et al. (1999) `[1]`；Gemba et al. (2017) `[29]`；Song et al. (2024) `[21]` | 基于 [`input_kraken.env`](../../simulation/kraken/input_kraken.env) 三层地声模型的简正波拷贝场匹配与线性差频匹配 | 不依赖训练标签的经典物理匹配场与差频降敏处理，在跨 CPA 斜坡失配下表现如何？ |
| **`P2`** | `niu_Classifier`, `complex_FreqResNet_LD` | Niu et al. (*JASA* 2017) `[2]`；Ge et al. (*JASA* 2022) **LD-TL `[31]`** | $K=64$ 距离锚点离散分类概率期望读出；高斯软标签分布 `KLDivLoss` 引导回归 | 经典“分类优于直接回归”结论在当前数据上是否成立？软标签能否消除 `after->before` 边界收缩？ |
| **`P3`** | `aca_ResConformer` | Vo et al. (*EUSIPCO* 2025) **ACA-Net `[25]`**；Yan et al. (*JASA* 2026) `[34]` | 对角 Log-Energy（含可学习逐频 AGC）+ 软白化实值相位双流 + 轻量频域 Conformer | 同样输入一份 HDF5，“实值能量/相位分流 + 自注意力”与“复值多尺度残差 + Toeplitz 双流”孰优？ |
| **`P4`** | `mtcl_Net` | Zhao et al. (*Remote Sensing* 2026) **MTCL-Net `[35]`** | 复/实特征主干 + $\ell_2$ 投影头 + 批内连续物理距离差 $|r_i - r_j|$ 对比正则 + 回归头 | 位置对比学习能否压制浅海简正波干涉周期性旁瓣并降低跨 CPA 偏置？ |

---

## 二、统一实验协议与控制变量硬约束

为彻底消除“不同论文测试条件不一”的可比性争议，**P0–P4 所有模型必须共享完全一致的数据集切片、预处理与指标计算器**：

1. **统一特征生成与预处理（锁定 `BestPrep`）**：
   - 事件与采样：`event_name = "S5"`，`ctd_file = "i9605.prn"`，`fs = 1500`，`split_strategy = "range_overlap"`，`half_duration_s = 800.0`，`gap_s = 15.0`。
   - 时频调理：`signal_centering = "per_window"`，`fft_window = "hann"`，`training.normalize_input = false`（*公平性附加检查*：对实值 `ResNet18/50`，在 `S1 before->after` 种子 `2026` 上额外跑一组 `normalize_input = true` 验证输入幅值尺度敏感性，报告中同时列出或取其较优设定以免造成不公平压制）。
2. **四大标准评测象限（主线 `SCM`，辅线检验 `RBD` 兼容性）**：
   - **象限 Q1（窄带正向）**：`frequency_selection_modes = ["deep", "shallow"]`（22 频点），单快拍 `S1`（`duration=1.0, step=1.0, ns=1, ov=0`），`train_side = "before"`（训练/验证 `640/160`，测试 `after` 侧 `700` 窗，`val_gap_s = 1.0`）。
   - **象限 Q2（窄带反向）**：同上窄带 `S1`，`train_side = "after"`（训练/验证 `560/140`，测试 `before` 侧 `800` 窗，`val_gap_s = 1.0`）。
   - **象限 Q3（宽带正向）**：`frequency_selection_modes = ["mel"]`（`1..750 Hz` 64 频点），多快拍 `W9`（`duration=1.0, step=0.5, ns=17, ov=15`, $T_{\text{eff}} = 9.0\text{ s}$，帧移 $\Delta T = 1.0\text{ s}$），`train_side = "before"`（训练/验证 `528/160`，测试 `after` 侧 `700` 窗，`val_gap_s = 9.0`）。
   - **象限 Q4（宽带反向）**：同上宽带 `mel-64 W9`，`train_side = "after"`（训练/验证 `480/140`，测试 `before` 侧 `800` 窗，`val_gap_s = 9.0`）。
   - **辅线 Q5（`RBD` 双通道验证）**：在 `Q1`（窄带 `S1 before -> after`，种子 `2026`）上对所有支持双路输入的神经基线同步运行 `RBD` 评测，检验各架构在已波束形成特征上的表现。
3. **随机种子、训练超参与“数据协议 × 模型架构”正交模块化**：
   - 所有神经网络基线在每个象限均独立运行 **3 个随机种子 `{2026, 2027, 2028}`**（确定性方法 `GRNN`、`Bartlett_MFP`、`LFDMFP` 仅需运行 `seed = 2026` 1 次）；优化器与调度统一对齐 `epochs = 100`、`batch_size = 64`、`lr = 3e-4`、`weight_decay = 1e-4`、`val_split_mode = "periodic_blocked"`、`val_fraction = 0.20`、`loss_space = "km"`、`huber_beta = 0.5`。
   - **配置层正交解耦（拒绝按模型复制粘贴 TOML）**：充分利用 [`pack_cli.py`](../../scripts/remote_workflow/pack_cli.py) 与 [`remote.py`](../../scripts/remote_workflow/remote.py) 原生支持的 `--config <协议.toml> --method SCM|RBD --network <ARCH>` 笛卡尔选择能力，在 `scripts/remote_workflow/presets/academic_baselines/protocols/` 下**仅维护 13 份纯“数据象限 × 种子”协议配置**（`q1_s1_before`、`q2_s1_after`、`q3_mel64_w9_before`、`q4_mel64_w9_after` × 3 种子共 12 份 + `q1_s1_before_norm_input_s2026` 公平性对照 1 份）。执行时通过 `--method` 与 `--network` 动态注入单个被测模型：每次调用照常生成独立 `run_id`（`...-SCM-<ARCH>-<token>`）与独立隔离的 `output/{data,figure}/<run_id>/`，且 100% 命中 `haiqin` 缓存 HDF5——实现**新增模型零新增 TOML、新增数据集零改动模型代码**。
4. **全维度评价指标**：
   - 统一由 [`metrics_contract.py`](../../scripts/remote_workflow/metrics_contract.py) 与预测 CSV 汇总：`Val RMSE`、`Test MAE`、`Test RMSE`、`Debiased RMSE`、`Signed Bias`、`MAPE (%)`、`P95 Error`，以及 `Near (< 1.15 km)`、`Mid (1.15–1.65 km)`、`Far (>= 1.65 km)` 三个径向运动学区间 RMSE。

---

## 三、分阶段（P0–P4）技术设计与模块化实现规范

### 3.0 数据层与模型层可插拔模块化总契约

所有新增代码必须严格遵守以下四条模块化边界，杜绝跨层硬编码与隐式状态耦合：

1. **数据生成与消费单向隔离**：`data_processing` 只负责输出标准 HDF5；所有 `P0–P4` 模型仅消费 `DatasetBundle`（`/X`、`/y_range_km`、`/selected_freq_hz`、`/element_depths_m` 等契约字段），模型变动绝不触发 [`worker.py`](../../scripts/remote_workflow/worker.py) 中的 HDF5 缓存重算。
2. **注册表自描述与分派去分支化**：
   - 废除 [`neural/model.py`](../../scripts/network_training/neural/model.py) 中 `not name.endswith("complex_freq_resnet_range")` 的模型名字符串硬编码，改为由每个模型类显式声明类属性 `DATASET_INPUT_NORM: bool`（注册表自动读取）；
   - 将 [`catalog.py`](../../scripts/network_training/catalog.py) 与 [`model_plan.py`](../../scripts/remote_workflow/model_plan.py) 中硬编码的 `if architecture == "GRNN"` 升级为统一的声明式入口映射表（区分 `neural` 可训练族与 `grnn`/`mfp` 非梯度评估族），避免在调度器中堆叠模型名 `if/elif`。
3. **无状态多任务训练协议（禁止 `self._last_*` 缓存）**：所有神经模型保持 `forward(x) -> [batch, 1]` 纯函数推理接口；需要额外训练目标的模型（`P2`、`P4`）统一实现无状态可选协议 `forward_with_aux(x) -> tuple[Tensor, dict[str, Tensor]]` 与 `auxiliary_loss(aux, y_norm, y_km) -> Tensor`，[`run_epoch`](../../scripts/network_training/neural/training_utils.py) 通过协议检测自动调用，模型实例严禁跨步缓存 batch 张量。
4. **模型单文件独立与公共积木下沉**：每个架构独立成模块，严禁跨模型文件导入其他具名模型类的私有实现；若需复用物理前端或软标签读出头，必须抽离至独立的公共积木模块（如 `neural/models/heads.py`），且不改动既有对照模型文件。

### 3.1 P0：仓库内置基线拉齐（`ResNet18` / `ResNet50` / `GRNN`）

- **代码改动**：零模型代码改动，直接复用 13 份 `protocols/*.toml` 协议预设配合 `--method` / `--network` 启动。
- **执行清单**：
  1. `ResNet18` 与 `ResNet50`：覆盖 `Q1–Q4`（`SCM`，各 3 种子 = 24 组）+ `normalize_input = true` 公平性对照（`Q1` 种子 `2026` 2 组）+ `Q5`（`RBD` 种子 `2026` 2 组），共 28 组快速运行。
  2. `GRNN`：补齐 `Q2`（`SCM S1 after -> before`）及 `RBD` 路 `Q1/Q2` 锚点，共 3 组运行。

### 3.2 P1：经典物理匹配场基线（`Bartlett_MFP` 与 `LFDMFP`）

- **三层隔离与环境参数外置设计**：
  - 依据 [AGENTS.md](../../AGENTS.md)，`network_training` **严禁导入 `scipy`、`Origindata`、`data_processing.generation_core` 或 `remote_workflow`**，且**严禁在 `mfp/` 算法源码中硬编码 SWellEx-96 海试环境常数**。
  - 在 `scripts/network_training/mfp/` 下建立与 [`grnn/`](../../scripts/network_training/grnn/) 平级的通用分层波导匹配场子包（含独立 `env_parser.py`、`normal_mode.py`、`processors.py`、`bindings.py`、`main.py`）：波导参数统一通过外部 `.env` 环境文件（默认指向随快照自动同步的 [`simulation/kraken/input_kraken.env`](../../simulation/kraken/input_kraken.env)）注入，接收深度与工作频率严格从输入 HDF5 的 `/element_depths_m` 与 `/selected_freq_hz` 动态读取。
  - **TOML 配置向后兼容**：在 [`config.py`](../../scripts/remote_workflow/config.py) 中将 `[mfp]` 设计为**带完整默认值的可选表**（缺省自动填充默认网格与 `env_file = "simulation/kraken/input_kraken.env"`，声明时严格校验字段），保证仓库已有的 109 份历史 `.toml` 零修改通过 `validate_config`。
- **拷贝场生成与简正波物理校验**：
  - 首先在远端 `haiqin` 上检查是否已安装 Acoustic Toolbox（`kraken` / `krakenc` / `field`）；若未安装外部二进制，则由 `env_parser.py` 解析 [`input_kraken.env`](../../simulation/kraken/input_kraken.env) 定义的多层波导（`0..216.5 m` 实测 SSP 水体层、`216.5..240.0 m` 沉积层、`240.0..1040.0 m` 泥岩层、`>=1040.0 m` 基底半空间），交由纯 `numpy` / `torch.linalg` 有限差分 Sturm-Liouville 本征求解器（含一阶微扰衰减 $\alpha_p$）计算水平波数 $k_{rm}(f)$ 与模态深度函数 $\Psi_m(z, f)$，单测校验与 [`MP_Bartlett_sim_kraken.m`](../../simulation/kraken/kraken_ref/MP_Bartlett_sim_kraken.m) 格林函数公式一致。
  - 搜索网格（由 `[mfp]` 配置驱动，可按实验覆盖）：距离 $r \in [0.50, 2.50]\text{ km}$（步长 `5 m`，401 点）× 声源深度 $z_s \in [4.0, 100.0]\text{ m}$（步长 `2 m`，49 点）。
- **`SCM` / `RBD` 双路输入适配与两类处理器**：
  - `bindings.py` 提供特征域适配器：`SCM` 路直接重构测量上三角互谱为阵元域厄米矩阵 $\hat{\mathbf{R}}(f)$；`RBD` 路按 HDF5 元数据将阵元域拷贝场 $\mathbf{w}(z_s, r, f)$ 经同一转向矢量投影至波束域响应后做归一化复内积匹配，保持 CLI `--method RBD|SCM` 统一契约。
  1. **`Bartlett_MFP`（对标 `[1, 29]`）**：按频点 $\ell_2$ 归一化拷贝场 $\tilde{\mathbf{w}}(z_s, r, f) = \mathbf{w} / \|\mathbf{w}\|_2$，最大化非相干多频模糊度表面：

     $$\hat{r} = \arg\max_{r} \max_{z_s} \frac{1}{F}\sum_{f} \Re\left(\tilde{\mathbf{w}}^H(z_s, r, f)\hat{\mathbf{R}}(f)\tilde{\mathbf{w}}(z_s, r, f)\right)$$

  2. **`LFDMFP`（对标 Song et al. *Remote Sensing* 2024 `[21]` 频差匹配思想）**：对有序频点对 $(f_a, f_b)$（$0 < f_b - f_a \le \Delta f_{\max}$，默认 `25 Hz`）构造阵元间差频互相关项 $D_{ij}^{\text{meas}}(f_a, f_b) = \hat{R}_{ij}(f_b)\hat{R}_{ij}^*(f_a)$ 与归一化差频拷贝互谱 $D_{ij}^{\text{rep}}(z_s, r; f_a, f_b)$ 做内积求和寻峰，检验差频降频对跨 CPA 水深失配的缓解作用。

### 3.3 P2：离散分类与高斯软标签分布范式（Niu 2017 `[2]` & Ge 2022 `[31]`）

- **训练循环无状态扩展契约（供 `P2` 与 `P4` 共用）**：
  - 修改 [`scripts/network_training/neural/training_utils.py`](../../scripts/network_training/neural/training_utils.py#L85-L96) 中的 `run_epoch`：保持 `model(x)` **严格返回 `[batch, 1]` 有限归一化预测张量**不变（确保 `predict`、检查点与推理端 100% 零改动）；当模型实现无状态协议 `forward_with_aux(x)` 与 `auxiliary_loss(aux, y_norm, y_km)` 时，在 `run_epoch` 内解包 `(pred_norm, aux)` 并将返回的辅助损失叠加至主损失（现有 4 个模型无此协议，行为逐比特不变）。
  - 将可复用的 $K$ 锚点高斯软标签概率期望读出头抽离为公共组件 `neural/models/heads.py:GaussianLabelDistributionHead`，供不同骨干自由组合。
- **新增两个注册架构（均显式声明 `DATASET_INPUT_NORM`）**：
  1. **`niu_Classifier`（注册名 `niu_classifier_range` / `scm_niu_classifier_range`，复刻 `[2]`）**：
     - 采用多频特征规范化 + 三层前馈分类主干（含 `LayerNorm`、`GELU`、`Dropout`），接入 `GaussianLabelDistributionHead` 输出归一化距离区间 $[-2.2, +2.2]$ 上均匀划分的 $K = 64$ 个距离类别锚点 $\{a_k\}_{k=1}^{64}$ 的 logits $\mathbf{z} \in \mathbb{R}^{B \times K}$。
     - `forward(x)` 返回可微概率加权期望距离 $\hat{y}_{\text{norm}} = \sum_{k=1}^{K} \operatorname{softmax}(\mathbf{z})_k a_k \in \mathbb{R}^{B \times 1}$；`auxiliary_loss` 计算目标高斯软分类分布 $q_k \propto \exp(-(a_k - y_{\text{norm}})^2 / 2\sigma_{\text{cls}}^2)$（$\sigma_{\text{cls}} = 0.08$）的 `KLDivLoss`（配合主回归 `SmoothL1` 保持物理尺度校准）。
  2. **`complex_FreqResNet_LD`（注册名 `complex_freq_resnet_ld_range` / `scm_complex_freq_resnet_ld_range`，融合 `[31]` 软标签头）**：
     - 保持原 [`complex_freq_resnet.py`](../../scripts/network_training/neural/models/complex_freq_resnet.py) 零改动，在独立模块 `complex_freq_resnet_ld.py` 中组合同等双流多尺度复残差特征编码器与 `GaussianLabelDistributionHead`（$K = 64$，$\sigma_{\text{LD}} = 0.12$，约对应物理标准差 `45 m`），验证软标签概率分布对 `mel-64 W9 after -> before` 极端距离向均值收缩的抑制效果。

### 3.4 P3：实值能量-相位解耦 + 自适应增益与自注意力基线（对标 `ACA-Net [25]` & `[34]`）

- **注册名**：`aca_ResConformer`（`aca_res_conformer_range` / `scm_aca_res_conformer_range`），显式声明类属性 `DATASET_INPUT_NORM = False`（参数量控制在 `120k–220k`，与 `ComplexRangeCNN` / `ComplexFreqResNet` 同量级）。
- **架构组成（严格基于同一 HDF5 输入，独立封装于 `aca_res_conformer.py`）**：
  1. **对数能量与可学习逐频 AGC 流（借鉴 `[25]`）**：提取 `SCM` 对角元自功率（或 `RBD` 阵元功率）的对数谱 $\log(P(i, f) + 10^{-6}) \in \mathbb{R}^{B \times 1 \times E \times F}$，经可学习自适应增益控制模块（逐频带仿射缩放 + Sigmoid 门控归一化）与 3 层实值 `Conv2d` 残差块提取能量条纹特征。
  2. **GCC-PHAT 风格实值相位流（借鉴 `[25]`）**：在 `[E, F]` 垂直多基线与空间滞后互谱上做软幅度白化提取实值余弦/正弦相位图，经 3 层纯实值 `Conv2d` 残差块（不使用 `ComplexConv2d`）提取到达角时延特征。
  3. **频域轻量 Conformer 编码与注意力池化（借鉴 `[25, 34]`）**：融合双流并沿空间维池化得到频域序列 $\mathbf{H} \in \mathbb{R}^{B \times F' \times C}$，堆叠 2 个轻量 Conformer 块（Macaron FFN + 4 头自注意力 + Depthwise `1D` 卷积），经注意力加权池化输出 `[batch, 1]`。

### 3.5 P4：多任务位置对比学习网络（复刻 `MTCL-Net [35]`）

- **注册名**：`mtcl_Net`（`mtcl_net_range` / `scm_mtcl_net_range`），显式声明类属性 `DATASET_INPUT_NORM = False`，独立封装于 `mtcl_net.py`。
- **架构与无状态对比损失设计（对标 `[35]`）**：
  1. **共享编码器与双任务分支**：采用物理空间重排残差卷积编码器提取全局表征 $\mathbf{h}_i \in \mathbb{R}^{C}$；分支一经 MLP 输出归一化距离预测 $\hat{y}_{\text{norm}, i} \in \mathbb{R}^{1}$，分支二（仅在 `forward_with_aux` 中返回 `aux={"proj": u}`）经两层投影头加 $\ell_2$ 归一化输出单位超球面嵌入 $\mathbf{u}_i \in \mathbb{S}^{63}$。
  2. **连续距离感知批内对比损失（Position-Aware Contrastive Loss）**：在 `auxiliary_loss(aux, y_norm, y_km)` 中，当训练批 $B \ge 4$ 时记样本对真实物理距离差 $d_{ij} = |y_{\text{km}, i} - y_{\text{km}, j}|$，构造连续距离亲和度分布 $p_{ij} = \frac{\exp(-d_{ij} / \tau_r)}{\sum_{k \neq i}\exp(-d_{ik} / \tau_r)}$（温度 $\tau_r = 0.08\text{ km}$）与特征余弦相似度分布 $q_{ij} = \frac{\exp(\mathbf{u}_i^\top \mathbf{u}_j / \tau_f)}{\sum_{k \neq i}\exp(\mathbf{u}_i^\top \mathbf{u}_k / \tau_f)}$（$\tau_f = 0.15$），返回对齐损失 $\mathcal{L}_{\text{MTCL}} = \lambda_{\text{cl}} \operatorname{KL}(p \| q)$（$\lambda_{\text{cl}} = 0.25$），强制特征流形几何与物理距离单调同构。

---

## 四、工程契约护栏与推荐执行步骤

### 4.1 架构与向后兼容硬性护栏

1. **既有源码零破坏与模型间零私有依赖**：严禁修改 [`complex_cnn.py`](../../scripts/network_training/neural/models/complex_cnn.py)、[`complex_freq_resnet.py`](../../scripts/network_training/neural/models/complex_freq_resnet.py)、[`resnet.py`](../../scripts/network_training/neural/models/resnet.py) 及已落盘的 `presets/scm_multisnapshot/`、`presets/complex_freq_resnet/`；新模型严禁跨文件导入其他具名模型类的私有成员，共用读出头统一置于 `neural/models/heads.py`。
2. **历史 `selected` 运行与旧配置 100% 兼容**：[`visualization/results.py:recorded_model_plan`](../../scripts/remote_workflow/visualization/results.py#L36-L47) 会按 `report["selection"]` 重建计划。保留原有架构相对顺序不变，将新增神经架构插入 `catalog.py:ARCHITECTURES` 的 `GRNN` 之前（`MFP` 非训练评估器与 `GRNN` 同级置于末尾），并将 `[mfp]` 实现为 [`config.py`](../../scripts/remote_workflow/config.py) 的可选带默认值表，确保既有 `106` 组 `selected` 运行与 `109` 份历史 `.toml` 100% 通过校验。
3. **注册与测试闭环**：遵循 [extension-guide.md](../guides/network_training/extension-guide.md)，同步更新 `catalog.py`、`neural/model.py`（类属性驱动 `DATASET_INPUT_NORM`）、`neural/models/configs.py`、`validation/quick.py`、顶层预设及 `scripts/{network_training,remote_workflow}/**/tests/` 中的注册表断言与单测。
4. **防沙箱与系统杂项污染**：本地触发 `./scripts/run.sh` 时按终端规则先尝试默认沙箱模式，若 `uv` 访问 `~/.local/share/uv/python` 受限再保持相同 `toolSummary` 申请脱离沙箱执行；落盘后执行 `find /Volumes/exDateDisk/projects/SwellEx -name '._*' -delete` 清理外置磁盘生成的 AppleDouble 文件。

### 4.2 推荐分步执行流水线

1. **Step 1（13 份纯协议预设落盘 + P0 现成基线先行）**：编写 `presets/academic_baselines/protocols/*.toml`（13 份与模型解耦的纯数据象限 × 种子协议预设），通过 `--method` + `--network` 在 `haiqin` 上跑完 `ResNet18`、`ResNet50` 与补齐版 `GRNN`，率先锁定零代码改动的内置学界基准数据。
2. **Step 2（P1–P4 模块编码与单测）**：按第 3.0–3.5 节依次实现 `P1`（通用环境解析 + 简正波 `mfp/`）、`P2`（公共 `heads.py` + `niu_Classifier` + `complex_FreqResNet_LD` + `run_epoch` 无状态 `forward_with_aux` 协议）、`P3`（`aca_ResConformer`）、`P4`（`mtcl_Net`）及配套契约单测。
3. **Step 3（远端全量契约门禁）**：运行 `./scripts/run.sh base_pack validate --suite quick`，确保全部单元测试、历史配置兼容校验、数据生成数值校验、检查点序列化及新旧全部模型 CUDA 正反向梯度检查 `PASS`（`exit 0`）。
4. **Step 4（P1–P4 远端正交矩阵评测）**：直接复用同一批 13 份 `protocols/*.toml`，通过 `--method SCM|RBD --network <ARCH>` 依次在 `haiqin` 上执行 `P1–P4` 并回传校验（100% 命中缓存 HDF5，单次神经网络运行约 `45–75 s`）。
5. **Step 5（统计制图与报告沉淀）**：
   - 在 `doc/report/figures/` 下生成高分辨率对比统计图（正反向全局指标柱状误差棒图、运动学 Near/Mid/Far 分区雷达/热力图、典型跨 CPA 距离预测轨迹叠加图、误差经验分布曲线 ECDF）；
   - 撰写完整实验报告 `doc/report/academic-baselines-comparison-report.md`（标题格式与本目录报告严格统一，客观呈现胜负与各自物理适用边界，严禁美化或隐瞒劣势项，附录列出协议预设 × 模型矩阵与远端 `PASS run_id`）；
   - 同步更新 `doc/project-progress.md`、`doc/report/README.md`、`doc/guides/` 相关模型表与本地 `output/data/README.md`。

---

## 五、交付验收清单与新对话启动指令

### 5.1 交付验收清单

- [ ] `git diff scripts/network_training/neural/models/complex_cnn.py scripts/network_training/neural/models/complex_freq_resnet.py scripts/network_training/neural/models/resnet.py` 输出为空（原模型 100% 零改动）。
- [ ] 数据协议与模型实现完全正交解耦：仅维护 `presets/academic_baselines/protocols/` 13 份纯协议 TOML，既有 109 份 `.toml` 全部通过 `validate_config`；神经模型无 `self._last_*` 状态缓存，注册表无模型名硬编码分支，`mfp/` 无硬编码海试常数。
- [ ] `./scripts/run.sh base_pack validate --suite quick` 在包含全部新增架构后于 `haiqin` 上返回 `PASS`（`exit 0`）。
- [ ] `P0`（`ResNet18`, `ResNet50`, `GRNN`）、`P1`（`Bartlett_MFP`, `LFDMFP`）、`P2`（`niu_Classifier`, `complex_FreqResNet_LD`）、`P3`（`aca_ResConformer`）、`P4`（`mtcl_Net`）在 `Q1–Q4`（窄带 `S1` 与宽带 `mel-64 W9` 正反双向，神经模型均满 3 种子 `{2026, 2027, 2028}`）及 `Q5`（`RBD` 兼容性对照）全部落盘 `PASS`。
- [ ] 完整对比报告 `doc/report/academic-baselines-comparison-report.md` 及配套图表 `doc/report/figures/` 落盘，并与 `complex_CNN`、`complex_FreqResNet` 进行逐象限、逐距离区间的定量与物理机制对比。

### 5.2 新对话一键启动指令（直接复制粘贴）

```text
请先阅读 AGENTS.md、doc/project-progress.md 以及任务书 doc/report/academic-baselines-p0-p4-task-spec.md，严格按照任务书规范依次完成 P0–P4 学界代表性方法的同协议实现、远端 haiqin 契约验证、3 种子正反双向对比实验以及 doc/report/ 对比报告与图件交付（未经我确认不要执行 git commit）。
```
