# SwellEx 项目进展

核对日期：2026-11-08（依据模块化重构与 `Phase R2+` 扩展后的仓库源码、`output/data/` 活动结果与 `archive/output/` 归档结果）。每项 PASS 仅对应其冻结源码与配置快照；整理前的完整进展文档备份在 [`archive/source/doc/project-progress.pre-cleanup.md`](../archive/source/doc/project-progress.pre-cleanup.md)。

## 当前活动范围

| 范围 | 已实现 |
|---|---|
| 数据生成（`data_processing`） | Python 生成 RBD、SCM HDF5；支持 `full_interleaved` 与 `range_overlap` 划分；支持窗内去均值 `signal_centering = "per_window"` / `"full_record"`、窗函数 `"hann"` / `"boxcar"` 与多快拍 Welch 平均参数 |
| `base_pack` | RBD、SCM 按需独立生成、训练与物理场评估；每路支持 10 个可训练神经架构（`complex_CNN`、`complex_FreqResNet`、`complex_FreqResNet_LD`、`complex_FreqResNet_LD_MTCL`、`complex_FreqConformer_LD`、`niu_Classifier`、`aca_ResConformer`、`mtcl_Net`、`ResNet18`、`ResNet50`）、独立核回归 `GRNN` 与简正波物理匹配场处理器 `Bartlett_MFP`、`LFDMFP`（每路 13 个架构、全套共 26 个模型槽位）；神经网络验证集支持 `random`、`blocked` 与周期分块带隔离带 `periodic_blocked`（`val_gap_s`）；训练与核参考库构建均支持保端点确定性步长抽稀（`--train-subsample-stride` / `--reference-subsample-stride`） |
| 调度与交付（`remote_workflow`） | 统一 `run.sh base_pack` 入口、三族声明式分发（`neural` / `grnn` / `mfp`）、全参数 Schema 校验 TOML（支持可选 `[mfp]` 物理网格表、`train_subsample_stride` 小样本抽稀与 `--config <path.toml>` 独立协议预设）、远端冻结 uv/CUDA、断线存活、`status`/`fetch` 与交付文件 SHA256 校验 |

已退役（见 [archive 索引](../archive/README.md)）：ELM 特征、仅幅度 `real_CNN`、`joint_feature_pack`、`data_scale_pack`、`MoE_data_scale`、`MoE_learn`。

## 保留的活动结果

本地活动结果索引位于未跟踪目录 `output/data/README.md`。前两项为清理前单种子（`2026`）全模型基线（报告含已退役的 ELM / `real_CNN` 行，下表仅引 RBD/SCM）；第三、四项来自重构后 92 组独立运行的多快拍 `SCM` 四阶段实验（3 种子 `{2026, 2027, 2028}`，`periodic_blocked` 隔离带 `val_gap_s = T_eff`，完整报告见 [`report/01-scm-multisnapshot-report.md`](report/01-scm-multisnapshot-report.md)）；第五项为 `complex_FreqResNet` 相对冻结历史对照 `complex_CNN` 的同条件实测对比（预设见 `scripts/remote_workflow/presets/complex_freq_resnet/`）；第六项为 `P0–P4` 学界代表性方法在 13 份纯数据协议预设（`scripts/remote_workflow/presets/academic_baselines/protocols/`）下的 **93 组新增运行 + 29 组冻结锚点**全景对比（完整报告见 [`report/02-academic-baselines-comparison-report.md`](report/02-academic-baselines-comparison-report.md)）；第七项为 **`Phase R2+` 物理频空融合架构（`complex_FreqConformer_LD` / `complex_FreqResNet_LD_MTCL`）与 `Q1–Q5` 全五象限小样本退化曲线评测**（预设见 `scripts/remote_workflow/presets/small_sample_generalization/protocols/`，共 **75 组新增 PASS 运行**，完整报告见 [`report/03-small-sample-architecture-report.md`](report/03-small-sample-architecture-report.md)）。

| 实验与划分 | 最优表现 | 核心对比与边界 |
|---|---|---|
| `range_overlap` `before→after` 历史基线（600/200 随机验证，700 测试窗） | RBD `complex_cnn_range`：MAE 72.6 / RMSE 98.7 m | SCM `scm_complex_cnn_range` 90.5 / 121.0 m；RBD/SCM GRNN 130.7 / 177.7 m MAE（去偏 RMSE 约 76 / 83 m）；全模型呈负偏差（−67 至 −178 m） |
| `full_interleaved` 4:1 历史基线（900 测试窗） | SCM GRNN：MAE 4.7 / RMSE 31.5 m | `complex_CNN` / `ResNet` RMSE 为 317–854 m；测试窗与训练窗仅差 1 s，GRNN 实质为邻窗近邻查表 |
| 多快拍 `SCM` 窄带 `deep+shallow`（Stages 1–2 & 4） | `before→after` `S1 BestPrep`（`hann+per_window, normalize_input=false`）：MAE 92.2±7.5 / RMSE 123.1±8.5 m | 较旧默认 `P1`（135.9±13.4 m）降错 12.8 m；拉长 $T_{\text{eff}}$（`1→15 s`）使近 CPA（`r<1.15 km`）RMSE 降 24.1%（`56.4→42.8 m`），远场因跨越模态干涉拍长模糊升至 240.5 m；`after→before` 呈对称正偏差（+104 至 +111 m） |
| 多快拍 `SCM` 宽带 `mel-64`（`1..750 Hz` 零导频先验，Stages 3–4） | `before→after`：`GRNN W15` MAE 82.5 / RMSE 102.6 m，`complex_CNN W15` MAE 100.6±4.6 / RMSE 131.4±8.2 m；`after→before`：`complex_CNN W9` MAE 91.3±3.1 / RMSE 112.4±2.6 m | 56/64 频点采样连续拖船噪声谱，免受 `±1 Hz` 导频跨格多普勒损失；`W9/W15` Welch 平滑压低秩-1 Wishart 相位起伏，双向跨 CPA 均显著优于单快拍（`150.3` / `145.4 m`） |
| `complex_FreqResNet` vs 历史对照 `complex_CNN`（3 种子正反向 + `RBD/SCM` 同台对比） | 宽带 `mel-64 W9 before→after`（`SCM`）：**MAE 77.5±4.1 / RMSE 118.9±3.5 m**（种子 `2026` 达 `73.1 m MAE`）；窄带 `S1 SCM` 双向：**`before→after` MAE 85.1±5.1 / RMSE 120.4±0.2 m**，**`after→before` MAE 136.5±5.1 / RMSE 166.1±9.4 m** | `mel-64 W9 before→after` 较 `complex_CNN`（`101.9±4.2 / 132.4±3.0 m`）降错 **24.4 m MAE / 13.5 m RMSE** 并超越 `GRNN W9`（`82.8 m MAE`）；窄带 `S1 SCM` 正反向与默认 `train_before`（`87.5` vs `90.5 m MAE`）均优于 `complex_CNN`；边界：单路窄带 `RBD` 远场段 `complex_CNN` 仍占优（`BestPrep` 种子 `2026`：`74.9` vs `79.7 m MAE`），宽带 `mel-64 W9 after→before`（`480` 训练窗）在中场达 `75.5±10.1 m RMSE` 但受两端边界压缩影响整体为 `131.5±6.7 m MAE / 155.1±9.0 m RMSE` |
| `P0–P4` 学界代表性方法同协议全景对比（`Q1–Q4 SCM` 3 种子正反向 + `Q5 RBD`，93 组新运行 + 29 组锚点） | 四象限综合最优 `complex_FreqResNet_LD`（`P2b`）：**四象限均值 MAE 96.5 / RMSE 115.6 m**（`Q2` **128.3±2.6 m**，`Q3` **70.9±4.8 m**，`Q4` `97.3±2.2 m`）；单象限冠军：`Q1` `mtcl_Net`（`P4`）**84.0±1.3 m MAE**，`Q4` `aca_ResConformer`（`P3`）**70.0±4.2 m MAE / 83.4±5.0 m RMSE**，`Q1` 去偏物理极限 `LFDMFP`（`P1`）**RMSE 95.7 / 去偏 RMSE 33.7 m** | 高斯软标签头（`K=64, σ=0.12`）在不改骨干下消除 `Q4` 边界向均值收缩（较 `complex_FreqResNet` 降错 **34.2 m MAE**，远场 MAE `224.2→99.1 m`）；纯 MLP 分类器 `niu_Classifier`（`1.35M–3.87M` 参数）在单快拍 `S1` 退化为常数均值猜测（`155.5 / 144.3 m`），但在 `mel-64 W9` 恢复至 `78.1 / 89.9 m`；`ResNet18/50`（`11.2M / 23.5M`）严重过拟合（四象限均值 `213.7 / 269.6 m`）；`216.5 m` 平底简正波 `MFP` 在 `Q1` 呈 `+88.6/+89.6 m` 正偏差（直接实证跨 CPA 倾斜海底物理机制），但在 `Q3/Q4` 锁定 `6.2–9.6 m` 拖船水面噪声源而失效（`306.6–575.7 m MAE`） |
| `Phase R2+` 物理频空融合架构与 `Q1–Q5` 全五象限小样本退化评测（75 组新增运行：Batch 1 消融 30 组 + Batch 2 抽稀 45 组） | 全五象限综合冠军 `complex_FreqConformer_LD`：**`SCM Q1–Q4` 四象限均 MAE 84.2 / RMSE 96.7 m**（`Q1` `88.8±3.5 m`、`Q2` **109.0±4.4 m ★**、`Q3` `76.7±4.0 m` / **RMSE 92.2±3.4 m ★**、`Q4` **62.4±5.7 m ★**），`Q5 RBD` 3 种子 **MAE 83.2±5.0 m ★**，**`Q1–Q5` 五象限均 MAE 84.0 m**；中等稀疏 `50%` 五象限均 MAE **95.8 m** 居首 | 较前序冠军 `complex_FreqResNet_LD`（`Q1–Q4` `96.5 m`、`Q1–Q5` `96.9 m`）降低 **12.3 / 12.9 m MAE**，首次实现跨四象限平均 `RMSE < 100 m`；在 `Q2/Q4/Q5` 夺得全场冠军（`Q4` 较 `LD` 降错 **34.9 m**、超越 `aca_ResConformer` **7.6 m**）；揭示 `12.5%` 极稀疏（`61–81` 窗）下软标签锚点覆盖断层与对比邻域稀疏引起的体制切换，此时标量 `complex_FreqResNet`（五象限均 `112.5 m`）、`Q4` `aca_ResConformer`（`81.9 m`）与宽带 `GRNN`（`Q3/Q4` `89.8 / 127.5 m`）展现更平坦渐近斜率 |

## Phase R2+：物理频空融合架构与 `Q1–Q5` 小样本退化评测摘要

完整架构推导、$2 \times 2 + 1$ 消融分解、四档密度退化曲线与全部 75 组新增 `<run_id>` 对照表详见专题三报告 [`doc/report/03-small-sample-architecture-report.md`](report/03-small-sample-architecture-report.md)。

- **全量契约与数值验证门禁（`validate --suite quick`）**：
  - 运行 ID：`20261108T062521Z-base-full-all-all-7ccdaa87`（**`100% PASS`**），一次性通过 `124` 项远端工作流单测、`17` 项神经网络契约单测、`23` 项 `GRNN` 契约单测、`2` 项 `MFP` 物理拷贝场单测、`6` 项数据生成一致性单测，以及全部 **`20` 个神经模型实例（`RBD/SCM × 10`）** 的 CUDA 前向/反向梯度与无状态辅助损失校验。
- **Batch 1：全量单侧（`100%` 标注窗）`Q1–Q5` 全五象限 × 3 种子 `{2026, 2027, 2028}` 受控消融（30 组新增运行）**：
  - **主力架构 [`ComplexFreqConformerLD`](../scripts/network_training/neural/models/complex_freq_conformer_ld.py)（`complex_FreqConformer_LD`，`SCM 174.6k` / `RBD 174.4k` 参数，频点长度无关）**：
    - `Q1 SCM`（窄带正向）：**`88.8 ± 3.5 m MAE`**（`RMSE 99.3 ± 2.8 m`，`Debiased RMSE 46.4 ± 1.8 m`）。
    - `Q2 SCM`（窄带反向）：**`109.0 ± 4.4 m MAE ★`**（`RMSE 118.5 ± 6.5 m`，`Debiased RMSE 70.7 ± 5.7 m`，较 `complex_FreqResNet_LD` 的 `128.3 m` 大幅降低 **`-19.3 m`**）。
    - `Q3 SCM`（宽带正向）：**`76.7 ± 4.0 m MAE`**（**`RMSE 92.2 ± 3.4 m ★`**，**`P95 160.8 m ★`**，远场 `Far RMSE 74.9 m` 较 `complex_FreqResNet_LD` 的 `139.2 m` 降低 `-64.3 m`）。
    - `Q4 SCM`（宽带反向，`480` 窗）：**`62.4 ± 5.7 m MAE ★`**（**`RMSE 76.9 ± 6.9 m ★`**，**`P95 144.0 m ★`**，较 `complex_FreqResNet_LD` 的 `97.3 m` 降低 **`-34.9 m`**，并超越前序单象限冠军 `aca_ResConformer` 的 `70.0 m` 达 **`-7.6 m`**）。
    - **`SCM Q1–Q4` 四象限综合平均 MAE**：**`84.2 m`**（较 `complex_FreqResNet_LD` 的 `96.5 m` 降低 **`-12.3 m` (`-12.7%`)**，全面超越 `< 90.0 m` 准出线并落入 `80–88 m` 理想区间；四象限平均 `RMSE 96.7 m`，首次跨四象限跌破百米 `RMSE`）。
    - `Q5 RBD`（波束域窄带正向，3 种子 `{2026, 2027, 2028}`）：**`83.2 ± 5.0 m MAE ★`**（`RMSE 109.8 ± 6.8 m`，较 `complex_FreqResNet_LD` 3 种子均值 `98.7 ± 3.2 m` 降低 **`-15.5 m`**，全面超越 `complex_FreqResNet` `87.8 ± 7.2 m` 与 `complex_CNN` `88.9 ± 12.2 m` 夺冠）。
    - **`Q1–Q5` 五象限综合平均 MAE**：**`84.0 m`**（较 `complex_FreqResNet_LD` 的 `96.9 m` 降低 **`-12.9 m`**）。
  - **过渡消融模型 [`ComplexFreqResNetLDMTCL`](../scripts/network_training/neural/models/complex_freq_resnet_ld_mtcl.py)（`complex_FreqResNet_LD_MTCL`，`SCM 120.4k` / `RBD 120.2k` 参数）**：
    - 五象限表现为 `Q1: 92.8 ± 1.0 m`、`Q2: 128.3 ± 2.1 m`、`Q3: 71.1 ± 5.0 m`（`RMSE 96.1 ± 2.4 m`）、`Q4: 90.5 ± 5.3 m`（较 `complex_FreqResNet_LD` 降错 `-6.8 m`），`Q1–Q4` 四象限均 `MAE 95.7 m`；`Q5: 97.5 ± 5.1 m`，`Q1–Q5` 五象限均 `MAE 96.0 m`。定量证明单纯叠加 `LD + MTCL` 仅带来 `-0.8 ~ -0.9 m` 边际改善，而 `complex_FreqConformer_LD` 的 **`-11.5 ~ -12.0 m` 决定性跃升**直接源自保模态跨频条纹 Conformer、模态通道对比度恢复与相干自适应混合读出。
- **Batch 2：`50% / 25% / 12.5%` 小样本退化曲线评测（`Q1–Q5` × 3 种子，45 组新增运行）**：
  - **中等稀疏实用区间（`50%` = `2.0 s` 步长、`25%` = `4.0 s` 步长，`121–321` 训练窗）**：`complex_FreqConformer_LD` 保持窄带与波束域全档领先（`Q1: 88.0 / 97.5 m`、`Q2: 111.2 / 130.3 m`、`Q5: 87.0 / 93.5 m`）及优异的 `50%` 宽带精度（`Q3: 90.1 m`、`Q4: 102.9 m`），在 `50%` 密度下以 **`95.8 m`** 蝉联五象限综合平均 MAE 冠军（优于 `complex_FreqResNet_LD` 的 `101.9 m` 与 `complex_FreqResNet` 的 `106.2 m`）。
  - **极度稀疏区间（`12.5%` = `8.0 s` 步长，仅 `61–81` 训练窗）的物理/统计体制转换**：当有效训练窗降至 `61–81` 个时，`K=64` 软标签分箱（`LD`）出现局部锚点覆盖空洞，且超球面对比损失（`MTCL`）在单侧 `~1.9 km` 航程上的平均样本间距（`~31 m`）逼近高斯核带宽 $\tau_r = 80\text{ m}$ 导致正样本对枯竭；此时不依赖软分箱与邻域对比的**标量头 `complex_FreqResNet`**（`Q1: 94.4 m, Q2: 146.5 m, Q3: 80.1 m, Q4: 144.6 m, Q5: 96.7 m`，五象限均 `112.5 m`）、`Q4` 上的空间池化 `aca_ResConformer`（`81.9 m`）以及宽带 `Q3/Q4` 上的非参核回归 `GRNN`（`89.8 / 127.5 m`）展现出显著更平缓的渐近退化斜率。

## 对特征与网络的已验证观察（来自保留及归档结果）

- 同侧随机验证集（MAE 约 14–72 m）存在邻窗重叠泄漏；`periodic_blocked`（5 周期块 + 双侧 `val_gap_s >= T_eff` 隔离带）兼顾全距离覆盖与零采样点泄漏（注：92 组实验中 `val_gap_s = T_eff` 使训练窗数由 `640` 递减至 `500`，后续跨尺度对比宜统一固定 `val_gap_s = 15.0`）。
- [`scm_feature`](../scripts/data_processing/feature_math.py#L162-L163) 已按单快拍 $\ell_2$ 范数构造单位迹协方差矩阵，不宜再开启 `normalize_input = true`（实部含正对角元而虚部均值为零，分通道标准化会扭曲互谱相角）；配合 `hann + per_window` 可同时抑制 `3 Hz` 邻频旁瓣串扰并消除整段均值泄漏。
- 多快拍平均取决于信噪比饱和度与径向运动位移：高信噪比窄带导频仅在低径向速度近 CPA 区获益，高速远场受简正波干涉拍长尺度的孔径模糊限制；连续谱主导的 `mel-64` 单快拍受秩-1 Wishart 起伏限制，经 `9–15 s` 平滑后双向泛化大幅改善。
- 跨 CPA 评测中 `before→after` 一致呈负偏差、`after→before` 精确翻转为正偏差，源于 CPA 两侧方位反转下的非对称三维陆架水深斜坡/声速梯度与微小阵倾失配。
- 归档实验表明：简单拼接联合特征（`joint_feature_pack`）单种子下未优于单路 RBD，残差 MoE 在同为 600 训练窗时未优于联合 `complex_CNN`，故活动范围聚焦单路 RBD/SCM。
- 多快拍 `mel-64` 下 `GRNN`（使用全部 `800` 个连续参考窗）在 `before→after` 达到 `82.5 m` MAE，结合源码诊断表明 [`ComplexRangeCNN`](../scripts/network_training/neural/models/complex_cnn.py#L75-L100) 的 `231` 维列优先展平、首层 `stride=(1, 2)` 频率降采样与二次功率量纲构成主要表征瓶颈（后续改进与对比验证见 [`report/02-academic-baselines-comparison-report.md`](report/02-academic-baselines-comparison-report.md)）。
- 新增注册的 [`ComplexFreqResNet`](../scripts/network_training/neural/models/complex_freq_resnet.py)（参数量较 `ComplexRangeCNN` 减少约 `14%`，强制 `DATASET_INPUT_NORM = False`）将 `SCM` 上三角还原为 `[21, F]` 深度多基线互谱流（经无奇点 `_complex_sqrt_compress` 平滑回退至线性声压量纲）与全孔径 Toeplitz 空间滞后干涉流，配合首层全频保留（`stride=(1, 1)`）及受限感受野 `3×3 + 1×5` 复残差块，在 `mel-64 W9 before→after`（`77.5±4.1 m MAE`）与窄带 `S1 SCM` 正反向均显著优于 `complex_CNN`；同时也验证了过深零填充卷积（绝对坐标记忆）与显式高低频谱斜率池化（舰首/舰尾辐射谱差异）会导致跨 CPA 严重退化。
- `P0–P4` 同协议对比进一步厘清了物理建模、归纳偏置与输出范式的正交贡献：（1）输出范式上，[`ComplexFreqResNetLD`](../scripts/network_training/neural/models/complex_freq_resnet_ld.py) 接入 64 锚点高斯软标签概率期望头（[`GaussianLabelDistributionHead`](../scripts/network_training/neural/models/heads.py)），在仅增 `4.1k` 参数下将四象限综合 MAE 推进至 `96.5 m`（`Q2/Q3/Q4` 全面领先）；[`MtclNet`](../scripts/network_training/neural/models/mtcl_net.py) 的连续距离对比正则将 `Q1` 种子间标准差压缩至 `±1.3 m`（`84.0 m MAE`）；（2）频空权衡上，[`AcaResConformer`](../scripts/network_training/neural/models/aca_res_conformer.py) 的逐频自适应增益与频域 Conformer 注意力在宽带小样本 `Q4` 取得 `70.0±4.2 m MAE`，但提前空间池化抹除了简正波深度符号，导致窄带 `Q1`（`129.0 m`）与 `Q3` 近场（`169.3 m`）受挫；（3）物理基准上，基于 `simulation/kraken/input_kraken.env`（`216.5 m` 平底波导）的 [`mfp/`](../scripts/network_training/mfp/) 在导频主导的 `Q1`（`after` 侧浅水端）呈 `+88.6/+89.6 m` 正向高估（`LFDMFP` 去偏 RMSE 仅 `33.7 m`），与所有在 `before` 侧深水端训练的数据驱动模型（`-73` 至 `-176 m` 负偏差）符号严格相反，定量闭合了跨 CPA 陆架水深缓坡引起绝热简正波水平波数偏移的物理证据链。
- `Phase R2+` 进一步揭示了跨 CPA 泛化与小样本标注密度的深层耦合机理：（1）跨 CPA 环境下简正波水平波数微扰会使二阶深度卷积滤波器组产生约 `20%–35%` 的通道激活对比度衰减，导致 `GaussianLabelDistributionHead` 的 softmax 分布向中心距离回缩；[`ComplexFreqConformerLD`](../scripts/network_training/neural/models/complex_freq_conformer_ld.py) 通过样本内无参数通道对比度标准化恢复模态投影峰值，并联去谱斜率的保频轴跨频干涉条纹 Conformer 分支，以及基于空间滞后互相关能量的自适应标量-软标签混合读出，将 `Q1–Q4` 四象限均 MAE 从 `96.5 m` 大幅压降至 `84.2 m`（`Q5 RBD` 降至 `83.2 m`）；（2）`100% -> 12.5%` 抽稀实验明确了软标签分类化与对比学习的有效样本密度下界（约 `>= 120` 窗，`stride <= 4`），在低于 `80` 窗的极稀疏标注下应切换回连续标量回归头或非参核内插以规避分箱空洞。

## 未完成工作与解释边界

| 项目 | 当前状态与边界 |
|---|---|
| 多种子与同样本量跨尺度配对 | `Q1–Q5` 全五象限（`Q1–Q4 SCM` + `Q5 RBD`）下核心架构的 3 种子 `{2026, 2027, 2028}` 正反双向评测、四档抽稀密度（`100% / 50% / 25% / 12.5%`）退化曲线及 `GRNN` / `MFP` 基线（累计近 300 组有效 PASS 实验记录）已齐备；固定恒定 `val_gap_s = 15.0` 的全快拍尺度配对与 `RBD` 反向象限可按需扩展 |
| 跨侧地形斜坡与混合声源解耦 | `complex_FreqConformer_LD` 已攻克 `Q2/Q4` 反向象限特征对比度衰减与 `Q5` 波束域软标签收缩（四象限平均 RMSE 降至 `96.7 m`），但纯单侧实测训练在窄带 `Q1/Q2` 上仍受跨 CPA 水深斜坡引起的物理波数偏移下界（去偏 RMSE 已达 `46.4 / 70.7 m`，绝对均值偏差约 `-88 / +95 m`）限制，后续需推进 `Phase R2.5` 波导不变量频谱伸缩增广或 `Phase R3` 多水深 KRAKEN 仿真预训练 |
| 跨事件与跨海域泛化 | 已完成 S5 录音内 `before↔after` 双向验证；跨事件（`Origindata/` 尚缺 S59 声学波形 `.mat`）或跨海域独立航迹尚未测试 |
| 预设与标签边界 | `BestPrep` 已在 `presets/scm_multisnapshot/`、`presets/complex_freq_resnet/`、`presets/academic_baselines/protocols/` 与 `presets/small_sample_generalization/protocols/` 中启用（顶层 `presets/{full,train_before,train_after}.toml` 保留历史对照默认值，但 `DATASET_INPUT_NORM = False` 的物理复数/解耦架构始终禁用样本级 z-score）；`range_overlap` 仍依赖两侧真值距离求交集 |
| 模块化重构与新模型验证 | `haiqin` 上 26 模型槽位（`10 neural + GRNN + 2 MFP` × `RBD/SCM`）全套契约验证（`validate --suite quick`：`7ccdaa87`）、92 组多快拍实验、`complex_FreqResNet` 基准、93 组 `P0–P4` 学界基线对比及 75 组 `Phase R2+` 物理频空融合与小样本退化实验均已 PASS |
