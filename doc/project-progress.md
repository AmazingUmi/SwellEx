# SwellEx 项目进展

核对日期：2026-11-07（依据模块化重构后的仓库源码、`output/data/` 活动结果与 `archive/output/` 归档结果）。每项 PASS 仅对应其冻结源码与配置快照；整理前的完整进展文档备份在 [`archive/source/doc/project-progress.pre-cleanup.md`](../archive/source/doc/project-progress.pre-cleanup.md)。

## 当前活动范围

| 范围 | 已实现 |
|---|---|
| 数据生成（`data_processing`） | Python 生成 RBD、SCM HDF5；支持 `full_interleaved` 与 `range_overlap` 划分；支持窗内去均值 `signal_centering = "per_window"` / `"full_record"`、窗函数 `"hann"` / `"boxcar"` 与多快拍 Welch 平均参数 |
| `base_pack` | RBD、SCM 按需独立生成、训练与物理场评估；每路支持 8 个可训练神经架构（`complex_CNN`、`complex_FreqResNet`、`complex_FreqResNet_LD`、`niu_Classifier`、`aca_ResConformer`、`mtcl_Net`、`ResNet18`、`ResNet50`）、独立核回归 `GRNN` 与简正波物理匹配场处理器 `Bartlett_MFP`、`LFDMFP`（每路 11 个架构、全套共 22 个模型槽位）；神经网络验证集支持 `random`、`blocked` 与周期分块带隔离带 `periodic_blocked`（`val_gap_s`） |
| 调度与交付（`remote_workflow`） | 统一 `run.sh base_pack` 入口、三族声明式分发（`neural` / `grnn` / `mfp`）、全参数 Schema 校验 TOML（支持可选 `[mfp]` 物理网格表与 `--config <path.toml>` 独立协议预设）、远端冻结 uv/CUDA、断线存活、`status`/`fetch` 与交付文件 SHA256 校验 |

已退役（见 [archive 索引](../archive/README.md)）：ELM 特征、仅幅度 `real_CNN`、`joint_feature_pack`、`data_scale_pack`、`MoE_data_scale`、`MoE_learn`。

## 保留的活动结果

本地活动结果索引位于未跟踪目录 `output/data/README.md`。前两项为清理前单种子（`2026`）全模型基线（报告含已退役的 ELM / `real_CNN` 行，下表仅引 RBD/SCM）；第三、四项来自重构后 92 组独立运行的多快拍 `SCM` 四阶段实验（3 种子 `{2026, 2027, 2028}`，`periodic_blocked` 隔离带 `val_gap_s = T_eff`，完整报告见 [`report/01-scm-multisnapshot-report.md`](report/01-scm-multisnapshot-report.md)）；第五项为 `complex_FreqResNet` 相对冻结历史对照 `complex_CNN` 的同条件实测对比（预设见 `scripts/remote_workflow/presets/complex_freq_resnet/`）；第六项为 `P0–P4` 学界代表性方法在 13 份纯数据协议预设（`scripts/remote_workflow/presets/academic_baselines/protocols/`）下的 **93 组新增运行 + 29 组冻结锚点**全景对比（完整报告见 [`report/02-academic-baselines-comparison-report.md`](report/02-academic-baselines-comparison-report.md)）。

| 实验与划分 | 最优表现 | 核心对比与边界 |
|---|---|---|
| `range_overlap` `before→after` 历史基线（600/200 随机验证，700 测试窗） | RBD `complex_cnn_range`：MAE 72.6 / RMSE 98.7 m | SCM `scm_complex_cnn_range` 90.5 / 121.0 m；RBD/SCM GRNN 130.7 / 177.7 m MAE（去偏 RMSE 约 76 / 83 m）；全模型呈负偏差（−67 至 −178 m） |
| `full_interleaved` 4:1 历史基线（900 测试窗） | SCM GRNN：MAE 4.7 / RMSE 31.5 m | `complex_CNN` / `ResNet` RMSE 为 317–854 m；测试窗与训练窗仅差 1 s，GRNN 实质为邻窗近邻查表 |
| 多快拍 `SCM` 窄带 `deep+shallow`（Stages 1–2 & 4） | `before→after` `S1 BestPrep`（`hann+per_window, normalize_input=false`）：MAE 92.2±7.5 / RMSE 123.1±8.5 m | 较旧默认 `P1`（135.9±13.4 m）降错 12.8 m；拉长 $T_{\text{eff}}$（`1→15 s`）使近 CPA（`r<1.15 km`）RMSE 降 24.1%（`56.4→42.8 m`），远场因跨越模态干涉拍长模糊升至 240.5 m；`after→before` 呈对称正偏差（+104 至 +111 m） |
| 多快拍 `SCM` 宽带 `mel-64`（`1..750 Hz` 零导频先验，Stages 3–4） | `before→after`：`GRNN W15` MAE 82.5 / RMSE 102.6 m，`complex_CNN W15` MAE 100.6±4.6 / RMSE 131.4±8.2 m；`after→before`：`complex_CNN W9` MAE 91.3±3.1 / RMSE 112.4±2.6 m | 56/64 频点采样连续拖船噪声谱，免受 `±1 Hz` 导频跨格多普勒损失；`W9/W15` Welch 平滑压低秩-1 Wishart 相位起伏，双向跨 CPA 均显著优于单快拍（`150.3` / `145.4 m`） |
| `complex_FreqResNet` vs 历史对照 `complex_CNN`（3 种子正反向 + `RBD/SCM` 同台对比） | 宽带 `mel-64 W9 before→after`（`SCM`）：**MAE 77.5±4.1 / RMSE 118.9±3.5 m**（种子 `2026` 达 `73.1 m MAE`）；窄带 `S1 SCM` 双向：**`before→after` MAE 85.1±5.1 / RMSE 120.4±0.2 m**，**`after→before` MAE 136.5±5.1 / RMSE 166.1±9.4 m** | `mel-64 W9 before→after` 较 `complex_CNN`（`101.9±4.2 / 132.4±3.0 m`）降错 **24.4 m MAE / 13.5 m RMSE** 并超越 `GRNN W9`（`82.8 m MAE`）；窄带 `S1 SCM` 正反向与默认 `train_before`（`87.5` vs `90.5 m MAE`）均优于 `complex_CNN`；边界：单路窄带 `RBD` 远场段 `complex_CNN` 仍占优（`BestPrep` 种子 `2026`：`74.9` vs `79.7 m MAE`），宽带 `mel-64 W9 after→before`（`480` 训练窗）在中场达 `75.5±10.1 m RMSE` 但受两端边界压缩影响整体为 `131.5±6.7 m MAE / 155.1±9.0 m RMSE` |
| `P0–P4` 学界代表性方法同协议全景对比（`Q1–Q4 SCM` 3 种子正反向 + `Q5 RBD`，93 组新运行 + 29 组锚点） | 四象限综合最优 `complex_FreqResNet_LD`（`P2b`）：**四象限均值 MAE 96.5 / RMSE 115.6 m**（`Q2` **128.3±2.6 m**，`Q3` **70.9±4.8 m**，`Q4` `97.3±2.2 m`）；单象限冠军：`Q1` `mtcl_Net`（`P4`）**84.0±1.3 m MAE**，`Q4` `aca_ResConformer`（`P3`）**70.0±4.2 m MAE / 83.4±5.0 m RMSE**，`Q1` 去偏物理极限 `LFDMFP`（`P1`）**RMSE 95.7 / 去偏 RMSE 33.7 m** | 高斯软标签头（`K=64, σ=0.12`）在不改骨干下消除 `Q4` 边界向均值收缩（较 `complex_FreqResNet` 降错 **34.2 m MAE**，远场 MAE `224.2→99.1 m`）；纯 MLP 分类器 `niu_Classifier`（`1.35M–3.87M` 参数）在单快拍 `S1` 退化为常数均值猜测（`155.5 / 144.3 m`），但在 `mel-64 W9` 恢复至 `78.1 / 89.9 m`；`ResNet18/50`（`11.2M / 23.5M`）严重过拟合（四象限均值 `213.7 / 269.6 m`）；`216.5 m` 平底简正波 `MFP` 在 `Q1` 呈 `+88.6/+89.6 m` 正偏差（直接实证跨 CPA 倾斜海底物理机制），但在 `Q3/Q4` 锁定 `6.2–9.6 m` 拖船水面噪声源而失效（`306.6–575.7 m MAE`） |

## 对特征与网络的已验证观察（来自保留及归档结果）

- 同侧随机验证集（MAE 约 14–72 m）存在邻窗重叠泄漏；`periodic_blocked`（5 周期块 + 双侧 `val_gap_s >= T_eff` 隔离带）兼顾全距离覆盖与零采样点泄漏（注：92 组实验中 `val_gap_s = T_eff` 使训练窗数由 `640` 递减至 `500`，后续跨尺度对比宜统一固定 `val_gap_s = 15.0`）。
- [`scm_feature`](../scripts/data_processing/feature_math.py#L162-L163) 已按单快拍 $\ell_2$ 范数构造单位迹协方差矩阵，不宜再开启 `normalize_input = true`（实部含正对角元而虚部均值为零，分通道标准化会扭曲互谱相角）；配合 `hann + per_window` 可同时抑制 `3 Hz` 邻频旁瓣串扰并消除整段均值泄漏。
- 多快拍平均取决于信噪比饱和度与径向运动位移：高信噪比窄带导频仅在低径向速度近 CPA 区获益，高速远场受简正波干涉拍长尺度的孔径模糊限制；连续谱主导的 `mel-64` 单快拍受秩-1 Wishart 起伏限制，经 `9–15 s` 平滑后双向泛化大幅改善。
- 跨 CPA 评测中 `before→after` 一致呈负偏差、`after→before` 精确翻转为正偏差，源于 CPA 两侧方位反转下的非对称三维陆架水深斜坡/声速梯度与微小阵倾失配。
- 归档实验表明：简单拼接联合特征（`joint_feature_pack`）单种子下未优于单路 RBD，残差 MoE 在同为 600 训练窗时未优于联合 `complex_CNN`，故活动范围聚焦单路 RBD/SCM。
- 多快拍 `mel-64` 下 `GRNN`（使用全部 `800` 个连续参考窗）在 `before→after` 达到 `82.5 m` MAE，结合源码诊断表明 [`ComplexRangeCNN`](../scripts/network_training/neural/models/complex_cnn.py#L75-L100) 的 `231` 维列优先展平、首层 `stride=(1, 2)` 频率降采样与二次功率量纲构成主要表征瓶颈（后续改进与对比验证见 [`report/02-academic-baselines-comparison-report.md`](report/02-academic-baselines-comparison-report.md)）。
- 新增注册的 [`ComplexFreqResNet`](../scripts/network_training/neural/models/complex_freq_resnet.py)（参数量较 `ComplexRangeCNN` 减少约 `14%`，强制 `DATASET_INPUT_NORM = False`）将 `SCM` 上三角还原为 `[21, F]` 深度多基线互谱流（经无奇点 `_complex_sqrt_compress` 平滑回退至线性声压量纲）与全孔径 Toeplitz 空间滞后干涉流，配合首层全频保留（`stride=(1, 1)`）及受限感受野 `3×3 + 1×5` 复残差块，在 `mel-64 W9 before→after`（`77.5±4.1 m MAE`）与窄带 `S1 SCM` 正反向均显著优于 `complex_CNN`；同时也验证了过深零填充卷积（绝对坐标记忆）与显式高低频谱斜率池化（舰首/舰尾辐射谱差异）会导致跨 CPA 严重退化。
- `P0–P4` 同协议对比进一步厘清了物理建模、归纳偏置与输出范式的正交贡献：（1）输出范式上，[`ComplexFreqResNetLD`](../scripts/network_training/neural/models/complex_freq_resnet_ld.py) 接入 64 锚点高斯软标签概率期望头（[`GaussianLabelDistributionHead`](../scripts/network_training/neural/models/heads.py)），在仅增 `4.1k` 参数下将四象限综合 MAE 推进至 `96.5 m`（`Q2/Q3/Q4` 全面领先）；[`MtclNet`](../scripts/network_training/neural/models/mtcl_net.py) 的连续距离对比正则将 `Q1` 种子间标准差压缩至 `±1.3 m`（`84.0 m MAE`）；（2）频空权衡上，[`AcaResConformer`](../scripts/network_training/neural/models/aca_res_conformer.py) 的逐频自适应增益与频域 Conformer 注意力在宽带小样本 `Q4` 取得全场最佳 `70.0±4.2 m MAE`，但提前空间池化抹除了简正波深度符号，导致窄带 `Q1`（`129.0 m`）与 `Q3` 近场（`169.3 m`）受挫；（3）物理基准上，基于 `simulation/kraken/input_kraken.env`（`216.5 m` 平底波导）的 [`mfp/`](../scripts/network_training/mfp/) 在导频主导的 `Q1`（`after` 侧浅水端）呈 `+88.6/+89.6 m` 正向高估（`LFDMFP` 去偏 RMSE 仅 `33.7 m`），与所有在 `before` 侧深水端训练的数据驱动模型（`-73` 至 `-176 m` 负偏差）符号严格相反，定量闭合了跨 CPA 陆架水深缓坡引起绝热简正波水平波数偏移的物理证据链。

## 未完成工作与解释边界

| 项目 | 当前状态与边界 |
|---|---|
| 多种子与同样本量跨尺度配对 | `Q1–Q4 SCM` 下全部 8 个神经架构的 3 种子正反双向评测及 `GRNN` / `MFP` 基线（共 122 组有效实验记录）已齐备；`Q5 RBD` 目前为 `S1 before→after` 单种子（`2026`）兼容性对照，固定恒定 `val_gap_s = 15.0` 的全快拍尺度配对与 `RBD` 双向多种子评测尚待按需扩展 |
| 跨侧地形斜坡与混合声源解耦 | `complex_FreqResNet_LD` 已基本消除 `after→before` 小样本边界向均值收缩，但单环境标量/软标签模型仍受跨 CPA 水深斜坡系统偏差限制，且物理 `MFP` 在宽带 `mel-64` 下易受拖船浅源噪声主导，后续需推进 `Phase R3` 多水深 KRAKEN 仿真预训练或空间谱源分离 |
| 跨事件与跨海域泛化 | 已完成 S5 录音内 `before↔after` 双向验证；跨事件（`Origindata/` 尚缺 S59 声学波形 `.mat`）或跨海域独立航迹尚未测试 |
| 预设与标签边界 | `BestPrep` 已在 `presets/scm_multisnapshot/`、`presets/complex_freq_resnet/` 与 `presets/academic_baselines/protocols/` 中启用（顶层 `presets/{full,train_before,train_after}.toml` 保留历史对照默认值，但 `DATASET_INPUT_NORM = False` 的物理复数/解耦架构始终禁用样本级 z-score）；`range_overlap` 仍依赖两侧真值距离求交集 |
| 模块化重构与新模型验证 | `haiqin` 上 22 模型（`8 neural + GRNN + 2 MFP` × `RBD/SCM`）全套契约验证（`validate --suite quick`）、92 组多快拍实验、`complex_FreqResNet` 基准及 93 组 `P0–P4` 学界基线对比运行均已 PASS |
