# 工作流配置默认值与参数约束

下表列出 [`presets/full.toml`](../../../scripts/remote_workflow/presets/full.toml) 的默认参数，所有字段均由 [`remote_workflow/config.py`](../../../scripts/remote_workflow/config.py) 与 [`data_processing/generation_config.py`](../../../scripts/data_processing/generation_config.py) 严格校验。自定义实验时，可从 `scripts/remote_workflow/presets/` 复制内置预设（`full`、`train_before`、`train_after`，或 `presets/{scm_multisnapshot,complex_freq_resnet,academic_baselines,small_sample_generalization}/` 下的专题协议配置），修改后通过 `--config PATH` 传入（`--config` 与 `--preset` 互斥；9 个核心顶层表及其文档规定的子表为必填项，`[mfp]` 表及 `dataset.supplemental_features`、`[training]` 下的下采样/优化器/正交消融开关（含 `conformer_*`、`proto_*`、`cproto_*`、`bproto_*`）、`[grnn].reference_subsample_stride/val_split_mode/val_fraction/val_gap_s` 为带默认值的可选项，任何未知或缺失字段均会直接报错）。每一份不同的配置都会生成独立的数据集缓存键与运行输出目录。

## 实验范围与远程执行

| 参数 | 默认值 | 约束条件与含义 |
|---|---|---|
| `schema_version` | `1` | 必填的配置模式版本号 |
| `experiment.methods` | `["RBD", "SCM"]` | 取自 `RBD`、`SCM` 的非空去重列表（`len >= 1`）；可被命令行 `--method` 覆盖 |
| `experiment.networks` | `["complex_CNN", "complex_FreqResNet", "ResNet18", "ResNet50", "niu_Classifier", "complex_FreqResNet_LD", "aca_ResConformer", "mtcl_Net", "complex_FreqResNet_LD_MTCL", "complex_FreqConformer_LD", "GRNN", "Bartlett_MFP", "LFDMFP"]` | 默认13种架构（10个神经网络 + `GRNN` + 2个MFP，双路26槽）的非空去重列表（`len >= 1`）；可被命令行 `--network` 覆盖 |
| `remote.host` | `haiqin` | 远程 SSH 主机名；路径字段（`repository`、`workspace`、`base_python`、`uv`）详见[远程环境配置](remote-environment.md#配置路径与运行时) |
| `validation.device` | `cuda` | 取值 `cpu`、`cuda` 或 `cuda:N`；当指定 CUDA 但环境不可用时直接报错，拒绝静默回退至 CPU |
| `validation.seed` / `threads` | `2026` / `4` | 随机种子（`0..2**32-1`）；正整数 CPU 线程数 |
| `validation.{quick,generation,training}_timeout_s` | `900` / `1800` / `7200` | 单条命令进程组的超时上限（秒） |

## 数据集、RBD 与 SCM 特征提取

| 参数 | 默认值 | 约束条件与含义 |
|---|---|---|
| `dataset.event_name` / `fs` | `"S5"` / `1500` | 匹配 `S\d+` 的事件名称；正整数采样率（Hz） |
| `dataset.ctd_file` | `"i9605.prn"` | `Origindata/environments/ctds/` 下的安全 CTD 文件名（仅在启用 `RBD` 时加载并计入哈希） |
| `dataset.segment_start_s` / `segment_end_s` | `0.0` / `4499.0` | 首末基础时间窗的**起始**时刻闭区间（s）；设为 `-1.0` 时自动使用录音首尾边界 |
| `dataset.segment_duration_s` / `segment_step_s` | `1.0` / `1.0` | 基础快拍窗长与滑动步长（s），对应采样点数须为整数（`full_interleaved` 要求时间窗互不重叠；`range_overlap` 支持 `step < duration`） |
| `dataset.signal_centering` / `fft_window` | `"full_record"` / `"boxcar"` | 去均值方式：`"full_record"`、`"per_window"` 或 `"none"`；FFT 窗函数：`"boxcar"` 或 `"hann"` |
| `dataset.frequency_selection_modes` | `["deep", "shallow"]` | 取自 `full`（须单独使用）、`mel`、`deep`、`shallow`、`adapt` 的非空去重列表；详见 [HDF5 数据集与划分指南](../data_processing/hdf5-datasets-and-splits.md) |
| `dataset.frequency_selection_config.*` | `mel: 64` (`1..750` Hz), `adapt: 16` (`max=0`) | 包含 `mel_{num_bins,min_freq_hz,max_freq_hz}`、`{deep,shallow}_target_freq_hz` 与 `adapt_{num_bins,min_freq_hz,max_freq_hz,max_num_segments}`（`0` 表示使用全部有效训练时间窗） |
| `dataset.split_strategy` / `train_test_ratio` | `"full_interleaved"` / `[4, 1]` | 划分策略：`"full_interleaved"` 或 `"range_overlap"` |
| `dataset.{train_side,half_duration_s,gap_s,test_step_s}` | `"before"` / `800.0` / `15.0` / `1.0` | `range_overlap` 专属参数；将 `test_step_s` 设为 `0.0` 可自动继承各特征方法的有效时间窗步长 |
| `dataset.supplemental_features` | `["pressure"]`（配置缺省时 `[]`） | 可选去重列表：`pressure` / `aca` / `aca_author`；额外生成同步未归一化复声压、历史紧凑适配或完整作者候选的Log-Mel/GCC-PHAT，不改 `/X`，详见[HDF5旁路契约](../data_processing/hdf5-datasets-and-splits.md#可选原生特征旁路) |
| `dataset.manual_dataset_variant_tag` | `""` | 由字母、数字、`_` 或 `-` 组成的安全数据集变体标签 |
| `rbd.{beam_selection,frequency_estimation}` | `"best"` / `"selected"` | 波束选择：`"best"` 或 `"multipath"`；频点估计：`"selected"` 或 `"full"`（启用 `RBD` 时校验；`frequency_selection_modes = ["full"]` 要求设为 `"full"`，且 `"full"` 会输出全频谱 `RBD` 频点） |
| `rbd.{use_plane_wave,normalize_spectrum}` | `false` / `false` | 是否使用平面波导向时延；是否在波束形成前对频谱做归一化 |
| `rbd.{angle_min_deg,angle_max_deg,num_angles}` | `-90.0` / `90.0` / `181` | `[-90, 90]` 范围内的掠射角搜索网格，要求 `angle_min_deg < angle_max_deg` 且 `num_angles >= 2` |
| `rbd.multipath_options.*` | `-6.0` / `2.0` / `181` / `3.0` | 依次为 `peak_threshold_db`、`min_separation_deg`、`max_num_peaks`、`sidelobe_reject_db`；详见 [RBD 多途检测](../data_processing/rbd-multipath-detection.md) |
| `scm.num_snapshots_per_segment` / `snapshot_overlap_count` | `1` / `0` | 多快拍 SCM 参数（`Ns >= 1`，`0 <= overlap < Ns`；当复合时间窗存在重叠时要求划分策略为 `range_overlap`） |
| `scm.norm_floor` | `1e-12` | 快拍频谱范数正下界（`<= 1.0`） |

## 神经网络训练、GRNN 与可选 MFP 配置

| 参数 | 默认值 | 约束条件与含义 |
|---|---|---|
| `training.{epochs,batch_size,predict_batch_size}` | `100` / `64` / `64` | 正整数训练轮数、训练批大小与预测批大小 |
| `training.{lr,weight_decay}` | `3e-4` / `1e-4` | 正学习率；非负 AdamW 权重衰减系数 |
| `training.{base_channels,dropout}` | `16` / `0.15` | 正整数卷积基础通道宽度（`ResNet` 使用固定的 torchvision 通道宽度）；`[0, 1)` 内的 Dropout 比例 |
| `training.{loss_space,huber_beta,normalize_input}` | `"km"` / `0.5` / `true` | `"km"` 或 `"normalized"` 空间的 SmoothL1 损失；非负阈值 `huber_beta`；逐样本实部/虚部 z-score 归一化（声明 `DATASET_INPUT_NORM = False` 的旧默认 7 种模型——`complex_FreqResNet`、`niu_Classifier`、`complex_FreqResNet_LD`、`aca_ResConformer`、`mtcl_Net`、`complex_FreqResNet_LD_MTCL`、`complex_FreqConformer_LD`——以及 5 种论文核心模块、4 种专题 04 音频小样本模块、专题 05 的 `complex_ConformerProtoNet` 与专题 06 的 `complex_BridgeProtoNet` 始终禁用数据集级 z-score） |
| `training.{val_split_mode,val_fraction,val_gap_s}` | `"random"` / `0.25` / `0.0` | 验证集划分模式：固定种子的 `"random"` 随机留出、尾部连续的 `"blocked"` 留出，或分 5 段内部连续留出的 `"periodic_blocked"`（配合双侧时间隔离缓冲带 `val_gap_s >= 0`，单位为秒） |
| `training.train_subsample_stride` | `1` | 可选正整数训练下采样步幅：划分验证集后对 `train_idx` 执行保端点均匀下采样（保留首尾距离凸包 `[r_min, r_max]`，不改变 `val_idx` 与测试集），转发为神经网络训练参数 `--train-subsample-stride`（若未在 `[grnn]` 中显式覆盖 `reference_subsample_stride`，小样本协议配置同步设置 `[grnn].reference_subsample_stride` 转发为 GRNN 构建参数 `--reference-subsample-stride`） |
| `training.num_workers` | `0` | 非负整数 DataLoader 工作进程数 |
| `training.optimizer` | `"adamw"`（缺省） | 显式可选 `adamw` 或 `adam`，转发 `--optimizer`；配置省略该字段时保持历史行为，不注入新的默认配置字段 |
| `training.grad_clip_max_norm` | `5.0`（缺省） | 非负有限数；`0`完全禁用梯度裁剪，正值为范数上限。写入checkpoint/summary，续训必须一致；缺字段的历史共享checkpoint按5识别 |
| `training.lr_schedule` | `"cosine"`（缺省） | 显式可选 `cosine` 或 `constant`，转发 `--lr-schedule`；续训保持优化器和调度身份并开启同类型新阶段，禁止静默换算法 |
| `training.mtcl_lambda_cl` | `0.25`（缺省） | 可选非负有限数，转发 `--mtcl-lambda-cl` 覆盖 `mtcl_Net` 距离核 KL 权重（如设为 `0.20` 与 `complex_FreqResNet_LD_MTCL` 构成等权 `2×2` 消融；其他模型忽略） |
| `training.conformer_{striation_branch,contrast_calibration,hybrid_readout}` | `true`（缺省） | 三个可选布尔值：设为 `false` 时分别转发 `--no-striation-branch`、`--no-contrast-calibration`、`--no-hybrid-readout` 以对 `complex_FreqConformer_LD` 执行逐组件正交消融（序列化写入检查点，续训须一致） |
| `training.proto_{bc_backbone,filter_mix,rnc_loss,local_residual}` | `true`（缺省） | 四个可选布尔值：设为 `false` 时分别转发 `--no-proto-bc-backbone`、`--no-proto-filter-mix`、`--no-proto-rnc-loss`、`--no-proto-local-residual` 以对 `audio_ProtoKernelNet` 执行逐组件正交消融（序列化写入检查点 `model_config`，续训须一致；其他模型忽略） |
| `training.cproto_{striation_branch,contrast_calibration,memory_rnc,multiscale_tangent}` | `true`（缺省） | 四个可选布尔值（`cproto_striation_branch`、`cproto_contrast_calibration`、`cproto_memory_rnc`、`cproto_multiscale_tangent`）：设为 `false` 时由 `worker.py` 分别映射转发为 `--no-cproto-striation-branch`、`--no-cproto-contrast-calibration`、`--no-cproto-memory-rnc`、`--no-cproto-multiscale-tangent` CLI 参数，仅在训练 `complex_ConformerProtoNet` 时生效以执行逐组件正交消融（序列化写入检查点 `model_config`，续训须一致；其他模型忽略） |
| `training.bproto_{radial_clean,striation_product,hybrid_ld_readout,batch_renorm}` | `true`（缺省） | 四个可选布尔值（`bproto_radial_clean`、`bproto_striation_product`、`bproto_hybrid_ld_readout`、`bproto_batch_renorm`）：设为 `false` 时由 `worker.py` 分别映射转发为 `--no-bproto-radial-clean`、`--no-bproto-striation-product`、`--no-bproto-hybrid-ld-readout`、`--no-bproto-batch-renorm` CLI 参数，仅在训练 `complex_BridgeProtoNet` 时生效以执行逐组件正交消融或 `(BatchRenorm × BatchSize)` 析因实验（其他模型忽略；序列化写入检查点 `model_config`，预测时按检查点精确重建配置且续训须一致） |
| `grnn.{cv_folds,spread,sigma_candidates}` | `5` / `0.01` / 29 个网格候选值 | `cv_folds = 0` 时直接使用固定平滑因子 `spread`；`cv_folds >= 2` 时要求提供非空的 `sigma_candidates` 列表 |
| `grnn.{standardize_input,per_sample_channel_norm}` | `false` / `false` | 是否基于参考集做逐特征坐标 z-score 标准化；是否做逐样本实部/虚部通道归一化 |
| `grnn.{batch_size,predict_batch_size}` | `1024` / `1024` | 正整数评估分块批大小 |
| `grnn.max_{reference,validation,predict}_samples` | `0` / `0` / `0` | 非负整数样本数上限（`0` 表示保留全部有效时间窗） |
| `grnn.{val_split_mode,val_fraction,val_gap_s}` | `"legacy"` / `0.2` / `0.0`（缺省） | 可选 `legacy` 或 `periodic_blocked`；后者与神经网络共用真实窗口支持切分，为对齐实验应显式设置相同验证比例/隔离参数，仅train建库，不回灌val；要求候选σ非空且参考/验证样本数不限量 |
| `grnn.reference_subsample_stride` | `1` | 可选正整数 GRNN 参考库保端点均匀下采样步幅（转发为 `grnn/main.py build --reference-subsample-stride`） |
| `mfp.env_file` | `"simulation/kraken/input_kraken.env"` | 可选 `[mfp]` 表：KRAKEN 环境文件 `.env` 的相对路径（拒绝包含 `..` 的路径穿越） |
| `mfp.range_{min,max,step}_km` | `0.50` / `2.50` / `0.005` | 正数距离搜索上下界与步长（km，要求 `range_min_km <= range_max_km`） |
| `mfp.depth_{min,max,step}_m` | `4.0` / `100.0` / `2.0` | 正数辅助声源深度读出网格上下界与步长（m，要求 `depth_min_m <= depth_max_m`）；与LFDMFP全水柱积分独立，不控制积分节点或收敛精度 |
| `mfp.lfd_integration_max_cell_m` | `2.0` | 独立积分初始最大单元宽度（m，有限正数）；完整 `[0,H]` 水柱每单元8点开放Gauss–Legendre，逐次将单元宽度减半 |
| `mfp.lfd_integration_rtol` | `1e-5` | `(0,1)` 内阈值：全部距离、参与频率及保留频对的算子差成本界除以水深H，须连续两次不超过该值；不是连续真误差的相对容限 |
| `mfp.lfd_integration_max_refinements` | `6` | `2..8` 整数，允许的最大减半细化次数；耗尽仍未连续两次达标则拒绝构建参考库 |
| `mfp.{lfd_max_delta_freq_hz,points_per_wavelength,batch_size}` | `25.0` / `20.0` / `64` | 正数 LFDMFP 最大差频间隔（Hz）、有限差分网格密度（`>= 8.0`）与正整数评估批大小 |

`experiment.networks` 还允许显式启用论文核心模块 `PAPER_NEURAL_MODELS`（`NiuFNN` 双路，以及仅 `SCM` 的 `ACA_Paper`、`ACA_Author`、`LD_Paper`、`MTCL_Paper`，共 5 架构 / 6 槽位）、专题 04 小样本音频启发模块 `TOPIC04_NEURAL_MODELS`（`audio_FilterMixNet`、`audio_BCSubSpecNet`、`audio_SpecMAENet`、`audio_ProtoKernelNet`，全部支持 `RBD`/`SCM` 双路，共 4 架构 / 8 槽位）、专题 05 波导条纹-原型核融合模块 `TOPIC05_NEURAL_MODELS`（`complex_ConformerProtoNet`，支持 `RBD`/`SCM` 双路，1 架构 / 2 槽位）与专题 06 以 `Bridge A` 为基座的全密度与全象限 SOTA 模块 `TOPIC06_NEURAL_MODELS`（`complex_BridgeProtoNet`，支持 `RBD`/`SCM` 双路，1 架构 / 2 槽位）；全目录共 **24 种架构 / 44 个模型槽位**（其中可训练神经模型 21 架构 / 38 槽位：`RBD` 17、`SCM` 21），默认列表（13 架构 / 26 槽位）保持不变。不支持的模型/方法组合直接拒绝。论文核心模块、`audio_ProtoKernelNet`、`complex_ConformerProtoNet` 与 `complex_BridgeProtoNet` 采用各自完整 `compute_loss`，不受普通 SmoothL1 配置叠加；论文模块类别数、物理 sigma、AGC 及阶段等适配值见[核心配置](../../../scripts/network_training/neural/paper_models/configs.py)与[运行时契约](../../../scripts/network_training/neural/paper_models/README.md)，专题 04 的 168 份预注册协议配置（48 份主矩阵 + 96 份四组件正交 LOO 消融 + 24 份 `batch_size = 16` 小样本敏感性诊断，100% 复用既有 HDF5 缓存）详见 [`presets/small_sample_generalization/topic04_audio_fewshot/`](../../../scripts/remote_workflow/presets/small_sample_generalization/topic04_audio_fewshot/README.md)，专题 05 的 **228 份**冻结 `.toml` 预设配置（分属 `bridge_a/` 48 份、`main_matrix/` 48 份、`ablation_loo/` 96 份、`batch_factorial/` 36 份，驱动 285 组运行且 100% 复用既有 HDF5 缓存）详见 [`presets/small_sample_generalization/topic05_waveguide_proto/`](../../../scripts/remote_workflow/presets/small_sample_generalization/topic05_waveguide_proto/README.md)，专题 06 的 **216 份**冻结 `.toml` 预设配置（分属 **7 个叶目录**：`main_bs64/` 48 份、`main_bs16/` 48 份、`ablation_loo/{wo_radial_clean,wo_striation_product,wo_hybrid_ld,wo_batch_renorm}/` 各 24 份共 96 份、`renorm_factorial/` 24 份，驱动 **270 个运行槽位**且 100% 复用既有 HDF5 缓存，由纯标准库汇总器 [`scripts/remote_workflow/topic06_bridge_sota_summary.py`](../../../scripts/remote_workflow/topic06_bridge_sota_summary.py) 统一审计 1,514 跨专题槽位）详见 [`presets/small_sample_generalization/topic06_bridge_sota/`](../../../scripts/remote_workflow/presets/small_sample_generalization/topic06_bridge_sota/README.md)，专题 07 的 **108 份**冻结 `.toml` 预设配置（分属 **9 个叶目录**，驱动 **132 个全矩阵补测槽位**，联合专题 06 `PartA2` 构成 `192` 平衡槽位并由纯标准库汇总器 [`scripts/remote_workflow/topic07_full_matrix_summary.py`](../../../scripts/remote_workflow/topic07_full_matrix_summary.py) 审计）详见 [`presets/small_sample_generalization/topic07_full_matrix/`](../../../scripts/remote_workflow/presets/small_sample_generalization/topic07_full_matrix/README.md)，专题 08 的 **216 份**冻结 `.toml` 预设配置（分属 **10 个叶目录**，驱动 **270 个补充槽位**且 `100% SKIP` 命中 `Q1–Q5` 8 文件缓存，联合只读专题 06 `1,514` 槽位构成 `1,784` 合并槽位并由纯标准库汇总器 [`scripts/remote_workflow/topic08_supplemental_summary.py`](../../../scripts/remote_workflow/topic08_supplemental_summary.py) 审计）详见 [`presets/small_sample_generalization/topic08_jasa_supplement/`](../../../scripts/remote_workflow/presets/small_sample_generalization/topic08_jasa_supplement/README.md)与[专题 08 报告](../../report/08-jasa-supplemental-mechanisms-report.md)，专题 09 的 **60 份**冻结 `.toml` 预设配置（`task91_scm_bs16/{q1..q4}` 48 份 + `task92_rbd_q5_bs16` 12 份，驱动 **60 组运行 / 204 个训练槽位**，两阶段新建 4 组精简 `["aca"]` 活体 SCM 缓存 + `56/60 SKIP`，由纯标准库汇总器 [`scripts/remote_workflow/topic09_field_baselines_summary.py`](../../../scripts/remote_workflow/topic09_field_baselines_summary.py) 审计）详见 [`presets/academic_baselines/topic09_field_baselines/`](../../../scripts/remote_workflow/presets/academic_baselines/topic09_field_baselines/README.md)与[专题 09 报告](../../report/09-field-baselines-cross-density-report.md)。

`ACA_Author` 必须显式请求 `dataset.supplemental_features=["aca_author"]`（可另含其他旁路），且只选SCM、1500 Hz、1 s、单快拍、`signal_centering="none"`。工程预设为 [`full_methods_20261109/aca_author_smoke.toml`](../../../scripts/remote_workflow/presets/academic_baselines/full_methods_20261109/aca_author_smoke.toml)，只有32个原始秒窗和2 epochs；不可冒充论文正式结果或用于选择正式超参。

完整仿真预训练、跨事件迁移及原生输入Q评测由独立`paper-study --plan PATH` JSON契约编排，不使用本页通用TOML的100轮/AdamW等设置替代原方法阶段。类型、门禁/来源SHA、固定模型与各阶段预算见[多阶段运行指南](run-and-validate.md#完整论文方法与统一q多阶段运行)。原生计划与统一Q计划采用不同身份，不能将旧`from_scratch_ablation`或`single_domain_range_ablation`改名为完整迁移结果。

`review_20261109` 配置同时请求pressure/aca，并将GRNN周期holdout与神经网络对齐；此前专题03及未声明该选项的配置仍采用GRNN `legacy` 行为。新LFDMFP按预先声明的 `0<Δf≤lfd_max_delta_freq_hz` 频对及有效模态筛选，逐快拍/频对标量成本等权平均后argmin，参考库采用 `song2024_eq3_5_11_pressure_gl8_operators_v2`，记录算法/聚合版本、开放GL8节点与权重、复数预积分算子及逐次收敛证据；旧Hadamard与压力梯形v1参考库均拒绝加载。固定模态解的积分门禁不读取测试压力或标签，详见[积分精度审计](../../report/02-academic-baselines-comparison-report.md#56-lfdmfp全水柱开放gl8算子与收敛证书)。
