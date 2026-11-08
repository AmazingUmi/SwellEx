# 工作流配置默认值与参数约束

下表列出 [`presets/full.toml`](../../../scripts/remote_workflow/presets/full.toml) 的默认参数，所有字段均由 [`remote_workflow/config.py`](../../../scripts/remote_workflow/config.py) 与 [`data_processing/generation_config.py`](../../../scripts/data_processing/generation_config.py) 严格校验。自定义实验时，可从 `scripts/remote_workflow/presets/` 复制内置预设（`full`、`train_before`、`train_after`，或 `presets/{scm_multisnapshot,complex_freq_resnet,academic_baselines,small_sample_generalization}/` 下的专题协议配置），修改后通过 `--config PATH` 传入（`--config` 与 `--preset` 互斥；9 个核心顶层表及其文档规定的子表为必填项，`[mfp]` 表及 `[training].train_subsample_stride`、`[grnn].reference_subsample_stride` 为带默认值的可选项，任何未知或缺失字段均会直接报错）。每一份不同的配置都会生成独立的数据集缓存键与运行输出目录。

## 实验范围与远程执行

| 参数 | 默认值 | 约束条件与含义 |
|---|---|---|
| `schema_version` | `1` | 必填的配置模式版本号 |
| `experiment.methods` | `["RBD", "SCM"]` | 取自 `RBD`、`SCM` 的非空去重列表（`len >= 1`）；可被命令行 `--method` 覆盖 |
| `experiment.networks` | `["complex_CNN", "complex_FreqResNet", "ResNet18", "ResNet50", "niu_Classifier", "complex_FreqResNet_LD", "aca_ResConformer", "mtcl_Net", "complex_FreqResNet_LD_MTCL", "complex_FreqConformer_LD", "GRNN", "Bartlett_MFP", "LFDMFP"]` | 13 种注册架构（10 个神经网络 + `GRNN` + 2 个简正波匹配场评估器，双路共 26 个槽位）的非空去重列表（`len >= 1`）；可被命令行 `--network` 覆盖 |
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
| `training.{loss_space,huber_beta,normalize_input}` | `"km"` / `0.5` / `true` | `"km"` 或 `"normalized"` 空间的 SmoothL1 损失；非负阈值 `huber_beta`；逐样本实部/虚部 z-score 归一化（声明 `DATASET_INPUT_NORM = False` 的 7 种模型——`complex_FreqResNet`、`niu_Classifier`、`complex_FreqResNet_LD`、`aca_ResConformer`、`mtcl_Net`、`complex_FreqResNet_LD_MTCL`、`complex_FreqConformer_LD`——始终禁用数据集级 z-score） |
| `training.{val_split_mode,val_fraction,val_gap_s}` | `"random"` / `0.25` / `0.0` | 验证集划分模式：固定种子的 `"random"` 随机留出、尾部连续的 `"blocked"` 留出，或分 5 段内部连续留出的 `"periodic_blocked"`（配合双侧时间隔离缓冲带 `val_gap_s >= 0`，单位为秒） |
| `training.train_subsample_stride` | `1` | 可选正整数训练下采样步幅：划分验证集后对 `train_idx` 执行保端点均匀下采样（保留首尾距离凸包 `[r_min, r_max]`，不改变 `val_idx` 与测试集），转发为神经网络训练参数 `--train-subsample-stride`（若未在 `[grnn]` 中显式覆盖 `reference_subsample_stride`，小样本协议配置同步设置 `[grnn].reference_subsample_stride` 转发为 GRNN 构建参数 `--reference-subsample-stride`） |
| `training.num_workers` | `0` | 非负整数 DataLoader 工作进程数 |
| `grnn.{cv_folds,spread,sigma_candidates}` | `5` / `0.01` / 29 个网格候选值 | `cv_folds = 0` 时直接使用固定平滑因子 `spread`；`cv_folds >= 2` 时要求提供非空的 `sigma_candidates` 列表 |
| `grnn.{standardize_input,per_sample_channel_norm}` | `false` / `false` | 是否基于参考集做逐特征坐标 z-score 标准化；是否做逐样本实部/虚部通道归一化 |
| `grnn.{batch_size,predict_batch_size}` | `1024` / `1024` | 正整数评估分块批大小 |
| `grnn.max_{reference,validation,predict}_samples` | `0` / `0` / `0` | 非负整数样本数上限（`0` 表示保留全部有效时间窗） |
| `grnn.reference_subsample_stride` | `1` | 可选正整数 GRNN 参考库保端点均匀下采样步幅（转发为 `grnn/main.py build --reference-subsample-stride`） |
| `mfp.env_file` | `"simulation/kraken/input_kraken.env"` | 可选 `[mfp]` 表：KRAKEN 环境文件 `.env` 的相对路径（拒绝包含 `..` 的路径穿越） |
| `mfp.range_{min,max,step}_km` | `0.50` / `2.50` / `0.005` | 正数距离搜索上下界与步长（km，要求 `range_min_km <= range_max_km`） |
| `mfp.depth_{min,max,step}_m` | `4.0` / `100.0` / `2.0` | 正数声源深度搜索网格上下界与步长（m，要求 `depth_min_m <= depth_max_m`） |
| `mfp.{lfd_max_delta_freq_hz,points_per_wavelength,batch_size}` | `25.0` / `20.0` / `64` | 正数 LFDMFP 最大差频间隔（Hz）、有限差分网格密度（`>= 8.0`）与正整数评估批大小 |
