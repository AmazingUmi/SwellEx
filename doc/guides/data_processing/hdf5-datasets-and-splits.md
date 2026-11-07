# HDF5 数据集与划分策略

## 数据集生成

纯 CPU 生成入口为 `scripts/data_processing/generate.py --config PATH [--method {RBD,SCM} ...]`（`generation_config.py` 提供基于标准库的 `[dataset]`、`[rbd]` 与 `[scm]` 模式校验；`generation_core.py` 负责时间窗、划分与 HDF5 写入；`feature_math.py` 计算声学特征；`validate.py` 执行数值基准校验，`validate.py datasets --root PATH --report PATH [--methods ...]` 校验 HDF5 结构与物理不变量）。原始输入包括 VLA 通道 MAT 文件（阵元数 `E` 由 `positions_vla.txt` 动态读取）、距离/位置文本轨迹以及声速剖面 CTD 文件（`Origindata/environments/ctds/<ctd_file>`，仅在请求 `RBD` 时加载）。`scripts/data_processing/matlab_reference/` 下的静态 MATLAB 参考代码仅用于公式对照，严禁执行。

- **去均值与 FFT 加窗**：`dataset.signal_centering` 支持 `"full_record"`（预设默认值，按整段加载录音逐阵元减去均值）、`"per_window"`（加窗前按单快拍/时间窗逐阵元去均值）与 `"none"`。`dataset.fft_window` 支持 `"boxcar"`（预设默认矩形窗）与 `"hann"`（`np.hanning`）。自适应频点选择（`adapt`）严格仅在有效训练时间窗上拟合（`adapt_max_num_segments = 0` 表示使用全部有效训练窗）。
- **原子化输出**：通过临时文件原子写入 `outputs/Datasets/<name>_<12hex_fingerprint>/`（按特征路线独立计算哈希指纹，因此修改 `[rbd]` 或 `ctd_file` 不会使 `SCM` 缓存失效，修改 `[scm]` 也不会使 `RBD` 失效），同时写入 JSON 溯源清单与原始输入 SHA256 校验和。

## HDF5 存储契约

`/X` 以逻辑轴顺序存储为 `float32`（附带 `axis_order` 与 `storage_axis_order` 属性；当元数据完整时，加载器亦兼容反向的 MATLAB 存储轴序）。一维向量字段统一存储为 `[N, 1]`：

```text
/y_range_km, /valid_sample
/time/{window_start_s, window_center_s, window_stop_s, sample_start_idx, sample_stop_idx}
/frequency/freq_hz                    严格递增、有限且 >= 0（长度 F）
/array/{element_idx, depth_m}         1..E，深度严格递增且 >= 0
/pair/{numerator_element_idx, denominator_element_idx}   1-based 列主序阵元对（仅 SCM）
/range/{range_time_s, range_km_raw}
/split/source_segment_idx             1-based 原始时间窗索引
```

数据加载器自动过滤无效或非有限标签（`valid_sample == 0` 或非有限 `/y_range_km`），拒绝包含非有限值的 `/X`，并在训练/验证/测试文件以及模型检查点/参考库之间严格比对物理输入签名 `input_signature`（频点序列、阵元编号/深度轴与阵元对序列）。

## 特征路线

| 路线 | 逻辑 `/X` 形状 | 网络输入张量 | 物理定义 |
|---|---|---|---|
| `RBD` | `[S, E, F, 2]` | `[batch, 2, E, F]` | 基于 `rbd.{angle_min_deg,angle_max_deg,num_angles}` 的 Bartlett 波束形成等效格林函数估计（`best` 取最强波束，非直流有效频点列满足单位范数误差 `<= 2e-6`；`multipath` 按功率加权聚合局部峰值，列范数 `<= 1 + 2e-6`；诊断量存于 `/rbd`，详见 [RBD 多径峰值检测](rbd-multipath-detection.md)） |
| `SCM` | `[S, P, F, 2]` | `[batch, 2, P, F]` | 按 `[scm]` 参数（`num_snapshots_per_segment`、`snapshot_overlap_count`、`norm_floor`）对单快拍单位范数声压向量外积做多快拍平均，提取对角线及上三角阵元对（`i<=j`，$P=E(E+1)/2$；详见 [GRNN 方法说明](../network_training/grnn-method.md)） |

复数通道轴顺序固定为 `(real, imag)`；`SCM` 阵元对索引按 1-based 列主序（column-major）存储。

## 时间窗、多快拍、频点选择与数据集划分

- **时间窗与多快拍参数**：`segment_duration_s` 与 `segment_step_s` 必须在闭区间起点范围 `[segment_start_s, segment_end_s]` 内对齐整数采样点（`-1.0` 或 `null` 表示自动取录音边界）。在 `[scm]` 下，每个样本组合 `num_snapshots_per_segment`（`Ns >= 1`）个基础快拍，相邻样本按 `Ns - snapshot_overlap_count`（`0 <= overlap < Ns`）个快拍步进，单快拍按范数下限 `norm_floor`（默认 `1e-12`）做 $\ell_2$ 归一化。`full_interleaved` 要求相邻样本时间窗无重叠以防止训练/测试原始采样点泄漏；`range_overlap` 支持重叠基础时间窗与多快拍重叠 `SCM` 窗口（`gap_s` 必须保证最近会遇点两侧训练/测试采样点完全不相交）。
- **跨路线一致性校验**：当 `RBD` 与 `SCM` 共享完全相同的时间窗网格（`Ns=1`、`overlap=0` 且频点模式一致）时，验证器自动强制校验两路线样本数、时间戳与距离标签逐一对齐；多快拍或单路线运行时则按各自配置独立校验。
- **频点选择模式**：支持从 `full`（单独使用）、`mel`（64 个 Mel 等距频点）、`deep`（`[49,64,79,94,112,130,148,166,201,235,283,338,388]` Hz）、`shallow`（`[109,127,145,163,198,232,280,335,385]` Hz）与 `adapt`（在有效训练窗上拟合的 16 个自适应频点）中选取并吸附到去重升序的单边 FFT 频点（不做子带积分）。启用 `RBD` 时，`frequency_selection_modes = ["full"]` 要求同时设置 `rbd.frequency_estimation = "full"`，此时 `RBD` 输出完整单边 FFT 频率轴（`0..fs/2`）。

### 训练/测试集划分与训练期验证集切分

| 阶段与策略 | 划分规则 |
|---|---|
| 生成期 `full_interleaved` | 按 `train_test_ratio`（默认 `[4, 1]`）在候选时间窗上执行确定性周期交错划分 |
| 生成期 `range_overlap` | 剔除最近会遇点（CPA）邻域 `± floor(gap_s / step_s)` 个时间窗，两侧各截取至多 `half_duration_s`，仅保留落入双侧共有距离交集 `[max(Lmin, Rmin), min(Lmax, Rmax)]` 的时间窗，按 `train_side`（`before` 或 `after`）指定训练侧，并可按 `test_step_s` 对测试集做时序降采样 |
| 训练期验证切分（`--val-split-mode`） | 若未显式提供 `--val-data` 或 `*_val.h5`，`neural/data.py` 从训练集切分验证集：支持 `random`（固定种子随机留出）、`blocked`（时序末尾整块留出）与 `periodic_blocked`（保留航迹首尾端点、在内部均匀切出多段验证块，并依据 `/time/{window_start_s,window_stop_s}` 强制剔除验证块两侧时间间隔 `< val_gap_s` 的训练样本以消除滑动/多快拍窗口重叠泄漏） |

`range_overlap` 保证双侧距离区间存在交集（不强制两侧样本数相等或标签分布一致），并在任一侧为空或距离区间无交集时直接报错拒绝。
