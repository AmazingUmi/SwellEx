# HDF5 数据集与划分策略

## 数据集生成

纯 CPU 生成入口为 `scripts/data_processing/generate.py --config PATH [--method {RBD,SCM} ...]`（`generation_config.py` 提供基于标准库的 `[dataset]`、`[rbd]` 与 `[scm]` 模式校验；`generation_core.py` 负责时间窗、划分与 HDF5 写入；`feature_math.py` 计算声学特征；`validate.py` 执行数值基准校验，`validate.py datasets --root PATH --report PATH [--methods ...]` 校验 HDF5 结构与物理不变量）。原始输入包括 VLA 通道 MAT 文件（阵元数 `E` 由 `positions_vla.txt` 动态读取）、距离/位置文本轨迹以及声速剖面 CTD 文件（`Origindata/environments/ctds/<ctd_file>`，仅在请求 `RBD` 时加载）。`scripts/data_processing/matlab_reference/` 下的静态 MATLAB 参考代码仅用于公式对照，严禁执行。

- **去均值与 FFT 加窗**：`dataset.signal_centering` 支持 `"full_record"`（预设默认值，按整段加载录音逐阵元减去均值）、`"per_window"`（加窗前按单快拍/时间窗逐阵元去均值）与 `"none"`。`dataset.fft_window` 支持 `"boxcar"`（预设默认矩形窗）与 `"hann"`（`np.hanning`）。自适应频点选择（`adapt`）严格仅在有效训练时间窗上拟合（`adapt_max_num_segments = 0` 表示使用全部有效训练窗）。
- **原子化输出**：通过临时文件原子写入 `outputs/Datasets/<name>_<12hex_fingerprint>/`（按特征路线独立计算哈希指纹，因此修改 `[rbd]` 或 `ctd_file` 不会使 `SCM` 缓存失效，修改 `[scm]` 也不会使 `RBD` 失效），同时写入 JSON 溯源清单与原始输入 SHA256 校验和。远端 `haiqin` 工作区的三大分组（活体主线 `datasets/{RBD,SCM}/`、历史归档 `datasets/archive/` 与独立论文方法 `datasets/paper_studies/`）完整目录结构与清单见 [远端数据集路径结构与分组](remote-dataset-layout.md)。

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
- **跨路线一致性校验**：当 `RBD` 与 `SCM` 共享完全相同的时间窗网格（`Ns=1`、`overlap=0` 且频点模式一致）时，验证器自动强制校验两路线样本数、时间戳与距离标签逐一对齐；多快拍或单路线运行时则按各自配置独立校验（注意不同基础窗长下的 `mel64` 吸附网格不同，例如 `RBD 9s`［$\Delta f=1/9\text{ Hz}$］与 `SCM 17×1s`［$\Delta f=1\text{ Hz}$］仅共享 `11/64` 个完全一致频点，其余 `53/64` 频点偏差最高达 `0.444444 Hz`，且 Hann 等效噪声带宽相差 `9×`）。
- **频点选择模式**：支持从 `full`（单独使用）、`mel`（64 个 Mel 等距频点）、`deep`（`[49,64,79,94,112,130,148,166,201,235,283,338,388]` Hz）、`shallow`（`[109,127,145,163,198,232,280,335,385]` Hz）与 `adapt`（在有效训练窗上拟合的 16 个自适应频点）中选取并吸附到去重升序的单边 FFT 频点（不做子带积分）。启用 `RBD` 时，`frequency_selection_modes = ["full"]` 要求同时设置 `rbd.frequency_estimation = "full"`，此时 `RBD` 输出完整单边 FFT 频率轴（`0..fs/2`）。

### 训练/测试集划分与训练期验证集切分

| 阶段与策略 | 划分规则 |
|---|---|
| 生成期 `full_interleaved` | 按 `train_test_ratio`（默认 `[4, 1]`）在候选时间窗上执行确定性周期交错划分 |
| 生成期 `range_overlap` | 剔除最近会遇点（CPA）邻域 `± floor(gap_s / step_s)` 个时间窗，两侧各截取至多 `half_duration_s`，仅保留落入双侧共有距离交集 `[max(Lmin, Rmin), min(Lmax, Rmax)]` 的时间窗，按 `train_side`（`before` 或 `after`）指定训练侧，并可按 `test_step_s` 对测试集做时序降采样 |
| 训练期验证切分（`--val-split-mode`） | 若未显式提供 `--val-data` 或 `*_val.h5`，`neural/data.py` 从训练集切分验证集：支持 `random`（固定种子随机留出）、`blocked`（时序末尾整块留出）与 `periodic_blocked`（保留航迹首尾端点、在内部均匀切出多段验证块，按中心时刻施加 `val_gap_s` 隔离带，并使用 `/time/{window_start_s,window_stop_s}` 独立剔除与验证窗口真实支持重叠的训练样本） |

`range_overlap` 保证双侧距离区间存在交集（不强制两侧样本数相等或标签分布一致），并在任一侧为空或距离区间无交集时直接报错拒绝。

## 可选原生特征旁路

`dataset.supplemental_features` 是可选的去重列表，缺省为 `[]`，可选值为 `"pressure"`、`"aca"`、`"aca_author"`。它们由原始时间窗另外生成，不改动 RBD/SCM `/X` 的定义，选择与溯源写入数据集清单并参与缓存区分。默认 `full`、`train_before`、`train_after` 请求 `["pressure"]`；专题02 `review_20261109` 请求前两者，完整作者ACA另用新旁路；旧缓存不能当作包含旁路的新缓存复用。

| HDF5 路径 | 形状与定义 |
|---|---|
| `/pressure/snapshots` | `float32 [sample,snapshot,element,frequency,real_imag]`，同步、未归一化的 FFT 复声压，不做跨频或跨快拍平均 |
| `/pressure/snapshot_start_s` | `[sample,snapshot]`，以秒记录各快拍起始时刻；组属性含 `schema=synchronous-pressure-v1`、`normalization=none`、FFT窗、去均值、快拍时长及步长 |
| `/aca/log_mel` | `[sample,4,64,frame]`（21阵元VLA默认均匀选四阵元，0-based `[0,7,13,20]`），保留原始音频能量的自然对数 Mel 滤波器组功率 |
| `/aca/gcc_phat` | `[sample,6,129,frame]`，四阵元全部六对的带符号时延 `-64..64` 样本 GCC-PHAT |
| `/aca_author/log_mel` | `[sample,21,75,64]`，完整作者候选；轴为sample/element/frame/mel，逐阵元dB功率 |
| `/aca_author/gcc_phat` | `[sample,210,75,64]`，全部阵元对；轴为sample/pair/frame/lag，lag −32…31 |

ACA 直接从对应原始音频片段生成，Hann 40样本、hop20，不补帧；`n_fft=256`、64个Mel滤波器、时延范围与子阵选择是明确披露的实现适配。它有真实片段内时间轴，不是选取64个Mel刻度频点，也不从归一化SCM对角线/相位合成。`/aca` 元数据保存帧起点，结合 `/time/window_start_s` 恢复绝对时间；全阵元物理签名与子阵/阵元对签名均须保留。原生表示通过 `native_input_signature` 另作跨训练、验证、测试及检查点比对。

上段描述旧 `/aca` 适配。独立 `/aca_author` 固定为21元、1500 Hz、1 s、单快拍、不去均值；采用FFT1024、周期Hann40/hop20、居中零填充、Slaney滤波器及逐阵元80 dB截幅，原生帧/lag轴与版本必须精确核对。W9、子阵和旧轴序均拒绝，不能静默裁剪。细节及作者源码对照见[完整方法清单](../../report/02-academic-baselines-comparison-report.md#63-完整方法材料s59时间通道审计与仿真迁移门禁)。

仿真数据由独立 `simulation_bank.py` 写 `swellex-simulation-bank-v1`：原生KRAKEN/FIELD全复压力、逐频单位范数SCM及源深/距离/坐标组/域/分区与求解器来源；不伪造 `/time` 录音字段，不走海试dataset validator。标准/扰动配对manifest核对真实环境/声压差异、相同坐标与分区。SIO、KRAKEN和仿真bank模块的可执行计划与工程边界同见上述清单。

LFDMFP 必须消费同步声压旁路，缺失时拒绝，不能用旧平均SCM或波束响应静默替代。同一时间/频率协议下，RBD与SCM载体的同声压评估不构成两个独立物理方法。

周期验证切分共享 `common/h5_utils.py:periodic_blocked_split_indices`：使用真实 `[window_start_s,window_stop_s)` 支持拒绝训练/验证原始采样点重叠，不能仅以中心间隔代替窗口支持；增大 `val_gap_s`（如 `9s` 窗设 `val_gap_s=9.0`）会在各固定验证块两侧剔除更多邻接训练窗（如 Event S5 `before`/`after` 各自减少 `80` 窗），因此跨尺度对比时须同步披露训练样本数、每轮步数与密度自适应门控先验的伴随变化。GRNN 的显式 `periodic_blocked` 模式与神经网络复用该函数；验证切分后再分别进行训练/参考库抽稀。当前Q协议 `val_gap_s=T_eff` 的索引是否保持，须以远端契约测试与对应报告核实，不把测试文件存在写成通过。

声压旁路的数值定义不受LFDMFP v2求积修复影响：开放GL8节点、预积分算子与收敛证据属于MFP参考库，不属于HDF5特征。求积精度在固定模态场上预先判定，不用海试压力或标签调参；见[积分精度审计](../../report/02-academic-baselines-comparison-report.md#56-lfdmfp全水柱开放gl8算子与收敛证书)。

## 完整方法的独立数据计划

`aca2025_study.py`、`ld2022_study.py`、`mtcl2026_study.py`分别生成论文派生协议的数据，不修改通用生成器的默认切分。原始输入、工具链和环境均显式pin SHA；实测拟合/留出写入不同HDF5。源库记录真实物理坐标与环境身份，不能用实测数据复制或随机特征伪装独立仿真域。

ACA的S59发布距离表相对音频有60秒原点差；本协议仅用标签覆盖的音频`[60,3900)`，保留原始窗编号，不能将发布表Duration直接当音频秒数。S5/S59位置表由深至浅、音频通道由浅至深，只反转位置映射。原标签为拖船轨迹代理且有插值间隙，不能解释为逐秒实测水下源真值，见[时间/通道审计](../../report/02-academic-baselines-comparison-report.md#63-完整方法材料s59时间通道审计与仿真迁移门禁)。

统一Q另由`native_q_study.py`按固定历史HDF5与summary复用原ID、中心、float32标签，原checkpoint内部索引由独立审计确认一致。ACA/LD取中心±0.5秒，MTCL取±1秒，不将旧W9平均SCM裁剪后声称原生输入。共同训练purge按旧支持与2秒中较大者计算；验证、留出中心及标签不变。Q1/Q2各额外剔除10个拟合窗，Q3/Q4保持原索引；跨模型采用同一安全训练集合。原生特征实际轴和窗口支持随每份HDF5记录，新模型之间的Q1/3或Q2/4差异不能解释为使用W9。

`native_q_ld_source.py`独立生成0.5–10 km源域，使165类物理轴覆盖Q训练标签；该模块只接受环境与求解器5个输入，不读取实测数据，不改原生LD的1–10 km源域计划。所有路径与完整工程门禁见[完整方法记录](../../report/02-academic-baselines-comparison-report.md#61-统一q使用原生输入36个正式运行完成)。

## Niu2019独立MAG契约

`niu2019_contract.py` 是仅依赖标准库的元数据契约；数值前端、纯仿真库、实测事件制备分别位于 `niu2019_frontend.py`、`niu2019_source.py`、`niu2019_measured.py`。MAG不伪装为SCM旁路，也不改变原 `/X` 的RBD/SCM定义。独立 `swellex-niu2019-mag-v1` 文件保存float32 `/X` 和 `/raw_magnitude`，均为 `[sample,201]`；频轴float64为200至400 Hz、1 Hz采样，接收阵元21、深度212.25 m，归一化为原文全向量min–max后每20点最大值归一。末尾不足20点仍保留，零分母映零且计数。

源库另存complex64 `/pressure`、真实仿真距离/深度、环境/坐标ID及train/val/test索引，按完整环境分区，不伪造录音时间。24环境×96距离×30深度共69,120行，16/4/4环境分区；保留环境、求解器与生产者源码SHA。实测库只有36个冻结扫频事件，保存7秒采样支持、事件/组ID、谱脊类型假设、船位距离代理与 `/nominal_source_depth_m`，不能把名义54 m保存成实测 `/source_depth_m`。无实测训练/验证行；事件先在不读标签/模型误差时冻结，随后只给最终留出附标签。

7秒矩形DFT不去均值、不补零，原生FFT间隔为1/7 Hz，取每7个bin得到1 Hz采样网格；不做CW抑制、源谱校准或标签驱动选片段。训练器只消费HDF5与纯标准库契约。频带、时长、环境先验和缩减计算预算均属明确SwellEx适配，详见[宽带方案与证据](../../report/02-academic-baselines-comparison-report.md#65-niu2019独立宽带路线的信号证据与冻结方案)。
