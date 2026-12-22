# 专题 11　Jetson Orin NX 16GB Super 边缘部署与实时测距评测计划

> 第一轮存档。原文中的命令、路径和状态对应历史快照，逐字原件见 Git 标签 `topic11-round1-measured`。 [专题导航](../README.md) · [路径对照](paths.csv)

**预注册计划，待执行。** 本专题沿用[专题 10](../../../doc/report/10-complete-field-methods-sparse-report.md)及前序实验的冻结权重和参考库，不重新训练参评模型。附录 A 的测距误差来自历史交付。板端时延、内存、功耗和精度变化均待实测。

**CPK-Net 能否在 15 W 和 10 W 两档下，每秒给出一次距离估计？** 在 Jetson 上回放 SwellEx-96 Event S5 的 21 通道声压，检查每一窗能否在下一窗到达前处理完毕。再与同板运行的其他方法比较时延、内存和能耗，量化降低计算精度带来的测距误差。

**执行交接**　[详细执行计划与 Gemini 值守手册](task-spec-detailed.md)按步骤列出操作、验收证据、人工切档和断点恢复规则。[资产清单 CSV](../../../scripts/remote_workflow/jetson_pack/configs/asset-plan.csv)提供附录 A 的 30 份配置及路径，实际复制后仍须验签。

## 执行流程

| 步骤 | 执行位置与操作 | 完成标志 |
| --- | --- | --- |
| [1　复制数据集和权重](#transfer) | `haiqin` 默认经 Tailscale 直传 Jetson，局域网地址备用 | 板端核对测试集、24 份权重、6 份参考库和参考预测，文件摘要一致 |
| [2　编写和验证测试脚本](#fidelity) | 本地编写，`haiqin` 验证，Jetson 试跑并核对预测 | 30 份资产各核对 700 窗，脚本和引擎版本固定，等待手动设档 |
| [3　正式测试](#benchmark) | 作者手动设为 **15 W**，Jetson 测完后暂停。作者再手动设为 **10 W**，Jetson 复测 | 每档完成 3 轮，分别保存时延、功耗、温度及运行日志 |
| [4　取回结果并分析](#delivery) | 本地从 Jetson 取回原始记录，`haiqin` 复算和绘图，本地整理报告 | 对照两档结果，列出满足实时要求的配置、实际能耗和精度代价 |

**正式测试有两次人工操作。** 全量保真通过后通知作者设置 15 W。15 W 全部测完并核对记录后，再通知作者设置 10 W。两次都等作者确认，再由脚本读取实际档位。测试程序不修改电源配置。

<a id="transfer"></a>

## 1　从 haiqin 复制数据集和权重到 Jetson

### 1.1　传输路径和文件清单（Task 11.0）

**默认走 Tailscale，局域网地址仅作备用。** 登录、数据传输、脚本部署和结果取回统一使用 SSH 别名 `haiqin`、`jetson`。首次复制由 Mac mini 发起调度，文件从 `haiqin` 直接传到 Jetson，不经 Mac mini 中转。

| 目标 | 默认别名与 Tailscale 地址 | 备用别名与局域网地址 |
| --- | --- | --- |
| haiqin | `haiqin` 或 `haiqin-tail` → `yiyang-lu@100.115.29.67` | `haiqin-lan` → `192.168.3.143` |
| Jetson | `jetson` 或 `jetson-tail` → `nvidia@100.113.7.87` | `jetson-lan` → `192.168.3.157` |

**2026-12-13 通信验收通过。** 禁用 SSH 连接复用后，Mac mini 经 Tailscale 分别登录两台主机成功。`haiqin` 与 Jetson 通过 Tailscale 和备用局域网地址均可双向登录，验收时 Tailscale 在两机间经局域网直连。两机双向 `rsync` 只读列举及模拟传输通过，双向 SSH 各传 32 MiB 内存数据，SHA256 均一致。尚未复制专题 11 的正式资产。

**执行前复核。** 在 `haiqin` 上运行 `ssh -o BatchMode=yes -o ControlPath=none -o StrictHostKeyChecking=yes jetson hostname`，核对返回的 `nvidia-desktop`，再检查板端剩余空间和两端的 `rsync`。若 Tailscale SSH 要求再次验证，通知作者完成确认。默认路径不可用时，核对备用地址与主机身份后显式选用 `-lan` 别名，并记录切换原因。

**建立清单，按文件复制。** 根据[附录 A](#assets)的 28 个运行编号和模型名，在 `haiqin` 的 `/mnt/SDD/project/SwellEx_validation/` 下定位以下文件。

| 对象 | 来源与核验 |
| --- | --- |
| 常规 SCM 测试集 | 从 `runs/<run_id>/project/outputs/Datasets/<dataset_name>/*_test.h5` 定位。18 个常规运行均为[文件软链接](../../../scripts/remote_workflow/worker.py#L122-L128)，16 个指向 `datasets/SCM/`，2 个指向 `datasets/archive/SCM/` |
| 完整实现的测试集 | 按[迁移记录](../../../doc/guides/data_processing/remote-dataset-layout.md#L128-L146)核对 `datasets/paper_studies/native_q/v1/{Q1,Q3}/{ACA_Author,LD_Paper,MTCL_Paper}/heldout.h5` 共 6 份。以清单摘要确认身份，不能仅凭形状去重 |
| 模型与预测 | 按附录 A.2 配对 24 份权重、6 份参考库和对应预测 CSV，保留运行、模型和数据集的映射 |

逐项解析真实路径，确认目标是相应来源目录内的常规文件，拒绝断链和越界目标。记录相对路径、实际来源、大小及 SHA256。用 [`rsync -aL`](https://download.samba.org/pub/rsync/rsync.1) 经 SSH 仅复制清单内文件到 `jetson:~/cpk_edge_bench/bundle/`，`-L` 将软链接替换为目标文件内容。保留相对目录，避免同名 `best.pt` 覆盖。中断后按原清单续传。

**验收**　Jetson 逐文件检查常规文件类型、大小和 SHA256，拒绝残留软链接。补传缺失或不一致的文件。30 份资产均能找到对应测试集和预测 CSV 后，进入脚本开发。声压切片与中间分数在 §2.1 补传。

### 1.2　保真、时延和功耗的覆盖范围

[附录 A](#assets) 沿用原有 8 组编号，区分 10 种方法。每份资产都做保真验证。时延按输入形状、网络结构和记忆库规模去重。功耗再从时延矩阵中选取代表配置。下表的数字均为**配置数**，尚未乘以后端和轮次。

| 方法 | 保真 | 时延 | 功耗 | 时延主测工况 |
| --- | ---: | ---: | ---: | --- |
| CPK-Net | 4 | 4 | 4 | Q1、Q3 各测 100% 和 12.5% |
| CPK-Base | 4 | 4 | 2 | Q1、Q3 各测 100% 和 12.5% |
| Freq. Conformer (LD) | 2 | 2 | 1 | Q1、Q3 各测 100% |
| ACA-Net (21-el) | 4 | 1 | 1 | Q3 100% |
| LD-1D-CNN (FT) | 4 | 1 | 1 | Q3 100% |
| MTCL-Net (FT) | 2 | 1 | 1 | Q3 100% |
| MTCL-Net (1-dom.) | 2 | 2 | 1 | Q1、Q3 各测 100% |
| Niu-FNN | 2 | 2 | 1 | Q1、Q3 各测 100% |
| GRNN (blocked) | 4 | 4 | 2 | Q1、Q3 各测 100% 和 12.5% |
| Bartlett MFP | 2 | 2 | 1 | Q1、Q3，均与训练密度无关 |
| **合计** | **30** | **23** | **15** | **时延含 Q1 10 项、Q3 13 项** |

ACA、LD 和 MTCL 三种完整实现各自保留原生前端。在同一方法内，Q1 与 Q3 只改变拟合窗池，其留出输入形状和网络结构相同。因此只测 Q3 全量配置的性能，其他权重的保真结果仍逐份报告。CPK-Net 与 CPK-Base 的差值反映 URK、CIPK、GHLD、SC-BRN 四个模块的合计开销，不能据此分摊单个模块的贡献。

### 1.3　切分协议与可比范围

| 训练协议 | 适用方法 | 验证保护间隔 | 100% 拟合窗 | 12.5% 拟合窗 |
| --- | --- | ---: | ---: | ---: |
| Q1，专题 10 对齐 | CPK-Net 与三种完整实现 | 2 s | 630 | 80 |
| Q1，统一协议 | CPK-Base、Freq. Conformer、单域 MTCL、Niu-FNN、GRNN | 1 s | 640 | 81 |
| Q3，两套协议一致 | 所有使用拟合数据的方法 | 9 s | 560 | 71 |

- **样本**　验证集固定 160 窗，正向留出集固定 700 窗，中心从 3,602.5 s 到 4,301.5 s，步长 1 s。协议内逐窗核对身份、中心与标签。跨 Q 按中心和真值对齐，起始段号随窗长变化。Bartlett 不使用训练或验证切分。
- **精度**　部署保真以单份冻结资产的原始预测 CSV 为准。神经网络取 `seed=2026`，GRNN 和 Bartlett 为确定性参照。论文三种子均值仅用于明确标注的历史精度比较。
- **性能**　加速比使用同一功耗档、线程数、后端和计时范围内的“基线耗时 / CPK-Net 耗时”。Q1 须注明两套切分。跨方法的稀疏精度与时延联合图只用 Q3，具体取点见 §4.3。

<a id="fidelity"></a>

## 2　编写、部署和验证测试脚本（Task 11.1）

### 2.1　从本地开发到板端试跑

| 顺序 | 在哪里做 | 具体工作与交付 |
| --- | --- | --- |
| 1　编写脚本 | 本地 | 按[附录 C](#engineering)实现数据准备、流式前端、模型加载与导出、板端测试、结果复算和绘图。板端入口支持单独执行保真、15 W 主测或 10 W 复测 |
| 2　补齐参照 | `haiqin` | 在冻结环境运行 `pack_haiqin_bundle.py`，按[附录 B](#implementation)切出 S5 声压，导出 LD、Niu-FNN 与 Bartlett 的 700 窗 FP32 分类分数或模糊面及网格。用冻结资产核对所得距离与历史 CSV |
| 3　验证与定版 | `haiqin` | 执行单元测试和 §C.4 的 quick、smoke。记录 `wave0_source_sha256` 与 `code_sha256`。把已有文件清单、新参照、输入签名、切分和逐文件摘要合并成 `bundle_manifest.json` |
| 4　部署和试跑 | `haiqin` → Jetson | 按 §1.1 经 Tailscale 补传新增文件和清单，代码快照放入 `jetson:~/cpk_edge_bench/project/`。在板端先用少量窗口检查加载、前端、推理、计时与遥测日志能否完整写出，再做全量保真 |

试跑与正式结果分开存放。模拟档位错误、切档暂停、写入中断和恢复，确认脚本拒绝错误档位、保留已完成记录且不重复计数。

### 2.2　全量保真与资源检查

先复核文件摘要和[设备指纹](#engineering)，写出 `env_manifest.json`。按以下顺序检查，每种配置和后端使用独立子进程。保真测试一律覆盖 700 窗，不使用后文的慢速抽样规则。

| 步骤 | 比对对象 | 验收条件 |
| --- | --- | --- |
| 1　SCM 前端 | Q1、Q3 流式输出与离线 `/X`，先统一轴序 | 最大逐元素绝对差 ≤ 1×10⁻⁵ |
| 2　原生前端 | ACA 的两份特征、LD 和 MTCL 的 SCM 与 `native_q/v1` 参照 | 最大逐元素绝对差 < 1×10⁻⁴，MTCL 选频索引一致 |
| 3　静态资源 | 全部资产的参数、缓冲区、原型或参考库 | 分列静态体积、启动峰值、进程峰值 RSS 和 CUDA 分配峰值 |
| 4　PyTorch FP32 | 全部 30 份资产在 CPU 和 GPU 上的预测 | 按 §2.3 分别验收连续和离散输出，另核对两种原型模型的静态包装 |
| 5　TensorRT | 24 份神经权重的 FP32 引擎、FP16 探针与最终加速引擎 | 按附录 B.3 保存构建命令、层信息、缓存与引擎摘要，逐份核对预测。GRNN 和 Bartlett 只测 PyTorch |

### 2.3　数值验收与失败处理

**FP32 对照**　`haiqin` 新导出的参考分数与 Jetson 的保真、时延和功耗测试统一禁用 TF32 和自动混合精度。PyTorch 2.5 显式设置 `torch.backends.cuda.matmul.allow_tf32=False` 和 `torch.backends.cudnn.allow_tf32=False`，新版按[对应版本的精度接口](https://docs.pytorch.org/docs/stable/notes/cuda.html)设为 IEEE FP32，同一进程不混用新旧接口。TensorRT FP32 必须加 `--noTF32`。记录实际生效值和环境覆盖项。

现有交付记录无法逐运行确认 TF32 开关。历史 CSV 继续作为距离基准，新导出的分数用于检查取最大值前的偏差。若新旧距离不一致，单列差异并追查原因，不覆盖原始预测或放宽阈值。

逐窗距离统一换算为米。下表的 ΔMAE 是被测端与参照端分别对同一组真值计算 MAE 后的差。逐窗偏差直接比较两端的预测距离。**每项正式保真结果均须覆盖 700 窗且无 NaN 或 Inf。**

| 输出与精度 | 参照 | 硬阈值 |
| --- | --- | --- |
| 连续输出，FP32 | `haiqin` 历史预测 | ΔMAE 绝对值 ≤ 0.05 m，最大逐窗偏差 ≤ 0.50 m |
| 离散输出，FP32 | 历史预测及同权重的 FP32 分数 | ΔMAE 绝对值 ≤ 0.05 m，取最大值前的分数或模糊面最大绝对差 ≤ 1×10⁻⁴ |
| TensorRT FP16 或混合精度 | 同权重 Jetson PyTorch GPU FP32 | ΔMAE 绝对值 ≤ 0.50 m |

所有结果均列 MAE、RMSE、逐窗绝对偏差的 P99 与最大值。LD、Niu-FNN 和 Bartlett 通过 `argmax` 选格，另报跳档窗数与最大跳变。三者的距离格距分别约为 57.93 m、19.2 m 和 5 m，近并列时小幅舍入也可能改变选格。

**引擎回退**　先验证 FP32，再运行未指定逐层精度的 `--fp16` 探针。探针出现非有限值或超出阈值时，保留失败记录，按[附录 B](#implementation)将敏感计算固定为 FP32，重新构建并复测全部 700 窗。报告以实际层精度命名，不能凭构建选项认定全图使用 FP16。

**进入主测的条件**　所有必测路径通过保真验收后进入 Task 11.2。探针失败但回退引擎通过时，保留两份记录，使用通过验收的引擎。若 ACA 的半精度导出受阻，仍须交付 CPU、GPU 和 TensorRT FP32 结果，并明确标记缺失项。不得用其他精度填补，也不得把不完整的矩阵记为全项通过。

<a id="benchmark"></a>

## 3　正式测试，先测 15 W，再测 10 W

### 3.1　人工切换功耗，脚本分档运行

| 何时 | 作者手动操作 | 测试程序与调度端的动作 |
| --- | --- | --- |
| 保真通过后 | 收到通知，在 Jetson 上设置 **15 W**，完成后确认 | 核验档位，采集空闲基线，执行 Task 11.2。按 §3.2–3.4 完成时延和功耗测试，保存到 `results/15W/` |
| 15 W 三轮结束后 | 等待该档完成通知，期间保持 15 W | 核对 23 个时延配置、每轮 46 个功耗组合及原始日志。缺项先在 15 W 补测，齐全后停止并通知作者切档 |
| 收到切档通知后 | 手动设置 **10 W**，完成后确认 | 重新核验档位、采集空闲基线，执行 Task 11.3。复用同一套数据、权重、引擎和测量规则，保存到 `results/10W/` |
| 10 W 三轮结束后 | 无需再次切档 | 核对该档覆盖范围，保存两档结果清单，开始取回文件 |

**手动切档**　实机的 `/etc/nvpmodel.conf` 指向六核模板 `nvpmodel_p3767_0001_super.conf`。作者手动切档时使用八核模板 `/etc/nvpmodel/nvpmodel_p3767_0000_super.conf`。可由作者预先修正默认软链，或每次切档同时指定 `-m` 和 `-f`。开机脚本读取默认配置，重启后须重新核对，必要时由作者重设。脚本不修改软链、不自动重启。

**普通用户核验**　板端实测 `nvpmodel -q` 可用，`nvpmodel -q -f <模板>` 会尝试更新 `/var/lib/nvpmodel/conf_file_path` 并报权限错误。评测器只执行前者，同时读取该记录文件、解析实际模板路径并核对下表。查询结果、模板与实际在线核及频率上限必须一致，不能只看模式名称。

| 档位 | 模式 | 在线核 | 各在线核最高频率 | GPU 上限 | EMC |
| --- | --- | --- | ---: | ---: | --- |
| 15 W 主测 | `-m 2` | `0-3` | 1,420,800 kHz | 612 MHz | 模板不另限频 |
| 10 W 复测 | `-m 1` | `0-3` | 1,190,400 kHz | 612 MHz | 2,133 MHz |

检查 `/sys/devices/system/cpu/online`、各在线核 `scaling_max_freq`、GPU 频率上限及模板中的 `TPC_PG_MASK=252`。不符或无法确认时暂停并提示作者复核。两档均保留[动态调频](https://docs.nvidia.com/jetson/archives/r36.4.3/DeveloperGuide/SD/PlatformPowerAndPerformance/JetsonOrinNanoSeriesJetsonOrinNxSeriesAndJetsonAgxOrinSeries.html)，不启用 `jetson_clocks` 锁频或强制满速风扇。每档将 CPU `scaling_governor`、GPU governor、风扇控制服务状态及可读的转速或 PWM 写入 `env_manifest.json`。可选的 `MAXN_SUPER` 和 CPU 8T 仅作附录对照。

**中断与续测**　时延和功耗各自按 `(power_mode, round, backend, config_id)` 保存，后端标识区分线程数、精度和原生或静态路径。单组合先写临时目录，校验数据与日志后在同一文件系统原子改名，最后以原子替换方式写入完成标记。保存随机顺序、冷却记录及数据、代码、引擎和环境指纹。

使用 `--resume` 时重新核验档位、空闲基线与温度，按原顺序仅跳过摘要、指纹和完成标记均有效的组合。中断的组合整项重测，原始记录保留并标记无效。测量已完成但冷却未达标时，恢复后先复核温度再启动下一项。不得跨档、跨版本拼接结果。

### 3.2　时延矩阵与重复规则

每窗只输入一个样本（`B=1`）。按“功耗档位 × 后端”分组，每组独立重复 3 轮。第 r 轮使用 `block_seed = 2026 + r`，保存轮号、种子和实际随机顺序。每个模型与后端组合单独启动子进程，隔离初始化内存和 CUDA 缓存。

| 后端 | 覆盖范围 | 控制项 |
| --- | --- | --- |
| ARM CPU FP32 | 23 项均测 1T 和 4T | 设置 `CUDA_VISIBLE_DEVICES=""`，记录 PyTorch 和数值库线程数 |
| Orin GPU FP32 | 23 项均测原生 PyTorch | 另对 CPK-Net、CPK-Base 的 8 项测支持集常驻设备的版本，分列耗时 |
| TensorRT 10.3 FP32 | 17 项神经配置 | 固定输入形状，强制 `--noTF32`，保存构建选项与引擎摘要 |
| TensorRT 10.3 加速引擎 | 同一批神经配置 | 标明实际精度及 FP32 保护层，只有通过 §2.3 的引擎才测性能 |

**标准计时**　每轮预热 100 窗，再从测试起点按时间顺序回放 700 窗，三轮共 2,100 个计时样本。预热后重置流式状态。Q3 在首窗到齐前按时间顺序填入前 15 个快拍，首窗与后续窗均计最后两个新增快拍的处理时间。另测从空缓冲开始计算全部 17 个快拍的耗时。

**慢速例外**　仅当重型基线的 CPU 1T 在 10 窗探测中平均单窗耗时大于 100 ms，才改为每轮预热 10 窗、沿航迹等距选取 100 窗，共 300 个计时样本。保存抽样索引并标记 `n_win=100`。Q3 仍按时间顺序更新缓冲，只在选定窗执行计时推理。该例外不适用于保真、CPU 4T 或 GPU 测试。

### 3.3　从声压到距离的计时边界

| 阶段 | 包含的工作 | 计时注意事项 |
| --- | --- | --- |
| A　声学前端 | 声压切片、流式状态更新、实际特征计算与输入组装 | ARM CPU 墙钟计时，完整实现各用自己的前端，禁止直接读取预计算特征代替 |
| B　传输与同步 | 输入送至设备、距离标量回传及必要同步 | 纯 CPU 记 0 ms。拆出 GRNN 内置的传输及有限性检查同步 |
| C　推理 | 前向传播、原型或核检索、物理匹配和距离读出 | CPU 用墙钟，GPU 与 TensorRT 用同一 CUDA 流的计时事件。原生前向内部的支持集拷贝归入原生路径，避免重复计时 |

用 `time.perf_counter_ns()` 记录从声压到齐至主机取得距离的整窗墙钟时间，用它判定超时。逐窗核对 A、B、C 耗时之和与整窗时间，保留调度和同步差额。GPU 分段使用 `torch.cuda.Event(enable_timing=True)`，在计时边界同步当前流，不能只计内核提交时间。

各段与整窗均报均值、中位数、P95、P99 和最大值（ms）。实时因子 `RTF = 整窗耗时 / 1,000 ms`。模型加载、引擎构建、Bartlett 查找表预展开、Q3 首窗 17 快拍全量计算单独计时，列出启动峰值内存。

### 3.4　功耗矩阵与采样

每档取全部 13 个 Q3 主测配置和 2 个 Q1 CPK-Net 配置。每轮测 46 个组合，三轮共 138 次。

| 后端 | 每轮组合数 | 选择规则 |
| --- | ---: | --- |
| CPU 4T | 15 | 全部代表配置 |
| GPU FP32 | 15 | 两种原型模型用静态缓冲，其余用原生实现 |
| TensorRT 加速引擎 | 12 | 上述 15 项中的神经模型 |
| CPU 1T | 4 | 仅 CPK-Net，Q1 和 Q3 各两种密度 |

1. **空闲基线**　切档后静置 60 s，确认结温稳定，再采集 30 s。以 200 ms 间隔并行运行 `tegrastats --interval 200`、读取 INA3221 和 GPU 频率。记录 `VDD_IN`、`VDD_CPU_GPU_CV`、`VDD_SOC` 与结温 `tj` 的均值和标准差。
2. **连续满载**　连续执行 A、B、C 共 60 s，用后 45 s 统计稳态均值。以同一时段的总输入功率和平均整窗耗时估算单窗增量能耗。功率用 W，时间用 ms，所得能耗为 mJ/窗。
3. **1 Hz 回放**　连续测 60 s，取后 45 s，INA3221 另以 50 ms 间隔采样。用单调时钟记录实际起止时间和窗数。每窗结束后休眠 `max(0, 1.0 - elapsed_s)` 秒，超时后不追帧。任一窗达到 1 s 即标记 `deadline_overrun=true` 并记录超时次数、实际频率。未维持节拍的记录不能作为达标的 1 Hz 功率。
   **超时快检**　若前一段满载稳态的平均整窗耗时 ≥ 1 s，先按 1 Hz 规则试跑 10 窗。若均值仍 ≥ 1 s，标记 `deadline_overrun=true`，保留满载与试跑记录，跳过该轮 60 s 回放，1 Hz 功率留空。否则按原计划完成回放。
4. **冷却**　每个组合结束后至少空闲 30 s，结温回落至空闲均值以上 3 °C 以内再开始下一项。最长等待 120 s，超限时记录温度轨迹，暂停并复核。

```text
满载单窗增量能耗 (mJ/窗) = (满载 VDD_IN − 同档空闲 VDD_IN) × 满载平均整窗耗时 (ms)
1 Hz 增量功率 (W)         = 1 Hz 平均 VDD_IN − 同档空闲 VDD_IN
```

报告同时列出总输入功率、空闲基线、增量、CPU/GPU 相关电源轨、最高结温和 CPU/GPU 实际最高频率。记录传感器测点和覆盖范围，不把电源轨读数外推为整个平台的耗电量。按通道名核实 INA3221 路径（预检为 `hwmon1`），GPU 频率从 `/sys/class/devfreq/17000000.gpu/cur_freq` 读取。

**功耗测试机时预算**　若每项均完成两段 60 s 采样并只需 30 s 冷却，每档每轮为 46 × 150 s，即 1 小时 55 分钟。三轮每档约 **5 小时 45 分钟**，两档约 **11 小时 30 分钟**。另计启动、切档、空闲基线、延长冷却、保真和时延测试。

<a id="delivery"></a>

## 4　取回结果、分析与交付（Task 11.4）

### 4.1　取回原始结果并独立复算

1. **Jetson 导出。** 在 `~/cpk_edge_bench/results/` 汇集保真预测、模型资源表、配置与环境清单、引擎构建记录，以及 `15W/` 和 `10W/` 下的逐窗耗时、功耗、频率、温度和失败日志。生成逐文件 SHA256 清单。
2. **本地取回。** Mac mini 默认经 Tailscale 从 `jetson:~/cpk_edge_bench/results/` 拉取全部内容到 `output/data/topic11-jetson-edge-summary/raw/`，保留两档目录结构。校验清单并补取缺失文件，保留板端原件。文件传输缺失时重传，板端漏测时按原档位补测。
3. **在 `haiqin` 复算。** 将核验过的原始记录同步到 `haiqin` 的专题 11 独立工作目录。用 `topic11_jetson_edge_summary.py` 从原始记录重算指标，按 §4.2 分析，再用 `topic11_jetson_edge_plots.py` 绘图。将汇总表和图件取回本地，分别放入 `output/data/topic11-jetson-edge-summary/` 和 `doc/report/figures/`。

**独立审计须核对以下四项。**

- **来源与覆盖**　按运行、方法、工况、密度、档位、后端和轮次查重补漏。核对输入签名、设备指纹、精度设置、随机顺序及两阶段代码摘要。分别登记不适用、失败和未测项。
- **数值**　按 §2.3 复算 700 窗误差、离散模型分数偏差与跳档窗数。保真失败的路径不得计入合格性能结果。
- **重复性**　按测量类型和组合编号排除重复或未完成记录，核对样本数、采样时段、冷却和超时。跳过 1 Hz 长测须有满载与短测依据，缺测值不进入 1 Hz 统计。同一组合三轮的平均单窗时延和稳态功率各自要求 `CV < 10%`。超限时复核温度与频率日志，保留原记录。
- **结论**　必测项齐全、数值和重复性通过、收口验证完成后才写入 `status="PASS"`。审计通过表示测量可信。超时、未加速或能耗更高均是应报告的实验结果。

| 交付文件 | 内容 |
| --- | --- |
| `bundle_manifest.json`、`env_manifest.json` | 资产和环境指纹、文件摘要、区组设置 |
| `static_footprint.csv` | 总参数、活跃参数、MACs、权重、缓冲、原型、参考库、引擎与峰值内存 |
| `fidelity_s5_test.csv` | 各资产与后端的误差、偏差和失败状态，附原始逐窗预测、分数及前端比对记录 |
| `latency_summary.csv` | 分段与整窗统计、RTF、窗数、重复性，附各档目录下的 `latency_raw.npz` 和可供标准库读取的逐窗 CSV |
| `power_telemetry.csv` | 采样时段、功率、能耗、温度、频率、超时，附各档目录下的 `tegrastats_*.txt`、INA3221 与频率日志 |
| `summary.json`、`reproducibility_check.json`、`run-ledger.{json,md}` | 审计结果、失败与例外、各阶段运行编号和摘要 |

四张汇总 CSV 同时交付同名 Markdown 表。体积统一使用 KiB、MiB、GiB。

**原始分数**　只在保真阶段保存 `haiqin` 参照与各板端输出，测速和功耗阶段不写大数组。统一使用 [NPY v1.0](https://numpy.org/doc/stable/reference/generated/numpy.lib.format.html)、小端 `<f4`、C 顺序，记录原计算精度、窗序、类别或网格轴、形状和 SHA256。LD、Niu-FNN 的 logits 为 `[700,K]`。Bartlett 模糊面为 `[700,49,401]`，按[窗、深度、距离](../../../scripts/network_training/mfp/processors.py#L412-L418)排列，每份约 52.47 MiB。标准库审计器用 `struct` 读取头长，限制头部大小，校验版本、类型、形状与字节数后分窗读取，拒绝对象数组和 pickle。

### 4.2　分析结果，逐项回答五个问题

先按相同模型、输入、密度和后端配对比较 15 W 与 10 W，列出切换至 10 W 后的时延变化、超时窗数和能耗变化。再在各档内比较模型与后端，结合 A、B、C 三段耗时定位瓶颈。最终列出满足保真和 1 s 更新要求的配置，并说明其中哪些配置的 1 Hz 实测功率最低。

| 编号 | 待验证问题 | 报告依据 |
| --- | --- | --- |
| C-E01 | CPK-Net 的 FP32 静态部署体积能否控制在 1 MiB 内？ | 分列参数、持久化缓冲区和有效原型。另报完整检查点、引擎、查找表、初始化与稳态内存 |
| C-E02 | CPU 和 GPU 各自能否满足 1 s 更新周期？ | 按档位、后端、输入和密度列出端到端时延、实时因子、最慢窗和超时窗数 |
| C-E03 | 在 ARM CPU 上，CPK-Net 相对各基线的平均时延和尾部时延如何？ | 同档同线程数比较均值、P99 和加速比，分开看前端与模型耗时 |
| C-E04 | 缩小原型库会怎样影响时延和能耗？与外部基线相比如何？ | 同一输入下对比两种密度的检索耗时、满载单窗增量能耗及 1 Hz 整板功率 |
| C-E05 | 从 PyTorch 转到 TensorRT 后，精度损失是否可接受？ | 核对 700 窗预测，报告误差分布、离散跳档、失败引擎和实际计算精度 |

**实时性的边界**　测量从一窗声压到齐到距离返回的处理时间。单窗达到或超过 1,000 ms 即超时。只有完整回放中所有实测窗均未超时，才能说该配置在本次回放中满足节拍。均值或 P99 达标不能代替逐窗判定。

Q3 的 9 s 空间协方差矩阵（SCM）窗首次需要积累 9 s 声压，输出对应的窗中心比窗尾早 4.5 s。报告须分列等待采样、首次计算和稳态处理时间。实验属于实测声压回放的硬件在环评估，结论限于该板卡和回放条件，不外推至耐压舱散热、整机续航或海上实时部署。

### 4.3　绘图、撰写报告与收口

在 `haiqin` 冻结环境渲染 300 DPI PNG，放入 `doc/report/figures/`。

1. **Q3 12.5% 精度、时延与体积**（`topic11-edge-pareto-accuracy-latency-footprint.png`）。横轴为同档同后端的对数时延，标出 1,000 ms。纵轴为历史 Q3 稀疏 MAE，气泡面积表示部署体积。神经网络用三种子均值，确定性方法用单次结果。
2. **分段耗时与能耗**（`topic11-cpk-latency-power-breakdown.png`）。比较两档下的 A、B、C 耗时、1 Hz 总功率和满载单窗增量能耗。只为实际采集功耗的组合绘制功率数据。
3. **保真与热稳定性**（`topic11-fidelity-and-thermal-stability.png`）。展示逐窗偏差、FP16 探针诊断、60 s 功率与结温轨迹。

**图 1 的取点规则**　CPK-Net、CPK-Base 和 GRNN 使用 Q3 稀疏配置的实测时延。Bartlett 单列为密度无关。其余方法若用全量同构配置的时延匹配历史稀疏精度，须用不同符号标明代理点，并排除在实测帕累托前沿之外。缺少对应精度或无法确认同构时不画该点。

全部按 `scope=Q3` 取数，每个方法应匹配唯一一行。两种 MTCL 分开读取。

| 来源 | 方法字段 | 筛选与 MAE 列 |
| --- | --- | --- |
| [专题 08](../../../output/data/topic08-supplemental-summary/main_matrix_completed.csv) | `variant=wo_bc_backbone`（CPK-Base）、`complex_FreqConformer_LD` | `batch_size=16`，取 `mae_12p5pct_m` |
| [专题 09](../../../output/data/topic09-field-baselines-summary/main_matrix_completed.csv) | `variant=MTCL_Paper`（单域）、`NiuFNN` | `batch_size=16`，取 `mae_12p5pct_m` |
| 专题 09 | `GRNN_periodic_blocked`、`Bartlett_MFP` | 批量栏为空。GRNN 取 `mae_12p5pct_m`。Bartlett 取 `mae_100pct_m`（306.60 m），稀疏列为空 |
| [专题 10](../../../output/data/topic10-complete-sparse-summary/aggregated_metrics.csv) | `model=CPK-Net`、`ACA_Author`、`LD_Paper`、`MTCL_Paper`（微调） | `stride=8`、`density_label=12.5%`、`n_seeds=3`，取 `mae_mean_m` |

正式报告写入 `doc/report/11-jetson-edge-deployment-report.md`，列出全部运行来源、双阶段验证记录、失败案例与适用边界。同步更新 `doc/README.md`、`doc/report/README.md` 和 `doc/project-progress.md`，归档任务书并检查链接。完成 §C.4 的收口验证后，方可按[附录 D](#paper)整理稿件。

<a id="assets"></a>

## 附录 A　冻结资产与参考误差

### A.1　逐份核对表

每行对应一份资产，全部做保真。测量栏的“时延”和“功耗”表示追加的测试，“仅保真”不计入 23 个时延配置。误差单位为米，表中保留两位小数，验收使用未舍入的逐窗预测。运行编号显示末八位，链接指向本地交付目录中的完整 `run_id`。单域 MTCL 和 Niu-FNN 共用两次多模型运行，须按模型名区分。

| 组 | 方法 | 工况 | 密度 | 测量 | MAE / RMSE (m) | 运行编号 |
| --- | --- | --- | ---: | --- | ---: | --- |
| 1a | CPK-Net | Q1 | 100% | 时延、功耗 | 94.85 / 106.25 | [`aa19e45c`](../../../output/data/20261126T201228Z-base-before-SCM-complex_BridgeProtoNet-aa19e45c/report.json) |
| 2a | CPK-Net | Q1 | 12.5% | 时延、功耗 | 94.74 / 115.09 | [`99cf11bd`](../../../output/data/20261126T202813Z-base-before-SCM-complex_BridgeProtoNet-99cf11bd/report.json) |
| 1b | CPK-Net | Q3 | 100% | 时延、功耗 | 68.76 / 87.63 | [`5d5e29db`](../../../output/data/20261112T061430Z-base-before-SCM-complex_BridgeProtoNet-5d5e29db/report.json) |
| 2b | CPK-Net | Q3 | 12.5% | 时延、功耗 | 76.34 / 102.40 | [`c5f59e46`](../../../output/data/20261112T082411Z-base-before-SCM-complex_BridgeProtoNet-c5f59e46/report.json) |
| 3a | CPK-Base | Q1 | 100% | 时延 | 87.48 / 98.14 | [`ace11c74`](../../../output/data/20261117T193818Z-base-before-SCM-audio_ProtoKernelNet-ace11c74/report.json) |
| 3a | CPK-Base | Q1 | 12.5% | 时延 | 95.39 / 111.90 | [`4275a200`](../../../output/data/20261111T073856Z-base-before-SCM-audio_ProtoKernelNet-4275a200/report.json) |
| 3b | CPK-Base | Q3 | 100% | 时延、功耗 | 70.91 / 92.14 | [`77a73bed`](../../../output/data/20261117T200834Z-base-before-SCM-audio_ProtoKernelNet-77a73bed/report.json) |
| 3b | CPK-Base | Q3 | 12.5% | 时延、功耗 | 86.95 / 125.32 | [`c3d66805`](../../../output/data/20261111T074258Z-base-before-SCM-audio_ProtoKernelNet-c3d66805/report.json) |
| 4a | Freq. Conformer (LD) | Q1 | 100% | 时延 | 91.43 / 100.78 | [`ddccf8e9`](../../../output/data/20261117T203828Z-base-before-SCM-complex_FreqConformer_LD-ddccf8e9/report.json) |
| 4b | Freq. Conformer (LD) | Q3 | 100% | 时延、功耗 | 63.04 / 75.59 | [`08a856a3`](../../../output/data/20261117T211431Z-base-before-SCM-complex_FreqConformer_LD-08a856a3/report.json) |
| 5a | ACA-Net (21-el) | Q1 | 100% | 仅保真 | 64.99 / 82.55 | [`7884ede5`](../../../output/data/20261109T053746Z-base-full-SCM-ACA_Author-7884ede5/report.json) |
| 5a | ACA-Net (21-el) | Q1 | 12.5% | 仅保真 | 181.88 / 220.76 | [`5608b81c`](../../../output/data/20261126T195214Z-base-full-SCM-ACA_Author-5608b81c/report.json) |
| 5b | ACA-Net (21-el) | Q3 | 100% | 时延、功耗 | 72.57 / 97.34 | [`4f220cfd`](../../../output/data/20261109T053858Z-base-full-SCM-ACA_Author-4f220cfd/report.json) |
| 5b | ACA-Net (21-el) | Q3 | 12.5% | 仅保真 | 190.36 / 247.47 | [`f849ba28`](../../../output/data/20261126T190827Z-base-full-SCM-ACA_Author-f849ba28/report.json) |
| 6a | LD-1D-CNN (FT) | Q1 | 100% | 仅保真 | 122.54 / 218.21 | [`e636d28f`](../../../output/data/20261109T053758Z-base-full-SCM-LD_Paper-e636d28f/report.json) |
| 6b | LD-1D-CNN (FT) | Q1 | 12.5% | 仅保真 | 157.64 / 219.00 | [`a11539e0`](../../../output/data/20261126T195048Z-base-full-SCM-LD_Paper-a11539e0/report.json) |
| 6a | LD-1D-CNN (FT) | Q3 | 100% | 时延、功耗 | 134.04 / 196.51 | [`cefaf865`](../../../output/data/20261109T053910Z-base-full-SCM-LD_Paper-cefaf865/report.json) |
| 6b | LD-1D-CNN (FT) | Q3 | 12.5% | 仅保真 | 170.87 / 254.09 | [`c47c462c`](../../../output/data/20261126T190704Z-base-full-SCM-LD_Paper-c47c462c/report.json) |
| 7a | MTCL-Net (FT) | Q1 | 100% | 仅保真 | 128.65 / 154.58 | [`08c01818`](../../../output/data/20261109T053810Z-base-full-SCM-MTCL_Paper-08c01818/report.json) |
| 7a | MTCL-Net (FT) | Q3 | 100% | 时延、功耗 | 131.90 / 157.85 | [`44a7f059`](../../../output/data/20261109T053922Z-base-full-SCM-MTCL_Paper-44a7f059/report.json) |
| 7b | MTCL-Net (1-dom.) | Q1 | 100% | 时延 | 124.74 / 142.94 | [`29223ff3`](../../../output/data/20261120T060600Z-base-before-SCM-NiuFNN+ACA_Paper+LD_Paper+MTCL_Paper-29223ff3/report.json) |
| 7b | MTCL-Net (1-dom.) | Q3 | 100% | 时延、功耗 | 73.32 / 85.98 | [`2d468f71`](../../../output/data/20261120T084523Z-base-before-SCM-NiuFNN+ACA_Paper+LD_Paper+MTCL_Paper-2d468f71/report.json) |
| 8a | Niu-FNN | Q1 | 100% | 时延 | 180.17 / 200.38 | [`29223ff3`](../../../output/data/20261120T060600Z-base-before-SCM-NiuFNN+ACA_Paper+LD_Paper+MTCL_Paper-29223ff3/report.json) |
| 8a | Niu-FNN | Q3 | 100% | 时延、功耗 | 81.75 / 104.94 | [`2d468f71`](../../../output/data/20261120T084523Z-base-before-SCM-NiuFNN+ACA_Paper+LD_Paper+MTCL_Paper-2d468f71/report.json) |
| 8b | GRNN (blocked) | Q1 | 100% | 时延 | 163.09 / 180.69 | [`412a73ab`](../../../output/data/20261108T162920Z-base-before-SCM-GRNN+LFDMFP+NiuFNN+ACA_Paper+LD_Paper+MTCL_Paper-412a73ab/report.json) |
| 8b | GRNN (blocked) | Q1 | 12.5% | 时延 | 163.01 / 180.49 | [`1c9467dd`](../../../output/data/20261110T030527Z-base-before-all-GRNN-1c9467dd/report.json) |
| 8b | GRNN (blocked) | Q3 | 100% | 时延、功耗 | 83.01 / 102.72 | [`fb54d303`](../../../output/data/20261108T170511Z-base-before-SCM-GRNN+LFDMFP+NiuFNN+ACA_Paper+LD_Paper+MTCL_Paper-fb54d303/report.json) |
| 8b | GRNN (blocked) | Q3 | 12.5% | 时延、功耗 | 81.81 / 101.95 | [`418c4502`](../../../output/data/20261110T031051Z-base-before-SCM-GRNN-418c4502/report.json) |
| 8c | Bartlett MFP | Q1 | — | 时延 | 89.58 / 104.03 | [`5451d329`](../../../output/data/20261107T104940Z-base-before-SCM-Bartlett_MFP-5451d329/report.json) |
| 8c | Bartlett MFP | Q3 | — | 时延、功耗 | 306.60 / 339.75 | [`ca50dcd2`](../../../output/data/20261107T105244Z-base-before-SCM-Bartlett_MFP-ca50dcd2/report.json) |

### A.2　文件位置与加载规则

以 `haiqin` 上的 `runs/<run_id>/` 为根目录。常规模型的输出目录为 `project/outputs/networks_results/SCM/<model_name>/`，模型名按[注册表](../../../scripts/network_training/catalog.py)及各运行清单确定。打包时记录具体文件名与摘要。

| 类型 | 权重或参考库 | 参考预测 |
| --- | --- | --- |
| 常规神经模型 | 模型目录下 `train_outputs/*_best_*.pt` | `test_outputs/*_predictions_*.csv` |
| GRNN、Bartlett | 模型目录下 `reference_outputs/*_reference_*.pt` | `test_outputs/*_predictions_*.csv` |
| ACA 完整实现 | `study/target/fit/best.pt` | `reports/heldout-predictions.csv` |
| LD、MTCL 完整实现 | `study/target/best.pt` | `reports/heldout-predictions.csv` |

- [常规检查点](../../../scripts/network_training/neural/checkpoints.py)按每次运行核验版本、`method`、`model_name`、`dataset_name`、归一化标志、完整 `input_signature` 与适用的原生签名。历史数据集名称可能因附加特征不同而变化，逐份匹配清单。加载 `model_state`，按 `target_mean_km` 和 `target_std_km` 恢复物理距离。参考库按各自的类型、方法、输入签名及归一化约定验签。
- 完整实现按 `paper-study` 的 `metadata`、`model_state` 和原生输入约定加载。ACA 取 `aux["prediction_km"]`，LD 取 `range_grid_km[logits.argmax(-1)]`，MTCL 微调版沿用源模型尺度 `model._km(model(x))`。
- 可选对照包括 Q1 原协议 CPK-Net（`470ec6c3`、`ddd2729c`）、稀疏 MTCL 微调版（`5ecd7017`、`9994d84d`）及 LD 适应版（`29223ff3`、`2d468f71`）。不并入主矩阵。LFDMFP v2 依赖同步声压 `/pressure/snapshots` 和双精度路径，仅在讨论中说明。

<a id="implementation"></a>

## 附录 B　前端、资源与导出细节

### B.1　声压切片与五类前端

原始声压位于 `Origindata/events/S5/vla_matfiles/S5_VLA_NO_{1..21}.mat`，每通道 6,750,000 点，采样率 1,500 Hz。距离与阵位文件分别为 `Origindata/events/range/RangeEventS5/SproulToVLA.S5.txt` 和 `Origindata/positions/positions_vla.txt`。

按左闭右开区间提取 **[3598.0, 4306.0) s**，共 708 s。原始切片为 `float64[21,1062000]`，约 170.15 MiB。它包含全部 1 s 前端所需的 [3602.0, 4302.0) s 和 MTCL 所需的 [3601.5, 4302.5) s。保留原始阵元顺序，不另加数据集归一化。

| 前端 | 取窗与处理 | 输出 |
| --- | --- | --- |
| Q1 窄带 SCM | 1 s 单快拍，22 个深浅源固定频点（49–388 Hz） | `[1,2,231,22]` |
| Q3 宽带 SCM | 9 s 窗，17 个 1 s 快拍，相邻快拍相隔 0.5 s，64 个固定 HTK Mel 吸附频点 | `[1,2,231,64]` |
| [ACA 完整实现](../../../scripts/data_processing/aca_author_features.py) | 1 s，不去均值。周期 Hann 长 40、步长 20、FFT 长 1,024，两端各补 512 点，取前 75 帧 | `log_mel[21,75,64]` 和 `gcc_phat[210,75,64]` |
| [LD 完整实现](../../../scripts/data_processing/native_q_study.py#L245-L247) | 1 s 矩形窗，不去均值，实数 FFT 取 9 条浅源线谱，调用 `pressure_to_scm` | `[1,2,231,9]` |
| [MTCL 完整实现](../../../scripts/data_processing/mtcl2026_study.py#L123-L138) | 2 s，不去均值，单位范数 Kaiser 窗（β = 8.6），12 条深源线谱各在中心与相邻 ±0.5 Hz 三个频点按全阵功率选峰 | `[1,2,231,12]`，另存选频索引 |

**Q1 与 Q3 的共享 SCM 前端**　按 [`scm_feature`](../../../scripts/data_processing/feature_math.py#L134-L165) 在每个快拍内逐阵元去均值，乘对称 Hann 窗，取 FFT 前 751 点并选频。逐频沿阵元维做 L2 归一化（下限 `1e-12`），计算外积并按列优先提取含对角线的 231 对上三角元素。HDF5 的实虚轴在末位，模型输入将其移至通道维。

Q3 用 17 槽 `complex128` 环形缓冲和 750 点原始尾缓存。每秒复用 15 个快拍，只更新两个新增快拍的外积。按时间顺序对 17 槽重新求均值，再转 `float32`。同环境单测要求与离线结果相差不超过 1 ULP，跨平台正式阈值见 §2.2。冷启动另测 17 快拍全量计算。

**ACA**　用 Slaney 面积归一化 Mel 滤波器，按阵元做 80 dB 截幅。GCC-PHAT 按行优先取 210 对 `i < j`，互谱方向为 `conj(X_i) × X_j`，取滞后 −32 至 31。比对 `/aca_author/log_mel` 与 `/aca_author/gcc_phat`。

**MTCL**　首窗起点为 3,601.5 s。[原生切片实现](../../../scripts/data_processing/native_q_study.py#L205-L253)按采样点先切出 3,000 点，再调用 `extract_pressure(wave, [0], ...)`。直接向提取器传半整数秒会被 `int(start)` 截断，导致整窗提前 0.5 s。核对 `/frequency/selected_fft_bin_zero_based` 和实际频率。

### B.2　模型身份与资源估算

下表为准备阶段的核对值。板端按实际加载和前向路径复核，不能把参数量直接换算为进程内存。参数量成对出现时依次对应 Q1、Q3。

| 方法 | 实现 | 总参数 | 活跃参数或需核对的差异 |
| --- | --- | ---: | --- |
| CPK-Net | [`complex_BridgeProtoNet`](../../../scripts/network_training/neural/models/complex_bridge_proto_net.py) | 168,084 | 另计原型、归一化统计量与标量缓冲 |
| CPK-Base | [`audio_ProtoKernelNet`](../../../scripts/network_training/neural/models/audio_proto_kernel_net.py) | 120,834 | [Bridge A](../../../doc/theory/traceability.md#L12)，`proto_bc_backbone=False` |
| Freq. Conformer (LD) | [`complex_FreqConformer_LD`](../../../scripts/network_training/neural/models/complex_freq_conformer_ld.py) | 174,627 | 166,307，推理不调用投影头 |
| ACA-Net (21-el) | [`ACA_Author`](../../../scripts/network_training/neural/paper_models/aca_author.py) | 40,502,545 | 40,436,881，双输入 |
| LD-1D-CNN (FT) | [`LD_Paper`](../../../scripts/network_training/neural/paper_models/ld.py) | 30,017,573 | 采用仿真预训练后微调的类别轴 |
| MTCL-Net (FT) | [`MTCL_Paper`](../../../scripts/network_training/neural/paper_models/mtcl.py) | 12,288,771 | 11,591,169，微调头仅 348,801 |
| MTCL-Net (1-dom.) | 同一 `MTCL_Paper` 的单域适应版 | 12,351,491 / 12,614,915 | 11,653,889 / 11,917,313，使用共享 SCM，排除旧变体 `mtcl_Net` |
| Niu-FNN | [`NiuFNN`](../../../scripts/network_training/neural/models/niu_fnn.py) | 10,474,560 / 30,344,256 | 读取训练标签确定的类别中心 |

**原型模型**　按 `model_state["_extra_state"]["support_state"]` 读取。CPK-Net 有 12 个状态字段，CPK-Base 有 8 个。按 `valid` 筛选后，CPK-Net 保留 64 维嵌入、48 维条纹嵌入、径向量与归一化标签，每行 456 B。CPK-Base 每行 260 B。单列训练累积器、完整检查点和实际推理张量，避免将 `pending_*` 或优化器占用计入部署体积。

| 工况 | CPK-Net 有效行数 | 活跃原型 (KiB) | 含权重与缓冲的估算 (MiB) | CPK-Base 活跃原型 (KiB) |
| --- | ---: | ---: | ---: | ---: |
| Q1 100% | 630 | 280.6 | 0.924 | 162.5 |
| Q1 12.5% | 80 | 35.6 | 0.684 | 20.6 |
| Q3 100% | 560 | 249.4 | 0.893 | 142.2 |
| Q3 12.5% | 71 | 31.6 | 0.680 | 18.0 |

CPK-Net 的 FP32 权重约 0.641 MiB，持久化缓冲约 8.7 KiB（11 个顶层标量合计 43 B，48 个归一化模块合计 8,832 B）。CPK-Base 的权重约 0.461 MiB，缓冲约 8.6 KiB。实际有效行数及字节数由检查点复核。

**非参数方法**　两者均在 PyTorch CPU 和 GPU 上测量，无训练参数，参考库和展开表必须计入相应的资源栏目。

- [GRNN](../../../scripts/network_training/grnn/model.py) 使用 `periodic_blocked` 切分及 `standardize_input=False`。全量和稀疏参考库估算分别为 Q1 的 24.89 和 3.22 MiB、Q3 的 63.39 和 8.23 MiB。拆分 `predict()` 中的传输、有限性检查和核计算，核对拆分前后预测。
- [Bartlett](../../../scripts/network_training/mfp/processors.py#L390-L418) 保留 Q1 的 22 频与 Q3 的全部 64 频。两者的 `unit_replica` 约 69.26 和 201.48 MiB，展开实虚权重约 0.74 和 2.16 GiB。Q3 展开形状为两份 `[231×64,19649]` 的 FP32 张量。计入同时存活的中间张量，初始化估算约 4.53 GiB。另报实测峰值。

**资源统计**　MACs 用 `FlopCounterMode` 统计并以 `thop` 交叉核对，说明 FLOPs 到 MACs 的换算与未覆盖算子。分列磁盘体积、进程峰值 RSS、CUDA 分配峰值和系统内存状况。Jetson 使用统一内存，RSS 与 CUDA 统计可能重叠，不能相加。记录换页或内存不足事件。

### B.3　只读导出与半精度风险

包装器只处理推理路径。先用 FP32 验证包装前后等价，再导出静态 ONNX。以 opset 17 为起点，若 GroupNorm 等算子要求调整，先验证 TensorRT 10.3 兼容性再固定版本。

| 对象 | 导出处理与核验重点 |
| --- | --- |
| CPK-Net、CPK-Base | 原生前向逐次筛选并传输 CPU 支持集。静态包装用 `register_buffer` 固化有效行，供 GPU 和 ONNX 共用。两种路径分别报告 |
| CPK-Net、Freq. Conformer | 关闭 MHA 快速路径，核对复制填充、GroupNorm 分解和注意力。实虚双通道卷积后的静态归一化是否融合以引擎为准 |
| LD、Niu-FNN | 导出前核验类别轴与配置状态。保护分类头，保存取最大值前的 logits，核对选格与距离读出 |
| 两种 MTCL | 将 [`full_scm_channels`](../../../scripts/network_training/neural/paper_models/common.py#L26-L48) 的动态赋值改写为静态 Gather 和符号掩码。厄米重构最大绝对差 ≤ 1×10⁻⁶，排除未调用的 `head_p` 和 `head_sps` |
| ACA | 使用双输入。将[相对注意力](../../../scripts/network_training/neural/paper_models/conformer_032.py)的三处 `einsum` 等价改写为矩阵乘，固定 15 × 15 索引。[`_joint_gain`](../../../scripts/network_training/neural/paper_models/aca_author.py#L73-L79) 使用平方均值，检查平方、归约与倒数，混合精度时保留 FP32 |

**CPK-Net 的两处优先检查项**

1. [GHLD 权重熵](../../../scripts/network_training/neural/models/complex_bridge_proto_net.py#L1038-L1071)使用 `weights * log(weights + 1e-8)`。若权重和稳定项在低精度下同时归零，可能产生非有限值。稀疏配置即使 `rho_sup=0`，原生路径仍会计算该分支。剪枝收益只作可选对照。
2. [ComplexModReLU](../../../scripts/network_training/neural/models/heads.py#L108-L119) 的幅值与分母均含 `1e-8`。若稳定项下溢且幅值接近零，可能出现除零。输入补零本身不足以判定激活处必然为零。

同时检查相干性指标、幅值标准差、条纹功率、`F.normalize`、平方根压缩和 CIPK 方差校准中的小量与幂运算。CPK-Base 和 Freq. Conformer 同样检查共享算子。是否发生溢出或 NaN 以实际引擎输出为准。

**引擎构建与复核**　板端 `trtexec 10.3` 已确认支持下列[构建与检查选项](https://docs.nvidia.com/deeplearning/tensorrt/latest/performance/benchmarking.html)。24 份神经权重逐份构建、逐份验证，性能去重不缩减保真范围。

- **精度**　FP32 基准用 `--noTF32`，FP16 探针与混合精度引擎也禁用 TF32，避免同时改变两项精度设置。用 `--layerPrecisions` 和 `--precisionConstraints=obey` 强制保护敏感层。[精度约束](https://docs.nvidia.com/deeplearning/tensorrt/10.x.x/inference-library/precision-control.html)中的 `prefer` 只表示偏好。
- **层信息**　使用 `--profilingVerbosity=detailed --exportLayerInfo=<path>.json`。按资产和精度分别保留 JSON、构建日志、命令与引擎摘要。标准库解析可见的层和张量格式。若融合后无法确认内部累加精度，标记未知，不能只凭输入输出类型推定。
- **计时缓存**　通过 `--timingCacheFile=<file>` 复用算法选择的计时结果。仅在同一设备、软件栈、构建时钟条件、拓扑、输入形状和精度选项匹配时共享。记录缓存命中情况和实际编译时间，条件变化时分开建缓存。不同权重不能共用已序列化的推理引擎。

运行时用 TensorRT Python API 的 `set_tensor_address` 和 `execute_async_v3` 绑定 PyTorch CUDA 张量与当前流。设备指针绑定不免除主机与设备间的传输计时。

<a id="engineering"></a>

## 附录 C　环境、代码范围与历史基准

### C.1　执行位置

本地负责编写脚本、调度、取回结果和整理报告。`haiqin` 负责冻结环境中的数据切片、参考推理、数值验证、回归测试与绘图。现行 [AGENTS.md](../../../AGENTS.md) 将数值校验和推理限定在 `haiqin`。启动 Task 11.1 的板端试跑前，需明确允许 Jetson 仅承担本专题的回放、推理、保真比对与硬件测量。板端不训练模型，不覆盖远端检出目录、原始输入或历史产物。

下表来自计划制定时的预检记录。执行时重新采集，若有差异，在测试前说明影响。

| 项目 | 预检记录 |
| --- | --- |
| Jetson | `nvidia@100.113.7.87`（Tailscale），Orin NX 16GB Super，8 核 Cortex-A78AE，GPU CC 8.7，统一内存约 15.3 GiB，NVMe 可用约 189 GB |
| 系统 | JetPack 6.2，L4T R36.4.3，Linux 5.15.148-tegra，CUDA 12.6，cuDNN 9.3.0 |
| 推理工具 | TensorRT 10.3.0，`/usr/src/tensorrt/bin/trtexec`，ONNX 1.18.0，ONNX Runtime 1.20.0 |
| 板端 Python | Python 3.10.12，PyTorch `2.5.0a0+872d972e41.nv24.08`，torchvision 0.20.0，NumPy 1.23.5，SciPy 1.8.0，h5py 3.14.0，thop 2.0.14 |
| `haiqin` 参照 | RTX A5000，冻结 `uv` 环境，PyTorch 2.11、NumPy 2.4.3、SciPy 1.18.1 |

板端沿用现有 NumPy、SciPy、PyTorch 和 TensorRT，不引入 `librosa`、`pycuda` 或 `cuda-python`。检查导入链，避免调用板端不支持的 `hashlib.file_digest`、`tomllib` 和 `np.trapezoid`。跨版本兼容性以逐份实际加载和保真结果判定。

### C.2　拟新增文件与只读范围

新增代码只放在 `scripts/remote_workflow/`。现有调度入口 `packs.py`、`run.py`、`remote.py` 和下层业务模块均不导入板端评测包，保持[分层测试](../../../scripts/remote_workflow/tests/test_layer_isolation.py)和本地调度器的标准库约束。

| 相对路径 | 职责 |
| --- | --- |
| `edge_benchmark/pack_haiqin_bundle.py` | 检查来源、切片、导出参照与文件摘要 |
| `edge_benchmark/streaming_frontends.py` | 五种前端、冷启动、流式更新与 HDF5 比对 |
| `edge_benchmark/export_wrappers.py` | 只读包装、等价性检查、ONNX 导出和 TensorRT 构建 |
| `edge_benchmark/jetson_runner.py` | 只读核验档位，分开执行保真、15 W 和 10 W 测试，隔离进程，按组合原子落盘并支持 `--resume` |
| `topic11_jetson_edge_summary.py` | 仅用标准库复算指标、检查覆盖并生成台账 |
| `topic11_jetson_edge_plots.py` | 在绘图时才导入 matplotlib，生成三幅图 |
| `tests/test_topic11_edge_benchmark.py` | 覆盖 Q3 滚动更新、半秒切片、包装等价、版本兼容、目录保护、断点恢复、超时判定、NPY 校验及汇总绘图接口。测试不依赖 Jetson 或 TensorRT |

以提交 `2005494` 为历史基准，核对以下文件逐字节不变。

- [`CORE_GENERATION_SOURCE_PATHS`](../../../scripts/data_processing/generation_config.py#L16-L25) 列出的 8 个文件，以及既有数据生成、神经模型、训练、预测、检查点、迁移、GRNN 与 MFP 代码。
- `pyproject.toml`、`uv.lock`、`.python-version`。保持 `scripts/data_processing/matlab_reference/` 只读，不运行 MATLAB。

以下 10 个历史汇总目录纳入 `PROTECTED_OUTPUT_DIRS`，根目录为 `output/data/`。只读引用，所有新结果写入专题 11 独立目录。

```text
topic02-review-20261109
topic02-full-methods-20261109
topic03-ablation-20261110
topic04-audio-20261110
topic05-waveguide-proto-summary
topic06-bridge-sota-summary
topic07-full-matrix-summary
topic08-supplemental-summary
topic09-field-baselines-summary
topic10-complete-sparse-summary
```

### C.3　历史验证记录

专题 10 收口时，[Quick](../../../output/data/20261127T055252Z-base-full-all-all-face337b/report.json) 与 [Smoke](../../../output/data/20261127T055612Z-base-full-all-all-0f820a4f/report.json) 均通过，Smoke 命中数据缓存。下列摘要只供追溯，专题 11 重新执行 §C.4。

```text
source_sha256  = d35c90a83ed84486da703ce15ba43a28a38925760ebb476975ee7b9ba21537eb
uv_lock_sha256 = fffb003561f1d581476a8f5cf7774a1c5e35e5377b3c7fd38d083c117c3fe45f
```

### C.4　准备与收口共用的验证命令

两次均从本地项目根目录发起，在 `haiqin` 冻结环境执行。

```bash
./scripts/run.sh base_pack validate --suite quick
./scripts/run.sh base_pack validate --suite smoke
```

要求两项均为 `PASS`，Smoke 的 `data_generation` 为 `SKIP`，交付核验通过。缓存命中仅表示复用了数据。[Smoke 自身的训练、预测和续训检查](../../../scripts/remote_workflow/worker.py#L998-L1024)独立于专题 11 的冻结资产评测。

- [完整快照摘要](../../../scripts/remote_workflow/source_snapshot.py#L9-L10)覆盖 `scripts/`、`simulation/`、`doc/` 和根目录白名单文件。每阶段的 quick 与 smoke 应使用同一快照，分别记为 `wave0_source_sha256` 和 `closing_source_sha256`。文档和图件更新后，两阶段的摘要允许不同。
- 从每次快照清单按 [`study_code_sha256`](../../../scripts/remote_workflow/paper_study.py#L269-L275) 计算 `code_sha256`，覆盖 `scripts/**/*.py`、`uv.lock`、`pyproject.toml` 与 `.python-version`。两阶段必须一致。收口摘要写入快照范围外的运行台账，避免回写正文使快照再次变化。

<a id="paper"></a>

## 附录 D　论文采用条件与拟修改位置

下游 *Ocean Engineering* 稿件位于 `/Volumes/exDateDisk/projects/papers/paper2026-CPK`，参照版本为 `feat/oe-template` 的 `1f9339f`。在本仓报告定稿且 `summary.json` 的 `status` 为 `PASS` 前，论文仓库只读。以下编号为拟定位置，实际修改时复核交叉引用。

| 文件（相对 `texfile/`） | 拟写入内容 |
| --- | --- |
| `sections/04_results.tex` | 在 `sec:ablation` 后增设 §4.2.4 *Embedded edge-node deployment and real-time efficiency*，约 0.8–1 页 |
| `sections/01_introduction.tex` | 在末段介绍部署实验在全文中的位置 |
| `sections/05_discussion_conclusion.tex` | 在 `sec:disc_limits` 说明回放、散热、采样滞后与精度限制，结论只概括已验证的工况 |
| `sections/06_appendix.tex` | 在 `tab:hyperparams` 的 Numerical stabilizers 行补录 GHLD、ComplexModReLU、归一化中的稳定项 |
| `main.tex` | 摘要不超过 200 词，不用第一人称或 `novel`，不点名单个外部基线。调整第 2 条或新增第 5 条 Highlights，每条含空格不超过 85 字符 |

**T-E01 · 拟新增 Table 4**　接在 `tab:main_matrix` 后，以 15 W、Q3 为主。列出方法与密度、活跃参数与部署体积、MACs、前端时延、CPU 4T 和 GPU FP32 的均值与 P99、TensorRT 加速时延、峰值 RAM、单窗增量能耗及单份资产的 S5 MAE。表注说明后端、有效测点、10 W 和 CPU 1T 对照、Q1 结果、查找表展开成本，以及 CPK-Net 的混合精度偏差与保护层。未测和不适用须区分。

**F-E01 · 可选 Figure 12**　接在 `fig:loo` 后。图 a 沿用 §4.3 的 Q3 稀疏图取点规则。图 b 展示 CPK-Net 两档功耗下的分段时延和 1 Hz 功率，只画有对应遥测的组合。
