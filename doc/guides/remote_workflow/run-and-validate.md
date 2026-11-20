# 在 haiqin 上运行模型与验证流水线

## 常用命令

所有命令均在**本地项目根目录**下执行。`scripts/run.sh` 调用仅依赖 Python 标准库的 `scripts/remote_workflow/run.py`（配合 `pack_cli.py` 与 `packs.py`），自动打包本地源码快照，在 `haiqin` 的[冻结 CUDA 环境](remote-environment.md)中按 `neural`、`grnn`、`mfp` 三族分派执行；后台任务不受本地终端断开影响，并在完成后自动校验、回传结果产物。

| 任务 | 命令 |
|---|---|
| 运行 `base_pack` 全部 26 个模型槽位（`train_before`） | `./scripts/run.sh base_pack --preset train_before` |
| 按指定特征方法与网络架构子集运行 | `./scripts/run.sh base_pack --preset train_before --method SCM --network complex_FreqResNet_LD mtcl_Net complex_FreqResNet_LD_MTCL complex_FreqConformer_LD` |
| 使用独立协议配置运行指定架构 | `./scripts/run.sh base_pack --config scripts/remote_workflow/presets/complex_freq_resnet/before_pblock_gap60.toml --method SCM --network complex_FreqResNet_LD` |
| 运行专题 06 `complex_BridgeProtoNet` 冻结预设（如 `q1` 同时产出 `Q1` 与 `Q5`） | `./scripts/run.sh base_pack --config scripts/remote_workflow/presets/small_sample_generalization/topic06_bridge_sota/main_bs64/q1_f100_s2026.toml` |
| 运行专题 07 `complex_BridgeProtoNet` 全交叉冻结预设（如 9 s 窄带 RBD） | `./scripts/run.sh base_pack --config scripts/remote_workflow/presets/small_sample_generalization/topic07_full_matrix/f22_s9_before_rbd/f22_s9_before_rbd_f100_s2026.toml` |
| 运行专题 08 JASA 投稿补充冻结预设（如 `bs=16` 高密度基线单路拆分） | `./scripts/run.sh base_pack --config scripts/remote_workflow/presets/small_sample_generalization/topic08_jasa_supplement/task82_bs16_dense_baselines/core/complex_freq_conformer_ld/q1_f100_s2026.toml --method SCM` |
| 运行专题 09 领域代表性基线全密度 `bs=16` 对齐冻结预设（如 `Q4 @ 12.5%` 4 网或 `Q5 RBD NiuFNN`） | `./scripts/run.sh base_pack --config scripts/remote_workflow/presets/academic_baselines/topic09_field_baselines/task91_scm_bs16/q4/q4_f012_s2026.toml` |
| 查询运行状态 / 拉取运行结果 | `./scripts/run.sh base_pack status --run 'RUN_ID'` / `./scripts/run.sh base_pack fetch --run 'RUN_ID'` |
| 仅查看命令行语法而不启动任务 | `./scripts/run.sh base_pack --help` |

执行 `status` 或 `fetch` 时仅需传入 `base_pack` 与 `RUN_ID`（仅当覆盖了 `remote.host` 或 `remote.workspace` 时才需附带 `--config PATH`）。手动执行 `fetch` 会单次拉取当前已生成的导出产物，不会阻塞等待。

## 实验参数

```text
./scripts/run.sh base_pack [--preset PRESET | --config PATH] [--method METHOD ...] [--network NETWORK ...] [--no-cache]
```

| 参数 | 默认值 | 可选值与用途 |
|---|---|---|
| `PACK` | 必填 | `base_pack`（当前唯一启用的实验包；历史包见[归档目录](../../../archive/README.md)） |
| `--preset` | `full` | `full`、`train_before` 或 `train_after`（对应 `scripts/remote_workflow/presets/<preset>.toml`，与 `--config` 互斥） |
| `--config PATH` | 预设 TOML | 完整的自定义或专题实验 TOML 路径（如 `scripts/remote_workflow/presets/{scm_multisnapshot,complex_freq_resnet,academic_baselines}/...`、`scripts/remote_workflow/presets/small_sample_generalization/protocols/` 下覆盖 `Q1/Q5`、`Q2`、`Q3`、`Q4` 与 `sub50`、`sub25`、`sub12p5` × 3 种子 `{2026, 2027, 2028}` 的 36 个协议 TOML［4个SCM协议×3密度×3种子，Q5复用Q1的RBD配置］、`scripts/remote_workflow/presets/small_sample_generalization/topic04_audio_fewshot/` 下覆盖主矩阵、四组件正交消融与 `batch_size=16` 敏感性的 168 份音频小样本 TOML、`scripts/remote_workflow/presets/small_sample_generalization/topic05_waveguide_proto/` 下覆盖 `bridge_a/`、`main_matrix/`、`ablation_loo/` 与 `batch_factorial/` 的 228 份波导条纹-原型核融合冻结 TOML［驱动 285 组运行］，`scripts/remote_workflow/presets/small_sample_generalization/topic06_bridge_sota/` 下覆盖 `main_bs64/`、`main_bs16/`、`ablation_loo/` 与 `renorm_factorial/` 7 个叶目录的 216 份桥接原型 SOTA 冻结 TOML［驱动 270 组运行］，以及 `scripts/remote_workflow/presets/small_sample_generalization/topic07_full_matrix/` 下 9 个叶目录的 108 份四维全交叉冻结 TOML［驱动 132 组运行］、`scripts/remote_workflow/presets/small_sample_generalization/topic08_jasa_supplement/` 下 10 个叶目录的 216 份 JASA 补充实验冻结 TOML［驱动 270 个补充槽位，`100% SKIP` 缓存命中］与 `scripts/remote_workflow/presets/academic_baselines/topic09_field_baselines/` 下 60 份领域代表性神经基线全密度 `bs=16` 对齐冻结 TOML［驱动 60 组运行 / 204 槽位］，与 `--preset` 互斥；存在未知或缺失字段时直接报错）；详见[默认配置说明](workflow-config.md) |
| `--method` | `experiment.methods` | 从 `RBD`、`SCM` 中选择 `1..N` 个不重复项（仅按需生成并校验所选特征方法的数据集） |
| `--network` | `experiment.networks` | 从 24 种注册架构中选择 `1..N` 个不重复项：默认 10 个神经网络架构（`complex_CNN`、`complex_FreqResNet`、`ResNet18`、`ResNet50`、`niu_Classifier`、`complex_FreqResNet_LD`、`aca_ResConformer`、`mtcl_Net`、`complex_FreqResNet_LD_MTCL`、`complex_FreqConformer_LD`）、`GRNN` 以及 2 个简正波匹配场评估器（`Bartlett_MFP`、`LFDMFP`），外加显式启用的论文核心模块（`NiuFNN` 双路，`ACA_Paper` / `ACA_Author` / `LD_Paper` / `MTCL_Paper` 仅 `SCM`）、专题 04 音频小样本模块 `TOPIC04_NEURAL_MODELS`（`audio_FilterMixNet`、`audio_BCSubSpecNet`、`audio_SpecMAENet`、`audio_ProtoKernelNet` 双路）、专题 05 波导条纹-原型核融合模块 `TOPIC05_NEURAL_MODELS`（`complex_ConformerProtoNet` 双路）与专题 06 桥接原型 SOTA 模块 `TOPIC06_NEURAL_MODELS`（`complex_BridgeProtoNet` 双路）；默认预设仍为 13 架构 / 26 槽，全部注册 24 架构 / 44 槽（其中可训练神经模型 38 槽：`RBD` 17、`SCM` 21） |
| `--no-cache` | 关闭 | 强制重新生成 HDF5 特征数据集，不复用已校验的远程缓存 |

若需快速执行流水线冒烟测试，可复制 `presets/full.toml`，将 `dataset.segment_end_s = 59.0` 且 `training.epochs = 1`，再通过 `--config` 传给 `validate`（注意 `range_overlap` 要求时间段跨越最近通过点 CPA，因此 `0–59 s` 不能用于 `range_overlap`）。

## 任务 ID、状态码与结果回传

启动实验或验证任务时会打印 `Run:` 及描述性运行 ID（包标识为 `base`；多选子集使用 `+` 拼接规范名称，全选则标记为 `all`）：

```text
UTC_timestamp-pack-split-method-network-8hex
20261013T120000Z-base-before-SCM-complex_CNN+ResNet18-a1b2c3d4
20261013T120000Z-base-after-all-GRNN-a1b2c3d4
```

架构清理前记录的历史运行（含 ELM 与 `real_CNN` 的 13/15 模型方案或其他实验包标签）仅作历史留档：普通RBD/SCM运行的 `status`、`fetch` 与可视化流程严格对照 `base_pack` 现行注册目录（默认 13 架构 / 26 槽，含显式启用项共 24 架构 / 44 槽）及 `report.json` 中记录的 `selected` 子集进行校验，并拒绝未注册的旧模型。独立 `paper-study` 另校验已登记的study身份；`MAG/Niu2019`不扩展普通模型目录。

| 状态 | 退出码 | 含义 |
|---|---:|---|
| `STARTING` / `WAITING_FOR_RESOURCE` / `RUNNING` / `EXPORTING` | `2` | 正在运行，或在远程 GPU 锁队列中等待 |
| `PASS` | `0` | 流水线全部阶段成功完成 |
| `FAIL` | `1` | 运行失败；可执行 `fetch` 拉取并检查 `report.json` 与 `logs/` |

## 维护命令

| 命令 | 适用范围与选项 |
|---|---|
| `check` | 预检 SSH 连通性、远程目录、`Origindata` 与 `uv` 环境（可选传 `--config`；不执行 CUDA 训练） |
| `validate` | 支持 `--suite smoke`（默认）、`quick` 或 `experiment`；可配合 `--preset`/`--config` 与 `--no-cache`（`smoke` 保持配置文件设定的时间段与训练轮数；`quick` 经 `validation/quick.py` 核验层隔离与各包单测、全目录 24 架构 / 44 个模型槽位映射，以及 `RBD: 17`、`SCM: 21` 共 38 个可训练神经槽位的 CUDA 前反向、`compute_loss` / `on_epoch_end` / `state_dict`［含 `extra_state`］往返一致性与无 `_last*` 缓存契约） |
| `status` / `fetch` | 需指定 `--run RUN_ID`；通过 `rsync` 校验和及清单文件 SHA256 严格验证回传文件 |
| `local-grnn` | 仅限 `base_pack`（`scripts/remote_workflow/local_grnn.py`）：在本地 CPU 前台运行 `range_overlap` GRNN（支持 `--method RBD\|SCM`、通过 `--python PATH` 指定装有 `numpy`/`scipy`/`h5py`/`torch`/`matplotlib` 的本地 Python 3.11+ 解释器以绕过 `pyproject.toml` 对 Linux x86-64 `uv` 环境的锁定、指定 `--preset train_before\|train_after` 或 `--config PATH`，以及可选的 `--data PATH`、`--output-root PATH`、`--no-plot`）；详见[独立 GRNN 指南](../network_training/grnn-cli.md) |

## 结果目录与离线汇总对比

- `output/data/<run_id>/`：包含 `report.json`、`request.json`、`manifest.json`、`logs/`、预测 CSV / 训练历史 JSON 以及 `delivery-verification.json`（已归档专题实验位于 `archive/output/` 下）。
- `output/figure/<run_id>/`：渲染生成的 PDF 图表（详见[结果可视化](result-visualization.md)）。原始 HDF5 数据集、神经网络检查点、GRNN 参考库与 MFP 拷贝场参考文件均保留在 `haiqin` 上。
- 无需 SSH 即可在本地离线合并多次普通 `base_pack` 运行的指标汇总：`python3 -B -m scripts.remote_workflow.compare_results [--input-dir output/data] [--output-dir output/data/comparison]`。该工具强制校验现行注册目录（默认 13 架构 / 26 槽，含显式启用项共 24 架构 / 44 槽），传入目录仍需排除清理前的 13/15 模型旧运行 `8574007c` 与 `a7b8f27d`。合法 `paper-study` 报告可与普通报告共存：工具核验其身份后将 run_id、分流原因和报告 SHA 记入 `comparison.json` / `provenance.json` 的 `excluded_runs`，CLI 打印数量；其指标由各自专用汇总器处理，不混入普通结果。
- 专题 04 小样本音频启发模块的交付汇总、窗口预算与消融开关审计由纯标准库专用脚本执行：`python3 -B scripts/remote_workflow/topic04_audio_summary.py --ledger output/data/topic04-audio-20261110/ledger.json --output-dir output/data/topic04-audio-20261110/summary`（详见[`topic04_audio_fewshot` 预设说明](../../../scripts/remote_workflow/presets/small_sample_generalization/topic04_audio_fewshot/README.md)与[专题04报告](../../report/04-audio-small-sample-methods-report.md)）。
- 专题 05 波导条纹-原型核融合模块及跨专题同索引全矩阵（核验 **1,244 槽位**：专题 03 `509` + 专题 04 `450` + 专题 05 `285`，同时兼容独立专题账本）的交付完整性、单一源码摘要门禁、多源消融开关一致性与近/中/远距离正交偏置分解审计由纯标准库汇总审计器执行：`python3 -B scripts/remote_workflow/topic05_waveguide_proto_summary.py --ledger output/data/<topic05_dir>/ledger.json --output-dir output/data/<topic05_dir>/summary [--topic05-source-sha256 <HEX64>] [--require-topic05-single-source-sha256]`（详见[`topic05_waveguide_proto` 预设说明](../../../scripts/remote_workflow/presets/small_sample_generalization/topic05_waveguide_proto/README.md)与[专题05报告](../../report/05-waveguide-prototype-fusion-report.md)）。
- 专题 06 以 `Bridge A` 为基座的全密度与全象限 SOTA 模块（`complex_BridgeProtoNet`：7 个叶目录 216 份冻结 TOML / 270 个运行槽位，支持 `./scripts/run.sh base_pack --config scripts/remote_workflow/presets/small_sample_generalization/topic06_bridge_sota/{main_bs64,main_bs16,ablation_loo/wo_*,renorm_factorial}/*.toml` 派发且 100% 命中既有 HDF5 缓存）及 **1,514 槽位**跨专题同索引全矩阵（专题 03 `509` + 专题 04 `450` + 专题 05 `285` + 专题 06 `270`）的离线门禁与汇总审计命令为：`python3 -B scripts/remote_workflow/topic06_bridge_sota_summary.py --ledger output/data/topic06-bridge-sota-summary/ledger.json --output-dir output/data/topic06-bridge-sota-summary [--topic06-source-sha256 <HEX64>] [--require-topic06-single-source-sha256]`（详见[`topic06_bridge_sota` 预设说明](../../../scripts/remote_workflow/presets/small_sample_generalization/topic06_bridge_sota/README.md)与[专题06报告](../../report/06-bridge-proto-sota-report.md)）。
- 专题 07 第一组 `4×2×4×2` 全矩阵补测（[`topic07_full_matrix`](../../../scripts/remote_workflow/presets/small_sample_generalization/topic07_full_matrix/README.md)：9 个叶目录 108 份冻结 TOML / 132 个全矩阵补测槽位，联合专题 06 `PartA2` 60 槽位构成 **192 平衡槽位**）的交付、单一源码摘要、缓存生成/复用及平衡五因子 ANOVA 审计命令为：`python3 -B scripts/remote_workflow/topic07_full_matrix_summary.py --ledger output/data/topic07-full-matrix-summary/ledger.json --output-dir output/data/topic07-full-matrix-summary --strict-source-sha --strict-cache-audit`，配套 4 幅 300 DPI 诊断图由 [`topic07_full_matrix_plots.py`](../../../scripts/remote_workflow/topic07_full_matrix_plots.py) 生成（详见[专题07报告](../../report/07-full-matrix-bridge-proto-report.md)）。
- 专题 08 JASA 投稿补充实验（[`topic08_jasa_supplement`](../../../scripts/remote_workflow/presets/small_sample_generalization/topic08_jasa_supplement/README.md)：10 个叶目录 216 份冻结 TOML / 270 个补充槽位，`100% SKIP` 命中 `Q1–Q5` 8 文件缓存，联合只读专题 06 `1,514` 槽位构成 **1,784 合并槽位**）的离线门禁、缓存复核与汇总审计命令为：`python3 -B scripts/remote_workflow/topic08_supplemental_summary.py --ledger output/data/topic08-supplemental-summary/ledger.json --output-dir output/data/topic08-supplemental-summary --require-single-source-sha256 [--expected-source-sha256 <HEX64>]`，`522` 个 `complex_BridgeProtoNet` 检查点纯推理机理探针由 [`diagnose_bridge_proto.py`](../../../scripts/network_training/neural/diagnose_bridge_proto.py) 在 `haiqin` 导出，配套 4 幅 300 DPI 诊断图由 [`topic08_supplemental_plots.py`](../../../scripts/remote_workflow/topic08_supplemental_plots.py) 生成（详见[专题08报告](../../report/08-jasa-supplemental-mechanisms-report.md)）。
- 专题 09 领域代表性基线全密度 `bs=16` 对齐矩阵与乘积核因子导出（[`topic09_field_baselines`](../../../scripts/remote_workflow/presets/academic_baselines/topic09_field_baselines/README.md)：60 份冻结 TOML / 60 组运行 / 204 个训练槽位，两阶段新建 4 组精简 `["aca"]` 活体 SCM 缓存 + `56/60 SKIP`，独立只读并表 `138` 条参照行）的离线门禁、缓存复核与汇总审计命令为：`python3 -B scripts/remote_workflow/topic09_field_baselines_summary.py --ledger output/data/topic09-field-baselines-summary/ledger.json --output-dir output/data/topic09-field-baselines-summary --require-single-source-sha256 --strict-cache-audit`，Task 9.4 `6cee73f3` 逐支持槽乘积核因子由 [`diagnose_bridge_proto.py`](../../../scripts/network_training/neural/diagnose_bridge_proto.py) 在 `haiqin` 导出（`--save-factor-logits`），配套 4 幅 300 DPI 诊断图由 [`topic09_field_baselines_plots.py`](../../../scripts/remote_workflow/topic09_field_baselines_plots.py) 生成（详见[专题09报告](../../report/09-field-baselines-cross-density-report.md)）。

## 专题02复核配置与门禁

修正配置位于 `scripts/remote_workflow/presets/academic_baselines/review_20261109/protocols/`，不覆盖历史配置/run_id。[预先固定方案](../../report/02-academic-baselines-comparison-report.md#51-已实现的输入参数与训练边界)规定先quick（独立公式oracle、原生输入与时间支持、GRNN/neural索引、检查点和CUDA前反向），再smoke短训练闭环；门禁通过后才运行正式100轮协议，实际状态以远端报告为准，不把配置或测试存在视为通过。

复核配置请求 `dataset.supplemental_features=["pressure","aca"]`，GRNN显式使用与神经网络相同的 `periodic_blocked`；默认三份预设只新增 `["pressure"]` 支持修正LFDMFP，旧默认神经模型选择不变。LFDMFP缺旁路/旧artifact直接拒绝；RBD/SCM载体的同声压结果不重复作为两个物理方法统计。阶段来源与方法适配见[神经模型指南](../network_training/neural-models.md#显式启用的论文核心模块)。

LFDMFP另有[积分精度门禁](../../report/02-academic-baselines-comparison-report.md#56-lfdmfp全水柱开放gl8算子与收敛证书)：独立开放GL8、固定模态解、全部距离/参与频率/频对算子差界连续两次达标；初始最大单元2m、归一化差界阈值1e-5、最多6次细化。未收敛拒绝构建，v1压力梯形参考库拒绝加载。正式重跑产生的v1历史运行与指标保留；最终LF比较行须用显式 `superseded/replacement` 链指向通过门禁的新运行，其余神经网络及GRNN结果不因积分修复重跑。追加门禁/替代运行不重复计入原59个有效比较槽位。

## 完整论文方法与统一Q多阶段运行

```bash
./scripts/run.sh base_pack paper-study --plan PATH
./scripts/run.sh base_pack status --run RUN_ID
./scripts/run.sh base_pack fetch --run RUN_ID
```

`PATH`为显式冻结JSON计划，例子和数据计划位于[`full_methods_20261109/`](../../../scripts/remote_workflow/presets/academic_baselines/full_methods_20261109/)。模型结构、损失、特征及阶段不能通过普通`--network`筛选或通用TOML训练参数暗中改变；`--config`仅提供远端工作流环境设置。未知study、额外字段、缺失SHA、未通过门禁及来源不一致均拒绝。

| study | 作用与边界 |
|---|---|
| `ld2022` | 真实9频KRAKEN源硬分类预训练→完整LD实测微调→独立留出；固定20/30轮正式计划 |
| `aca2025` | 完整作者候选的S5 100轮→独立S59 15%/30%各30轮微调；全部拟合后评估S5与S59 0/15/30% |
| `mtcl2026` | 真实标准/扰动双环境配对预训练200轮→冻结骨干/BN的S头50轮微调→留出 |
| `nativeq-prepare` | 从历史Q身份生成三种完整方法的独立fit/heldout HDF5；显式纯CPU、4线程、独立数据锁，可与GPU训练并行 |
| `nativeq-ld-source` | 单独生成0.5–10 km/165类纯仿真源并训练20轮，不访问实测文件 |
| `nativeq-target` | 单个(Q,完整模型,种子)训练；正式100轮，引用PASS共享准备及固定纯仿真源；ACA强制从头训练 |
| `niu2019` | 独立 `MAG/Niu2019` 身份；核验完整多环境模值库，九个完整一维ResNet50各自训练/验证选模，完成后评估独立仿真环境和冻结实测扫频事件；无实测微调 |

`profile=gate`缩小网格或轮数，但保留完整网络与方法核心。Q目标gate仅做拟合/验证，不打开正式留出文件。正式计划的gate pin包含既有run ID和报告SHA，执行前复核该门禁与当前可执行源码摘要一致；每次都上传独立快照，不能覆盖远端检出或旧run。网络训练保持CUDA锁，禁止在CUDA异常时回退CPU。

Niu2019的gate使用完整仿真库，每个网络1次更新及独立仿真验证，不读取仿真测试行或实测HDF5。正式预算、物理先验与无标签事件清单位于[`niu2019/`](../../../scripts/remote_workflow/presets/academic_baselines/full_methods_20261109/niu2019/)，源库生产者代码、事件和HDF5均须匹配所pin的SHA。该study的run ID采用 `UTC-base-full-MAG-Niu2019-8hex`，公共status/fetch只接受这一已登记组合；普通 `--method` 仍限RBD/SCM。指标汇总与图件分别由 `visualization.paper_methods` 和 `visualization.niu2019_results` 在haiqin生成，原生协议、统一Q、宽带事件评测分开输出。

源/目标检查点、过程 HDF5 和求解器中间产物不回传本地（已归口迁出的第三组 `paper-study` 正式 HDF5 资产统一只读存放于 `datasets/paper_studies/`，见[远端数据集路径结构与分组](../data_processing/remote-dataset-layout.md#4-第三组独立完整论文方法资产datasetspaper_studies)）；小型报告、日志、预测 CSV、计划、数据/阶段 manifest 经 `paper-study-delivery.json` 逐文件 SHA 校验后回传。原生协议和统一 Q 不合并排名；阶段 PASS 表示工程/来源闭环，实际精度及未复现项以[02完整方法章节](../../report/02-academic-baselines-comparison-report.md#6-完整方法补齐独立运行与结果边界)为准。中断训练不自动续成已完成阶段，重试使用新 run ID 并保留失败记录。
