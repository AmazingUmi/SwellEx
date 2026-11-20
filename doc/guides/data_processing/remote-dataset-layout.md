# 远端数据集路径结构、分组规范与存储清理边界

本文档说明 `haiqin` 远端工作区（`remote.workspace = /mnt/SDD/project/SwellEx_validation`）与只读原始输入仓（`remote.repository/Origindata = /mnt/SDD/project/SwellEx/Origindata`）下全部数据集的目录层级、三分组功能定位、确定性缓存键规则、逐目录实测清单以及运维保护边界。关于单份 HDF5 文件的内部张量 Schema、声学特征数学定义与训练/验证切分策略，见 [HDF5 数据集与划分策略](hdf5-datasets-and-splits.md)；关于工作区快照、冻结环境与任务调度结构，见 [冻结环境与远程运行目录](../remote_workflow/remote-environment.md)。

---

## 1. 远端全局目录总览与三大分组

专题 07 完成远端缓存重构、去重归位与复审 `8` 文件重键后，`haiqin` 上的数据资产统一收口在 `datasets/`（约 `62.5 GiB`，`/dev/nvme0n1p1` 总量 `1.8T`、已用 `891G`、可用 `780G`、`54%`），并与只读海试输入 `Origindata/`、`runs/`、`audits/`、`studies/` 及 `maintenance/` 严格分层隔离：

```text
/mnt/SDD/project/SwellEx/Origindata/                 # 只读原始海试输入（S5/S59 通道、positions_*.txt、ctds/i96*.prn 等）
/mnt/SDD/project/SwellEx_validation/
├── datasets/                                        # 统一远端数据集仓库（~62.5 GiB）
│   ├── RBD/<method_cache_key>/                      # 第一组活体 RBD 缓存（9 目录 / 155.53 MiB：8 正交 + 1 full）
│   ├── SCM/<method_cache_key>/                      # 第一组活体 SCM 缓存（9 目录 / 1,001.99 MiB：8 正交 + 1 full）
│   ├── archive/                                     # 第二组历史与专题 02 复核归档（10.20 GiB + manifest.json）
│   │   ├── manifest.json                            # 登记 32 组 archive + 7 组迁移锚点共 39 条（已重键至 8 文件，重指 3,864 条既有软链接）
│   │   ├── RBD/<method_cache_key>/                  # 6 目录 / 787.16 MiB
│   │   └── SCM/<method_cache_key>/                  # 26 目录 / 9,656.13 MiB
│   └── paper_studies/                               # 第三组独立论文方法正式数据资产（顶层共 78 常规文件：manifest.json + 77 迁移条目 / 70 .h5 / 51.176 GiB）
│       ├── manifest.json                            # 逐文件源路径、目标路径与 SHA256 迁移台账（file_count=77）
│       ├── ld2022/v1/                               # 4 文件 / 3 .h5 / 992.98 MiB
│       ├── mtcl2026/v1/                             # 37 文件 / 36 .h5 / 2.561 GiB
│       ├── aca2025/v1/                              # 5 文件 / 4 .h5 / 24.061 GiB
│       ├── native_q/v1/                             # 27 文件 / 25 .h5 / 23.388 GiB
│       └── niu2019/v2/                              # 4 文件 / 2 .h5 / 201.01 MiB
├── runs/<run_id>/project/outputs/Datasets/          # 经绝对路径符号链接引用 datasets/{RBD,SCM,archive}/.../*.h5（3,870 条，0 断链）
├── runs/<run_id>/project/outputs/networks_results/  # 已训检查点（4,120 个 .pt，72.895 GiB）与 GRNN/MFP 参考库及预测产物
├── audits/                                          # 各轮门禁、KRAKEN 场文件、Niu2019 权重（16 .pt / 0 .h5）及 JSON 审计台账
├── studies/                                         # 研究元数据及原始声学文件（如 J1341145.vla.21els.sio.gz，0 .h5）
└── maintenance/                                     # 历史清理与重键快照账本（cleanup-20261017-* / topic07-cleanup-20261117 / topic07-rekey-20261117）
```

| 分组代号 | 定位与生命周期 | 远端根路径 | 当前规模 | 运行期读取方式 |
|---|---|---|---|---|
| **第一组：`group1_main`** | 主线 `4×2×4×2` 正交实验矩阵（`64` 组评测条件，因 4 档 `stride` 训练期复用，磁盘对应 `4×2×2 = 16` 组数据集）与 `full` 烟雾门禁（`2` 组） | `datasets/{RBD,SCM}/<method_cache_key>/` | `18` 目录、`36` 个 `.h5`、`1.131 GiB` | `worker.py` 按 `method_cache_keys[method]` 命中后符号链接至 `runs/<run_id>/project/outputs/Datasets/` |
| **第二组：`group2_archive`** | 专题 01 多快拍/预处理扫频、专题 02 `review_20261109` 旁路、工程短窗及 `teststep1s` 等历史缓存 | `datasets/archive/{RBD,SCM}/<method_cache_key>/` | `32` 组、`64` 个 `.h5`、`10.20 GiB` | 只读留档；历史运行通过 `runs/*/project/outputs/Datasets/` 软链接溯源，新实验不再扩增 |
| **第三组：`group3_paper_studies`** | 脱离一次性 `runs/` 存放的独立完整论文方法与统一 Q 原生特征/仿真资产 | `datasets/paper_studies/<study>/<version>/` | `78` 常规文件（含顶层 `manifest.json` + `77` 条资产 / `70` `.h5`）、`51.176 GiB` | 由 `paper_study_{runtime,niu,q_data,q_target}.py` 只读白名单/兼容解析直接引用并校验全文件 SHA256 |

> **为什么 `4×2×4×2 = 64` 组评测条件只对应 `16` 组（`32` 个 `.h5`）磁盘数据集**：
> 四维正交因素中，**时频尺度（`4`）× 航迹方向（`2`）× 特征路线（`2`）** 决定数据集本身，共 `16` 组配置（每组生成 `_train.h5` + `_test.h5` 共 `2` 个 HDF5，外加 `metadata.json`）；而第 3 维 **样本密度（`4` 档 `train_subsample_stride ∈ {1, 2, 4, 8}`）** 属于训练期配置（`[training]`），同一配置的 `100%/50%/25%/12.5%` 共用同一份缓存 `.h5` 并仅在加载训练集后按步长抽稀，因此磁盘不重复生成 4 份数据集。

---

## 2. 第一组：主线活体缓存（`datasets/{RBD,SCM}/`）

### 2.1 确定性缓存键与内部文件结构

[`worker.py`](../../../scripts/remote_workflow/worker.py) 为每个特征路线（`RBD` / `SCM`）独立计算 SHA256 缓存键 `method_cache_keys[method]`，输入向量仅包含：
1. `pack`（`base_pack`）与 `method`（`RBD` / `SCM`）；
2. 方法专属配置：`normalized["dataset"]`（`SCM` 主动剔除 `ctd_file`）与对应估算器配置（`rbd` 或 `scm`）；
3. 原始海试输入哈希列表 `inputs`（仅 `RBD` 纳入 `Origindata/environments/ctds/<ctd_file>`）；
4. **核心生成源码白名单** [`CORE_GENERATION_SOURCE_PATHS`](../../../scripts/data_processing/generation_config.py#L16-L25) 共 **`8` 个文件**的路径与 SHA256（为 `scripts/data_processing/generate.py` 的精确 AST 传递运行时依赖闭包：`aca_author_features.py`、`aca_features.py`、`feature_math.py`、`generate.py`、`generation_config.py`、`generation_core.py`、`input_contract.py`、`pressure_features.py`；已彻底剥离 `validation/*`、`aca_author_contract.py`、`dataset_validation.py`、`reporting.py`、`fixtures.py`、`h5_utils.py` 与论文研究专用 `*_study.py`，且 `data_identity.json` 与 `method_identities` 不含 `validator_sources`；其中 `dataset_validation.py` + `fixtures.py` 仍在每次运行通过 `dataset_contract` 照常校验）；
5. 运行锁与数值依赖版本：`uv_lock_sha256` 与 `numpy`、`scipy`、`h5py` 版本号。

每个缓存目录的内部布局如下：

```text
datasets/<METHOD>/<method_cache_key>/
├── provenance.json                                  # 记录 pack、method、cache_key、producer_run_id、source_sha256、dataset_name 与逐文件 sha256
└── Datasets/<dataset_name>/
    ├── <prefix>_train.h5
    ├── <prefix>_test.h5
    └── <prefix>_metadata.json
```

当 `use_cache = true` 且缓存命中时，[`_link_cached_files`](../../../scripts/remote_workflow/worker.py#L122-L129) 在 `runs/<run_id>/project/outputs/Datasets/<dataset_name>/` 下为上述 `*_train.h5`、`*_test.h5` 与 `*_metadata.json` 建立指向 `datasets/<METHOD>/<method_cache_key>/Datasets/<dataset_name>/...` 的绝对路径符号链接，零磁盘复制。

### 2.2 活体 `RBD` 缓存清单（`9` 个目录，`155.53 MiB`，`8` 文件最终缓存键）

除 `full_interleaved_4_1` 烟雾门禁基准外，其余 `8` 份严格遵循 `S5 Event (0–4499s)`、`range_overlap`（`half_duration_s = 800.0`、`gap_s = 15.0`、`signal_centering = "per_window"`、`fft_window = "hann"`、`bestbeam`、`ctd_file = "i9605.prn"`）。其中 **`s9` 组（`dur=9.0s, step=1.0s`）采用 `9s` 相干长窗 Hann FFT（$\Delta f = 1/9\text{ Hz}$）**，与 `SCM` `17×1s` 快拍窗口中心严格逐帧对齐。下表列出复审将 `CORE_GENERATION_SOURCE_PATHS` 收敛至 `8` 文件后经 `maintenance/topic07-rekey-20261117/rekey_report.json` 核验重键的当前活体 `method_cache_key`：

| 逻辑定位（专题 06/07） | 时频与方向 / 划分子集 | `method_cache_key`（最终 `8` 文件 64 位 SHA256） | 体积 (`MiB`) | 首产 / 归位 `producer_run_id` |
|---|---|---|---|---|
| `f22_s1 before`（原 `Q5`） | `deep+shallow` 22 频、`1s`、`before`（800 / 700） | `58e8e1c3be535307fd7b3f2d9edf90a81d91f61362c5ce139839536ca0dcafbb` | `9.38` | `20261112T051239Z-...-547d40e8` |
| `f22_s1 after` | `deep+shallow` 22 频、`1s`、`after`（700 / 800） | `f0e15048351f58546fa4a904f901f7b20201c7d9aad33d163ac00ef0d94c3562` | `9.38` | `20261116T181804Z-...-6444138f` |
| `f22_s9 before` | `deep+shallow` 22 频、`9s` 长窗、`before`（800 / 700） | `8f8b2c8a5f2246ec34197e12691bac54115f49354cab671d264b0dea330e61c4` | `9.38` | `20261116T182254Z-...-93233458` |
| `f22_s9 after` | `deep+shallow` 22 频、`9s` 长窗、`after`（700 / 800） | `44b6987dc61f910a7e1f487a7d2fc50ff57e6ba84d6ceb362a749e753fd25c5c` | `9.38` | `20261116T181810Z-...-24c2d69e` |
| `f64_s1 before` | `mel64` 64 频、`1s`、`before`（800 / 700） | `b2d489d3747ad036bf25ce89f803843d415e33ca6ef10c3af2281ad0adfba24d` | `18.76` | `20261116T184042Z-...-36547d84` |
| `f64_s1 after` | `mel64` 64 频、`1s`、`after`（700 / 800） | `13196a68dacbfded4b31bf74ea20a5b60e1ec9a73c88d9ba606108dae2d087fc` | `18.76` | `20261116T183116Z-...-131bb26c` |
| `f64_s9 before` | `mel64` 64 频、`9s` 长窗、`before`（800 / 700） | `3280e6774a83911aabfb63a417f347dd89d1f5a5f3902bb068a0dc56dd876d33` | `18.76` | `20261116T185557Z-...-ea2747a7` |
| `f64_s9 after` | `mel64` 64 频、`9s` 长窗、`after`（700 / 800） | `1f9e89a6521b634a7feaed884d4ef20a8439dfb4c7e460af3f790a76f80d7399` | `18.76` | `20261116T185046Z-...-9bcee745` |
| `full` 烟雾门禁 | `full_interleaved_4_1`、`boxcar + full_record`、`["pressure"]` | `4e7f9b0da374b2feea54af01148e691d2ca84a9c0dea8289b353e1732a5a0900` | `42.97` | `20261116T175925Z-...-849a0974`（`ba19339f` 复用命中） |

### 2.3 活体 `SCM` 缓存清单（`9` 个目录，`1,001.99 MiB`，`8` 文件最终缓存键）

主线 `8` 份 `SCM` 同样使用 `S5 (0–4499s)`、`range_overlap`、`per_window + hann`，`s1` 为单快拍（`dur=1.0s, step=1.0s, ns=1, ov=0`），`s9` 为 `17` 快拍非相干协方差平均（`dur=1.0s, step=0.5s, ns=17, ov=15`）。

| 逻辑定位（专题 06/07） | 时频与方向 / 划分子集 | `method_cache_key`（最终 `8` 文件 64 位 SHA256） | 体积 (`MiB`) | 首产 / 归位 `producer_run_id` |
|---|---|---|---|---|
| `f22_s1 before`（原 `Q1`） | `deep+shallow` 22 频、`ns1`、`before`（800 / 700） | `f698683363a60709e8b35f632cc4cafa912df9ddb7376acd3b622fb1492c5879` | `53.15` | `20261112T045651Z-...-b02882e6` |
| `f22_s1 after`（原 `Q2`） | `deep+shallow` 22 频、`ns1`、`after`（700 / 800） | `22e7e86fb5f7ae88ac24d9bf61b25c3c3f5c423eeca5951be768bca1959a2ee2` | `53.15` | `20261112T045655Z-...-707b38d9` |
| `f22_s9 before` | `deep+shallow` 22 频、`ns17_ov15`、`before`（800 / 700） | `75314df89f484b2a5053d5ff038f1a123200a94d370e6e7caabb143853a62ef8` | `53.02` | `20261116T182700Z-...-fc69c948` |
| `f22_s9 after` | `deep+shallow` 22 频、`ns17_ov15`、`after`（700 / 800） | `827bfc1d3de3ce25d062fb92696e058a83d8097af319653f3707e2aec151d9ac` | `53.02` | `20261116T181816Z-...-4340faae` |
| `f64_s1 before` | `mel64` 64 频、`ns1`、`before`（800 / 700） | `4ba760059664f6079410d55a7639d92fe1b0143816cab937db93a38f812cd462` | `154.16` | `20261116T184526Z-...-83282053` |
| `f64_s1 after` | `mel64` 64 频、`ns1`、`after`（700 / 800） | `4c49d0dd277939bf6b171053ece36082f2e355b586e04f1833bdcf3f2ca46213` | `154.16` | `20261116T183548Z-...-a9726974` |
| `f64_s9 before`（原 `Q3`） | `mel64` 64 频、`ns17_ov15`、`before`（800 / 700） | `7d0756ce09ef89f5eec4ba3f57f400949cced41a975f9317bb4435aa8e61a11b` | `153.62` | `20261112T050103Z-...-3ed3e620` |
| `f64_s9 after`（原 `Q4`） | `mel64` 64 频、`ns17_ov15`、`after`（700 / 800） | `2ba63a9ae9b01a191beef0826dc725e77189ab4e33a6f02f02b6e934e8c85877` | `153.62` | `20261112T050618Z-...-73528fd6` |
| `full` 烟雾门禁 | `full_interleaved_4_1`、`boxcar + full_record`、`["pressure"]` | `3069ec2da9cfd521fab2dd308973723d5028ad3e0c68c1adccc88a79f9887e6f` | `174.09` | `20261116T175925Z-...-849a0974`（`ba19339f` 复用命中） |

**专题 09 追加活体 `SCM` 精简 `["aca"]` 缓存（`4` 个目录，约 `7.6 GiB`，与上述 `9` 组非 `aca` 活体 SCM 键严格互斥零覆写）**：

专题 09（见[专题 09 报告](../../report/09-field-baselines-cross-density-report.md)）在零修改 `CORE_GENERATION_SOURCE_PATHS` 下为 `Q1–Q4` 四象限新增精简 `supplemental_features = ["aca"]`（剔除 5-D `pressure` 张量）活体 SCM 缓存供 `ACA_Paper` 等 4 个神经领域基线共用（`4` 次首建 + `44/44 SKIP`）；`Q5` RBD 精确复用上节 2.2 的既有 `58e8e1c3...` 活体缓存（`12/12 SKIP`），既有 `10/10` 个专题 07/08 活体 `.h5` 文件 SHA256 前后零变动：

| 象限（专题 09 Task 9.1） | 时频与方向 / 旁路特征 | `method_cache_key`（最终 `8` 文件 64 位 SHA256） | 体积 | 首产 `producer_run_id` |
|---|---|---|---|---|
| `Q1`（`f22_s1 before`） | `deep+shallow` 22 频、`ns1`、`before`、`["aca"]` | `1b5ce94c8440694b5a46fff55ee00f14eef504541657defbe7290c2c95326274` | `416M` | `20261120T044636Z-...-22e4140a` |
| `Q2`（`f22_s1 after`） | `deep+shallow` 22 频、`ns1`、`after`、`["aca"]` | `45953aa538564c6ffc420e9f8987d1547eb102c7af147e6b92f4759c81a08387` | `416M` | `20261120T045052Z-...-3e506bb4` |
| `Q3`（`f64_s9 before`） | `mel64` 64 频、`ns17_ov15`、`before`、`["aca"]` | `db53089a6756cb599325648aeeee845bd8fdc6f78a754bde7456d0b02d3b85fd` | `3.4G` | `20261120T045511Z-...-d8eace0d` |
| `Q4`（`f64_s9 after`） | `mel64` 64 频、`ns17_ov15`、`after`、`["aca"]` | `5bce8eb4a954beeafd9454c189c9bc8b954f711830e8ab9d9d634a3a54e53439` | `3.4G` | `20261120T043546Z-...-23de6174` |

---

## 3. 第二组：历史基线与复核归档（`datasets/archive/`）

`datasets/archive/` 用于只读保留各类非当前主线唯一缓存的历史 HDF5 资产（每类配置经 SHA256 去重后仅保留最新 `1` 份，并在 `maintenance/topic07-rekey-20261117/` 核验下全部重键至最终 `8` 文件 `method_cache_keys`），总计 `32` 个归档目录（`10.20 GiB`：`6 RBD 787.16 MiB` + `26 SCM 9,656.13 MiB`）。顶层 `datasets/archive/manifest.json` 共登记 `39` 条记录（`32` 项 `tier="archive"` 与 `7` 项归位锚点，`rekeyed_8file` 记录 `updated_records = 39`, `repointed_symlinks = 3864`, `core_source_count = 8`），并随后续验证共同维持 `3,870` 条 `runs/*/project/outputs/Datasets/` 软链接零断链。

| 子目录与分类 | 组数 | 总大小 | 包含数据集与历史用途（完整 `8` 文件新旧映射见 `maintenance/topic07-rekey-20261117/rekey_report.json`） |
|---|---:|---:|---|
| `archive/RBD/` — `review_20261109` | `2` | `752.86 MiB` | `before` 与 `after`（均含 `["pressure", "aca"]` 原生旁路，支撑专题 02 复核） |
| `archive/RBD/` — 门禁与短版 / `teststep1s` / 早期对照 | `4` | `34.30 MiB` | `full_interleaved` 短窗门禁（`0–31s`、`0–59s`）、`teststep1s` 及 2026-11-07 `f22_s1 after` 早期单路对照 |
| `archive/SCM/` — `review_20261109` | `4` | `7.89 GiB` | `before/after × {ns1 deep+shallow, ns17_ov15 mel64}`（均含 `["pressure", "aca"]` 原生旁路） |
| `archive/SCM/` — 专题 01 多快拍与预处理历史对照 | `17` | `1.35 GiB` | 覆盖 `ns ∈ {1, 3, 4, 5, 9, 17, 29}`、`deep+shallow` / `mel64` 及 `hann+per_window` vs `boxcar+full_record` 历史运行 |
| `archive/SCM/` — 门禁、烟雾与作者测试快照 | `5` | `192.49 MiB` | `aca_author_smoke`、`smoke_ns4_ov2`、`teststep1s` 及 `full_interleaved` 短窗门禁 |

> **关于 5 组与第一组活体同名 `method_cache_key` 的归档条目说明**：
> `RBD/f0e15048351f`（原 12 文件键 `0b9b3ce8b644`）与 `SCM/{4c49d0dd2779, 827bfc1d3de3, 4ba760059664, 75314df89f48}`（原 12 文件键 `0bf5c2a9a07c, bd0f92ff23d0, d182e4f5fb64, ea63fff479f1`）在专题 01（`2026-11-06/07`）曾以完全相同的 `per_window + hann` 与分段参数运行过单路对照；Phase 2 按非 `Q1–Q5` 历史运行将其迁入 `archive/` 供 `2026-11-06/07` 旧 `runs/` 软链接溯源，Phase 3 在活体 `datasets/{RBD,SCM}/` 生成了专题 07 对应单份缓存，Phase B 均已同步重键至 `8` 文件键。实测显示两侧 `*_train.h5` 与 `*_test.h5` SHA256 完全一致，**运维时不得删除 `archive/` 下该 5 个目录，否则会导致对应 2026-11-06/07 运行软链接断裂**。

---

## 4. 第三组：独立完整论文方法资产（`datasets/paper_studies/`）

第三组资产已全部从历史一次性 `runs/*/study/data/` 与 `audits/*.h5` 中剥离并按 `<study>/<version>/` 结构固化至 `datasets/paper_studies/`（顶层含 `manifest.json` + `77` 条迁移资产记录共 `78` 个常规文件、含 `70` 个 `.h5`，总计 `51.176 GiB`），同时清理了原 9 处 `runs/*/study/data/` 与全部 `audits/*.h5` 冗余副本。

- **白名单与只读迁移兼容校验**：[`paper_study_runtime.py`](../../../scripts/remote_workflow/paper_study_runtime.py) 的 `input_identities()` 将 `<workspace>/datasets/paper_studies` 纳入只读允许根目录；[`paper_study_q_data.py`](../../../scripts/remote_workflow/paper_study_q_data.py#L80-L85) 允许指向 `datasets/archive/SCM` 的 `review_20261109` 历史符号链接；[`paper_study_q_target.py`](../../../scripts/remote_workflow/paper_study_q_target.py#L56-L169) 支持在原 `runs/<prepared_run_id>/study/data/` 清理后回退解析 `datasets/paper_studies/native_q/v<N>/`（并在运行目录内重映射 `ACA_Author` 清单）；独立 `niu2019` 由 [`paper_study_niu.py`](../../../scripts/remote_workflow/paper_study_niu.py#L30-L246) 的 `_scoped_preparation()` 与 `_resolve_migrated_niu_path()` 授权读取 `<workspace>/datasets/paper_studies/niu2019` 并将历史 `audits/topic02-niu2019-*` 路径映射至迁移文件。所有任务运行前均逐文件核验 SHA256 与非符号链接常规文件约束。

| 子目录 | 文件 / `.h5` 数 | 体积 | 核心文件内容与用途说明 |
|---|---:|---:|---|
| `paper_studies/ld2022/v1/` | `4` / `3` | `992.98 MiB` | `source/bank.h5`（934.79 MiB KRAKEN 仿真源域）、`target.h5`（51.70 MiB `S5` 拟合集）、`heldout.h5`（5.77 MiB 留出集）与 `data-result.json` |
| `paper_studies/mtcl2026/v1/` | `37` / `36` | `2.56 GiB` | `simulation/{standard,perturbed}/bank.h5` + `environment-000..031/bank.h5` 共 34 份多环境仿真库、`target.h5`、`heldout.h5` 与 `data-result.json` |
| `paper_studies/aca2025/v1/` | `5` / `4` | `24.06 GiB` | `S5-fit.h5`（14.34 GiB）、`S5-heldout.h5`（2.87 GiB）、`S59-fit.h5`（4.41 GiB）、`S59-heldout.h5`（2.45 GiB）与 `manifest.json` |
| `paper_studies/native_q/v1/` | `27` / `25` | `23.39 GiB` | `ld_source/source/bank.h5`（935.19 MiB 统一 Q 仿真源域）+ `ld_source/data-result.json`，以及 `Q1–Q4/{ACA_Author,LD_Paper,MTCL_Paper}/{target,heldout}.h5`（24 份）与 `manifest.json` |
| `paper_studies/niu2019/v2/` | `4` / `2` | `201.01 MiB` | `source/{source.h5,data-result.json}`（24 环境 × 69,120 仿真 MAG 样本，200.07 MiB）与 `heldout/{heldout.h5,data-result.json}`（36 实测宽带扫频事件，0.08 MiB） |

> **跨象限 HDF5 独立保真提示**：在 `native_q/v1` 中，`Q1` 与 `Q3` 的 `ACA_Author/heldout.h5` 同为 `2743.20 MiB`、`Q2` 与 `Q4` 的 `ACA_Author/heldout.h5` 同为 `3134.62 MiB`，但因 HDF5 头部与元属性哈希互异，迁移清单 `datasets/paper_studies/manifest.json` 已逐文件保真独立存储（`deduplicated_hardlink_of = null`），未作硬链接合并。

---

## 5. 工作区保护边界与常规维护约定

1. **严禁误删的核心保护资产**：
   - `/mnt/SDD/project/SwellEx/Origindata/`（只读海试 `.mat`/`.txt`/CTD 原始输入）；
   - `datasets/{RBD,SCM,archive,paper_studies}/` 及其顶层 `manifest.json`；
   - `runs/*/project/outputs/networks_results/`（含历史及专题 06/07 共 `4,120` 个 `.pt` 检查点、`72.895 GiB`、GRNN/MFP 参考库与预测文件）、`runs/*/{report,manifest,request,environment,generation_config,data_identity}.json`；
   - `audits/` 保留的 `*.json`、`16` 个 `.pt`、`kraken.exe`/`field.exe`、`environments/<uv_lock_sha256>/`、`maintenance/` 清理与重键备份账本（`cleanup-20261017-*` / `topic07-cleanup-20261117` / `topic07-rekey-20261117`），以及 `studies/` 中的 `J1341145.vla.21els.sio.gz` 原始声学数据与研究元数据。
2. **允许安全清理的构建中间产物**：
   - 本地与远端的 Python 字节码缓存 `__pycache__/`、`*.pyc`、macOS 生成的 `.DS_Store` 与 `._*` AppleDouble 冗余文件；
   - 临时绘图/验证暂存目录（如曾清理的 `tmp/`、`study-staging/`、`datasets/` 中未置换完成的 `*.tmp.<pid>` 残片）。
3. **新增或修改数据时的工作流约束**：
   - 严禁手动向 `datasets/{RBD,SCM}/` 写入或覆盖 HDF5；常规 `base_pack` 特征统一由 [`run.sh`](../../../scripts/run.sh) / [`worker.py`](../../../scripts/remote_workflow/worker.py) 原子生成并校验写入。
   - 若修改 [`CORE_GENERATION_SOURCE_PATHS`](../../../scripts/data_processing/generation_config.py#L16-L25) 内任一文件或 `uv.lock`，所有 `method_cache_keys` 将确定性失效重算，须重新通过 `validate --suite quick` 与 `smoke` 门禁。
