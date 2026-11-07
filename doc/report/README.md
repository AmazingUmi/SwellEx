# SwellEx-96 实验报告与技术路线索引

本目录存放 SwellEx-96 垂直线列阵（VLA）声源测距项目的阶段性实测诊断报告、学界代表性方法同协议对比报告及配套高分辨率统计图件，所有结论与数据均与仓库源码契约及远端 `haiqin` 交付记录逐一对齐。

---

## 一、专题报告与导航

| 报告文件 | 定位与核心内容 | 关联实验规模 |
|---|---|---|
| [01-scm-multisnapshot-report.md](01-scm-multisnapshot-report.md) | **专题一：多快拍 `SCM` 与复数卷积网络测距实验报告**：汇总 `haiqin` 上 **92 组独立 TOML 配置**（3 随机种子 + `periodic_blocked` 隔离带 `val_gap_s = T_eff`）的正交预处理消融（锁定 `BestPrep`）、窄带导频与宽带 `mel-64` 多快拍物理分岔、跨 CPA 正反偏置镜像翻转规律、网络池化瓶颈诊断及全部 `<run_id>` 索引 | 92 组 PASS 运行 + 4 幅诊断图 |
| [02-academic-baselines-comparison-report.md](02-academic-baselines-comparison-report.md) | **专题二：学界代表性方法同协议复刻与对比实验报告（`P0–P4`）**：汇总 11 种模型架构在 `Q1–Q4`（窄带 `S1` 与宽带 `mel-64 W9` 正反双向 3 种子）及 `Q5`（`RBD` 波束域跨通道对照）下 **93 组新增 PASS 运行 + 29 组冻结锚点**（共 122 组）的全景指标、运动学 Near/Mid/Far 分区机理、跨 CPA 平底简正波反号偏置物理实证、方法选型矩阵与下一阶段（`Phase R2+ / R3`）演进路线 | 93 组新运行 + 29 组锚点 + 4 幅统计图 |

关联文档：

- **项目整体进展与科学解释边界**：[../project-progress.md](../project-progress.md)
- **SWellEx-96 参考文献汇编（35 篇）**：[../papers_reference/README.md](../papers_reference/README.md)（同步汇总表见 [../papers_reference/papers.xlsx](../papers_reference/papers.xlsx)）
- **模块实现指南**：[HDF5 数据集与划分](../guides/data_processing/hdf5-datasets-and-splits.md)、[神经网络扩展规范](../guides/network_training/extension-guide.md)、[远端 `haiqin` 执行与验证](../guides/remote_workflow/run-and-validate.md)

---

## 二、图表与数据溯源

### 2.1 诊断图件清单

实验报告配套的高分辨率统计诊断图位于 `figures/` 目录（`300 DPI`）：

- **专题一：多快拍 `SCM` 四阶段实验图件（[01-scm-multisnapshot-report.md](01-scm-multisnapshot-report.md)）**：
  1. [stage1-prep-orth-ablation.png](figures/stage1-prep-orth-ablation.png)：Stage 1 信号预处理（`hann + per_window` vs `boxcar + full_record`）与输入归一化（`normalize_input`）正交消融及验证集泄漏审计。
  2. [narrowband-vs-broadband-teff.png](figures/narrowband-vs-broadband-teff.png)：窄带导频 `deep+shallow` 与宽带 `mel-64` 的多快拍有效时长 $T_{\text{eff}}$ 曲线及近/中/远场径向运动学三区分岔机理。
  3. [range-trajectories-comparison.png](figures/range-trajectories-comparison.png)：单快拍与多快拍配置在 `before -> after` 及 `after -> before` 跨 CPA 测试航迹上的预测距离轨迹对比。
  4. [stage4-bidirectional-and-stride.png](figures/stage4-bidirectional-and-stride.png)：`W4` 滑窗帧移冗余消融及跨 CPA 正反向有符号偏差镜像翻转对比。
- **专题二：`P0–P4` 学界代表性方法对比图件（[02-academic-baselines-comparison-report.md](02-academic-baselines-comparison-report.md)）**：
  5. [academic-baselines-q1-q4-overview.png](figures/academic-baselines-q1-q4-overview.png)：11 种架构在 `Q1–Q4` 四大 `SCM` 评测象限下的测试 MAE / RMSE 均值 ± 标准差与跨 CPA 有符号偏差全景对比。
  6. [academic-baselines-range-zones.png](figures/academic-baselines-range-zones.png)：`Q1–Q4` 径向运动学三区（Near / Mid / Far）分层 RMSE 与有符号偏差热力分解（按四象限综合排名排序）。
  7. [academic-baselines-trajectories.png](figures/academic-baselines-trajectories.png)：代表性方法在 `Q1–Q4` 跨 CPA 测试航迹上的预测距离轨迹叠加图（揭示 `Q1` 平底简正波正偏置、`Q3/Q4` 拖船噪声锁定与 `Q4` 软标签抗边界收缩机理）。
  8. [academic-baselines-ecdf-and-rbd.png](figures/academic-baselines-ecdf-and-rbd.png)：宽带 `Q3` / `Q4` 绝对误差经验累积分布曲线（ECDF）、`Q5`（`RBD` vs `SCM`）跨通道对比与参数效率帕累托图。

### 2.2 配置与交付结果溯源

- **独立实验预设**：
  - [`scripts/remote_workflow/presets/scm_multisnapshot/`](../../scripts/remote_workflow/presets/scm_multisnapshot/)：多快拍 `SCM` 四阶段实验配置（共 92 份 `.toml`）。
  - [`scripts/remote_workflow/presets/complex_freq_resnet/`](../../scripts/remote_workflow/presets/complex_freq_resnet/)：`complex_FreqResNet` 基准评测配置（共 13 份 `.toml`）。
  - [`scripts/remote_workflow/presets/academic_baselines/protocols/`](../../scripts/remote_workflow/presets/academic_baselines/protocols/)：`P0–P4` 与模型正交解耦的 13 份纯数据协议预设（`Q1–Q4 × 3 seeds + Q5 seed 2026`）。
- **本地交付目录**：指标表、预测 CSV 与日志保存在 `output/data/<run_id>/`，远端自动生成的标准评估图保存在 `output/figure/<run_id>/`（按仓库 Git 规则不纳入版本控制，完整 `<run_id>` 对照表见各专题报告附录）。
