# SwellEx-96 实验报告与技术路线索引

本目录集中存放 SwellEx-96 垂直线列阵（VLA）声源测距项目的阶段性实验设计方案、多快拍实测诊断报告及下一阶段技术演进路线图。所有文档均采用统一的章节编号规范，并与仓库源码契约及远端 `haiqin` 交付记录严格对齐。

---

## 一、文档目录与定位

### 1.1 专题文档清单

| 文档 | 定位与核心内容 | 关联阶段与规模 |
|---|---|---|
| [scm-multisnapshot-plan.md](scm-multisnapshot-plan.md) | 多快拍 `SCM + complex_CNN` 测距实验方案：提出秩-1 相位抖动、`3 Hz` 邻频旁瓣泄漏与径向孔径运动模糊三项物理假设，设计消除样本量与验证泄漏混杂的四阶段正交实验矩阵 | 实验前设计（4 阶段控制方案） |
| [scm-multisnapshot-report.md](scm-multisnapshot-report.md) | 多快拍 `SCM + complex_CNN` 测距实验报告：汇总 `haiqin` 上 **92 组完全独立 TOML 配置**（3 随机种子 + `periodic_blocked` 15 s 隔离带）的统计结果、运动学三区分段诊断、正反向水深斜坡偏置翻转规律与全部 `run_id` 索引 | 已验证实测结论（92 组 PASS 运行 + 4 幅诊断图） |
| [next-stage-roadmap.md](next-stage-roadmap.md) | 声源测距下一阶段技术演进路线图：融合 35 篇代表性文献（`[1]`–`[35]`）与 92 组实测误差分解，制定从公平基线拉齐（`Phase R0`）、物理结构化复数网络（`Phase R1`）、软标签与波导不变量增广（`Phase R2`）到 KRAKEN 多水深预训练（`Phase R3`）的递进路线 | 后续研发路线（`Phase R0`–`Phase R3`） |

### 1.2 关联文档导航

- **项目整体进展与科学解释边界**：[../project-progress.md](../project-progress.md)
- **SWellEx-96 参考文献汇编（35 篇）**：[../papers_reference/README.md](../papers_reference/README.md)（原始表见 [../papers_reference/papers.xlsx](../papers_reference/papers.xlsx)）
- **HDF5 数据集字段与划分契约**：[../guides/data_processing/hdf5-datasets-and-splits.md](../guides/data_processing/hdf5-datasets-and-splits.md)
- **神经网络扩展规范与模型注册契约**：[../guides/network_training/extension-guide.md](../guides/network_training/extension-guide.md)
- **远端 `haiqin` 执行与验证指南**：[../guides/remote_workflow/run-and-validate.md](../guides/remote_workflow/run-and-validate.md)

---

## 二、图表与数据溯源说明

### 2.1 诊断图件清单

实验报告配套的 4 幅统计诊断图存放于 [figures/](figures/) 目录：

1. [stage1-prep-orth-ablation.png](figures/stage1-prep-orth-ablation.png)：Stage 1 信号预处理（`hann + per_window` vs `boxcar + full_record`）与输入归一化（`normalize_input`）正交消融及验证集泄漏审计。
2. [narrowband-vs-broadband-teff.png](figures/narrowband-vs-broadband-teff.png)：窄带导频 `deep+shallow` 与宽带 `mel-64` 的多快拍有效时长 $T_{\text{eff}}$ 曲线及近/中/远场径向运动学三区分岔机理。
3. [range-trajectories-comparison.png](figures/range-trajectories-comparison.png)：单快拍与多快拍配置在 `before -> after` 及 `after -> before` 跨 CPA 测试航迹上的预测距离轨迹对比。
4. [stage4-bidirectional-and-stride.png](figures/stage4-bidirectional-and-stride.png)：`W4` 滑窗帧移冗余消融及跨 CPA 正反向陆架水深斜坡有符号偏差镜像翻转对比。

### 2.2 实验配置与结果溯源

- **独立实验预设目录**：[`scripts/remote_workflow/presets/scm_multisnapshot/`](../../scripts/remote_workflow/presets/scm_multisnapshot/)（含 `stage1_prep/`、`stage2_sweep/`、`stage3_mel/`、`stage4_generalization/` 共 92 份独立 `.toml` 文件）。
- **本地交付结果目录**：每次独立运行的指标汇总表、逐时刻预测 CSV 与训练日志保存在 `output/data/<run_id>/`，远端自动生成的标准评估图保存在 `output/figure/<run_id>/`（按仓库 Git 规则不纳入版本控制，完整 `<run_id>` 对照表见 [scm-multisnapshot-report.md](scm-multisnapshot-report.md) 附录）。
