# SwellEx 项目进展

核对日期：2026-11-06（依据模块化重构后的仓库源码、`output/data/` 活动结果与 `archive/output/` 归档结果）。每项 PASS 仅对应其冻结源码与配置快照；整理前的完整进展文档备份在 [`archive/source/doc/project-progress.pre-cleanup.md`](../archive/source/doc/project-progress.pre-cleanup.md)。

## 当前活动范围

| 范围 | 已实现 |
|---|---|
| 数据生成（`data_processing`） | Python 生成 RBD、SCM HDF5；支持 `full_interleaved` 与 `range_overlap` 划分；支持窗内去均值 `signal_centering = "per_window"` / `"full_record"` 与窗函数 `"hann"` / `"boxcar"`，多快拍 Welch 平均参数完全由 TOML 驱动 |
| `base_pack` | RBD、SCM 按需独立生成与训练；每路支持 `complex_CNN`、`ResNet18`、`ResNet50` 与独立 GRNN；神经网络验证集支持 `random`、`blocked` 与周期分块带隔离带 `periodic_blocked`（`val_gap_s`） |
| 调度与交付（`remote_workflow`） | 统一 `run.sh base_pack` 入口、全参数 Schema 校验 TOML（支持 `--config <path.toml>` 独立配置隔离交付）、远端冻结 uv/CUDA、断线存活、`status`/`fetch` 与交付文件 SHA256 校验 |

已退役（见 [archive 索引](../archive/README.md)）：ELM 特征、仅幅度 `real_CNN`、`joint_feature_pack`、`data_scale_pack`、`MoE_data_scale`、`MoE_learn`。

## 保留的活动结果

明细表见 [`output/data/README.md`](../output/data/README.md)。两个运行均为单种子 2026、单一 S5 录音，且在清理前按旧计划生成（报告含 ELM / `real_CNN` 行，此处只引用 RBD/SCM 部分）。

| 划分 | 最优 | 其余要点 |
|---|---|---|
| `range_overlap` before→after（600/200 训练/验证，700 测试窗） | RBD `complex_cnn_range`：MAE 72.6、RMSE 98.7 m | SCM `scm_complex_cnn_range` 90.5 / 121.0 m；RBD/SCM GRNN 130.7 / 177.7 m MAE；所有模型偏差均为负（−67 到 −178 m），去偏后 RBD/SCM GRNN RMSE 约 76 / 83 m |
| `full_interleaved` 4:1（900 测试窗） | SCM GRNN：MAE 4.7、RMSE 31.5 m | `complex_CNN` / `ResNet` 的 RMSE 为 317–854 m；测试窗与训练窗只差 1 s，GRNN 近乎邻窗查表 |
| 多快拍 `SCM` 四阶段系统实验（92 组独立配置，3 种子 `{2026,2027,2028}`，`periodic_blocked` 15 s 隔离带，完整报告见 [`report/scm-multisnapshot-report.md`](report/scm-multisnapshot-report.md)） | 宽带 `mel-64`（零先验频点）：`before→after` `GRNN W15` MAE 82.5 / RMSE 102.6 m，`complex_CNN W15` MAE 100.6±4.6 / RMSE 131.4±8.2 m；`after→before` `complex_CNN W9` MAE 91.3±3.1 / RMSE 112.4±2.6 m | 窄带 `deep+shallow` 单快拍 `BestPrep`（`hann+per_window, normalize_input=false`）将 3 种子 RMSE 由 135.9±13.4 m 降至 123.1±8.5 m；多快拍在 CPA 近场（`r<1.15 km`）单调降错 24.1%（`56.4→42.8 m`），远场因高速径向位移跨波长模糊而反升；正反跨 CPA 偏差精确镜像翻转（负偏差 vs 正偏差），证实陆架水深斜坡失配为主因 |

## 对特征与网络的已验证观察（来自保留及归档结果）

- 同侧随机验证集（MAE 约 14–72 m）存在邻窗时间泄漏；改用 `periodic_blocked`（5 周期块 + `15 s` 隔离带）可在覆盖全距离段的同时阻断多快拍共享快拍泄漏。
- 单位迹归一化 `SCM`（`scm_normalize = "trace"`）不宜再开启 `normalize_input = true`：实部（含非零对角线）与虚部不等比例缩放会扭曲互谱相角；配合 `hann + per_window` 可在消除测试集均值泄漏与抑制 `3 Hz` 导频旁瓣串扰的同时稳定降低测试误差。
- 多快拍 Welch 平均的效果取决于频域体制与径向运动速度：高信噪比 `1 Hz` 窄带导频在高速远场受合成孔径相位模糊限制，仅在低径向速度 CPA 近场获益；宽带 `mel-64`（无需导频频点先验且免疫 `±1 Hz` 级多普勒漂移）经 `9–15 s` 多快拍平滑后在正反双向跨 CPA 泛化中均大幅降错。
- before→after（深水向浅水）一致呈负偏差，after→before（浅水向深水）一致翻转呈正偏差，符合波导不变量下水深斜坡引起的干涉条纹伸缩规律。
- 联合输入（归档的 `joint_feature_pack`）单种子下未优于单路 RBD；残差 MoE（归档）在同为 600 训练窗时未优于联合 complex CNN。因此活动范围只保留基础的 RBD/SCM 与三类神经网络加 GRNN。
- `complex_CNN` 末端的 `AdaptiveAvgPool2d((1, 1))` 过度压缩阵元对与频率轴（多快拍 `mel-64` 上 `GRNN` 在 `before→after` 达 `82.5 m` MAE，优于当前 `complex_CNN` 的 `100.6 m`），保留频率分辨率与物理阵元滞后结构是后续结构改进的首要方向（见 [`report/next-stage-roadmap.md`](report/next-stage-roadmap.md)）。

## 未完成工作与解释边界

| 项目 | 当前状态与边界 |
|---|---|
| 多种子与同源配对比较 | `SCM + complex_CNN` 四阶段共 92 组独立运行已完成 3 种子验证；`RBD` 与 `ResNet18/50` 在新预处理（`BestPrep` + `periodic_blocked`）下的多种子对照尚待补充 |
| 验证集与选模 | 已实现并验证 `periodic_blocked`（带 `val_gap_s` 隔离带）；同侧验证集可反映局部非重叠泛化，但跨侧水深斜坡引起的系统性偏差仍需物理先验或跨环境特征对齐解决 |
| 双向与跨航段/跨海域泛化 | 已完成 S5 录音内 `before→after` 与 `after→before` 双向泛化验证；跨事件（如 S59 或其他海域/深度）独立航迹泛化尚未测试 |
| 预处理与标签边界 | `per_window` 去均值已在 `scm_multisnapshot` 全系列预设中启用（默认 `presets/*.toml` 仍保留历史对照设定，可按需升级）；`range_overlap` 仍依赖两侧真值距离求交集 |
| 清理与模块化后验证 | `haiqin` 上 `validate --suite quick` 及 92 组 GPU 端到端独立实验（数据生成、契约检查、训练、预测、出图、交付校验）均已 PASS |
