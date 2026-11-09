# RBD/SCM 特征与独立 GRNN 回归方法

`scripts/network_training/grnn/` 读取 `RBD` 或 `SCM` 复数特征，采用高斯核广义回归神经网络（GRNN）直接回归声源距离（km）。该模块通过 `build` 构建参考样本库并优选平滑带宽 $\sigma$、通过 `predict` 执行核加权回归预测，不涉及训练轮次（epochs）或梯度优化器。命令行参数详见 [RBD/SCM GRNN 构建与预测 CLI](grnn-cli.md)，HDF5 特征生成契约见 [HDF5 数据集与划分策略](../data_processing/hdf5-datasets-and-splits.md)。

## 两路特征展平与 SCM 归一化性质

GRNN 保留复数特征的实部与虚部通道，按 `[real_imag, element|pair, frequency]` 顺序展平为实值向量：`RBD` 展平维度为 $2EF$，`SCM`（含对角线与上三角阵元对 `i<=j`，$P=E(E+1)/2$）展平维度为 $2PF = E(E+1)F$。

在特征生成阶段（`data_processing` 中的 `feature_math.py:scm_feature`），对每个频点 $f$ 与段内 $N_s$ 个快拍的阵列声压向量 $x_s(f)\in\mathbb C^E$，先按范数下限 $\epsilon_n$（`scm.norm_floor`，默认 $10^{-12}$）做逐快拍 $\ell_2$ 归一化，再求多快拍外积平均：

```math
\tilde x_s(f)=\frac{x_s(f)}{\max(\|x_s(f)\|_2,\epsilon_n)},
\qquad
C_f=\frac1{N_s}\sum_{s=1}^{N_s}\tilde x_s(f)\tilde x_s(f)^H.
```

当各快拍范数均不低于 $\epsilon_n$ 时，$C_f$ 为 Hermitian 半正定矩阵且满足单位迹 $\operatorname{trace}(C_f)=1$（仅当存在极低功率或全零快拍时迹小于 1）。

## 可选预处理与核回归数值稳定计算

除特征生成阶段的归一化外，`grnn` 支持两个默认关闭的可选特征变换（变换统计量随参考库 `.pt` 保存并在预测阶段严格复用）：
- `per_sample_channel_norm`：展平前在单样本内分别对实部、虚部通道做总体标准差（`ddof=0`）z-score 归一化（标准差下限 `1e-6`）。
- `standardize_input`：在参考集（或交叉验证折内训练子集）上对展平后的每个坐标维度计算总体标准差（`ddof=0`）z-score 标准化（标准差下限 `1e-12`）。

`GrnnRegressor` 直接保存参考特征矩阵 $z_i\in\mathbb R^D$ 与原始距离标签 $r_i$（单位 km，不做目标标签归一化）。对查询样本 $z$，通过减去最小平方欧氏距离实现指数平移，避免高维特征或小带宽 $\sigma$ 下核权重发生整体数值下溢：

```math
d_i^2=\|z-z_i\|_2^2,\qquad
\tilde w_i=\exp\left(-\frac{d_i^2-\min_j d_j^2}{2\sigma^2}\right),\qquad
\hat r(z)=\frac{\sum_i \tilde w_i r_i}{\max\left(\sum_i \tilde w_i,\epsilon\right)}.
```

实现层面拒绝使 `2*sigma^2` 超出 `float32` 有限正规数范围的极端带宽，并强制分母保护项满足 $\epsilon\in(0,1]$。查询集按 `batch_size` 分批与全量参考集计算成对距离，单批显存开销随 `batch_size * N_reference` 线性增长。

## 带宽选择优先级与评估边界

`--val-split-mode periodic_blocked` 时，先复用神经网络的周期验证与真实窗口支持隔离规则，再仅在训练子集上应用参考库抽稀、拟合标准化及构建核参考库；通过该验证子集MAPE选σ，最终不回灌验证集。带宽搜索、产物和摘要记录切分来源及训练/验证索引。该模式不接受 `--val-data`。

默认 `--val-split-mode legacy` 的带宽 $\sigma$ 选择优先级依次为：
1. 显式传入 `--val-data` 时，最小化独立验证集 MAPE；
2. 设置 `--cv-folds > 1` 时，最小化参考集 $k$ 折交叉验证的平均折内验证 MAPE（折内独立拟合坐标标准化统计量，且成对距离矩阵在全部候选 $\sigma$ 间复用）；
3. 回退至固定 `--spread`（默认 `0.01`）。

`legacy` 选定最优 $\sigma$ 后，使用该模式的全量参考样本重新构建最终参考库（独立验证集绝不并入参考库）。默认交叉验证按固定随机种子随机分折，未按时间戳或航段隔离相邻窗口，因此随机 CV 指标仅用于内部带宽优选，不能替代跨时段或跨航迹的泛化评估。导出的参考库 `.pt` 产物强制绑定 `artifact_type`、`model_name`、`method`、预处理统计量与物理轴签名 `input_signature`（实验包 `pack` 身份由上层工作流 manifest 记录与校验）。

专题02 `review_20261109` 显式启用 `periodic_blocked`，并与神经网络固定相同 `val_fraction/val_gap_s`。历史专题03的GRNN随机CV及参考库范围保持原记录，不能将新模式用于重新解释旧结果。
