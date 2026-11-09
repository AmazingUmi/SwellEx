# 论文核心模块与必要适配

这些模块保留旧神经架构，不替换其注册名或历史结果。接入普通回归目录的ACA/LD/MTCL模块只支持SCM所属数据集；ACA实际消费同一原始时间窗另外生成的原生双特征，不从SCM合成。Niu2019则使用独立MAG分类协议。原文核对见[神经方法审计](../../../../doc/report/02-academic-baselines-comparison-report.md#22-神经方法原文与共享组件逐项核对)与[经典方法审计](../../../../doc/report/02-academic-baselines-comparison-report.md#21-经典学习与物理方法原文逐项核对)。

后续新增 `aca_author.AcaAuthorNet` 与 `conformer_032.Conformer032` 是作者固定历史源码的完整网络候选，独立使用21阵元/210对、75帧、64 Mel/lag输入，参数40,502,545。它以独立 `ACA_Author` / `scm_aca_author_range` 接入公共训练，配置在无torch依赖的 `author_configs.py`；不能把 `ACA_Paper` 的既有结果归给它。完整网络与特征的数值对照、仍缺的定稿训练/迁移材料见[完整方法补齐清单](../../../../doc/report/02-academic-baselines-comparison-report.md#63-完整方法材料s59时间通道审计与仿真迁移门禁)。

| 注册类 / 配置 | 输入 | 完整训练目标与当前身份 |
|---|---|---|
| `aca.AcaPaperNet` / `configs.AcaPaperConfig` | `{'log_mel':[B,4,64,T], 'gcc_phat':[B,6,129,T]}` | 物理 km 空间 MSE；原生特征、论文能量 AGC、双分支 ResNet/Conformer 与可学习2×2混合；层宽与共享位置明确适配，非原40.5M网络精确复现 |
| `ld.LabelDistributionCNN` / `configs.LabelDistributionConfig` | `{'features':[B,2,P,F], 'sample_id':[B]}` | soft CE、物理40m高斯标签、条件epoch标签更新、argmax读出；缺仿真预训练时仅from-scratch消融，不称LD-TL |
| `mtcl.MtclPaperNet` / `configs.MtclPaperConfig` | `[B,2,P,F]` 或显式双域字典 | 标准ResNet18、双测距头、Siamese margin；默认`single_domain_range_ablation`，同域双MSE+仅距离正负配对，不具备原文跨环境/深度对齐含义 |

## 运行时协议

- 三模型 `forward` 返回归一化 `[B,1]`；`forward_with_aux` 返回 `(pred,aux)`。
- 新训练必须调用 `configure_training(train_labels,y_mean,y_std,train_indices=...)`，标签与统计仅来自有效训练子集。`compute_loss(aux,y_norm,y_km)` 是完整目标，应替换普通 SmoothL1，不再额外叠加。
- LD 的训练样本 ID 必须与 `train_indices` 一致。每个 epoch 完成调用一次 `on_epoch_end()`，只更新训练阶段累计的预测；验证不修改训练标签。类别数默认165，类别位置是在训练最小/最大距离间均匀放置的**适配**，不冒称原论文165个GPS距离类别。有效卷积和实部后虚部的序列排列也属于显式实现选择。
- LD `state_dict` 的 `_extra_state` 包含样本ID、真值、当前标签、当轮累计预测/计数及阶段信息。resume应直接加载，不重复初始化。推断加载包含类别网格的buffers，无需读取训练标签。
- ACA的配置`input_pairs/input_freq_bins`保留所属SCM物理形状，`mel_channels/gcc_channels`才是原生特征通道数。默认卷积宽度32/64/128，每分支3个残差块和时频2×2池化，两个Conformer；这些宽度、池化、混合位置与0.9/0.1初值是适配，不是论文披露参数。AGC原式分别作用于两路输入张量，以每样本全部非batch维的均方为能量；原文未精确界定能量聚合维，此处明确选定。
- MTCL主干始终为`torchvision.resnet18(weights=None)`，首层输入改成`2F`通道；没有ImageNet或未声明预训练。各任务3×3卷积通道默认64（原文未给具体通道）、FC256与输出1；默认margin1、距离邻域80m、深度邻域5m为预先固定**适配值**，不是论文报告值。单域消融在每批上三角不同样本对中按距离邻域抽取等量正负对；任一类别不存在则该批对比项为零，不补自对。

## 显式阶段与来源要求

LD和MTCL均提供`prepare_stage(stage,provenance)`。`finetune`必须先由运行时加载并验证权重，再传入`checkpoint_sha256`、`source_dataset_sha256`、`source_domain`、`pretraining_run_id`及`weights_loaded=True`。仅传此字典不是验证权重的替代品，核验职责属于运行时。没有源域数据/预训练产物就不运行或宣称该阶段。

LD的`simulation_pretrain`使用最近物理类别的one-hot CE；切换`finetune`后保留预训练类别网格，重新初始化实测训练标签状态。若标签超出类别范围直接拒绝，须显式设计类别头适配。原文未明确迁移冻结哪些层，本实现不擅自冻结。

MTCL的`simulation_pretrain`要求不同的标准/扰动数据摘要和环境扰动manifest；输入为`standard`、`perturbed`、`range_perturbed_km`、`depth_standard_m`、`depth_perturbed_m`。`compute_pair_loss`按距离和深度邻域的AND规则构造标签，完整目标为两路MSE加0.1 margin loss。外部配对数据加载器负责维持跨域正负比例；当前普通单域调度器不会替代它。`finetune`冻结ResNet18参数及BN统计，只训练实测回归分支。没有深度标签时完整双域损失直接拒绝；不会用接收阵元深度冒充声源深度。

完整两阶段由[`neural/transfer/`](../transfer/README.md)执行真实权重/源清单SHA核验、严格加载和目标新优化器。MTCL只更新显式S头、保留源均值/标准差；完整物理方案的邻域为原文30m/25m，区别于上文旧单域默认适配。公共`paper-study`采用独立冻结计划，分别记录原生LD、ACA、MTCL及统一Q；Q的LD使用独立0.5–10km源轴覆盖目标标签，不能截断原1–10km之外的标签。实际轮次、重建参数、门禁和结果见[完整方法记录](../../../../doc/report/02-academic-baselines-comparison-report.md#6-完整方法补齐独立运行与结果边界)。

`niu2019.py` 提供完整一维ResNet50与九网预测路由。输入为 `[B,1,F]` 单水听器归一化幅度谱，每网输出分类logits；最终粗类别的argmax选择独立细距离和深度网。它不适用上述归一化 `[B,1]` 回归及 `configure_training` 契约，也不注册为SCM模型。九网训练、全环境分区及最终实测评估由独立HDF5运行器处理，固定原文锚点与适配见[Niu2019方案](../../../remote_workflow/presets/academic_baselines/full_methods_20261109/niu2019/README.md)。

## 远端验证

本目录测试必须在`haiqin`冻结环境运行：

```bash
python -m unittest scripts.network_training.neural.paper_models.tests.test_paper_cores
```

测试要求CUDA，无CPU回退；覆盖AGC公式、SCM共轭重建、margin/位置AND规则、原生ACA输入及反传、LD跨epoch更新/验证隔离/checkpoint恢复和无来源迁移拒绝。测试文件存在不代表测试已经通过，实际结果以对应远端report为准。
