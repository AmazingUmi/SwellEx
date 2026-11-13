# `complex_BridgeProtoNet` 最终网络架构参考论文索引

本目录存放项目最终 SOTA 架构 [`complex_BridgeProtoNet`](../../../scripts/network_training/neural/models/complex_bridge_proto_net.py)（基于 `Bridge A` 小样本原型核主干与专题 06 四项正交机制，详见[专题 06 报告](../../report/06-bridge-proto-sota-report.md#3-bridgeprotonet-架构设计与数学形式化)）所对应的核心参考论文原文（本地 PDF 由 Git 忽略，仅跟踪本索引文档）。

> [!NOTE]
> **架构原创性声明**：`complex_BridgeProtoNet` 是面向 SwellEx-96 垂直线列阵（VLA）小样本跨 CPA 测距任务的**项目组合设计架构**，并非任何单一外部论文的 1:1 复现；物理组件命名反映工程设计动机，不构成未经额外实验认证的跨环境物理不变性证明。

---

## 一、架构组件与参考论文逐项对照

| 架构层次 / 源码符号 | 核心机制与本项目适配 | 对应参考论文（含本地 PDF 链接） |
|---|---|---|
| **前级物理索引与 SCM 表征**<br>`RbdDualStreamStem` / `ScmDualStreamStem`（[`heads.py`](../../../scripts/network_training/neural/models/heads.py#L176-L284)） | 将原始复声压 `RBD` / 上三角 `SCM` 映射为等分辨率 `(depth, freq)` 与空间滞后 Toeplitz `(lag, freq)` 双流复张量，保留跨阵元相位差与模态干涉结构 | [Source localization in an ocean waveguide using supervised machine learning](<Source localization in an ocean waveguide using supervised machine learning.pdf>)（Niu, Reeves, & Gerstoft, *JASA* 2017 `[2]`） |
| **复值多尺度残差主干**<br>`ComplexConv2d`、`_BridgeComplexResBlock`（`3×3 + 1×5 + 1×1`）（[`complex_bridge_proto_net.py`](../../../scripts/network_training/neural/models/complex_bridge_proto_net.py#L203-L272)） | 在复域直接执行复卷积（$(W_r + j W_i)(x_r + j x_i)$），保持水声波导复相干耦合；深度×频率多尺度残差分支提取宽带与局部干涉纹理 | [Deep Complex Networks](<Deep Complex Networks.pdf>)（Trabelsi et al., *ICLR* 2018）；水声复残差先行实践参见 Yang et al., *JASA* 2025（ADCRN, `[27]`，付费出版物未附本地 PDF） |
| **保相复激活函数**<br>`ComplexModReLU`（[`heads.py`](../../../scripts/network_training/neural/models/heads.py#L108-L119)） | 仅对复模长施加可学习阈值 ReLU 门控 $\operatorname{ReLU}(\|z\| + b)/\|z\|$，严格保留复特征相位角不变 | [Unitary Evolution Recurrent Neural Networks](<Unitary Evolution Recurrent Neural Networks.pdf>)（Arjovsky, Shah, & Bengio, *ICML* 2016） |
| **保相频带包络混合增广**<br>`_PhasePreservingFilterMix`（[`complex_bridge_proto_net.py`](../../../scripts/network_training/neural/models/complex_bridge_proto_net.py#L55-L120)） | 借鉴 FilterAugment 的分段随机频带加权与 MixStyle / Freq-MixStyle 的跨域统计混合，但仅构造实值正包络增益 $g(f)$ 乘以双流复张量，零相位畸变 | [FilterAugment An Acoustic Environmental Data Augmentation Method](<FilterAugment An Acoustic Environmental Data Augmentation Method.pdf>)（Nam, Kim, & Park, *ICASSP* 2022）；<br>[Domain Generalization with MixStyle](<Domain Generalization with MixStyle.pdf>)（Zhou et al., *ICLR* 2021）；<br>[Domain Generalization with Relaxed Instance Frequency-wise Normalization for Multi-device Acoustic Scene Classification](<Domain Generalization with Relaxed Instance Frequency-wise Normalization for Multi-device Acoustic Scene Classification.pdf>)（Kim et al., *Interspeech* 2022） |
| **去位置编码频空条纹 Conformer**<br>`_StriationConformerBlock`（[`complex_bridge_proto_net.py`](../../../scripts/network_training/neural/models/complex_bridge_proto_net.py#L275-L350)） | Macaron-FFN + 多头自注意力（MHSA）+ 深度可分离 `Conv1d`（`GroupNorm` + `SiLU`）；沿用频域条纹局部导数与全局跨频带关联，不加绝对位置编码以避免跨频段偏移过拟合 | [Conformer Convolution-augmented Transformer for Speech Recognition](<Conformer Convolution-augmented Transformer for Speech Recognition.pdf>)（Gulati et al., *Interspeech* 2020）；<br>[Adaptive control attention network for underwater acoustic localization and domain adaptation](<Adaptive control attention network for underwater acoustic localization and domain adaptation.pdf>)（Vo et al., *EUSIPCO* 2025 `[25]`）；<br>水声宽带物理+Transformer 参见 Yan et al., *JASA* 2026（`[34]`，付费出版物未附本地 PDF） |
| **相干度保护幂律对比度校准 & 条纹乘积核**<br>`use_striation_product`（`ρ_coh`, `γ`, `k_str`） | 受浅海波导干涉条纹测距物理与 `ACA-Net` 能量增益控制启发，在 `lag_backbone` 中段提取相干度门控幂律校准与条纹表征，并以缩放高斯乘积核耦合主干特征与条纹特征 | [Navigation in shallow water using passive acoustic ranging](<Navigation in shallow water using passive acoustic ranging.pdf>)（Jang & Meyer, *FUSION* 2023 `[18]`）；<br>[Adaptive control attention network for underwater acoustic localization and domain adaptation](<Adaptive control attention network for underwater acoustic localization and domain adaptation.pdf>)（Vo et al., *EUSIPCO* 2025 `[25]`）；<br>无模型声场差分参照 Rakotonarivo & Kuperman, *JASA* 2012（`[11]`，付费出版物） |
| **干净支持集原型记忆库 + 径向声压核读出**<br>`Bridge A` 原型核 + `use_radial_clean`（[`complex_bridge_proto_net.py`](../../../scripts/network_training/neural/models/complex_bridge_proto_net.py#L619-L670)） | 基于无增广干净样本维护训练集原型记忆库（LOO 留一查询、验证/测试只读），以余弦相似度 + 径向幅度通道做可微 Nadaraya-Watson 核注意力回归与局部残差精修 | [Prototypical Networks for Few-shot Learning](<Prototypical Networks for Few-shot Learning.pdf>)（Snell, Swersky, & Zemel, *NeurIPS* 2017）；<br>[Matching Networks for One Shot Learning](<Matching Networks for One Shot Learning.pdf>)（Vinyals et al., *NeurIPS* 2016）；<br>经典核回归：Nadaraya (1964) / Watson (1964) |
| **无尺度连续排序对比损失**<br>`_inbatch_rnc_loss` | 在批内依据连续物理距离排序（$\|y_i - y_j\|$）构造回归对比锚点，促使嵌入流形严格保序、抑制稀疏锚点外推塌缩；本仓库中结合 `MTCL-Net` 距离对比动机做了回归适配 | [Rank-N-Contrast Learning Continuous Representations for Regression](<Rank-N-Contrast Learning Continuous Representations for Regression.pdf>)（Zha et al., *NeurIPS* 2023）；<br>[MTCL-Net A multi-task contrastive learning network for underwater acoustic source ranging](<MTCL-Net A multi-task contrastive learning network for underwater acoustic source ranging.pdf>)（Zhao et al., *Remote Sensing* 2026 `[35]`） |
| **支持集密度与核置信门控混合 `LD` 读出**<br>`GaussianLabelDistributionHead`、`use_hybrid_ld_readout`（[`heads.py`](../../../scripts/network_training/neural/models/heads.py#L352-L400)） | 将 64 锚点离散高斯软标签分布期望值 $\hat{y}_{\mathrm{LD}}$ 与非参数原型核读出 $\hat{y}_{\mathrm{proto}}$ 通过局部支持密度 $c_{\mathrm{sup}}$ 和核置信度门控融合，降低稀疏区域外推方差 | [Label Distribution Learning](<Label Distribution Learning.pdf>)（Geng, *IEEE TKDE* 2016）；<br>[Label distribution-guided transfer learning for underwater source localization](<Label distribution-guided transfer learning for underwater source localization.pdf>)（Ge et al., *JASA* 2022 `[31]`） |
| **尾批次稳健复值批重归一化**<br>`_RealBatchRenorm2d` / `_ComplexBatchRenorm2d`、`use_batch_renorm`（[`complex_bridge_proto_net.py`](../../../scripts/network_training/neural/models/complex_bridge_proto_net.py#L122-L200)） | 对实部/虚部分别引入 200-step 渐进预热上限 $r \in [1/r_{\max}, r_{\max}], d \in [-d_{\max}, d_{\max}]$ 的 Batch Renormalization（零额外可训练参数），消除小样本稀疏尾批次引起的推理方差漂移 | [Batch Renormalization Towards Reducing Minibatch Dependence in Batch-Normalized Models](<Batch Renormalization Towards Reducing Minibatch Dependence in Batch-Normalized Models.pdf>)（Ioffe, *NeurIPS* 2017） |

---

## 二、本目录已收集的 16 篇本地 PDF 清单

### 2.1 水声测距与领域基础文献（5 篇，其中 4 篇同步来自 `selected_papers/`）

1. [Source localization in an ocean waveguide using supervised machine learning.pdf](<Source localization in an ocean waveguide using supervised machine learning.pdf>) — Niu, Reeves, & Gerstoft (*JASA*, 2017, `[2]`)
2. [Label distribution-guided transfer learning for underwater source localization.pdf](<Label distribution-guided transfer learning for underwater source localization.pdf>) — Ge, Bai, Li, Zhu, & Yin (*JASA*, 2022, `[31]`)
3. [Navigation in shallow water using passive acoustic ranging.pdf](<Navigation in shallow water using passive acoustic ranging.pdf>) — Jang & Meyer (*FUSION*, 2023, `arXiv:2306.06426`, `[18]`)
4. [Adaptive control attention network for underwater acoustic localization and domain adaptation.pdf](<Adaptive control attention network for underwater acoustic localization and domain adaptation.pdf>) — Vo, Woods, Chowdhury, & Han (*EUSIPCO*, 2025, `arXiv:2506.17409`, `[25]`)
5. [MTCL-Net A multi-task contrastive learning network for underwater acoustic source ranging.pdf](<MTCL-Net A multi-task contrastive learning network for underwater acoustic source ranging.pdf>) — Zhao, Qin, Ma, Lan, & Pang (*Remote Sensing*, 2026, `[35]`)

### 2.2 深度学习、复数网络、小样本度量与规范化方法论核心文献（11 篇，均来自 arXiv 开放获取版本）

6. [Label Distribution Learning.pdf](<Label Distribution Learning.pdf>) — Geng (*IEEE TKDE*, 2016, `arXiv:1408.6027`)
7. [Unitary Evolution Recurrent Neural Networks.pdf](<Unitary Evolution Recurrent Neural Networks.pdf>) — Arjovsky, Shah, & Bengio (*ICML*, 2016, `arXiv:1511.06464`) — `modReLU`
8. [Matching Networks for One Shot Learning.pdf](<Matching Networks for One Shot Learning.pdf>) — Vinyals, Blundell, Lillicrap, Kavukcuoglu, & Wierstra (*NeurIPS*, 2016, `arXiv:1606.04080`)
9. [Batch Renormalization Towards Reducing Minibatch Dependence in Batch-Normalized Models.pdf](<Batch Renormalization Towards Reducing Minibatch Dependence in Batch-Normalized Models.pdf>) — Ioffe (*NeurIPS*, 2017, `arXiv:1702.03275`)
10. [Prototypical Networks for Few-shot Learning.pdf](<Prototypical Networks for Few-shot Learning.pdf>) — Snell, Swersky, & Zemel (*NeurIPS*, 2017, `arXiv:1703.05175`)
11. [Deep Complex Networks.pdf](<Deep Complex Networks.pdf>) — Trabelsi, Bilaniuk, Zhang, Serdyuk, Subramanian, Santos, Mehri, Rostamzadeh, Bengio, & Pal (*ICLR*, 2018, `arXiv:1705.09792`)
12. [Conformer Convolution-augmented Transformer for Speech Recognition.pdf](<Conformer Convolution-augmented Transformer for Speech Recognition.pdf>) — Gulati, Qin, Chiu, Parmar, Zhang, Yu, Han, Wang, Zhang, Wu, & Pang (*Interspeech*, 2020, `arXiv:2005.08100`)
13. [Domain Generalization with MixStyle.pdf](<Domain Generalization with MixStyle.pdf>) — Zhou, Yang, Qiao, & Xiang (*ICLR*, 2021, `arXiv:2104.02008`)
14. [FilterAugment An Acoustic Environmental Data Augmentation Method.pdf](<FilterAugment An Acoustic Environmental Data Augmentation Method.pdf>) — Nam, Kim, & Park (*ICASSP*, 2022, `arXiv:2110.03282`)
15. [Domain Generalization with Relaxed Instance Frequency-wise Normalization for Multi-device Acoustic Scene Classification.pdf](<Domain Generalization with Relaxed Instance Frequency-wise Normalization for Multi-device Acoustic Scene Classification.pdf>) — Kim, Yang, Kim, & Chang (*Interspeech*, 2022, `arXiv:2206.12513`)
16. [Rank-N-Contrast Learning Continuous Representations for Regression.pdf](<Rank-N-Contrast Learning Continuous Representations for Regression.pdf>) — Zha, Cao, Son, Yang, & Katabi (*NeurIPS*, 2023, `arXiv:2210.01189`)

### 2.3 未附本地 PDF 的补充参照（出版物受限或经典统计文献）

- **ADCRN** (`[27]`): Yang, L., Wu, Z., Jiang, L., & Duan, Y. (2025). Underwater source localization via active deep complex residual network in a shallow-water waveguide. *JASA*, 158(4), 3017–3035. DOI: `10.1121/10.0039579`
- **LSE + Transformer** (`[34]`): Yan, Z., Zhang, X., Luo, Z., Shen, T., Li, X., Tang, J., & Li, Z. (2026). Fusing line spectrum enhancement, physics-informed features, and data-driven models: Underwater weak acoustic source ranging using deep learning. *JASA*, 160(2), 1314–1327. DOI: `10.1121/10.0044566`
- **无模型声场差分** (`[11]`): Rakotonarivo, S. T., & Kuperman, W. A. (2012). Model-independent range localization of a moving source in shallow water. *JASA*, 132(4), 2218–2223.
- **Nadaraya–Watson 核平滑回归**: Nadaraya, E. A. (1964), *Theory of Probability & Its Applications*, 9(1), 141–142; Watson, G. S. (1964), *Sankhyā*, Series A, 26(4), 359–372.
