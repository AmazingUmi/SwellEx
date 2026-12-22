# `CPK-Net`（工程注册名 `complex_BridgeProtoNet`）架构参考论文索引

本目录存放项目最终架构 **`CPK-Net`**（*Complex Prototype-Kernel Network*，复值原型核网络；源码实现 [`complex_bridge_proto_net.py`](../../../scripts/network_training/neural/models/complex_bridge_proto_net.py)，基于退化基座 **`CPK-Base`** 与四项正交扩展机制 `URK` / `CIPK` / `GHLD` / `SC-BRN`，系统理论与白盒机理详见 [`doc/theory/README.md`](../../theory/README.md) 及 [源码与数据溯源表](../../theory/traceability.md)）所对应的核心参考论文索引。PDF 原文统一由 Zotero 管理（分类 `2026-UATL-CPK`，个别条目在其他分类），项目内不存放；文中 `zotero://` 链接在装有 Zotero 且文库含对应条目的设备上打开。

> [!NOTE]
> **架构原创性声明**：`CPK-Net`（`complex_BridgeProtoNet`）是面向 SWellEx-96 垂直线列阵（VLA）全密度跨 CPA 测距任务的**项目组合设计架构**，并非任何单一外部论文的 1:1 复现；物理组件命名反映工程建模动机，不构成未经跨海区/跨事件实验认证的物理不变量证明。

---

## 一、架构组件与参考论文逐项对照

| 学术架构组件（对应源码符号） | 核心机制与本项目适配 | 对应参考论文（含 Zotero 条目链接） |
|---|---|---|
| **双流深度–空间滞后表征前端**<br>`RbdDualStreamStem` / `ScmDualStreamStem`（[`heads.py`](../../../scripts/network_training/neural/models/heads.py#L176-L284)） | 将原始复声压 `RBD` / 上三角 `SCM` 映射为等分辨率深度偏移流（`5`/`4` 复通道）与 Toeplitz 空间滞后流（`2` 复通道：线性 + 保相平方根压缩），保留跨阵元相位差与受柱面扩展信噪比调制的非对角相干能量结构 | [Source localization in an ocean waveguide using supervised machine learning](zotero://select/library/items/8NBKKAEL)（Niu, Reeves, & Gerstoft, *JASA* 2017 `[2]`） |
| **多尺度复值残差编码器（MCRE）**<br>`ComplexConv2d`、`_BridgeComplexResBlock`（`3×3 + 1×5 + 1×1`）（[`complex_bridge_proto_net.py`](../../../scripts/network_training/neural/models/complex_bridge_proto_net.py#L203-L272)） | 在复域执行实虚分割复卷积（$(W_r + \mathrm{j} W_i)(x_r + \mathrm{j} x_i)$），保持水声波导复相干耦合；三分支多尺度残差与 $1/\sqrt{3}$ 方差守恒合并提取局部与宽带干涉纹理 | [Deep Complex Networks](zotero://select/library/items/4DF7SUHZ)（Trabelsi et al., *ICLR* 2018）；水声复残差先行实践参见 [Yang et al., *JASA* 2025](zotero://select/library/items/BMF9KUCI)（ADCRN, `[27]`） |
| **保相复激活函数**<br>`ComplexModReLU`（[`heads.py`](../../../scripts/network_training/neural/models/heads.py#L108-L119)） | 仅对复模长施加可学习阈值 ReLU 门控 $\operatorname{ReLU}(\|z\|_\varepsilon + b)/(\|z\|_\varepsilon + \varepsilon)$，严格保留复特征相位角不变 | [Unitary Evolution Recurrent Neural Networks](zotero://select/library/items/MDCE5L29)（Arjovsky, Shah, & Bengio, *ICML* 2016） |
| **保相频谱包络增广（PP-SEA）**<br>`_PhasePreservingFilterMix`（[`complex_bridge_proto_net.py`](../../../scripts/network_training/neural/models/complex_bridge_proto_net.py#L55-L120)） | 借鉴 FilterAugment 的分段线性频带加权与 MixStyle / Freq-MixStyle 的频轴包络统计混合，仅构造实值正包络增益 $g(f) \in [0.35, 2.85]$ 乘以双流复张量，零相位畸变 | [FilterAugment An Acoustic Environmental Data Augmentation Method](zotero://select/library/items/N5KVN4M2)（Nam, Kim, & Park, *ICASSP* 2022）；<br>[Domain Generalization with MixStyle](zotero://select/library/items/CLPSUYKT)（Zhou et al., *ICLR* 2021）；<br>[Domain Generalization with Relaxed Instance Frequency-wise Normalization for Multi-device Acoustic Scene Classification](zotero://select/library/items/JC3DZMEW)（Kim et al., *Interspeech* 2022） |
| **全频分辨率无位置编码 Conformer**<br>`_StriationConformerBlock`（[`complex_bridge_proto_net.py`](../../../scripts/network_training/neural/models/complex_bridge_proto_net.py#L275-L350)） | 单层 Macaron-FFN + 4 头自注意力 + 深度可分离一维卷积（`GroupNorm` 替代 `BatchNorm`）；从下采样前双流首阶段拼接复特征 `z_early` 提取 7 组跨频共轭干涉统计，不加位置编码避免频偏过拟合 | [Conformer Convolution-augmented Transformer for Speech Recognition](zotero://select/library/items/QTSQJCGM)（Gulati et al., *Interspeech* 2020）；<br>[Adaptive control attention network for underwater acoustic localization and domain adaptation](zotero://select/library/items/2EB85ITG)（Vo et al., *EUSIPCO* 2025 `[25]`）；<br>水声线谱增强与多径到达角 Transformer 参见 [Yan et al., *JASA* 2026](zotero://select/library/items/6RHXNG43)（`[34]`） |
| **扩展机制 `CIPK`：评估期幂律对比度校准与跨频干涉乘积核**<br>`use_striation_product`（`_coherence_indicators`, `_encode_striation`, `_encode_stream_pass`） | 从前端滞后流第 0 复通道提取无梯度三维相干描述符 $\mathbf{c}_{\mathrm{ind}}$；在双流末阶段池化向量 $\mathbf{h}$ 上施加抗 `LayerNorm` 抵消的评估期相干阻尼幂律校准；从双流首阶段全频复特征 `z_early` 编码单位球面跨频嵌入 $\mathbf{s} \in \mathbb{S}^{47}$，并在对数核空间以相干门控 $\psi(\mathbf{c}_{\mathrm{ind}})$ 与主干方向核构成球面余弦（vMF）专家乘积核 | [Navigation in shallow water using passive acoustic ranging](zotero://select/library/items/NNK4ISH8)（Jang & Meyer, *FUSION* 2023 `[18]`）；<br>[Adaptive control attention network for underwater acoustic localization and domain adaptation](zotero://select/library/items/2EB85ITG)（Vo et al., *EUSIPCO* 2025 `[25]`）；<br>无模型声场差分参照 [Rakotonarivo & Kuperman, *JASA* 2012](zotero://select/library/items/G8VIQ82L)（`[11]`） |
| **基座情景原型记忆库 + 扩展机制 `URK` 无增广原型同步与径向幅值核**<br>`CPK-Base` 原型核 + `use_radial_clean`（[`complex_bridge_proto_net.py`](../../../scripts/network_training/neural/models/complex_bridge_proto_net.py#L619-L669)） | 仅由训练分区构建样本级轮末 EMA 支持原型记忆库（训练期 `75%` 子采样 + LOO 自屏蔽，评估只读）；`URK` 通过统计隔离的无增广前向刷新干净原型，并在对数核空间附加截断平方径向特征幅值惩罚与局部幅值差残差 | [Prototypical Networks for Few-shot Learning](zotero://select/library/items/LENBIZPP)（Snell, Swersky, & Zemel, *NeurIPS* 2017）；<br>[Matching Networks for One Shot Learning](zotero://select/library/items/BHGNDHRQ)（Vinyals et al., *NeurIPS* 2016）；<br>经典核回归：Nadaraya (1964) / [Watson (1964)](zotero://select/library/items/PRVADXKL) |
| **批内无尺度连续排序对比损失（RnC）**<br>`_inbatch_rnc_loss`（[`complex_bridge_proto_net.py`](../../../scripts/network_training/neural/models/complex_bridge_proto_net.py#L1225-L1243)） | 在批内依据连续物理距离排序（$|r_i - r_k| \ge |r_i - r_j| - 10^{-6}$）构造无物理带宽超参的 listwise 对比正则，促使单位球面嵌入流形按距离单调保序 | [Rank-N-Contrast Learning Continuous Representations for Regression](zotero://select/library/items/KKRI5W8Y)（Zha et al., *NeurIPS* 2023）；<br>[MTCL-Net A multi-task contrastive learning network for underwater acoustic source ranging](zotero://select/library/items/3L83PWT3)（Zhao et al., *Remote Sensing* 2026 `[35]`） |
| **扩展机制 `GHLD`：样本量与核置信度双门控混合标签分布读出**<br>`GaussianLabelDistributionHead`、`use_hybrid_ld_readout`（[`heads.py`](../../../scripts/network_training/neural/models/heads.py#L352-L400)） | 基于仅由训练窗总数确定的**确定性训练样本量先验 $\rho_{\mathrm{sup}}(N_{\mathrm{tr}})$**（$N_{\mathrm{tr}} \le 85$ 归零）、直通梯度缩放与 5 维核置信度门控，将 $K=64$ 标准化高斯锚点连续期望读出与原型核读出凸组合融合 | [Label Distribution Learning](zotero://select/library/items/FSQABNLF)（Geng, *IEEE TKDE* 2016）；<br>[Label distribution-guided transfer learning for underwater source localization](zotero://select/library/items/DKJD5TP3)（Ge et al., *JASA* 2022 `[31]`） |
| **扩展机制 `SC-BRN`：实虚解耦批重归一化**<br>`_RealBatchRenorm2d` / `_ComplexBatchRenorm2d`、`use_batch_renorm`（[`complex_bridge_proto_net.py`](../../../scripts/network_training/neural/models/complex_bridge_proto_net.py#L122-L201)） | 对实部/虚部分别独立施加 200 步线性预热截断界 $(r_{\max}\in[1, 1.5], d_{\max}\in[0, 0.5])$ 的批重归一化（零额外参数，显式区分于 $2\times 2$ 复协方差白化），抑制小批与尾批统计漂移 | [Batch Renormalization Towards Reducing Minibatch Dependence in Batch-Normalized Models](zotero://select/library/items/AQGHTG9A)（Ioffe, *NeurIPS* 2017） |

---

## 二、已收录原文的 20 篇清单

### 2.1 水声测距与领域基础文献（5 篇，其中 4 篇也见于上级汇编的已收集原文表）

1. [Source localization in an ocean waveguide using supervised machine learning](zotero://select/library/items/8NBKKAEL) — Niu, Reeves, & Gerstoft (*JASA*, 2017, `[2]`)
2. [Label distribution-guided transfer learning for underwater source localization](zotero://select/library/items/DKJD5TP3) — Ge, Bai, Li, Zhu, & Yin (*JASA*, 2022, `[31]`)
3. [Navigation in shallow water using passive acoustic ranging](zotero://select/library/items/NNK4ISH8) — Jang & Meyer (*FUSION*, 2023, `arXiv:2306.06426`, `[18]`)
4. [Adaptive control attention network for underwater acoustic localization and domain adaptation](zotero://select/library/items/2EB85ITG) — Vo, Woods, Chowdhury, & Han (*EUSIPCO*, 2025, `arXiv:2506.17409`, `[25]`)
5. [MTCL-Net A multi-task contrastive learning network for underwater acoustic source ranging](zotero://select/library/items/3L83PWT3) — Zhao, Qin, Ma, Lan, Liu, & Pang (*Remote Sensing*, 2026, 18(9), 1343, `[35]`)

### 2.2 深度学习、复数网络、小样本度量与规范化方法论核心文献（11 篇，均来自 arXiv 开放获取版本）

6. [Label Distribution Learning](zotero://select/library/items/FSQABNLF) — Geng (*IEEE TKDE*, 2016, `arXiv:1408.6027`)
7. [Unitary Evolution Recurrent Neural Networks](zotero://select/library/items/MDCE5L29) — Arjovsky, Shah, & Bengio (*ICML*, 2016, `arXiv:1511.06464`) — `modReLU`
8. [Matching Networks for One Shot Learning](zotero://select/library/items/BHGNDHRQ) — Vinyals, Blundell, Lillicrap, Kavukcuoglu, & Wierstra (*NeurIPS*, 2016, `arXiv:1606.04080`)
9. [Batch Renormalization Towards Reducing Minibatch Dependence in Batch-Normalized Models](zotero://select/library/items/AQGHTG9A) — Ioffe (*NeurIPS*, 2017, `arXiv:1702.03275`)
10. [Prototypical Networks for Few-shot Learning](zotero://select/library/items/LENBIZPP) — Snell, Swersky, & Zemel (*NeurIPS*, 2017, `arXiv:1703.05175`)
11. [Deep Complex Networks](zotero://select/library/items/4DF7SUHZ) — Trabelsi, Bilaniuk, Zhang, Serdyuk, Subramanian, Santos, Mehri, Rostamzadeh, Bengio, & Pal (*ICLR*, 2018, `arXiv:1705.09792`)
12. [Conformer Convolution-augmented Transformer for Speech Recognition](zotero://select/library/items/QTSQJCGM) — Gulati, Qin, Chiu, Parmar, Zhang, Yu, Han, Wang, Zhang, Wu, & Pang (*Interspeech*, 2020, `arXiv:2005.08100`)
13. [Domain Generalization with MixStyle](zotero://select/library/items/CLPSUYKT) — Zhou, Yang, Qiao, & Xiang (*ICLR*, 2021, `arXiv:2104.02008`)
14. [FilterAugment An Acoustic Environmental Data Augmentation Method](zotero://select/library/items/N5KVN4M2) — Nam, Kim, & Park (*ICASSP*, 2022, `arXiv:2110.03282`)
15. [Domain Generalization with Relaxed Instance Frequency-wise Normalization for Multi-device Acoustic Scene Classification](zotero://select/library/items/JC3DZMEW) — Kim, Yang, Kim, Park, Lee, & Chang (*Interspeech*, 2022, `arXiv:2206.12513`)
16. [Rank-N-Contrast Learning Continuous Representations for Regression](zotero://select/library/items/KKRI5W8Y) — Zha, Cao, Son, Yang, & Katabi (*NeurIPS*, 2023, `arXiv:2210.01189`)

### 2.3 期刊与经典统计文献（4 篇）

17. [Underwater source localization via active deep complex residual network in a shallow-water waveguide](zotero://select/library/items/BMF9KUCI) — Yang, Wu, Jiang, & Duan (*JASA*, 2025, `[27]`)
18. [Fusing line spectrum enhancement, physics-informed features, and data-driven models Underwater weak acoustic source ranging using deep learning](zotero://select/library/items/6RHXNG43) — Yan et al. (*JASA*, 2026, `[34]`)
19. [Model-independent range localization of a moving source in shallow water](zotero://select/library/items/G8VIQ82L) — Rakotonarivo & Kuperman (*JASA*, 2012, `[11]`，HAL 作者稿)
20. [Smooth Regression Analysis](zotero://select/library/items/PRVADXKL) — Watson (*Sankhyā Ser. A*, 1964)

### 2.4 未收录 PDF 的补充参照

- **Nadaraya–Watson 核平滑回归**: Nadaraya, E. A. (1964), *Theory of Probability & Its Applications*, 9(1), 141–142.
