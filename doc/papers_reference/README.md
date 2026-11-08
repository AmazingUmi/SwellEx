# SWellEx-96 声源定位与测距参考文献汇编与技术路线总结

本文档与配套汇总表 [`papers.xlsx`](papers.xlsx) 按统一编号顺序（`[1]`–`[35]`）同步维护：在原 28 篇核心文献（`[1]`–`[28]`）逐篇核查勘误的基础上，增补 7 篇 2017–2026 年高相关水声测距代表作（`[29]`–`[35]`），系统整理各文献的规范引文、核心方法、实验范式、宣称定位精度与五大技术路线演进规律，并与本仓库 [`project-progress.md`](../project-progress.md)、[`01-scm-multisnapshot-report.md`](../report/01-scm-multisnapshot-report.md) 及 [`02-academic-baselines-comparison-report.md`](../report/02-academic-baselines-comparison-report.md) 中的同协议实测结果进行坐标对齐。

## 本地已收集原文

[`selected_papers/`](selected_papers/) 为本地论文资料目录，由 Git 忽略，PDF 不随仓库提交；克隆仓库后需自行补齐，以下链接在原文文件就位后可用。目前已收集 9 份 PDF，文献编号沿用下文。**已收集原文不代表已完成原论文方法的忠实复现。**

| 文献编号 | 本地原文 | 对应方法或参照方向 |
|---|---|---|
| `[1]` | [Range-dependent matched-field inversion of SWellEX-96 data using the downhill simplex algorithm](<selected_papers/Range-dependent matched-field inversion of SWellEX-96 data using the downhill simplex algorithm.pdf>) | 距离相关匹配场反演（MFI） |
| `[2]` | [Source localization in an ocean waveguide using supervised machine learning](<selected_papers/Source localization in an ocean waveguide using supervised machine learning.pdf>) | SCM 监督学习；`niu_Classifier` 方法参照 |
| `[4]` | [Underwater acoustic source localization using generalized regression neural network](<selected_papers/Underwater acoustic source localization using generalized regression neural network.pdf>) | `GRNN` |
| `[7]` | [Deep-learning source localization using multi-frequency magnitude-only data](<selected_papers/Deep-learning source localization using multi-frequency magnitude-only data.pdf>) | 多频幅度谱与 ResNet50 测距 |
| `[21]` | [Source range estimation using linear frequency-difference matched field processing in a shallow water waveguide](<selected_papers/Source range estimation using linear frequency-difference matched field processing in a shallow water waveguide.pdf>) | 线性频差匹配场（`LFDMFP`） |
| `[25]` | [Adaptive control attention network for underwater acoustic localization and domain adaptation](<selected_papers/Adaptive control attention network for underwater acoustic localization and domain adaptation.pdf>) | ACA-Net；`aca_ResConformer` 方法参照 |
| `[29]` | [Multi-frequency sparse Bayesian learning for robust matched field processing](<selected_papers/Multi-frequency sparse Bayesian learning for robust matched field processing.pdf>) | 多频稀疏贝叶斯学习（SBL）匹配场 |
| `[31]` | [Label distribution-guided transfer learning for underwater source localization](<selected_papers/Label distribution-guided transfer learning for underwater source localization.pdf>) | 标签分布引导迁移学习；LD 读出头方法参照 |
| `[35]` | [MTCL-Net: A multi-task contrastive learning network for underwater acoustic source ranging](<selected_papers/MTCL-Net A multi-task contrastive learning network for underwater acoustic source ranging.pdf>) | MTCL-Net；`mtcl_Net` 方法参照 |

## 表格核查与勘误记录

经逐篇核对原始出版物、DOI 与预印本记录，已在本文档与 [`papers.xlsx`](papers.xlsx)（共 35 条记录）中同步完成以下补全与修正：

1. **列错位修正**：原表第 `21`、`25`、`26` 条记录缺独立年份单元格（年份并入“文献”或会议/期刊列），导致后续 `C–E` 列整体左移、`F` 列置空；本文已恢复正确字段映射并补齐正式发表信息（`[21]` *Remote Sensing* 2024, 16(18), 3529；`[25]` *EUSIPCO* 2025, pp. 236–240；`[26]` *IEEE JOE* 2026, 51(2), 1534–1549）。
2. **残缺/简写题名与出版物核准**：
   - 补全原表截断或简写题名：`[6]`（补齐副标题 *...Exploiting Subarray Beamforming and Deep Neural Networks*）、`[9]`（补齐末尾 *by Deep Learning*）、`[13]`（原表简写题名核准为 *Applied Acoustics* 2022, 194, 108812 正式题名 *...of shallow water acoustic source with single hydrophone based on hierarchical grid histogram filtering*）、`[25]`（正式题名为 *...for Underwater Acoustic Localization and Domain Adaptation*）、`[27]`（Yang et al., *JASA* 2025, 158(4), 3017–3035）与 `[28]`（Wang, Li, & Yang, *JASA Express Letters* 2026, 6(3), 034803）。
   - `[8]` 原表题名记作 *Synthetic Aperture Interferometry*，核实对应 Du, Liu, & Lü (2020) 在 *Applied Sciences*, 10(3), 1005 发表的单水听器合成孔径波束形成（*Synthetic Aperture Beamforming*）测距论文。
   - `[10]` 原表题名取自 arXiv 预印本，*JASA* 正式发表题名为 *Probabilistic focalization for shallow water localization*。
   - `[11]` 原表记作 `Conan et al. / 约 2021 前后 HAL`，经核查检索摘要系将两篇文献混引：题名与 SWellEx-96 `~20 m` 测距标准差实出自 **Rakotonarivo & Kuperman (2012, *JASA*, 132(4), 2218–2223)** 的无模型声场差分测距论文；而法国 HAL 库中的 **Ewen Conan (2017, IMT Atlantique, `tel-02015140`)** 博士论文研究水平阵超低频模态深度判别。下文以题名与精度对应的 Rakotonarivo & Kuperman (2012) 为主条目并附注说明。
   - `[18]` 原表仅注 `arXiv / 相关会议`，核实正式发表于 ***2023 26th International Conference on Information Fusion (FUSION)***（pp. 1–8，对应预印本 `arXiv:2306.06426`）。
   - `[19]` 原表题名简写为 *...of a moving sound source* 且期刊误记为 *Ocean Engineering*，核实正式发表于同属 Elsevier 海洋工程系列的 ***Applied Ocean Research***（Vol. 150, 104072, 2024；原刊英文题名印作 `...localization of using [sic] a multi-task learning model...`）。
3. **作者署名与姓名颠倒校正**：
   - `[14]` 原表据实验室主页记作 `Jenkins II`，*JASA* 正式署名为 `William F. Jenkins`（`Jenkins, W. F., Gerstoft, P., & Park, Y.`）。
   - `[20]` 原表沿用西文检索库误倒置第 1、3 位中国作者姓名的写法 `Zhen et al.`（`Zhen, L., Li, N., & Liu, Z.`），核实原刊署名为哈尔滨工程大学 **Li Zhen, Li Nansong, Zhang Liu**，规范引文修正为 `Li, Z., Li, N., & Zhang, L. (2024)`（附注原表 `Zhen et al.` 索引以便对照）。
   - `[23]` 原表记作 `Liu et al.`，核实仅两位作者（`Liu, J., & Li, S., 2025`）。
   - `[28]` 第二作者为 **Qiang Li**，规范引文为 `Wang, L., Li, Q., & Yang, Y. (2026)`。
   - 增补文献 `[32]` 核实为 **Yongsung Park** 独立作者（`Park, Y., 2025`），`[35]` 补齐第四作者 **Wenjian Lan**（`Lan, W.`）。
4. **海试数据集与 SWellEx-96 实测占比核实**：
   - `[2]`（Niu, Reeves, & Gerstoft, 2017）：海试数据为 **Noise09**（未使用 SWellEx-96），系水声 SCM 监督学习奠基文献。
   - `[7]`（Niu et al., 2019，原表备注待核实）：海试数据为**中国黄海单水听器实验**（未测试 SWellEx-96 实测航迹），系多频仅幅度 `ResNet50` 抗失配奠基文献。
   - `[21]`（Song et al., 2024，原表据检索页侧栏误注“关联 SWellEx-96 Event S5”）：核实全文两组海试数据集分别为**青岛崂山湾声传播实验**（平均相对误差 `2.2%`）与**中国南海声传播实验**（平均相对误差 `1.9%`），**均未使用 SWellEx-96 数据**；其线性频差匹配场方法（`LFDMFP`）已在本仓库 `base_pack` 中迁移至 SWellEx-96 Event S5 完成同协议评测。
   - 增补文献 `[34]`（Yan et al., 2026）：使用 **BELLHOP 仿真预训练 + 24 元阵浅海弱声源海试**（非 SWellEx-96），作为宽带物理特征融合与频域自注意力结构的方法学参照。

---

## 一、规范化参考文献列表

### 1.1 `papers.xlsx` 核心文献列表（`[1]`–`[28]`）

1. **[1]** Musil, M., Chapman, N. R., & Wilmut, M. J. (1999). Range-dependent matched-field inversion of SWellEX-96 data using the downhill simplex algorithm. *The Journal of the Acoustical Society of America (JASA)*, 106(6), 3270–3281.
2. **[2]** Niu, H., Reeves, E., & Gerstoft, P. (2017). Source localization in an ocean waveguide using supervised machine learning. *JASA*, 142(3), 1176–1188. *(实测为 Noise09；SCM 机器学习测距与本项目 `niu_Classifier` 基础文献)*
3. **[3]** Tollefsen, D., Gerstoft, P., & Hodgkiss, W. S. (2017). Multiple-array passive acoustic source localization in shallow water. *JASA*, 141(3), 1501–1513.
4. **[4]** Wang, Y., & Peng, H. (2018). Underwater acoustic source localization using generalized regression neural network. *JASA*, 143(4), 2321–2331. *(本项目独立 `GRNN` 路线直接理论来源)*
5. **[5]** Chi, J., Li, X., Wang, H., Gao, D., & Gerstoft, P. (2019). Sound source ranging using a feed-forward neural network trained with fitting-based early stopping. *JASA*, 146(3), EL258–EL264.
6. **[6]** Huang, Z., Xu, J., Gong, Z., Wang, H., & Yan, Y. (2019). Multiple source localization in a shallow water waveguide exploiting subarray beamforming and deep neural networks. *Sensors*, 19(21), 4768.
7. **[7]** Niu, H., Gong, Z., Ozanich, E., Gerstoft, P., Wang, H., & Li, Z. (2019). Deep-learning source localization using multi-frequency magnitude-only data. *JASA*, 146(1), 211–222. *(实测为中国黄海实验；`ResNet50` 幅度谱测距奠基文献)*
8. **[8]** Du, J.-Y., Liu, Z.-W., & Lü, L.-G. (2020). Range localization of a moving source based on synthetic aperture beamforming using a single hydrophone in shallow water. *Applied Sciences*, 10(3), 1005.
9. **[9]** Zhu, X., Dong, H., Salvo Rossi, P., & Landrø, M. (2021). Feature selection based on principal component regression for underwater source localization by deep learning. *Remote Sensing*, 13(8), 1486.
10. **[10]** Meyer, F., & Gemba, K. L. (2021). Probabilistic focalization for shallow water localization *(arXiv title: Acoustic source localization in shallow water: A probabilistic focalization approach)*. *JASA*, 150(2), 1057–1066.
11. **[11]** Rakotonarivo, S. T., & Kuperman, W. A. (2012). Model-independent range localization of a moving source in shallow water. *JASA*, 132(4), 2218–2223. *(附注：HAL 检索常关联 Conan, E., 2017, IMT Atlantique 博士论文 `tel-02015140` 关于 SWellEx-96 水平阵超低频深度判别研究)*
12. **[12]** Jin, P., Wang, B., Li, L., Chao, P., & Xie, F. (2022). Semi-supervised underwater acoustic source localization based on residual convolutional autoencoder. *EURASIP Journal on Advances in Signal Processing*, 2022(1), 107.
13. **[13]** Shi, H., Li, J., Chang, H., & Liu, L. (2022). Research on passive localization method of shallow water acoustic source with single hydrophone based on hierarchical grid histogram filtering. *Applied Acoustics*, 194, 108812.
14. **[14]** Jenkins, W. F., Gerstoft, P., & Park, Y. (2023). Bayesian optimization with Gaussian process surrogate model for source localization. *JASA*, 154(3), 1459–1470. *(原表据实验室主页记第一作者为 Jenkins II)*
15. **[15]** Zhu, F., Zheng, G., Guo, X., Wang, F., Du, S., & Bai, L. (2023). Tensor-based matched-field processing applied to the SWellEx-96 data. *Electronics Letters*, 59(22), e13039.
16. **[16]** Zhu, Q., Sun, C., & Li, M. (2023). Multifrequency matched-field source localization based on Wasserstein metric for probability measures. *JASA*, 154(5), 3062–3077.
17. **[17]** Li, L., Gong, F., & Liu, S. (2023). Semi-supervised learning method for source range estimation in shallow water. *Journal of Physics: Conference Series*, 2458, 012045.
18. **[18]** Jang, J., & Meyer, F. (2023). Navigation in shallow water using passive acoustic ranging. In *2023 26th International Conference on Information Fusion (FUSION)* (pp. 1–8). IEEE. *(arXiv:2306.06426)*
19. **[19]** He, J., Zhang, B., Liu, P., Li, X., Wang, L., & Tang, R. (2024). Effective underwater acoustic target passive localization of using [sic] a multi-task learning model with attention mechanism: Analysis and comparison under real sea trial datasets. *Applied Ocean Research*, 150, 104072.
20. **[20]** Li, Z., Li, N., & Zhang, L. (2024). BO-GRNN: Machine learning for underwater acoustic source localization. *Marine Geodesy*, 47(6), 574–605. *(原表随西文索引将姓氏与名字倒置记作 Zhen, L., Li, N., & Liu, Z.)*
21. **[21]** Song, P., Wang, H., Su, B., Wang, L., & Gao, W. (2024). Source range estimation using linear frequency-difference matched field processing in a shallow water waveguide. *Remote Sensing*, 16(18), 3529. *(实测为青岛崂山湾与南海海试；本项目 `LFDMFP` 处理器直接理论来源)*
22. **[22]** Sun, D., Fu, X., & Teng, T. (2024). A deep learning localization method for acoustic source via improved input features and network structure. *Remote Sensing*, 16(8), 1391.
23. **[23]** Liu, J., & Li, S. (2025). A passive time reversal method with a metamodel for underwater source localization. *Journal of Marine Science and Engineering (JMSE)*, 13(6), 1082.
24. **[24]** Zhang, M., Yu, S., Hu, Z., Xia, K., Wang, J., & Zhu, H. (2025). Sound source localization with sparse Bayesian-based feature matching via deep transfer learning in shallow sea. *Measurement*, 253, 117873.
25. **[25]** Vo, Q. T., Woods, J., Chowdhury, P., & Han, D. K. (2025). Adaptive control attention network for underwater acoustic localization and domain adaptation. In *Proceedings of the 33rd European Signal Processing Conference (EUSIPCO 2025)* (pp. 236–240). *(arXiv:2506.17409；本项目 `aca_ResConformer` 核心来源)*
26. **[26]** Kari, D., Vishnu, H., & Singer, A. C. (2026). Joint source-environment adaptation of data-driven underwater acoustic source ranging based on model uncertainty. *IEEE Journal of Oceanic Engineering*, 51(2), 1534–1549.
27. **[27]** Yang, L., Wu, Z., Jiang, L., & Duan, Y. (2025). Underwater source localization via active deep complex residual network in a shallow-water waveguide. *JASA*, 158(4), 3017–3035.
28. **[28]** Wang, L., Li, Q., & Yang, Y. (2026). Localization of multiple underwater sources with cyclic Hough transform based on multi-array systems. *JASA Express Letters*, 6(3), 034803.

### 1.2 增补高相关水声测距与 SWellEx-96 代表性文献（`[29]`–`[35]`）

29. **[29]** Gemba, K. L., Nannuru, S., Gerstoft, P., & Hodgkiss, W. S. (2017). Multi-frequency sparse Bayesian learning for robust matched field processing. *JASA*, 141(5), 3411–3420.
30. **[30]** Huang, Z., Xu, J., Gong, Z., Wang, H., & Yan, Y. (2018). Source localization using deep neural networks in a shallow water environment. *JASA*, 143(5), 2922–2932.
31. **[31]** Ge, F.-X., Bai, Y., Li, M., Zhu, G., & Yin, J. (2022). Label distribution-guided transfer learning for underwater source localization. *JASA*, 151(6), 4140–4149. *(本项目 `complex_FreqResNet_LD` 高斯软标签头直接理论来源)*
32. **[32]** Park, Y. (2025). Physics-informed machine learning for matched field source-range estimation. *JASA*, 158(6), 4623–4636.
33. **[33]** Yao, Q., Zhao, Z., Lu, J., & Liu, Y. (2026). Range estimation of low-frequency underwater acoustic target based on deep learning architecture with data augmentation. *Frontiers in Marine Science*, 13, 1943631.
34. **[34]** Yan, Z., Zhang, X., Luo, Z., Shen, T., Li, X., Tang, J., & Li, Z. (2026). Fusing line spectrum enhancement, physics-informed features, and data-driven models: Underwater weak acoustic source ranging using deep learning. *JASA*, 160(2), 1314–1327. *(实测为 24 元阵浅海弱声源海试，非 SWellEx-96)*
35. **[35]** Zhao, J., Qin, Z., Ma, B., Lan, W., & Pang, S. (2026). MTCL-Net: A multi-task contrastive learning network for underwater acoustic source ranging. *Remote Sensing*, 18(9), 1343. *(本项目 `mtcl_Net` 连续距离对比正则直接理论来源)*

---

## 二、文献方法、实验设定与宣称定位精度明细表

### 2.1 `papers.xlsx` 28 篇文献方法与精度对照

| 编号 | 简引 | 路线归类 | 输入表征与核心方法 | 海试 / SWellEx-96 实验配置 | 宣称定位精度与核心量化指标 |
|---|---|---|---|---|---|
| `[1]` | Musil et al. (1999) | 路线 A：物理反演/MFP | 距离相关抛物方程（PE）正演 + 全局随机搜索结合局部下山单纯形联合匹配场反演（MFI） | SWellEx-96 径向拖曳航迹 VLA 实测 | 未报单一标量误差；在倾斜海底与低信噪比下稳定收敛，声源距离/深度及沉积层声速反演与实测地球物理真值一致 |
| `[2]` | Niu et al. (2017) | 路线 C：SCM 监督学习 | 多频归一化 SCM 向量输入 FNN、SVM、RF，对比离散距离分类与连续距离回归 | **Noise09 实测**（SWellEx-96 文献通用基线） | SVM / FNN **分类器 MAPE 2%–3%**；直接回归器 **MAPE 10%–50%+** |
| `[3]` | Tollefsen et al. (2017) | 路线 A：物理反演/MFP | 双水平阵联合最大似然 MFP，对比全相干、非相干与**阵间相对幅度（丢弃阵间相位）**处理器 | Event S5 双 HLA（约 31 min 深源及稀疏子阵） | **相对幅度双阵处理器**旁瓣最低、定位轨迹最连续，克服全相干阵间相位失配并显著优于单阵 MFP |
| `[4]` | Wang & Peng (2018) | 路线 C：SCM 监督学习 | 单位迹归一化多快拍 **SCM** 上三角展平 + 单带宽参数高斯核 **GRNN**（CV 最小化 MAPE） | Event S5 21 元 VLA 实测 + SWellEx 仿真 | `-5 dB` 仿真宽带 **MAPE 0.07%–0.23%**、窄带 **5.03%–9.99%**；S5 实测基本落在 **±10% 误差带**内（优于 FNN 与 MFP） |
| `[5]` | Chi et al. (2019) | 路线 C：SCM 监督学习 | SCM + FNN，提出**拟合早停（FEAST）**：对测试序列预测轨迹做平滑曲线拟合以无标签估计泛化拐点 | Event S5 VLA 浅源（9 m 深，232 Hz） | S5 实测**相对 RMSE 达 2.52%（0.0252）**，较传统 MFP（**5.2%**）降低约一半 |
| `[6]` | Huang et al. (2019) | 路线 E：多源/融合深度学习 | 水平阵两阶段框架：FNN 估计多源 DOA → 子阵波束形成空域分离 → **LSTM-RNN** 序列测距 + 数据增广 | Event S5 水平阵多源/宽带（50–210 Hz）实测 | 单源训练模型可直接泛化至双源场景，S5 实测距离与方位轨迹紧贴 GPS 真值并抑制级联误差累积 |
| `[7]` | Niu et al. (2019) | 路线 E：多源/融合深度学习 | 单水听器多频**仅幅度谱** + 千组随机海底 KRAKEN 仿真库训练 **50 层 ResNet**（5 km 粗定位 → 0.1 km 细定位） | **中国黄海实测**（非 SWellEx-96 海试航迹） | 黄海实测约 **87%–90%+ 样本距离误差 < 10%**，验证海量多环境仿真预训练抗海底失配能力 |
| `[8]` | Du et al. (2020) | 路线 B：无模型/波导干涉 | 单水听器**合成孔径波束形成**提取水平波数谱与径向速度，结合 CPA 运动几何模型反演距离（仅需水体声速） | Event S5 单水听器（75 min J-15 深源） | 以 75 min 轨迹跟踪图呈现（未列标量均值表），估计航迹与 CPA 时刻紧贴 GPS 真值 |
| `[9]` | Zhu et al. (2021) | 路线 D：半监督/迁移/自适应 | 无标签卷积自编码器（CAE）提特征 + **PCA/PCR 主成分回归特征选择** + 少量有标签样本 MLP 回归 | Event S5 多接收深度水听器实测 | **训练耗时减少约 95%**，在极少标注样本下保持稳健测距精度 |
| `[10]` | Meyer & Gemba (2021) | 路线 A：物理反演/MFP | **概率聚焦（Probabilistic Focalization）**：阵列 DOA 观测与射线模型多途预测做序贯贝叶斯概率数据关联 | Event S5 VLA 实测（对比 Bartlett MFP） | 本征声线模型（$K=4$）：**距离 RMSE 29.9 m、深度 RMSE 2.1 m**（$K=2$ 为 66.3 m）；等声速射线模型（$K=4$）：**距离 RMSE 100.3 m** |
| `[11]` | Rakotonarivo & Kuperman (2012) | 路线 B：无模型/波导干涉 | 单传感器相邻时刻**声场模平方差分（Field Differencing）**直接反演 $\Delta r$ 与绝对距离，无需地声模型与航速先验 | Event S5 单传感器实测 | 高信噪比航段**距离估计标准差约 20 m**（CPA 径向速度过零区存在几何奇异退化） |
| `[12]` | Jin et al. (2022) | 路线 D：半监督/迁移/自适应 | **RA-CAE-SSL**：大量无标签数据预训练残差注意力卷积自编码器 + 少量有标签样本微调 MLP | Event S5 **21 元 VLA** 实测 | 同事件半监督设定下宣称**距离 MAE 0.03 km（30 m）、深度 MAE 0.14 m** |
| `[13]` | Shi et al. (2022) | 路线 A：物理反演/MFP | 单水听器声场概率密度建模结合贝叶斯**分层网格直方图滤波（HGHF）**递推估计距离与深度后验分布 | SWellEx-96 **单水听器**实测（10 km 航程 / 200 m 水深） + 仿真 | **距离定位误差约 0.69 km（相对误差约 7%）**，**深度误差约 35 m（相对误差约 12%）** |
| `[14]` | Jenkins et al. (2023) | 路线 A：物理反演/MFP | **高斯过程（GP）代理模型 + 贝叶斯优化（BO）**序贯采样匹配场模糊度表面，替代穷举网格正演 | SWellEx-96 拖曳声源实测 + 浅海蒙特卡洛仿真 | 以远少于网格搜索与准随机采样的声场正演次数收敛至全局最优距离-深度解 |
| `[15]` | Zhu, F. et al. (2023) | 路线 A：物理反演/MFP | 构建**空-时-频三维张量**，经高阶奇异值分解（**HOSVD**）提取低秩信号子空间后做张量匹配场（**TMFP**） | Event S5 VLA 深源与浅源实测 | 较传统二维子空间 MFP 显著抑制低 SNR 远场伪峰跳变，全航迹测距/测深误差曲线明显收窄 |
| `[16]` | Zhu, Q. et al. (2023) | 路线 A：物理反演/MFP | 将实测 CSDM 与拷贝场视为复高斯测度，用 **$L_2$-Wasserstein 度量**多频融合替代 Bartlett / Bhattacharyya 处理器 | Event S5 **21 元 VLA**（1–9 km 航程） | 在少快拍与 SNR 估计失配下保持极低旁瓣与稳定误差，1–9 km 实测轨迹紧贴 GPS 真值 |
| `[17]` | Li et al. (2023) | 路线 D：半监督/迁移/自适应 | 两步半监督框架：自注意力卷积自编码器（CAE-RA）无监督提特征 + 少量标注 MLP 测距（同 `[12]` 系列） | Event S5 均匀 VLA 实测 | 低标注比例下逼近全监督测距精度（同架构体系实测 MAE 约数十米量级） |
| `[18]` | Jang & Meyer (2023) | 路线 B：无模型/波导干涉 | 单水听器宽带干涉条纹 + **波导不变量**提取距离/距离变化率，结合**粒子滤波**服务于 AUV 被动导航 | Event S5 单水听器实测（给定平均径向航速 2.39 m/s） | S5 实测**距离 RMSE 104 m**（对应 `10 dB` 仿真 RMSE 为 **109 m**） |
| `[19]` | He et al. (2024) | 路线 E：多源/融合深度学习 | **MLF-TransCNN**：融合通道/空间注意力与 Transformer-CNN 的多任务学习模型，同步回归运动目标距离与深度 | Event S5 VLA 等真实海试数据集 | S5 VLA 实测：原刊报告**距离 MAE 0.0834 km（83.4 m）、深度 MAE 0.2718 m**（注：`[25]` 复现该模型作 S5 测距基线时报告距离 MAE 为 `0.2718 km`） |
| `[20]` | Li et al. (2024) *(原表记 Zhen et al.)* | 路线 C：SCM 监督学习 | **BO-GRNN**：用高斯过程贝叶斯优化自动寻优 GRNN 平滑因子 $\sigma$，处理归一化协方差输入 | SWellEx-96 浅海 10 km 航程实测 | 10 km 内**距离 MAE < 0.15 km（150 m）**、**深度 MAE < 0.2 m**，调参效率较传统 GRNN **提升约 5 倍** |
| `[21]` | Song et al. (2024) | 路线 A：物理反演/MFP | **线性频差匹配场处理（LFDMFP）**：构造低频差频声场降低对波导水深/海底失配的相位敏感性 | **青岛崂山湾与南海两组浅海实测**（非 SWellEx-96） | 崂山湾与南海两组海试**平均相对测距误差分别为 2.2% 与 1.9%** |
| `[22]` | Sun et al. (2024) | 路线 E：多源/融合深度学习 | 多时刻声压与特征向量混合特征（**MTPEF**）+ 改进深度网络 **IRSNet** 联合估计深度与 CPA 距离 | 仿真 + SWellEx-96（GPS / LOFAR 实测分析） | 跨环境评测 **CPA 距离 RMSE 降至 0.92 km**、**深度 RMSE 降至 7.72 m**，显著强于失配 MFP |
| `[23]` | Liu & Li (2025) | 路线 A：物理反演/MFP | **PTR-MM**：用实测声场训练 **Kriging 代理模型**替代数值传播模型，结合被动时间反转聚焦定位单/双源 | Event S5 单源与双源实测 | 环境匹配时**绝大多数样本 MAPE < 10%**（仿真耐受 `-20 dB`），环境失配时性能仍会下降 |
| `[24]` | Zhang et al. (2025) | 路线 D：半监督/迁移/自适应 | **BFM-CNN**：稀疏贝叶斯学习（SBL）特征匹配前端 + 仿真预训练与少量实测微调的 CNN 深度迁移学习 | **四组 SWellEx-96 子数据集**验证 | 四组 SWellEx-96 数据集**距离定位 MAPE 达 1.8%–3.3%** |
| `[25]` | Vo et al. (2025) | 路线 E：多源/融合深度学习 | **ACA-Net**：Log-Mel 语谱图 + **GCC-PHAT** 双分支输入，串联可学习 **AGC** 增益控制、ResNet 与 **Conformer** | Event S5 & S59 多阵型（VLA/TLA/HLA）同域及跨域微调 | S5 VLA 同域 **MAE 45.2 m / RMSE ~73.9 m**（`PCL-5%` **99.20%**）；跨 CPA 零样本 **MAE 78 m**（15% 微调 **32 m**）；S5→S59 零样本 **441 m**（15% 微调 **70 m**） |
| `[26]` | Kari et al. (2026) | 路线 D：半监督/迁移/自适应 | **JSEA-c**：复数/多通道声场网络（CNN-c）结合基于模型预测不确定度的**无标签测试时声源-环境联合自适应** | Event S5 **纯仿真训练 → 实测零标签自适应** | 零标签跨环境实测：**JSEA-c MAE 1.430 km**，优于未自适应 **CNN-c（1.746 km）** 与改进 **M-MFP（2.387 km）** |
| `[27]` | Yang et al. (2025) | 路线 E：多源/融合深度学习 | **ADCRN**：端到端**深度复值残差网络（DCRN-CCL）**保留复声场相位耦合，结合**主动学习**筛选高价值未标注样本 | 多组 SWellEx-96 数据集实测 | 较实值网络**定位准确率提升约 12%**；仅需 **37.89% 标注样本**与 **69.87% 训练时间**即达全监督复值精度 |
| `[28]` | Wang et al. (2026) | 路线 A：物理反演/MFP | 多阵子带 SRP 峰值提取方位线（LOB）+ **循环霍夫变换（Cyclic Hough Transform）**逐源剥离消除交叉鬼影 | SWellEx-96 双海底水平阵（两条 HLA 的 7 元子阵） | 成功消除多声源纯方位交叉伪目标，双 HLA 实测多目标轨迹与 GPS 真值吻合 |

### 2.2 增补代表性文献对照（`[29]`–`[35]`）

| 编号 | 简引 | 路线归类 | 核心方法 | 实验配置与宣称精度 |
|---|---|---|---|---|
| `[29]` | Gemba et al. (2017) | 路线 A | 多频多快拍**稀疏贝叶斯学习（SBL）**匹配场 | Event S5 VLA（64 元阵取标准 **21 元子阵**，75 min）：成功定位 **~98 段**（WNC ~72 段，Bartlett ~40 段），强抗 1° 阵倾角失配 |
| `[30]` | Huang et al. (2018) | 路线 C/E | 多环境 KRAKEN 仿真训练 **TDNN**（模态特征）与 **CNN-FNN** | Event S5 实测全航段连续跟踪无旁瓣跳变，显著优于传统 MFP |
| `[31]` | Ge et al. (2022) | 路线 D | **LD-TL**：KRAKEN 预训练 1D-CNN + 高斯**标签分布向量**微调 | Event S5 少量实测样本（364 个）微调后：**MAPE 1.11%**，**RMSE 36 m（0.036 km）** |
| `[32]` | Park (2025) | 路线 A/E | **Ocean PINN + MFP**：偏微分方程与实测声速剖面合成拷贝场（无需海底参数与距离标签） | Event S5 实测航程 **RMSE 79 m（0.079 km）** |
| `[33]` | Yao et al. (2026) | 路线 C/E | 低频 **SCM** 实虚部 + **DCGAN** 生成增广 + **ResNet-UNet** | SWellEx-96 实测：窄带 **MAPE 4.38%**、宽带 **3.42%**（同表未增广 CNN/GRNN 基线为 18.03% / 14.38%） |
| `[34]` | Yan et al. (2026) | 路线 E | 保相线谱增强（**LSE**）+ 波束物理特征 + **Transformer** | **BELLHOP 3 万组仿真 + 24 元阵浅海弱声源海试**（至 13 km，非 SWellEx-96）：**MAE 477.09 m / RMSE 809.93 m / MAPE 8.90%**（优于 CNN 基线 527.7 m / 9.68%） |
| `[35]` | Zhao et al. (2026) | 路线 D/E | **MTCL-Net**：宽带 VLA 归一化 SCM + 孪生双分支**位置对比学习** | SWellEx-96 海试：**MAE 170 m（0.17 km）**，`PCL-10%` **90.36%** |

---

## 三、五大技术路线演进总结与精度规律分析

综合全部 35 篇文献，浅海波导与 SWellEx-96 声源测距技术清晰地演进为**五条主干路线**，其核心矛盾始终围绕**“海底/水深环境失配”**与**“实测标注样本稀缺及邻窗时间泄漏”**展开：

```mermaid
flowchart TD
    Root["SWellEx-96 浅海波导声源测距痛点<br/>1. 海底地声参数与水深斜坡失配<br/>2. 实测真值稀缺 / 跨航段分布漂移"]
    Root --> R1["路线 A：鲁棒物理匹配与概率关联<br/>MFI / SBL / HOSVD-TMFP / Wasserstein / LFDMFP / 概率聚焦"]
    Root --> R2["路线 B：波导不变量与合成孔径无模型测距<br/>声场差分 / 合成孔径波束形成 / 波导不变量 + 粒子滤波"]
    Root --> R3["路线 C：经典 SCM 监督学习与核回归<br/>SCM + FNN(FEAST) / GRNN / BO-GRNN"]
    Root --> R4["路线 D：半监督、迁移学习与测试时自适应<br/>RA-CAE-SSL / PCR / LD-TL / BFM-CNN / JSEA-c"]
    Root --> R5["路线 E：复值残差、物理混合特征与注意力网络<br/>ACA-Net / ADCRN(复值) / ResNet-UNet / PINN-MFP / MTCL-Net"]
```

### 路线 A：鲁棒物理匹配场与概率关联路线（`[1, 3, 10, 13, 14, 15, 16, 21, 23, 28, 29]`）

- **技术脉络**：早期通过抛物方程联合反演海底与斜坡环境（`[1]`），随后沿着三个方向改造易失配的传统 Bartlett MFP：
  1. **稀疏与高阶统计降噪**：稀疏贝叶斯学习 SBL（`[29]`）、空-时-频三维张量 HOSVD（`[15]`）和 $L_2$-Wasserstein 概率测度距离（`[16]`），解决少快拍与低信噪比旁瓣跳变；
  2. **去相位敏感化与多阵几何关联**：双阵相对幅度处理丢弃阵间易失配相位（`[3]`）、多阵子带方位线结合循环霍夫变换消除交叉鬼影（`[28]`）、线性差频场 LFDMFP 将高频降频以容忍水深/海底误差（`[21]`）、多途 DOA 射线概率聚焦（`[10]`）避开全波场复相位匹配；
  3. **代理与分层网格加速**：用分层网格直方图滤波（`[13]`）、GP 贝叶斯优化（`[14]`）或 Kriging 代理模型（`[23]`）降低搜索开销。
- **宣称精度与实测边界**：无需目标航迹监督训练即可工作；**概率聚焦（`[10]`，S5 本征声线 RMSE `29.9–100.3 m`）**与**线性差频 LFDMFP（`[21]`，崂山湾/南海海试相对误差 `1.9%–2.2%`）**代表了纯物理/统计路线的高水平表现。本仓库在 S5 窄带导频 `Q1` 上同协议验证 `LFDMFP` 亦取得零训练 **`89.6 m MAE / 95.7 m RMSE`（去偏 RMSE `33.7 m`）**，同时揭示其在剧烈斜坡失配（`Q2: 323.0 m`）与未知宽带拖船浅源噪声主导（`Q3/Q4`）下的物理失效边界。

### 路线 B：波导不变量与合成孔径无模型路线（`[8, 11, 18]`）

- **技术脉络**：彻底抛弃海底地声模型甚至抛弃多阵元孔径，利用运动声源在浅海波导中产生的时频干涉条纹（波导不变量 $\beta$）、相邻时刻声场差分（`[11]`）或单水听器合成孔径波数谱（`[8, 18]`）提取径向速度与 CPA 几何关系。
- **宣称精度区间**：单水听器全航段实测 **RMSE 约 `104 m`**（`[18]`），高信噪比平滑段局部波动标准差可达 **`~20 m`**（`[11]`）；局限在于依赖声源匀速直线运动假设或外部航速估计，且在 CPA 径向速度趋零附近存在几何病态退化。

### 路线 C：经典归一化 SCM 监督学习与核回归路线（`[2, 4, 5, 20, 30]`）

- **技术脉络**：由 `[2]` 确立“频域快拍归一化 → 样本协方差矩阵 SCM → 机器学习映射（离散分类优于直接标量回归）”标准范式；`[30]` 进一步引入多环境 KRAKEN 仿真训练模态特征 `TDNN` 与归一化 SCM `CNN-FNN` 抑制传统 MFP 旁瓣跳变；`[4]` 引入单参数非迭代高斯核回归 **GRNN** 解决浅层 FNN 连续回归难收敛问题；`[20]`（**BO-GRNN**）用贝叶斯优化将 $\sigma$ 寻优提速 5 倍；`[5]`（**FEAST**）引入运动轨迹平滑拟合早停抑制测试集过拟合。
- **宣称精度区间**：
  - 同事件充足参考集或早停约束下，宣称误差约 **`2.52%` 相对 RMSE（`[5]`）** 至 **`<150 m` MAE（`[20]`）**；
  - 若训练/测试存在跨时段环境偏移且无数据增广，基础 GRNN 窄带/宽带误差回升至 **`14.4%–18.0%` MAPE（`[33]`）**——这与本仓库 [`project-progress.md`](../project-progress.md) 中 `full_interleaved`（`4.7 m` MAE）对比跨 CPA `range_overlap`（单快拍窄带 `SCM GRNN` `176.6 / 151.0 m` MAE，宽带多快拍 `mel-64 W9/W15` 降至 `82.5–96.4 m` MAE）的实验发现完全一致。

### 路线 D：半监督、迁移学习与测试时自适应路线（`[9, 12, 17, 24, 26, 31]`）

- **技术脉络**：直面“海试真值获取昂贵”与“纯仿真训练下海必失配”两大工程瓶颈，形成三级方案：
  1. **同域半监督减标**：无标签自编码器（CAE / RA-CAE）+ PCR 特征筛选或少量实测标签 MLP 微调（`[9, 12, 17]`）；
  2. **仿真预训练 + 少量实测微调（Few-shot Sim-to-Real）**：KRAKEN 预训练结合高斯软标签分布 **LD-TL**（`[31]`）或稀疏贝叶斯特征前端 **BFM-CNN**（`[24]`）；
  3. **纯仿真零实测标签测试时自适应（Zero-label Sim-to-Real）**：基于不确定度的声源-环境联合自适应 **JSEA-c**（`[26]`）。
- **宣称精度区间**：揭示了**目标域少量实测标签的决定性作用**——完全无实测标签的零样本迁移即使做测试时自适应，全航程 MAE 仍达 **`1.430 km`（`[26]`，未自适应 CNN 为 `1.746 km`）**；而一旦引入几百个实测快拍做软标签/SBL 特征微调，误差立刻跨越一个数量级降至 **`1.11%–3.3%` MAPE（约 `30–60 m`）**。

### 路线 E：复值残差、时频-空间双流注意力与物理融合前沿（`[6, 7, 19, 22, 25, 27, 32, 33, 34, 35]`）

- **技术脉络**：2024–2026 年最新研究不再把实虚部简单拼成普通图像喂给标准 2D-CNN，而是从四个维度针对水声物理结构定制网络：
  1. **真复数网络与多尺度空间互谱重排**：主动深度复值残差网络 **ADCRN**（`[27]`）证明保留复声场实虚部正交耦合关系比实值网络准确率高约 12%，本仓库 [`ComplexFreqResNet`](../../scripts/network_training/neural/models/complex_freq_resnet.py) 进一步验证双流复残差大幅优于参数量高两个数量级的实值 `ResNet18/50`（注：`[7]` 的仅幅度 `ResNet50` 针对单水听器千组仿真预训练，直接搬用于小样本阵列协方差跨航段评测会严重过拟合）；
  2. **能量-相位/混合特征解耦与自适应增益**：**ACA-Net**（`[25]`）将宽带能量（Log-Mel）与阵元间相位时延（GCC-PHAT）分流处理，并用可学习 **AGC** 消除传播损失跨度，配合 **Conformer** 将 S5 VLA 同域误差压至 `45.2 m`、跨 CPA 零样本达 `78 m`；**IRSNet**（`[22]`）则融合多时刻声压与特征向量混合特征（MTPEF）提升跨环境稳健性；
  3. **保留精细空间-频率分辨率与时序/多任务协同**：**ResNet-UNet**（`[33]`）通过跳跃连接避免末端全局池化抹平阵元滞后与频点干涉细节；子阵空域分离结合 **LSTM-RNN**（`[6]`）与多任务注意力 **MLF-TransCNN**（`[19]`）分别利用航迹时序约束与距离-深度联合监督抑制单帧跳变；
  4. **物理机理内嵌与输出/对比正则**：**Ocean PINN**（`[32]`，无距离标签达 `79 m` RMSE）、保相线谱增强 **LSE + Transformer**（`[34]`）及位置对比学习 **MTCL-Net**（`[35]`，`170 m` MAE）。

---

## 四、对本仓库（`base_pack`）实验结果的定位与后续演进建议

对照本仓库 [`project-progress.md`](../project-progress.md)、[`01-scm-multisnapshot-report.md`](../report/01-scm-multisnapshot-report.md) 与 [`02-academic-baselines-comparison-report.md`](../report/02-academic-baselines-comparison-report.md) 已完成的 **11 种模型架构（`P0–P4` + 双锚点）同协议实测基准**：

| 评估维度 | 文献公开报道水平 | 本仓库 `base_pack` 已验证水平 | 结论与物理边界诊断 |
|---|---|---|---|
| 同航迹邻窗交错划分 | `30–45 m` MAE / `1.1%–4.4%` MAPE（`[12, 25, 33]`） | `full_interleaved` SCM `GRNN`：**4.7 m MAE / 31.5 m RMSE** | 同航迹短步长交错划分受 1 s 邻窗自相关主导，实质退化为近邻查表，不可作为跨航段泛化依据 |
| 严格跨 CPA 非重叠泛化：窄带导频 `S1`（`Q1 before→after` / `Q2 after→before`） | 无泄漏/物理融合模型约 **`79–170 m`**（`[18, 20, 32, 35]`） | `SCM`：`mtcl_Net`（对标 `[35]`）`Q1` **84.0±1.3 m MAE**，`complex_FreqResNet_LD`（对标 `[31]`）`Q2` **128.3±2.6 m MAE**；零训练 `LFDMFP`（对标 `[21]`）`Q1` **89.6 m MAE / 95.7 m RMSE（去偏 33.7 m）**；`RBD` `complex_CNN` `72.6–74.9 m MAE` | 连续距离对比正则有效收敛窄带种子方差；`216.5 m` 平底 `MFP` 在 `Q1` 呈 `+88.6/+89.6 m` 正偏差，与深水侧训练神经模型的负偏差符号严格相反，定量实证了跨 CPA 倾斜海底物理机制 |
| 严格跨 CPA 非重叠泛化：宽带未知源 `mel-64 W9`（零导频先验，`Q3` / `Q4`） | 跨 CPA 零样本约 **`78 m` MAE**（`[25]`）；纯仿真零标签跨环境为 **`0.92–1.43 km`**（`[22, 26]`） | `complex_FreqResNet_LD` `Q3` **70.9±4.8 m MAE / 98.0±4.5 m RMSE**（`Q1–Q4` 四象限均 MAE **96.5 m** 全场第一）；`aca_ResConformer`（对标 `[25, 34]`）`Q4` **70.0±4.2 m MAE / 83.4±5.3 m RMSE**；`GRNN` `82.8 / 96.4 m` | 高斯软标签头彻底消除反向小样本首尾边界坍缩（`Q4` 较标量同骨干降错 `34.2 m`）；逐频 `AGC` + 频域 `Conformer` 捕获波导不变量宽带条纹，但提前空间池化会折损正向远场分辨力；平底 `MFP` 在宽带下因锁定 `6.2–9.6 m` 水面拖船噪声而失效 |

结合全部 35 篇文献与 [`02-academic-baselines-comparison-report.md`](../report/02-academic-baselines-comparison-report.md) 的受控消融结论，`Phase R0`（`BestPrep` + `periodic_blocked`）、`Phase R1`（物理双流复残差与频轴保留）及 `Phase R2` 的输出/流形正则（[`ComplexFreqResNetLD`](../../scripts/network_training/neural/models/complex_freq_resnet_ld.py)、[`AcaResConformer`](../../scripts/network_training/neural/models/aca_res_conformer.py)、[`MtclNet`](../../scripts/network_training/neural/models/mtcl_net.py)）均已在 122 组实验中完成闭环验证；后续面向“保留垂直孔径的双流复残差 + 频域 Conformer + 软标签/对比复合正则”三合一架构合成、稠密频谱波导不变量比例伸缩增广与双时间孔径自适应门控（`Phase R2+`），以及多水深 KRAKEN 仿真预训练解耦陆架斜坡偏置（`Phase R3`）的选型与演进方案，详见 [`02-academic-baselines-comparison-report.md` 第五节](../report/02-academic-baselines-comparison-report.md)。
