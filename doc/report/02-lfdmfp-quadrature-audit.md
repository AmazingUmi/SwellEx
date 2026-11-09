# 专题02 LFDMFP全水柱积分精度审计

日期：2026-11-09。本文记录同步声压版LFDMFP从压力梯形v1到开放GL8算子v2的数值修复、预先规定的收敛门禁与证据边界。原始Hadamard跨频SCM算法问题见[经典方法原文审计](02-paper-fidelity-audit-classic.md)，新增数值计划见[复核重跑方案](02-review-20261109-run-plan.md#lfdmfp积分精度补充门禁2026-11-09)。本文不把已有流水线PASS当作连续积分精度证明，也不依据海试测试误差选择积分参数。

## 发现与适用范围

压力v1已按Song2024式(3)(5)(11)恢复逐同步快拍的复数匹配顺序，但积分仍复用辅助声源深度搜索的2m步长，在完整水柱节点上作梯形求积。低阶光滑函数（例如短区间上的余弦）只能检查权重或离散公式，不能覆盖本项目216.5m水柱、mel64最高750Hz下的模态振荡与归一化场变化。论文中的特定浅水/频率算例也不能替代当前声环境、阵元与频率轴的收敛核查。

压力释放表面处原始replica为零，而归一化阵列向量可能有非零单侧极限。将该节点的归一化匹配直接设零，再赋予梯形端点权重，可能遗漏随步长线性缩小的积分质量，产生一阶端点误差。通过某个光滑标量积分测试并不能排除此问题；也不能凭v1海试指标好坏推断积分已经充分。

本次修改只影响LFDMFP的积分精度与等价计算方式。同步声压HDF5、距离网格、预声明频对与模态筛选、逐快拍/频对标量成本平均、辅助深度搜索及其物理解释边界保持原协议。神经网络和GRNN结果不因此重跑。

## 算子等价式

记同一模态解给出的阵列replica归一化向量为 `u_f(z,r)`，每个同步快拍的单位范数声压为 `p_f`。复匹配为 `E_f=u_fᴴp_f`。在给定求积规则上定义：

```math
A_f(r)=\int_0^H u_f(z,r)u_f(z,r)^H\,dz,\qquad
C_{ab}(r)=\int_0^H u_a(z,r)u_b(z,r)^H\,dz.
```

则自谱积分为 `p_fᴴ A_f p_f`，交叉积分为 `p_aᴴ C_ab p_b = ∫ E_b conj(E_a) dz`，单快拍/单频对成本等价写成：

```math
c_{ab}(r)=\left|2\left|p_a^H C_{ab}(r)p_b\right|
-p_a^H A_a(r)p_a-p_b^H A_b(r)p_b\right|.
```

先构建与观测无关的 `A/C`，再作压力二次型，只因子化相同离散规则的复数求和；外层模值及每快拍/频对的标量成本位置不变。不得改成平均SCM的Hadamard乘积，也不得先相干平均快拍后取模。实现见 [`quadrature.py`](../../scripts/network_training/mfp/quadrature.py) 与 [`lfdmfp.py:cost_from_operators`](../../scripts/network_training/mfp/lfdmfp.py)。算子累计及存储使用complex128；这不使原模态场自动获得更高物理或求解精度。

## 预先声明的独立积分门禁

生产规则为 `composite_gauss_legendre_open_8`：将完整 `[0,H]` 等分，每单元8个严格内部Gauss–Legendre节点，不采样压力释放表面。初始单元数为 `ceil(H/max_cell_m)`，每次细化将单元数加倍；每一级沿用同一组模态解，不重新拟合声环境或读取海试压力、距离标签。

| 参数 | 固定默认值 | 含义 |
|---|---|---|
| `lfd_integration_max_cell_m` | `2.0 m` | 初始最大单元宽度，有限正数 |
| `lfd_integration_rtol` | `1e-5` | 水深归一化的两级离散规则成本差界阈值，范围 `(0,1)` |
| `lfd_integration_max_refinements` | `6` | 最大单元减半次数，允许整数 `2..8` |

每两级规则比较所有距离、所有参与保留频对的频率及全部保留频对的矩阵。单位声压输入满足：

```math
|c_{ab}^{(k)}(r)-c_{ab}^{(k-1)}(r)|
\le 2\|\Delta C_{ab}(r)\|_F
+\|\Delta A_a(r)\|_F+\|\Delta A_b(r)\|_F.
```

该不等式来自二次型界及模值的Lipschitz性质，覆盖任意单位范数阵列声压，因而无需以真实压力或随机压力抽样来决定收敛。实现对全部距离/频对取最大右端并除以H；连续两次不超过 `rtol` 才接受最细一级算子。达到最多细化次数仍不满足就抛错，不生成可用参考库；内部节点的replica非有限或范数为零也拒绝。

辅助声源深度搜索仍为4–100m、步长2m；它在已选距离处提供独立的Bartlett深度读出，不决定水柱积分区间、单元或精度。参考库构建见 [`processors.py:build_mfp_reference`](../../scripts/network_training/mfp/processors.py)，CLI与TOML参数见[直接调用指南](../guides/network_training/neural-cli.md)及[工作流配置](../guides/remote_workflow/workflow-config.md)。

首轮真实环境无标签诊断在原4次预算下按设计拒绝：连续四次最大归一化差界约为 `2.29433e-5、1.42742e-5、1.25982e-5、2.18063e-6`，仅最后一次达标，不满足连续两次要求。因此现默认只将资源预算扩大为6次，仍要求 `1e-5` 精度及连续两次通过，复用相同模态解继续检查；[原拒绝日志](../../output/data/topic02-review-20261109/lfd-actual-env-budget4-fail.log)保留，未根据真实压力、标签或预测误差放宽标准。决策记录见[补充计划](02-review-20261109-run-plan.md#lfdmfp积分精度补充门禁2026-11-09)。

## 参考库与历史隔离

现行算法版本为 `song2024_eq3_5_11_pressure_gl8_operators_v2`。参考库保存最终GL8节点/权重、参与频率轴、complex128自谱/交叉算子、每级矩阵Frobenius差与逐距离/频对成本差界，以及 `lfd_quadrature` 的规则、参数、覆盖范围、连续两次通过历史和 `continuous_error_bound_claimed=false`。

预测前重新校验规则节点/权重、矩阵形状/类型、收敛证据及版本。旧Hadamard或 `song2024_eq3_5_11_pressure_v1`、缺收敛证据或被改写的参考库均拒绝加载。同步原始复声压仍为必需输入，RBD/SCM只是载体，不把同声压结果重复计作两个独立物理方法。

v1原run_id、源码快照、请求/清单、日志和指标全部保留。最终比较中的LF行以显式 `superseded/replacement` 关系替换，不把v2结果嫁接到旧运行；其他神经网络/GRNN不重跑。原有效比较仍为59槽，额外门禁和替代运行单列，不重复增加方法数。

## 验证证据与正式交付

已新增或扩充的[独立测试源码](../../scripts/network_training/mfp/tests/test_lfdmfp.py)覆盖高振荡解析成本、压力释放表面可去零点、复数算子/直接求积/独立标量oracle一致、分块等价、算子差界及不收敛拒绝、相位尺度不变性、快拍跨频配对、旧版本/证据篡改拒绝与声压输入契约。测试文件存在本身不构成通过证据。

已取回的远端CPU日志 [`unit-tests-chunked.log`](../../output/data/topic02-review-20261109/unit-tests-chunked.log) 记录 `Ran 11 tests in 4.714s / OK`，包含节点/距离分块等价检查。该单测使用CPU执行合成公式与输入契约，不是CUDA不可用时的静默回退，也不是正式海试预测。对应6个源码/测试文件的SHA256见 [`source-sha256.txt`](../../output/data/topic02-review-20261109/source-sha256.txt)，记录该轮4次细化预算版本；后续默认预算改为6次的源码及诊断另行记录，不覆盖此哈希文件，也不把该轮单测通过无条件归于后续完整工作区。

已取回的[实际环境诊断JSON](../../output/data/topic02-review-20261109/actual-env-result.json)、[6次预算日志](../../output/data/topic02-review-20261109/actual-env-budget6.log)及[逐轴差界证据](../../output/data/topic02-review-20261109/actual-env-quadrature-evidence.pt)记录代表性诊断PASS。该诊断使用21阵元、低/中/高频对 `[43,60]`、`[362,387]`、`[733,750]` Hz与距离0.5/1.5/2.5km，另保留1Hz以维持与W9相同模态网格，不使用海试压力或标签。扩展6次预算后，第4、5次归一化差界分别为 `2.1806255238e-6`、`5.2681392669e-7`，连续两次达标；接受3488个单元、27904个内部节点，单元宽约0.062069954m，覆盖上述三距离×三频对。该代表性诊断本身不证明401个距离网格点及全部保留频对通过；后续S1全网格工程验证证据另列如下。

同一代表性诊断中，随机合成单位压力的直接积分/算子成本最大差为 `3.5527e-15`；旧2m梯形与新GL8的最大自谱/交叉算子Frobenius差分别约为 `1.54752m/1.32758m`，水深归一化成本差保守界约 `0.0254544`。后者是两种离散规则之差的保守界，不是真误差，也不能直接换算为距离预测误差。

6次预算版本已完成以下额外验证，证据分别归档，不覆盖原4次预算的单测日志及哈希：

| 验证 | 结果与限定范围 | 证据 |
|---|---|---|
| 公式与输入契约单测 | 11项通过，3.281s；含强制分块等价，CPU合成验证 | [日志](../../output/data/topic02-review-20261109/unit-tests-budget6.log)、[6文件源码哈希](../../output/data/topic02-review-20261109/source-sha256-budget6.txt) |
| CUDA算子与完整 `predict` 对照 | RTX A5000，通过；强制 `FIELD_ELEMENT_BUDGET=256`，A/C最大绝对差 `3.553111e-15`，预测score最大差 `2.220446e-16`；仅合成压力 | [CUDA结果及源码哈希](../../output/data/topic02-review-20261109/lfd-cuda-result.json) |
| 工作流积分配置与转发契约 | 19项通过，0.196s；包含默认6次预算相关校验 | [日志](../../output/data/topic02-review-20261109/workflow-quadrature-budget6-tests.log)、[独立源码清单](../../output/data/topic02-review-20261109/workflow-quadrature-budget6-source.json) |
| 完整quick门禁 | `20261108T174424Z-base-full-all-all-c623e4d5` 通过，48组检查及数据数值验证；属于工程验证 | [运行报告](../../output/data/20261108T174424Z-base-full-all-all-c623e4d5/report.json)、[quick明细](../../output/data/20261108T174424Z-base-full-all-all-c623e4d5/reports/python_quick.json) |
| 真实声压S1全网格端到端 | `20261108T175940Z-base-full-SCM-LFDMFP-96fac111` PASS；401距离×22频率×26频对，build/predict/图件/源码不变检查均通过 | [运行报告](../../output/data/20261108T175940Z-base-full-SCM-LFDMFP-96fac111/report.json)、[物理与积分摘要](../../output/data/20261108T175940Z-base-full-SCM-LFDMFP-96fac111/project/outputs/networks_results/SCM/scm_lfdmfp_range/reference_outputs/full_interleaved_4_1_scm_upper_diag_deep_shallow_snap1s_ns1_ov0_d6b9341cc4b3_mfp_summary_1109_022016.json) |
| Q4 W9全网格LF阶段 | `6fd46f0f` 的LF build/predict阶段通过；64输入频率中1Hz无传播模态排除，401距离×63有效频率×102保留频对的积分门禁通过；后续整个run已PASS；积分证书与整run状态分别核对 | [单独交付的Q4积分摘要](../../output/data/topic02-review-20261109/lfd-Q4-full-grid-summary.json) |

S1全网格运行在第3、4次细化的最大归一化差界分别为 `6.686613896e-6`、`8.959424387e-7`，连续两次通过，接受1744个单元、13952个内部节点。它覆盖该运行的全部401个距离、22个频率与26个保留频对，证明S1参考库构建、真实声压预测和图件导出的工程闭环。该验证仅使用录音最初60秒，其实际距离超出预先固定的0.5–2.5km搜索网格，故不将smoke误差用于测距精度结论、方法排名或反向调参。

Q4正式运行 `20261108T181658Z-base-after-SCM-GRNN+LFDMFP+NiuFNN+ACA_Paper+LD_Paper+MTCL_Paper-6fd46f0f` 的W9 LF参考库构建与预测阶段已通过。独立[Q4积分摘要](../../output/data/topic02-review-20261109/lfd-Q4-full-grid-summary.json)明确记录64个输入频率，0-based索引0（1Hz）因无传播模态排除，最终覆盖全部401个距离、63个有效频率和102个保留频对。第4、5次细化的最大归一化成本差界分别为 `2.751910259835223e-6`、`6.267514334131447e-7`，连续两次通过，接受3488个单元、27904个内部节点。默认最多6次细化、`rtol=1e-5`及连续两次要求未变；无模态排除已明确记录，不能将输入64频率误写成64频率均有有效传播模态。

[最终远端验收](../../output/data/topic02-review-20261109/final-59/final-verification.json)确认Q1–Q4四个LFv2完整run均PASS，四份参考库采用相同 `initial_max_cell_m=2.0`、`rtol=1e-5`、`max_refinements=6` 以及连续两次通过要求。下表直接引用远端最终逐槽物理摘要和最终验证，差界为水深归一化的相邻两级成本差界，不是连续积分真误差。

| 协议 | 完整LFv2 run ID | 距离/有效频率/频对 | 连续通过级别 | 两级归一化差界 | 接受内部节点数 | 整run |
|---|---|---|---|---|---:|---|
| Q1 | `20261108T182045Z-base-before-SCM-LFDMFP-783943d1` | 401/22/26 | 3/4 | 6.686613896e-06 / 8.959424387e-07 | 13952 | PASS |
| Q2 | `20261108T191324Z-base-after-SCM-LFDMFP-9811c7e8` | 401/22/26 | 3/4 | 6.686613896e-06 / 8.959424387e-07 | 13952 | PASS |
| Q3 | `20261108T193457Z-base-before-SCM-LFDMFP-22ccd6eb` | 401/63/102 | 4/5 | 2.751910260e-06 / 6.267514334e-07 | 27904 | PASS |
| Q4 | `20261108T181658Z-base-after-SCM-GRNN+LFDMFP+NiuFNN+ACA_Paper+LD_Paper+MTCL_Paper-6fd46f0f` | 401/63/102 | 4/5 | 2.751910260e-06 / 6.267514334e-07 | 27904 | PASS |

Q1/Q2使用22个输入频率且全部有传播模态；Q3/Q4的原轴有64频，0-based index0（1Hz）无模态剔除，保留63有效频率和102频对。四Q范围均为401距离、同一216.5m全水柱。S1和W9接受不同节点数来自同一预声明门禁，不是据海试误差选择阈值。[slots.json](../../output/data/topic02-review-20261109/final-59/slots.json)保存完整物理/积分摘要；[最终验证](../../output/data/topic02-review-20261109/final-59/final-verification.json)保存各证书连续两级历史及 `continuous_error_bound_claimed=false`。

Q1–Q3三条显式替代链已通过最终清单与汇总器验收，旧行独立保留在[superseded](../../output/data/topic02-review-20261109/final-59/superseded.md)，新结果没有嫁接到旧run。Q4原始正式run直接使用v2，没有虚构对应v1实验。

| 协议 | 退役LFv1所在完整run ID | 最终LFv2替代run ID |
|---|---|---|
| Q1 | `20261108T162920Z-base-before-SCM-GRNN+LFDMFP+NiuFNN+ACA_Paper+LD_Paper+MTCL_Paper-412a73ab` | `20261108T182045Z-base-before-SCM-LFDMFP-783943d1` |
| Q2 | `20261108T164744Z-base-after-SCM-GRNN+LFDMFP+NiuFNN+ACA_Paper+LD_Paper+MTCL_Paper-f45b09fc` | `20261108T191324Z-base-after-SCM-LFDMFP-9811c7e8` |
| Q3 | `20261108T170511Z-base-before-SCM-GRNN+LFDMFP+NiuFNN+ACA_Paper+LD_Paper+MTCL_Paper-fb54d303` | `20261108T193457Z-base-before-SCM-LFDMFP-22ccd6eb` |

[ledger-final](../../output/data/topic02-review-20261109/ledger-final.json)明确17个run的59有效槽；其中4个LFv2和3条superseded分开计算。最终海试LFv2四Q等权MAE/RMSE为577.831/652.614m，三种修复链误差未全部改善；替代依据是独立接受的积分证书，不是较低测试误差。详细分Q结果见[专题02](02-academic-baselines-comparison-report.md#53-正式59槽结果远端验收完成)，不得据工程PASS将固定环境物理准确性或完整Song论文实验重现写为已证明。

图件标题裁切曾影响单模型原PDF，原图保留；仅修purpose空格/长词换行后在haiqin重导5组并通过[41项回归](../../output/data/topic02-review-20261109/title-wrap-tests.log)。[视觉QA](../../output/data/topic02-review-20261109/visual-qa-title-wrap.json)仅覆盖5份range-time PDF，Q4原六面板QA另保留；不能扩大为所有新PDF均目视检查。[5组新旧metrics.csv字节比较](../../output/data/topic02-review-20261109/title-wrap-metrics-byte-parity.json)PASS；本地只比较远端生成文件字节，未重算指标，此图件修复不改预测或统计。

该门禁仅界定同一数值模态场上相邻两级离散积分规则的成本差，连续两次通过是预先规定的接受规则。它不是对连续积分真值的严格余项界，不排除两级共同遗漏的结构，不包含模态离散化、有限精度、声速/边界误差，也不证明真实水体满足所设环境或原论文全部适用条件。海试误差与物理归因须继续按主报告的证据边界解释。
