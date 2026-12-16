# SwellEx 专题 11 第二轮整改与补测计划书：独立多智能体技术审阅总报告

> **历史记录** · [B-01 任务书](../../tasks/B-01.md) · [阶段索引](../../reports/README.md) · [当时的原件](../../../../output/data/topic11-remediation-review-20261215T050724Z/review.md) · [来源与摘要](../../reports/sources.csv)
> 本文保留当时的判定和建议。文中相对路径以原件为准，后续进度见[专题导航](../../README.md)。
> 指向当前代码或任务书的链接仅供定位。历史行号、版本与摘要以当时快照为准。

- **审阅对象**：[`doc/topic11-remediation-plan.md`](../../tasks/remediation.md)（SHA256: `30473e6744c110b7daf22139790a9415320d35d9378a3157835b9b07d55401778`，共 523 行）
- **基线快照**：Git `HEAD` = Tag `topic11-round1-measured` = `c2e61c13a60f2d3b62149f76380a9fe599389515`；R1 封存清单 SHA256 `c28e49a9...`；R1 验收发现表 SHA256 `978b3cbf...`（全程只读零改动，见 [`evidence/review_start_baseline.txt`](../../../../output/data/topic11-remediation-review-20261215T050724Z/evidence/review_start_baseline.txt)）
- **审阅批次**：`topic11-remediation-review-20261215T050724Z`（2026-12-15 UTC）
- **审阅组织**：1 名主控 + 8 名独立专业子代理（A 科学方法 / B Jetson 硬件 / C 时延统计 / D 功率热测 / E 内存与检索 / F TRT 保真 / G 软件架构 / H 反方与成本），完成 Round 1 独立初审 → Round 2 两波强制交叉质询（10 组强制对 + H 全局挑战）→ 主控独立源码与原始数据复核（[`evidence/coordinator_verification_results.json`](../../../../output/data/topic11-remediation-review-20261215T050724Z/evidence/coordinator_verification_results.json)、[`evidence/coordinator_b01_c01_repro.json`](../../../../output/data/topic11-remediation-review-20261215T050724Z/evidence/coordinator_b01_c01_repro.json)）。
- **总体审阅裁决**：**`MAJOR REVISION`**（8/8 专业组全票一致 + 主控独立复核确认）。

---

## 1. 总体裁决与核心判断

**裁决：`MAJOR REVISION`（存在多项方法学、硬件物理与工程架构 P0 级缺陷，必须按本报告重构部分阶段与实验范围后方可实施；严禁按当前 523 行草稿直接开工）。**

1. **值得肯定的正确内核（应当完整保留）**：
   - 严守 R1 历史原件只读与永久保留 R1 `D/summary.json = FAIL`，绝不靠改标题或挑轮洗白原方案；
   - “同一套代码服务全阶段、禁止为过验证写捷径”“`verification` 零信任重验、不凭单一 `PASS` 字符串放行”“单档人工交接、不自动切档、保留高 CV/超时真结果”“四来源标识 + 先审阅包后回写正式路径”等治理与科学纪律非常扎实；
   - `§4.2` 按“文字/重算/新增独立指标/整组复测/全量重跑/撤回”六档区分复用与重测的框架本身高度科学（只是放错了阶段位置）。
2. **必须推翻重构的 15 项 P0 级缺陷（详见 [`findings.csv`](../../../../output/data/topic11-remediation-review-20261215T050724Z/findings.csv) 全部 36 项去重发现：`15 P0 / 12 P1 / 6 P2 / 3 P3`）**：
   - **流程与方法学死锁**：`R2-P0-01`（看遍 R1 942 条结果后开放式迭代 Phase 2–4、推迟至 Phase 4 才定范围 → 结构性 HARKing 与数周沉没工程）；`R2-P0-02`（单档 Pilot vs 禁外推 vs 无 `--mode` `verification` vs Phase 6 才切 15W→10W 的闭环死锁）；`R2-P0-14`（图 2 拟纳入 CPK `cpu1` 与外部 `0/11` `cpu1` 基线跨线程混比功耗，且未将 ACA `98.3%` 未向量化 CPU 前端与 `15.37 ms` Stage C 分离）。
   - **硬件物理与统计方法失效**：`R2-P0-03`（`nvhost_podgov` 1.0 s 爬频致 111/342 GPU/TRT 后 100 窗偏高，原 `20v20 ≤3%` 假通过率 `91.2%–100%`）；`R2-P0-04`（R1 进程内 200 ms 遥测 GIL 尖峰致 `cpu1 +4.9%–+8.6%`、`gpu_static +3.3%–+8.0%`、`cpu4` 至 `+58.1%`；3 对 `≤2%` 零开销假拒率 `27.4%–96.4%`）；`R2-P0-05`（INA3221 `AVG=64 / τ=422.4 ms` 证伪 `20 ms` 轮询、`200 ms` 致 1 Hz 57 mW 混叠、`1 LSB=158.7 mW` 下 68/86 组 1 Hz 不可测、`2.10%` 偏置主因实为 `jetson_runner.py:L1881-1887` f-string 热循环格式化）；`R2-P0-06`（A.2 漏计 Jetson UMA `nvmap` 全部 GPU/TRT 内存、`bartlett` 后 `1.8 GiB` 滞留、保留 `230 MiB` Adam 优化器与 `.pt` 取 256 B 网格伪峰、`5 ms` `smaps_rollup` 锁争用）；`R2-P0-07`（A.3 仅 `0.36%–1.13%` MACs、Eager GPU `>99%` 发射开销、`floor()` 错位、L1D 假缓存差，**全票建议彻底删除**）；`R2-P0-08`（A.4 108 组 `interop=1` 对单流 Eager 无效、缺 `OMP_WAIT_POLICY=PASSIVE`、`R=3` RTM 假转 PASS `34%–79%`，**全票废除原案**）。
   - **验证机时黑洞与工程自锁**：`R2-P0-09`（V4 116 路径重跑 4.45–6.2 h，ACA 独吞 83.8%，前置验证是新增有效测量的 4.3 倍）；`R2-P0-10`（未清除 `F05c` 自动豁免、5 重 `_check_tf32_disabled` 漏检、`L71` 拼写错与 Timing Cache 缺硬件拓扑键）；`R2-P0-11`（改 `pack_cli.py/remote.py` 违背 `task-spec.md:L440`、`study_code_sha256` 含绘图器致 Phase 7 自锁、`smoke` 已内含 `quick`）；`R2-P0-12`（68 例 215 s 回归塞入 `quick.py:L141` `240 s` 超时必炸）；`R2-P0-13`（缺运行态 CUDA `SM==4` 校验、6 处 `--resume` 覆写源未除、缺防断线孤儿与凭据 9 项闭合字段）；`R2-P0-15`（Pilot 误纳仅保真 `mtcl_ft_Q1_full`、单档实耗 `2.09–3.94 h` 并非轻量）。

---

## 2. 逐阶段十维审查总览（Phase 1–7 与附录 A.1–A.4）

完整十维结构化矩阵（任务目标 / 输入 / 执行流程 / 控制变量 / 输出 / 验收条件 / 失败回退 / 可执行性 / 科学合理性 / 资源成本）见 [`phase-review.csv`](../../../../output/data/topic11-remediation-review-20261215T050724Z/phase-review.csv)，核心裁决提炼如下：

- **Phase 1（11.5 数据诊断）→ 升级为“增量诊断 + Gate 0 范围冻结门”**：R1 独立验收包已穷尽 15 层覆盖差集与 114 项基础盘点，Phase 1 不必重复造轮子，只需补齐 5 项增量离线深挖（`C-01` `w[400:700]`、`B-01` 92 组、`D-05` 格式化拆解、30/30 对称 IEEE、UTC Bartlett 展开），并把原 `§4.2` 复用与范围决策整体前移至此阶段末尾由作者签字冻结（Gate 0），杜绝先开发后选范围。
- **Phase 2（11.6 设计与实现）→ 大幅瘦身并修齐真实源码漏洞**：严守 `task-spec.md:L440` 保持 `pack_cli.py`/`remote.py` 100% 只读，用独立纯标准库入口 `./scripts/topic11.sh`；物理文件级拆三层哈希；落地 5 项零板端耗时离线修复、5 条 ~150 LOC 防护栏（含纯 stdlib `<30 MiB` 父进程与删 `_refresh_verified_fp32_record`）、外部 OS 观测器与 ~25–30 条 `<10 s` Tier-1 `CheckCode` 快测（移出 68 例 215 s 矩阵）。
- **Phase 3（Pilot）& Phase 4（标定与冻结）→ 按 Gate 0 路线分流，取消双死锁**：在首选 **方案 B+** 下，无需跑 2.09 h 重型 Pilot 或重复 `quick+smoke`，合流为 15W 下 **5 min 硬件双脉冲与 `SM==4` 自检** + `signed_waiver.json` 锁定；仅在未来启用双档重测（方案 C1-Pruned）时，才启用 `B-04` 现态 10W→5 s 免重启切 15W 的 45–65 min 确定性 Pilot（`select_parameters()` + `max_pilot_cycles=2`）。
- **Phase 5（`verification`）→ 引入分级 `evidence_mode` 与零抽窗混合验签**：方案 B+ 使用 `evidence_mode="inherited_r1_acceptance"` 继承 R1 116 条保真（0 min 重跑），仅花 **6–10 min** 对 A.2 洁净加载器做零抽窗等价对齐（0-bit 哈希 + 700 窗 `os.pread` 0-bit + 新纯 TRT 离散全 700 窗 `argmax` + 核心 Q3 对齐）；彻底废除 15W/10W 分档建引擎；`verification.json` 拆分静/动态指纹确保正常切档不误失效。
- **Phase 6（`run`）→ 聚焦 15W 单档 4 层 UMA 内存（+ 推荐 6 min 主角外部功率抽检）**：仅跑 12–13 核心 Q3 + 4 空壳（37 路径 / 49 启动，`~8–9 min`，`bartlett` 置尾，`weights_only.pt` + `ctypes libcudart` 纯 TRT，按轮随机序）+ 推荐 `+6 min` 外部无 GIL 主角功率抽检；删除 A.3、原 A.4、666 时延重跑与 276 功耗重跑。
- **Phase 7（11.11 复审与交付）→ 保留成熟框架，解除哈希死锁并植入期刊红线**：改为最终 1 次收口 `smoke`（允许 `analysis_code_sha256` 反映绘图/报告修订）；落地 4 字段分离签收、3 项离线统计标配、4 条 *Ocean Engineering* 审稿红线，以及仓库全量技术报告与论文精简 Table 4 / Fig 12 分层交付。

---

## 3. C-E01 至 C-E05 科研方法论与论文结论边界总表

综合 Agent A（[`agent-a/round1_ce_matrix.csv`](../../../../output/data/topic11-remediation-review-20261215T050724Z/agent-a/round1_ce_matrix.csv)、[`agent-a/round2_cross_review.md`](../../../../output/data/topic11-remediation-review-20261215T050724Z/agent-a/round2_cross_review.md)）及全组交叉核验：

| 研究问题 | 当前计划设计 | 实际可验证内容（方案 B+ 后） | 尚未控制/物理受限的混杂因素 | 所需的最小补充实验 | 可接受的 *Ocean Engineering* 论文结论边界 |
| --- | --- | --- | --- | --- | --- |
| **C-E01 体积与内存** | A.1 活跃张量 + A.2 171 启动保留优化器 `VmRSS`/`VmHWM` | CPK 活跃张量 `0.68–0.92 MiB`、ONNX `1.02–1.40 MiB`、TRT `3.39–3.74 MiB`；**方案 B+ 补齐全 12–13 核心 Q3 洁净 4 层 UMA 运行内存（CPU `VmHWM`/稳态 `PSS` + GPU/TRT `DevMem`）与 15W 真实启动/Bartlett `~33–39 s` 展开** | 单档 15W（已由内存几何跨档不变与 R1 UTC 10W `40.57 s` 差 `1.7 s` 充分界定）；Linux 热页缓存启动非冷磁盘启动 | **方案 B+ 15W 49 启动 4 层 UMA A.2（~14 min 含双脉冲 + 6–10 min 对齐）** | CPK-Net 活跃载荷 `<1 MiB` 较外部神经/物理基线小 1–2 个数量级，洁净独立进程 CPU 与 GPU/TRT 运行内存显著低于外部基线，规避 Bartlett Q3 `2.16 GiB` 展开表与 `8.86 GiB` 初始化峰值（CPU 与 GPU/TRT 分列不相加）。 |
| **C-E02 实时性** | R1 666 时延复用 + A.1 合并 P99 + 1 Hz 区分 | CPK `48/48` 完整 2,100 窗零超时（`Q3 12.5%` `trt_accel` `14.58/15.21 ms`、`cpu1` `40.10/47.65 ms`），`47/48` 三轮 CV 合格，`32/48` 实测 1 Hz 零超时；离线双列 `w[400:700]` 证主角 `0.00%` 漂移 | Q3 具 `9 s` 窗/`4.5 s` 中心物理滞后；软件回放非硬实时 WCET；ACA 超时 98.3% 源于未向量化 CPU float64 前端（Stage C 仅 `15.37 ms`）；GPU/TRT 下 `cpu_threads=None` 致 Stage A 快 10%–30% | **0 min（全离线双列 P99 + 四层时延与 Stage A/C 拆表）** | 在 Jetson Orin NX 15W/10W 1 Hz 软件回放中，CPK-Net 在全后端实现完整 2,100 窗零超时且 `cpu1`/`trt_accel` 具高重复性；严禁宣称硬实时 WCET 或“ACA 算法不可行”，必须分列 Stage A/C 与 `4.5 s` 声学窗滞后。 |
| **C-E03 后端与 CPU 对比** | 复用 R1 + A.4 108 组 `interop=1` + 图 1 3D 前沿 | PyTorch Eager GPU → TRT 加速 `4.57×–9.38×`；纯 CPU 下 `cpu1` 全面优于并稳于默认 `cpu4`（`44/44 cpu1 CV <= 2.62%`）；在稳定后端（`cpu1`/`trt_accel`）位于 3D `(MAE, Latency, Footprint)` 低体积高精度拐点 | R1 49 引擎建于 `MAXN_SUPER` (8-SM) 跑于 4-SM；TRT-FP16 神经网对比 Eager-FP32 GRNN/Bartlett；`seed=2026` 单事件 S5；`cpu4` 12 组波动保留原值不作单因归因 | **0 min（撤回原 A.4；可选 `+22–26 min` `R=5 4×4` 机理注脚或 `+12–15 min` 3 模型 4-SM 探针）** | 在本平台与 `MAXN_SUPER` 构建 TRT 10.3 条件下，CPK-Net 经 TRT 获 `4.57×–9.38×` 加速、单核 `cpu1` 较默认 `cpu4` 显著提速稳态，居稳定后端 3D 非支配前沿高精度轻量拐点；图 1 保留并显著标记 `cpu4` CV 失败点。 |
| **C-E04 稀疏密度与能耗** | 复用 R1 276 功耗 + A.3 固定权重检索 | 15W→10W 满载单窗**增量**能耗 `46/46` 降（CPK Q3 `trt_accel` `16.11→12.43 mJ`），但含空闲底座**总能耗 `35/46` 反升**；1 Hz `VDD_IN` 位于 `4.92 W` SoM 空闲底噪附近（`<0.16 W` 检出限）；稀疏化缩减 CPK 活跃载荷 `24.5%–26.3%`；GRNN Q3 提供清晰检索缩放对照（`6.2×–6.6×` 提速） | CPK 检索仅占 `0.36%–1.13%` MACs（能耗差低于 1 LSB 11×–70×），**结构性不可测**；R1 功耗表 `cpu1` 外部基线 `0/11`；`B-01` 致 `cpu1`/`gpu_static` `+3.3%–+8.6%` 保守上偏、`cpu4` 含 398% 自旋；`VDD_IN` 为 SoM 模组输入不含载板 | **0 min（删 A.3 + 离线全跨度梯形修复 `D-05` + `B-01` 上下界；推荐 `+6 min` 15W 外部无 GIL 主角抽检）** | 15W→10W 降低满载增量能耗但在多数变慢组合上推高总能耗；CPK-Net 12.5% 稀疏化主要缩减内存载荷（`-24.5%–26.3%`），因检索仅占 `0.36%–1.13%` MACs 对端到端时延/能耗影响微弱（与 GRNN 形成鲜明对照）；严禁跨线程拿 CPK `cpu1` 比外部 `cpu4` 能耗或宣称 1 Hz 精测节能与整机续航。 |
| **C-E05 跨平台数值保真** | R1 116 路径 + V3/V4 全量重跑 + 双参考审批 | 全 5 前端 12 H5×700 窗离线一致；**30/30 资产板端 IEEE FP32 对 `haiqin` 严格 IEEE 均 `<=2.21 mm`**（零移植缺陷）；4 份 `nativeq-target` 历史 CSV 偏差源自 `(cuDNN TF32 × batch_size)` 耦合；24 份 TRT 加速聚合 `\|ΔMAE\| <= 0.50 m`（CPK `0.037–0.330 m`） | `20/24` `trt_accel` 存在单窗 `>0.50 m` 尾部（CPK 最大 `0.58–2.04 m`）；`0/24` 为纯 FP16；`mtcl_ft_Q1_full` 仅 4/9 节点落 Cask FP32 且从未测速 | **0 min（0 s 离线出 30/30 对称双层 + 删 `F05c` + 5 项代码修复 + `signed_waiver.json`）** | 全部 5 类流式前端与 30/30 资产板端严格 IEEE FP32 与服务端一致（`<=2.21 mm`），双参考对称解释 4 项历史 TF32 偏移（同时保留原单参考方案 `FAIL`）；TRT `--fp16` 混合精度满足聚合 `<=0.50 m` 但如实披露单窗尾部与实际层精度。 |

---

## 4. 主控对 20 项核心设计问题（Q01–Q20）的逐项明确裁决

### Q01. 七阶段总体架构是否合理？是否需要合并或拆分？
**裁决：原七阶段存在结构性倒置与循环死锁，必须重构为“5 主阶段 + 条件分支”。**
- **核心问题**：原稿把“决定保留哪些 R1 数据、是否重测”拖到 Phase 4（`L3/L206`），迫使团队在未决定范围前先耗数周做 Phase 2 全套三端开发与 Phase 3 2.09 h 重型 Pilot，既构成 HARKing 风险又造成严重沉没成本。
- **重构方案**：① **Phase 1 升级为“增量离线诊断 + Gate 0 范围冻结门”**（把原 `§4.2` 前移到此，直接拍板方案 A / B+ / C）；② 在推荐首选 **方案 B+** 下，将原 Phase 3/4/5 合并为单一轻量阶段 **“前置硬件双脉冲自检（5 min）+ 零抽窗 A.2 验签（6–10 min）”**，Phase 6 为 15W 单档 `run`（`~8–15 min`），Phase 7 为复算/重绘/四字段签收与 1 次收口 `smoke`；③ 仅当 Gate 0 明确选择双档高强度方案 C1-Pruned 时，才展开独立的 10W→15W 轻量 Pilot（`max_pilot_cycles=2`）与优化全量 V3/V4。

### Q02. Pilot 是否足够轻量？最小可行矩阵应包含哪些模型、后端和参数？
**裁决：原 Pilot 绝不轻量（单档实耗 `2.09–3.94 h`、双档 `2.56–4.6 h`）且覆盖错配（误纳无性能 `mtcl_ft_Q1_full`、漏慢速 `cpu1` 与最差 `cpu4`）。**
- **方案 B+ 最小可行自检（`~5–10 min`，15W）**：仅做 3 件事——① 短命子进程 CUDA `multi_processor_count==4` 与模板硬件核验；② `128 MiB` CPU `mmap/munmap` + `256 MiB` GPU `torch.empty` 双脉冲校验 4 层 UMA 计量与 `50 ms` `pread` 外部观测器（`smaps_rollup` 仅静默栅栏）；③ 若纳入 `+6 min` 功率抽检，顺带在 `cpk_Q3_sparse cpu1` 上执行 4 对平衡 `AB,BA,BA,AB` 外部观测器扰动校验。
- **方案 C1-Pruned 最小可行 Pilot（`45–65 min`，10W→15W）**：剔除 `mtcl_ft_Q1_full`、`20 ms`、A.3 与 `5 ms` `smaps_rollup`；纳入 6 类代表（`cpk_Q3_sparse` 全路径、`bartlett_Q3_fixed` `cpu1`［慢速抽样］+ `gpu_native`［重热载］、`aca_Q3_full` `trt_accel`［长窗］、`ld_Q3_full` `trt_accel`［快爬频］、`mtcl_1dom_Q3_full` `cpu4`［最差 `cpu4`］），仅标定预热 `max(20w, 5s)`、外部观测器 4 对、单次 `50 ms` 原生功率降采样（50/97/200 ms）与自适应冷却。

### Q03. 如何防止根据第一轮结果和 Pilot 结果选择有利参数？
**裁决：建立四道硬性防 HARKing 防火墙。**
1. **研究范围先于上板冻结（Gate 0）**：Phase 1 末尾、未跑任何新板端数据前即书面锁死科学范围、`§0.5` 假设与 `signed_waiver.json`。
2. **仪器参数纯函数确定性选择**：在 Phase 2 预先冻结纯函数 `select_parameters()`，只输入观测开销/脉冲偏差/相移误差/频稳收敛等**纯仪器质量指标**，代码级禁止读取 MAE、时延排名、能耗高低或 CV 通过率。
3. **迭代硬上限**：硬锁 `max_pilot_cycles = 2` 与墙钟预算上限，超限自动回退保守参数，禁止反复微调直至好看。
4. **双栏与负面结果永久保留**：R1 `FAIL`、12 组 `cpu4` 失败、35/46 `E_tot` 反升与 `20/24` 加速单窗尾部永久保留并对称披露。

### Q04. 哪些参数应提前固定，哪些可以通过 Pilot 确定？
**裁决：能由物理常数、源码契约与 6,200 份 R1 数据直接定界的参数必须提前固定，绝不浪费板端 Pilot。**
- **提前直接固定（15 项）**：全部原预注册硬门槛（`1,000 ms`、`0.05/0.50 m`、`1e-4`、`CV < 10%`、`700` 窗、R7 合并分位数、`B=1`）；INA3221 淘汰 `20 ms`（`AVG=64 / τ=422.4 ms`）、满载 `200 ms`/`60 s` 取后 `45 s`、1 Hz 互质 `97 ms`（禁用 `200 ms`）、`1 LSB = 158.7 mW` 定量门槛、三元低动态功耗门禁；A.2 `smaps_rollup` 静默栅栏与 `bartlett` 置尾、`SM==4` 硬校验、剔除 `cgroup v2 memory.peak`、`max_pilot_cycles = 2`、彻底删除 A.3。
- **仅在对应模块实际执行时由 Pilot/自检确认（4 项）**：① 方案 B+ 必测：CPU `128 MiB`/GPU `256 MiB` 双脉冲捕获率与外部观测器 `50 ms` `pread` 开销；② 方案 B+ 可选（随 `+6 min` 功率抽检）：外部无 GIL 观测器 4 对 `AB,BA,BA,AB` 扰动；③ 仅方案 C：双下界预热 `max(20w, 5.0 s)` 在 10W/15W 的实测收敛与 `local_idle + 2.0°C & <=0.03°C/s` 重载冷却实测时长；④ 仅方案 C：`50 / 97 / 200 ms` 外部进程自开销差异。

### Q05. 哪些数值阈值具备科学依据，哪些只是未经验证的经验值？
**裁决：详见 [`parameter-review.csv`](../../../../output/data/topic11-remediation-review-20261215T050724Z/parameter-review.csv) 全部 23 项逐条定性，核心区分如下：**
- **具备坚实物理/统计/工程依据**：`1,000 ms`（1 Hz 周期）、`AVG=64 / τ=422.4 ms` 与 `158.7 mW` LSB（TI `SBOS576` + R1 66 条衰减拟合）、`97 ms` 互质去锁相（R1 258 条实证 `1.79 mW`）、`n >= 368`（分布无关双侧 95% 顺序统计量 P99 数学下界）、`L >= 2.5–3.0 s`（Geyer IPS `P90 VIF = 12.89×`）、`max(20w, 5.0 s)`（R1 `nvhost_podgov` 最长爬频 `3.20 s`）、`R >= 5`（A.4 池化 Fisher 功效由 `17.2%` 升至 `64.8%`）、三元低动态门禁（R1 92 组 100% 精准分离）、`SM == 4`（L4T `tpc_pg_mask=252`）、`quick.py 240 s` 约束。
- **已被证伪或无充分依据的原计划经验值（已修订/删除）**：`相邻 20 窗中位漂移 ≤3%`（假通过率 `91%–100%`）、`3 对绝对中位数 ≤2%`（零开销假拒率 `27%–96%`）、`20 ms` 功率采样（零 `N_eff` 增益）、`5 ms` RSS 与活跃期 `smaps_rollup`（`TASK_RSS_EVENTS_THRESH` 与锁争用）、`15 s` 满载候选（偏 `0.250 W`）、`空块 P95 × 20`（偷换信噪比对象）、`固定 30 s/+3°C 冷却`（空耗 2.3 h 且漏放 `bartlett` `+2.81°C` 热残留）。

### Q06. 是否需要设置独立的 Pilot 参数确认集？
**裁决：视路线分层——方案 B+ 不需要独立确认集；仅方案 C 才需要，且不能简单平移起点。**
- 方案 B+ 仅跑 `~5 min` 确定性硬件双脉冲自检（128 MiB/256 MiB 物理内存注入，非数据拟合选参），不存在统计过拟合，无需额外确认集。
- 若未来执行方案 C 的统计标定，**必须隔离筛选与确认**：因 R1 `mmap` 在 `w=99→100` 存在 `+1.67%–+5.36%` 缺页阶跃（`C-06`），不能随意平移起点；应固定用 `w[0:350]` 筛选、`w[350:700]`（含 2–3 个留出配置）确认，且将 `B-04` 10W→15W 跨档复核计入 `cycle 1` 内。

### Q07. Verification 必须验证哪些项目？哪些项目可以复用历史验证结果？
**裁决：核心原则为“改动谁、验证谁；未动前向内核则凭强哈希继承 R1 独立验收”。**
- **方案 B+ 必验项（总计 ~6–10 min + 5 min 双脉冲）**：① 核验 R1 验收包与封存原件哈希（`c28e49a9...`、`978b3cbf...`）+ 静态签名 `signed_waiver.json`；② 短命子进程运行态 `SM==4` 与目标 15W 模板；③ A.2 洁净加载器零抽窗对齐（`weights_only.pt` 0-bit `state_dict` 哈希 + `discrete_refs/*_grid.json` 哈希 + 全 700 窗 `os.pread` vs `mmap` 0-bit 单测 + 新纯 TRT 离散全 700 窗 `B=1` `argmax` + 核心 Q3 对齐［ACA 走 H5 700 窗 + 5 窗流式接线］）；④ CPU/GPU 双脉冲 4 层 UMA 计量校验。
- **可安全复用的历史证据**：在 `inference_kernel_sha256`、原始资产权重、前端算法、参考 CSV 与 R1 引擎均未改变前提下，R1 独立验收包已零导入复核的 **5 类前端 12 H5×700 窗、116 条正式保真路径与 49 份引擎构建审计** 100% 通过 `evidence_mode="inherited_r1_acceptance"` 安全继承，**0 min 重跑**。

### Q08. 全量 verification 是否会与正式 run 产生大量重复计算？
**裁决：会！原计划书存在极其严重的重复计算与验证倒挂。**
- F 组与 H 组独立精算证实：原稿 V4 116 路径重跑需 `4.45–6.2 h`，其中早已 100% 超时证伪的 ACA 前端 Stage A 重复计算 21 遍独吞 `243.6 min`（`65.6%–83.8%`），导致原方案 C1 前置验证机时（`7.88 h`）竟是 Phase 6 新增有效测量（`1.83 h`）的 **4.3 倍**！
- **解法**：方案 B+ 通过 `inherited_r1_acceptance` 将验证压至 `~6–10 min`；即便在方案 C 需重跑全量 V3+V4 时，采用 V3 700 窗 ACA 临时缓存（封存前删除、`run/pilot` 禁用）+ V4 7 窗 `{0,1,57,233,467,698,699}` 0-ULP 实时接线 + 文件级哈希复用，也可无损压缩 **72%–90%**（`6.2 h → 25–105 min`）。

### Q09. 正常切换 15W/10W 后应重新验证哪些内容？
**裁决：绝不作废 `verification.json`、绝不重跑 V3/V4 数值保真、绝不重建 TRT 引擎。**
- 15W 与 10W 共享完全相同的 4-SM / 612 MHz GPU（`tpc_pg_mask=252`），切档仅改变 CPU 上限（`1420.8 ↔ 1190.4 MHz`）与 EMC 上限（不限 ↔ `2133 MHz`）。
- 切档后仅需执行 3 项只读/轻量检查（`<1 min`）：① 运行 `check-mode --expected-mode <mode>`（核验 `nvpmodel` 模板、在线核 `0-3`、CPU/GPU/EMC 上限、短命子进程 `multi_processor_count==4`、桌面无自动更新进程），追加写入 `sessions/session_NNN/mode_check.json`；② 校验 `static_device_software_fingerprint` 零变化；③ 采集新档独立的空闲功率与温度基线（严禁沿用上一档基线）。

### Q10. TensorRT 引擎是否需要分档构建？
**裁决：坚决不需要（8/8 全票否决 15W/10W 分档双引擎），且确立“重建 4-SM 引擎 ↔ 重跑 TRT 性能表”强绑定原则。**
- **硬件实证**：15W 与 10W 拥有完全相同的 GPU 拓扑（4-SM / `tpc_pg_mask=252` / 612 MHz）；B 组用 R1 末 200 窗证毕全部 Q3 模型（含 `154 MiB aca +0.15%`、`2.16 GiB bartlett +1.71%`）跨 15W/10W 均不受 10W `2133 MHz` EMC 制约，分档建两套不同 `engine_sha256` 引擎徒增混乱。
- **8-SM vs 4-SM 处置**：重编 49 份 4-SM 引擎不仅需 `~1.4 h`，还会级联作废 R1 全部 102 条 TRT 时延与 72 条 TRT 功耗（再增 `~5–8 h`）。因此方案 A/B+ **沿用 R1 8-SM 引擎并显式披露非同档调优**；仅当作者高度担忧审稿人 `M-IMP-03` 质疑时，才勾选可选的 `12–15 min` 3 模型 4-SM 灵敏度探针（启用共享 Timing Cache，触发门槛严格锚定主力 `cpk_Q3_sparse >5%–10%`）。

### Q11. 第一轮 12 条历史 FP32 保真失败应如何科学处理？
**裁决：采取“0 秒离线 30/30 对称双层报告 + 永久保留原单参考 `FAIL` + 删除 `F05c` 自动豁免 + 静态签名 `signed_waiver.json`”。**
- 经 F 组与主控核实，`bundle_manifest.json` 已完备保存全 **30/30** 资产的 `haiqin` 严格 IEEE FP32 参考 CSV。
- 由此可在 0 秒内生成对称两层结果：① **层 1（跨平台移植等价性，30/30 全对称）**：全部 30 资产板端 IEEE FP32 对 `haiqin` IEEE 偏差 `<=2.21 mm`（6 离散模型 `0.00 mm`），彻底证明板端零移植/导出缺陷；② **层 2（历史训练期对照）**：如实报告 80/92 直过历史 CSV、12/92（4 份 `nativeq-target`）超 `0.50 m` 源自历史运行期默认 `cuDNN TF32 × batch_size` 耦合（B 组 320 格登记为事后补充证据），永久保留原单参考方案 `FAIL`；③ 删除 `summary.py:L1183-1195` (`F05c`) 自动豁免，改由作者在 Gate 0 签署 `signed_waiver.json` 明确批准论文采用双层口径。

### Q12. CPU4 重复性失败是否必须通过补测解决？
**裁决：不需要通过补测解决，且原计划书附录 A.4（108 组两档 `interop=1`）必须彻底废除。**
- **原因**：① 论文部署与 C-E03 的真正工程结论是“在 ARM 4 核边缘端，单线程 `cpu1` 全面更快且极稳（`44/44 cpu1 CV <= 2.62%`，`CPK Q3 cpu1 CV <= 0.79%`），部署时应显式设单线程或用 `trt_accel`”，保留 R1 12 组默认 `cpu4` 失败原值反而是支持该工程洞见的真实负面证据；② 原 A.4 仅测 `set_num_interop_threads(1)` 对单流 Eager 无效（纯串行 5 算子 GRNN 仍 `12.6%–25.2%` 失败直接证伪），且 `R=3` 叠极值筛组有 `34%–79%` RTM 假转 PASS 风险。
- **处置**：方案 B+ 主线删除 A.4（`0 min`），撤回原报告“100% 归因 `libgomp/schedutil`”的过度断言；仅当作者确需机理注脚时，才勾选独立可选包 `15W 4 配置（含 niu_Q3_full/freq_Q3_full 对照）× 4 策略（含 OMP_WAIT_POLICY=PASSIVE+GOMP_SPINCOUNT=0 与 OMP=3+OPENBLAS=1）× R=5` 同期穿插 200 窗（`~22–26 min`，严禁欠功效 `R=3`）。

### Q13. RSS 和 CUDA 峰值应如何定义，才能代表真实部署资源需求？
**裁决：在 Jetson 统一内存（UMA）上严禁只报 `VmRSS/VmHWM` 或与 `torch.cuda.*` 简单相加，必须采用“洁净加载器 + 4 层 UMA 分离口径”。**
- **核心发现**：主控与 E/B 组实证 `cudaMalloc`/`nvmap` 对 Linux `VmHWM/smaps_rollup` 完全不可见（`bartlett` `CUDA 9,076 MiB` 而 `peak_rss 902.5 MiB`），且 R1 加载器把 `229–231.5 MiB` Adam 优化器与 347 MiB `.pt` 取 256 B 网格的伪峰混入 `VmHWM`，外加 `bartlett` 退出后 `1.8 GiB` `nvmap` 跨进程残留。
- **标准定义**：① 权重与加载路径洁净化（PyTorch 用 0-bit 校验 `weights_only.pt` 消除反序列化优化器峰；TRT 直读 `discrete_refs/*_grid.json` 并用 `ctypes libcudart` 建纯 TRT 无 PyTorch 空壳；`bartlett` 置每轮最末；纯 stdlib `<30 MiB` 父进程）；② 4 层同步落盘：主机进程 CPU 内存（`VmHWM` 全程真峰 + 静默栅栏 `smaps_rollup` `PSS/RSS/RssAnon/RssFile/Private_Dirty`）、PyTorch CUDA（`allocated/reserved`）、TRT 设备内存（`engine.device_memory_size_v2`）、系统级 UMA 净增量（`cudaMemGetInfo` + `/proc/meminfo` `MemAvailable`/`NvMapMemUsed`，剔除内核 `5.15` 不支持的 `cgroup v2 memory.peak`）；③ **论文 Table 4 以清晰双列/双数呈现**：“活跃张量/磁盘载荷 + 洁净主机 CPU 稳态 `PSS`（注 `VmHWM`）+ GPU/TRT 峰值设备分配”（显式声明两者不直接相加，附空壳基线）。

### Q14. 单窗增量能耗、总能耗、1 Hz 功耗中，哪些应作为主要指标？
**裁决：三者刻画不同部署物理问题，必须并列分口径报告、严禁择一或相互替代，且须锁定 SoM 模组输入（`VDD_IN`）口径。**
1. **满载单窗增量能耗 `E_inc`（`mJ/窗`）**：反映算法动态计算与访存效率（15W→10W 下 `46/46` 全降），作为算法能效比较主指标之一，但须在低动态区（`ΔP < 0.80 W`）配 `±0.5 LSB·T_win` 硬件误差带与三元复合门禁。
2. **满载单窗总能耗 `E_tot`（`mJ/窗`）**：反映包含 `~4.92 W` SoM 静态底座后的“每完成一帧实际消耗电能”（15W→10W 下 `35/46` 因变慢而反升！），**必须与 `E_inc` 并列为主指标**，破除“降功耗档必然更省电”的误区。
3. **1 Hz 实时回放 `VDD_IN` 模组总输入功率（`W`）**：反映实际 1 Hz 周期性水下工作态的 SoM 连续功耗（CPK `trt_accel` 与 `cpu1` 均紧贴 `~4.92 W` 静态底噪），作为真实 1 Hz 工况主指标，但对 `68/86` 组低于 1 LSB 的轻载增量仅报 `<0.16 W` 检出限上界，严禁外推整机/含载板续航。

### Q15. 当前 INA3221 的测量能力是否足以支撑低占空比节能结论？
**裁决：足以支撑大对比度满载能效排序、15W→10W 增/总能耗剪刀差及 1 Hz 近底噪上界结论；绝不足以支撑低占空比 1 Hz 精确算法增量节能百分比或轻量模型间 `<15%` 精细排序。**
- **硬物理证据**：Orin NX INA3221 硬件配置为 `AVG=64`（实测 `τ = 0.4241 s`, `f_-3dB = 0.377 Hz`）与 `8 mA / 158.7 mW` 量化台阶。`CPK-Net Q3 sparse trt_accel`（~1.5% 占空比）的 1 Hz 理论增量仅 `12.4–16.1 mW`（相对 1 LSB `SNR = -10 dB`），R1 `68/86` 组（204/258 条）`|ΔW_1Hz| < 1 LSB`；且任何软件高频轮询（如 `20 ms`）都无法突破硬件模拟滤波与 8 mA LSB。
- **结论边界**：只要论文主张严格限定在板载有效动态区（满载 `ΔP >= 0.50 W`、1 Hz `ΔW >= 0.32 W` 或报告 `<0.16 W` 上界），**无需外接功率仪器**；仅当审稿人强制要求低占空比 1 Hz 精确算法增量、轻载 `<15%` 精排或含载板整机续航时，才必须引入外接 `<=0.5 mA / >=1 kHz` 高精度直流功率分析仪。

### Q16. 原型检索独立实验（附录 A.3）是否值得开展，应该怎么做？
**裁决：不值得开展，8/8 专业组全票一致建议彻底删除附录 A.3（`0 min`）。**
- **证据**：① 代数上 CPK-Net 检索仅 `178·M` MACs（Q3 `M=560→71` 仅占整网 `0.36%`，理论能耗差低于 INA3221 1 LSB 达 `11×–70×`）；② Eager `gpu_static` `cudaEvent` 测微秒级算子 `>99%` 是 ARM CPU Python 发射延迟（`600–1,200 µs`，`SNR < 0.01`）；③ 原方案存在 `floor()` 抽样 100% 内点错位、漏计 `s_max/ent` (L623–625)、A78AE `64 KiB L1D` 紧循环假缓存放大及 `20×` 空块比统计学谬误；④ 即使完美重写，在真实部署中也是 `<0.25 ms` 的不可感知微项。
- **正确闭环**：在报告中用精确代数占比（`0.36%–1.13%` MACs）+ 静态活跃载荷缩减（`-24.5%–26.3%`）+ `GRNN Q3` 显式检索缩放反事实（提速 `6.2×–6.6×`、增耗降 `5.0×–6.4×`）完整闭环 C-E04 与 `M-IMP-07`。

### Q17. 如果修改测量代码，哪些第一轮数据仍可保留？
**裁决：基于物理文件级三层哈希隔离，方案 B+ 仅修改加载器/观测器/离线审计代码而零改动前向数值内核，因此 R1 6,200 份原始文件可保留 99% 以上有效信息（仅淘汰 `0/30` 污染 `peak_rss_mib` 与剥离 `cpu4` 定量能耗）：**
- **116 条保真与 5 类前端**：`inference_kernel_sha256` 零改动 → **100% 保留**（0 s 离线补出 30/30 对称双层表）。
- **666 条时延**：**100% 保留**（零重跑，离线全 222 组对称附报全 2,100 窗 + `w[400:700]` 900 窗稳态 P99 消化 `C-01`，保留 12 组 `cpu4` 失败原值）。
- **276 条有效功耗（经 B/D/主控交叉精修）**：① **无条件保留 `30` 条** + **零 `B-01` 离线全跨度梯形修复 `99` 条**（含全部 72 条 `trt_accel` 与 48 条非 `freq` `gpu_native`）；② **有条件保留 `54` 条**（`cpu1`/`gpu_static`/`freq`，附 `[dP*T_lat, dP*T_pwr]` 上下界与保守上界披露，另以 `+6 min` 外部无 GIL 主角抽检交叉印证）；③ **仅作定性 `24` 条**（10W 8 mA 量化 4 组 + 待签批 `mtcl_ft`）；④ **剥离出定量能耗主张 `69` 条**（受 398% 自旋/双态污染的 `cpu4` 组，在方案 A/B+ 主推 `cpu1`+`trt_accel` 下 **板端功耗重采 = `0 条`**）。
- **30 份静态资源**：活跃张量、磁盘文件、CUDA 分配 **100% 保留**；仅 `peak_rss_mib`（0/30 有效）彻底退入历史列，由方案 B+ 洁净 4 层 UMA A.2 替代。

### Q18. 在什么条件下必须全量重跑？在什么条件下仅需专项补测？
**裁决：建立明确的硬性触发边界，严禁将审计合规瑕疵误判为全量重跑条件。**
- **必须全量重跑的 4 项硬触发条件**（满足任一条且涉及论文核心主张时才触发）：① 改动共用流式前端、模型前向计算图或数值精度契约且导致预测偏移超 `0.05/0.50 m`；② 审稿人/作者强制要求将全部 49 份 TRT 引擎在 4-SM 15W 下重建（强制联动重跑全部 102 条 TRT 时延 + 72 条 TRT 功耗）；③ 发现底层原始数据存在真实篡改、窗序错位、硬件错档或跨配置错绑（R1 独立验收已证实 0 发生）；④ 审稿人强制要求消除 `B-01`（`+3.3%–+8.6%` `cpu1`）或 `C-01`（快基线 `+5%–+20%` P99）的离线敏感性边界并要求全矩阵新数据。
- **仅需专项补测（方案 B+）的条件（当前实际状态 100% 吻合）**：底层 6,200 文件完整性无损、核心主角（`CPK-Net Q3` `trt_accel`/`cpu1`）`C-01` 偏移 `0.00%` 且 `trt_accel` `B-01` 偏移 `-0.14%`、仅缺失独立维度指标（洁净 4 层 UMA 运行内存 `M-BLK-11`）及若干可 0 h 离线修复的代码/统计/图文实错。

### Q19. 如何定义第二轮最终 PASS，同时完整保留第一轮 FAIL？
**裁决：实行“物理只读隔离 + 四字段分离裁决 + 静态签名豁免”三重治理机制。**
1. R1 目录 `output/data/topic11-jetson-edge-summary/` 与 `summary.json = FAIL` 写入 `PROTECTED_OUTPUT_DIRS` 永久只读，任何 R2 脚本触及即报错退出。
2. R2 `summary.json` 与独立验收报告取消含混的单一顶层 PASS，强制输出 4 个独立字段：`r1_strict_original_spec_status = "FAIL"`、`r2_supplement_engineering_status = "PASS|FAIL"`、`r2_frozen_paper_scope_status = "PASS|FAIL"` 及机器可读 `r1_reused_performance_caveats[]`。
3. 仅当 R2 冻结范围内的全部必测项双向差集为零、独立复算无未解释差异、30 项发现逐一登记结案、4 条期刊红线与 3 项离线统计标配全部落地、Tier-1 与收口 `smoke` 全绿且 `signed_waiver.json` 哈希有效时，才签发 `r2_supplement_engineering_status = PASS` 与 `r2_frozen_paper_scope_status = PASS`，据此解除论文仓只读锁。

### Q20. 从研究价值、工程可靠性和实验成本综合考虑，你推荐的最终方案是什么？
**裁决：主控正式推荐以融合版“方案 B+（含 `+6 min` 外部无 GIL 主角功率抽检）”作为最终实施方案。**
- **组成与预算**：
  - **全部离线工作（`0 h` Jetson / `~25–35 min` haiqin）**：5 项核心数值/审计代码修复（删 `F05c` + 5 重 TF32 + ULP + 四级 TRT + 离散 `argmax`）+ 独立入口 `./scripts/topic11.sh` + 分层哈希 + 5 条 ~150 LOC 防护栏 + Tier-1 `<10 s` 25–30 条 `CheckCode` 单测 + R1 全量离线重算（30/30 对称双层、`w[400:700]` P99、`B-01` 上下界、`D-05` 梯形、分层 Bootstrap CI）+ 重绘 3 图 + 全面勘误报告与索引 + 1 次最终收口 `smoke`。
  - **15W 单档手术式板端补测（总计 `~0.48–0.55 h` ≈ `29–33 min`；保守 `~0.65–0.80 h`；仅 1 次 5 s 免重启 `10W→15W` 切档）**：
    1. `5 min` 前置硬件自检（短命子进程 `SM==4` + `128 MiB` CPU & `256 MiB` GPU 双脉冲 4 层 UMA 自检）；
    2. `6–10 min` 零抽窗 A.2 洁净加载器等价验签（0-bit 哈希 + 700 窗 `os.pread` 0-bit + 新纯 TRT 离散全 700 窗 `argmax` + 核心 Q3 对齐）；
    3. `8–9 min` 正式 4 层 UMA A.2 采集（12–13 核心 Q3 + 4 空壳 = 37 路径 / 49 启动，`weights_only.pt` + `ctypes libcudart` 纯 TRT，按轮随机序，`bartlett` 置尾，同步记录 15W Bartlett 真实展开耗时）；
    4. `6 min` 外部无 GIL 观测器 `15W cpk_Q3_sparse {cpu1, trt_accel}` 功率抽检 + 4 对 `AB,BA,BA,AB` 观测扰动印证（同步交叉验证 `B-01` 上下界）；
    5. `3 min` 原子封存（零 `.tmp*` + 双向清单）与 `rsync --checksum` 回传。
  - **正交可选扩展开关（默认 OFF，由作者在 Gate 0 按审稿防御偏好勾选）**：① `+12–15 min` `B-08` 3 模型 4-SM TRT 灵敏度探针；② `+22–26 min` `15W 4×4×R=5` 200 窗 `cpu4` 机理诊断（严禁 `R=3` 折衷）。
  - **无板端条件兜底**：若近期无法独占 Jetson 30 分钟，可直接无缝退回 **方案 A（`0.00 h` Jetson）**（删除 Table 4 污染 RAM 列，其余完全一致），先完成 28/30 发现闭环与投稿准备。

---

## 5. 审阅全套交付物索引

- **执行摘要**：[`executive-summary.md`](../../../../output/data/topic11-remediation-review-20261215T050724Z/executive-summary.md)
- **完整审阅总报告（本文件）**：[`review.md`](B-01-report-remediation-review.md)
- **主缺陷台账（36 项去重发现：`15 P0 / 12 P1 / 6 P2 / 3 P3`）**：[`findings.csv`](../../../../output/data/topic11-remediation-review-20261215T050724Z/findings.csv)
- **逐阶段十维审查表（Phase 1–7 + 附录 A.1–A.4）**：[`phase-review.csv`](../../../../output/data/topic11-remediation-review-20261215T050724Z/phase-review.csv)
- **全量测量参数与阈值审查表（23 项）**：[`parameter-review.csv`](../../../../output/data/topic11-remediation-review-20261215T050724Z/parameter-review.csv)
- **备选方案并列定量对比表（A / B+ / C1-Pruned / 原 C1 / 原 C2）**：[`experiment-scope-comparison.csv`](../../../../output/data/topic11-remediation-review-20261215T050724Z/experiment-scope-comparison.csv)
- **`verification` / `run` 工程契约规范**：[`verification-contract.md`](../../../../output/data/topic11-remediation-review-20261215T050724Z/verification-contract.md)
- **多智能体交叉质询与主控独立复核台账**：[`cross-review.md`](../../../../output/data/topic11-remediation-review-20261215T050724Z/cross-review.md)
- **原计划书逐节修订建议稿（只读未改原件）**：[`recommended-revision.md`](../../../../output/data/topic11-remediation-review-20261215T050724Z/recommended-revision.md)
- **主控基线与独立复核证据**：[`evidence/`](../../../../output/data/topic11-remediation-review-20261215T050724Z/evidence/)
- **8 个独立专业审阅组完整初审与二轮收敛报告**：[`agent-a/`](../../../../output/data/topic11-remediation-review-20261215T050724Z/agent-a/)、[`agent-b/`](../../../../output/data/topic11-remediation-review-20261215T050724Z/agent-b/)、[`agent-c/`](../../../../output/data/topic11-remediation-review-20261215T050724Z/agent-c/)、[`agent-d/`](../../../../output/data/topic11-remediation-review-20261215T050724Z/agent-d/)、[`agent-e/`](../../../../output/data/topic11-remediation-review-20261215T050724Z/agent-e/)、[`agent-f/`](../../../../output/data/topic11-remediation-review-20261215T050724Z/agent-f/)、[`agent-g/`](../../../../output/data/topic11-remediation-review-20261215T050724Z/agent-g/)、[`agent-h/`](../../../../output/data/topic11-remediation-review-20261215T050724Z/agent-h/)
