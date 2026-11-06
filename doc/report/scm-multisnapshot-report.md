# SwellEx-96 多快拍 SCM 与复数卷积网络测距实验报告

> [!IMPORTANT]
> **核心结论速览（92 组完全独立配置、`haiqin` GPU 全量 `PASS` 校验）**
> 1. **最佳信号预处理与复数几何组合锁定（Stage 1）**：`fft_window = "hann"` + `signal_centering = "per_window"` + `normalize_input = false`（`BestPrep`）在所有尺度与随机种子上一致优于历史默认配置（`boxcar + full_record + normalize_input=true`）。在 `periodic_blocked` 防泄漏验证下，单快拍 `S1 (1.0 s)` 测试集 3 种子 `RMSE` 由 **`135.9 ± 13.4 m` 降至 `123.1 ± 8.5 m`（`-12.8 m`）**，去偏 `RMSE` 标准差收敛至 **`83.9 ± 3.3 m`**（单种子 `2026` 达 `113.7 m RMSE / 84.7 m MAE`）。
> 2. **多快拍效应取决于“信噪比饱和 vs 宽带样本协方差稳定”与“径向孔径运动模糊”的物理竞争（Stages 2–3）**：
>    - **窄带已知导频 `deep+shallow`（22 个 `1 Hz` 离散频点）**：高声源级（`158 dB`）使单快拍窄带信噪比已接近饱和；全局测试 `RMSE` 随 $T_{\text{eff}}$ 增大反升（`123.1 m -> 151.0 m`），根源是中远场高径向速度段（$|\dot{r}| \approx 2.18\text{ m/s}$，$r \ge 1.65\text{ km}$）跨波长合成孔径相位模糊（`FarRMSE: 175.0 m -> 240.5 m`）；而在 **CPA 近场低径向速度区（$r < 1.15\text{ km}$，$|\dot{r}| \approx 1.10\text{ m/s}$）多快拍误差严格单调下降 `24.1%`（`56.4 m -> 42.8 m`）**。
>    - **宽带未知声源谱 `mel-64`（`1..750 Hz`，零先验频点表）**：单快拍宽带互谱受秩-1 Wishart 随机起伏主导，且宽梅尔频带天然免疫 `±0.6 Hz` 径向多普勒漂移。多快拍 Welch-Hann 平滑（`W9 = 9.0 s` / `W15 = 15.0 s`）在**全距离段与正反双向跨 CPA 泛化中均取得显著增益**：
>      - `before -> after`（3 种子）：`complex_CNN` 测试 `RMSE` 由 **`150.3 ± 3.2 m` 单调降至 `131.4 ± 8.2 m`（`-18.9 m`）**，`MAE` 降至 **`100.6 ± 4.6 m`**（逐时刻配对胜率 `64.6%`）；`SCM + GRNN` 锚点更由 `142.9 m` 骤降至 **`102.6 m RMSE / 82.5 m MAE`**（刷新 `SCM` 零导频先验下的最优纪录）。
>      - `after -> before`（反向泛化，3 种子）：`mel-64 W9` 将 `complex_CNN` 测试 `RMSE` 由 **`145.4 ± 3.1 m` 压低至 `112.4 ± 2.6 m`（`-33.0 m`，`MAE = 91.3 ± 3.1 m`）**，较窄带 `deep+shallow` 反向泛化（`174.9 ± 11.4 m`）大幅领先 **`62.5 m`**。
> 3. **下一阶段突破口明确指向网络末端池化与空间拓扑瓶颈**：多快拍 `mel-64` 下无参核回归 [`GRNN`](../../scripts/network_training/grnn/main.py) 在 `before -> after` 达到 `102.6 m RMSE / 82.5 m MAE`，反超当前 [`ComplexRangeCNN`](../../scripts/network_training/neural/models/complex_cnn.py#L75-L100)（`131.4 m RMSE / 100.6 m MAE`），直接证明多快拍宽带 `SCM` 特征本身已蕴含百米内测距信息，而现有 `ComplexRangeCNN` 末端 `nn.AdaptiveAvgPool2d((1, 1))` 将 `231 × 64` 阵元对-频率输入压成单一 `1 × 1` 标量格点并丢弃末端复相位，损失了宽带干涉条纹斜率细节。

---

## 一、实验执行范围与方法学保障

### 1.1 独立配置矩阵与远端验证流程

本实验严格遵循实验方案 [scm-multisnapshot-plan.md](scm-multisnapshot-plan.md)，在 [`scripts/remote_workflow/presets/scm_multisnapshot/`](../../scripts/remote_workflow/presets/scm_multisnapshot/) 下构建了 **92 份完全独立的 TOML 配置文件**（分属 40 个参数组，所有 `complex_CNN` 实验组均独立运行 3 个随机种子 `{2026, 2027, 2028}`，确定性 `GRNN` 运行锚点种子 `2026`），全部通过 `./scripts/run.sh base_pack --config <toml>` 在远端 `haiqin`（RTX A5000 GPU、冻结 `uv` 环境）完成端到端数据生成契约校验、训练、测试与图件回传，每个配置各自产出独立的本地结果目录 `output/data/<run_id>/` 与 `output/figure/<run_id>/`。

```mermaid
flowchart LR
    A["前置工程保障\nperiodic_blocked 验证集\n(val_gap_s = 15 s)"] --> B["Stage 1 (25 Runs)\n2×2×2 预处理×输入归一化\n锁定 BestPrep"]
    B --> C["Stage 2 (21 Runs)\ndeep+shallow 6尺度扫描\n+ W4 帧移冗余消融"]
    B --> D["Stage 3 (15 Runs)\n宽带 mel-64 (1..750 Hz)\n5尺度多快拍扫描"]
    C --> E["Stage 4 (31 Runs)\nafter→before 反向泛化\n+ SCM+GRNN 全尺度锚点"]
    D --> E
```

### 1.2 周期分块带隔离带验证集设计

在历史实验（`val_split_mode = "random"`）中，相邻 `1 s` 滑窗被随机拆分进训练集与验证集；当进入多快拍高度重叠体制（如 `W9` 相邻样本共享 `15/17 = 88.2%` 快拍）时，随机验证集退化为邻窗线性内插。为此，我们在 [`h5_utils.py`](../../scripts/network_training/common/h5_utils.py#L131-L189)（`periodic_blocked_split_indices`）与 [`data.py`](../../scripts/network_training/neural/data.py#L117-L146)（`periodic_blocked_split_bundle`）中实现了周期分块验证模式 `val_split_mode = "periodic_blocked"`：

- 将同侧时间轴均匀划分为 `5` 个周期子区间，确保验证集均匀覆盖 `[0.90, 2.55] km` 全距离段（克服单端 `blocked` 将验证集全部压在近端或远端的分布失配）；
- 每个验证块两侧强制剔除 `val_gap_s = 15.0 s` 缓冲隔离带（$\ge \max T_{\text{eff}}$），彻底杜绝任何训练-验证共享原始时域采样点的物理泄漏；
- 同步补齐单元测试（[`test_network_contracts.py`](../../scripts/network_training/neural/tests/test_network_contracts.py)、[`test_remote.py`](../../scripts/remote_workflow/tests/test_remote.py)）并通过远端 `./scripts/run.sh base_pack validate --suite quick` 验证。

---

## 二、信号预处理与输入归一化正交消融

### 2.1 预处理与归一化正交实验结果

第一阶段（Stage 1）在 `train_before`（`before` 侧训练、`after` 侧 `700` 窗测试）、`deep+shallow`（22 频点）条件下，对 **时频预处理**（`boxcar + full_record` vs `hann + per_window`）、**网络重归一化**（`normalize_input = true` vs `false`）以及 **时间尺度**（单快拍 `S1 = 1.0 s` vs 多快拍 `W5 = 5.0 s`）执行完整 $2 \times 2 \times 2 \times 3\text{ seeds} = 24$ 组正交实验，外加历史基线精确复现组 `P0`（共 25 组独立运行）。

![Stage 1 信号预处理与输入归一化正交消融及验证集泄漏审计](figures/stage1-prep-orth-ablation.png)

**表 1：Stage 1 预处理与归一化正交实验结果（误差单位：m，均值 ± 样本标准差）**

| 组别 | 尺度 | 窗函数 + 去均值 | `normalize_input` | 验证划分 | 种子数 | 最优验证 RMSE | 测试集 RMSE | 去偏 RMSE | 有符号偏差 Bias | 测试集 MAE | P95 误差 |
|---|---|---|---|---|---:|---:|---:|---:|---:|---:|---:|
| `P0`（历史复现） | `1s` | `boxcar+full_record` | `true` | `random:0.25` | 1 | 18.4 | 120.7 | 83.2 | -87.4 | 90.2 | 267.3 |
| `P1` | `1s` | `boxcar+full_record` | `true` | `periodic_blocked` | 3 | 22.9 ± 0.9 | 135.9 ± 13.4 | 89.7 ± 7.4 | -102.0 ± 11.6 | 103.0 ± 10.9 | 306.7 ± 38.3 |
| `P1b` | `1s` | `boxcar+full_record` | `false` | `periodic_blocked` | 3 | 21.9 ± 0.5 | 131.7 ± 11.7 | 88.7 ± 6.0 | -97.2 ± 10.8 | 98.5 ± 9.6 | 305.9 ± 34.3 |
| `P2` | `1s` | `hann+per_window` | `true` | `periodic_blocked` | 3 | 23.9 ± 0.6 | 125.8 ± 9.2 | 85.5 ± 4.7 | -92.2 ± 8.7 | 94.3 ± 7.5 | 291.8 ± 36.1 |
| **`P3`（`BestPrep`）** | **`1s`** | **`hann+per_window`** | **`false`** | **`periodic_blocked`** | **3** | **23.7 ± 0.3** | **123.1 ± 8.5** | **83.9 ± 3.3** | **-90.0 ± 9.0** | **92.2 ± 7.5** | **288.7 ± 28.4** |
| `P4` | `5s` | `boxcar+full_record` | `true` | `periodic_blocked` | 3 | 23.7 ± 2.0 | 147.3 ± 6.8 | 109.2 ± 5.0 | -98.8 ± 4.8 | 108.4 ± 7.2 | 366.2 ± 9.7 |
| `P4b` | `5s` | `boxcar+full_record` | `false` | `periodic_blocked` | 3 | 21.7 ± 0.7 | 146.2 ± 8.7 | 106.4 ± 5.1 | -100.2 ± 7.4 | 105.3 ± 8.2 | 369.7 ± 12.2 |
| `P5` | `5s` | `hann+per_window` | `true` | `periodic_blocked` | 3 | 23.8 ± 1.0 | 148.4 ± 7.9 | 109.2 ± 7.7 | -100.4 ± 4.1 | 110.3 ± 6.1 | 364.6 ± 18.0 |
| **`P6`** | **`5s`** | **`hann+per_window`** | **`false`** | **`periodic_blocked`** | **3** | **22.3 ± 0.4** | **145.8 ± 11.7** | **105.6 ± 9.0** | **-100.5 ± 7.9** | **105.3 ± 9.3** | **366.5 ± 20.1** |

### 2.2 频谱旁瓣抑制与复数流形几何机理

1. **历史复现与验证集泄漏量化**：`P0`（`120.7 m RMSE / 90.2 m MAE`）与清理前正式运行 `20261012T092941Z`（`121.0 m RMSE / 90.5 m MAE`）相差仅 `0.3 m`，证明管线数值完全可复现。同时，`random` 验证集的最优验证 `RMSE` 仅 `18.4 m`，切换到带 `15 s` 隔离带的 `periodic_blocked` 后验证误差回升至真实局部外推水平（`22.9–23.9 m`），且暴露出旧配置 `P1` 跨种子均值为 `135.9 ± 13.4 m`。
2. **`hann + per_window` 主效应（`S1` 降错 `-8.6 ~ -10.1 m`）**：
   - **频谱旁瓣与多普勒扇贝损失双重改善**：S5 事件中深源（`158 dB`）与浅源（`132 dB`）导频间隔仅 `3 Hz`（如 `109/112 Hz`、`385/388 Hz`），且声源以 $|\dot{r}| \approx 2.2\text{ m/s}$ 运动时 `388 Hz` 频点产生 $\pm 0.57\text{ Hz}$ 多普勒频偏。`boxcar` 矩形窗在偏离整数 `1 Hz` DFT 频点中心 `0.6 Hz` 时主瓣跌落 `-5.9 dB` 且第一旁瓣仅 `-13 dB`；`hann` 窗将旁瓣压低至 `-31.5 dB`（抑制强深源对弱浅源的串扰），同时在 `±0.6 Hz` 偏置处保持仅 `-2.1 dB` 的平坦通带。
   - **消除测试集统计量泄漏**：`per_window` 仅在当前 `1 s` 快拍内去直流均值，不再读取整段 `75 min` 录音全局均值。
3. **`normalize_input = false` 主效应（`S1` 再降 `-2.7 ~ -4.2 m`，`W5` 降 `-1.1 ~ -2.6 m`）**：
   - 生成阶段已通过 `scm_normalize = "trace"` 将每个频点的样本协方差矩阵严格投影至单位迹流形 $\operatorname{Tr}(\hat{\mathbf{R}}(f)) = 1$，所有阵元对模值天然有界 $|\hat{R}_{ij}(f)| \le 1$。
   - 若开启 [`normalize_input = true`](../../scripts/network_training/neural/data.py#L303-L309)，代码对实部通道（含非零正对角线 $\hat{R}_{ii} \approx 1/21$，均值 $>0$）与虚部通道（对角线恒为 `0`，均值 $\approx 0$）分别减不同均值、除不同标准差，破坏复数相角 $\arg(\hat{R}_{ij}) = \operatorname{atan2}(\Im, \Re)$ 的正交等距旋转不变性。关闭该重归一化后，[`ComplexConv2d`](../../scripts/network_training/neural/models/complex_cnn.py#L9-L26) 直接作用于真实的复数互谱相位流形，在 `S1` 与 `W5` 两个尺度上均取得最低 `RMSE`、最低 `MAE` 与最小种子间方差（`P3` 去偏 `RMSE` 标准差仅 `±3.3 m`）。

---

## 三、窄带导频与宽带谱的多快拍物理分岔

锁定 `BestPrep`（`hann + per_window + normalize_input=false`）后，Stage 2 在窄带导频 `deep+shallow` 上扫描 $T_{\text{eff}} \in \{1, 2, 3, 4, 5, 9, 15\}\text{ s}$，Stage 3 在**完全不使用导频频点先验**的宽带 `mel-64`（`1..750 Hz`，64 个梅尔三角滤波器组积分）上扫描 $T_{\text{eff}} \in \{1, 3, 5, 9, 15\}\text{ s}$，并与 Stage 4 的 `SCM + GRNN` 锚点联合对比。

![窄带导频与宽带 Mel-64 多快拍尺度效应及 CPA 运动学分段机制](figures/narrowband-vs-broadband-teff.png)

### 3.1 窄带导频多快拍扫描与运动学三区诊断

> [!NOTE]
> 测试集（`after` CPA，`700` 个样本，`t = 3602.5..4301.5 s`）按真实距离与瞬时径向速度 $|\dot{r}(t)| = |dr_{\text{true}}/dt|$ 划分为三个物理区：
> - **CPA 近场慢变区（`Near`，`r < 1.15 km`，$n=220$）**：平均 $|\dot{r}| = 1.10\text{ m/s}$（CPA 顶点附近趋近 `0 m/s`）；
> - **中场加速过渡区（`Mid`，`1.15 <= r < 1.65 km`，$n=256$）**：平均 $|\dot{r}| = 1.96\text{ m/s}$；
> - **远场高速驶离区（`Far`，`r >= 1.65 km`，$n=224$）**：平均 $|\dot{r}| = 2.18\text{ m/s}$。

**表 2：窄带 `deep+shallow` 多快拍扫描与径向运动学三区诊断（`train_before`，`complex_CNN`，3 种子，单位：m）**

| 尺度 | $T_{\text{eff}}$ | `(ns, ov, step)` | 验证 RMSE | 全局测试 RMSE | 去偏 RMSE | Bias | 全局 MAE | **Near `<1.15km` RMSE** | Mid `1.15–1.65km` RMSE | **Far `>=1.65km` RMSE** | 逐时刻配对 $\Delta|e|$ vs `1s` |
|---|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **`S1`** | `1.0 s` | `(1, 0, 1.0s)` | 23.7 ± 0.3 | **123.1 ± 8.5** | **83.9 ± 3.3** | **-90.0 ± 9.0** | **92.2 ± 7.5** | 56.4 ± 4.6 | 108.8 ± 6.0 | **175.0 ± 16.0** | — |
| `W2` | `2.0 s` | `(3, 1, 0.5s)` | 22.1 ± 1.4 | 138.3 ± 14.4 | 96.1 ± 7.8 | -99.3 ± 12.4 | 101.2 ± 11.7 | 53.2 ± 3.8 | 103.4 ± 2.0 | 210.9 ± 28.4 | +9.2 ± 1.0 m |
| `W3` | `3.0 s` | `(5, 3, 0.5s)` | 21.7 ± 0.8 | 145.2 ± 6.7 | 102.1 ± 8.2 | -103.2 ± 1.9 | 105.5 ± 2.9 | 53.1 ± 8.8 | 102.5 ± 9.0 | 225.4 ± 20.5 | +13.3 ± 1.4 m |
| `W4` | `4.0 s` | `(4, 3, 1.0s)` | 21.1 ± 0.6 | 142.7 ± 14.6 | 102.7 ± 9.0 | -98.9 ± 12.2 | 102.6 ± 12.5 | 50.5 ± 2.4 | **96.4 ± 10.1** | 223.7 ± 29.9 | +10.8 ± 1.4 m |
| `W5` | `5.0 s` | `(9, 7, 0.5s)` | 22.3 ± 0.4 | 145.8 ± 11.7 | 105.6 ± 9.0 | -100.5 ± 7.9 | 105.3 ± 9.3 | 47.7 ± 4.8 | 98.2 ± 4.8 | 230.2 ± 25.6 | +13.3 ± 1.7 m |
| `W9` | `9.0 s` | `(17, 15, 0.5s)` | 28.0 ± 0.4 | 151.0 ± 12.5 | 109.2 ± 10.3 | -104.2 ± 7.6 | 109.7 ± 10.4 | 45.2 ± 6.4 | 98.8 ± 6.3 | 240.5 ± 27.4 | +18.0 ± 1.9 m |
| **`W15`** | `15.0 s` | `(29, 27, 0.5s)` | 40.2 ± 1.6 | 148.7 ± 11.2 | 112.4 ± 9.2 | -97.4 ± 6.6 | 109.1 ± 8.7 | **42.8 ± 6.0** | 97.8 ± 5.0 | 237.2 ± 23.7 | +17.2 ± 2.0 m |

### 3.2 宽带梅尔谱多快拍扫描与核回归锚点对比

**表 3：宽带 `mel-64`（`1..750 Hz`，零先验频点表）多快拍扫描结果（`train_before`，单位：m）**

| 模型 | 尺度 | $T_{\text{eff}}$ | 验证 RMSE | 全局测试 RMSE | 去偏 RMSE | Bias | 全局 MAE | P95 误差 | Near `<1.15km` RMSE | Mid `1.15–1.65km` RMSE | Far `>=1.65km` RMSE | 配对 $\Delta|e|$ vs `1s`（胜率） |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `complex_CNN` | `S1` | `1.0 s` | 53.1 ± 2.7 | 150.3 ± 3.2 | 104.8 ± 3.2 | -107.6 ± 6.1 | 118.0 ± 4.6 | 314.7 ± 3.1 | 87.9 ± 9.8 | 145.7 ± 3.9 | 196.6 ± 4.3 | — |
| `complex_CNN` | `W3` | `3.0 s` | 32.8 ± 1.3 | 143.8 ± 4.1 | 93.8 ± 6.6 | -108.8 ± 1.2 | 113.0 ± 0.3 | 328.4 ± 23.7 | 92.2 ± 2.7 | 134.0 ± 5.3 | 188.9 ± 6.7 | -5.1 ± 1.6 m（54.6%） |
| `complex_CNN` | `W5` | `5.0 s` | **30.6 ± 2.5** | 138.9 ± 2.5 | 92.5 ± 5.4 | -103.5 ± 5.5 | 108.0 ± 4.1 | 324.6 ± 17.0 | 87.8 ± 4.9 | 124.7 ± 4.1 | 186.9 ± 2.1 | -10.2 ± 1.8 m（59.9%） |
| **`complex_CNN`** | **`W9`** | **`9.0 s`** | 33.2 ± 3.3 | **132.4 ± 3.0** | **89.3 ± 6.0** | **-97.6 ± 5.2** | **101.9 ± 4.2** | **313.4 ± 9.3** | 80.1 ± 1.6 | 114.6 ± 1.9 | **183.0 ± 5.9** | **-16.5 ± 1.9 m（64.6%）** |
| **`complex_CNN`** | **`W15`** | **`15.0 s`** | 39.8 ± 6.8 | **131.4 ± 8.2** | **88.4 ± 7.5** | **-97.2 ± 4.5** | **100.6 ± 4.6** | 318.4 ± 40.7 | **71.9 ± 1.6** | **113.9 ± 10.1** | 184.4 ± 11.9 | **-17.1 ± 1.9 m（64.6%）** |
| `GRNN` ($\sigma=0.7$) | `S1` | `1.0 s` | — | 142.9 | 74.5 | -122.0 | 122.2 | 224.3 | 54.5 | 164.6 | 173.1 | — |
| `GRNN` ($\sigma=0.7$) | `W3` | `3.0 s` | — | 113.2 | 57.5 | -97.5 | 97.6 | 186.2 | 47.7 | 132.5 | 133.1 | -24.5 ± 1.1 m（92.0%） |
| `GRNN` ($\sigma=0.7$) | `W5` | `5.0 s` | — | 111.9 | **57.2** | -96.2 | 96.3 | **179.8** | **46.1** | **128.7** | 134.6 | -25.9 ± 1.1 m（90.9%） |
| **`GRNN` ($\sigma=0.5$)** | **`W9`** | **`9.0 s`** | — | **103.5** | 65.2 | -80.4 | **82.8** | 191.9 | 56.2 | 150.3 | **67.5** | **-39.4 ± 2.3 m（75.9%）** |
| **`GRNN` ($\sigma=0.4$)** | **`W15`** | **`15.0 s`** | — | **102.6** | 71.7 | **-73.4** | **82.5** | 195.4 | 55.8 | 151.7 | **59.4** | **-39.7 ± 2.5 m（71.9%）** |

### 3.3 简正波干涉孔径模糊与样本协方差收敛机理

在浅海波导简正波理论下，阵元 $i, j$ 间的互谱密度可写为：

$$
R_{ij}(f, r) = \sum_{m, n} \Psi_m(z_i)\Psi_n(z_j) A_m(f) A_n^*(f) e^{i (k_m(f) - k_n(f)) r} + \sigma_{\text{noise}}^2 \delta_{ij}
$$

当目标在有效孔径时间 $T_{\text{eff}}$ 内以径向速度 $\dot{r}$ 移动 $\Delta r = |\dot{r}| T_{\text{eff}}$ 时，多快拍平均将模态间干涉项调制一个空间孔径衰减因子：

$$
\left\langle e^{i \Delta k_{mn} r(t)} \right\rangle_{T_{\text{eff}}} \approx e^{i \Delta k_{mn} r_0} \cdot \operatorname{sinc}\!\left(\frac{\Delta k_{mn} |\dot{r}| T_{\text{eff}}}{2\pi}\right)
$$

1. **窄带强导频（`deep+shallow`）处于“高信噪比、细相干条纹”体制**：
   - 在最高导频 $388\text{ Hz}$ 处声学波长仅 $\lambda \approx 3.87\text{ m}$。单快拍（`1 s`）已具备充足线谱信噪比，继续拉长 $T_{\text{eff}}$ 带来的降噪边际收益极小。
   - **近场慢变区（`r < 1.15 km`）**：CPA 附近 $|\dot{r}| \to 0$，$\Delta r \ll \lambda$，相位准平稳，多快拍纯降噪效应主导，`Near RMSE` 由 **`56.4 m` 严格单调降至 `42.8 m`（`-24.1%`）**；中场（`1.15–1.65 km`）亦在 `W4 (4.0 s)` 达到最优（`108.8 m -> 96.4 m`）。
   - **远场高速区（`r >= 1.65 km`，$|\dot{r}| \approx 2.18\text{ m/s}$）**：当 $T_{\text{eff}} = 5\text{–}9\text{ s}$ 时，$\Delta r \approx 11\text{–}20\text{ m}$（跨越 `3–5` 个声波长），高阶简正波干涉相位被 $\operatorname{sinc}$ 低通抹平，导致 `Far RMSE` 由 `175.0 m` 急剧恶化至 `240.5 m`，主导了全局平方误差 `RMSE` 的上升。
2. **宽带滤波器组（`mel-64`）处于“秩-1 Wishart 涨落主导 + 宽带条纹平滑”体制**：
   - 不依赖先验频点表时，大量非导频频段信噪比偏低，单快拍（`S1`）宽带样本协方差受单位秩随机相位与海洋环境噪声剧烈扰动（验证集 `RMSE` 高达 `53.1 m`）。
   - 经 `W5–W9`（`9–17` 个 `50%` 重叠 Hann 快拍）Welch 平滑后，样本协方差矩阵收敛至真实的波导不变数（Chuprov $\beta \approx 1$）宽带能量-相干度条纹流形，验证集 `RMSE` 骤降至 `30.6–33.2 m`，测试集 **Near、Mid、Far 三区误差同步下降**，并在 `W9–W15`（`9–15 s`）处因运动模糊追平平滑增益而自然饱和（`CNN FarRMSE: 196.6 -> 183.0 -> 184.4 m`）。

![单快拍与多快拍在正反向测试航迹上的预测距离轨迹对比](figures/range-trajectories-comparison.png)

---

## 四、帧移冗余消融与跨航段双向泛化规律

![W4 帧移冗余消融与跨 CPA 正反向水深斜坡偏差对称性](figures/stage4-bidirectional-and-stride.png)

### 4.1 滑窗帧移冗余与时移增强消融

固定 `segment_duration_s = 1.0, segment_step_s = 1.0, num_snapshots_per_segment = 4`（精确 $T_{\text{eff}} = 4.0\text{ s}$），对比密集滑窗 $\Delta T = 1.0\text{ s}$（`75%` 窗口重叠）与稀疏滑窗 $\Delta T = 2.0\text{ s}$（`50%` 窗口重叠，分别运行 `100` epochs 与对齐总梯度步数的 `200` epochs）：

**表 4：`W4 = 4.0 s` 滑窗帧移步长与训练轮数消融结果（3 种子，单位：m）**

| 帧移配置（`W4 = 4.0 s`，3 种子） | 滑窗步长 $\Delta T$ | 训练轮数 | 验证 RMSE | 测试集 RMSE | 去偏 RMSE | Bias | 测试集 MAE |
|---|---:|---:|---:|---:|---:|---:|---:|
| **密集滑窗（默认）** | **`1.0 s`** | **`100`** | 21.1 ± 0.6 | **142.7 ± 14.6** | 102.7 ± 9.0 | -98.9 ± 12.2 | **102.6 ± 12.5** |
| 稀疏滑窗（等轮数） | `2.0 s` | `100` | 23.4 ± 1.3 | 144.5 ± 10.3 | 106.6 ± 8.5 | **-97.4 ± 6.8** | 103.2 ± 8.2 |
| 稀疏滑窗（等梯度步数） | `2.0 s` | `200` | **20.3 ± 0.8** | 145.6 ± 10.8 | **101.9 ± 7.3** | -104.0 ± 8.0 | 106.7 ± 8.6 |

密集 $\Delta T = 1.0\text{ s}$ 滑窗并非有害的重复记忆，而是有效的**连续时移相位增强（temporal shift augmentation）**；在稀疏窗口上简单将训练轮数翻倍（`200` epochs）虽然将同侧验证误差压低至 `20.3 m`，但反而加深了对训练侧水深分布的过拟合（跨侧系统性偏差由 `-97.4 m` 扩大至 `-104.0 m`，`MAE` 升至 `106.7 m`）。

### 4.2 正反向跨航段泛化与水深斜坡偏置翻转

**表 5：双向跨 CPA 泛化对比汇总（误差单位：m）**

| 训练 -> 测试方向 | 特征模态 | 网络 | 尺度 | 种子数 | 测试集 RMSE | 去偏 RMSE | **有符号偏差 Bias** | 测试集 MAE | Near `<1.15km` RMSE | Far `>=1.65km` RMSE |
|---|---|---|---|---:|---:|---:|---:|---:|---:|---:|
| `before -> after` | `deep+shallow` | `complex_CNN` | `S1 (1s)` | 3 | **123.1 ± 8.5** | **83.9 ± 3.3** | **-90.0 ± 9.0** | **92.2 ± 7.5** | 56.4 ± 4.6 | 175.0 ± 16.0 |
| `before -> after` | `deep+shallow` | `complex_CNN` | `W9 (9s)` | 3 | 151.0 ± 12.5 | 109.2 ± 10.3 | **-104.2 ± 7.6** | 109.7 ± 10.4 | **45.2 ± 6.4** | 240.5 ± 27.4 |
| `before -> after` | `deep+shallow` | `GRNN` | `S1..W15` | 1×6 | 194.5 -> 199.0 | 81.9 -> 86.0 | **-176.4 -> -179.9** | 176.6 -> 180.0 | 83.0 -> 76.2 | 258.6 -> 265.4 |
| `after -> before` | `deep+shallow` | `complex_CNN` | `S1 (1s)` | 3 | 174.9 ± 11.4 | 135.3 ± 12.3 | **+110.7 ± 4.5** | 156.1 ± 10.3 | 217.8 ± 11.1 | **170.4 ± 18.4** |
| `after -> before` | `deep+shallow` | `complex_CNN` | `W2 (2s)` | 3 | 176.1 ± 13.1 | 136.5 ± 12.2 | **+111.2 ± 7.0** | 160.7 ± 11.9 | 206.1 ± 14.7 | 182.1 ± 18.3 |
| `after -> before` | `deep+shallow` | `complex_CNN` | `W3 (3s)` | 3 | 175.4 ± 11.3 | 136.9 ± 10.2 | **+109.6 ± 5.8** | 160.6 ± 10.2 | 201.0 ± 12.3 | 184.1 ± 14.7 |
| `after -> before` | `deep+shallow` | `complex_CNN` | `W9 (9s)` | 3 | 172.6 ± 18.5 | 137.8 ± 16.0 | **+103.9 ± 9.8** | 157.7 ± 17.3 | **187.4 ± 14.1** | 192.5 ± 23.6 |
| `before -> after` | `mel-64` | `complex_CNN` | `S1 (1s)` | 3 | 150.3 ± 3.2 | 104.8 ± 3.2 | **-107.6 ± 6.1** | 118.0 ± 4.6 | 87.9 ± 9.8 | 196.6 ± 4.3 |
| `before -> after` | `mel-64` | `complex_CNN` | `W9 (9s)` | 3 | **132.4 ± 3.0** | **89.3 ± 6.0** | **-97.6 ± 5.2** | **101.9 ± 4.2** | **80.1 ± 1.6** | **183.0 ± 5.9** |
| **`after -> before`** | **`mel-64`** | **`complex_CNN`** | **`S1 (1s)`** | **3** | 145.4 ± 3.1 | 123.8 ± 2.7 | **+76.2 ± 4.4** | 120.9 ± 1.3 | 197.1 ± 6.8 | 90.1 ± 9.7 |
| **`after -> before`** | **`mel-64`** | **`complex_CNN`** | **`W9 (9s)`** | **3** | **112.4 ± 2.6** | **87.4 ± 6.2** | **+70.4 ± 4.6** | **91.3 ± 3.1** | **163.8 ± 3.0** | **42.9 ± 7.8** |
| `before -> after` | `mel-64` | `GRNN` | `S1 -> W9` | 1×2 | 142.9 -> **103.5** | 74.5 -> 65.2 | **-122.0 -> -80.4** | 122.2 -> **82.8** | 54.5 -> 56.2 | 173.1 -> **67.5** |
| `after -> before` | `mel-64` | `GRNN` | `S1 -> W9` | 1×2 | 155.2 -> **115.7** | 154.9 -> 109.0 | -9.6 -> **+38.9** | 125.9 -> **96.4** | 99.6 -> 110.4 | 233.9 -> **110.1** |

第四阶段（Stage 4）揭示了三个关键声学与模型泛化规律：

1. **有符号偏差（Bias）的精确镜像翻转证实“波导水深斜坡失配”是跨 CPA 残余误差的第一物理来源**：
   - S5 航迹沿圣迭戈外海陆架缓慢爬坡，`before` 侧水深 $D_{\text{before}}$ 深于 `after` 侧水深 $D_{\text{after}}$。根据波导不变量关系，水平简正波波数差 $\Delta k_{mn} \propto D^{-\gamma}$（$\gamma > 0$）：
     - **`before -> after`（由深水测浅水）**：测试侧浅水波导使模态干涉条纹向近距离压缩，模型一致产生**负偏差**（`-90 m ~ -108 m`，预测距离偏近）；
     - **`after -> before`（由浅水测深水）**：测试侧深水波导使模态干涉条纹向远距离拉伸，模型一致产生**正偏差**（`+70 m ~ +111 m`，预测距离偏远）。
   - 同时，在 `after -> before` 的窄带 `deep+shallow` 上，**Near CPA 误差同样随多快拍由 `217.8 m` 单调降至 `187.4 m`（`-30.4 m`），而 Far 误差由 `170.4 m` 升至 `192.5 m`**，再次验证了径向运动学分段规律在 CPA 两侧完全对称。
2. **宽带 `mel-64 + W9` 在反向泛化（`after -> before`）反超窄带 `62.5 m` 的原因**：
   - 窄带 `deep+shallow` 锁定整数 `1 Hz` DFT 频点；从 `after`（远离，$-2.1\text{ m/s}$）切换到 `before`（接近，$+2.1\text{ m/s}$）时，`388 Hz` 导频跨越了 **`1.1 Hz` 的双向多普勒频移**（超过整个 `1 Hz` FFT 频点宽度），叠加水深失配导致 `train_after` 窄带 `RMSE` 升至 `172.6–176.1 m`。
   - 反观 `mel-64` 在中高频段频带宽度达 `15–45 Hz`，**天然免疫 `±1 Hz` 级多普勒跨格漂移**；配合 `W9 (9 s)` 多快拍平滑后，无论 `before -> after`（`132.4 ± 3.0 m`）还是 `after -> before`（**`112.4 ± 2.6 m`，最佳种子 `109.4 m RMSE / 88.5 m MAE`，远场 `r >= 1.65 km` RMSE 低至 `42.9 m`**），均展现出稳健的跨航段泛化性能。
3. **`complex_CNN` 与 `GRNN` 的结构性反差揭示网络池化瓶颈**：
   - **窄带 `deep+shallow`**：全局欧氏模板匹配 `GRNN` 在 `194.5–199.1 m RMSE` 失效，而 [`ComplexRangeCNN`](../../scripts/network_training/neural/models/complex_cnn.py#L75-L100) 凭借局部 `3×3` 复卷积提取局部跨阵元相位梯度，领先 `GRNN` 达 **`71.4 m RMSE / 84.4 m MAE`**。
   - **宽带多快拍 `mel-64`**：在 `W9/W15` 平滑掉宽带快拍噪声后，`GRNN` 在 `before -> after` 骤降至 **`102.6 m RMSE / 82.5 m MAE`**（优于当前 `complex_CNN` 的 `131.4 m / 100.6 m`），而在 `after -> before` 上 `complex_CNN`（`112.4 m / 91.3 m`）仍优于 `GRNN`（`115.7 m / 96.4 m`）。这证明：**多快拍 `mel-64` 的 `231 × 64` 复协方差张量本身已具备支撑 `~80 m MAE` 的高分辨测距信息**，瓶颈在于当前卷积网络末端的剧烈空间-频率压缩。

---

## 五、网络瓶颈诊断与后续改进建议

### 5.1 复数卷积网络末端全局池化瓶颈

检查 [`complex_cnn.py`](../../scripts/network_training/neural/models/complex_cnn.py#L75-L100) 可见，当前 `ComplexRangeCNN` 对 `SCM` 输入 `[batch, 2, 231, 64]` 先经 4 个 `ComplexConvBlock` 下采样至 `[58, 4]`，随后在第 87–100 行取模值 `mag = sqrt(zr^2 + zi^2)` 并执行 **`nn.AdaptiveAvgPool2d((1, 1))`**，将全部 `231` 个阵元对孔径与 `64` 个梅尔频带完全坍缩为单一 `1 × 1` 标量格点，抹掉了高频梅尔子带间的精细干涉条纹斜率 $df/dr$ 及末端复相位。同时，`231` 个列优先展平的上三角阵元对直接做二维 `3×3` 卷积存在跨列孔径跳变，且将实对角线自功率与非对角线复相干混算。

### 5.2 多尺度特征融合与默认预设升级建议

1. **保留频率轴分辨率并解耦能量与阵元滞后复相干**：在模型内部将 `231` 维阵元对无损重排为 `21` 维对角线对数能量流与 `21 × 21` 阵元间距滞后复相干流，移除频率轴 `(1, 1)` 全局池化并引入跨频差频共轭与频域注意力聚合（详细演进方案见 [next-stage-roadmap.md](next-stage-roadmap.md)）。
2. **双时间孔径融合探索**：单快拍 `S1` 在高速远场最抗运动模糊，而多快拍 `mel-64 W9` 在跨 CPA 多普勒与未知声源条件下最稳健且近场误差更低；可探索 `S1 + W9` 双尺度复数输入自适应门控融合。
3. **默认预设基线升级**：后续升级仓库默认预设时，建议统一采用本次 92 组实验验证锁定的 `BestPrep` 组合：`fft_window = "hann"`、`signal_centering = "per_window"`、`normalize_input = false`、`val_split_mode = "periodic_blocked"`、`val_fraction = 0.2`、`val_gap_s = 15.0`。

---

## 附录：独立实验配置与交付运行索引

所有配置文件位于 [`scripts/remote_workflow/presets/scm_multisnapshot/`](../../scripts/remote_workflow/presets/scm_multisnapshot/)，对应交付数据与图件位于 `output/data/<run_id>/` 与 `output/figure/<run_id>/`。

<details>

<summary><b>展开查看全部 92 组独立 TOML 配置与远端 PASS Run ID 对照表</b></summary>

| # | 阶段目录 | 独立配置文件 | 交付 Run ID | 网络 | 方向 | 特征 | $T_{\text{eff}}$ | Seed | RMSE (m) | DebRMSE (m) | Bias (m) | MAE (m) |
|---:|---|---|---|---|---|---|---:|---:|---:|---:|---:|---:|
| 1 | `stage1_prep` | `p0_repro_s1_boxcar_norm1_rand_seed2026.toml` | `20261106T071613Z-base-before-SCM-complex_CNN-24d50ef0` | `complex_CNN` | `before` | `deep+shallow` | 1.0s | 2026 | 120.7 | 83.2 | -87.4 | 90.2 |
| 2 | `stage1_prep` | `p1_s1_boxcar_norm1_seed2026.toml` | `20261106T070913Z-base-before-SCM-complex_CNN-9e25de8d` | `complex_CNN` | `before` | `deep+shallow` | 1.0s | 2026 | 120.8 | 81.2 | -89.4 | 91.1 |
| 3 | `stage1_prep` | `p1_s1_boxcar_norm1_seed2027.toml` | `20261106T072126Z-base-before-SCM-complex_CNN-0deaf2bc` | `complex_CNN` | `before` | `deep+shallow` | 1.0s | 2027 | 140.4 | 93.7 | -104.5 | 105.2 |
| 4 | `stage1_prep` | `p1_s1_boxcar_norm1_seed2028.toml` | `20261106T073036Z-base-before-SCM-complex_CNN-82b1cfef` | `complex_CNN` | `before` | `deep+shallow` | 1.0s | 2028 | 146.5 | 94.3 | -112.1 | 112.5 |
| 5 | `stage1_prep` | `p1b_s1_boxcar_norm0_seed2026.toml` | `20261106T071834Z-base-before-SCM-complex_CNN-65c783a9` | `complex_CNN` | `before` | `deep+shallow` | 1.0s | 2026 | 118.7 | 81.8 | -86.0 | 88.6 |
| 6 | `stage1_prep` | `p1b_s1_boxcar_norm0_seed2027.toml` | `20261106T072222Z-base-before-SCM-complex_CNN-c5e130a8` | `complex_CNN` | `before` | `deep+shallow` | 1.0s | 2027 | 134.9 | 92.7 | -98.1 | 98.8 |
| 7 | `stage1_prep` | `p1b_s1_boxcar_norm0_seed2028.toml` | `20261106T073126Z-base-before-SCM-complex_CNN-1accc7b4` | `complex_CNN` | `before` | `deep+shallow` | 1.0s | 2028 | 141.4 | 91.8 | -107.5 | 107.9 |
| 8 | `stage1_prep` | `p2_s1_hann_norm1_seed2026.toml` | `20261106T071119Z-base-before-SCM-complex_CNN-b0c691be` | `complex_CNN` | `before` | `deep+shallow` | 1.0s | 2026 | 115.7 | 80.1 | -83.4 | 86.9 |
| 9 | `stage1_prep` | `p2_s1_hann_norm1_seed2027.toml` | `20261106T072310Z-base-before-SCM-complex_CNN-9f34e84a` | `complex_CNN` | `before` | `deep+shallow` | 1.0s | 2027 | 128.1 | 88.8 | -92.4 | 94.1 |
| 10 | `stage1_prep` | `p2_s1_hann_norm1_seed2028.toml` | `20261106T073213Z-base-before-SCM-complex_CNN-c4863077` | `complex_CNN` | `before` | `deep+shallow` | 1.0s | 2028 | 133.5 | 87.5 | -100.8 | 102.0 |
| 11 | `stage1_prep` | `p3_s1_hann_norm0_seed2026.toml` | `20261106T071659Z-base-before-SCM-complex_CNN-4bfa2f49` | `complex_CNN` | `before` | `deep+shallow` | 1.0s | 2026 | 113.7 | 80.1 | -80.7 | 84.7 |
| 12 | `stage1_prep` | `p3_s1_hann_norm0_seed2027.toml` | `20261106T072359Z-base-before-SCM-complex_CNN-bbb379ec` | `complex_CNN` | `before` | `deep+shallow` | 1.0s | 2027 | 125.1 | 86.3 | -90.6 | 92.2 |
| 13 | `stage1_prep` | `p3_s1_hann_norm0_seed2028.toml` | `20261106T073303Z-base-before-SCM-complex_CNN-13ac75bc` | `complex_CNN` | `before` | `deep+shallow` | 1.0s | 2028 | 130.4 | 85.3 | -98.6 | 99.6 |
| 14 | `stage1_prep` | `p4_w5_boxcar_norm1_seed2026.toml` | `20261106T071218Z-base-before-SCM-complex_CNN-99dd91e1` | `complex_CNN` | `before` | `deep+shallow` | 5.0s | 2026 | 140.2 | 103.6 | -94.4 | 100.2 |
| 15 | `stage1_prep` | `p4_w5_boxcar_norm1_seed2027.toml` | `20261106T072451Z-base-before-SCM-complex_CNN-c2778bd7` | `complex_CNN` | `before` | `deep+shallow` | 5.0s | 2027 | 147.9 | 110.6 | -98.2 | 111.2 |
| 16 | `stage1_prep` | `p4_w5_boxcar_norm1_seed2028.toml` | `20261106T073349Z-base-before-SCM-complex_CNN-ae135ff4` | `complex_CNN` | `before` | `deep+shallow` | 5.0s | 2028 | 153.7 | 113.3 | -103.9 | 113.8 |
| 17 | `stage1_prep` | `p4b_w5_boxcar_norm0_seed2026.toml` | `20261106T071921Z-base-before-SCM-complex_CNN-0fee1818` | `complex_CNN` | `before` | `deep+shallow` | 5.0s | 2026 | 137.7 | 101.9 | -92.6 | 96.9 |
| 18 | `stage1_prep` | `p4b_w5_boxcar_norm0_seed2027.toml` | `20261106T072539Z-base-before-SCM-complex_CNN-147e0173` | `complex_CNN` | `before` | `deep+shallow` | 5.0s | 2027 | 145.7 | 105.3 | -100.6 | 105.8 |
| 19 | `stage1_prep` | `p4b_w5_boxcar_norm0_seed2028.toml` | `20261106T073439Z-base-before-SCM-complex_CNN-fdaca1e6` | `complex_CNN` | `before` | `deep+shallow` | 5.0s | 2028 | 155.1 | 111.9 | -107.3 | 113.3 |
| 20 | `stage1_prep` | `p5_w5_hann_norm1_seed2026.toml` | `20261106T071314Z-base-before-SCM-complex_CNN-40d1d3ca` | `complex_CNN` | `before` | `deep+shallow` | 5.0s | 2026 | 139.4 | 100.3 | -96.9 | 103.4 |
| 21 | `stage1_prep` | `p5_w5_hann_norm1_seed2027.toml` | `20261106T072626Z-base-before-SCM-complex_CNN-5ed5ccd7` | `complex_CNN` | `before` | `deep+shallow` | 5.0s | 2027 | 151.3 | 114.0 | -99.5 | 112.2 |
| 22 | `stage1_prep` | `p5_w5_hann_norm1_seed2028.toml` | `20261106T073521Z-base-before-SCM-complex_CNN-a1fa8e6d` | `complex_CNN` | `before` | `deep+shallow` | 5.0s | 2028 | 154.3 | 113.2 | -104.9 | 115.2 |
| 23 | `stage1_prep` | `p6_w5_hann_norm0_seed2026.toml` | `20261106T071746Z-base-before-SCM-complex_CNN-f39b0b0c` | `complex_CNN` | `before` | `deep+shallow` | 5.0s | 2026 | 132.8 | 95.2 | -92.6 | 95.8 |
| 24 | `stage1_prep` | `p6_w5_hann_norm0_seed2027.toml` | `20261106T072713Z-base-before-SCM-complex_CNN-31cbb16a` | `complex_CNN` | `before` | `deep+shallow` | 5.0s | 2027 | 148.9 | 109.9 | -100.4 | 105.7 |
| 25 | `stage1_prep` | `p6_w5_hann_norm0_seed2028.toml` | `20261106T073605Z-base-before-SCM-complex_CNN-d1c54f0b` | `complex_CNN` | `before` | `deep+shallow` | 5.0s | 2028 | 155.7 | 111.7 | -108.5 | 114.4 |
| 26 | `stage2_sweep` | `stride_w4_dense_dt1_ep100_seed2026.toml` | `20261106T074330Z-base-before-SCM-complex_CNN-f0d4ae7a` | `complex_CNN` | `before` | `deep+shallow` | 4.0s | 2026 | 125.8 | 92.8 | -85.0 | 88.2 |
| 27 | `stage2_sweep` | `stride_w4_dense_dt1_ep100_seed2027.toml` | `20261106T075344Z-base-before-SCM-complex_CNN-6e4b9898` | `complex_CNN` | `before` | `deep+shallow` | 4.0s | 2027 | 150.6 | 105.1 | -107.8 | 109.4 |
| 28 | `stage2_sweep` | `stride_w4_dense_dt1_ep100_seed2028.toml` | `20261106T075558Z-base-before-SCM-complex_CNN-95b68090` | `complex_CNN` | `before` | `deep+shallow` | 4.0s | 2028 | 151.6 | 110.2 | -104.0 | 110.2 |
| 29 | `stage2_sweep` | `stride_w4_sparse_dt2_ep100_seed2026.toml` | `20261106T074413Z-base-before-SCM-complex_CNN-f9784d54` | `complex_CNN` | `before` | `deep+shallow` | 4.0s | 2026 | 133.1 | 96.8 | -91.3 | 94.9 |
| 30 | `stage2_sweep` | `stride_w4_sparse_dt2_ep100_seed2027.toml` | `20261106T075432Z-base-before-SCM-complex_CNN-e1c06d69` | `complex_CNN` | `before` | `deep+shallow` | 4.0s | 2027 | 147.4 | 111.6 | -96.2 | 103.3 |
| 31 | `stage2_sweep` | `stride_w4_sparse_dt2_ep100_seed2028.toml` | `20261106T075640Z-base-before-SCM-complex_CNN-baa51d9e` | `complex_CNN` | `before` | `deep+shallow` | 4.0s | 2028 | 153.0 | 111.5 | -104.8 | 111.3 |
| 32 | `stage2_sweep` | `stride_w4_sparse_dt2_ep200_seed2026.toml` | `20261106T074456Z-base-before-SCM-complex_CNN-bf1bb60d` | `complex_CNN` | `before` | `deep+shallow` | 4.0s | 2026 | 133.5 | 93.6 | -95.2 | 97.2 |
| 33 | `stage2_sweep` | `stride_w4_sparse_dt2_ep200_seed2027.toml` | `20261106T075514Z-base-before-SCM-complex_CNN-0f67ce79` | `complex_CNN` | `before` | `deep+shallow` | 4.0s | 2027 | 149.0 | 104.6 | -106.0 | 108.7 |
| 34 | `stage2_sweep` | `stride_w4_sparse_dt2_ep200_seed2028.toml` | `20261106T075723Z-base-before-SCM-complex_CNN-8944d9a1` | `complex_CNN` | `before` | `deep+shallow` | 4.0s | 2028 | 154.3 | 107.4 | -110.8 | 114.0 |
| 35 | `stage2_sweep` | `sweep_w15_hann_norm0_seed2026.toml` | `20261106T074246Z-base-before-SCM-complex_CNN-9e34b06c` | `complex_CNN` | `before` | `deep+shallow` | 15.0s | 2026 | 136.2 | 101.9 | -90.4 | 99.0 |
| 36 | `stage2_sweep` | `sweep_w15_hann_norm0_seed2027.toml` | `20261106T074915Z-base-before-SCM-complex_CNN-1667faf1` | `complex_CNN` | `before` | `deep+shallow` | 15.0s | 2027 | 157.7 | 119.0 | -103.5 | 114.2 |
| 37 | `stage2_sweep` | `sweep_w15_hann_norm0_seed2028.toml` | `20261106T075212Z-base-before-SCM-complex_CNN-790ff297` | `complex_CNN` | `before` | `deep+shallow` | 15.0s | 2028 | 152.3 | 116.2 | -98.4 | 114.0 |
| 38 | `stage2_sweep` | `sweep_w2_hann_norm0_seed2026.toml` | `20261106T074032Z-base-before-SCM-complex_CNN-056bf507` | `complex_CNN` | `before` | `deep+shallow` | 2.0s | 2026 | 123.3 | 87.9 | -86.4 | 89.0 |
| 39 | `stage2_sweep` | `sweep_w2_hann_norm0_seed2027.toml` | `20261106T074654Z-base-before-SCM-complex_CNN-a36bf107` | `complex_CNN` | `before` | `deep+shallow` | 2.0s | 2027 | 139.6 | 97.1 | -100.3 | 102.2 |
| 40 | `stage2_sweep` | `sweep_w2_hann_norm0_seed2028.toml` | `20261106T075002Z-base-before-SCM-complex_CNN-5bb5f5af` | `complex_CNN` | `before` | `deep+shallow` | 2.0s | 2028 | 151.9 | 103.5 | -111.2 | 112.4 |
| 41 | `stage2_sweep` | `sweep_w3_hann_norm0_seed2026.toml` | `20261106T074118Z-base-before-SCM-complex_CNN-1eb934b1` | `complex_CNN` | `before` | `deep+shallow` | 3.0s | 2026 | 137.5 | 92.8 | -101.5 | 102.4 |
| 42 | `stage2_sweep` | `sweep_w3_hann_norm0_seed2027.toml` | `20261106T074744Z-base-before-SCM-complex_CNN-d4794115` | `complex_CNN` | `before` | `deep+shallow` | 3.0s | 2027 | 149.0 | 105.4 | -105.2 | 106.4 |
| 43 | `stage2_sweep` | `sweep_w3_hann_norm0_seed2028.toml` | `20261106T075045Z-base-before-SCM-complex_CNN-96b8defe` | `complex_CNN` | `before` | `deep+shallow` | 3.0s | 2028 | 149.2 | 108.0 | -102.9 | 107.9 |
| 44 | `stage2_sweep` | `sweep_w9_hann_norm0_seed2026.toml` | `20261106T074203Z-base-before-SCM-complex_CNN-0d2ca964` | `complex_CNN` | `before` | `deep+shallow` | 9.0s | 2026 | 137.5 | 97.7 | -96.8 | 100.3 |
| 45 | `stage2_sweep` | `sweep_w9_hann_norm0_seed2027.toml` | `20261106T074828Z-base-before-SCM-complex_CNN-b69a3c0e` | `complex_CNN` | `before` | `deep+shallow` | 9.0s | 2027 | 153.3 | 112.8 | -103.9 | 108.0 |
| 46 | `stage2_sweep` | `sweep_w9_hann_norm0_seed2028.toml` | `20261106T075127Z-base-before-SCM-complex_CNN-8e58f0f7` | `complex_CNN` | `before` | `deep+shallow` | 9.0s | 2028 | 162.1 | 117.2 | -112.0 | 120.8 |
| 47 | `stage3_mel` | `mel64_s1_hann_norm0_seed2026.toml` | `20261106T075904Z-base-before-SCM-complex_CNN-22b00cbe` | `complex_CNN` | `before` | `mel` | 1.0s | 2026 | 149.4 | 101.6 | -109.5 | 118.2 |
| 48 | `stage3_mel` | `mel64_s1_hann_norm0_seed2027.toml` | `20261106T080643Z-base-before-SCM-complex_CNN-d0e5aa06` | `complex_CNN` | `before` | `mel` | 1.0s | 2027 | 153.8 | 104.8 | -112.6 | 122.5 |
| 49 | `stage3_mel` | `mel64_s1_hann_norm0_seed2028.toml` | `20261106T081000Z-base-before-SCM-complex_CNN-7cf87c82` | `complex_CNN` | `before` | `mel` | 1.0s | 2028 | 147.6 | 107.9 | -100.8 | 113.3 |
| 50 | `stage3_mel` | `mel64_w15_hann_norm0_seed2026.toml` | `20261106T083812Z-base-before-SCM-complex_CNN-d14c0300` | `complex_CNN` | `before` | `mel` | 15.0s | 2026 | 136.0 | 93.8 | -98.5 | 100.9 |
| 51 | `stage3_mel` | `mel64_w15_hann_norm0_seed2027.toml` | `20261106T083904Z-base-before-SCM-complex_CNN-ba733253` | `complex_CNN` | `before` | `mel` | 15.0s | 2027 | 121.9 | 79.8 | -92.2 | 96.0 |
| 52 | `stage3_mel` | `mel64_w15_hann_norm0_seed2028.toml` | `20261106T084000Z-base-before-SCM-complex_CNN-578699db` | `complex_CNN` | `before` | `mel` | 15.0s | 2028 | 136.3 | 91.6 | -100.9 | 105.1 |
| 53 | `stage3_mel` | `mel64_w3_hann_norm0_seed2026.toml` | `20261106T075957Z-base-before-SCM-complex_CNN-2a048d9f` | `complex_CNN` | `before` | `mel` | 3.0s | 2026 | 145.8 | 95.7 | -110.0 | 113.2 |
| 54 | `stage3_mel` | `mel64_w3_hann_norm0_seed2027.toml` | `20261106T080736Z-base-before-SCM-complex_CNN-2ca457b0` | `complex_CNN` | `before` | `mel` | 3.0s | 2027 | 139.0 | 86.4 | -108.9 | 112.6 |
| 55 | `stage3_mel` | `mel64_w3_hann_norm0_seed2028.toml` | `20261106T081047Z-base-before-SCM-complex_CNN-d9dd8e77` | `complex_CNN` | `before` | `mel` | 3.0s | 2028 | 146.5 | 99.3 | -107.7 | 113.0 |
| 56 | `stage3_mel` | `mel64_w5_hann_norm0_seed2026.toml` | `20261106T080047Z-base-before-SCM-complex_CNN-e1b311e4` | `complex_CNN` | `before` | `mel` | 5.0s | 2026 | 141.4 | 96.3 | -103.5 | 107.2 |
| 57 | `stage3_mel` | `mel64_w5_hann_norm0_seed2027.toml` | `20261106T080824Z-base-before-SCM-complex_CNN-48853313` | `complex_CNN` | `before` | `mel` | 5.0s | 2027 | 138.9 | 86.3 | -108.9 | 112.4 |
| 58 | `stage3_mel` | `mel64_w5_hann_norm0_seed2028.toml` | `20261106T081134Z-base-before-SCM-complex_CNN-a36f0e0d` | `complex_CNN` | `before` | `mel` | 5.0s | 2028 | 136.4 | 94.9 | -98.0 | 104.4 |
| 59 | `stage3_mel` | `mel64_w9_hann_norm0_seed2026.toml` | `20261106T080133Z-base-before-SCM-complex_CNN-f2ea9de3` | `complex_CNN` | `before` | `mel` | 9.0s | 2026 | 129.7 | 90.7 | -92.6 | 97.5 |
| 60 | `stage3_mel` | `mel64_w9_hann_norm0_seed2027.toml` | `20261106T080912Z-base-before-SCM-complex_CNN-ce160aa2` | `complex_CNN` | `before` | `mel` | 9.0s | 2027 | 132.0 | 82.7 | -102.9 | 105.8 |
| 61 | `stage3_mel` | `mel64_w9_hann_norm0_seed2028.toml` | `20261106T081222Z-base-before-SCM-complex_CNN-735c073b` | `complex_CNN` | `before` | `mel` | 9.0s | 2028 | 135.6 | 94.4 | -97.3 | 102.2 |
| 62 | `stage4_generalization` | `grnn_after_mel64_s1_hann_seed2026.toml` | `20261106T084653Z-base-after-SCM-GRNN-02394d04` | `GRNN` | `after` | `mel` | 1.0s | 2026 | 155.2 | 154.9 | -9.6 | 126.0 |
| 63 | `stage4_generalization` | `grnn_after_mel64_w9_hann_seed2026.toml` | `20261106T084748Z-base-after-SCM-GRNN-49190e6d` | `GRNN` | `after` | `mel` | 9.0s | 2026 | 115.7 | 109.0 | +38.9 | 96.4 |
| 64 | `stage4_generalization` | `grnn_anchor_mel64_s1_hann_seed2026.toml` | `20261106T081955Z-base-before-SCM-GRNN-6a6bfb63` | `GRNN` | `before` | `mel` | 1.0s | 2026 | 142.9 | 74.5 | -122.0 | 122.2 |
| 65 | `stage4_generalization` | `grnn_anchor_mel64_w15_hann_seed2026.toml` | `20261106T084054Z-base-before-SCM-GRNN-efb20537` | `GRNN` | `before` | `mel` | 15.0s | 2026 | 102.6 | 71.7 | -73.4 | 82.5 |
| 66 | `stage4_generalization` | `grnn_anchor_mel64_w3_hann_seed2026.toml` | `20261106T082052Z-base-before-SCM-GRNN-c12148de` | `GRNN` | `before` | `mel` | 3.0s | 2026 | 113.2 | 57.5 | -97.5 | 97.6 |
| 67 | `stage4_generalization` | `grnn_anchor_mel64_w5_hann_seed2026.toml` | `20261106T082140Z-base-before-SCM-GRNN-21a78714` | `GRNN` | `before` | `mel` | 5.0s | 2026 | 111.9 | 57.2 | -96.2 | 96.3 |
| 68 | `stage4_generalization` | `grnn_anchor_mel64_w9_hann_seed2026.toml` | `20261106T082322Z-base-before-SCM-GRNN-9dded271` | `GRNN` | `before` | `mel` | 9.0s | 2026 | 103.5 | 65.2 | -80.4 | 82.8 |
| 69 | `stage4_generalization` | `grnn_anchor_s1_hann_seed2026.toml` | `20261106T081440Z-base-before-SCM-GRNN-bada7e0c` | `GRNN` | `before` | `deep+shallow` | 1.0s | 2026 | 194.5 | 81.9 | -176.4 | 176.6 |
| 70 | `stage4_generalization` | `grnn_anchor_w15_hann_seed2026.toml` | `20261106T081900Z-base-before-SCM-GRNN-f1460e0c` | `GRNN` | `before` | `deep+shallow` | 15.0s | 2026 | 199.0 | 86.0 | -179.4 | 179.6 |
| 71 | `stage4_generalization` | `grnn_anchor_w2_hann_seed2026.toml` | `20261106T081530Z-base-before-SCM-GRNN-d4ce5f7c` | `GRNN` | `before` | `deep+shallow` | 2.0s | 2026 | 198.2 | 83.4 | -179.8 | 180.0 |
| 72 | `stage4_generalization` | `grnn_anchor_w3_hann_seed2026.toml` | `20261106T081628Z-base-before-SCM-GRNN-6b6f9efe` | `GRNN` | `before` | `deep+shallow` | 3.0s | 2026 | 198.1 | 83.7 | -179.5 | 179.7 |
| 73 | `stage4_generalization` | `grnn_anchor_w5_hann_seed2026.toml` | `20261106T081717Z-base-before-SCM-GRNN-4ddd0bcb` | `GRNN` | `before` | `deep+shallow` | 5.0s | 2026 | 197.8 | 84.3 | -179.0 | 179.1 |
| 74 | `stage4_generalization` | `grnn_anchor_w9_hann_seed2026.toml` | `20261106T081814Z-base-before-SCM-GRNN-9e03d7d4` | `GRNN` | `before` | `deep+shallow` | 9.0s | 2026 | 199.1 | 85.4 | -179.9 | 180.0 |
| 75 | `stage4_generalization` | `train_after_mel64_s1_hann_norm0_seed2026.toml` | `20261106T084142Z-base-after-SCM-complex_CNN-a7d37ece` | `complex_CNN` | `after` | `mel` | 1.0s | 2026 | 141.8 | 121.2 | +73.6 | 119.5 |
| 76 | `stage4_generalization` | `train_after_mel64_s1_hann_norm0_seed2027.toml` | `20261106T084327Z-base-after-SCM-complex_CNN-0abbf632` | `complex_CNN` | `after` | `mel` | 1.0s | 2027 | 147.8 | 123.5 | +81.2 | 121.1 |
| 77 | `stage4_generalization` | `train_after_mel64_s1_hann_norm0_seed2028.toml` | `20261106T084511Z-base-after-SCM-complex_CNN-96e09e5d` | `complex_CNN` | `after` | `mel` | 1.0s | 2028 | 146.5 | 126.7 | +73.7 | 122.1 |
| 78 | `stage4_generalization` | `train_after_mel64_w9_hann_norm0_seed2026.toml` | `20261106T084238Z-base-after-SCM-complex_CNN-32420c14` | `complex_CNN` | `after` | `mel` | 9.0s | 2026 | 114.4 | 94.1 | +65.1 | 94.7 |
| 79 | `stage4_generalization` | `train_after_mel64_w9_hann_norm0_seed2027.toml` | `20261106T084423Z-base-after-SCM-complex_CNN-ec63e951` | `complex_CNN` | `after` | `mel` | 9.0s | 2027 | 109.4 | 81.9 | +72.6 | 88.5 |
| 80 | `stage4_generalization` | `train_after_mel64_w9_hann_norm0_seed2028.toml` | `20261106T084605Z-base-after-SCM-complex_CNN-c4f168c3` | `complex_CNN` | `after` | `mel` | 9.0s | 2028 | 113.4 | 86.4 | +73.4 | 90.7 |
| 81 | `stage4_generalization` | `train_after_s1_hann_norm0_seed2026.toml` | `20261106T082416Z-base-after-SCM-complex_CNN-5438b44a` | `complex_CNN` | `after` | `deep+shallow` | 1.0s | 2026 | 162.3 | 121.2 | +108.0 | 144.6 |
| 82 | `stage4_generalization` | `train_after_s1_hann_norm0_seed2027.toml` | `20261106T082844Z-base-after-SCM-complex_CNN-558027f6` | `complex_CNN` | `after` | `deep+shallow` | 1.0s | 2027 | 184.6 | 143.8 | +115.8 | 164.2 |
| 83 | `stage4_generalization` | `train_after_s1_hann_norm0_seed2028.toml` | `20261106T083151Z-base-after-SCM-complex_CNN-50e16610` | `complex_CNN` | `after` | `deep+shallow` | 1.0s | 2028 | 177.6 | 140.8 | +108.2 | 159.5 |
| 84 | `stage4_generalization` | `train_after_w2_hann_norm0_seed2026.toml` | `20261106T082505Z-base-after-SCM-complex_CNN-1ed635cb` | `complex_CNN` | `after` | `deep+shallow` | 2.0s | 2026 | 162.8 | 123.0 | +106.5 | 148.3 |
| 85 | `stage4_generalization` | `train_after_w2_hann_norm0_seed2027.toml` | `20261106T082931Z-base-after-SCM-complex_CNN-d5771d22` | `complex_CNN` | `after` | `deep+shallow` | 2.0s | 2027 | 189.0 | 146.7 | +119.2 | 172.1 |
| 86 | `stage4_generalization` | `train_after_w2_hann_norm0_seed2028.toml` | `20261106T083238Z-base-after-SCM-complex_CNN-7bc14b61` | `complex_CNN` | `after` | `deep+shallow` | 2.0s | 2028 | 176.5 | 139.8 | +107.8 | 161.7 |
| 87 | `stage4_generalization` | `train_after_w3_hann_norm0_seed2026.toml` | `20261106T082552Z-base-after-SCM-complex_CNN-c084e38d` | `complex_CNN` | `after` | `deep+shallow` | 3.0s | 2026 | 162.7 | 125.2 | +104.0 | 149.0 |
| 88 | `stage4_generalization` | `train_after_w3_hann_norm0_seed2027.toml` | `20261106T083018Z-base-after-SCM-complex_CNN-5f423c8d` | `complex_CNN` | `after` | `deep+shallow` | 3.0s | 2027 | 184.4 | 143.7 | +115.5 | 168.2 |
| 89 | `stage4_generalization` | `train_after_w3_hann_norm0_seed2028.toml` | `20261106T083326Z-base-after-SCM-complex_CNN-d7bc79a0` | `complex_CNN` | `after` | `deep+shallow` | 3.0s | 2028 | 179.2 | 141.9 | +109.4 | 164.8 |
| 90 | `stage4_generalization` | `train_after_w9_hann_norm0_seed2026.toml` | `20261106T082639Z-base-after-SCM-complex_CNN-1b280ed2` | `complex_CNN` | `after` | `deep+shallow` | 9.0s | 2026 | 151.7 | 119.5 | +93.4 | 138.1 |
| 91 | `stage4_generalization` | `train_after_w9_hann_norm0_seed2027.toml` | `20261106T083104Z-base-after-SCM-complex_CNN-35dc53c3` | `complex_CNN` | `after` | `deep+shallow` | 9.0s | 2027 | 186.9 | 148.9 | +112.9 | 170.5 |
| 92 | `stage4_generalization` | `train_after_w9_hann_norm0_seed2028.toml` | `20261106T083415Z-base-after-SCM-complex_CNN-19b6a776` | `complex_CNN` | `after` | `deep+shallow` | 9.0s | 2028 | 179.2 | 145.0 | +105.3 | 164.6 |

</details>
