# RBD 多径峰值检测

`feature_math.py:rbd_decompose` 在 `rbd.{angle_min_deg,angle_max_deg,num_angles}` 角度网格（预设默认：`-90°..90°` 共 181 个角度）上执行常规（Bartlett）波束形成，提取等效格林函数特征。`rbd.beam_selection="best"` 仅选取最强波束角；`"multipath"` 则将满足条件的局部波束峰值按功率加权聚合写入 `/X`（参见 [HDF5 数据集与划分](hdf5-datasets-and-splits.md)）。

## 多径配置参数（`[rbd.multipath_options]`）

可在工作流 TOML 的 `[rbd.multipath_options]`（参见 [工作流配置](../remote_workflow/workflow-config.md)）或独立生成 JSON 的 `rbd.multipath_options` 中配置以下参数：

| 参数 | 默认值 | 约束与物理含义 |
|---|---|---|
| `peak_threshold_db` | `-6` | 相对于全频点累加最大波束功率的有限 dB 门限 |
| `min_separation_deg` | `2` | 与已入选波束峰之间的最小角度间隔（`>= 0°`） |
| `max_num_peaks` | `181` | 入选波束峰数量的正整数上限 |
| `sidelobe_reject_db` | `3` | 高于已入选峰导向矢量点扩散旁瓣泄漏所需的最小 dB 裕量 |

## 峰值筛选、相干聚合与 `/rbd` 诊断字段

`select_beam_peaks` 对超过 `max_power * 10**(peak_threshold_db/10)` 的局部极大值按波束功率降序扫描，依次施加 `min_separation_deg` 角度间隔约束与 `sidelobe_reject_db` 旁瓣抑制准则，最多保留 `max_num_peaks` 个峰；若无局部峰满足条件，则回退至全局最强波束角。在非零且非直流（DC）频点上，每个入选角度 $k$ 对单位范数阵列频谱做相位补偿，并按归一化线性波束功率加权合成（`best` 模式下满足 `|‖g‖₂ - 1| <= 2e-6`，`multipath` 模式下满足 `‖g‖₂ <= 1 + 2e-6`；直流 `0 Hz` 或零范数频点保持为零）：

```text
component_k(:,f) = normalized_spectrum(:,f) * exp(-j * angle(beam(f,k)))
green_freq = sum_k weight_k * component_k
```

保存在 `/rbd` 组下的诊断数据集（不输入模型，未使用的峰值槽位填充 `NaN`）包括：`theta_vec_rad` `[A,1]`、`theta_best_rad` `[S,1]`、`num_selected_angles` `[S,1]`、`theta_selected_rad` `[S,A]`、`selected_beam_power` `[S,A]`、`beam_power` `[S,A]` 与 `signal_freq_scale` `[S,1]`。
