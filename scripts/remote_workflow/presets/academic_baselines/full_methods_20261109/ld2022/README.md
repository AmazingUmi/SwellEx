# LD2022 两阶段数据计划

`formal-data.json` 固定论文方法的重建与 SwellEx 适配；`gate-data.json` 仅用于相同九频、21 元、K=1 处理链的短程工程校验，不产生正式论文结果。所有数值必须由公共调度器在 haiqin 冻结环境执行。入口为 `scripts.data_processing.ld2022_study.generate_ld2022(plan_path, output_dir, *, inputs=None)`，独立 CLI 为 `python -m scripts.data_processing.ld2022_study --plan PLAN --output-dir NEW_DIRECTORY`。目录必须新建，不允许覆盖。

生成器返回 `data-result.json`：`source`、`target` 各含 `path`、`sha256`、`input_signature`、`train_rows`、`validation_rows`；`heldout` 含独立文件及 `rows`。`target` 还保存 `unused_rows`。外层传入的 `inputs` 必须与数据计划的完整绝对路径→SHA256 字典相等；原始数据、环境、求解器构建清单及二进制均在生成前后校验。分组清单在读取特征及标签前保存。

## 正式数据

- 源域为 KRAKEN + FIELD 的真实复声压：深度 4–10 m 共 7 点，距离 1–10 km 共 7590 个均匀点，共 53130 条。原文未披露 7590 个精确坐标，均匀网格为预先固定的重建。每个距离的全部深度共享一个分组；零基距离序号模 10 余 5 留作验证，范围端点留在训练中：47817 训练、5313 验证。
- 每频独立运行 109、127、145、163、198、232、280、335、385 Hz，读取完整复声压。每频阵列向量 L2 归一化后计算 `p pᴴ`，按列优先 `i<=j` 存上三角实虚部。源域 HDF5 使用独立仿真 schema，不伪造录音时间。
- 目标域读取原始 S5 的前 3300 秒，1500 Hz，1 秒窗与 1 秒步长、K=1，boxcar FFT、不额外去均值、不加合成噪声。FFT 窗与去均值细节原文未披露；此处为固定适配。所选整数频点上去常数均值仅影响 DC，仍明确记录选择。
- 原始零基序号 9、19、…、3299 为 330 条隔离测试。余下 2970 条按候选行零基序号模 10 余 9 取 297 条验证；其余 2673 条中用 NumPy PCG64、seed=2026 无放回抽 364 条微调训练，2309 条不用。验证规则与 364 条索引是固定适配，并非作者原始选择；不以测试误差选择。
- S5 起点 J131 23:15 与距离表起点一致。标签为官方 `SproulToVLA.S5.txt` 拖船至阵列距离代理，在窗口中心线性插值，并非精确水下拖曳声源位置。阵列深度从实际通道元数据反序读取，与 ENV 的 21 元轴逐值核验。

## 环境与科学边界

声场模板使用仓库已提供的 `simulation/kraken/input_kraken.env`，固定 SHA。水深 216.5 m；沉积层至 240 m，声速 1572.368→1593.016 m/s，密度 1.76，衰减 0.2 dB/(km·Hz)；泥岩至 1040 m，1881→3245.8 m/s、密度 2.06、衰减 0.06；半空间 5200 m/s、密度 2.66、衰减 0.02。与 LD 图4约数 1572.3/1593.0、3245 存在小差异，且水体 SSP 精确表格并非作者提供，不能称原始实验环境逐字复现。每频 ENV 仅改频率及源深度表为所请求七点；其他声学参数、模态截断与网格保留并存证。

已验收的外部 KRAKEN + FIELD 来自用户提供源码隔离编译，保留源文件、编译器、flags、二进制 SHA；未证明它是论文作者版本。FIELD 源码 `EvaluateMod.f90` 明示 `exp(+iωt)`、向外传播 `exp(-ikr)` 及点源 1 m 相对归一化；NumPy 正频 FFT 与此时间约定一致。K=1 SCM 消除各频公共复比例，但不把相对压力声明为绝对 Pa。没有额外 SNR/噪声设定。

正式核心训练由独立公共 paper-study 运行器负责：源/目标共同固定 165 类、1–10 km 的 `torch.linspace(..., dtype=float32)` 轴，20 个预训练 epoch、30 个微调 epoch；完整论文 CNN，无紧凑替代。未披露的 batch64、Adam lr=1e-3、weight_decay=0、恒定学习率、seed2026 及全部层微调是明示实现适配。此数据模块不训练、选择 checkpoint 或读取测试误差。

## 冻结运行计划

[`gate-study-20261109.json`](gate-study-20261109.json) 和 [`formal-study-20261109.json`](formal-study-20261109.json) 是本次实际启动计划的逐字节副本。前者公共gate为 `20261109T015643Z-base-full-SCM-LD_Paper-f6350966`，后者绑定该gate的PASS报告SHA、相同可执行代码/环境/输入和除轮数外相同训练设置。计划中的外部绝对路径指向haiqin已验收的原始数据及隔离KRAKEN构建，不包含本地数值入口。

```bash
./scripts/run.sh base_pack paper-study --plan scripts/remote_workflow/presets/academic_baselines/full_methods_20261109/ld2022/formal-study-20261109.json
./scripts/run.sh base_pack status --run RUN_ID
./scripts/run.sh base_pack fetch --run RUN_ID
```

若可执行源码或冻结环境变更，旧gate不能继续授权新formal；需先重新运行gate、取得新报告摘要并另存新计划。旧计划及run保持历史身份，不原地改写。HDF5与checkpoint留在远端新run目录，训练历史、清单、预测CSV和指标按摘要校验后回传；没有阶段内中断续训，失败后必须新run，不能把未完成阶段标PASS。
