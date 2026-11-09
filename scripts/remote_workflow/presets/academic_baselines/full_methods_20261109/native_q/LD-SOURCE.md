# LD-Q 共享纯仿真源域

`ld-source-formal-data.json` 固定 0.5–10 km 的 7590 个均匀距离与 4–10 m 的七个源深，共 53130 条；距离组跨全部深度一致，47817 训练、5313 验证，范围两端在训练。九个浅源频率、21 元阵列、K=1 归一 SCM 和原 LD 声学模板保持。下限 0.5 km 是针对 Q 训练支持不足 1 km 的预先固定适配，不读取测试标签选边界。

入口为 `scripts.data_processing.native_q_ld_source.generate_ld_q_source(plan_path, output_dir, *, inputs=None)`，CLI为 `python -m scripts.data_processing.native_q_ld_source --plan PLAN --output-dir NEW_DIRECTORY`。仅接受五个哈希固定输入：原环境文件、build manifest、source manifest、KRAKEN binary、FIELD binary；没有录音、距离表或目标域 HDF5。生成器复用经过验证的声学输入构造与独立 simulation-bank schema，不调用实测 loader，不伪造时间轴，不覆盖原 LD2022 的 1–10 km 数据或检查点。

输出 `data-result.json` 包含 `source` 的 HDF5 路径/SHA、完整物理输入签名、训练和验证行号。实际源域为 `source/bank.h5`；`partitions.json`、派生 ENV/FLP、每频原生输出和求解器来源均保留。源/目标共同类别轴固定为 `torch.linspace(0.5,10,165,dtype=float32)`，不能通过裁剪目标标签、变更 head 或目标测试范围重新拟合。

公共运行器只预训练一次完整 LD CNN：seed2026、20 epoch、batch64、Adam lr=1e-3/weight_decay=0、恒定学习率及此前固定的其他参数。同一通过验证的源检查点供四个Q任务×三个目标种子共享，逐任务记录其 SHA，避免把源预训练种子也算入目标种子波动。gate采用 11 距离×7深度=77 条（70训练/7验证）与完整九频，仅验收数据和训练接口，不作为正式结果。

源环境仍属已披露的重建：水体 SSP 和海底参数取仓库固定模板，KRAKEN/FIELD 为用户提供源码的已验收隔离编译，未证明为论文作者版本。相位、归一与完整方法限制沿用 LD2022 已记录约定。所有数值执行仅限 haiqin 冻结环境，正式源生成/训练由公共入口触发。
