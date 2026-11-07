# MATLAB 参考实现（静态归档）

本目录保留自提交 `a7cead8` 的历史 MATLAB 源码，仅用于声学特征公式对照与 Python 迁移验证。当前的数据集生成与数值基准测试均由父目录 `scripts/data_processing/` 下的纯 Python 模块执行，工作流中严禁调用或运行 MATLAB。关于 `uv` 运行环境与 HDF5 数据集契约，请参阅仓库根目录文档及 [`doc/guides/data_processing/hdf5-datasets-and-splits.md`](../../../doc/guides/data_processing/hdf5-datasets-and-splits.md)。
