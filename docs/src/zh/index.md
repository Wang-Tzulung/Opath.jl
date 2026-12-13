# Opath.jl

[English](../en/index.md) | 中文

Opath 在实正交轨道基下计算电子能量。这份指南介绍 CPU 版本，从第一次计算讲到统计误差的解读。

## 根据输入开始计算

| 已有输入 | 建议的第一步 |
|---|---|
| 没有分子积分 | [构造双格点 Hubbard 模型](getting_started.md)，用四个解析能级核对三个物理量。 |
| FCIDUMP 或压缩 DF 积分 | [读入分子](guide/frontend_and_io.md)，确认电子数、常数项和[参考能量](guide/deterministic_methods.md)。 |
| 两个哈密顿量 | [估计能量差](guide/differential.md)，检查差值方向及试探态的影响。 |

## 如何设计对照

先选择[求解器和观测量](reference/methods_cheatsheet.md)。从全组态相互作用法（FCI）能处理的小扇区出发，用参考解检验[有限温采样或基态投影](guide/lrfep_and_afqmc.md)，再扩大体系。

[引擎说明](guide/engine_and_plugins.md)介绍缓存和扩展。[API 参考](reference/api.md)列出导出的类型和函数。

请在 Opath.jl 仓库根目录运行 Julia 示例。
