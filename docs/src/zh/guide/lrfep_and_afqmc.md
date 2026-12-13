# 有限温采样和零温投影

[English](../../en/guide/lrfep_and_afqmc.md) | 中文

## 有限温 LRFEP
显式提供以 Ha⁻¹ 为单位的 `beta`。`examples/thermal.jl` 用同一份积分和固定自旋扇区比较两种时间片数 `P` 与热 FCI。分别检查内能和自由能，报告有效样本数、平均相位和路径数。使用 `:adaptive` 时检查 `details.converged` 和 `details.stop_reason`。

## 试探态敏感性
运行 `examples/afqmc.jl`，比较短程单行列式投影和完整活性空间试探态。四态模型可直接使用完整试探态。分块标准误无法反映试探态、投影长度、种群和时间步偏差。应逐项扫描参数并使用独立随机流。

## 配对能差
`examples/differential.jl` 在同一轨道基中改变跃迁强度。`engine_solve_diff!(a, b)` 估计 E₂ − E₁。两端需要相同的自旋粒子数，异基时提供物理重叠矩阵 `orbital_overlap`。配对在同符号的辅助场之间进行。用等成本的独立运行对照 `delta_se` 和配对块。高相关性也可能伴随能差偏差。

用[双格点配对算例](differential.md)检验试探态变化如何影响能差。
