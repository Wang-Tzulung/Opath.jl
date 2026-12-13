# 参考能量

[English](../../en/guide/deterministic_methods.md) | 中文

零温使用 `engine_solve!(eng, :hf)`，检查 `details.converged`。可能发生自旋对称性破缺时加上 `unrestricted=true` 复算。在相同轨道基和电子扇区比较结果。

`:fci` 适用于不超过 64 个轨道、2,500 个行列式的固定自旋扇区。有限 `beta` 时返回正则内能和亥姆霍兹自由能。热 HF 使用平均占据，系综可能与固定粒子数的精确迹不同。

FCI 的精确性限定在所给有限哈密顿量内。拟合、冻芯和基组截断的误差需要另行评估。检查轨道旋转和活性空间选择对结果的影响。
