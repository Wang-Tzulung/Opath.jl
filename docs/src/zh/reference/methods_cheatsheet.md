# 选择计算方法

[English](../../en/reference/methods_cheatsheet.md) | 中文

单端计算使用 `engine_solve!(eng, tier)`。能量单位为 Ha，逆温度为 Ha⁻¹。

| 档位 | 用途与限制 |
|---|---|
| `:hf` | HF/UHF 参考，检查自洽收敛。 |
| `:fci` | 小扇区基态或正则参考。 |
| `:small_p` | 固定网格热估计，检查时间片收敛。 |
| `:contour` | 热轮廓采样，做等成本对照。 |
| `:adaptive` | 配对网格，检查停止原因。 |
| `:phaseless` | 零温单行列式，检查投影偏差。 |
| `:multidet_phaseless` | 零温多行列式，扫描活性空间。 |
| `:auto` | 根据诊断自动路由，记录实际档位。 |
| `:gaussian_cv` | 实验内能估计，不能用于自由能。 |
| `:spa` | 仅作诊断，单电子能量存在已知误差。 |

双端计算见[配对能差](../guide/differential.md)。实验档位不参与自动选择。
