# 双端能差

[English](../../en/guide/differential.md) | 中文

Differential LRFEP 将两次 phaseless AFQMC 计算配对，返回**第二端能量减第一端能量**，单位为 Ha。两端上、下自旋电子数分别相同。

## 改变跃迁强度

沿用[第一个算例](../getting_started.md)的四态模型。保持格点基不变，只将跃迁强度从 1.00 Ha 调到 0.95 Ha。

```julia
using Opath

function endpoint(t)
    h = [0.0 -t; -t 0.0]
    sites = [[1.0 0.0; 0.0 0.0], [0.0 0.0; 0.0 1.0]]
    opath_engine(ISDFHamiltonian(h, [4.0, 4.0], sites), 1, 1)
end

a, b = endpoint(1.0), endpoint(0.95)
exact = engine_solve!(b, :fci).energy - engine_solve!(a, :fci).energy
options = (; backend=:dense, seed=31, n_walkers=32, n_equil=100,
           n_blocks=12, steps_per_block=20, threaded=false)
single = engine_solve_diff!(a, b; options...)
multi = engine_solve_diff!(a, b; tier=:multidet_phaseless, n_dets=nothing, options...)
@show exact single.delta_energy single.delta_se single.correlation
@assert isapprox(multi.delta_energy, exact; atol=1e-9)
```

## 如何读结果

FCI 能差约为 +0.06980428 Ha。一次短程单行列式计算中，相关系数达 0.99993，能差估计为 +0.08753 Ha，分块标准误只有 0.00115 Ha。共享随机场可以降低波动，试探态偏差仍然存在。在这个小扇区中，完整试探态能复现参考解。

## 如何公平比较

异基时传入物理轨道重叠矩阵 `orbital_overlap`，行对应第一端，列对应第二端。默认配准在同符号辅助场算符之间进行。可用 `align_fields=:index` 检查按序配对的影响。比较配对块差值和等成本独立运行的结果，报告两端各自的误差和能差误差。
