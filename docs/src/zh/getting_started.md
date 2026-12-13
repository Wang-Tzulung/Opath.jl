# 双格点 Hubbard 模型

[English](../en/getting_started.md) | 中文

## 运行算例

使用 Julia 1.10 或以上版本。在独立仓库根目录运行 `julia --project=. examples/hubbard_dimer.jl`，或启动 `julia --project=.` 后粘贴下方代码。跃迁参数为 1 Ha，在位排斥为 4 Ha。

```julia
using Opath
h = [0.0 -1.0; -1.0 0.0]
sites = [[1.0 0.0; 0.0 0.0], [0.0 0.0; 0.0 1.0]]
ham = ISDFHamiltonian(h, [4.0, 4.0], sites)
eng = opath_engine(ham, 1, 1)
ground = engine_solve!(eng, :fci)
thermal = engine_solve!(eng, :fci; beta=1.0)
@assert ground.energy ≈ 2 - sqrt(8)
@show thermal.energy thermal.free_energy
```

## 核对能量

上、下自旋各一个电子，四个能级为 2 − √8、0、4 和 2 + √8，单位为 Ha。β = 1 Ha⁻¹ 时，玻尔兹曼加权内能为 −0.538287172 Ha，亥姆霍兹自由能为 −1.198768044 Ha。示例会自动核对这两个量。

接下来可以[改变跃迁强度并计算能差](guide/differential.md)。
