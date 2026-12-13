# A two-site Hubbard model

English | [中文](../zh/getting_started.md)

## Run the example

From the standalone checkout, run `julia --project=. examples/hubbard_dimer.jl` with Julia 1.10 or newer. Alternatively, start `julia --project=.` and paste the following code. The hopping is 1 Ha and the on-site repulsion is 4 Ha.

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

## Verify the energies

There are four states with one electron of each spin. The energies in Ha are 2 − √8, 0, 4 and 2 + √8. At β = 1 Ha⁻¹, the Boltzmann average is −0.538287172 Ha and the Helmholtz free energy is −1.198768044 Ha. The example verifies both.

Next, [change the hopping and compute the difference](guide/differential.md).
