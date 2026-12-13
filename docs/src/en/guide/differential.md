# Paired energy differences

English | [中文](../../zh/guide/differential.md)

Differential LRFEP couples two phaseless AFQMC calculations. It reports **the second energy minus the first**, in Hartree. Both endpoints must have the same numbers of spin-up and spin-down electrons.

## Change the hopping

The site basis remains fixed. Only the hopping changes, from 1.00 to 0.95 Ha. The same four-state model appears in the [first calculation](../getting_started.md).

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

## Read the result

The FCI difference is about +0.06980428 Ha. In one short single-trial run the correlation was 0.99993, yet the estimated difference was +0.08753 Ha with a block standard error of 0.00115 Ha. A shared random field can suppress fluctuations while trial-state bias remains. The complete trial recovers the reference in this tiny sector.

## Compare fairly

For different bases pass `orbital_overlap`, the matrix of physical overlaps with rows in the first basis and columns in the second. The default alignment matches auxiliary operators within each sign. Test `align_fields=:index` as an ordering control. Compare the paired block differences with independent runs at equal cost. Report errors at both endpoints as well as the difference.
