# Thermal sampling and projection

English | [中文](../../zh/guide/lrfep_and_afqmc.md)

## Thermal LRFEP
Set `beta` explicitly in inverse Hartree. In `examples/thermal.jl` the same integrals and fixed spin sector are used for two choices of `P` and a thermal FCI reference. Check the internal and free energies separately. Report effective sample size, average phase and path count. For `:adaptive` inspect `details.converged` and `details.stop_reason`.

## Trial-state sensitivity
Run `examples/afqmc.jl` to compare a short single-determinant projection with a complete active-space trial. The latter is feasible for this four-state dimer. A block standard error does not include trial, projection-length, population or time-step bias. Vary these independently and use independent random streams.

## Paired differences
Run `examples/differential.jl` for a hopping change in a common orbital basis. `engine_solve_diff!(a, b)` estimates E₂ − E₁. Both engines need the same spin populations. Supply the physical cross-basis matrix `orbital_overlap` for different bases. Pairing aligns like-signed fields. Compare `delta_se` and paired blocks with independent runs at equal cost. High correlation can coexist with a biased energy difference.

[Work through the paired dimer example](differential.md) to see how a trial change affects the energy difference.
