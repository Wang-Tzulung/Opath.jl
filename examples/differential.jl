include("dimer_model.jl")

# Both endpoints use the same site basis. Change the hopping only.
let a = dimer_engine(1.0), b = dimer_engine(0.95)
    reference = engine_solve!(b, :fci).energy - engine_solve!(a, :fci).energy
    options = (; backend=:dense, seed=31, n_walkers=32, n_equil=100,
        n_blocks=12, steps_per_block=20, threaded=false)
    paired = engine_solve_diff!(a, b; options...)
    @assert isfinite(paired.delta_energy) && isfinite(paired.delta_se)
    @show reference paired.delta_energy paired.delta_se paired.correlation
    # A high path correlation can coexist with trial-state bias. In this
    # four-state sector the complete CAS trial gives an independent check.
    complete = engine_solve_diff!(a, b; tier=:multidet_phaseless, n_dets=nothing, options...)
    @show complete.delta_energy complete.delta_se
    @assert isapprox(complete.delta_energy, reference; atol=1e-9)
    # With identical endpoints the coupled paths should cancel.
    control = engine_solve_diff!(a, a; options...)
    @assert abs(control.delta_energy) < 1e-12 && control.delta_se < 1e-12
end
