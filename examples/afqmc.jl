include("dimer_model.jl")

# Deliberately short run for checking the interface. Repeat with a longer
# projection and smaller time steps before interpreting the energy.
let eng = dimer_engine()
    hf = engine_solve!(eng, :hf)
    exact = engine_solve!(eng, :fci)
    projected = engine_solve!(eng, :phaseless; backend=:dense, seed=19,
        dt=0.01, n_walkers=32, n_equil=100, n_blocks=12, steps_per_block=20,
        threaded=false)
    @assert hf.details.converged && isfinite(projected.energy_se)
    @show hf.energy exact.energy projected.energy projected.energy_se
    @show projected.energy - exact.energy
    # The complete active space is small enough to give an exact trial here.
    multi = engine_solve!(eng, :multidet_phaseless; n_dets=nothing, backend=:dense,
        n_walkers=8, n_equil=10, n_blocks=5, steps_per_block=10, threaded=false, seed=19)
    @show multi.details.n_dets multi.energy multi.energy_se
    @assert isapprox(multi.energy, exact.energy; atol=1e-9)
end
