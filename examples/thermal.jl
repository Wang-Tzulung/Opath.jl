include("dimer_model.jl")

# Check the effect of refining the grid against the canonical reference.
let eng = dimer_engine(), beta = 0.25
    exact = engine_solve!(eng, :fci; beta)
    for P in (2, 4)
        r = engine_solve!(eng, :small_p; beta, P, seed=7201, batch_paths=128,
            max_paths=512, max_time_sec=Inf)
        @assert isfinite(r.energy) && isfinite(r.free_energy)
        @show P r.details.avg_phase r.details.ess r.energy_se
        @show r.energy - exact.energy r.free_energy - exact.free_energy
    end
end
