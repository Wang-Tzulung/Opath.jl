using Test, LinearAlgebra, Random, Opath
import Opath.Core as T4Core

function t4_allocated(args...)
    return @allocated T4Core._fs_ph_propagate!(args...)
end

function t4_step_test(factor, trial, same_spin)
    fs = T4Core
    up = trial.C_up[:, 1:2]
    dn = trial.C_dn[:, 1:(same_spin ? 2 : 1)]
    ws = fs._fs_ph_workspace(Val(:thc), factor, factor.H1_raw, factor.E_nn, up, dn,
        same_spin, 1, 1)
    scr = only(ws.scratches)
    half = Matrix(exp(-0.0025 * Symmetric(ws.H1_mf)))
    u, v = complex.(up), same_spin ? nothing : complex.(dn)
    function propagate(method)
        copyto!(u, up)
        same_spin || copyto!(v, dn)
        fs._fs_ph_propagate!(Val(:thc), ws, scr, half, u, v, 1, 2, method, 4.0)
    end
    randn!(Xoshiro(17), ws.assembled_batch)
    ws.assembled_batch .*= 0.2 / (ws.gram_norm * maximum(abs, ws.assembled_batch))
    d = complex.(ws.assembled_batch[:, 1], ws.assembled_batch[:, 2])
    A = ws.P * Diagonal(d) * ws.P'
    exact = half * (I + A + A^2 / 2 + A^3 / 6 + A^4 / 24) * half
    for method in (:pure_t4_guarded, :pure_t4)
        @test propagate(method)
        @test maximum(abs, u - exact * up) < 1e-13
        same_spin || @test maximum(abs, v - exact * dn) < 1e-13
        @test t4_allocated(Val(:thc), ws, scr, half, u, v, 1, 2, method, 4.0) == 0
    end
    @test scr.fallbacks[] == 0
    ws.assembled_batch .*= 30
    @test propagate(:adaptive)
    expected = copy(u)
    expected_dn = same_spin ? nothing : copy(v)
    @test propagate(:pure_t4_guarded)
    @test maximum(abs, u - expected) < 1e-13
    same_spin || @test maximum(abs, v - expected_dn) < 1e-13
    @test scr.fallbacks[] == 1
end

@testset "Guarded THC propagation" begin
    factor = build_shared_pair_lrfep_factor(orbital_fixture("h4_guarded"))
    trial = T4Core.lrfep_saddle_hf(factor, 2, 2)
    for same_spin in (true, false)
        t4_step_test(factor, trial, same_spin)
    end
    run(method, guard=4.0) = Opath.lrfep_phaseless_afqmc(factor, 2, 2; trial_hf=trial,
        backend=:thc, thc_propagator=method, thc_t4_guard=guard, propagator_telemetry=true,
        dt=0.005, n_walkers=8, n_equil=4, n_blocks=6, steps_per_block=10,
        seed=24, threaded=false)
    @test_throws ArgumentError run(:invalid)
    @test_throws ArgumentError run(:pure_t4_guarded, NaN)
    adaptive, guarded = run(:adaptive), run(:pure_t4_guarded)
    @test abs(adaptive.energy - guarded.energy) <= 1e-4
    @test guarded.telemetry.fallbacks == 0
    @test adaptive.telemetry.extinctions == guarded.telemetry.extinctions == 0
    forced = run(:pure_t4_guarded, 0.0)
    @test forced.telemetry.fallbacks > 0
    @test forced.energy == adaptive.energy
    for nd in (1, 2)
        opts = (; backend=:thc, trial_hf=trial, threaded=false, n_walkers=8, n_equil=5,
            n_blocks=4, steps_per_block=10, dt=0.005, seed=24)
        sample(; kwargs...) = Opath.lrfep_phaseless_afqmc(factor,2,nd; opts..., kwargs...)
        default = sample()
        @test default.propagator === :pure_t4_guarded
        for method in (:adaptive, :legacy_t6)
            @test abs(default.energy - sample(thc_propagator=method).energy) < 1e-4
        end
    end
    cas = T4Core.lrfep_multidet_trial(factor, 2, 2; n_dets=4)
    @test length(cas.coeffs) >= 2
    eng = Opath.Apps.opath_engine(factor, 2, 2)
    params = (; backend=:thc, trial=cas, hf=trial, n_walkers=8, n_equil=4, n_blocks=6,
        steps_per_block=10, measure_every=1, dt=0.005, seed=24, threaded=false,
        propagator_telemetry=true)
    direct(; kwargs...) = T4Core.lrfep_multidet_phaseless_afqmc(factor, 2, 2; params..., kwargs...)
    engine(; kwargs...) = Opath.Apps.engine_solve!(eng, :multidet_phaseless; params..., kwargs...).raw
    for solve in (direct, engine)
        @test solve().propagator === :pure_t4_guarded
        legacy = solve(thc_propagator=:legacy_t6)
        adaptive = solve(thc_propagator=:adaptive)
        normal = solve(thc_propagator=:pure_t4_guarded)
        forced = solve(thc_propagator=:pure_t4_guarded, thc_t4_guard=0.0)
        @test abs(legacy.energy - normal.energy) < 1e-4
        @info "THC propagation parity" guarded_minus_legacy=(normal.energy-legacy.energy) guarded_minus_adaptive=(normal.energy-adaptive.energy)
        @test normal.telemetry.fallbacks == 0
        @test normal.telemetry.propagation_sec > 0
        @test abs(normal.energy - adaptive.energy) < 1e-4
        @test forced.telemetry.fallbacks > 0
        @test abs(forced.energy - adaptive.energy) < 1e-12
        @test_throws ArgumentError solve(thc_propagator=:invalid)
        @test_throws ArgumentError solve(thc_t4_guard=NaN)
    end
end
