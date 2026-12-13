using LinearAlgebra
using Opath
using Random
using Test

const DeadlineCore = Opath.Core

deadline_tracked_path_bytes(scr, centered, data, setup, rng) =
    @allocated DeadlineCore._lrfep_analytic_path!(scr, centered, data, setup, setup.grids, rng, Val(true))

function deadline_test_factor(M)
    H1 = Matrix(Diagonal(collect(range(-0.8, 0.8; length=M))))
    mode = Matrix(Diagonal(fill(0.16, M)))
    mode[1, 2] = mode[2, 1] = 0.13
    ham = ISDFHamiltonian(M, H1, [0.3], [mode], 0.1, [1], 0.0, 1)
    return build_orbital_lrfep_factor(ham)
end

@testset "P0 CPU adaptive deadline and diagnostics" begin
    factor = deadline_test_factor(3)
    config = (; centering=:none, P_min=2, P_init=2, P_max=4, seed=42, min_paths=96, max_paths=96)

    @testset "Expired and delegated deadlines" begin
        for energy_estimator in (:analytic, :fd)
            immediate = lrfep_solve_adaptive(factor, 2, 1, 1.0; config..., energy_estimator, max_time_sec=0.0)
            @test immediate.stop_reason === :max_time_fuse
            @test immediate.n_paths_used == immediate.total_paths_drawn == 0
            @test !immediate.converged && immediate.ess == 0.0
            @test all(isnan, (immediate.energy, immediate.free_energy, immediate.logZ,
                immediate.energy_se, immediate.free_energy_se))
            @test immediate.trotter_err_est == immediate.achieved_err == Inf
            @test immediate.details.avg_phase === immediate.details.max_w_frac === 0.0
            @test immediate.details.deadline_overshoot_sec == immediate.elapsed_sec
            @test isfinite(immediate.details.deadline_overshoot_sec)
        end

        outer_start = time_ns() - UInt64(2_000_000_000)
        delegated = lrfep_solve_adaptive(factor, 2, 1, 1.0; config..., max_time_sec=1.0,
            _t_start_ns=outer_start, _requested_backend=:gpu, _delegation_reason=:udv_required)
        @test delegated.stop_reason === :max_time_fuse
        @test delegated.n_paths_used == 0
        @test delegated.elapsed_sec >= 2.0
        @test delegated.details.deadline_overshoot_sec == delegated.elapsed_sec - 1.0
        @test delegated.details.requested_backend === :gpu
        @test delegated.details.actual_backend === :cpu
        @test delegated.details.delegation_reason === :udv_required
    end

    @testset "Seeded chunks preserve every endpoint" begin
        beta, up, dn, paths = 1.0, 2, 1, 96
        centered = DeadlineCore._lrfep_apply_centering_compact(factor, up, dn, beta, :none)
        data = DeadlineCore._lrfep_wick_data(factor)
        for mode in (:paired, :coarse_only, :fine_only)
            analytic = [DeadlineCore._LRFEPAnalyticAccum(2) for _ in 1:2]
            fd = [DeadlineCore._LRFEPPairedAccum(2, 0.001) for _ in 1:2]
            analytic_rngs = [Xoshiro(42), Xoshiro(42)]
            fd_rngs = [Xoshiro(42), Xoshiro(42)]
            for (i, micro_cap) in enumerate((paths, 11))
                # Run the reference first so compilation stays outside the timed comparison.
                deadline_ns = i == 1 ? typemax(UInt64) : time_ns() + UInt64(60_000_000_000)
                if mode === :paired
                    DeadlineCore._lrfep_paired_analytic_batch!(analytic[i], centered, data, up, dn, beta, paths,
                        analytic_rngs[i]; deadline_ns, micro_cap)
                    DeadlineCore._lrfep_paired_brownian_batch!(fd[i], centered, up, dn, beta, paths, fd_rngs[i];
                        deadline_ns, micro_cap)
                else
                    DeadlineCore._lrfep_single_analytic_batch!(analytic[i], centered, data, up, dn, beta, paths,
                        analytic_rngs[i], mode; deadline_ns, micro_cap)
                    DeadlineCore._lrfep_single_brownian_batch!(fd[i], centered, up, dn, beta, paths, fd_rngs[i], mode;
                        deadline_ns, micro_cap)
                end
            end
            for (accumulators, rngs) in ((analytic, analytic_rngs), (fd, fd_rngs))
                a, b = accumulators
                @test DeadlineCore._lrfep_adaptive_path_count(a, mode) == paths
                @test all(name -> isequal(getfield(a, name), getfield(b, name)), fieldnames(typeof(a)))
                @test rand(rngs[1], UInt64) == rand(rngs[2], UInt64)
            end
        end

        setup = DeadlineCore._lrfep_analytic_setup(centered, up, dn, beta, 2, true)
        scratch = DeadlineCore._lrfep_make_analytic_scratch(centered, data, setup)
        rng = Xoshiro(42)
        deadline_tracked_path_bytes(scratch, centered, data, setup, rng)
        @test deadline_tracked_path_bytes(scratch, centered, data, setup, rng) == 0
    end

    @testset "Finite budget and telemetry" begin
        slow = deadline_test_factor(6)
        opts = (; centering=:none, P_min=2, P_init=24, P_max=48, batch_paths=32, seed=42)
        # Warm the same kernels before measuring a sampling deadline.
        lrfep_solve_adaptive(slow, 2, 1, 1.0; opts..., min_paths=32, max_paths=32, max_time_sec=60.0)
        timed = lrfep_solve_adaptive(slow, 2, 1, 1.0; opts...,
            min_paths=4096, max_paths=4096, max_time_sec=0.05)
        @test timed.stop_reason === :max_time_fuse
        @test !timed.converged
        @test timed.n_paths_used == timed.total_paths_drawn < 4096
        @test iszero(timed.n_paths_used % 32)
        @test 0.05 <= timed.elapsed_sec < 1.0

        sampled = lrfep_solve_adaptive(factor, 2, 1, 1.0; config..., max_time_sec=60.0)
        H1 = [-0.8 0.1; 0.1 0.3]
        ham_free = ISDFHamiltonian(2, H1, Float64[], Matrix{Float64}[], 0.25, Int[], 0.0, 0)
        exact = lrfep_solve_adaptive(ham_free, 1, 1, 1.0; max_time_sec=Inf)
        for sol in (exact, sampled)
            d = sol.details
            @test d.requested_backend === d.actual_backend === :cpu
            @test d.delegation_reason === :none
            @test d.spread0 isa Float64 && isfinite(d.spread0) && d.spread0 >= 0.0
            @test d.udv_threshold === DeadlineCore._LRFEP_UDV_THRESHOLD
            @test d.udv_replay_count isa Int && d.udv_replay_count >= 0
            @test d.endpoint_fallback_count isa Int && d.endpoint_fallback_count >= 0
            @test d.deadline_overshoot_sec === 0.0
        end
        @test exact.details.spread0 === 0.0
        @test sampled.details.spread0 > 0.0
        @test sampled.n_paths_used == config.min_paths
        printed = sprint(show, MIME"text/plain"(), sampled)
        @test occursin("backend=cpu", printed) && occursin("elapsed=", printed) && length(printed) < 400

        bulky = DeadlineCore.LRFEPAdaptiveSolution(NaN, Inf, NaN, Inf, NaN, Inf, Inf, 0.005,
            false, :max_time_fuse, 8, 16, 0, 0, 0.0, 1.0, 0.12349,
            (; actual_backend=:cpu, payload=ones(1000)))
        printed = sprint(show, MIME"text/plain"(), bulky)
        @test occursin("elapsed=0.123 s", printed) && occursin("backend=cpu", printed) && length(printed) < 400
    end

    @testset "Counters record numerical events" begin
        rng = Xoshiro(42)
        field = only(randn!(rng, zeros(1)))
        H1 = zeros(2, 2)
        pivot = reshape([1.0, 0.0], 2, 1)
        strong = OrbitalLRFEPFactor(2, 1, 1, H1, H1, 0.0, pivot,
            zeros(1, 0), fill(90.0 / field, 1, 1), nothing, nothing)
        centered = DeadlineCore._lrfep_apply_centering_compact(strong, 1, 0, 1.0, :none)
        data = DeadlineCore._lrfep_wick_data(strong)
        analytic = DeadlineCore._LRFEPAnalyticAccum(1)
        fd = DeadlineCore._LRFEPPairedAccum(1, 0.03)
        DeadlineCore._lrfep_single_analytic_batch!(analytic, centered, data, 1, 0, 1.0, 1, Xoshiro(42), :coarse_only)
        DeadlineCore._lrfep_single_brownian_batch!(fd, centered, 1, 0, 1.0, 1, Xoshiro(42), :coarse_only)
        @test analytic.udv_replay_count == fd.udv_replay_count == 1

        state = DeadlineCore._lrfep_udv_init(2)
        state.Q .= [0 1; 1 0]
        state.T .= [1 0; 1 1]
        state.log_d .= [230.0, -230.0]
        z, log_z, fallbacks = DeadlineCore._lrfep_udv_sector_log(state, 1, 0, Val(true))
        @test (z, log_z) == DeadlineCore._lrfep_udv_sector_log(state, 1, 0)
        @test fallbacks == 1

        # e₂(U) is zero, so the dense Wick projection uses its wider fallback.
        centered = DeadlineCore._lrfep_apply_centering_compact(factor, 2, 2, 1.0, :none)
        data = DeadlineCore._lrfep_wick_data(factor)
        setup = DeadlineCore._lrfep_analytic_setup(centered, 2, 2, 1.0, 2, false)
        scratch = DeadlineCore._lrfep_make_analytic_scratch(centered, data, setup)
        U = Matrix(Diagonal(ComplexF64[1, 1, -0.5]))
        grid = first(setup.grids)
        point, fallbacks = DeadlineCore._lrfep_analytic_endpoint!(scratch, data, setup,
            U, grid, 0.0, 0.0 + 0.0im, Val(true))
        @test isequal(point, DeadlineCore._lrfep_analytic_endpoint!(scratch, data, setup,
            U, grid, 0.0, 0.0 + 0.0im))
        @test fallbacks == 1
    end

    @testset "Frozen core uses the contracted spin sector" begin
        H1 = Matrix(Diagonal([-3.0, -0.8, 0.2]))
        ham = ISDFHamiltonian(3, H1, Float64[], Matrix{Float64}[], 0.25, Int[], 0.0, 0)
        frozen = lrfep_solve_adaptive(ham, 2, 1, 1.0; frozen_core=1)
        active = DeadlineCore.freeze_core_hamiltonian(ham, 1)
        ref = lrfep_solve_adaptive(active, 1, 0, 1.0)
        @test (frozen.energy, frozen.free_energy, frozen.logZ) == (ref.energy, ref.free_energy, ref.logZ)
        @test_throws ArgumentError lrfep_solve_adaptive(ham, 2, 1, 1.0; frozen_core=2)
    end
end
