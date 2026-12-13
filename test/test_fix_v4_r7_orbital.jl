using LinearAlgebra
using Opath
using Random
using Test

const R7Core = Opath.Core

function r7_orbital_factor(H; pivots=zeros(size(H, 1), 0), pos=zeros(size(pivots, 2), 0),
    neg=zeros(size(pivots, 2), 0), shell_Q=nothing, shell_M=nothing)
    M, R = size(pivots)
    return OrbitalLRFEPFactor(M, R, R, H, H, 0.0, pivots, pos, neg, shell_Q, shell_M)
end

r7_gaussian(rng) = only(randn!(rng, zeros(1)))
r7_log1pexp(x) = max(0.0, x) + log1p(exp(-abs(x)))

@testset "Round 7 orbital and adaptive regressions" begin
    H = zeros(2, 2)
    axis = reshape([1.0, 0.0], 2, 1)
    seed = 71
    draw = r7_gaussian(Xoshiro(seed))

    @testset "R7-1 adaptive replay, weights and RNG position" begin
        beta, h = 1.0, 0.03
        times = (beta - h, beta + h)
        for (pivots, b) in ((axis, 8000 / draw), (Matrix{Float64}(I, 2, 2), -180 / draw))
            factor = r7_orbital_factor(H; pivots, neg=fill(b, size(pivots, 2), 1))
            logtrace(x) = size(pivots, 2) == 1 ? r7_log1pexp(x) : log(2.0) + x
            single = R7Core._LRFEPPairedAccum(1, h)
            rng = Xoshiro(seed)
            R7Core._lrfep_single_brownian_batch!(single, factor, 1, 0, beta, 1, rng, :coarse_only)
            ref_rng = Xoshiro(seed)
            x = r7_gaussian(ref_rng)
            @test only(single.signs_c_lo) == only(single.signs_c_hi) == 1.0
            @test only(single.logs_c_lo) ≈ logtrace(sqrt(times[1]) * b * x) atol=2e-10 rtol=1e-13
            @test only(single.logs_c_hi) ≈ logtrace(sqrt(times[2]) * b * x) atol=2e-10 rtol=1e-13
            @test rand(rng, UInt64) == rand(ref_rng, UInt64)

            paired = R7Core._LRFEPPairedAccum(1, h)
            rng = Xoshiro(seed)
            R7Core._lrfep_paired_brownian_batch!(paired, factor, 1, 0, beta, 1, rng)
            ref_rng = Xoshiro(seed)
            xc = (r7_gaussian(ref_rng) + r7_gaussian(ref_rng)) / sqrt(2)
            @test all(==(1.0), map(only,
                (paired.signs_c_lo, paired.signs_c_hi, paired.signs_f_lo, paired.signs_f_hi)))
            @test only(paired.logs_c_lo) ≈ logtrace(sqrt(times[1]) * b * xc) atol=2e-10 rtol=1e-13
            @test only(paired.logs_c_hi) ≈ logtrace(sqrt(times[2]) * b * xc) atol=2e-10 rtol=1e-13
            @test only(paired.logs_f_lo) ≈ only(paired.logs_c_lo) atol=2e-10 rtol=1e-13
            @test only(paired.logs_f_hi) ≈ only(paired.logs_c_hi) atol=2e-10 rtol=1e-13
            @test rand(rng, UInt64) == rand(ref_rng, UInt64)
        end

        # The field alone triggers replay. The endpoint includes the scalar
        # centering phase/amplitude and the determinant of a filled spin block.
        b, a = 90 / draw, 0.12
        pivots = reshape([0.6, 0.8], 2, 1)
        factor = r7_orbital_factor(H; pivots, pos=fill(a, 1, 1), neg=fill(b, 1, 1))
        compact = R7Core._LRFEPCompactCentered(factor, [1.0], [1.0], [0.17], [-0.23], true)
        function endpoint(xp, xn, tau)
            rt = sqrt(tau)
            z = rt * complex(b * xn, a * xp)
            offset = max(0.0, real(z))
            trace_scaled = exp(-offset) + cis(imag(z)) * exp(real(z) - offset)
            scalar = z - 3rt * complex(-0.23xn, 0.17xp)
            weight = real(trace_scaled * cis(imag(scalar)))
            return sign(weight), log(abs(weight)) + offset + real(scalar)
        end
        batch_size = 8
        for mode in (:paired, :coarse_only, :fine_only)
            acc = R7Core._LRFEPPairedAccum(1, h)
            rng, expected_rng = Xoshiro(seed), Xoshiro(seed)
            if mode === :paired
                R7Core._lrfep_paired_brownian_batch!(acc, compact, 2, 1, beta, batch_size, rng)
            else
                R7Core._lrfep_single_brownian_batch!(acc, compact, 2, 1, beta, batch_size, rng, mode)
            end
            for j in 1:batch_size
                path_rng = Threads.nthreads() == 1 ? expected_rng : Xoshiro(rand(expected_rng, UInt64))
                if mode === :paired
                    xp = r7_gaussian(path_rng) + r7_gaussian(path_rng)
                    xn = r7_gaussian(path_rng) + r7_gaussian(path_rng)
                    s, l = endpoint(xp / sqrt(2), xn / sqrt(2), times[1])
                    @test acc.signs_c_lo[j] == s
                    @test acc.logs_c_lo[j] ≈ l atol=2e-11 rtol=1e-13
                else
                    xp, xn = r7_gaussian(path_rng), r7_gaussian(path_rng)
                    if mode === :fine_only
                        xp += r7_gaussian(path_rng)
                        xn += r7_gaussian(path_rng)
                    end
                end
                if mode !== :coarse_only
                    s, l = endpoint(xp, xn, times[2] / 2)
                    @test acc.signs_f_hi[j] == s
                    @test acc.logs_f_hi[j] ≈ l atol=2e-11 rtol=1e-13
                else
                    s, l = endpoint(xp, xn, times[2])
                    @test acc.signs_c_hi[j] == s
                    @test acc.logs_c_hi[j] ≈ l atol=2e-11 rtol=1e-13
                end
            end
            @test rand(rng, UInt64) == rand(expected_rng, UInt64)
        end

        extreme = r7_orbital_factor(H; pivots=axis, neg=fill(8000 / draw, 1, 1))
        sol = lrfep_solve_adaptive(extreme, 1, 0, 1.0; centering=:none, seed, use_richardson=false,
            P_min=2, P_max=4, P_init=2, min_paths=8, batch_paths=8, max_paths=8)
        @test isfinite(sol.logZ)
        @test sol.total_paths_drawn == 8
        @info "R7-1 adaptive extreme fields" threads=Threads.nthreads() logZ=sol.logZ
    end

    @testset "R7-2 reversible UDV and extreme public trace" begin
        Q0 = [0.6 -0.8; 0.8 0.6]
        for pivots in (axis, Q0[:, 1:1], Q0)
            R = size(pivots, 2)
            factor = r7_orbital_factor(H; pivots, neg=ones(R, 1))
            step = R7Core._lrfep_udv_step(factor, eigen(Symmetric(H)), 1.0)
            state = R7Core._lrfep_udv_init(2)
            ws = R7Core.OrbitalLRFEPWorkspace(2, 2, R)
            fields = R == 1 ? [-100.0] : [-100.0, 29.0]
            R7Core._lrfep_udv_slice!(state, step, zeros(R), fields, ws)
            phase, logz = R7Core._lrfep_udv_sector_log(state, 1, 0)
            @test phase ≈ 1.0 atol=2e-14
            @test logz ≈ (R == 1 ? r7_log1pexp(-100.0) : 29 + r7_log1pexp(-129.0)) atol=2e-12
            R7Core._lrfep_udv_slice!(state, step, zeros(R), -fields, ws)
            phase, logz = R7Core._lrfep_udv_sector_log(state, 1, 0)
            @test phase ≈ 1.0 atol=2e-14
            @test logz ≈ log(2.0) atol=2e-12
            @test state.Q' * state.Q ≈ I atol=2e-14
            @test state.Q * Diagonal(exp.(state.log_d)) * state.T ≈ I atol=4e-12
        end

        for pivots in (axis, Q0[:, 1:1]), magnitude in (8000.0, -8000.0)
            b = magnitude / draw
            factor = r7_orbital_factor(H; pivots, neg=fill(b, 1, 1))
            rng = Xoshiro(seed)
            exponent = b * sum(r7_gaussian(rng) for _ in 1:4) / 2
            exact = r7_log1pexp(exponent)
            result = run_orbital_lrfep(factor, 1, 0, 1.0; P=4, n_paths=1, seed)
            @test isfinite(result.logZ)
            @test result.logZ ≈ exact atol=2e-10 rtol=1e-13
            @info "R7-2 public extreme field trace" logZ=result.logZ exact
        end

        state = R7Core._lrfep_udv_init(2)
        state.Q .= [0 1; 1 0]
        state.log_d .= [64, -64]
        R7Core._lrfep_udv_qr!(state)
        @test state.Q == [0 1; 1 0]
        @test state.T == I
        @test state.log_d == [64, -64]
    end

    @testset "R7-3 single-draw orbital exchange" begin
        target = 0.8909868892813455
        theta = acos((exp(target) - 1) / 2)
        b = theta / draw
        factor = r7_orbital_factor(H; pivots=axis, pos=fill(b, 1, 1))
        zj = exp(complex(-b^2, theta))
        scalar = cis(-theta)
        expected = log(real(scalar * (zj^2 + zj + 1)) / real(scalar * zj))
        result = estimate_lrfep_exchange_splitting(factor, 2, 1.0; P=1, n_paths=1, seed)
        @test result.J_est ≈ expected atol=4e-15
    end

    @testset "R7-4 force from cold projected overlaps" begin
        body = [0.0 0.0; 0.0 1.0]
        cold = reshape([0.0, 1.0], 2, 1)
        for factor in (r7_orbital_factor(body),
            r7_orbital_factor(H; shell_Q=cold, shell_M=ones(1, 1)),
            r7_orbital_factor(body; shell_Q=cold, shell_M=ones(1, 1)))
            result = R7Core.run_orbital_lrfep_dual_force(
                factor, body, zeros(2, 0), zeros(0, 0), 0.0, cold, zeros(2, 0), 2000.0, 1.0;
                P1=1, P2=1, n_paths=2)
            @test result.F_est ≈ -1.0 atol=2e-8
            @test result.F_se == 0.0
            @test !result.floor_clipped
            @test result.Z1 == result.Z2 == 0.0
            @info "R7-4 cold projected force" force=result.F_est floor_clipped=result.floor_clipped
        end
        # Global normalization alone would keep the warm column at unit
        # scale while the occupied cold column still underflowed.
        factor = r7_orbital_factor(body)
        for (up, dn) in ((Matrix{Float64}(I, 2, 2), zeros(2, 0)), (axis, cold))
            result = R7Core.run_orbital_lrfep_dual_force(
                factor, body, zeros(2, 0), zeros(0, 0), 0.0, up, dn, 2000.0, 1.0;
                P1=1, P2=1, n_paths=2)
            @test result.F_est ≈ -1.0 atol=2e-8
            @test !result.floor_clipped
        end
    end

    @testset "R7-5 extreme Hessenberg coefficients and sectors" begin
        U = [0.0 0.0 1e200; 0.0 1.0 0.0; 1e-200 0.0 0.0]
        @test R7Core.lrfep_hessenberg_elem_sym(U) ≈ [1, 1, -1, -1] atol=2e-15
        @test R7Core.lrfep_sector_trace(U, 3, 0) ≈ -1.0 atol=2e-15
        @test R7Core.lrfep_hessenberg_elem_sym(im .* transpose(U)) ≈ [1, im, 1, im] atol=2e-15
        V = Diagonal([1e200, 1e200, 1e-200, 1e-200])
        @test last(R7Core.lrfep_hessenberg_elem_sym(V)) ≈ 1.0 atol=2e-15
        @test R7Core.lrfep_sector_trace(V, 4, 0) ≈ 1.0 atol=2e-15
        mixed = Diagonal([1e200, 1e-200, -1e200])
        @test R7Core.lrfep_sector_trace(mixed, 2, 1) ≈ -1e200 rtol=2e-15
        @test R7Core.lrfep_sector_trace(Matrix(V), 1, 5) == 0

        # The scratch kernel must also keep a nonzero subnormal tail.
        A, v, w = zeros(ComplexF64, 3, 3), zeros(ComplexF64, 3), zeros(ComplexF64, 3)
        f, e = zeros(ComplexF64, 4, 4), zeros(ComplexF64, 4)
        tail = 1e-310
        tiny = [0.0 0.0 1e308; 0.0 1.0 0.0; tail 0.0 0.0]
        R7Core._lrfep_hessenberg_elem_sym!(e, A, v, w, f, tiny)
        @test e ≈ [1, 1, -tail * 1e308, -tail * 1e308] rtol=2e-14
        @info "R7-5 scaled sectors" tr3=R7Core.lrfep_sector_trace(U, 3, 0) tr4=R7Core.lrfep_sector_trace(V, 4, 0)
    end

    @testset "R7-6 small pivots, derivatives and analytic details" begin
        p = [1e-16, 0.0]
        V = Matrix{ComplexF64}(I, 2, 2)
        scratch = zeros(ComplexF64, 2)
        R7Core.apply_rank1_exponential!(V, p, 1e32, scratch)
        @test V ≈ Diagonal([exp(1.0), 1.0]) rtol=2e-15
        @test_throws DimensionMismatch R7Core.apply_rank1_exponential!(V, [0.0], 0.0, scratch)
        @test R7Core.apply_rank1_exponential!(V, zeros(2), 1e32, scratch) === V
        V .= Matrix{ComplexF64}(I, 2, 2)
        R7Core._apply_rank1_exp_fast!(V, reshape(p, 2, 1), 1, dot(p, p), inv(dot(p, p)), 1e32, 0.0, 1.0)
        @test V ≈ Diagonal([exp(1.0), 1.0]) rtol=2e-15

        V .= Matrix{ComplexF64}(I, 2, 2)
        dV = zeros(ComplexF64, 2, 2)
        R7Core._lrfep_dual_rank1!(V, dV, p, p, 1e32, 0.0)
        @test V ≈ Diagonal([exp(1.0), 1.0]) rtol=2e-15
        @test dV ≈ Diagonal([2exp(1.0), 0.0]) rtol=2e-15

        subnormal = [1e-160, 0.0]
        V .= Matrix{ComplexF64}(I, 2, 2)
        fill!(dV, 0)
        R7Core._lrfep_dual_rank1!(V, dV, subnormal, zeros(2), 1e308, 1e308)
        z = 1e308 * dot(subnormal, subnormal)
        @test V[1, 1] ≈ exp(z)
        @test dV[1, 1] ≈ exp(z) * z rtol=2e-5

        sol = lrfep_solve_adaptive(r7_orbital_factor([0.0 0.0; 0.0 1.0]), 1, 0, 1.0)
        @test sol.details.grid_mode === :analytic
        @test sol.details.Z_mean_fine == exp(sol.logZ)
        @test sol.details.Z_mean_f == sol.details.Z_mean_fine
    end
end

@testset "Round 8 orbital and adaptive regressions" begin
    @testset "R8-1 cold rotated overlaps and spin gauges" begin
        H = [1.0 -1.0; -1.0 1.0]
        eye = Matrix{Float64}(I, 2, 2)
        cold = reshape([1.0, -1.0] ./ sqrt(2.0), 2, 1)
        empty_dn = zeros(2, 0)
        factor = r7_orbital_factor(H)
        for beta in (20.0, 100.0), trial in (eye, cold)
            run = run_orbital_lrfep_dual_force(factor, eye, empty_dn, zeros(0, 0), 0.0,
                trial, empty_dn, beta, 1.0; P1=1, P2=1, n_paths=2)
            occupied = size(trial, 2)
            @test run.F_est ≈ -occupied atol=3e-10
            @test run.F_se == 0
            @test !run.floor_clipped
            @test run.Z1 ≈ exp(-2beta) rtol=3e-11
            @test run.Z2 ≈ exp(-2(beta + 1)) rtol=3e-11
        end

        # Check complex pivot phases and an exactly zero primal column with a tangent.
        left = (Matrix{ComplexF64}(I, 2, 2), reshape(ComplexF64[0, 1], 1, 2))
        for second_col in (ComplexF64[2im, 0], zeros(ComplexF64, 2))
            V = hcat(ComplexF64[0, 1 + im], second_col, ComplexF64[0, 2 + im])
            dV = ComplexF64[1  1+im  0; 3  4  -1im]
            before = R7Core._lrfep_dual_overlap(V, dV, left, 2)
            dlog_norm = Ref(0.0 + 0im)
            log_norm, phase = R7Core._lrfep_dual_stabilize!(V, dV, 2, dlog_norm)
            z, dz, log_scale = R7Core._lrfep_dual_overlap(V, dV, left, 2, phase, dlog_norm[])
            @test z * exp(log_norm + log_scale) ≈ before[1] * exp(before[3]) atol=2e-14
            @test dz * exp(log_norm + log_scale) ≈ before[2] * exp(before[3]) atol=2e-14
        end
    end

    @testset "R8-2 and R8-6 representable contractions and tiny pivots" begin
        for (p, alpha) in ((1.0, -40.0), (1e-154, 1.1e308), (1e-154, -1.1e308))
            pivot = [p]
            expected = exp((alpha * p) * p)
            V = ones(ComplexF64, 1, 1)
            R7Core.apply_rank1_exponential!(V, pivot, alpha, zeros(ComplexF64, 1))
            @test only(V) ≈ expected rtol=2e-15
            fill!(V, 1)
            nrm2 = p * p
            R7Core._apply_rank1_exp_fast!(V, reshape(pivot, 1, 1), 1, nrm2, inv(nrm2), alpha, 0.0, 1.0)
            @test only(V) ≈ expected rtol=2e-15
            fill!(V, 1)
            dV = fill(2.0 + 0im, 1, 1)
            R7Core._lrfep_dual_rank1!(V, dV, pivot, pivot, alpha, 0.0)
            @test only(V) ≈ expected rtol=2e-15
            @test only(dV) ≈ expected * (2 + 2 * (alpha * p) * p) rtol=4e-15
        end

        # The tangent of the rotating projector remains representable at this radius.
        p, alpha = 1e-310, 1e308
        V, dV = Matrix{ComplexF64}(I, 2, 2), zeros(ComplexF64, 2, 2)
        R7Core._lrfep_dual_rank1!(V, dV, [p, 0.0], [0.0, 1.0], alpha, 0.0)
        @test dV ≈ [0.0 alpha*p; alpha*p 0.0] rtol=3e-15

        seed = 71
        draw = r7_gaussian(Xoshiro(seed))
        trial = ones(1, 1)
        factor = r7_orbital_factor(zeros(1, 1); pivots=trial, neg=fill(-80 / draw, 1, 1))
        run = run_orbital_lrfep_dual_force(factor, trial, zeros(1, 1), zeros(1, 0), 0.0,
            trial, zeros(1, 0), 1.0, 1.0; P1=1, P2=1, n_paths=1, seed)
        @test run.F_est ≈ -1.0 atol=2e-13
        @test run.Z1 ≈ exp(-80) rtol=2e-13
        @test run.Z2 ≈ exp(-80sqrt(2.0)) rtol=2e-13
        @test !run.floor_clipped
    end

    @testset "R8-3 UDV reconstruction across wide column scales" begin
        for (A, logs) in (
            (ComplexF64[1 1; 0 1], log.([1e250, 1e-250])),
            (ComplexF64[2 1im -1; 1 -3 2im; 1im 4 1], log.([1e250, 3.0, 1e-250])),
            (ComplexF64[2 1im; 1 -3; 1im 4; 0.5 0.25], log.([1e-250, 1e250])),
        )
            state = R7Core._lrfep_udv_init(size(A)...)
            state.Q .= A
            state.log_d .= logs
            R7Core._lrfep_udv_qr!(state)
            expected = A * Diagonal(exp.(logs))
            rebuilt = state.Q * Diagonal(exp.(state.log_d)) * state.T
            @test state.Q' * state.Q ≈ I atol=2e-14
            for j in axes(A, 2)
                @test norm((rebuilt[:, j] - expected[:, j]) / norm(expected[:, j])) < 1e-13
            end
        end

        M = 8
        H = Matrix{Float64}(I, M, M) .- 1 / M
        for beta in (10.0, 19.0, 21.0)
            expected = -6beta + log(7 + exp(-beta))
            run = run_orbital_lrfep(r7_orbital_factor(H), 7, 0, beta; P=1, n_paths=1)
            @test run.logZ ≈ expected atol=2e-12 rtol=0
        end
    end

    @testset "R8-4 and R8-5 wide Hessenberg cycles and spin weights" begin
        U = zeros(6, 6)
        for i in 2:6
            U[i, i - 1] = 1e-70
        end
        U[1, 6] = 1e43
        @test R7Core._lrfep_wide_coefficients(U)
        @test !R7Core._lrfep_wide_coefficients([1.0 1e-16; 1e-16 1.0])
        @test last(R7Core.lrfep_hessenberg_elem_sym(U)) ≈ -1e-307 rtol=3e-15
        @test R7Core.lrfep_sector_trace(U, 6, 0) ≈ -1e-307 rtol=3e-15

        V = Diagonal([1e250, -1e250, 1e-100])
        spin = R7Core.lrfep_hessenberg_spin_traces(V, 4)
        @test spin.Z_T_mz1 ≈ -1e300 rtol=3e-15
        @test spin.Z_T ≈ -3e300 rtol=3e-15
    end

    @testset "R8-7 adaptive means in partition-function units" begin
        H = [1.0 0.25; 0.25 1.0]
        dressed = OrbitalLRFEPFactor(2, 0, 0, H, H, 2.0, zeros(2, 0), zeros(0, 0),
            zeros(0, 0), Matrix{Float64}(I, 2, 2), zeros(2, 2))
        run = lrfep_solve_adaptive(dressed, 0, 0, 1.0; centering=:none, P_init=2,
            P_min=2, P_max=4, min_paths=32, batch_paths=32, max_paths=32)
        details = run.details
        @test details.Z_mean_grid === (details.grid_mode === :coarse_only ? :coarse : :fine)
        @test details.Z_mean_f === details.Z_mean_fine
        @test details.Z_mean_fine ≈ exp(-2 * (1 - details.fd_step)) rtol=2e-14
        analytic = lrfep_solve_adaptive(r7_orbital_factor(H), 0, 0, 1.0)
        @test analytic.details.Z_mean_grid === :analytic

        logs_lo, logs_hi, signs = fill(-200.0, 8), fill(-210.0, 8), ones(8)
        for (is_coarse, grid) in ((false, :fine), (true, :coarse))
            eval = R7Core._lrfep_eval_single_grid(logs_lo, signs, logs_hi, signs, 0.01, 1.0, 0.0, is_coarse)
            @test eval.Z_mean_f == exp(-200.0)
            @test eval.Z_mean_grid === grid
        end
    end
end

@testset "Round 9 orbital regressions" begin
    @testset "R9-1 cold rotated partial Slater force" begin
        H = [1.0 -0.75 0.0; -0.75 1.0 0.0; 0.0 0.0 0.625]
        dH = [0.15 -0.12 0.18; -0.12 0.25 -0.08; 0.18 -0.08 -0.1]
        E, dE, delta = 0.13, 0.065, 0.425
        empty_dn = zeros(3, 0)
        trial = reshape([1.0, -1.0, 0.0], :, 1)
        factor = OrbitalLRFEPFactor(3, 0, 0, H, H, E, empty_dn, zeros(0, 0), zeros(0, 0), nothing, nothing)
        slope = only(trial' * dH * trial) / 2 + dE
        for t in (20.0, 50.0, 100.0)
            run = run_orbital_lrfep_dual_force(factor, dH, empty_dn, zeros(0, 0), dE,
                trial, empty_dn, t, delta; P1=1, P2=2, n_paths=2)
            @test run.F_est ≈ -slope atol=2e-12
            @test run.F_se == 0
            @test !run.floor_clipped
            for (time, z, dz) in ((t, run.Z1, run.dZ1), (t + delta, run.Z2, run.dZ2))
                expected = 2exp(-time * (1.75 + E))
                @test z ≈ expected rtol=3e-13
                @test dz ≈ -time * slope * expected rtol=3e-13
            end
        end
    end

    @testset "R9-2 aligned rank-one contraction" begin
        for scale in (1.0, ldexp(1.0, -400)), field in (-40.0, -40.0 + 0.15im)
            p = scale .* [1.0, 1.0]
            dp = scale .* [1.0, -1.0]
            initial = ones(ComplexF64, 2, 1)
            primal, fast, dual = copy(initial), copy(initial), copy(initial)
            tangent = zeros(ComplexF64, 2, 1)
            alpha = (field / scale) / scale
            nrm2 = dot(p, p)
            R7Core.apply_rank1_exponential!(primal, p, alpha, zeros(ComplexF64, 1))
            R7Core._apply_rank1_exp_fast!(fast, reshape(p, :, 1), 1, nrm2, inv(nrm2), real(alpha), imag(alpha), 1.0)
            R7Core._lrfep_dual_rank1!(dual, tangent, p, dp, alpha, zero(alpha))
            expected = initial .* exp(2field)
            @test primal ≈ expected rtol=3e-15
            @test fast ≈ expected rtol=3e-15
            @test dual ≈ expected rtol=3e-15
            @test tangent ≈ reshape([1.0, -1.0] .* expm1(2field), :, 1) rtol=3e-15
        end
    end

    @testset "R9-3 wide UDV Householder tails" begin
        for tail in (1e-250, 1e-250im)
            A = ComplexF64[1e250 1e250; tail 2tail]
            state = R7Core._lrfep_udv_init(2)
            state.Q .= A
            R7Core._lrfep_udv_qr!(state)
            phase, logabs = R7Core._lrfep_udv_elem_sym_log(state, 2)
            @test state.Q' * state.Q ≈ I atol=2e-14
            @test phase * exp(logabs) ≈ 1e250 * tail rtol=2e-13
        end
    end

    @testset "R9-4 UDV Fourier cancellation" begin
        state = R7Core._lrfep_udv_init(2)
        state.Q .= [0 1; 1 0]
        state.T .= [1 0; 1 1]
        state.log_d .= [230.0, -230.0]
        phase, logabs = R7Core._lrfep_udv_elem_sym_log(state, 1)
        @test phase == 1
        @test logabs ≈ -230.0 atol=2e-13 rtol=0
        state.T[2, 1] = 0
        @test R7Core._lrfep_udv_elem_sym_log(state, 1) == (0.0 + 0.0im, -Inf)
    end

    @testset "R9-5 representable Hessenberg coefficient after subnormal tail product" begin
        U = zeros(10, 10)
        U[1, 10] = 1e24
        for i in 2:10
            U[i, i - 1] = 1e-36
        end
        @test R7Core._lrfep_wide_coefficients(U)
        @test last(R7Core.lrfep_hessenberg_elem_sym(U)) ≈ -1e-300 rtol=3e-15
        @test R7Core.lrfep_sector_trace(U, 10, 0) ≈ -1e-300 rtol=3e-15
    end
end

function r10_rank1_fast_allocated(V, pivots, nrm2, alpha)
    return @allocated R7Core._apply_rank1_exp_fast!(V, pivots, 1, nrm2, inv(nrm2),
        real(alpha), imag(alpha), 1.0)
end

@testset "Round 10 orbital regressions" begin
    @testset "Cold rotated and singular dressed dual force" begin
        Q = [1.0 1.0 1.0 1.0; 1.0 -1.0 1.0 -1.0;
            1.0 1.0 -1.0 -1.0; 1.0 -1.0 -1.0 1.0] / 2
        H = Q * Diagonal([-0.125, 0.1875, 0.5625, 0.9375]) * Q'
        dH = [0.125 0.0 -0.03125 0.0625; 0.0 -0.25 0.125 0.0;
            -0.03125 0.125 0.0 -0.125; 0.0625 0.0 -0.125 0.0625]
        factor = r7_orbital_factor(H)
        up, empty = Q[:, [4]], zeros(4, 0)
        T, delta = 20.0, 0.375
        slope = only(up' * dH * up)
        run = run_orbital_lrfep_dual_force(factor, dH, empty, zeros(0, 0), 0.0,
            up, empty, T, delta; P1=8, P2=10, n_paths=2)
        @test run.F_est ≈ -slope atol=2e-12
        @test iszero(run.F_se)
        @test !run.floor_clipped
        for (t, z, dz) in ((T, run.Z1, run.dZ1), (T + delta, run.Z2, run.dZ2))
            expected = exp(-0.9375t)
            @test z ≈ expected rtol=2e-12
            @test dz ≈ -t * slope * expected rtol=2e-12
        end

        dressed = R7Core.with_nonlocal_shell_dressing(factor, Q[:, [1, 4]],
            [0.09375 -0.03125; -0.03125 -0.0625])
        singular = run_orbital_lrfep_dual_force(dressed, dH, empty, zeros(0, 0), 0.0,
            hcat(up, up), Q[:, [2]], T, delta; P1=8, P2=10, n_paths=2)
        @test all(iszero, (singular.Z1, singular.dZ1, singular.Z2, singular.dZ2,
            singular.F_est, singular.F_se))
        @test singular.floor_clipped_1 && singular.floor_clipped_2
    end

    @testset "Wide singular determinant tangents" begin
        A = Complex{BigFloat}[3 1 1; 2 1 1; 1 3 3]
        dA = zero(A)
        dA[3, 3] = 1
        z, dz, log_scale = R7Core._lrfep_scaled_det_derivative(A, dA)
        @test z == log_scale == 0
        @test dz ≈ 1 rtol=16eps(BigFloat)
        dA[3, 2] = 1
        @test R7Core._lrfep_scaled_det_derivative(A, dA) == (0, 0, 0)
        rank_one = Complex{BigFloat}[1 2 3; 2 4 6; 3 6 9]
        @test R7Core._lrfep_scaled_det_derivative(rank_one, dA) == (0, 0, 0)
        @test R7Core._lrfep_scaled_det_derivative(Complex{BigFloat}[1 1; 2 2],
            Complex{BigFloat}[0 0; 0 1]) == (0, 1, 0)
    end

    @testset "Exactly aligned nonunit rank-one contraction" begin
        base = [1.0, ldexp(11.0, -30)]
        for scale in (1.0, ldexp(1.0, -400)), field in (-80.0 + 0im, -80.0 + 0.31im)
            p = scale .* base
            pivots = reshape(p, :, 1)
            initial = reshape((3.0 - 5.0im) .* base, :, 1)
            alpha = (field / scale) / scale
            primal, fast, dual, tangent = copy(initial), copy(initial), copy(initial), 2 .* initial
            R7Core.apply_rank1_exponential!(primal, p, alpha, zeros(ComplexF64, 1))
            nrm2 = dot(p, p)
            @test r10_rank1_fast_allocated(fast, pivots, nrm2, alpha) == 0
            R7Core._lrfep_dual_rank1!(dual, tangent, p, 3 .* p, alpha, zero(alpha))
            expected, expected_tangent = setprecision(BigFloat, 512) do
                z = Complex{BigFloat}(field) * sum(abs2, BigFloat.(base))
                reference = exp(z) .* initial
                return ComplexF64.(reference), ComplexF64.((2 + 6z) .* reference)
            end
            @test primal ≈ expected rtol=3e-13
            @test fast ≈ expected rtol=3e-13
            @test dual ≈ expected rtol=3e-13
            @test tangent ≈ expected_tangent rtol=3e-13
        end
    end

    @testset "First Hessenberg coefficient after trace cancellation" begin
        tail = ldexp(1.0, -70) * (1 + 2im)
        U = ComplexF64[1 0.125 0.25im; 0.25im tail 0.125; -0.125 0.25 -1]
        @test R7Core.lrfep_hessenberg_elem_sym(U)[2] == tail
        @test R7Core.lrfep_sector_trace(U, 1, 0) == tail
    end
end
