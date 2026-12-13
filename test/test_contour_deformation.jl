using Test
using LinearAlgebra
using Random
using Statistics
using Opath
using Opath.Core
using Opath.Apps

@testset "Unbiased Complex Contour Deformation" begin
    @testset "Shift equivalence & Fourier/smooth-map invariants" begin
        factor = build_orbital_lrfep_factor(orbital_fixture("h2_contour"))
        N = 2
        c_hf = Opath.Core._lrfep_apply_centering_compact(factor, 1, 1, 5.0, :hartree)
        tp = N .* c_hf.s_pos
        tn = N .* c_hf.s_neg
        c_sh = Opath.Core._lrfep_build_compact_shifted(factor, tp, tn, N)
        @test isapprox(c_hf.factor.H1_eff, c_sh.factor.H1_eff; atol=1e-13)
        @test isapprox(c_hf.factor.E_nn, c_sh.factor.E_nn; atol=1e-13)
        @test isapprox(c_hf.s_pos, c_sh.s_pos; atol=1e-13)

        # Orthogonal real Matsubara transform for odd and even P
        for P in (3, 4, 5, 8)
            F, m_ints = Opath.Core._cd_real_fourier_matrix(P)
            @test opnorm(transpose(F) * F - Matrix{Float64}(I, P, P)) < 1e-13
            @test m_ints[1] == 0.0
        end

        # 1D smooth bounded-tail integral check: E[e^{-lambda*xi^2/2} * jac * e^{(u^2-xi^2)/2}] == (1+lambda)^(-1/2)
        rng = MersenneTwister(123)
        lam = 18.0
        a = inv(sqrt(1.0 + lam))
        r = 3.5
        n_mc = 16_384
        vals_plain = Float64[]
        vals_def = Float64[]
        for _ in 1:n_mc
            u = randn(rng)
            push!(vals_plain, exp(-0.5 * lam * u * u))
            xi, dlw = Opath.Core._cd_smooth_deform_1d(u, a, r)
            push!(vals_def, exp(-0.5 * lam * xi * xi + dlw))
        end
        exact_i = inv(sqrt(1.0 + lam))
        @test abs(mean(vals_def) - exact_i) < 4.0 * (std(vals_def) / sqrt(n_mc))
        @test var(vals_def) < 0.2 * var(vals_plain)
    end

    @testset "Strict zero bias on positive-only H2 :dz & signed-channel synthetic" begin
        ham_h2 = orbital_fixture("h2_contour")
        th_h2 = solve_isdf_thermal_fci(ham_h2, 1, 1, 5.0)

        for mode in (:shift_only, :rpa_smooth, :full)
            res = lrfep_contour_sample(ham_h2, 1, 1, 5.0; P=8, n_paths=1024, mode, seed=42)
            @test isfinite(res.energy) && isfinite(res.energy_se)
            @test res.ess_ratio > 0.25
            @test abs(res.energy - th_h2.energy) < max(4.0 * res.energy_se, 8e-3)
        end

        # Mixed-sign (B_neg != 0) frustrated 4-orbital Hamiltonian
        H1 = [-1.1 0.18 0.05 0.02; 0.18 -0.65 0.12 0.04; 0.05 0.12 0.35 0.14; 0.02 0.04 0.14 0.72]
        L1 = [0.6 0.2 0.0 0.0; 0.2 0.5 0.1 0.0; 0.0 0.1 -0.2 0.05; 0.0 0.0 0.05 -0.3]
        L2 = [0.3 -0.25 0.1 0.0; -0.25 0.4 0.15 0.0; 0.1 0.15 -0.3 0.1; 0.0 0.0 0.1 -0.2]
        L3 = [0.2 0.05 0.35 0.0; 0.05 -0.1 0.15 0.2; 0.35 0.15 0.25 -0.1; 0.0 0.2 -0.1 -0.15]
        ham_signed = ISDFHamiltonian(4, H1, [0.55, -0.32, 0.25], [L1, L2, L3], 0.15, Int[], 0.0, 3)
        th_signed = solve_isdf_thermal_fci(ham_signed, 2, 2, 4.0)

        opt = lrfep_optimize_contour_shift(ham_signed, 2, 2, 4.0; P=4, n_iters=6, seed=77)
        @test length(opt.theta_pos) >= 1 && length(opt.theta_neg) >= 1
        @test opt.val_log_m2_opt <= opt.val_log_m2_init + 1e-6

        res_s = lrfep_contour_sample(ham_signed, 2, 2, 4.0; P=8, n_paths=1024, mode=:full, seed=42)
        @test isfinite(res_s.energy) && isfinite(res_s.energy_se)
        @test abs(res_s.energy - th_signed.energy) < max(4.0 * res_s.energy_se, 8e-3)
    end

    @testset "ESS / variance improvement & engine / adaptive integration" begin
        h2o_p = joinpath(@__DIR__, "data", "dcsd", "H2O_sto3g.fcidump")
        if isfile(h2o_p)
            fc = read_fcidump(h2o_p)
            ham = Opath.Core.freeze_core_hamiltonian(fc.ham, 1)
            th = solve_isdf_thermal_fci(ham, 4, 4, 5.0)
            plain = lrfep_small_p_sample(ham, 4, 4, 5.0; P=4, max_paths=512, batch_paths=256, seed=42)
            rpa_c = lrfep_contour_sample(ham, 4, 4, 5.0; P=4, n_paths=512, mode=:rpa_smooth, seed=42)
            @test rpa_c.ess > plain.ess
            @test abs(rpa_c.energy - th.energy) < max(4.0 * rpa_c.energy_se, 20e-3)
        end

        # Adaptive centering=:contour & OpathEngine :contour cache reuse
        eng = opath_engine(build_orbital_lrfep_factor(orbital_fixture("h2_eq_sz")), 1, 1)
        engine_solve!(eng, :hf; beta=4.0)
        rc = engine_solve!(eng, :contour; beta=4.0, P=4, n_paths=128, mode=:full, seed=7)
        @test rc.tier === :contour
        @test :factor in rc.cache_hits && :hf in rc.cache_hits
        @test isfinite(rc.energy) && isfinite(rc.energy_se)

        sol_ad = lrfep_solve_adaptive(eng.factor_cache, 1, 1, 4.0; centering=:contour,
            tol=:loose, max_time_sec=3.0, batch_paths=64, min_paths=64, max_paths=256)
        @test isfinite(sol_ad.energy)
    end
end
