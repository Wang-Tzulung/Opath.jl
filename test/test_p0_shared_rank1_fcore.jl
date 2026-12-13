using LinearAlgebra
using Opath
using Random
using Test

const SharedPairCore = Opath.Core

function p0_pair_ham(H1, weights, modes; nuclear=0.25)
    return ISDFHamiltonian(size(H1, 1), H1, weights, modes, nuclear,
        collect(eachindex(weights)), 0.0, length(weights))
end

function p0_pair_mode(factor, coefficients)
    P = factor.pivots
    return (P .* transpose(coefficients)) * transpose(P)
end

function p0_check_factor(ham)
    shared = SharedPairCore.build_shared_pair_lrfep_factor(ham)
    per_mode = build_orbital_lrfep_factor(ham; representation=:mode)
    M = ham.M
    @test shared.R_piv == shared.R_eff == size(shared.pivots, 2)
    @test shared.R_eff <= M * (M + 1) ÷ 2
    @test shared.H1_raw == per_mode.H1_raw
    @test shared.H1_eff == per_mode.H1_eff
    @test shared.H1_eff ≈ ham.H1 - sum(λ / 2 * L^2 for (λ, L) in zip(ham.lambdas, ham.L_ops))
    @test shared.E_nn == ham.E_nn

    pair_eri = zeros(M^2, M^2)
    for (B, sign) in ((shared.B_pos, 1.0), (shared.B_neg, -1.0))
        indices = findall(λ -> sign * λ > 0, ham.lambdas)
        @test size(B) == (shared.R_eff, length(indices))
        for (column, a) in enumerate(indices)
            mode = p0_pair_mode(shared, view(B, :, column))
            @test mode ≈ sqrt(abs(ham.lambdas[a])) * ham.L_ops[a] rtol=2e-14 atol=2e-14
            flattened = vec(mode)
            pair_eri .+= sign .* (flattened * transpose(flattened))
        end
    end
    reference = [SharedPairCore.isdf_eri(ham, p, q, r, s)
        for p in 1:M, q in 1:M, r in 1:M, s in 1:M]
    @test pair_eri ≈ reshape(reference, M^2, M^2) rtol=2e-14 atol=2e-14
    return shared
end

@testset "P0-B exact shared pair and frozen core" begin
    @testset "Signed reconstruction, pruning and validation" begin
        rng = Xoshiro(93)
        M = 5
        modes = [Matrix(Symmetric(randn(rng, M, M))) for _ in 1:7]
        ham = p0_pair_ham(Matrix(Symmetric(randn(rng, M, M))),
            [0.5, -0.3, 0.12, -0.2, 1.1, 0.4, -0.17], modes)
        p0_check_factor(ham)

        diagonal = Matrix(Diagonal([0.0, 0.0, 1e-14]))
        pair = [1.0 1.0 0.0; 1.0 1.0 0.0; 0.0 0.0 0.0]
        sparse = p0_pair_ham(zeros(3, 3), [3.0, -1.0, 0.0, 2.0],
            [diagonal, pair, ones(3, 3), zeros(3, 3)])
        shared = build_orbital_lrfep_factor(sparse; representation=:shared_pair, tol=1e-2)
        @test shared.R_eff == shared.R_piv == 2
        @test size(shared.B_pos) == size(shared.B_neg) == (2, 1)
        @test shared.B_pos[1, 1] == sqrt(3.0) * 1e-14
        @test p0_pair_mode(shared, view(shared.B_neg, :, 1)) ≈ pair atol=1e-14
        @test build_orbital_lrfep_factor(sparse).pivots ==
            build_orbital_lrfep_factor(sparse; representation=:mode).pivots

        cancel = [3.0 1.0 2.0; 1.0 1.0 0.0; 2.0 0.0 2.0]
        canceled_ham = p0_pair_ham(zeros(3, 3), [2.0], [cancel])
        canceled = SharedPairCore.build_shared_pair_lrfep_factor(canceled_ham)
        @test canceled.R_eff == 2
        @test p0_pair_mode(canceled, view(canceled.B_pos, :, 1)) ≈ sqrt(2.0) * cancel atol=1e-14

        empty_ham = p0_pair_ham(zeros(3, 3), Float64[], Matrix{Float64}[])
        empty_shared = SharedPairCore.build_shared_pair_lrfep_factor(empty_ham)
        @test empty_shared.R_piv == empty_shared.R_eff == 0
        @test size(empty_shared.pivots) == (3, 0)
        @test size(empty_shared.B_pos) == size(empty_shared.B_neg) == (0, 0)
        @test_throws ArgumentError build_orbital_lrfep_factor(ham; representation=:unknown)
        bad_mode = p0_pair_ham(zeros(2, 2), [1.0], [[0.0 1.0; 0.0 0.0]])
        for representation in (:mode, :shared_pair, :auto)
            @test_throws ArgumentError build_orbital_lrfep_factor(bad_mode; representation)
            @test_throws ArgumentError build_orbital_lrfep_factor(ham; representation, tol=-1.0)
        end
    end

    @testset "Molecular FCIDUMP and automatic 28-orbital compression" begin
        # Rounded minimal-basis H₂ integrals at 1.4 bohr in a symmetry-adapted basis.
        fcidump = IOBuffer("""
            &FCI NORB=2, NELEC=2, MS2=0,
            ORBSYM=1,5, ISYM=1,
            &END
            0.674493 1 1 1 1
            0.697397 2 2 2 2
            0.663472 2 2 1 1
            0.181287 2 1 2 1
            -1.252477 1 1 0 0
            -0.475934 2 2 0 0
            0.7142857142857143 0 0 0 0
            """)
        p0_check_factor(SharedPairCore.read_fcidump(fcidump).ham)

        M, n_modes = 28, 349
        rng = Xoshiro(281)
        modes = [Matrix(Symmetric(0.01 .* randn(rng, M, M))) + I for _ in 1:n_modes]
        weights = [isodd(a) ? 0.02 : -0.01 for a in 1:n_modes]
        ham = p0_pair_ham(zeros(M, M), weights, modes)
        per_mode = build_orbital_lrfep_factor(ham; representation=:mode)
        auto = build_orbital_lrfep_factor(ham)
        shared = SharedPairCore.build_shared_pair_lrfep_factor(ham)
        @test per_mode.R_eff == 9772
        @test auto.R_piv == auto.R_eff == 406
        @test auto.pivots == shared.pivots
        @test auto.B_pos == shared.B_pos && auto.B_neg == shared.B_neg
        @test auto.H1_eff == per_mode.H1_eff
        @test p0_pair_mode(auto, view(auto.B_pos, :, 1)) ≈ sqrt(weights[1]) * modes[1] atol=2e-14
        @test p0_pair_mode(auto, view(auto.B_neg, :, 1)) ≈ sqrt(-weights[2]) * modes[2] atol=2e-14
    end

    @testset "Commuting rank-one slices agree to roundoff" begin
        for (M, beta) in ((4, 1.0), (5, 2.0), (6, 5.0))
            H1 = Matrix(Diagonal(range(-0.5, 0.6; length=M)))
            L_pos = Matrix(Diagonal(range(-0.3, 0.5; length=M)))
            L_neg = Matrix(Diagonal(range(0.1, 0.4; length=M)))
            ham = p0_pair_ham(H1, [0.4, -0.2], [L_pos, L_neg])
            tau = beta / 32
            for representation in (:mode, :shared_pair)
                f = build_orbital_lrfep_factor(ham; representation)
                half = Diagonal(exp.(-tau .* diag(f.H1_eff) ./ 2))
                V = Matrix{ComplexF64}(I, M, M)
                y_pos, y_neg = 0.7 .* f.B_pos[:, 1], -0.4 .* f.B_neg[:, 1]
                SharedPairCore.apply_rank1_palindromic_slice!(V, half, f, y_pos, y_neg, tau)
                field = (0.7im * sqrt(0.4)) .* diag(L_pos) - (0.4 * sqrt(0.2)) .* diag(L_neg)
                reference = Diagonal(exp.(-tau .* diag(f.H1_eff) .+ sqrt(tau) .* field))
                @test V ≈ reference rtol=0 atol=1e-14
            end
        end
    end

    @testset "Adaptive thermal consistency with FCI" begin
        rng = Xoshiro(442)
        for (M, beta) in ((4, 1.0), (5, 2.0), (6, 5.0))
            H1 = Matrix(Diagonal(range(-0.5, 0.6; length=M)))
            modes = [Matrix(Symmetric(0.13 .* randn(rng, M, M))) for _ in 1:2]
            ham = p0_pair_ham(H1, [0.4, -0.02], modes)
            per_mode = build_orbital_lrfep_factor(ham; representation=:mode)
            shared = build_orbital_lrfep_factor(ham; representation=:shared_pair)
            settings = (; energy_estimator=:analytic, centering=:uniform, tol=0.01,
                P_init=16, P_min=16, P_max=32, min_paths=256, max_paths=512,
                max_time_sec=Inf, seed=806)
            mode_sol = lrfep_solve_adaptive(per_mode, 1, 1, beta; settings...)
            pair_sol = lrfep_solve_adaptive(shared, 1, 1, beta; settings...)
            exact = solve_isdf_thermal_fci(ham, 1, 1, beta)
            for sol in (mode_sol, pair_sol)
                @test isfinite(sol.energy) && isfinite(sol.energy_se)
                @test abs(sol.energy - exact.energy) <= 5 * sol.energy_se + sol.trotter_err_est + 0.003
                @test abs(sol.free_energy - exact.free_energy) <=
                    5 * sol.free_energy_se + sol.trotter_err_est + 0.003
            end
            # The paired draws share Gaussian modes. Remaining differences at
            # finite step arise from ordering of noncommuting rank-one terms.
            @test mode_sol.energy ≈ pair_sol.energy atol=1e-4
            @test mode_sol.free_energy ≈ pair_sol.free_energy atol=5e-4
        end
    end

    @testset "Roundoff parity for commuting fields" begin
        for (M, beta) in ((4, 1.0), (5, 2.0), (6, 5.0))
            H1 = Matrix(Diagonal(range(-0.5, 0.6; length=M)))
            mode = Matrix(0.3I, M, M)
            ham = p0_pair_ham(H1, [0.4], [mode])
            exact = solve_isdf_thermal_fci(ham, 1, 1, beta)
            for representation in (:mode, :shared_pair)
                factor = build_orbital_lrfep_factor(ham; representation)
                sol = lrfep_solve_adaptive(factor, 1, 1, beta; centering=:uniform,
                    P_init=4, P_min=4, P_max=8, min_paths=32, max_paths=32, max_time_sec=Inf)
                @test sol.energy ≈ exact.energy rtol=0 atol=1e-12
                @test sol.free_energy ≈ exact.free_energy rtol=0 atol=1e-12
            end
        end
    end

    @testset "Frozen core equals the determinant restriction" begin
        rng = Xoshiro(309)
        M, n_core = 5, 2
        H1 = Matrix(Symmetric(randn(rng, M, M)))
        modes = [Matrix(Symmetric(randn(rng, M, M))) for _ in 1:3]
        modes[end][3:5, 3:5] .= 0.0
        ham = p0_pair_ham(H1, [0.4, -0.3, 0.7], modes)
        frozen = SharedPairCore.freeze_core_hamiltonian(ham, n_core)
        @test frozen.M == 3 && frozen.M_aux == length(frozen.L_ops) == 2
        @test isempty(frozen.pivots)
        @test frozen.L_ops == [modes[a][3:5, 3:5] for a in 1:2]

        for (up, dn) in ((0, 0), (1, 1), (2, 1))
            h_full, _, _, determinants = SharedPairCore._isdf_fci_matrix(ham, up+n_core, dn+n_core)
            core_mask = (UInt64(1) << n_core) - 1
            keep = findall(d -> all(mask -> mask & core_mask == core_mask, d), determinants)
            expected = h_full[keep, keep] + ham.E_nn * I
            h_active, _, _, _ = SharedPairCore._isdf_fci_matrix(frozen, up, dn)
            @test h_active + frozen.E_nn * I ≈ expected rtol=0 atol=1e-12
            @test SharedPairCore.solve_fci_isdf(frozen, up, dn).energy ≈
                eigmin(Symmetric(expected)) atol=1e-12
        end

        unchanged = SharedPairCore.freeze_core_hamiltonian(ham, 0)
        @test unchanged.H1 == ham.H1 && unchanged.H1 !== ham.H1
        @test unchanged.lambdas == ham.lambdas && unchanged.lambdas !== ham.lambdas
        @test unchanged.pivots == ham.pivots && unchanged.pivots !== ham.pivots
        @test unchanged.L_ops == ham.L_ops && all(a -> a[1] !== a[2], zip(unchanged.L_ops, ham.L_ops))
        @test_throws ArgumentError SharedPairCore.freeze_core_hamiltonian(ham, -1)
        @test_throws ArgumentError SharedPairCore.freeze_core_hamiltonian(ham, M)
    end

    @testset "Deep decoupled core and THC preflight" begin
        H1 = Matrix(Diagonal([-30.0, -0.7, 0.1, 1.1]))
        mode = Matrix(Diagonal([0.8, 0.4, 0.1, 0.2]))
        ham = p0_pair_ham(H1, [0.2], [mode])
        frozen = SharedPairCore.freeze_core_hamiltonian(ham, 1)
        @test SharedPairCore.solve_fci_isdf(ham, 2, 2).energy ≈
            SharedPairCore.solve_fci_isdf(frozen, 1, 1).energy rtol=0 atol=1e-12
        full_factor, active_factor = map(build_orbital_lrfep_factor, (ham, frozen))
        span(f) = SharedPairCore._lrfep_udv_energy_span(eigen(Symmetric(f.H1_eff)), f)
        @test span(full_factor) > 30 && span(active_factor) < 2

        @test_throws ArgumentError build_thc_lrfep_factor(ham; max_bytes=8 * ham.M^4 - 1)
        @test build_thc_lrfep_factor(ham; max_bytes=8 * ham.M^4).factor.R_eff > 0
        @test_throws ArgumentError build_thc_lrfep_factor(ham; max_bytes=0)
        M = 65
        large = p0_pair_ham(zeros(M, M), Float64[], Matrix{Float64}[])
        @test_throws ArgumentError build_thc_lrfep_factor(large)
    end

    @testset "Optional stabilized endpoint fallback count" begin
        state = SharedPairCore._lrfep_udv_init(2)
        state.Q .= [0 1; 1 0]
        state.T .= [1 0; 1 1]
        state.log_d .= [230.0, -230.0]
        result = SharedPairCore._lrfep_udv_sector_log(state, 1, 1)
        @test SharedPairCore._lrfep_udv_sector_log(state, 1, 1, Val(true)) == (result..., 1)
        @test SharedPairCore._lrfep_udv_sector_log(state, 0, 0, Val(true)) == (1.0 + 0.0im, 0.0, 0)
    end
end
