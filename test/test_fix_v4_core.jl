using Test
using LinearAlgebra
using Random
using Opath

function v4_core_factor(H; E_nn=0.0)
    ham = Opath.Core.ISDFHamiltonian(size(H, 1), H, Float64[], Matrix{Float64}[],
        E_nn, Int[], 0.0, 0)
    return Opath.build_orbital_lrfep_factor(ham)
end

@testset "Round 6 core fixes" begin
    @testset "N120 wide-spectrum canonical traces" begin
        energies = [0.0, 30.0, 36.0]
        H = Matrix(Diagonal(energies))
        Q = Matrix(qr([1.0 2.0 1.0; 2.0 1.0 3.0; 3.0 1.0 2.0]).Q)
        rotated = Q * H * Q'
        beta = 2.0
        e1 = sum(exp.(-beta .* energies))
        e2 = exp(-60) + exp(-72) + exp(-132)
        e3 = exp(-132)
        for P in (1, 16)
            baseline = Opath.run_orbital_lrfep(v4_core_factor(H), 2, 0, beta; P, n_paths=3)
            result = Opath.run_orbital_lrfep(v4_core_factor(rotated), 2, 0, beta; P, n_paths=3)
            @test baseline.Z ≈ e2 rtol=4e-14
            @test result.Z ≈ baseline.Z rtol=4e-14
            # The rounded orthogonal rotation and LAPACK eigensolve perturb
            # the log trace by a few ulps. Also check log consistency directly.
            @test result.logZ ≈ log(e2) atol=6eps(log(e2)) rtol=0
            @test result.logZ ≈ log(result.Z) atol=eps(log(e2)) rtol=0
            @test result.Z_se == 0
            @info "Wide-spectrum canonical trace" P exact=e2 rotated=result.Z relative_error=abs(result.Z / e2 - 1)
        end
        for H_basis in (H, rotated), (n, singlet, triplet) in (
            (1, e1^2 - e2, 3 * e2),
            (2, e2^2 - e1 * e3, 3 * e1 * e3))
            result = Opath.estimate_lrfep_exchange_splitting(v4_core_factor(H_basis), 2n, beta;
                P=2, n_paths=3, b_floor=1e-40)
            @test result.Z_S ≈ singlet rtol=8e-14
            @test result.Z_T ≈ triplet rtol=8e-14
            @test result.J_est ≈ -log(triplet / (3singlet)) / beta atol=4e-14 rtol=0
            @test !result.clipped
        end
        cold = Opath.run_orbital_lrfep(v4_core_factor(rotated), 2, 0, 100.0; P=1, n_paths=2)
        @test isfinite(cold.logZ)
        @test cold.logZ ≈ -3000.0 atol=3e-12 rtol=0
        @test cold.Z == 0
    end

    @testset "Stabilized interacting slice and probe contractions" begin
        H = Matrix(Diagonal([0.0, 13.0, 25.0]))
        pivots = [0.6 0.1; 0.3 0.8; -0.2 0.4]
        factor = Opath.OrbitalLRFEPFactor(3, 2, 2, H, H, 0.0, pivots,
            ones(2, 1), ones(2, 1), nothing, nothing)
        eig = eigen(Symmetric(H))
        y_pos, y_neg = [0.8, -0.4], [0.3, 0.5]
        step = Opath.Core._lrfep_udv_step(factor, eig, 1.0)
        state = Opath.Core._lrfep_udv_init(3)
        ws = Opath.Core.OrbitalLRFEPWorkspace(3, 3, 2)
        Opath.Core._lrfep_udv_slice!(state, step, y_pos, y_neg, ws)
        phase, log_z = Opath.Core._lrfep_udv_sector_log(state, 2, 0)
        # A two-particle transfer can be built directly from the well-
        # conditioned slice factors in the exterior basis.
        pairs = ([1, 2], [1, 3], [2, 3])
        half_step = Diagonal([exp(-sum(eig.values[i]) / 2) for i in pairs])
        wedge2(U) = [det(U[i, j]) for i in pairs, j in pairs]
        fields = map(1:2) do j
            p = pivots[:, j]
            exp(ComplexF64(y_neg[j], y_pos[j]) / 2 * (p * p'))
        end
        R1, R2 = wedge2.(fields)
        exact = tr(half_step * R1 * R2 * R2 * R1 * half_step)
        @test phase * exp(log_z) ≈ exact rtol=2e-12
        @test state.Q' * state.Q ≈ I atol=2e-14

        seed = 71
        probes = Xoshiro(seed + 1)
        sampled = Opath.Core._lrfep_orbital_paths(v4_core_factor(H), 2, 1, 2.0, 1, 4, :slater_probe, seed)
        for j in 1:4
            up, dn = zeros(Int, 2), zeros(Int, 1)
            V = zeros(3, 3)
            Opath.Core._lrfep_coordinate_orbitals!(V, probes, up, 0)
            Opath.Core._lrfep_coordinate_orbitals!(V, probes, dn, 2)
            @test sampled.signs[j] == 1
            @test sampled.logs[j] ≈ log(9.0) - 2sum(eig.values[vcat(up, dn)]) atol=2e-13 rtol=0
        end

        # A real auxiliary field can produce the wide spectrum on its own.
        H_small = Matrix(Diagonal([0.0, 1.0, 2.0]))
        v = reshape([1.0, 0.0, 0.0], 3, 1)
        draw = only(randn!(Xoshiro(seed), zeros(1)))
        coefficient = 80 / abs(draw)
        signed = Opath.OrbitalLRFEPFactor(3, 1, 1, H_small, H_small, 0.0, v,
            zeros(1, 0), fill(coefficient, 1, 1), nothing, nothing)
        field = coefficient * draw
        exact = exp(field - 1) + exp(field - 2) + exp(-3)
        result = Opath.run_orbital_lrfep(signed, 2, 0, 1.0; P=1, n_paths=1, seed)
        @test result.Z ≈ exact rtol=2e-12
    end

    @testset "N121 force shift and relative denominator floor" begin
        force(E_nn; kwargs...) = Opath.run_orbital_lrfep_dual_force(
            v4_core_factor(zeros(1, 1); E_nn), ones(1, 1), zeros(1, 0), zeros(0, 0), 0.0,
            ones(1, 1), zeros(1, 0), 1.0, 0.5; P1=1, P2=1, n_paths=4, kwargs...)
        for E_nn in (0.0, 40.0, -1e4, 1e4)
            result = force(E_nn)
            @test result.F_est ≈ -1.0 atol=2e-15 rtol=0
            @test result.F_est == force(0.0).F_est
            @test result.F_se == 0
            @test !(result.floor_clipped || result.floor_clipped_1 || result.floor_clipped_2)
            clipped = force(E_nn; m_floor=2.0)
            @test clipped.F_est ≈ -0.5 atol=2e-15 rtol=0
            @test clipped.floor_clipped && clipped.floor_clipped_1 && clipped.floor_clipped_2
        end
        @test force(40.0).Z1 ≈ exp(-40.0) rtol=2e-15
        @test force(40.0).Z2 ≈ exp(-60.0) rtol=2e-15

        empty_overlap = Opath.run_orbital_lrfep_dual_force(
            v4_core_factor(zeros(2, 2)), zeros(2, 2), zeros(2, 0), zeros(0, 0), 0.0,
            zeros(2, 2), zeros(2, 0), 1.0, 0.5; P1=1, P2=1, n_paths=3)
        @test empty_overlap.F_est == empty_overlap.F_se == 0
        @test empty_overlap.floor_clipped && empty_overlap.floor_clipped_1 && empty_overlap.floor_clipped_2
        @test_throws ArgumentError v4_core_factor(zeros(1, 1); E_nn=Inf)
        @test_throws ArgumentError Opath.run_orbital_lrfep_dual_force(
            v4_core_factor(zeros(1, 1)), ones(1, 1), zeros(1, 0), zeros(0, 0), NaN,
            ones(1, 1), zeros(1, 0), 1.0, 0.5; P1=1, P2=1, n_paths=3)
    end

    @testset "N116 exchange shift and clipping indicators" begin
        H = Matrix(Diagonal([0.0, 0.5]))
        gap(H, E_nn; kwargs...) = Opath.estimate_lrfep_exchange_splitting(
            v4_core_factor(H; E_nn), 2, 1.0; P=2, n_paths=4, kwargs...)
        expected = log(1 + exp(0.5) + exp(-0.5))
        for c in (-1e4, 0.0, 40.0, 1e4)
            result = gap(H + c * I, c)
            @test result.J_est ≈ expected atol=3e-15 rtol=0
            @test result.J_se == 0
            @test !(result.clipped || result.m_floor_clipped || result.b_floor_clipped)
        end
        denominator = gap(H, 40.0; m_floor=100.0)
        @test denominator.clipped && denominator.m_floor_clipped && !denominator.b_floor_clipped
        ratio = gap(Matrix(Diagonal([0.0, 20.0])), 40.0)
        @test ratio.J_est ≈ -log(1e-6) atol=2e-15 rtol=0
        @test ratio.clipped && !ratio.m_floor_clipped && ratio.b_floor_clipped
        both = gap(H, 40.0; m_floor=100.0, b_floor=2.0)
        @test both.J_est ≈ -log(2) atol=2e-15 rtol=0
        @test both.J_se == 0
        @test both.clipped && both.m_floor_clipped && both.b_floor_clipped
    end


end

@testset "Pulay weights and solver recovery policies" begin
    weights = Opath.Core._pulay_weights
    @test weights([[1., 0.], [0., 2.]]) ≈ [0.8, 0.2]
    repeated = [[1.], [1.]]
    @test isnothing(weights(repeated))
    @test weights(repeated; regularize=true) ≈ [0.5, 0.5]
    @test weights(repeated; pseudoinverse=true) ≈ [0.5, 0.5]
    @test isnothing(weights([[1.], [1.01]]; weight_limit=25.0))
    @test weights([[1.], [1.01]]) ≈ [101., -100.]
end
