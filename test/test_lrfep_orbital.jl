using Test
using LinearAlgebra
using Random
using Opath

function lrfep_test_ham(H, weights=Float64[], modes=Matrix{Float64}[]; E_nn=0.0)
    return Opath.Core.ISDFHamiltonian(size(H, 1), H, weights, modes, E_nn,
        collect(eachindex(weights)), 0.0, length(weights))
end

function lrfep_test_eri(factor, p, q, r, s)
    a = factor.pivots[p, :] .* factor.pivots[q, :]
    b = factor.pivots[r, :] .* factor.pivots[s, :]
    return dot(factor.B_pos' * a, factor.B_pos' * b) -
           dot(factor.B_neg' * a, factor.B_neg' * b)
end

function lrfep_test_rank1_allocations()
    V = ComplexF64[1 2; 3 4; 0 1]
    pivots = [1.0 0.1; -0.7 0.6; 0.3 -0.2]
    p = view(pivots, :, 1)
    scratch = zeros(ComplexF64, 2)
    Opath.Core.apply_rank1_exponential!(V, p, 0.1im, scratch)
    return @allocated Opath.Core.apply_rank1_exponential!(V, p, 0.1im, scratch)
end

# Independent deterministic reference for the expectation of one stochastic
# slice in the two-electron (1,1) sector. Gaussian quadrature nodes come from
# the orthonormal Hermite Jacobi matrix for standard-normal probability.
function lrfep_test_averaged_trace(factor, beta, P; order=12)
    @assert isempty(factor.B_neg)
    M = factor.M
    tau = beta / P
    H = ComplexF64.(exp(-tau * factor.H1_eff / 2))
    rule = eigen(SymTridiagonal(zeros(order), sqrt.(1:(order - 1))))
    nodes = rule.values
    weights = abs2.(rule.vectors[1, :])
    k = size(factor.B_pos, 2)
    zero_field = zeros(factor.R_eff)
    ws = Opath.Core.OrbitalLRFEPWorkspace(M, M, factor.R_eff)
    transfer = zeros(ComplexF64, M^2, M^2)
    for index in CartesianIndices(ntuple(_ -> order, k))
        xi = [nodes[i] for i in Tuple(index)]
        weight = prod(i -> weights[i], Tuple(index); init=1.0)
        U = Matrix{ComplexF64}(I, M, M)
        Opath.Core.apply_rank1_palindromic_slice!(U, H, factor, factor.B_pos * xi, zero_field, tau; ws)
        transfer .+= (weight * exp(-tau * factor.E_nn)) .* kron(U, U)
    end
    return real(tr(transfer^P))
end

@testset "Orbital LRFEP" begin
    @testset "Rank-one update and lossless signed modes" begin
        V = ComplexF64[1 + 2im 2 - im; 3 4; 0 1]
        p = [1.0, -0.7, 0.3]
        alpha = 0.3 - 0.2im
        reference = exp(alpha * (p * p')) * V
        @test Opath.Core.apply_rank1_exponential!(copy(V), p, alpha, zeros(ComplexF64, 2)) ≈ reference atol=2e-14
        @test Opath.Core.apply_rank1_exponential!(copy(V), zeros(3), alpha, zeros(ComplexF64, 2)) == V
        @test lrfep_test_rank1_allocations() == 0

        H = [-0.7 0.13; 0.13 0.2]
        Lp = [0.4 0.21; 0.21 -0.3]
        Ln = [0.1 -0.2; -0.2 0.7]
        ham = lrfep_test_ham(H, [0.8, -0.2], [Lp, Ln]; E_nn=0.13)
        factor = Opath.build_orbital_lrfep_factor(ham; representation=:mode)
        @test factor.R_piv == 2 && factor.R_eff == 4
        @test size(factor.B_pos) == size(factor.B_neg) == (4, 1)
        factor_auto = Opath.build_orbital_lrfep_factor(ham)
        @test factor_auto.R_piv == 3 && factor_auto.R_eff == 3
        @test factor.H1_eff ≈ H - 0.4 * Lp^2 + 0.1 * Ln^2 atol=1e-14
        error_eri = maximum(abs(lrfep_test_eri(factor, p, q, r, s) -
            Opath.Core.isdf_eri(ham, p, q, r, s)) for p in 1:2, q in 1:2, r in 1:2, s in 1:2)
        @test error_eri < 1e-14
        @info "Signed ISDF conversion" error_eri
    end

    @testset "Hessenberg coefficients and spin projection" begin
        rng = Xoshiro(716)
        max_minor_error, max_polynomial_error, max_spin_error = 0.0, 0.0, 0.0
        for M in (1, 2, 5, 8)
            U = randn(rng, ComplexF64, M, M) / sqrt(M)
            e = Opath.Core.lrfep_hessenberg_elem_sym(U)
            minors = zeros(ComplexF64, M + 1)
            minors[1] = 1
            for k in 1:M, mask in Opath.Core._enumerate_bitmasks(M, k)
                occupied = Opath.Core._occ_list(mask, M)
                minors[k + 1] += det(U[occupied, occupied])
            end
            error = maximum(abs, e - minors)
            @test error < 1e-11
            max_minor_error = max(max_minor_error, error)
            for z in (-1.0 + 0.1im, 0.31im, 0.72 + 0.2im)
                error = abs(evalpoly(z, e) - det(I + z * U))
                @test error < 1e-11
                max_polynomial_error = max(max_polynomial_error, error)
            end
            exchange = zeros(M^2, M^2)
            for a in 1:M, b in 1:M
                exchange[a + (b - 1) * M, b + (a - 1) * M] = 1
            end
            U2 = kron(U, U)
            singlet = tr((I + exchange) * U2) / 2
            triplet_mz = tr((I - exchange) * U2) / 2
            weights = Opath.Core.lrfep_hessenberg_spin_traces(U, 2)
            error = maximum(abs, (weights.Z_S0 - singlet, weights.Z_T_mz1 - triplet_mz,
                weights.Z_T - 3 * triplet_mz))
            @test error < 1e-10
            max_spin_error = max(max_spin_error, error)
            @test Opath.Core.lrfep_sector_trace(U, 1, 1) ≈ tr(U2) atol=1e-11
        end
        @test Opath.Core.lrfep_hessenberg_spin_traces(zeros(ComplexF64, 0, 0), 0).Z_S0 == 1
        @test_throws ArgumentError Opath.Core.lrfep_hessenberg_spin_traces(zeros(2, 2), 3)
        @info "Hessenberg verification" max_minor_error max_polynomial_error max_spin_error
    end

    @testset "H₂ FCI traces, time slices and probe variance" begin
        for R in (1.4, 2.8)
            name = R == 1.4 ? "h2_trace_eq" : "h2_trace_stretched"
            ham = orbital_fixture(name)
            factor = orbital_trace_factor(ham, name)
            converted = build_orbital_lrfep_factor(ham)
            @test factor.R_piv == converted.R_piv
            @test factor.H1_eff ≈ converted.H1_eff atol=1e-11
            @test maximum(abs(lrfep_test_eri(factor, p, q, r, s) -
                isdf_eri(ham, p, q, r, s)) for p in 1:2, q in 1:2, r in 1:2, s in 1:2) < 1e-11
            for beta in (1.0, 2.0)
                fci = Opath.solve_isdf_thermal_fci(ham, 1, 1, beta)
                z4 = lrfep_test_averaged_trace(factor, beta, 4)
                z24 = lrfep_test_averaged_trace(factor, beta, 24)
                coarse_bias, fine_bias = map(z -> abs(z - fci.Z) / fci.Z, (z4, z24))
                @test fine_bias < coarse_bias
                @test fine_bias < 0.005
                fine = Opath.run_orbital_lrfep(factor, 1, 1, beta; P=24, n_paths=6144)
                coarse = Opath.run_orbital_lrfep(factor, 1, 1, beta; P=4, n_paths=6144)
                probed = Opath.run_orbital_lrfep(factor, 1, 1, beta; P=24, n_paths=6144, mode=:slater_probe)
                @test abs(coarse.Z - fci.Z) < 4 * coarse.Z_se + abs(z4 - fci.Z)
                @test abs(fine.Z - fci.Z) < 4 * fine.Z_se + abs(z24 - fci.Z)
                @test abs(probed.Z - fine.Z) < 4 * hypot(probed.Z_se, fine.Z_se)
                @test fine.variance < probed.variance
                @info "H₂ canonical traces" R beta exact=fci.Z coarse=coarse.Z coarse_se=coarse.Z_se fine=fine.Z fine_se=fine.Z_se coarse_bias fine_bias variance_ratio=fine.variance/probed.variance
            end
            if R == 2.8
                beta = 8.0
                s_ground = Opath.Core.solve_fci_isdf(ham, 1, 1).energy
                t_ground = Opath.Core.solve_fci_isdf(ham, 2, 0).energy
                exact_gap = t_ground - s_ground
                @test exact_gap > 0
                z0 = Opath.solve_isdf_thermal_fci(ham, 1, 1, beta).Z
                z1 = Opath.solve_isdf_thermal_fci(ham, 2, 0, beta).Z
                thermal_gap = -log(z1 / (z0 - z1)) / beta
                estimate = Opath.estimate_lrfep_exchange_splitting(factor, 2, beta; P=24, n_paths=24576)
                @test abs(estimate.J_est - thermal_gap) < 4 * estimate.J_se + 0.002
                @test abs(estimate.J_est - exact_gap) < 0.02
                @test estimate.Z_T ≈ 3z1 rtol=1e-11
                @test isnan(estimate.corr)
                @info "Stretched H₂ splitting" exact_gap thermal_gap estimate.J_est estimate.J_se estimate.corr
            end
        end
    end

    @testset "Shell dressing and scalar centering" begin
        H = [-0.6 0.35; 0.35 0.21]
        factor = Opath.build_orbital_lrfep_factor(lrfep_test_ham(H; E_nn=0.4))
        Q, W = reshape([0.6, 0.8], 2, 1), reshape([-0.38], 1, 1)
        dressed = Opath.with_nonlocal_shell_dressing(factor, Q, W)
        @test_throws ArgumentError Opath.with_nonlocal_shell_dressing(factor, 2Q, W)
        h = H + Q * W * Q'
        I2 = Matrix{Float64}(I, 2, 2)
        H_fci = kron(h, I2) + kron(I2, h) + factor.E_nn * I
        beta = 1.6
        exact = tr(exp(-beta * H_fci))
        shell_trace = Opath.run_orbital_lrfep(dressed, 1, 1, beta; P=80, n_paths=2).Z
        shell_error = abs(shell_trace - exact)
        @test shell_error < 1e-3
        @info "Shell-dressed FCI trace" shell_trace exact shell_error
        for (electronic, nuclear, expected) in ((-500.0, 1000.0, log(4.0)),
                                               (-500.0, 0.0, 350000.0 + log(4.0)),
                                               (500.0, 0.0, -350000.0 + log(4.0)))
            shifted = Opath.build_orbital_lrfep_factor(lrfep_test_ham(electronic * I2; E_nn=nuclear))
            trace = Opath.run_orbital_lrfep(shifted, 1, 1, 350.0; P=2, n_paths=2)
            @test trace.logZ ≈ expected atol=5e-11 rtol=0
            @test trace.Z_se == 0.0
        end
        for mode in (:hessenberg, :slater_probe)
            vacuum = Opath.run_orbital_lrfep(factor, 0, 0, beta; P=2, n_paths=2, mode)
            @test vacuum.Z ≈ exp(-beta * factor.E_nn)
        end
        clipped = Opath.estimate_lrfep_exchange_splitting(factor, 2, beta;
            P=2, n_paths=4, m_floor=100.0, b_floor=2.0)
        @test clipped.J_est ≈ -log(2) / beta atol=1e-14
        @test clipped.J_se == 0
    end

    @testset "Fully occupied spin blocks" begin
        beta = 350.0
        H = [-5.0 0.0; 0.0 5.0]
        factor = Opath.build_orbital_lrfep_factor(lrfep_test_ham(H; E_nn=0.5))
        Q, W = reshape([0.0, 1.0], 2, 1), reshape([0.25], 1, 1)
        dressed = Opath.with_nonlocal_shell_dressing(factor, Q, W)
        for mode in (:hessenberg, :slater_probe)
            full = Opath.run_orbital_lrfep(dressed, 2, 2, beta; P=2, n_paths=2, mode)
            @test full.logZ ≈ -350.0 atol=5e-11 rtol=0
        end
        for (n_up, n_dn) in ((2, 1), (1, 2))
            mixed = Opath.run_orbital_lrfep(dressed, n_up, n_dn, beta; P=2, n_paths=2)
            @test mixed.logZ ≈ 1487.5 atol=5e-11 rtol=0
        end

        # A filled wedge sees the trace of each signed Gaussian generator,
        # even if its eigenspaces do not align with the one-body or shell terms.
        H = [-0.3 0.2; 0.2 0.1]
        Lp, Ln = [0.8 0.1; 0.1 0.4], [-0.1 0.25; 0.25 0.6]
        lambda_p, lambda_n = 0.5, -0.3
        E_nn, beta, P, seed = 0.2, 0.7, 3, 31
        ham = lrfep_test_ham(H, [lambda_p, lambda_n], [Lp, Ln]; E_nn)
        factor = Opath.with_nonlocal_shell_dressing(Opath.build_orbital_lrfep_factor(ham), Q, W)
        generator_trace = tr(H - (lambda_p * Lp^2 + lambda_n * Ln^2) / 2) + tr(W)
        exponent = ComplexF64(-beta * (E_nn + 2generator_trace))
        rng, noise = Xoshiro(seed), zeros(1)
        for _ in 1:P
            xi_p = only(randn!(rng, noise))
            xi_n = only(randn!(rng, noise))
            exponent += 2sqrt(beta / P) * (im * sqrt(lambda_p) * tr(Lp) * xi_p +
                sqrt(-lambda_n) * tr(Ln) * xi_n)
        end
        for mode in (:hessenberg, :slater_probe)
            full = Opath.run_orbital_lrfep(factor, 2, 2, beta; P, n_paths=1, seed, mode)
            @test full.Z ≈ real(exp(exponent)) atol=1e-12 rtol=0
        end
    end

    @testset "Dual block and two-horizon force" begin
        H = [-0.4 0.17; 0.17 0.32]
        dH = [0.27 -0.45; -0.45 -0.32]
        E_nn, dE_nn = 0.14, -0.24
        up, dn = reshape([0.6, 0.8], 2, 1), reshape([-0.8, 0.6], 2, 1)
        T, Delta, epsilon = 0.85, 0.41, 1e-5
        factor = Opath.build_orbital_lrfep_factor(lrfep_test_ham(H; E_nn))
        zero_pivots = zeros(size(factor.pivots))
        zero_pos = zeros(size(factor.B_pos))
        run = Opath.run_orbital_lrfep_dual_force(factor, dH, zero_pivots, zero_pos,
            dE_nn, up, dn, T, Delta; P1=7, P2=11, n_paths=4)
        function exact_overlap(time, h)
            propagator = exp(-time * (H + h * dH))
            return only(up' * propagator * up) * only(dn' * propagator * dn) *
                exp(-time * (E_nn + h * dE_nn))
        end
        times = (T, T + Delta)
        Z1, Z2 = map(t -> exact_overlap(t, 0.0), times)
        dZ1, dZ2 = map(t -> (exact_overlap(t, epsilon) - exact_overlap(t, -epsilon)) / (2epsilon), times)
        @test run.Z1 ≈ Z1 atol=1e-12
        @test run.Z2 ≈ Z2 atol=1e-12
        @test run.dZ1 ≈ dZ1 atol=1e-5
        @test run.dZ2 ≈ dZ2 atol=1e-5
        @test run.F_est ≈ (dZ2 / Z2 - dZ1 / Z1) / Delta atol=1e-5
        @test run.F_se < 1e-14
        @info "Deterministic force finite differences" error_dZ1=abs(run.dZ1-dZ1) error_dZ2=abs(run.dZ2-dZ2) error_force=abs(run.F_est-(dZ2/Z2-dZ1/Z1)/Delta)

        pivots = [0.9 0.21; -0.4 0.76]
        Bp, Bn = reshape([0.31, 0.19], 2, 1), reshape([-0.27, 0.08], 2, 1)
        dp = [-0.24 0.32; 0.43 0.17]
        dBp, dBn = reshape([0.35, -0.6], 2, 1), reshape([0.27, 0.24], 2, 1)
        model(h) = Opath.OrbitalLRFEPFactor(2, 2, 2, H, H + h * dH, E_nn + h * dE_nn,
            pivots + h * dp, Bp + h * dBp, Bn + h * dBn, nothing, nothing)
        controls = (; P1=7, P2=11, n_paths=256, seed=654)
        field_run = Opath.run_orbital_lrfep_dual_force(model(0.0), dH, dp, dBp, dE_nn,
            up, dn, T, Delta; dB_neg=dBn, controls...)
        primal(h) = Opath.run_orbital_lrfep_dual_force(model(h), zero(dH), zero(dp), zero(dBp), 0.0,
            up, dn, T, Delta; controls...)
        plus, minus = primal(epsilon), primal(-epsilon)
        error1 = abs(field_run.dZ1 - (plus.Z1 - minus.Z1) / (2epsilon))
        error2 = abs(field_run.dZ2 - (plus.Z2 - minus.Z2) / (2epsilon))
        @test error1 < 1e-5
        @test error2 < 1e-5
        @test field_run.F_se > 0
        @info "Signed-field force finite differences" error1 error2

        # Jacobi's inverse formula cannot be used at this rank-one overlap.
        A = ComplexF64[1 + im 0; 0 0]
        dA = ComplexF64[4 2; 1 3im]
        determinant, derivative, log_scale = Opath.Core._lrfep_scaled_det_derivative(A, dA)
        @test determinant == 0
        @test derivative * exp(log_scale) ≈ (1 + im) * 3im atol=1e-14
    end
end
