using LinearAlgebra
using Opath
using Random
using Test

const AnalyticCore = Opath.Core

function analytic_energy_ham(H, lambdas, modes; E_nn=0.0)
    return AnalyticCore.ISDFHamiltonian(size(H, 1), Matrix(H), lambdas, modes, E_nn,
        collect(eachindex(modes)), 0.0, length(modes))
end

function analytic_exterior_basis(M, n)
    return [findall(i -> !iszero(mask & (1 << (i - 1))), 1:M)
        for mask in 0:((1 << M) - 1) if count_ones(mask) == n]
end

function analytic_fock_one_body(A, basis)
    out = zeros(eltype(A), length(basis), length(basis))
    for (col, occupied) in enumerate(basis), (slot, from) in enumerate(occupied)
        for to in axes(A, 1)
            to != from && to in occupied && continue
            target = copy(occupied)
            target[slot] = to
            swaps = count(i -> target[i] > to, 1:slot-1) +
                count(i -> target[i] < to, slot+1:length(target))
            row = findfirst(==(sort!(target)), basis)
            out[row, col] += (-1)^swaps * A[to, from]
        end
    end
    return out
end

function analytic_fock_trace(ham, U, up, dn, shell)
    M = size(U, 1)
    bu, bd = analytic_exterior_basis(M, up), analytic_exterior_basis(M, dn)
    carrier = kron([det(U[i, j]) for i in bu, j in bu],
        [det(U[i, j]) for i in bd, j in bd])
    iu, id = I(length(bu)), I(length(bd))
    insert(A) = kron(analytic_fock_one_body(A, bu), id) +
        kron(iu, analytic_fock_one_body(A, bd))
    H = insert(ham.H1 + shell) + ham.E_nn * I
    for (lambda, A) in zip(ham.lambdas, ham.L_ops)
        H += (lambda / 2) * (insert(A)^2 - insert(A^2))
    end
    return tr(carrier), tr(H * carrier)
end

analytic_path_allocations(scr, centered, data, setup, rng) =
    @allocated AnalyticCore._lrfep_analytic_path!(scr, centered, data, setup, setup.grids, rng)

@testset "Analytic canonical LRFEP energy" begin
    @testset "Exterior Fock-space traces" begin
        h = [-0.6 0.16 0.01; 0.16 0.2 -0.17; 0.01 -0.17 0.9]
        A = [0.7 -0.1 0.04; -0.1 0.3 0.15; 0.04 0.15 0.45]
        B = [0.3 0.2 0.13; 0.2 -0.2 -0.14; 0.13 -0.14 0.1]
        ham = analytic_energy_ham(h, [0.7, -0.41], [A, B]; E_nn=0.17)
        factor = build_orbital_lrfep_factor(ham)
        Q = [1.0 0.0; 0.0 inv(sqrt(2)); 0.0 inv(sqrt(2))]
        W = [0.15 -0.06; -0.06 -0.29]
        dressed = with_nonlocal_shell_dressing(factor, Q, W)
        U = exp(-0.31 * h + 0.41im * A) * exp(-0.23 * B - 0.35im * h)
        @test norm(U - transpose(U)) > 1e-3
        @test norm(U - U') > 1e-3
        coeffs = AnalyticCore.lrfep_hessenberg_elem_sym(U)
        probe = zeros(ComplexF64, 3, 3)
        probe[1, 2] = 1
        probe_data = (; h=probe, modes=Matrix{ComplexF64}[], signs=Int[])
        probe_work = AnalyticCore._lrfep_make_wick_scratch(3, 0)
        basis_two = analytic_exterior_basis(3, 2)
        exterior = [det(U[i, j]) for i in basis_two, j in basis_two]
        _, inserted, off, _ = AnalyticCore._lrfep_wick_dense_fourier!(
            probe_work.up, probe_work, probe_data, U, 2, false, 0.0)
        expected = tr(analytic_fock_one_body(probe, basis_two) * exterior)
        transposed = tr(analytic_fock_one_body(transpose(probe), basis_two) * exterior)
        @test exp(off) * inserted ≈ expected atol=1e-14 rtol=0
        @test abs(expected - transposed) > 1e-3
        for (fac, shell) in ((factor, zeros(3, 3)), (dressed, Q * W * Q'))
            data = AnalyticCore._lrfep_wick_data(fac)
            work = AnalyticCore._lrfep_make_wick_scratch(3, length(data.modes))
            for (up, dn) in ((1, 1), (2, 1), (2, 0), (1, 0), (2, 2), (3, 1), (3, 3), (0, 0))
                z, numerator, off = AnalyticCore._lrfep_wick_sector!(work, data, U, up, dn, coeffs)
                full = det(U)^(Int(up == 3) + Int(dn == 3))
                ref_z, ref_num = analytic_fock_trace(ham, U, up, dn, shell)
                @test full * exp(off) * z ≈ ref_z atol=1e-12 rtol=1e-13
                @test numerator / z ≈ ref_num / ref_z atol=1e-12 rtol=0
            end
        end

        data = AnalyticCore._lrfep_wick_data(dressed)
        work = AnalyticCore._lrfep_make_wick_scratch(3, length(data.modes))
        # The first quadrature grid lands on a pole. The rotated grid
        # must retain the insertion trace instead of dropping the node.
        pole = -inv(cispi(0.5 / 4^2))
        U_pole = Matrix(Diagonal([pole, 0.4 + 0.2im, 0.9 - 0.1im]))
        z, numerator, off, _ = AnalyticCore._lrfep_wick_dense_fourier!(
            work.up, work, data, U_pole, 2, false, 0.0)
        ref_z, ref_num = analytic_fock_trace(ham, U_pole, 2, 0, Q * W * Q')
        @test exp(off) * z ≈ ref_z atol=1e-12 rtol=0
        @test exp(off) * (numerator + data.scalar * z) ≈ ref_num atol=1e-12 rtol=0

        U_zero = Matrix(Diagonal(ComplexF64[1, im, -1 - im]))
        z, numerator, off = AnalyticCore._lrfep_wick_sector!(work, data, U_zero, 1, 0)
        @test iszero(z)
        @test exp(off) * numerator ≈ last(analytic_fock_trace(ham, U_zero, 1, 0, Q * W * Q')) atol=1e-14
        @test abs(real(numerator)) > 0.1

        centered = AnalyticCore._lrfep_apply_centering_compact(dressed, 1, 0, 0.8, :none)
        setup = AnalyticCore._lrfep_analytic_setup(centered, 1, 0, 0.8, 4, false)
        scr = AnalyticCore._lrfep_make_analytic_scratch(centered, data, setup)
        grid = only(setup.grids)
        noise = 0.3 + 0.7im
        lc, w_rel, n_rel =
            AnalyticCore._lrfep_analytic_endpoint!(scr, data, setup, U_zero, grid, 0.0, noise)
        @test iszero(w_rel) && !iszero(n_rel)
        @test n_rel * exp(lc + setup.constant_log) ≈
            real(numerator * cis(2 * grid.hr * imag(noise))) *
            exp(setup.constant_log + 2 * grid.hr * real(noise)) atol=1e-14
        samples = AnalyticCore._lrfep_analytic_samples(
            [(lc, w_rel, n_rel), (-setup.constant_log, 1.0, 0.0)], setup.constant_log)
        @test samples.den == [0.0, 1.0]
        @test samples.num == [sign(n_rel), 0.0]

        udv = AnalyticCore._lrfep_udv_init(3)
        udv.log_d .= [8000.0, 5.0, -9000.0]
        frame = Matrix(qr([1.0 -0.4 0.07; 0.3 0.6 -0.6; -0.5 0.1 0.9]).Q)
        for n in 1:2
            z, numerator, off = AnalyticCore._lrfep_wick_sector!(work, data, udv, n, 0, nothing, frame)
            projector = frame[:, 1:n] * frame[:, 1:n]'
            ref_z, ref_num = analytic_fock_trace(ham, projector, n, 0, Q * W * Q')
            @test log(abs(z)) + off ≈ sum(udv.log_d[1:n]) atol=1e-11 rtol=0
            @test numerator / z ≈ ref_num / ref_z atol=1e-13 rtol=0
        end
    end

    @testset "Exact beta weights and zero allocations" begin
        h = [-0.4 0.18 0.0; 0.18 0.2 0.05; 0.0 0.05 0.7]
        A = [0.5 -0.1 0.02; -0.1 0.3 0.15; 0.02 0.15 0.35]
        factor = build_orbital_lrfep_factor(analytic_energy_ham(h, [0.5, -0.02], [A, A + 0.1I]))
        data = AnalyticCore._lrfep_wick_data(factor)
        beta, P, seed, n_paths = 0.9, 6, 117, 16
        for (up, dn) in ((2, 1), (3, 1)), mode in (:paired, :coarse_only, :fine_only)
            centered = AnalyticCore._lrfep_apply_centering_compact(factor, up, dn, beta, :hartree)
            analytic = AnalyticCore._LRFEPAnalyticAccum(P)
            same_beta = AnalyticCore._LRFEPPairedAccum(P, 0.0)
            r1, r2 = Xoshiro(seed), Xoshiro(seed)
            if mode === :paired
                AnalyticCore._lrfep_paired_analytic_batch!(analytic, centered, data, up, dn, beta, n_paths, r1)
                AnalyticCore._lrfep_paired_brownian_batch!(same_beta, centered, up, dn, beta, n_paths, r2)
            else
                AnalyticCore._lrfep_single_analytic_batch!(analytic, centered, data, up, dn, beta, n_paths, r1, mode)
                AnalyticCore._lrfep_single_brownian_batch!(same_beta, centered, up, dn, beta, n_paths, r2, mode)
            end
            for (paths, signs, logs) in ((analytic.coarse, same_beta.signs_c_lo, same_beta.logs_c_lo),
                    (analytic.fine, same_beta.signs_f_lo, same_beta.logs_f_lo))
                @test map(x -> sign(x[2]), paths) == signs
                @test map(x -> iszero(x[2]) ? -Inf : analytic.constant_log + x[1] + log(abs(x[2])), paths) ≈
                    logs atol=2e-12 rtol=0
            end
            @test rand(r1, UInt64) == rand(r2, UInt64)
        end
        centered = AnalyticCore._lrfep_apply_centering_compact(factor, 2, 1, beta, :hartree)
        for paired in (false, true)
            setup = AnalyticCore._lrfep_analytic_setup(centered, 2, 1, beta, P, paired)
            scr = AnalyticCore._lrfep_make_analytic_scratch(centered, data, setup)
            rng = Xoshiro(seed)
            AnalyticCore._lrfep_analytic_path!(scr, centered, data, setup, setup.grids, rng)
            analytic_path_allocations(scr, centered, data, setup, rng)
            bytes = analytic_path_allocations(scr, centered, data, setup, rng)
            @test bytes == 0
            @info "Analytic path allocations" julia_threads=Threads.nthreads() paired allocated_bytes=bytes
        end
    end

    @testset "Centered estimates against thermal FCI" begin
        h2 = orbital_fixture("h2_trace_eq")
        lih = orbital_fixture("lih_thermal")
        h4 = [-1.3 0.19 0.05 -0.08; 0.19 -0.3 0.16 0.21; 0.05 0.16 0.7 -0.12; -0.08 0.21 -0.12 1.12]
        A = Matrix(Diagonal([0.8, 0.41, 0.2, 0.38]))
        B = [0.38 0.2 0.05 0.08; 0.2 -0.24 0.1 0.02; 0.05 0.1 0.52 -0.3; 0.08 0.02 -0.3 -0.75]
        asym = analytic_energy_ham(h4, [0.42, -0.05], [A, B]; E_nn=0.2)
        projectors = [[1.0 0.0; 0.0 0.0], [0.0 0.0; 0.0 1.0]]
        hubbard(U) = analytic_energy_ham([0.0 -0.6; -0.6 0.0], [U, U], projectors)
        cases = (("H2", h2, 1, 1, 0.8), ("H2+", h2, 1, 0, 0.8), ("LiH", lih, 2, 2, 0.5),
            ("asymmetric four-orbital", asym, 2, 1, 0.9),
            ("Hubbard U=1", hubbard(1.0), 1, 1, 0.8), ("Hubbard U=2", hubbard(2.0), 1, 1, 0.8))
        options = (; tol=1e-5, P_init=12, P_max=24, min_paths=2048, max_paths=2048, max_time_sec=60, seed=78)
        for (label, ham, up, dn, beta) in cases
            reference = solve_isdf_thermal_fci(ham, up, dn, beta)
            factor = build_orbital_lrfep_factor(ham)
            none = lrfep_solve_adaptive(factor, up, dn, beta; options..., centering=:none)
            hartree = lrfep_solve_adaptive(factor, up, dn, beta; options..., centering=:hartree)
            for sample in (none, hartree)
                @test sample.details.fd_step == sample.details.fd_err_est == 0.0
                @test abs(sample.energy - reference.energy) <= 6 * sample.energy_se + sample.trotter_err_est + 0.002
                @test abs(sample.free_energy - reference.free_energy) <= 6 * sample.free_energy_se + 0.005
            end
            @test abs(none.energy - hartree.energy) <= 6 * hypot(none.energy_se, hartree.energy_se) +
                none.trotter_err_est + hartree.trotter_err_est + 0.002
            @info "Analytic thermal FCI comparison" label err_none=none.energy-reference.energy err_hartree=hartree.energy-reference.energy se_none=none.energy_se se_hartree=hartree.energy_se
        end

        ham = hubbard(2.0)
        cfg(estimator) = LRFEPAdaptiveConfig(; options..., centering=:uniform, energy_estimator=estimator)
        lrfep_solve_adaptive(ham, 1, 1, 0.8; config=cfg(:analytic))
        lrfep_solve_adaptive(ham, 1, 1, 0.8; config=cfg(:fd))
        analytic = lrfep_solve_adaptive(ham, 1, 1, 0.8; config=cfg(:analytic))
        fd = lrfep_solve_adaptive(ham, 1, 1, 0.8; config=cfg(:fd))
        exact = solve_isdf_thermal_fci(ham, 1, 1, 0.8).energy
        @test analytic.total_paths_drawn == fd.total_paths_drawn == options.max_paths
        @test analytic.details.fd_step == 0.0 < fd.details.fd_step
        @test abs(analytic.energy - exact) <= 6 * analytic.energy_se + analytic.trotter_err_est + 0.002
        @test abs(fd.energy - exact) <= 6 * fd.energy_se + fd.trotter_err_est + 0.002
        @test_throws ArgumentError LRFEPAdaptiveConfig(energy_estimator=:unknown)
        @info "Hubbard U=2 analytic vs finite difference" julia_threads=Threads.nthreads() analytic_sec=analytic.elapsed_sec fd_sec=fd.elapsed_sec speedup=fd.elapsed_sec/analytic.elapsed_sec analytic_se=analytic.energy_se fd_se=fd.energy_se variance_ratio=(fd.energy_se/analytic.energy_se)^2

        # Audit Fix #1: extreme beta log precision without common-offset rounding
        ext_ham = analytic_energy_ham(ones(1, 1), [1.0], [ones(1, 1)])
        ext_sol = lrfep_solve_adaptive(ext_ham, 1, 1, 2.0^60;
            tol=5e-3, centering=:uniform, P_init=2, P_min=2, P_max=4,
            min_paths=33, max_paths=33, seed=7)
        @test ext_sol.converged
        @test ext_sol.energy ≈ 3.0 atol=1e-12
        @test ext_sol.free_energy ≈ 3.0 atol=1e-12

        # Audit Fix #2: trailing path coverage in _lrfep_block_jackknife at L=257
        acc_jk = AnalyticCore._LRFEPAnalyticAccum(2, 0.0,
            vcat(fill((0.0, 1.0, 0.0), 256), [(0.0, 1.0, 1.0)]),
            vcat(fill((0.0, 1.0, 0.0), 256), [(0.0, 1.0, 1.0)]))
        ev_jk = AnalyticCore._lrfep_evaluate_paired_accum(acc_jk, 1.0, true)
        @test ev_jk.energy ≈ 1.0 / 257 atol=1e-12
        @test ev_jk.energy_se > 1e-4

        # Audit Fix #3: shell frame trace consistency in filled spin sector
        shell_ham = analytic_energy_ham([-2.0^40;;], Float64[], Matrix{Float64}[])
        shell_fac = with_nonlocal_shell_dressing(build_orbital_lrfep_factor(shell_ham),
            [1.0 + 2.0^-40;;], [2.0^40;;])
        shell_sol = lrfep_solve_adaptive(shell_fac, 1, 0, 1.0; tol=1e-3, centering=:none, seed=5)
        @test shell_sol.energy ≈ 2.0 atol=1e-6
        @test shell_sol.free_energy ≈ 2.0 atol=1e-6
    end
end
