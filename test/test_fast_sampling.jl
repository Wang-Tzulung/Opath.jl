using Opath
using Opath.Core
using LinearAlgebra
using Random
using Statistics
using Test

@testset "Fast path-integral approximations: Phaseless, Gaussian-CV, SPA, Small-P" begin
    function _fs_synthetic_trial(M, k, n_up, n_dn)
        rng = Xoshiro(2026)
        levels = range(-1.5, 1.5; length=M)
        H0 = Matrix(Diagonal(levels))
        modes = [Matrix(Symmetric(0.008 .* randn(rng, M, M))) for _ in 1:k]
        signs = [isodd(g) ? 1.0 : -1.0 for g in 1:k]
        ham = ISDFHamiltonian(M, H0, signs, modes, 0.0, Int[], 0.0, k)
        orbitals = Matrix{Float64}(I, M, M)
        energy = sum(view(levels, 1:n_up)) + sum(view(levels, 1:n_dn))
        return ham, (; C_up=orbitals, C_dn=orbitals, energy)
    end

    function _fs_signed_factor(M, R, k_pos, k_neg; shell=false)
        rng = Xoshiro(2027)
        H0 = Matrix(Diagonal(collect(range(-1.5, 1.5; length=M))))
        P = randn(rng, M, R) ./ sqrt(M)
        B_pos = (0.06 / sqrt(R)) .* randn(rng, R, k_pos)
        B_neg = (0.06 / sqrt(R)) .* randn(rng, R, k_neg)
        shell_Q = shell ? randn(rng, M, 2) ./ sqrt(M) : nothing
        shell_M = shell ? [0.05 -0.01; -0.01 -0.03] : nothing
        return OrbitalLRFEPFactor(M, R, R, H0, copy(H0), 0.2, P, B_pos, B_neg, shell_Q, shell_M)
    end

    function _fs_compare_thc_step(factor, trial, n_up, n_dn, same_spin)
        fs = Opath.Core
        rng = Xoshiro(104)
        H0, E_nn, modes, signs = fs._fs_extract_modes(factor)
        C_up, C_dn = trial.C_up[:, 1:n_up], trial.C_dn[:, 1:n_dn]
        half_up = ComplexF64.(transpose(C_up) * H0)
        half_dn = same_spin ? nothing : ComplexF64.(transpose(C_dn) * H0)
        n_walkers = 2
        dense = fs._fs_ph_workspace(Val(:dense), (modes, signs), H0, E_nn,
            C_up, C_dn, same_spin, n_walkers, 1)
        thc = fs._fs_ph_workspace(Val(:thc), factor, H0, E_nn,
            C_up, C_dn, same_spin, n_walkers, 1)

        h1_error = maximum(abs, dense.H1_mf - thc.H1_mf)
        shift_error = maximum(abs, dense.v_bar - thc.v_bar)
        constant_error = abs(dense.e0_mf - thc.e0_mf)
        @test h1_error < 1e-12
        @test shift_error < 1e-12
        @test constant_error < 1e-12

        phi_up = [C_up + 0.02 * randn(rng, ComplexF64, size(C_up)) for _ in 1:n_walkers]
        phi_dn = same_spin ? fill(nothing, n_walkers) :
            [C_dn + 0.02 * randn(rng, ComplexF64, size(C_dn)) for _ in 1:n_walkers]
        function project!(scr, up, dn)
            fs._fs_ph_theta_and_det!(scr.up.overlap, scr.up.inverse, C_up, up, scr.up.theta, n_up)
            same_spin || fs._fs_ph_theta_and_det!(scr.dn.overlap, scr.dn.inverse, C_dn, dn, scr.dn.theta, n_dn)
            return nothing
        end

        for (backend, workspace) in ((Val(:dense), dense), (Val(:thc), thc))
            scr = only(workspace.scratches)
            for col in 1:n_walkers
                project!(scr, phi_up[col], phi_dn[col])
                fs._fs_ph_pack_force!(backend, workspace, scr, phi_up[col], phi_dn[col],
                    col, n_walkers + col, true)
            end
        end
        cols = 1:(2 * n_walkers)
        vmix_dense = zeros(length(signs), length(cols))
        vmix_thc = similar(vmix_dense)
        fs._fs_ph_force_batch!(Val(:dense), dense, vmix_dense, cols)
        fs._fs_ph_force_batch!(Val(:thc), thc, vmix_thc, cols)
        force_error = maximum(abs, vmix_thc - vmix_dense)
        @test force_error < 1e-11

        # Drive both kernels with the same coefficients, then compare with exact exp.
        ax = 0.004 .* randn(rng, size(vmix_dense))
        mul!(dense.assembled_batch, dense.field_matrix, ax)
        mul!(thc.assembled_batch, thc.field_matrix, ax)
        half = Matrix(exp(Symmetric(-0.002 .* dense.H1_mf)))
        propagator_error = 0.0
        dense_propagator_error = 0.0
        local_energy_error = 0.0
        for col in 1:n_walkers
            imag_col = n_walkers + col
            V = reshape(complex.(dense.assembled_batch[:, col], dense.assembled_batch[:, imag_col]), size(H0))
            propagator = half * exp(V) * half
            walkers = map(copy, (phi_up[col], phi_up[col]))
            down_walkers = same_spin ? (nothing, nothing) : map(copy, (phi_dn[col], phi_dn[col]))
            energies = ComplexF64[]
            for (idx, (backend, workspace)) in enumerate(((Val(:dense), dense), (Val(:thc), thc)))
                scr = only(workspace.scratches)
                up, dn = walkers[idx], down_walkers[idx]
                @test fs._fs_ph_propagate!(backend, workspace, scr, half, up, dn, col, imag_col)
                error = maximum(abs, up - propagator * phi_up[col]; init=0.0)
                if !same_spin
                    error = max(error, maximum(abs, dn - propagator * phi_dn[col]; init=0.0))
                end
                if idx == 1
                    dense_propagator_error = max(dense_propagator_error, error)
                else
                    propagator_error = max(propagator_error, error)
                end
                # Measure both kernels on the same walker to isolate the energy contraction.
                project!(scr, walkers[1], down_walkers[1])
                push!(energies, fs._fs_ph_measure(backend, workspace, scr, E_nn, half_up, half_dn,
                    walkers[1], down_walkers[1]))
            end
            local_energy_error = max(local_energy_error, abs(energies[1] - energies[2]))
        end
        @test dense_propagator_error < 1e-12
        @test propagator_error < 1e-12
        @test local_energy_error < 1e-11
        return (; h1_error, shift_error, constant_error, force_error, propagator_error, dense_propagator_error,
            local_energy_error)
    end

    @testset "Common random field differences" begin
        fs = Opath.Core
        eq = orbital_fixture("h2_eq_sz")
        stretched = orbital_fixture("h2_22_sz")
        opts = (; n_walkers=32, n_blocks=24, n_equil=100, steps_per_block=40)
        pair = fs.lrfep_crn_phaseless_diff(eq, stretched, 1, 1; opts...)
        a = lrfep_phaseless_afqmc(eq, 1, 1; seed=52, opts...)
        b = lrfep_phaseless_afqmc(stretched, 1, 1; seed=67, opts...)
        @test pair.delta_energy ≈ mean(pair.blocks2 - pair.blocks1)
        @test pair.delta_se < hypot(pair.se1, pair.se2)
        @test abs(pair.delta_energy - (b.energy - a.energy)) <
            5 * hypot(pair.delta_se, a.energy_se, b.energy_se)
        @info "H2 paired energy difference" pair.delta_energy pair.delta_se pair.variance_reduction_est pair.paired_correlation
        factor = fs.build_shared_pair_lrfep_factor(eq)
        padded = OrbitalLRFEPFactor(factor.M, factor.R_piv, factor.R_eff, factor.H1_raw,
            factor.H1_eff, factor.E_nn, factor.pivots, hcat(factor.B_pos, zeros(factor.R_eff)),
            factor.B_neg, factor.shell_Q, factor.shell_M)
        identical = fs.lrfep_crn_phaseless_diff(factor, padded, 1, 1; backend=:thc,
            n_walkers=8, n_equil=5, n_blocks=3, steps_per_block=10)
        @test maximum(abs, identical.blocks1 - identical.blocks2) < 1e-12
    end

    @testset "Phaseless LRFEP local energy identity & exact/FCI benchmarks" begin
        # 1. Non-interacting Hamiltonian (R = 0): exact HF energy
        H0 = [-1.2 0.15 0.0; 0.15 -0.4 0.05; 0.0 0.05 0.5]
        ham0 = ISDFHamiltonian(3, H0, Float64[], Matrix{Float64}[], 0.35, Int[], 0.0, 0)
        hf0 = lrfep_saddle_hf(ham0, 1, 1)
        ph0 = lrfep_phaseless_afqmc(ham0, 1, 1; dt=0.01, n_walkers=16, n_equil=20, n_blocks=4, steps_per_block=10)
        @test isapprox(ph0.energy, hf0.energy; atol=1e-10)
        @test ph0.energy_se == 0.0
        @test ph0.avg_cos == 1.0

        # 2. Local energy at trial determinant matches exact HF energy to 1e-12
        ham_h2 = orbital_fixture("h2_eq_dz")
        hf_h2 = lrfep_saddle_hf(ham_h2, 1, 1)
        H0_h2, E_nn_h2, modes_h2, signs_h2 = Opath.Core._fs_extract_modes(ham_h2)
        C_T = hf_h2.C_up[:, 1:1]
        k = length(modes_h2)
        L_stack = Matrix{Float64}(undef, k, ham_h2.M)
        for g in 1:k
            copyto!(view(L_stack, g, :), vec(transpose(C_T) * modes_h2[g]))
        end
        h0_half = ComplexF64.(transpose(C_T) * H0_h2)
        Theta = ComplexF64.(C_T)
        F_buf = Matrix{ComplexF64}(undef, k, 1)
        eloc_hf = real(Opath.Core._fs_ph_local_energy(
            E_nn_h2, h0_half, h0_half, L_stack, L_stack, signs_h2, Theta, Theta, F_buf, F_buf, 1, 1, true))
        @test isapprox(eloc_hf, hf_h2.energy; atol=1e-11)

        # 3. H2 :dz phaseless accuracy vs FCI
        fci_h2 = solve_fci_isdf(ham_h2, 1, 1).energy
        ph_h2 = lrfep_phaseless_afqmc(ham_h2, 1, 1; dt=0.01, n_walkers=64, n_equil=120, n_blocks=12, steps_per_block=30, seed=7)
        @test abs(ph_h2.energy - fci_h2) < 4e-3
        @test ph_h2.avg_cos > 0.95

        # 4. LiH :sz phaseless determinism & accuracy vs FCI
        ham_lih = orbital_fixture("lih_eq_sz")
        fci_lih = solve_fci_isdf(ham_lih, 2, 2).energy
        ph_lih_a = lrfep_phaseless_afqmc(ham_lih, 2, 2; dt=0.01, n_walkers=64, n_equil=120, n_blocks=12, steps_per_block=30, seed=11)
        ph_lih_b = lrfep_phaseless_afqmc(ham_lih, 2, 2; dt=0.01, n_walkers=64, n_equil=120, n_blocks=12, steps_per_block=30, seed=11)
        @test ph_lih_a.energy == ph_lih_b.energy
        @test abs(ph_lih_a.energy - fci_lih) < 5e-3

        # 5. Stretched H2(4.8) with broken-symmetry UHF trial recovers FCI within 5 mHa
        ham_str = orbital_fixture("h2_48_sz")
        fci_str = solve_fci_isdf(ham_str, 1, 1).energy
        ph_str = lrfep_phaseless_afqmc(ham_str, 1, 1; unrestricted=true, mix_angle=0.4,
            dt=0.01, n_walkers=64, n_equil=120, n_blocks=12, steps_per_block=30, seed=13)
        @test abs(ph_str.energy - fci_str) < 5e-3
    end

    @testset "Batched walker spin and threading parity" begin
        M, k, n_occ = 8, 11, 2
        ham, trial = _fs_synthetic_trial(M, k, n_occ, n_occ)
        H0, E_nn, modes, signs = Opath.Core._fs_extract_modes(ham)
        C_T = trial.C_up[:, 1:n_occ]
        h0_half = ComplexF64.(transpose(C_T) * H0)
        L_stack = reduce(vcat, [transpose(C_T) * L for L in modes])
        Theta = ComplexF64.(C_T) .+ (0.01 + 0.02im)
        F_buf = Matrix{ComplexF64}(undef, k * n_occ, n_occ)
        eloc_closed = Opath.Core._fs_ph_local_energy(
            E_nn, h0_half, nothing, L_stack, nothing, signs, Theta, nothing, F_buf, nothing, n_occ, n_occ, true)
        eloc_general = Opath.Core._fs_ph_local_energy(
            E_nn, h0_half, h0_half, L_stack, L_stack, signs,
            Theta, Theta, F_buf, similar(F_buf), n_occ, n_occ, false)
        @test abs(eloc_closed - eloc_general) < 1e-12

        opts = (; dt=0.01, n_walkers=23, n_equil=10, n_blocks=3, steps_per_block=12,
            measure_every=2, ortho_every=3, reconf_every=4, seed=73)
        closed = lrfep_phaseless_afqmc(ham, n_occ, n_occ; trial_hf=trial, opts...)
        general = lrfep_phaseless_afqmc(ham, n_occ, n_occ; trial_hf=trial,
            unrestricted=true, mix_angle=0.0, opts...)
        serial = lrfep_phaseless_afqmc(ham, n_occ, n_occ; trial_hf=trial, threaded=false, opts...)
        for field in (:energy, :energy_se, :avg_cos, :trial_energy)
            @test abs(getproperty(closed, field) - getproperty(general, field)) < 1e-11
            @test getproperty(closed, field) == getproperty(serial, field)
        end
        for field in (:n_clipped, :n_killed, :dt, :n_walkers, :n_blocks)
            @test getproperty(closed, field) == getproperty(general, field) == getproperty(serial, field)
        end

        # Reverse the two spin populations, including a case with an empty spin.
        for (n_up, n_dn) in ((2, 1), (1, 0))
            _, open_trial = _fs_synthetic_trial(M, k, n_up, n_dn)
            open = lrfep_phaseless_afqmc(ham, n_up, n_dn; trial_hf=open_trial, opts...)
            flipped = lrfep_phaseless_afqmc(ham, n_dn, n_up; trial_hf=open_trial, opts...)
            @test isfinite(open.energy) && isfinite(open.energy_se)
            @test open.avg_cos > 0.95
            @test abs(open.energy - flipped.energy) < 1e-11
            @test abs(open.energy_se - flipped.energy_se) < 1e-11
            @test abs(open.avg_cos - flipped.avg_cos) < 1e-11
        end

        # Invalid overlaps leave their batch slots unused and trigger population reset.
        zero_orbitals = zeros(M, 1)
        singular_trial = (; C_up=zero_orbitals, C_dn=zero_orbitals, energy=trial.energy)
        dead = lrfep_phaseless_afqmc(ham, 1, 1; trial_hf=singular_trial, n_walkers=8,
            n_equil=0, n_blocks=2, steps_per_block=3, measure_every=1, reconf_every=2, seed=73)
        @test dead.n_killed == 24
        @test dead.energy == singular_trial.energy
    end

    @testset "Zero-expansion signed THC phaseless" begin
        fs = Opath.Core
        h2o_factor = build_shared_pair_lrfep_factor(orbital_fixture("h2o_thc"))
        h2o_trial = lrfep_saddle_hf(h2o_factor, 5, 5)
        signed = _fs_signed_factor(8, 67, 5, 3; shell=true)
        @test !isempty(signed.B_pos) && !isempty(signed.B_neg)
        signed_closed = lrfep_saddle_hf(signed, 3, 3)
        signed_open = lrfep_saddle_hf(signed, 3, 2)
        # Use different occupied subspaces so equal populations still exercise separate projections.
        signed_general = (; signed_closed.C_up, C_dn=signed_closed.C_dn[:, [1, 2, 4, 3, 5, 6, 7, 8]],
            signed_closed.energy)
        cases = (("H2O closed shell", h2o_factor, h2o_trial, 5, 5, true),
            ("signed closed shell", signed, signed_closed, 3, 3, true),
            ("signed unrestricted", signed, signed_general, 3, 3, false),
            ("signed open shell", signed, signed_open, 3, 2, false),
            ("signed empty up spin", signed, signed_open, 0, 2, false))
        for (label, factor, trial, n_up, n_dn, same_spin) in cases
            @testset "$label" begin
                errors = _fs_compare_thc_step(factor, trial, n_up, n_dn, same_spin)
                @info "THC step parity" case=label errors
            end
        end

        # A large oscillatory field forces Taylor substeps and still has a finite exact action.
        P = Matrix{ComplexF64}(I, 3, 3)
        diagonal = ComplexF64[6im, -4im, -2 + 3im]
        half = Matrix{Float64}(I, 3, 3)
        phi = ComplexF64[1 0; 0.1im 1; 0.2 -0.3im]
        expected = exp(Diagonal(diagonal)) * phi
        degree, substeps = fs._fs_thc_taylor_orders(maximum(abs, diagonal))
        @test substeps > 1
        scr = fs._fs_thc_spin_scratch(3, 2, 3, 3)
        fs._fs_thc_apply_propagator!(phi, half, P, diagonal / substeps, scr, degree, substeps)
        stiff_error = maximum(abs, phi - expected)
        @test stiff_error < 1e-12
        @info "THC scaled Taylor parity" degree substeps stiff_error

        opts = (; dt=0.004, n_walkers=16, n_equil=8, n_blocks=4, steps_per_block=8,
            measure_every=2, ortho_every=2, reconf_every=4, seed=74)
        for (label, factor, trial, n_up, n_dn, same_spin) in cases
            dense = lrfep_phaseless_afqmc(factor, n_up, n_dn; backend=:dense, trial_hf=trial,
                unrestricted=!same_spin, opts...)
            thc = lrfep_phaseless_afqmc(factor, n_up, n_dn; backend=:thc, trial_hf=trial,
                unrestricted=!same_spin, opts...)
            difference = abs(thc.energy - dense.energy)
            combined_se = hypot(thc.energy_se, dense.energy_se)
            @test difference <= max(1e-11, 0.25 * combined_se)
            @test abs(thc.avg_cos - dense.avg_cos) < 1e-8
            @test thc.n_killed == dense.n_killed && thc.n_clipped == dense.n_clipped
            @test propertynames(thc) == propertynames(dense)
            @info "THC seeded trajectory parity" case=label difference combined_se
        end
        serial = lrfep_phaseless_afqmc(signed, 3, 3; backend=:thc, trial_hf=signed_closed, threaded=false, opts...)
        parallel = lrfep_phaseless_afqmc(signed, 3, 3; backend=:thc, trial_hf=signed_closed, opts...)
        for field in (:energy, :energy_se, :avg_cos, :n_killed, :n_clipped)
            @test getproperty(serial, field) == getproperty(parallel, field)
        end
        zero_orbitals = zeros(signed.M, 1)
        singular_trial = (; C_up=zero_orbitals, C_dn=zero_orbitals, signed_closed.energy)
        dead = lrfep_phaseless_afqmc(signed, 1, 1; backend=:thc, trial_hf=singular_trial, opts..., reconf_every=1)
        @test dead.n_killed == opts.n_walkers * (opts.n_equil + opts.n_blocks * opts.steps_per_block)
        @test dead.energy == singular_trial.energy

        ham, _ = _fs_synthetic_trial(8, 6, 3, 3)
        @test_throws ArgumentError(":thc backend requires an OrbitalLRFEPFactor") lrfep_phaseless_afqmc(ham, 3, 3;
            backend=:thc)
        @test_throws ArgumentError lrfep_phaseless_afqmc(signed, 3, 3; backend=:unexpected)
        @test fs._fs_phaseless_backend(signed, :auto) == :dense

        for rank in (0, signed.R_eff)
            free = OrbitalLRFEPFactor(signed.M, rank, rank, signed.H1_raw, signed.H1_raw, signed.E_nn,
                signed.pivots[:, 1:rank], zeros(rank, 0), zeros(rank, 0), signed.shell_Q, signed.shell_M)
            expected = free.E_nn + sum(eigvals(Symmetric(fs._sp_bare_one_body(free)))[1:3])
            result = lrfep_phaseless_afqmc(free, 3, 0; backend=:thc)
            @test abs(result.energy - expected) < 1e-12
            @test result.energy_se == 0.0 && result.avg_cos == 1.0
        end
    end

    @testset "THC auto selection and workspace at M=48, R=192" begin
        fs = Opath.Core
        M, R, n_occ, n_walkers = 48, 192, 10, 8
        factor = _fs_signed_factor(M, R, 96, 24)
        trial = lrfep_saddle_hf(factor, n_occ, n_occ)
        C = trial.C_up[:, 1:n_occ]
        H0, E_nn, modes, signs = fs._fs_extract_modes(factor)
        n_chunks = min(Threads.nthreads(), n_walkers)
        dense_ws = fs._fs_ph_workspace(Val(:dense), (modes, signs), H0, E_nn, C, C, true, n_walkers, n_chunks)
        thc_ws = fs._fs_ph_workspace(Val(:thc), factor, H0, E_nn, C, C, true, n_walkers, n_chunks)
        dense_bytes, thc_bytes = Base.summarysize(dense_ws), Base.summarysize(thc_ws)
        expanded_mode_bytes = Base.summarysize(modes)
        @test thc_bytes < dense_bytes
        @test fs._fs_phaseless_backend(factor, :auto) == :thc
        @test size(thc_ws.assembled_batch) == (R, 2 * n_walkers)

        opts = (; trial_hf=trial, n_walkers, n_equil=2, n_blocks=2, steps_per_block=5,
            measure_every=2, ortho_every=2, reconf_every=4, seed=83)
        run(backend) = lrfep_phaseless_afqmc(factor, n_occ, n_occ; backend, opts...)
        forced, automatic, dense = run(:thc), run(:auto), run(:dense)
        @test automatic.energy == forced.energy && automatic.energy_se == forced.energy_se
        @test abs(forced.energy - dense.energy) < max(1e-11, 0.25 * hypot(forced.energy_se, dense.energy_se))
        thc_sec = median(run(:thc).elapsed_sec for _ in 1:3)
        dense_sec = median(run(:dense).elapsed_sec for _ in 1:3)
        @info "THC workspace and timing" dense_bytes thc_bytes expanded_mode_bytes dense_sec thc_sec
    end

    @testset "Synthetic phaseless timing" begin
        M, k, n_occ = 48, 200, 10
        ham, trial = _fs_synthetic_trial(M, k, n_occ, n_occ)
        opts = (; trial_hf=trial, n_walkers=64, n_equil=5, n_blocks=2,
            steps_per_block=10, measure_every=5, ortho_every=5, reconf_every=10, seed=42)
        lrfep_phaseless_afqmc(ham, n_occ, n_occ; opts...)
        results = [lrfep_phaseless_afqmc(ham, n_occ, n_occ; opts...) for _ in 1:3]
        times = [r.elapsed_sec for r in results]
        @test all(r -> isfinite(r.energy) && isfinite(r.energy_se), results)
        @test all(t -> isfinite(t) && t > 0.0, times)
        @test all(r -> r.energy == first(results).energy, results)
        @info "Phaseless AFQMC timing (M=48, k=200, 10+10 electrons)" times=Tuple(times) median_sec=median(times) energy=first(results).energy
    end

    @testset "Antithetic + Gaussian/RPA Control-Variate LRFEP" begin
        ham_h2 = orbital_fixture("h2_eq_dz")
        th_h2 = solve_isdf_thermal_fci(ham_h2, 1, 1, 5.0)
        hf_h2 = Opath.Core.lrfep_saddle_hf(ham_h2, 1, 1; beta=5.0)
        res = lrfep_gaussian_cv_sample(ham_h2, 1, 1, 5.0; P=8, n_pairs=1024, seed=42, hf=hf_h2)
        @test all(abs.(res.cv_mean_zscores) .< 4.0)
        @test res.se_cv < res.se_plain
        @test res.vrf_cv > 1.2
        @test res.setup_sec >= 0.0 && res.sample_sec >= 0.0 && res.ols_sec >= 0.0
        @test res.n_paths == 2048 && res.P == 8
        @test abs(res.energy_cv - th_h2.energy) < max(4.0 * res.se_cv, 4e-3)
    end

    @testset "SPA (P=1) & Small-P (P=2, 4)" begin
        H0 = [-1.0 0.2; 0.2 0.3]
        ham0 = ISDFHamiltonian(2, H0, Float64[], Matrix{Float64}[], 0.25, Int[], 0.0, 0)
        th0 = solve_isdf_thermal_fci(ham0, 1, 1, 5.0)
        spa0 = lrfep_spa_sample(ham0, 1, 1, 5.0; n_pairs=64)
        @test isapprox(spa0.energy, th0.energy; atol=1e-10)

        # Overflow-free finite-beta SPA on LiH :sz (beta=10.0) with cached HF and conjugate dedup
        ham_lih = orbital_fixture("lih_eq_sz")
        hf_lih = Opath.Core.lrfep_saddle_hf(ham_lih, 2, 2; beta=10.0)
        th_lih = solve_isdf_thermal_fci(ham_lih, 2, 2, 10.0)
        spa_lih = lrfep_spa_sample(ham_lih, 2, 2, 10.0; n_pairs=256, seed=7, hf=hf_lih)
        @test isfinite(spa_lih.energy) && isfinite(spa_lih.energy_se)
        @test !spa_lih.antithetic_used

        # Small-P (P=2, 4) vs thermal FCI on H2 :dz (beta=5.0)
        ham_h2 = orbital_fixture("h2_eq_dz")
        th_h2 = solve_isdf_thermal_fci(ham_h2, 1, 1, 5.0)
        p2 = lrfep_small_p_sample(ham_h2, 1, 1, 5.0; P=2, max_paths=1024, max_time_sec=5.0)
        p4 = lrfep_small_p_sample(ham_h2, 1, 1, 5.0; P=4, max_paths=1024, max_time_sec=5.0)
        @test isfinite(p2.energy) && isfinite(p4.energy)
        @test abs(p4.energy - th_h2.energy) < 25e-3
    end
end
