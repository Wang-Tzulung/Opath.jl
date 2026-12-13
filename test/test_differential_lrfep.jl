using Opath, Test, LinearAlgebra, Random, Statistics

@testset "Differential LRFEP" begin
    @testset "Independent signed force-bias balls" begin
        channels = ([1,3], [2,4])
        alpha = [im, 1, im, 1]
        mixed = [3.0 4.0; 0.2 0.1; 4.0 -3.0; 0.1 -0.2]
        bias = zeros(ComplexF64, 4)
        for cap in (1.0, 0.001)
            Opath.Core._fs_clip_force_bias!(bias, channels, cap, alpha, mixed, 1, 2, zeros(4))
            for indices in channels
                raw = -alpha[indices] .* complex.(mixed[indices,1], mixed[indices,2])
                @test bias[indices] ≈ raw .* min(1.0, cap / norm(raw))
            end
        end
    end
    function endpoint(name)
        ham = orbital_fixture(name)
        return build_shared_pair_lrfep_factor(ham), solve_fci_isdf(ham, 1, 1).energy
    end
    a, ea = endpoint("h2_eq_sz")
    b, eb = endpoint("h2_16_sz")
    opts = (; backend=:thc, n_walkers=32, n_blocks=128, n_equil=200, steps_per_block=40, threaded=false)
    pair = engine_solve_diff!(Opath.Apps.opath_engine(a,1,1), Opath.Apps.opath_engine(b,1,1); opts...)
    swapped = lrfep_differential(b,a,1,1; opts...)
    @info "H2 stretch 1.4 to 1.6 bohr" pair.delta_energy pair.delta_se paired_block_vrf=pair.vrf pair.correlation fci=(eb-ea)
    independent_a = Opath.Core.lrfep_phaseless_afqmc(a,1,1;seed=52,opts...)
    independent_b = Opath.Core.lrfep_phaseless_afqmc(b,1,1;seed=67,opts...)
    independent_vrf = (independent_a.energy_se^2 + independent_b.energy_se^2) / pair.delta_se^2
    @info "Independent H2 comparison" independent_vrf
    @test independent_vrf > 20.0
    @test pair.vrf > 20.0
    # The paired block SE describes sampling noise, not the systematic
    # single-trial projection error. Audit those two quantities separately.
    blocks = pair.blocks2 - pair.blocks1
    @test pair.delta_energy ≈ mean(blocks)
    @test pair.delta_se ≈ std(blocks) / sqrt(length(blocks))
    @test abs(pair.delta_energy - (eb-ea)) < 1e-3 # 1 mHa on this stretch
    @test swapped.delta_energy == -pair.delta_energy
    @test swapped.delta_se == pair.delta_se
    @test pair.propagator_1 == pair.propagator_2 == :pure_t4_guarded
    small = (; backend=:thc, n_walkers=8, n_blocks=5, n_equil=10, steps_per_block=10, threaded=false)
    identical = lrfep_differential(a,a,1,1; small...)
    @test max(abs(identical.delta_energy), identical.delta_se) < 1e-13
    rotated(B) = isempty(B) ? copy(B) : B * Matrix(qr(randn(Xoshiro(15),size(B,2),size(B,2))).Q)
    change(pos,neg) = OrbitalLRFEPFactor(a.M,a.R_piv,a.R_eff,a.H1_raw,a.H1_eff,a.E_nn,
        a.pivots,pos,neg,a.shell_Q,a.shell_M)
    rot = change(rotated(a.B_pos), rotated(a.B_neg))
    aligned = lrfep_differential(a,rot,1,1; small...)
    raw = lrfep_differential(a,rot,1,1; align_fields=:index,small...)
    @test aligned.correlation > 1-1e-10
    @test abs(aligned.delta_energy) < 1e-12
    @test aligned.delta_se < raw.delta_se * 1e-5
    padded = change(hcat(a.B_pos, zeros(a.R_eff)), hcat(a.B_neg,zeros(a.R_eff)))
    alignment = lrfep_align_auxiliary_fields(a,padded)
    Q, C = alignment.Q_match, alignment.Q_perp
    @test norm(Q*Q'+C*C'-I) < 1e-12
    @test all(iszero,Q[size(padded.B_pos,2)+1:end,1:size(a.B_pos,2)])
    @test abs(lrfep_differential(a,padded,1,1;small...).delta_energy) < 1e-12
    signed = change(a.B_pos, a.B_pos[:,1:1])
    mixed = change(-reverse(a.B_pos; dims=2), -a.B_pos[:,1:1])
    for mode in (:procrustes, :index, :none)
        align = lrfep_align_auxiliary_fields(signed,mixed; mode)
        split = size(a.B_pos,2)
        @test all(iszero, align.Q_match[1:split,split+1:end])
        @test all(iszero, align.Q_match[split+1:end,1:split])
        @test norm(align.Q_match*align.Q_match' + align.Q_perp*align.Q_perp' - I) < 1e-12
    end
    @test abs(lrfep_differential(signed,mixed,1,1;small...).delta_energy) < 1e-12
    basis = Matrix(qr(randn(Xoshiro(8), a.M, a.M)).Q)
    modes, signs = Opath.Core._fs_extract_modes(signed)[3:4]
    function dense(ops)
        ISDFHamiltonian(a.M, a.H1_raw, Float64.(signs), ops, a.E_nn, Int[], 0.0, length(ops))
    end
    dense_left = dense(modes)
    dense_right = dense([basis' * L * basis for L in modes])
    for left in (dense_left, signed)
        match = lrfep_align_auxiliary_fields(left, dense_right; orbital_overlap=basis)
        @test match.alignment_score ≈ 1.0
        @test norm(match.Q_match * match.Q_match' - I) < 1e-12
    end
    forced = Opath.Apps.engine_solve!(Opath.Apps.opath_engine(a,1,1),:auto;
        allow_fci=false,pure_t4_bound=0.0,propagator_telemetry=true,small...)
    @test forced.tier in (:phaseless, :multidet_phaseless)
    @test forced.details.propagator === :pure_t4_guarded
    @test forced.details.telemetry.fallbacks > 0
    hf = Opath.Core.lrfep_saddle_hf(a,1,1)
    @test abs(lrfep_hamiltonian_fidelity(a,1,1;reference_hf=hf.energy).error) < 1e-12
    trial = Opath.Core.lrfep_multidet_trial(a,1,1;n_dets=2)
    @testset "Non-identical MD endpoints with physical orbital overlap" begin
        # Cross-geometry overlap in the exported orbital bases.
        S12 = [-0.999373355096086 9.866389359174656e-15;
               -1.0157123355278969e-14 -0.9987724997763039]
        engines = (Opath.Apps.opath_engine(a,1,1), Opath.Apps.opath_engine(b,1,1))
        trial_b = Opath.Core.lrfep_multidet_trial(b,1,1;n_dets=2)
        t1 = merge(trial, (; coeffs=trial.coeffs .* [1.0, 0.7]))
        t2 = merge(trial_b, (; coeffs=trial_b.coeffs .* [1.0, 0.7]))
        auto = engine_solve_diff!(engines...;tier=:multidet_phaseless,n_dets=2,small...)
        explicit = engine_solve_diff!(engines...;trial1=trial,trial2=trial_b,small...)
        @test auto.blocks1 == explicit.blocks1 && auto.blocks2 == explicit.blocks2
        # In this two-orbital H₂ model the two symmetry-allowed determinants
        # span the exact ground state. Check the physical difference directly.
        @test auto.delta_energy ≈ eb - ea atol=1e-10 rtol=0
        ham_engine = Opath.Apps.opath_engine(dense_left,1,1)
        from_ham = engine_solve_diff!(ham_engine,ham_engine;tier=:multidet_phaseless,n_dets=nothing,small...)
        @test from_ham.delta_energy == 0 && from_ham.propagator_1 === :pure_t4_guarded
        partial = engine_solve_diff!(engines...;tier=:multidet_phaseless,n_dets=2,trial1=t1,small...)
        manual = engine_solve_diff!(engines...;trial1=t1,trial2=trial_b,small...)
        @test partial.blocks1 == manual.blocks1 && partial.blocks2 == manual.blocks2
        # Identical trial, factor columns and fields isolate the two propagation kernels.
        parity_opts = (;small..., dt=0.001, trial=t1, seed=53,measure_every=1)
        energies = [Opath.Core.lrfep_multidet_phaseless_afqmc(a,1,1;parity_opts...,backend).energy
                    for backend in (:dense,:thc)]
        @test abs(energies[1]-energies[2]) < 1e-8
        for backend in (:dense, :thc)
            opts_md = (; small..., backend, thc_propagator=:pure_t4_guarded,
                pure_t4_bound=0.0, propagator_telemetry=true, align_fields=:procrustes)
            f = engine_solve_diff!(engines...; trial1=t1, trial2=t2, orbital_overlap=S12, opts_md...)
            r = engine_solve_diff!(reverse(engines)...; trial1=t2, trial2=t1, orbital_overlap=S12', opts_md...)
            @test f.blocks2 - f.blocks1 == -(r.blocks2 - r.blocks1)
            @test f.delta_energy == -r.delta_energy
            @test f.delta_se == r.delta_se > 0
            if backend === :thc
                @test f.propagator_1 == f.propagator_2 == :pure_t4_guarded
                @test min(f.telemetry_1.fallbacks, f.telemetry_2.fallbacks) > 0
            end
        end
    end
    # An exact CI eigenstate has constant local energy and could hide a broken shift.
    nonexact = (; trial..., coeffs=trial.coeffs .* [1.0, 0.5])
    for backend in (:dense, :thc), trials in ((;), (; trial1=nonexact, trial2=nonexact))
        clipped = lrfep_differential(a,rot,1,1; small..., backend, trials..., force_bias_cap=0.001)
        uncapped = lrfep_differential(a,rot,1,1; small..., backend, trials..., force_bias_cap=Inf)
        @test maximum(abs, clipped.blocks1 - uncapped.blocks1) > 1e-10
        @test abs(clipped.delta_energy) < 1e-12
        @test clipped.delta_se < 1e-12
        @test maximum(abs, clipped.blocks1 - clipped.blocks2) < 1e-12
    end
    copied = deepcopy(a)
    for orbital_overlap in (nothing, I, Matrix{Float64}(I,a.M,a.M))
        match = lrfep_align_auxiliary_fields(a,copied; orbital_overlap)
        @test match.Q_match == I
        @test size(match.Q_perp) == (size(match.Q_match,1),0)
        result = lrfep_differential(a,copied,1,1; trial1=nonexact,trial2=deepcopy(nonexact),
            orbital_overlap,small...)
        @test result.delta_energy == 0.0
        @test result.delta_se == 0.0
        @test all(iszero, result.paired_blocks.endpoint_2 - result.paired_blocks.endpoint_1)
    end
    theta = 0.5
    rot_orb = Matrix{Float64}(I, a.M, a.M)
    rot_orb[1:2, 1:2] = [cos(theta) -sin(theta); sin(theta) cos(theta)]
    fwd_rot = lrfep_differential(a, copied, 1, 1; orbital_overlap=rot_orb, small...)
    rev_rot = lrfep_differential(copied, a, 1, 1; orbital_overlap=Matrix(rot_orb'), small...)
    @test rev_rot.delta_energy == -fwd_rot.delta_energy
    @test rev_rot.delta_se == fwd_rot.delta_se
    @test (rev_rot.paired_blocks.endpoint_2 - rev_rot.paired_blocks.endpoint_1) ==
        -(fwd_rot.paired_blocks.endpoint_2 - fwd_rot.paired_blocks.endpoint_1)
    sym_orb = Matrix{Float64}(I, a.M, a.M)
    sym_orb[1:2, 1:2] = [0.0 1.0; 1.0 0.0]
    fwd_sym = lrfep_differential(a, copied, 1, 1; orbital_overlap=sym_orb, small...)
    rev_sym = lrfep_differential(copied, a, 1, 1; orbital_overlap=Matrix(sym_orb'), small...)
    @test fwd_sym.delta_energy == 0.0
    @test rev_sym.delta_energy == -fwd_sym.delta_energy
    @test rev_sym.delta_se == fwd_sym.delta_se == 0.0
    @test all(iszero, fwd_sym.paired_blocks.endpoint_2 - fwd_sym.paired_blocks.endpoint_1)
    @test (rev_sym.paired_blocks.endpoint_2 - rev_sym.paired_blocks.endpoint_1) ==
        -(fwd_sym.paired_blocks.endpoint_2 - fwd_sym.paired_blocks.endpoint_1)
    hf_a = merge(Opath.Core.lrfep_saddle_hf(a, 1, 1), (; elapsed_sec=0.125))
    hf_b = merge(Opath.Core.lrfep_saddle_hf(copied, 1, 1), (; elapsed_sec=0.875))
    fwd_hf_sym = lrfep_differential(a, copied, 1, 1; trial_hf1=hf_a, trial_hf2=hf_b,
        orbital_overlap=sym_orb, small...)
    rev_hf_sym = lrfep_differential(copied, a, 1, 1; trial_hf1=hf_b, trial_hf2=hf_a,
        orbital_overlap=Matrix(sym_orb'), small...)
    @test fwd_hf_sym.delta_energy == 0.0
    @test fwd_hf_sym.delta_se == 0.0
    @test all(iszero, fwd_hf_sym.paired_blocks.endpoint_2 - fwd_hf_sym.paired_blocks.endpoint_1)
    @test rev_hf_sym.delta_energy == 0.0
    @test rev_hf_sym.delta_se == 0.0
    @test all(iszero, rev_hf_sym.paired_blocks.endpoint_2 - rev_hf_sym.paired_blocks.endpoint_1)
    tuple_trial = ([1.0], [[1]], [[1]])
    tuple_res = lrfep_differential(a, copied, 1, 1; trial1=tuple_trial, trial2=deepcopy(tuple_trial), small...)
    @test tuple_res.delta_energy == 0.0
    @test tuple_res.delta_se == 0.0
    @test all(iszero, tuple_res.paired_blocks.endpoint_2 - tuple_res.paired_blocks.endpoint_1)
    default_hf_sym = lrfep_differential(a, copied, 1, 1; trial_hf1=hf_a, trial_hf2=nothing,
        orbital_overlap=sym_orb, small...)
    @test default_hf_sym.delta_energy == 0.0
    @test default_hf_sym.delta_se == 0.0
    @test all(iszero, default_hf_sym.paired_blocks.endpoint_2 - default_hf_sym.paired_blocks.endpoint_1)
    md_meta_sym = lrfep_differential(a, copied, 1, 1; trial1=nonexact,
        trial2=merge(deepcopy(nonexact), (; E_casci=NaN)), orbital_overlap=sym_orb, small...)
    @test md_meta_sym.delta_energy == 0.0
    @test md_meta_sym.delta_se == 0.0
    @test all(iszero, md_meta_sym.paired_blocks.endpoint_2 - md_meta_sym.paired_blocks.endpoint_1)
    C_flip = copy(hf.C_up)
    C_flip[:, 2] .*= -1
    occ1_a = (; coeffs=[1.0], up_occ_lists=[[1]], dn_occ_lists=[[1]], C_mo_up=copy(hf.C_up), C_mo_dn=copy(hf.C_dn))
    occ1_b = (; coeffs=[1.0], up_occ_lists=[[1]], dn_occ_lists=[[1]], C_mo_up=C_flip, C_mo_dn=copy(C_flip))
    unused_orb_sym = lrfep_differential(a, copied, 1, 1; trial1=occ1_a, trial2=occ1_b,
        orbital_overlap=sym_orb, small...)
    @test unused_orb_sym.delta_energy == 0.0
    @test unused_orb_sym.delta_se == 0.0
    @test all(iszero, unused_orb_sym.paired_blocks.endpoint_2 - unused_orb_sym.paired_blocks.endpoint_1)
    uhf_a = Opath.Core.lrfep_saddle_hf(a, 1, 1; unrestricted=true, mix_angle=0.35)
    uhf_sym = lrfep_differential(a, copied, 1, 1; trial_hf1=uhf_a, trial_hf2=nothing,
        unrestricted=true, mix_angle=0.35, orbital_overlap=sym_orb, small...)
    @test uhf_sym.delta_energy == 0.0
    @test uhf_sym.delta_se == 0.0
    @test all(iszero, uhf_sym.paired_blocks.endpoint_2 - uhf_sym.paired_blocks.endpoint_1)
    mixed_fwd = lrfep_differential(a, copied, 1, 1; trial1=nothing, trial2=tuple_trial, n_dets=1, small...)
    mixed_rev = lrfep_differential(copied, a, 1, 1; trial1=tuple_trial, trial2=nothing, n_dets=1, small...)
    @test isfinite(mixed_fwd.delta_energy)
    @test mixed_rev.delta_energy == -mixed_fwd.delta_energy
    @test mixed_rev.delta_se == mixed_fwd.delta_se
    diag_ham = ISDFHamiltonian(2, [-0.5 0.0; 0.0 0.5], [1.0, 1.0],
        [[1.0 0.0; 0.0 0.0], [0.0 0.0; 0.0 1.0]], 0.0, Int[], 0.0, 2)
    diag_sym = lrfep_differential(diag_ham, deepcopy(diag_ham), 1, 1;
        orbital_overlap=[0.0 1.0; 1.0 0.0], backend=:dense, n_walkers=4, n_blocks=4,
        n_equil=4, steps_per_block=4, threaded=false)
    @test diag_sym.delta_energy == 0.0
    @test diag_sym.delta_se == 0.0
    @test diag_sym.alignment_score == 0.0
    md = lrfep_differential(a,a,1,1;trial1=trial,trial2=trial,small...)
    @test md.delta_energy == md.delta_se == 0
end
