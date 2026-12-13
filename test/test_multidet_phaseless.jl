using Opath
using Opath.Core
using LinearAlgebra
using Random
using Test

const md_trial_fn = Opath.Core.lrfep_multidet_trial
const md_afqmc_fn = Opath.Core.lrfep_multidet_phaseless_afqmc

const MD_FCIDUMP_DIR = abspath(joinpath(@__DIR__, "data/orbital"))

function _md_brute_force_eval(coeffs, up_occ_lists, dn_occ_lists, C_mo_up, C_mo_dn, H0, E_nn, modes, signs, Phi_u, Phi_d)
    k = length(modes)
    O_bf = zero(ComplexF64)
    v_num = zeros(ComplexF64, k)
    el_num = zero(ComplexF64)
    for I in eachindex(coeffs)
        Cu = C_mo_up[:, up_occ_lists[I]]
        Cd = C_mo_dn[:, dn_occ_lists[I]]
        det_u = isempty(up_occ_lists[I]) ? one(ComplexF64) : det(transpose(Cu) * Phi_u)
        det_d = isempty(dn_occ_lists[I]) ? one(ComplexF64) : det(transpose(Cd) * Phi_d)
        detI = det_u * det_d
        Gu = isempty(up_occ_lists[I]) ? zeros(ComplexF64, size(H0)) : Phi_u * inv(transpose(Cu) * Phi_u) * transpose(Cu)
        Gd = isempty(dn_occ_lists[I]) ? zeros(ComplexF64, size(H0)) : Phi_d * inv(transpose(Cd) * Phi_d) * transpose(Cd)
        elI = complex(E_nn)
        for idx in eachindex(H0)
            elI += H0[idx] * (Gu[idx] + Gd[idx])
        end
        for g in 1:k
            Lg = modes[g]
            tru = tr(Lg * Gu)
            trd = tr(Lg * Gd)
            tru2 = tr((Lg * Gu)^2)
            trd2 = tr((Lg * Gd)^2)
            v_num[g] += coeffs[I] * detI * (tru + trd)
            elI += 0.5 * signs[g] * ((tru + trd)^2 - tru2 - trd2)
        end
        O_bf += coeffs[I] * detI
        el_num += coeffs[I] * detI * elI
    end
    return O_bf, v_num ./ O_bf, el_num / O_bf
end

function _md_synthetic_case(M, k, ne, nd)
    rng = Xoshiro(104)
    H = Matrix(Diagonal(range(-1.5, 1.0; length=M)))
    modes = [let A = randn(rng, M, M)
        0.002 * (A + transpose(A))
    end for _ in 1:k]
    signs = [isodd(g) ? 1.0 : -1.0 for g in 1:k]
    ham = ISDFHamiltonian(M, H, signs, modes, 0.25, Int[], 0.0, k)
    C = Matrix{Float64}(I, M, M)
    occ = collect(1:ne)
    ex = [sort!(vcat(occ[1:(h - 1)], occ[(h + 1):end], p))
          for p in (ne + 1):M for h in 1:ne][1:(nd - 1)]
    up = vcat([occ], ex)
    dn = vcat([occ], circshift(ex, 1))
    coeffs = normalize(vcat(1.0, [0.07 * (-1)^i for i in 1:(nd - 1)]))
    return ham, (; coeffs, up_occ_lists=up, dn_occ_lists=dn, C_mo_up=C, C_mo_dn=C, hf=(C_up=C, C_dn=C))
end

function _md_unbatched_two_step_energy(ham, trial, ne; dt, seed, n_walkers)
    md = Opath.Core
    H0, E_nn, modes, signs = md._fs_extract_modes(ham)
    M, k = ham.M, length(modes)
    (; coeffs, up_occ_lists, dn_occ_lists, C_mo_up, C_mo_dn) = trial
    gamma, trial_energy = md._md_trial_rdm_and_energy(
        coeffs, up_occ_lists, dn_occ_lists, C_mo_up, C_mo_dn, H0, E_nn, modes, signs
    )
    _, H1_mf, e0_mf, v_bar = md._fs_mean_field_decomp(H0, E_nn, modes, signs, gamma)
    eig_mf = eigen(Symmetric(H1_mf))
    P_half = eig_mf.vectors * Diagonal(exp.(-0.5 * dt .* eig_mf.values)) * transpose(eig_mf.vectors)
    P_half = md._isdf_symmetric_average.(P_half, transpose(P_half))
    alpha = ComplexF64[s > 0 ? im * sqrt(dt) : complex(sqrt(dt)) for s in signs]
    L_flat = hcat(vec.(modes)...)
    ref = md._md_build_wick_ref(1, coeffs, up_occ_lists, dn_occ_lists, C_mo_up, C_mo_dn, H0, modes)
    scr = md._md_build_scratch(ref, M, k, ne, ne)
    z = zeros(k)
    numerators = zeros(2)
    denominators = zeros(2)
    for w in 1:n_walkers
        rng = Xoshiro(seed + w)
        Phi_u = Matrix{ComplexF64}(C_mo_up[:, up_occ_lists[1]])
        Phi_d = Matrix{ComplexF64}(C_mo_dn[:, dn_occ_lists[1]])
        weight = 1.0
        for step in 1:2
            O_old, _, ok = md._md_eval_green_and_overlap!(ref, scr, C_mo_up, C_mo_dn, Phi_u, Phi_d)
            @assert ok && !iszero(O_old)
            v_mix = transpose(L_flat) * scr.G_tot_vec
            randn!(rng, z)
            bias = -alpha .* (v_mix .- v_bar)
            bias ./= max.(1.0, abs.(bias))
            fields = alpha .* (z .- bias)
            V = reshape(complex.(L_flat * real.(fields), L_flat * imag.(fields)), M, M)
            md._fs_apply_propagator!(Phi_u, P_half, V, scr.t1_up, scr.t2_up, scr.acc_up)
            md._fs_apply_propagator!(Phi_d, P_half, V, scr.t1_dn, scr.t2_dn, scr.acc_dn)
            O_new, W_new, ok = md._md_eval_green_and_overlap!(ref, scr, C_mo_up, C_mo_dn, Phi_u, Phi_d)
            @assert ok && !iszero(O_new)
            el = real(md._md_eval_local_energy(ref, scr, E_nn, H0, signs, W_new))
            log_imp = log(O_new / O_old) - dt * (e0_mf - trial_energy) -
                sum(fields .* v_bar) + sum(z .* bias .- 0.5 .* bias .^ 2)
            cap = 2 * sqrt(dt)
            weight *= exp(clamp(real(log_imp), -cap, cap)) * max(0.0, cos(imag(log_imp)))
            numerators[step] += weight * el
            denominators[step] += weight
        end
    end
    return sum(numerators ./ denominators) / 2
end

function _md_signed_factor(rng, M)
    R = M + 3
    H0 = Matrix(Diagonal(range(-2.0, 1.0; length=M)))
    A = 0.03 .* randn(rng, M, M)
    H0 += A + transpose(A)
    P = randn(rng, M, R) ./ sqrt(M)
    Bp = 0.2 .* randn(rng, R, 4)
    Bn = 0.15 .* randn(rng, R, 3)
    return OrbitalLRFEPFactor(M, R, R, H0, H0, 0.2, P, Bp, Bn, nothing, nothing)
end

function _md_column_derivative(S, A)
    result = zero(eltype(S))
    for col in axes(S, 2)
        replaced = copy(S)
        replaced[:, col] = A[:, col]
        result += det(replaced)
    end
    return result
end

function _md_column_second_derivative(S, A)
    result = zero(eltype(S))
    for j in axes(S, 2), i in 1:(j - 1)
        replaced = copy(S)
        replaced[:, i] = A[:, i]
        replaced[:, j] = A[:, j]
        result += 2 * det(replaced)
    end
    return result
end

function _md_dense_cofactor_eval(coeffs, up_occ, dn_occ, C_up, C_dn, H0, E_nn, modes, signs, Phi_up, Phi_dn)
    overlap = zero(ComplexF64)
    force = zeros(ComplexF64, length(modes))
    energy = zero(ComplexF64)
    for i in eachindex(coeffs)
        Cu = transpose(C_up[:, up_occ[i]])
        Cd = transpose(C_dn[:, dn_occ[i]])
        Su, Sd = Cu * Phi_up, Cd * Phi_dn
        Du, Dd = det(Su), det(Sd)
        c = coeffs[i]
        overlap += c * Du * Dd
        energy += c * (_md_column_derivative(Su, Cu * H0 * Phi_up) * Dd +
            _md_column_derivative(Sd, Cd * H0 * Phi_dn) * Du)
        for g in eachindex(modes)
            Au, Ad = Cu * modes[g] * Phi_up, Cd * modes[g] * Phi_dn
            fu = _md_column_derivative(Su, Au)
            fd = _md_column_derivative(Sd, Ad)
            force[g] += c * (fu * Dd + fd * Du)
            energy += 0.5 * signs[g] * c * (_md_column_second_derivative(Su, Au) * Dd +
                _md_column_second_derivative(Sd, Ad) * Du + 2 * fu * fd)
        end
    end
    return overlap, force ./ overlap, E_nn + energy / overlap
end

@testset "Multi-Determinant Phaseless AFQMC" begin
    @testset "Generalized Wick mathematical parity & FCI zero-variance invariant" begin
        for sys in ("H2O_200_sto3g", "N2_str_cas66", "H2_r250_ccpvdz")
            r = read_fcidump(joinpath(MD_FCIDUMP_DIR, "$(sys).fcidump"))
            ham, n_up, n_dn = r.ham, r.n_up, r.n_dn
            trial = md_trial_fn(ham, n_up, n_dn; n_dets=32)
            @test length(trial.coeffs) >= 2
            @test isapprox(sum(abs2, trial.coeffs), 1.0; atol=1e-12)
            @test all(x -> length(x) == n_up, trial.up_occ_lists)
            @test all(x -> length(x) == n_dn, trial.dn_occ_lists)
            @test isapprox(transpose(trial.C_mo_up) * trial.C_mo_up, I; atol=1e-12)

            H0, E_nn, modes, signs = Opath.Core._fs_extract_modes(ham)
            M = ham.M
            k = length(modes)
            L_flat = hcat([vec(m) for m in modes]...)
            ref = Opath.Core._md_build_wick_ref(
                1, trial.coeffs, trial.up_occ_lists, trial.dn_occ_lists,
                trial.C_mo_up, trial.C_mo_up, H0, modes
            )
            scr = Opath.Core._md_build_scratch(ref, M, k, n_up, n_dn)
            rng = MersenneTwister(123)
            Phi_u = Matrix{ComplexF64}(trial.C_mo_up[:, trial.up_occ_lists[1]]) +
                    0.15 * (randn(rng, M, n_up) + im * randn(rng, M, n_up))
            Phi_d = Matrix{ComplexF64}(trial.C_mo_up[:, trial.dn_occ_lists[1]]) +
                    0.15 * (randn(rng, M, n_dn) + im * randn(rng, M, n_dn))

            O_wick, W_rel, ok = Opath.Core._md_eval_green_and_overlap!(
                ref, scr, trial.C_mo_up, trial.C_mo_up, Phi_u, Phi_d
            )
            @test ok
            v_wick = transpose(L_flat) * scr.G_tot_vec
            el_wick = Opath.Core._md_eval_local_energy(ref, scr, E_nn, H0, signs, W_rel)
            O_bf, v_bf, el_bf = _md_brute_force_eval(
                trial.coeffs, trial.up_occ_lists, trial.dn_occ_lists,
                trial.C_mo_up, trial.C_mo_up, H0, E_nn, modes, signs, Phi_u, Phi_d
            )
            @test isapprox(O_wick, O_bf; rtol=1e-12, atol=1e-12)
            @test isapprox(v_wick, v_bf; rtol=1e-11, atol=1e-11)
            @test isapprox(el_wick, el_bf; rtol=1e-11, atol=1e-11)
        end

        # Full-FCI zero-variance property for arbitrary complex walker
        for (sys, nd) in (("H2_r250_ccpvdz", 100), ("N2_eq_cas66", 400))
            r = read_fcidump(joinpath(MD_FCIDUMP_DIR, "$(sys).fcidump"))
            fci = solve_fci_isdf(r.ham, r.n_up, r.n_dn)
            trial_full = md_trial_fn(r.ham, r.n_up, r.n_dn; active_orbitals=1:r.ham.M, n_dets=nd, coeff_tol=0.0)
            @test isapprox(trial_full.E_casci, fci.energy; atol=1e-11)
            H0, E_nn, modes, signs = Opath.Core._fs_extract_modes(r.ham)
            M = r.ham.M
            ref = Opath.Core._md_build_wick_ref(
                1, trial_full.coeffs, trial_full.up_occ_lists, trial_full.dn_occ_lists,
                trial_full.C_mo_up, trial_full.C_mo_up, H0, modes
            )
            scr = Opath.Core._md_build_scratch(ref, M, length(modes), r.n_up, r.n_dn)
            rng = MersenneTwister(99)
            Phi_u = Matrix{ComplexF64}(trial_full.C_mo_up[:, trial_full.up_occ_lists[1]]) +
                    0.2 * (randn(rng, M, r.n_up) + im * randn(rng, M, r.n_up))
            Phi_d = Matrix{ComplexF64}(trial_full.C_mo_up[:, trial_full.dn_occ_lists[1]]) +
                    0.2 * (randn(rng, M, r.n_dn) + im * randn(rng, M, r.n_dn))
            _, W_rel, ok = Opath.Core._md_eval_green_and_overlap!(
                ref, scr, trial_full.C_mo_up, trial_full.C_mo_up, Phi_u, Phi_d
            )
            @test ok
            el = Opath.Core._md_eval_local_energy(ref, scr, E_nn, H0, signs, W_rel)
            @test isapprox(el, fci.energy; atol=1e-11)
        end

        # Rank-4 SVD excitation path and reference-node fallback (Phi == D_2 orthogonal to D_1)
        rng = MersenneTwister(77)
        A = randn(rng, 8, 8)
        H0_8 = 0.5 * (A + transpose(A))
        modes_8 = [let B = randn(rng, 8, 8); 0.1 * (B + transpose(B)) end for _ in 1:6]
        signs_8 = [1, 1, -1, 1, -1, 1]
        ham8 = ISDFHamiltonian(8, H0_8, Float64.(signs_8), modes_8, 0.5, Int[], 0.0, 6)
        C_mo = Matrix(qr(randn(rng, 8, 8)).Q)
        coeffs8 = normalize([0.7, -0.4, 0.3, 0.25])
        up_occ8 = [[1, 2, 3, 4], [5, 6, 7, 8], [1, 5, 6, 7], [2, 3, 7, 8]]
        dn_occ8 = [[1, 2, 3, 4], [5, 6, 7, 8], [1, 2, 5, 6], [3, 4, 7, 8]]
        H0_e, E_nn_e, modes_e, signs_e = Opath.Core._fs_extract_modes(ham8)
        L_flat8 = hcat([vec(m) for m in modes_e]...)
        ref8 = Opath.Core._md_build_wick_ref(1, coeffs8, up_occ8, dn_occ8, C_mo, C_mo, H0_e, modes_e)
        scr8 = Opath.Core._md_build_scratch(ref8, 8, 6, 4, 4)
        Phi_u8 = Matrix{ComplexF64}(C_mo[:, up_occ8[1]]) + 0.2 * (randn(rng, 8, 4) + im * randn(rng, 8, 4))
        Phi_d8 = Matrix{ComplexF64}(C_mo[:, dn_occ8[1]]) + 0.2 * (randn(rng, 8, 4) + im * randn(rng, 8, 4))
        O_w8, W_8, ok8 = Opath.Core._md_eval_green_and_overlap!(ref8, scr8, C_mo, C_mo, Phi_u8, Phi_d8)
        @test ok8
        v_w8 = transpose(L_flat8) * scr8.G_tot_vec
        el_w8 = Opath.Core._md_eval_local_energy(ref8, scr8, E_nn_e, H0_e, signs_8, W_8)
        O_b8, v_b8, el_b8 = _md_brute_force_eval(coeffs8, up_occ8, dn_occ8, C_mo, C_mo, H0_e, E_nn_e, modes_e, signs_e, Phi_u8, Phi_d8)
        @test isapprox(O_w8, O_b8; rtol=1e-11, atol=1e-11)
        @test isapprox(v_w8, v_b8; rtol=1e-11, atol=1e-11)
        @test isapprox(el_w8, el_b8; rtol=1e-11, atol=1e-11)

        # Cover independent lists and virtual/occupied pools, including cached rank-4 derivatives.
        short_up = up_occ8[[1, 3]]
        for (up_occ, dn_occ) in ((up_occ8, dn_occ8), (up_occ8, up_occ8),
                                 (short_up, [dn_occ8[1], [2, 5, 6, 7]]),
                                 (short_up, [dn_occ8[1], [1, 5, 6, 8]]))
            coeffs = coeffs8[1:length(up_occ)]
            ref = Opath.Core._md_build_wick_ref(1, coeffs, up_occ, dn_occ, C_mo, C_mo, H0_e, modes_e)
            scr = Opath.Core._md_build_scratch(ref, 8, 6, 4, 4; same_walker=true)
            O_shared, W_shared, ok_shared = Opath.Core._md_eval_green_and_overlap!(ref, scr, C_mo, C_mo, Phi_u8, Phi_u8)
            @test ok_shared
            @test (scr.det_up === scr.det_dn) == (dn_occ == up_occ)
            O_both, v_both, el_both = _md_brute_force_eval(
                coeffs, up_occ, dn_occ, C_mo, C_mo, H0_e, E_nn_e, modes_e, signs_e, Phi_u8, Phi_u8
            )
            @test isapprox(O_shared, O_both; rtol=1e-11, atol=1e-11)
            @test isapprox(transpose(L_flat8) * scr.G_tot_vec, v_both; rtol=1e-11, atol=1e-11)
            @test isapprox(Opath.Core._md_eval_local_energy(ref, scr, E_nn_e, H0_e, signs_e, W_shared),
                           el_both; rtol=1e-11, atol=1e-11)
        end

        Phi_u2 = Matrix{ComplexF64}(C_mo[:, up_occ8[2]])
        Phi_d2 = Matrix{ComplexF64}(C_mo[:, dn_occ8[2]])
        _, _, ok_d1 = Opath.Core._md_eval_green_and_overlap!(ref8, scr8, C_mo, C_mo, Phi_u2, Phi_d2)
        @test !ok_d1
        green_fb = zeros(ComplexF64, 8^2)
        O_fb, el_fb, ok_fb = Opath.Core._md_fallback_eval(
            coeffs8, up_occ8, dn_occ8, C_mo, C_mo, H0_e, E_nn_e, modes_e, signs_e,
            Phi_u2, Phi_d2, true; green_out=green_fb, same_walker=true
        )
        @test ok_fb
        _, v_b2, el_b2 = _md_brute_force_eval(coeffs8, up_occ8, dn_occ8, C_mo, C_mo, H0_e, E_nn_e, modes_e, signs_e, Phi_u2, Phi_d2)
        @test isapprox(O_fb, coeffs8[2]; atol=1e-12)
        @test isapprox(transpose(L_flat8) * green_fb, v_b2; rtol=1e-11, atol=1e-11)
        @test isapprox(el_fb, el_b2; rtol=1e-11, atol=1e-11)

        # The walkers coincide, but the alternate reference can have different spin occupations.
        Phi_alt = Matrix{ComplexF64}(C_mo[:, up_occ8[3]] + C_mo[:, dn_occ8[3]])
        _, _, ok_alt_primary = Opath.Core._md_eval_green_and_overlap!(ref8, scr8, C_mo, C_mo, Phi_alt, Phi_alt)
        @test !ok_alt_primary
        old_green = similar(green_fb)
        O_alt, el_alt, ok_alt = Opath.Core._md_fallback_eval(
            coeffs8, up_occ8, dn_occ8, C_mo, C_mo, H0_e, E_nn_e, modes_e, signs_e,
            Phi_alt, Phi_alt, true; green_out=green_fb, same_walker=true
        )
        O_alt_ref, el_alt_ref, ok_alt_ref = Opath.Core._md_fallback_eval(
            coeffs8, up_occ8, dn_occ8, C_mo, C_mo, H0_e, E_nn_e, modes_e, signs_e,
            Phi_alt, Phi_alt, true; green_out=old_green
        )
        @test ok_alt && ok_alt_ref
        @test abs(O_alt - O_alt_ref) < 1e-11
        @test maximum(abs, green_fb - old_green) < 1e-11
        @test abs(el_alt - el_alt_ref) < 1e-11
    end

    @testset "Batched walkers and seeded parity" begin
        ham, trial = _md_synthetic_case(8, 13, 2, 4)
        opts = (; n_walkers=12, n_equil=5, n_blocks=2, steps_per_block=10, seed=55)
        shared = md_afqmc_fn(ham, 2, 2; trial, opts...)
        serial = md_afqmc_fn(ham, 2, 2; trial, threaded=false, opts...)

        # Flipping an unused orbital forces separate spin paths while preserving the trial.
        C_dn = copy(trial.C_mo_dn)
        C_dn[:, end] .*= -1
        general_trial = merge(trial, (; C_mo_dn=C_dn))
        general = md_afqmc_fn(ham, 2, 2; trial=general_trial, opts...)
        @test abs(shared.energy - serial.energy) < 1e-11
        @test abs(shared.energy - general.energy) < 1e-11
        @test abs(shared.energy_se - general.energy_se) < 1e-11
        @test abs(shared.avg_cos - general.avg_cos) < 1e-11
        @test shared.n_killed == general.n_killed
        @test shared.n_clipped == general.n_clipped

        # Two measured steps before QR or population control, using separate GEMVs and spin walkers.
        short_opts = (; dt=0.01, seed=55, n_walkers=12)
        unbatched = _md_unbatched_two_step_energy(ham, general_trial, 2; short_opts...)
        batched = md_afqmc_fn(ham, 2, 2; trial, n_equil=0, n_blocks=2,
            steps_per_block=1, measure_every=1, short_opts...)
        @test abs(batched.energy - unbatched) < 1e-11
    end

    @testset "Signed THC step parity for CASCI trial excitations" begin
        md = Opath.Core
        rng = Xoshiro(154)
        M = 6
        fac = _md_signed_factor(rng, M)
        model = md._md_thc_model(fac)
        H0, E_nn, modes, signs = md._fs_extract_modes(fac)
        C = Matrix{Float64}(I, M, M)
        for n_dn in (3, 2)
            casci = md_trial_fn(fac, 3, n_dn; hf=(C_up=C, C_dn=C), active_orbitals=1:M,
                n_dets=400, coeff_tol=0.0)
            selected = [1]
            occ0 = casci.up_occ_lists[1]
            for r in 1:3
                idx = findfirst(occ -> length(setdiff(occ, occ0)) == r, casci.up_occ_lists)
                @test idx !== nothing
                push!(selected, idx)
            end
            coeffs = normalize(casci.coeffs[selected])
            up = casci.up_occ_lists[selected]
            dn = casci.dn_occ_lists[selected]
            same_walker = n_dn == 3
            @test !same_walker || up[1] == dn[1]
            C_dn = same_walker ? C : Matrix(qr(randn(rng, M, M)).Q)
            Phi_u = complex.(C[:, up[1]]) + 0.2 .* randn(rng, ComplexF64, M, 3)
            Phi_d = same_walker ? Phi_u :
                complex.(C_dn[:, dn[1]]) + 0.2 .* randn(rng, ComplexF64, M, n_dn)
            td = md._md_build_thc_trial(model, coeffs, up, dn, C, C_dn; same_walker)
            overlap, grid, energy, ok = md._md_thc_eval(model, td, Phi_u, Phi_d)
            @test ok
            @test all(a -> !iszero(a), md._md_thc_spin_eval(model, td.up, Phi_u, true, true).overlaps)
            ref = md._md_build_wick_ref(1, coeffs, up, dn, C, C_dn, H0, modes)
            sc = md._md_build_scratch(ref, M, length(modes), 3, n_dn; same_walker)
            dense_overlap, dense_weights, dense_ok = md._md_eval_green_and_overlap!(ref, sc, C, C_dn, Phi_u, Phi_d)
            @test dense_ok
            dense_force = transpose(hcat(vec.(modes)...)) * sc.G_tot_vec
            dense_energy = md._md_eval_local_energy(ref, sc, E_nn, H0, signs, dense_weights)
            errors = (overlap=abs(overlap - dense_overlap),
                force=maximum(abs, transpose(model.B) * grid - dense_force),
                energy=abs(energy - dense_energy))
            @test all(<(1e-10), errors)
            @info "Signed THC CASCI step parity" n_dn errors
        end
        dt = 0.015
        P_half = Matrix(exp(Symmetric(-0.5 * dt .* H0)))
        fields = [s > 0 ? im * sqrt(dt) : complex(sqrt(dt)) for s in signs] .* randn(rng, length(signs))
        V = reshape(hcat(vec.(modes)...) * fields, M, M)
        Phi = randn(rng, ComplexF64, M, 3)
        dense, thc = copy(Phi), copy(Phi)
        md._fs_apply_propagator!(dense, P_half, V, similar(Phi), similar(Phi), similar(Phi))
        work = md._md_thc_propagator_scratch(thc, size(model.P, 2))
        md._fs_thc_apply_propagator!(thc, complex.(P_half), model.Pc, model.B * fields, work, 6, 1)
        propagation_error = maximum(abs, thc - dense)
        @test propagation_error < 1e-10
        @info "Signed THC Taylor propagation parity" propagation_error
    end

    @testset "THC singular and near-singular overlap cofactors" begin
        md = Opath.Core
        rng = Xoshiro(837)
        M = 7
        fac = _md_signed_factor(rng, M)
        model = md._md_thc_model(fac)
        H0, E_nn, modes, signs = md._fs_extract_modes(fac)
        C = Matrix{Float64}(I, M, M)
        up = [[1, 2, 3], [2, 3, 4], [3, 4, 5], [2, 3, 4]]
        dn = [[1, 2], [1, 2], [1, 2], [2, 4]]
        coeffs = normalize([0.9, -0.45, 0.3, 0.2])
        Phi_u = complex.(C[:, 1:3])
        Phi_d = complex.(C[:, 1:2])
        @test rank(transpose(C[:, up[2]]) * Phi_u) == 2
        @test rank(transpose(C[:, up[3]]) * Phi_u) == 1
        @test rank(transpose(C[:, dn[4]]) * Phi_d) == 1
        # Each exceptional component contributes to the mixed energy. The last
        # one contributes through the product of two singular spin cofactors.
        _, _, base_energy = _md_dense_cofactor_eval(coeffs[1:1], up[1:1], dn[1:1],
            C, C, H0, E_nn, modes, signs, Phi_u, Phi_d)
        for j in 2:4
            _, _, pair_energy = _md_dense_cofactor_eval(coeffs[[1, j]], up[[1, j]], dn[[1, j]],
                C, C, H0, E_nn, modes, signs, Phi_u, Phi_d)
            @test abs(pair_energy - base_energy) > 1e-8
        end
        for tiny in (0.0, 1e-12)
            Phi_u[4, 1] = (1 + im) * tiny
            Phi_u[5, 2] = (1 - im) * tiny
            Phi_d[4, 1] = (2 - im) * tiny
            for order in ([1, 2, 3, 4], [2, 1, 3, 4], [3, 2, 1, 4])
                cs, us, ds = coeffs[order], up[order], dn[order]
                td = md._md_build_thc_trial(model, cs, us, ds, C, C)
                overlap, grid, energy, ok = md._md_thc_eval(model, td, Phi_u, Phi_d)
                oracle_o, oracle_f, oracle_e = _md_dense_cofactor_eval(
                    cs, us, ds, C, C, H0, E_nn, modes, signs, Phi_u, Phi_d
                )
                f = transpose(model.B) * grid
                @test ok && isfinite(overlap) && all(isfinite, f) && isfinite(energy)
                errors = (overlap=abs(overlap - oracle_o), force=maximum(abs, f - oracle_f),
                    energy=abs(energy - oracle_e))
                @test all(<(1e-10), errors)
                @info "THC cofactor parity" tiny reference=first(order) errors
            end
        end
    end

    @testset "THC energy with a small regular reference overlap" begin
        md = Opath.Core
        H0 = zeros(4, 4)
        P = [1.0 0.0; 0.0 1.0; 1 + 2.0^-8 0.0; 0.0 1 + 2.0^-9]
        Bp, Bn = reshape([1.0, 1.0], 2, 1), reshape([1.0, -1.0], 2, 1)
        factor = OrbitalLRFEPFactor(4, 2, 2, H0, H0, 0.0, P, Bp, Bn, nothing, nothing)
        _, E_nn, modes, signs = md._fs_extract_modes(factor)
        model = md._md_thc_model(factor)
        C = Matrix{Float64}(I, 4, 4)
        up, dn = [[1, 2], [3, 4]], [Int[], Int[]]
        coeffs = [1.0, 1.0]
        # The reference overlap is small, while the double excitation has unit overlap.
        Phi_up = complex.(2.0^-16 .* C[:, 1:2] + C[:, 3:4])
        Phi_dn = zeros(ComplexF64, 4, 0)
        trial = md._md_build_thc_trial(model, coeffs, up, dn, C, C)
        overlap, grid, energy, ok = md._md_thc_eval(model, trial, Phi_up, Phi_dn)
        oracle_o, oracle_f, oracle_e = _md_dense_cofactor_eval(
            coeffs, up, dn, C, C, H0, E_nn, modes, signs, Phi_up, Phi_dn
        )
        errors = (overlap=abs(overlap - oracle_o),
            force=maximum(abs, transpose(model.B) * grid - oracle_f), energy=abs(energy - oracle_e))
        @test ok
        @test all(<(1e-10), errors)
        @info "THC small-reference cofactor parity" errors
    end

    @testset "THC molecular trajectories and backend routing" begin
        md = Opath.Core
        opts = (; n_walkers=12, n_equil=10, n_blocks=3, steps_per_block=10, seed=108)
        for system in ("H2_r250_ccpvdz", "H2O_200_sto3g")
            input = read_fcidump(joinpath(MD_FCIDUMP_DIR, "$(system).fcidump"))
            factor = build_shared_pair_lrfep_factor(input.ham)
            dense = md_afqmc_fn(factor, input.n_up, input.n_dn; backend=:dense, n_dets=12, opts...)
            thc = md_afqmc_fn(factor, input.n_up, input.n_dn; backend=:thc, n_dets=12, opts...)
            err = abs(thc.energy - dense.energy)
            @test err <= max(1e-10, hypot(dense.energy_se, thc.energy_se))
            @test abs(thc.trial_energy - dense.trial_energy) < 1e-10
            @test (thc.n_killed, thc.n_clipped) == (dense.n_killed, dense.n_clipped)
            @test keys(thc) == keys(dense)
            @info "THC seeded molecular trajectory" system err dense_se=dense.energy_se thc_se=thc.energy_se dense_seconds=dense.elapsed_sec thc_seconds=thc.elapsed_sec
            @test_throws ArgumentError md_afqmc_fn(input.ham, input.n_up, input.n_dn; backend=:thc, opts...)
        end
        rng = Xoshiro(301)
        fac = _md_signed_factor(rng, 48)
        C = Matrix{Float64}(I, 48, 48)
        trial = (; coeffs=[0.9, -0.3], up_occ_lists=[[1], [2]], dn_occ_lists=[[1], [2]],
            C_mo_up=C, hf=(C_up=C, C_dn=C))
        @test md._md_resolve_backend(fac, :auto) === :thc
        @test md._md_resolve_backend(_md_signed_factor(rng, 47), :auto) === :dense
        no_channels = OrbitalLRFEPFactor(48, fac.R_piv, fac.R_eff, fac.H1_raw, fac.H1_eff,
            fac.E_nn, fac.pivots, zeros(fac.R_eff, 0), zeros(fac.R_eff, 0), nothing, nothing)
        @test md._md_resolve_backend(no_channels, :auto) === :dense
        @test_throws ArgumentError md_afqmc_fn(fac, 1, 1; trial, backend=:invalid, opts...)
        auto = md_afqmc_fn(fac, 1, 1; trial, opts...)
        thc = md_afqmc_fn(fac, 1, 1; trial, backend=:thc, threaded=false, opts...)
        @test auto.energy == thc.energy
        @test auto.energy_se == thc.energy_se

        polarized_trial = merge(trial, (; dn_occ_lists=[Int[], Int[]]))
        polarized_dense = md_afqmc_fn(fac, 1, 0; trial=polarized_trial, backend=:dense, opts...)
        polarized_thc_adaptive = md_afqmc_fn(fac, 1, 0; trial=polarized_trial, backend=:thc, thc_propagator=:adaptive, opts...)
        polarized_thc = md_afqmc_fn(fac, 1, 0; trial=polarized_trial, backend=:thc, opts...)
        @test abs(polarized_thc_adaptive.energy - polarized_dense.energy) < 1e-10
        @test abs(polarized_thc.energy - polarized_dense.energy) < 1e-7
        no_channels_result = md_afqmc_fn(no_channels, 1, 0; trial=polarized_trial, backend=:thc, opts...)
        @test isfinite(no_channels_result.energy) && iszero(no_channels_result.energy_se)
    end

    @testset "Orbital rotation and active-space selection" begin
        r = read_fcidump(joinpath(MD_FCIDUMP_DIR, "H2_r250_ccpvdz.fcidump"))
        ham, M = r.ham, r.ham.M
        hf = lrfep_saddle_hf(ham, 1, 1)
        U = Matrix{Float64}(I, M, M)
        c, s = cos(0.29), sin(0.29)
        U[[1, M], [1, M]] = [c -s; s c]
        opts = (; hf, active_orbitals=1:M, n_dets=M^2, coeff_tol=0.0)
        full = md_trial_fn(ham, 1, 1; opts...)
        rotated = md_trial_fn(ham, 1, 1; orbital_rotation=U, opts...)
        @test abs(rotated.E_casci - full.E_casci) < 1e-11
        @test isapprox(rotated.C_mo_up, hf.C_up * U; atol=1e-12)
        @test isapprox(rotated.hf.C_dn, hf.C_dn * U; atol=1e-12)
        @test_throws ArgumentError md_trial_fn(ham, 1, 1; hf, orbital_rotation=U[1:end-1, :])
        @test_throws ArgumentError md_trial_fn(ham, 1, 1; hf, orbital_rotation=2U)
        @test_throws ArgumentError md_afqmc_fn(ham, 1, 1; trial=full, orbital_rotation=U)
        afqmc_opts = (; n_walkers=8, n_equil=2, n_blocks=2, steps_per_block=4, measure_every=2, seed=55)
        full_projected = md_afqmc_fn(ham, 1, 1; trial=rotated, afqmc_opts...)
        @test abs(full_projected.energy - full.E_casci) < 1e-11

        # The leading natural orbitals from full CASCI define a different two-orbital subspace.
        H0, E_nn, modes, signs = Opath.Core._fs_extract_modes(ham)
        density, _ = Opath.Core._md_trial_rdm_and_energy(
            full.coeffs, full.up_occ_lists, full.dn_occ_lists, full.C_mo_up, full.C_mo_up, H0, E_nn, modes, signs
        )
        natural = eigen(Symmetric(density)).vectors[:, end:-1:1]
        U_natural = transpose(hf.C_up) * natural
        active = 1:2
        canonical_cas = md_trial_fn(ham, 1, 1; hf, active_orbitals=active)
        natural_cas = md_trial_fn(ham, 1, 1; hf, active_orbitals=active, orbital_rotation=U_natural)
        @test natural_cas.E_casci < canonical_cas.E_casci - 1e-4
        projected = md_afqmc_fn(ham, 1, 1; hf, active_orbitals=active, orbital_rotation=U_natural,
            afqmc_opts...)
        @test abs(projected.E_casci - natural_cas.E_casci) < 1e-11
        if get(ENV, "OPATH_MULTIDET_BENCHMARK", "0") == "1"
            println((; full_space_delta=abs(full_projected.energy - full.E_casci),
                canonical_casci=canonical_cas.E_casci, rotated_casci=natural_cas.E_casci))
        end
    end

    @testset "Edge cases: k=0, n_dets=1 vs single-det, user-supplied trial, open-shell" begin
        # Non-interacting Hamiltonian (k = 0)
        H0 = [-1.2 0.15 0.0; 0.15 -0.4 0.05; 0.0 0.05 0.5]
        ham0 = ISDFHamiltonian(3, H0, Float64[], Matrix{Float64}[], 0.35, Int[], 0.0, 0)
        hf0 = lrfep_saddle_hf(ham0, 1, 1)
        md0 = md_afqmc_fn(ham0, 1, 1; n_dets=4, dt=0.01, n_walkers=16, n_equil=20, n_blocks=4, steps_per_block=10)
        @test isapprox(md0.energy, hf0.energy; atol=1e-10)
        @test md0.energy_se == 0.0

        # Single-det (n_dets = 1) vs lrfep_phaseless_afqmc parity on H2O_200_sto3g & H2_r250_ccpvdz
        for sys in ("H2O_200_sto3g", "H2_r250_ccpvdz")
            r = read_fcidump(joinpath(MD_FCIDUMP_DIR, "$(sys).fcidump"))
            fac = build_orbital_lrfep_factor(r.ham; representation=:auto)
            hf = lrfep_saddle_hf(fac, r.n_up, r.n_dn)
            ph1 = lrfep_phaseless_afqmc(
                fac, r.n_up, r.n_dn; trial_hf=hf,
                dt=0.01, n_walkers=64, n_equil=80, n_blocks=10, steps_per_block=25, seed=21
            )
            md1 = md_afqmc_fn(
                fac, r.n_up, r.n_dn; hf=hf, n_dets=1,
                dt=0.01, n_walkers=64, n_equil=80, n_blocks=10, steps_per_block=25, seed=21
            )
            @test md1.n_dets == 1
            @test isapprox(md1.trial_energy, hf.energy; atol=1e-11)
            @test isapprox(md1.energy, ph1.energy; atol=1e-10)
            @test isapprox(md1.energy_se, ph1.energy_se; atol=1e-10)
        end

        # User-supplied 3-tuple and NamedTuple trial + open-shell (n_up != n_dn)
        r_h2 = read_fcidump(joinpath(MD_FCIDUMP_DIR, "H2_r250_ccpvdz.fcidump"))
        fci_h2 = solve_fci_isdf(r_h2.ham, 1, 1).energy
        t_h2 = md_trial_fn(r_h2.ham, 1, 1; n_dets=8)
        res_tuple = md_afqmc_fn(
            r_h2.ham, 1, 1;
            trial=(t_h2.coeffs, t_h2.up_occ_lists, t_h2.dn_occ_lists),
            dt=0.01, n_walkers=64, n_equil=80, n_blocks=10, steps_per_block=25, seed=7
        )
        @test res_tuple.n_dets == length(t_h2.coeffs)
        @test abs(res_tuple.energy - fci_h2) < 3.0e-3

        res_os = md_afqmc_fn(
            r_h2.ham, 2, 1; n_dets=8,
            dt=0.01, n_walkers=32, n_equil=50, n_blocks=6, steps_per_block=20, seed=5
        )
        fci_os = solve_fci_isdf(r_h2.ham, 2, 1).energy
        @test abs(res_os.energy - fci_os) < 5.0e-3
    end

    @testset "Multireference stretched-bond benchmarks vs FCI" begin
        # (b) H2_r250_ccpvdz: FCI = -1.003129 Ha (single-det error ~ +53 mHa)
        r_h2 = read_fcidump(joinpath(MD_FCIDUMP_DIR, "H2_r250_ccpvdz.fcidump"))
        fci_h2 = -1.003129251228
        ph1_h2 = md_afqmc_fn(r_h2.ham, r_h2.n_up, r_h2.n_dn; n_dets=1, seed=42)
        phm_h2 = md_afqmc_fn(r_h2.ham, r_h2.n_up, r_h2.n_dn; n_dets=32, seed=42)
        @test ph1_h2.energy - fci_h2 > 0.040
        @test abs(phm_h2.energy - fci_h2) < 0.002
        @test phm_h2.avg_cos > 0.99

        # (c) H2O_200_sto3g: FCI = -74.771921 Ha (single-det error ~ +118 mHa)
        r_h2o = read_fcidump(joinpath(MD_FCIDUMP_DIR, "H2O_200_sto3g.fcidump"))
        fci_h2o = -74.771920522484
        ph1_h2o = md_afqmc_fn(r_h2o.ham, r_h2o.n_up, r_h2o.n_dn; n_dets=1, seed=42)
        phm_h2o = md_afqmc_fn(r_h2o.ham, r_h2o.n_up, r_h2o.n_dn; n_dets=32, seed=42)
        # Check that the improvement exceeds the block noise. The raw
        # single-trial bias varies with the trajectory and BLAS implementation.
        improvement = abs(ph1_h2o.energy - fci_h2o) - abs(phm_h2o.energy - fci_h2o)
        @test improvement > 3 * (ph1_h2o.energy_se + phm_h2o.energy_se)
        @test abs(phm_h2o.energy - fci_h2o) < 0.003
        @test phm_h2o.avg_cos > 0.99

        # (d) N2_str_cas66: FCI = -108.741134 Ha (single-det error ~ +143 mHa)
        r_n2 = read_fcidump(joinpath(MD_FCIDUMP_DIR, "N2_str_cas66.fcidump"))
        fci_n2 = -108.741133569668
        ph1_n2 = md_afqmc_fn(r_n2.ham, r_n2.n_up, r_n2.n_dn; n_dets=1, seed=42)
        phm_n2 = md_afqmc_fn(r_n2.ham, r_n2.n_up, r_n2.n_dn; n_dets=32, seed=42)
        @test ph1_n2.energy - fci_n2 > 0.110
        @test abs(phm_n2.energy - fci_n2) < 0.010
        @test phm_n2.avg_cos > 0.98
    end
end

if get(ENV, "OPATH_MULTIDET_BENCHMARK", "0") == "1"
    let (ham, trial) = _md_synthetic_case(40, 180, 6, 24)
        run_md_benchmark() = md_afqmc_fn(ham, 6, 6; trial, n_walkers=24,
            n_equil=5, n_blocks=2, steps_per_block=10, seed=55)
        run_md_benchmark()
        runs = [run_md_benchmark() for _ in 1:3]
        println((; M=40, k=180, n_up=6, n_dn=6, n_dets=24, n_walkers=24,
            seconds=getproperty.(runs, :elapsed_sec), energy=first(runs).energy,
            julia_threads=Threads.nthreads(), blas_threads=BLAS.get_num_threads()))
    end
end
