# Local energy contractions and the near-singular reference fallback.

function _md_eval_local_energy(
    ref::_MDWickRef,
    scr,
    E_nn::Float64,
    H0::Matrix{Float64},
    signs::Vector{Int},
    W_rel::ComplexF64,
)::ComplexF64
    e1 = complex(E_nn)
    @inbounds for idx in eachindex(H0)
        e1 += H0[idx] * scr.G_tot_vec[idx]
    end
    k = length(signs)
    k == 0 && return e1

    n_up = length(ref.occ0_up)
    n_dn = length(ref.occ0_dn)
    V_u = length(ref.vir_pool_up)
    H_u = length(ref.hole_pool_up)
    V_d = length(ref.vir_pool_dn)
    H_d = length(ref.hole_pool_dn)

    n_up > 0 && mul!(scr.F_0_up, ref.L_stack_0_up, scr.Theta0_up)
    !scr.same_walker && n_dn > 0 && mul!(scr.F_0_dn, ref.L_stack_0_dn, scr.Theta0_dn)
    V_u > 0 && n_up > 0 && mul!(scr.F_vir_up, ref.L_stack_vir_up, scr.Theta0_up)
    !scr.shared_vir && V_d > 0 && n_dn > 0 && mul!(scr.F_vir_dn, ref.L_stack_vir_dn, scr.Theta0_dn)

    has_multi = length(ref.c_eff) > 1
    e2_num = zero(ComplexF64)
    P_up = scr.P_up
    P_dn = scr.P_dn

    for g in 1:k
        sg = Float64(signs[g])

        # Spin-up B1 traces
        tr_u = zero(ComplexF64)
        tr_u2 = zero(ComplexF64)
        if n_up > 0
            off_u = (g - 1) * n_up
            @inbounds for i in 1:n_up
                tr_u += scr.F_0_up[off_u + i, i]
                for j in 1:n_up
                    tr_u2 += scr.F_0_up[off_u + i, j] * scr.F_0_up[off_u + j, i]
                end
            end
        end

        # Spin-down B1 traces
        tr_d = scr.same_walker ? tr_u : zero(ComplexF64)
        tr_d2 = scr.same_walker ? tr_u2 : zero(ComplexF64)
        if !scr.same_walker && n_dn > 0
            off_d = (g - 1) * n_dn
            @inbounds for i in 1:n_dn
                tr_d += scr.F_0_dn[off_d + i, i]
                for j in 1:n_dn
                    tr_d2 += scr.F_0_dn[off_d + i, j] * scr.F_0_dn[off_d + j, i]
                end
            end
        end

        if !has_multi
            tot = tr_u + tr_d
            e2_num += 0.5 * sg * W_rel * (tot * tot - tr_u2 - tr_d2)
            continue
        end

        # Build Y_up = F_vir_up[g] - Theta_vir_up * B1_up[g], A_act_up, K_act_up
        lin_u = zero(ComplexF64)
        k_lin_u = zero(ComplexF64)
        if V_u > 0 && H_u > 0
            off_vu = (g - 1) * V_u
            off_u = (g - 1) * n_up
            B1u = view(scr.F_0_up, (off_u + 1):(off_u + n_up), 1:n_up)
            Fvu = view(scr.F_vir_up, (off_vu + 1):(off_vu + V_u), 1:n_up)
            mul!(scr.Y_up, scr.Theta_vir_up, B1u)
            @inbounds for j in 1:n_up, a in 1:V_u
                scr.Y_up[a, j] = Fvu[a, j] - scr.Y_up[a, j]
            end
            @inbounds for h in 1:H_u
                hp = ref.hole_pool_up[h]
                for a in 1:V_u
                    scr.A_act_up[a, h] = scr.Y_up[a, hp]
                end
                for j in 1:n_up
                    scr.B1_holes_up[j, h] = B1u[j, hp]
                end
            end
            mul!(scr.K_act_up, scr.Y_up, scr.B1_holes_up, -one(ComplexF64), zero(ComplexF64))
            lin_u = _md_bilinear_sum(P_up, scr.A_act_up)
            k_lin_u = _md_bilinear_sum(P_up, scr.K_act_up)
        end

        lin_d = zero(ComplexF64)
        k_lin_d = zero(ComplexF64)
        if V_d > 0 && H_d > 0
            if !scr.shared_active
                off_d = (g - 1) * n_dn
                B1d = view(scr.F_0_dn, (off_d + 1):(off_d + n_dn), 1:n_dn)
                if !scr.shared_vir
                    off_vd = (g - 1) * V_d
                    Fvd = view(scr.F_vir_dn, (off_vd + 1):(off_vd + V_d), 1:n_dn)
                    mul!(scr.Y_dn, scr.Theta_vir_dn, B1d)
                    @inbounds for j in 1:n_dn, a in 1:V_d
                        scr.Y_dn[a, j] = Fvd[a, j] - scr.Y_dn[a, j]
                    end
                end
                @inbounds for h in 1:H_d
                    hp = ref.hole_pool_dn[h]
                    for a in 1:V_d
                        scr.A_act_dn[a, h] = scr.Y_dn[a, hp]
                    end
                    for j in 1:n_dn
                        scr.B1_holes_dn[j, h] = B1d[j, hp]
                    end
                end
                mul!(scr.K_act_dn, scr.Y_dn, scr.B1_holes_dn, -one(ComplexF64), zero(ComplexF64))
            end
            lin_d = _md_bilinear_sum(P_dn, scr.A_act_dn)
            k_lin_d = _md_bilinear_sum(P_dn, scr.K_act_dn)
        end

        val_g = 0.5 * W_rel * ((tr_u + tr_d)^2 - tr_u2 - tr_d2) +
                (tr_u + tr_d) * (lin_u + lin_d) + k_lin_u + k_lin_d

        # Per-unique excitation terms (s1 for opposite-spin, d2 for same-spin rank >= 2)
        @inbounds for u in eachindex(ref.uniq_up)
            ex = ref.uniq_up[u]
            if ex.rank == 0
                scr.s1_up[u] = zero(ComplexF64)
                scr.d2_up[u] = zero(ComplexF64)
            else
                scr.s1_up[u] = _md_submatrix_bilinear(scr.adj_up[u], scr.A_act_up, ex.part_pool_idx, ex.hole_pool_idx)
                scr.d2_up[u] = ex.rank >= 2 ?
                    _md_second_deriv_det(ex, scr.tilde_Theta_up, scr.A_act_up, scr.svd_up[u]) :
                    zero(ComplexF64)
            end
        end
        if !scr.shared_excitations
            @inbounds for d in eachindex(ref.uniq_dn)
                ex = ref.uniq_dn[d]
                if ex.rank == 0
                    scr.s1_dn[d] = zero(ComplexF64)
                    scr.d2_dn[d] = zero(ComplexF64)
                else
                    scr.s1_dn[d] = _md_submatrix_bilinear(scr.adj_dn[d], scr.A_act_dn, ex.part_pool_idx, ex.hole_pool_idx)
                    scr.d2_dn[d] = ex.rank >= 2 ?
                        _md_second_deriv_det(ex, scr.tilde_Theta_dn, scr.A_act_dn, scr.svd_dn[d]) :
                        zero(ComplexF64)
                end
            end
        end

        @inbounds for I in eachindex(ref.c_eff)
            ce = ref.c_eff[I]
            ui = ref.u_id[I]
            di = ref.d_id[I]
            d2u = scr.d2_up[ui]
            d2d = scr.d2_dn[di]
            s1u = scr.s1_up[ui]
            s1d = scr.s1_dn[di]
            if d2u != 0.0
                val_g += ce * scr.det_dn[di] * d2u
            end
            if d2d != 0.0
                val_g += ce * scr.det_up[ui] * d2d
            end
            if s1u != 0.0 && s1d != 0.0
                val_g += ce * s1u * s1d
            end
        end

        e2_num += sg * val_g
    end

    return e1 + e2_num / W_rel
end

# Fallback when primary reference determinant D_1 is near-singular against Phi
function _md_fallback_eval(
    coeffs::Vector{Float64},
    up_occ_lists::Vector{Vector{Int}},
    dn_occ_lists::Vector{Vector{Int}},
    C_mo_up::Matrix{Float64},
    C_mo_dn::Matrix{Float64},
    H0::Matrix{Float64},
    E_nn::Float64,
    modes::Vector{Matrix{Float64}},
    signs::Vector{Int},
    Phi_up::Matrix{ComplexF64},
    Phi_dn::Matrix{ComplexF64},
    compute_energy::Bool;
    green_out::Union{Nothing,Vector{ComplexF64}}=nothing,
    same_walker::Bool=false,
)
    M = size(H0, 1)
    n_up = size(Phi_up, 2)
    n_dn = size(Phi_dn, 2)
    tPhi_u = transpose(C_mo_up) * Phi_up
    tPhi_d = same_walker ? tPhi_u : transpose(C_mo_dn) * Phi_dn

    best_idx = 0
    best_abs = 0.0
    for idx in eachindex(coeffs)
        du = n_up == 0 ? one(ComplexF64) : det(tPhi_u[up_occ_lists[idx], :])
        dd = n_dn == 0 ? one(ComplexF64) : det(tPhi_d[dn_occ_lists[idx], :])
        score = abs(du * dd)
        if isfinite(score) && score > best_abs
            best_abs = score
            best_idx = idx
        end
    end
    if best_idx == 0 || best_abs <= 1.0e-300
        return zero(ComplexF64), zero(ComplexF64), false
    end

    alt_ref = _md_build_wick_ref(best_idx, coeffs, up_occ_lists, dn_occ_lists, C_mo_up, C_mo_dn, H0, modes)
    alt_shared = same_walker && alt_ref.occ0_up == alt_ref.occ0_dn
    alt_scr = _md_build_scratch(alt_ref, M, length(modes), n_up, n_dn; same_walker=alt_shared)
    O_tot, W_rel, ok = _md_eval_green_and_overlap!(
        alt_ref, alt_scr, C_mo_up, C_mo_dn, Phi_up, Phi_dn; compute_green=compute_energy || green_out !== nothing
    )
    if !ok || abs(O_tot) <= 1.0e-300
        return zero(ComplexF64), zero(ComplexF64), false
    end
    green_out === nothing || copyto!(green_out, alt_scr.G_tot_vec)
    el = compute_energy ? _md_eval_local_energy(alt_ref, alt_scr, E_nn, H0, signs, W_rel) : zero(ComplexF64)
    return O_tot, el, true
end

function _md_trial_rdm_and_energy(
    coeffs::Vector{Float64},
    up_occ_lists::Vector{Vector{Int}},
    dn_occ_lists::Vector{Vector{Int}},
    C_mo_up::Matrix{Float64},
    C_mo_dn::Matrix{Float64},
    H0::Matrix{Float64},
    E_nn::Float64,
    modes::Vector{Matrix{Float64}},
    signs::Vector{Int},
)
    M = size(H0, 1)
    n_up = isempty(up_occ_lists[1]) ? 0 : length(up_occ_lists[1])
    n_dn = isempty(dn_occ_lists[1]) ? 0 : length(dn_occ_lists[1])
    k = length(modes)
    gamma_tot = zeros(Float64, M, M)
    num_e = 0.0
    den_norm = 0.0
    shared_basis = C_mo_up == C_mo_dn
    for J in eachindex(coeffs)
        cj = coeffs[J]
        same_walker = shared_basis && up_occ_lists[J] == dn_occ_lists[J]
        Phi_u = Matrix{ComplexF64}(C_mo_up[:, up_occ_lists[J]])
        Phi_d = same_walker ? Phi_u : Matrix{ComplexF64}(C_mo_dn[:, dn_occ_lists[J]])
        ref_J = _md_build_wick_ref(J, coeffs, up_occ_lists, dn_occ_lists, C_mo_up, C_mo_dn, H0, modes)
        scr_J = _md_build_scratch(ref_J, M, k, n_up, n_dn; same_walker)
        O_J, W_J, ok = _md_eval_green_and_overlap!(ref_J, scr_J, C_mo_up, C_mo_dn, Phi_u, Phi_d)
        if !ok || abs(O_J) <= 1.0e-300
            O_J, el_J, ok_fb = _md_fallback_eval(
                coeffs, up_occ_lists, dn_occ_lists, C_mo_up, C_mo_dn, H0, E_nn, modes, signs,
                Phi_u, Phi_d, true; same_walker
            )
            ok_fb || continue
            # Note fallback gives el_J and O_J; for gamma_tot, use exact single-det fallback when needed
            num_e += cj * real(O_J * el_J)
            den_norm += cj * real(O_J)
        else
            el_J = _md_eval_local_energy(ref_J, scr_J, E_nn, H0, signs, W_J)
            @. gamma_tot += cj * real(O_J * (scr_J.G_mix_up + scr_J.G_mix_dn))
            num_e += cj * real(O_J * el_J)
            den_norm += cj * real(O_J)
        end
    end
    gamma_tot ./= den_norm
    gamma_tot = _isdf_symmetric_average.(gamma_tot, transpose(gamma_tot))
    E_trial = num_e / den_norm
    return gamma_tot, E_trial
end
