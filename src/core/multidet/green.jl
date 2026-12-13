# Allocate walker scratch space and accumulate the mixed Green matrix.

function _md_ref_lu_and_theta!(
    O_mat::Matrix{ComplexF64},
    eye_mat::Matrix{ComplexF64},
    Phi::Matrix{ComplexF64},
    tilde_Phi::Matrix{ComplexF64},
    C_mo::Matrix{Float64},
    occ0::Vector{Int},
    tilde_Theta::Matrix{ComplexF64},
    Theta0::Matrix{ComplexF64},
)::Tuple{ComplexF64,Bool}
    n_occ = length(occ0)
    n_occ == 0 && return one(ComplexF64), true
    mul!(tilde_Phi, transpose(C_mo), Phi)
    phi_scale = maximum(abs, tilde_Phi)
    (isfinite(phi_scale) && phi_scale > 0.0) || return zero(ComplexF64), false
    @inbounds for j in 1:n_occ, i in 1:n_occ
        O_mat[i, j] = tilde_Phi[occ0[i], j]
    end
    F = lu!(O_mat; check=false)
    issuccess(F) || return zero(ComplexF64), false
    det_val = one(ComplexF64)
    min_d = Inf
    max_d = 0.0
    @inbounds for i in 1:n_occ
        # lu! leaves the diagonal of U in the factorization buffer.
        uii = O_mat[i, i]
        au = abs(uii)
        au < min_d && (min_d = au)
        au > max_d && (max_d = au)
        det_val *= uii
        F.ipiv[i] != i && (det_val = -det_val)
    end
    if !(isfinite(det_val) && abs(det_val) > 1.0e-300 && max_d > 0.0 && min_d > 1.0e-8 * phi_scale)
        return zero(ComplexF64), false
    end
    fill!(eye_mat, zero(ComplexF64))
    @inbounds for i in 1:n_occ
        eye_mat[i, i] = one(ComplexF64)
    end
    ldiv!(F, eye_mat)
    mul!(tilde_Theta, tilde_Phi, eye_mat)
    mul!(Theta0, Phi, eye_mat)
    return det_val, true
end

function _md_build_scratch(ref::_MDWickRef, M::Int, k::Int, n_up::Int, n_dn::Int; same_walker::Bool=false)
    U_up = length(ref.uniq_up)
    U_dn = length(ref.uniq_dn)
    V_u = length(ref.vir_pool_up)
    H_u = length(ref.hole_pool_up)
    V_d = length(ref.vir_pool_dn)
    H_d = length(ref.hole_pool_dn)

    shared_vir = same_walker && ref.vir_pool_up == ref.vir_pool_dn
    shared_holes = same_walker && ref.hole_pool_up == ref.hole_pool_dn
    shared_active = shared_vir && shared_holes
    shared_excitations = shared_active && U_up == U_dn &&
        all(eachindex(ref.uniq_up)) do u
            up, dn = ref.uniq_up[u], ref.uniq_dn[u]
            up.hole_pos == dn.hole_pos && up.part_orb == dn.part_orb
        end

    adj_up = [Matrix{ComplexF64}(undef, ex.rank, ex.rank) for ex in ref.uniq_up]
    svd_up = Union{Nothing,_MDSVDData}[ex.rank >= 4 ? _md_make_svd_data(ex.rank) : nothing for ex in ref.uniq_up]
    adj_dn = shared_excitations ? adj_up : [Matrix{ComplexF64}(undef, ex.rank, ex.rank) for ex in ref.uniq_dn]
    svd_dn = shared_excitations ? svd_up :
        Union{Nothing,_MDSVDData}[ex.rank >= 4 ? _md_make_svd_data(ex.rank) : nothing for ex in ref.uniq_dn]

    tilde_Theta_up = Matrix{ComplexF64}(undef, M, n_up)
    Theta0_up = Matrix{ComplexF64}(undef, M, n_up)
    det_up = Vector{ComplexF64}(undef, U_up)
    U_vir_up = Matrix{ComplexF64}(undef, V_u, M)
    V_occ_up = Matrix{ComplexF64}(undef, M, H_u)
    F_0_up = Matrix{ComplexF64}(undef, k * n_up, n_up)
    F_vir_up = Matrix{ComplexF64}(undef, k * V_u, n_up)
    Theta_vir_up = Matrix{ComplexF64}(undef, V_u, n_up)
    Y_up = Matrix{ComplexF64}(undef, V_u, n_up)
    A_act_up = Matrix{ComplexF64}(undef, V_u, H_u)
    K_act_up = Matrix{ComplexF64}(undef, V_u, H_u)
    s1_up = Vector{ComplexF64}(undef, U_up)
    d2_up = Vector{ComplexF64}(undef, U_up)
    return (;
        same_walker, shared_vir, shared_holes, shared_active, shared_excitations,
        tilde_Phi_up=Matrix{ComplexF64}(undef, M, n_up),
        tilde_Phi_dn=same_walker ? nothing : Matrix{ComplexF64}(undef, M, n_dn),
        O_up=Matrix{ComplexF64}(undef, n_up, n_up),
        O_dn=same_walker ? nothing : Matrix{ComplexF64}(undef, n_dn, n_dn),
        eye_up=Matrix{ComplexF64}(undef, n_up, n_up),
        eye_dn=same_walker ? nothing : Matrix{ComplexF64}(undef, n_dn, n_dn),
        tilde_Theta_up,
        tilde_Theta_dn=same_walker ? tilde_Theta_up : Matrix{ComplexF64}(undef, M, n_dn),
        Theta0_up,
        Theta0_dn=same_walker ? Theta0_up : Matrix{ComplexF64}(undef, M, n_dn),
        det_up,
        det_dn=shared_excitations ? det_up : Vector{ComplexF64}(undef, U_dn),
        adj_up,
        adj_dn,
        svd_up,
        svd_dn,
        P_up=Matrix{ComplexF64}(undef, V_u, H_u),
        P_dn=Matrix{ComplexF64}(undef, V_d, H_d),
        U_vir_up,
        U_vir_dn=shared_vir ? U_vir_up : Matrix{ComplexF64}(undef, V_d, M),
        V_occ_up,
        V_occ_dn=shared_holes ? V_occ_up : Matrix{ComplexF64}(undef, M, H_d),
        tmp_VH_up=Matrix{ComplexF64}(undef, H_u, M),
        tmp_VH_dn=Matrix{ComplexF64}(undef, H_d, M),
        G_mix_up=Matrix{ComplexF64}(undef, M, M),
        G_mix_dn=Matrix{ComplexF64}(undef, M, M),
        G_tot_vec=Vector{ComplexF64}(undef, M * M),
        z=Vector{Float64}(undef, k),
        V_mat=Matrix{ComplexF64}(undef, M, M),
        t1_up=Matrix{ComplexF64}(undef, M, n_up),
        t2_up=Matrix{ComplexF64}(undef, M, n_up),
        acc_up=Matrix{ComplexF64}(undef, M, n_up),
        t1_dn=same_walker ? nothing : Matrix{ComplexF64}(undef, M, n_dn),
        t2_dn=same_walker ? nothing : Matrix{ComplexF64}(undef, M, n_dn),
        acc_dn=same_walker ? nothing : Matrix{ComplexF64}(undef, M, n_dn),
        F_0_up,
        F_0_dn=same_walker ? F_0_up : Matrix{ComplexF64}(undef, k * n_dn, n_dn),
        F_vir_up,
        F_vir_dn=shared_vir ? F_vir_up : Matrix{ComplexF64}(undef, k * V_d, n_dn),
        Theta_vir_up,
        Theta_vir_dn=shared_vir ? Theta_vir_up : Matrix{ComplexF64}(undef, V_d, n_dn),
        Y_up,
        Y_dn=shared_vir ? Y_up : Matrix{ComplexF64}(undef, V_d, n_dn),
        A_act_up,
        K_act_up,
        A_act_dn=shared_active ? A_act_up : Matrix{ComplexF64}(undef, V_d, H_d),
        K_act_dn=shared_active ? K_act_up : Matrix{ComplexF64}(undef, V_d, H_d),
        B1_holes_up=Matrix{ComplexF64}(undef, n_up, H_u),
        B1_holes_dn=shared_active ? nothing : Matrix{ComplexF64}(undef, n_dn, H_d),
        s1_up,
        d2_up,
        s1_dn=shared_excitations ? s1_up : Vector{ComplexF64}(undef, U_dn),
        d2_dn=shared_excitations ? d2_up : Vector{ComplexF64}(undef, U_dn),
    )
end

function _md_eval_green_and_overlap!(
    ref::_MDWickRef,
    scr,
    C_mo_up::Matrix{Float64},
    C_mo_dn::Matrix{Float64},
    Phi_up::Matrix{ComplexF64},
    Phi_dn::Matrix{ComplexF64};
    compute_green::Bool=true,
)::Tuple{ComplexF64,ComplexF64,Bool}
    n_up = length(ref.occ0_up)
    n_dn = length(ref.occ0_dn)

    det0_u, ok_u = _md_ref_lu_and_theta!(
        scr.O_up, scr.eye_up, Phi_up, scr.tilde_Phi_up, C_mo_up, ref.occ0_up, scr.tilde_Theta_up, scr.Theta0_up
    )
    ok_u || return zero(ComplexF64), zero(ComplexF64), false

    det0_d = det0_u
    if !scr.same_walker
        det0_d, ok_d = _md_ref_lu_and_theta!(
            scr.O_dn, scr.eye_dn, Phi_dn, scr.tilde_Phi_dn, C_mo_dn, ref.occ0_dn, scr.tilde_Theta_dn, scr.Theta0_dn
        )
        ok_d || return zero(ComplexF64), zero(ComplexF64), false
    end

    O_0 = det0_u * det0_d
    (isfinite(O_0) && abs(O_0) > 1.0e-300) || return zero(ComplexF64), zero(ComplexF64), false

    _md_det_and_adj!(scr.det_up, scr.adj_up, scr.svd_up, ref.uniq_up, scr.tilde_Theta_up)
    if !scr.shared_excitations
        _md_det_and_adj!(scr.det_dn, scr.adj_dn, scr.svd_dn, ref.uniq_dn, scr.tilde_Theta_dn)
    end

    W_rel = zero(ComplexF64)
    @inbounds for I in eachindex(ref.c_eff)
        W_rel += ref.c_eff[I] * scr.det_up[ref.u_id[I]] * scr.det_dn[ref.d_id[I]]
    end
    O_tot = O_0 * W_rel
    if !(isfinite(O_tot) && abs(O_tot) > 1.0e-300 && abs(W_rel) > 1.0e-300)
        return zero(ComplexF64), zero(ComplexF64), true
    end
    compute_green || return O_tot, W_rel, true

    fill!(scr.P_up, zero(ComplexF64))
    fill!(scr.P_dn, zero(ComplexF64))
    V_u = length(ref.vir_pool_up)
    V_d = length(ref.vir_pool_dn)

    @inbounds for I in eachindex(ref.c_eff)
        ce = ref.c_eff[I]
        ex_u = ref.uniq_up[ref.u_id[I]]
        ex_d = ref.uniq_dn[ref.d_id[I]]
        if ex_u.rank > 0 && V_u > 0
            fac_u = ce * scr.det_dn[ref.d_id[I]]
            adj_u = scr.adj_up[ref.u_id[I]]
            r = ex_u.rank
            for m in 1:r
                hm = ex_u.hole_pool_idx[m]
                for n in 1:r
                    scr.P_up[ex_u.part_pool_idx[n], hm] += fac_u * adj_u[m, n]
                end
            end
        end
        if ex_d.rank > 0 && V_d > 0
            fac_d = ce * scr.det_up[ref.u_id[I]]
            adj_d = scr.adj_dn[ref.d_id[I]]
            r = ex_d.rank
            for m in 1:r
                hm = ex_d.hole_pool_idx[m]
                for n in 1:r
                    scr.P_dn[ex_d.part_pool_idx[n], hm] += fac_d * adj_d[m, n]
                end
            end
        end
    end

    # Build mixed Green matrices G_mix_up and G_mix_dn in AO basis
    invW = inv(W_rel)
    if n_up > 0
        mul!(scr.G_mix_up, scr.Theta0_up, transpose(ref.C_0_up))
        scr.same_walker && copyto!(scr.G_mix_dn, scr.G_mix_up)
        if V_u > 0
            @inbounds for k in 1:n_up, a in 1:V_u
                scr.Theta_vir_up[a, k] = scr.tilde_Theta_up[ref.vir_pool_up[a], k]
            end
            # U_vir_up = C_vir_up' - Theta_vir_up * C_0_up'
            mul!(scr.U_vir_up, scr.Theta_vir_up, transpose(ref.C_0_up))
            @inbounds for p in axes(scr.U_vir_up, 2), a in 1:V_u
                scr.U_vir_up[a, p] = ref.C_vir_up[p, a] - scr.U_vir_up[a, p]
            end
            @inbounds for h in eachindex(ref.hole_pool_up), p in axes(scr.V_occ_up, 1)
                scr.V_occ_up[p, h] = scr.Theta0_up[p, ref.hole_pool_up[h]]
            end
            mul!(scr.tmp_VH_up, transpose(scr.P_up), scr.U_vir_up)
            mul!(scr.G_mix_up, scr.V_occ_up, scr.tmp_VH_up, invW, one(ComplexF64))
        end
    else
        fill!(scr.G_mix_up, zero(ComplexF64))
    end

    if n_dn > 0
        scr.same_walker || mul!(scr.G_mix_dn, scr.Theta0_dn, transpose(ref.C_0_dn))
        if V_d > 0
            if !scr.shared_vir
                @inbounds for k in 1:n_dn, a in 1:V_d
                    scr.Theta_vir_dn[a, k] = scr.tilde_Theta_dn[ref.vir_pool_dn[a], k]
                end
                mul!(scr.U_vir_dn, scr.Theta_vir_dn, transpose(ref.C_0_dn))
                @inbounds for p in axes(scr.U_vir_dn, 2), a in 1:V_d
                    scr.U_vir_dn[a, p] = ref.C_vir_dn[p, a] - scr.U_vir_dn[a, p]
                end
            end
            if !scr.shared_holes
                @inbounds for h in eachindex(ref.hole_pool_dn), p in axes(scr.V_occ_dn, 1)
                    scr.V_occ_dn[p, h] = scr.Theta0_dn[p, ref.hole_pool_dn[h]]
                end
            end
            mul!(scr.tmp_VH_dn, transpose(scr.P_dn), scr.U_vir_dn)
            mul!(scr.G_mix_dn, scr.V_occ_dn, scr.tmp_VH_dn, invW, one(ComplexF64))
        end
    else
        fill!(scr.G_mix_dn, zero(ComplexF64))
    end

    @inbounds for idx in eachindex(scr.G_tot_vec)
        scr.G_tot_vec[idx] = scr.G_mix_up[idx] + scr.G_mix_dn[idx]
    end
    return O_tot, W_rel, true
end
