function _sp_build_mo_excitation_L(P_mo::Matrix{Float64}, occ_idx::UnitRange{Int}, vir_idx::UnitRange{Int},
    eps::Vector{Float64}, B_all::Matrix{Float64})
    no, nv = length(occ_idx), length(vir_idx)
    R = size(P_mo, 2)
    k = size(B_all, 2)
    n_ov = no * nv
    L = Matrix{Float64}(undef, n_ov, k)
    deltas = Vector{Float64}(undef, n_ov)
    D = Matrix{Float64}(undef, nv, R)
    row = 0
    @inbounds for i in occ_idx
        ei = eps[i]
        for mu in 1:R, (b, a) in enumerate(vir_idx)
            D[b, mu] = P_mo[i, mu] * P_mo[a, mu]
        end
        mul!(view(L, (row + 1):(row + nv), :), D, B_all)
        for (b, a) in enumerate(vir_idx)
            deltas[row + b] = eps[a] - ei
        end
        row += nv
    end
    return L, deltas
end

function _sp_build_mo_excitation_L_isdf(C_mo::Matrix{Float64}, occ_idx::UnitRange{Int}, vir_idx::UnitRange{Int},
    eps::Vector{Float64}, modes::Vector{Matrix{Float64}})
    no, nv = length(occ_idx), length(vir_idx)
    k = length(modes)
    n_ov = no * nv
    L = Matrix{Float64}(undef, n_ov, k)
    deltas = Vector{Float64}(undef, n_ov)
    _sp_transform_isdf_ov(C_mo, occ_idx, vir_idx, modes) do vo, g
        copyto!(L, (g - 1) * n_ov + 1, vo, 1, n_ov)
    end
    row = 0
    @inbounds for i in occ_idx
        ei = eps[i]
        for (b, a) in enumerate(vir_idx)
            deltas[row + b] = eps[a] - ei
        end
        row += nv
    end
    return L, deltas
end

function _sp_ft_spin_pair_blocks(P_mo::Matrix{Float64}, B_all::Matrix{Float64})
    M, R = size(P_mo)
    k = size(B_all, 2)
    n_pairs = M * (M - 1) ÷ 2
    L_off = Matrix{Float64}(undef, n_pairs, k)
    L_diag = Matrix{Float64}(undef, M, k)
    D_off = Matrix{Float64}(undef, n_pairs, R)
    row = 0
    @inbounds for q in 2:M, p in 1:(q - 1)
        row += 1
        for mu in 1:R
            D_off[row, mu] = P_mo[p, mu] * P_mo[q, mu]
        end
    end
    mul!(L_off, D_off, B_all)
    D_diag = Matrix{Float64}(undef, M, R)
    @inbounds for mu in 1:R, p in 1:M
        D_diag[p, mu] = P_mo[p, mu] * P_mo[p, mu]
    end
    mul!(L_diag, D_diag, B_all)
    return L_off, L_diag
end

"""
    lrfep_active_space_factor(factor_or_ham, hf, active_idx; core_idx=1:0, compress=true) -> OrbitalLRFEPFactor

Rotate `factor_or_ham` into the HF MO basis (`hf.C_up`), contract doubly occupied
`core_idx` orbitals exactly into the scalar and effective active one-body Hamiltonian,
and return an exact `OrbitalLRFEPFactor` on `active_idx`. When `compress=true` and
`length(active_idx) <= 16`, reduces the active two-body channels cleanly.
"""
function lrfep_active_space_factor(
    factor_or_ham::Union{OrbitalLRFEPFactor,ISDFHamiltonian}, hf,
    active_idx::AbstractVector{Int};
    core_idx::AbstractVector{Int}=Int[],
    compress::Bool=true,
)::OrbitalLRFEPFactor
    M = factor_or_ham.M
    allunique(core_idx) || throw(ArgumentError("core_idx contains duplicate indices"))
    allunique(active_idx) || throw(ArgumentError("active_idx contains duplicate indices"))
    all(i -> 1 <= i <= M, core_idx) || throw(ArgumentError("core_idx out of bounds"))
    all(i -> 1 <= i <= M, active_idx) || throw(ArgumentError("active_idx out of bounds"))
    isempty(intersect(core_idx, active_idx)) || throw(ArgumentError("core_idx and active_idx must be disjoint"))
    M_act = length(active_idx)
    M_act >= 1 || throw(ArgumentError("active_idx must be nonempty"))

    U = hf.C_up
    if factor_or_ham isa ISDFHamiltonian
        isdf_data = _sp_extract_isdf_modes(factor_or_ham)
        H0_mo = transpose(U) * isdf_data.H0 * U
        H0_mo = 0.5 .* (H0_mo .+ transpose(H0_mo))
        E_nn_act = isdf_data.E_nn
        H1_act = Matrix(H0_mo[active_idx, active_idx])
        if isempty(isdf_data.modes)
            for c in core_idx
                E_nn_act += 2.0 * H0_mo[c, c]
            end
            return OrbitalLRFEPFactor(M_act, 0, 0, H1_act, copy(H1_act), E_nn_act,
                zeros(M_act, 0), zeros(0, 0), zeros(0, 0), nothing, nothing)
        end
        for c in core_idx
            E_nn_act += 2.0 * H0_mo[c, c]
        end
        U_core = Matrix(view(U, :, core_idx))
        U_act = Matrix(view(U, :, active_idx))
        has_core = !isempty(core_idx)
        lambdas_act = Float64[]
        L_ops_act = Matrix{Float64}[]
        L_mo_c = Matrix{Float64}(undef, length(core_idx), M)
        L_cc = Matrix{Float64}(undef, length(core_idx), length(core_idx))
        L_ca = Matrix{Float64}(undef, length(core_idx), M_act)
        L_mo_a = Matrix{Float64}(undef, M_act, M)
        L_aa = Matrix{Float64}(undef, M_act, M_act)
        for (Lg, s) in zip(isdf_data.modes, isdf_data.signs)
            sg = Float64(s)
            mul!(L_mo_a, transpose(U_act), Lg)
            mul!(L_aa, L_mo_a, U_act)
            _sp_symmetrize!(L_aa)
            if has_core
                mul!(L_mo_c, transpose(U_core), Lg)
                mul!(L_cc, L_mo_c, U_core)
                mul!(L_ca, L_mo_c, U_act)
                tr_cc = 2.0 * tr(L_cc)
                E_nn_act += 0.5 * sg * tr_cc * tr_cc - sg * sum(abs2, L_cc)
                @. H1_act += (sg * tr_cc) * L_aa
                mul!(H1_act, transpose(L_ca), L_ca, -sg, 1.0)
            end
            all(iszero, L_aa) && continue
            push!(lambdas_act, sg)
            push!(L_ops_act, copy(L_aa))
        end
        _sp_symmetrize!(H1_act)
        if compress && M_act <= 16 && !isempty(L_ops_act)
            k_act = length(L_ops_act)
            pairs_act = Matrix{Float64}(undef, M_act^2, k_act)
            signs_vec = Vector{Float64}(undef, k_act)
            for idx in 1:k_act
                copyto!(view(pairs_act, :, idx), vec(L_ops_act[idx]))
                signs_vec[idx] = lambdas_act[idx]
            end
            V_act = (pairs_act .* transpose(signs_vec)) * transpose(pairs_act)
            V_act = 0.5 .* (V_act .+ transpose(V_act))
            spec = eigen(Symmetric(V_act))
            cutoff = 1.0e-12 * max(maximum(abs, spec.values), 1.0)
            lambdas_comp = Float64[]
            L_ops_comp = Matrix{Float64}[]
            for k in eachindex(spec.values)
                v = spec.values[k]
                abs(v) > cutoff || continue
                L = reshape(spec.vectors[:, k], M_act, M_act)
                L = 0.5 .* (L .+ transpose(L))
                push!(lambdas_comp, v)
                push!(L_ops_comp, L)
            end
            ham_act = ISDFHamiltonian(M_act, H1_act, lambdas_comp, L_ops_comp, E_nn_act, Int[], 0.0, length(lambdas_comp))
            return build_shared_pair_lrfep_factor(ham_act)
        end
        ham_act = ISDFHamiltonian(M_act, H1_act, lambdas_act, L_ops_act, E_nn_act, Int[], 0.0, length(lambdas_act))
        return build_shared_pair_lrfep_factor(ham_act)
    end

    factor = factor_or_ham::OrbitalLRFEPFactor
    R = factor.R_eff
    H0 = _sp_bare_one_body(factor)
    H0_mo = transpose(U) * H0 * U
    H0_mo = 0.5 .* (H0_mo .+ transpose(H0_mo))
    P_mo = transpose(U) * factor.pivots

    E_nn_act = factor.E_nn
    H1_act = Matrix(H0_mo[active_idx, active_idx])

    if R == 0
        for c in core_idx
            E_nn_act += 2.0 * H0_mo[c, c]
        end
        return OrbitalLRFEPFactor(M_act, 0, 0, H1_act, copy(H1_act), E_nn_act,
            zeros(M_act, 0), zeros(0, 0), zeros(0, 0), nothing, nothing)
    end

    C_chan = factor.B_pos * transpose(factor.B_pos) - factor.B_neg * transpose(factor.B_neg)
    P_act = Matrix(P_mo[active_idx, :])

    if !isempty(core_idx)
        P_core = view(P_mo, core_idx, :)
        for c in core_idx
            E_nn_act += 2.0 * H0_mo[c, c]
        end
        G_core = transpose(P_core) * P_core
        s_core = [2.0 * G_core[mu, mu] for mu in 1:R]
        Cs = C_chan * s_core
        E_nn_act += 0.5 * dot(s_core, Cs) - sum(G_core .* (C_chan .* G_core))
        H1_act .+= (P_act .* transpose(Cs)) * transpose(P_act) .-
                   P_act * (C_chan .* G_core) * transpose(P_act)
        H1_act .= 0.5 .* (H1_act .+ transpose(H1_act))
    end

    if compress && M_act <= 16 && R > (M_act * (M_act + 1)) ÷ 2
        # Build exact pair matrix V_act (M_act^2 x M_act^2) and factor cleanly via shared-pair ISDF
        pairs_act = Matrix{Float64}(undef, M_act^2, R)
        @inbounds for mu in 1:R, b in 1:M_act, a in 1:M_act
            pairs_act[a + (b - 1) * M_act, mu] = P_act[a, mu] * P_act[b, mu]
        end
        V_act = pairs_act * C_chan * transpose(pairs_act)
        V_act = 0.5 .* (V_act .+ transpose(V_act))
        spec = eigen(Symmetric(V_act))
        cutoff = 1.0e-12 * max(maximum(abs, spec.values), 1.0)
        lambdas = Float64[]
        L_ops = Matrix{Float64}[]
        for k in eachindex(spec.values)
            v = spec.values[k]
            abs(v) > cutoff || continue
            L = reshape(spec.vectors[:, k], M_act, M_act)
            L = 0.5 .* (L .+ transpose(L))
            push!(lambdas, v)
            push!(L_ops, L)
        end
        ham_act = ISDFHamiltonian(M_act, H1_act, lambdas, L_ops, E_nn_act, Int[], 0.0, length(lambdas))
        return build_shared_pair_lrfep_factor(ham_act)
    else
        # Compute normal-ordering subtraction H1_eff = H1_raw - 0.5 * P_act (C .* (P_act' P_act)) P_act'
        G_act = transpose(P_act) * P_act
        shift = P_act * (C_chan .* G_act) * transpose(P_act)
        H1_eff = H1_act .- 0.5 .* shift
        H1_eff = 0.5 .* (H1_eff .+ transpose(H1_eff))
        return OrbitalLRFEPFactor(M_act, R, R, H1_act, H1_eff, E_nn_act,
            P_act, copy(factor.B_pos), copy(factor.B_neg), nothing, nothing)
    end
end
