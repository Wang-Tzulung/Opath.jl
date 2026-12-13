# Unique spin excitations and the shared reference determinant.

struct _MDSpinExc
    rank::Int
    hole_pos::Vector{Int}      # positions in occ0 (1..n_occ)
    hole_pool_idx::Vector{Int} # indices into hole_pool (1..H_pool)
    part_orb::Vector{Int}      # MO indices (1..M)
    part_pool_idx::Vector{Int} # indices into vir_pool (1..V_pool)
    sgn::Float64
end

struct _MDWickRef
    ref_idx::Int
    occ0_up::Vector{Int}
    occ0_dn::Vector{Int}
    hole_pool_up::Vector{Int}  # sorted positions in 1:n_up
    vir_pool_up::Vector{Int}   # sorted MOs in 1:M \ occ0_up
    hole_pool_dn::Vector{Int}  # sorted positions in 1:n_dn
    vir_pool_dn::Vector{Int}   # sorted MOs in 1:M \ occ0_dn
    uniq_up::Vector{_MDSpinExc}
    uniq_dn::Vector{_MDSpinExc}
    u_id::Vector{Int}
    d_id::Vector{Int}
    c_eff::Vector{Float64}     # coeffs[I] * sgn_up * sgn_dn
    C_0_up::Matrix{Float64}
    C_0_dn::Matrix{Float64}
    C_vir_up::Matrix{Float64}
    C_vir_dn::Matrix{Float64}
    h0_half_0_up::Matrix{ComplexF64}
    h0_half_0_dn::Matrix{ComplexF64}
    L_stack_0_up::Matrix{Float64}
    L_stack_0_dn::Matrix{Float64}
    L_stack_vir_up::Matrix{Float64}
    L_stack_vir_dn::Matrix{Float64}
end

function _md_exc_from_occ(occ0::Vector{Int}, occI::Vector{Int})::Tuple{Vector{Int},Vector{Int},Float64}
    n_occ = length(occ0)
    length(occI) == n_occ || throw(DimensionMismatch("determinant occupation length mismatch"))
    occ0_set = Set(occ0)
    occI_set = Set(occI)
    length(occ0_set) == n_occ || throw(ArgumentError("duplicate orbital in reference occupation list"))
    length(occI_set) == n_occ || throw(ArgumentError("duplicate orbital in determinant occupation list"))

    hole_pos = Int[]
    for (pos, orb) in enumerate(occ0)
        !(orb in occI_set) && push!(hole_pos, pos)
    end
    part_orb = Int[]
    for orb in occI
        !(orb in occ0_set) && push!(part_orb, orb)
    end
    r = length(hole_pos)
    @assert r == length(part_orb)

    perm = copy(occ0)
    for m in 1:r
        perm[hole_pos[m]] = part_orb[m]
    end
    # Count inversions required to map perm into occI
    target_pos = Vector{Int}(undef, n_occ)
    for m in 1:n_occ
        p = findfirst(==(perm[m]), occI)
        p === nothing && throw(ErrorException("internal excitation mapping failure"))
        target_pos[m] = p
    end
    inv_cnt = 0
    @inbounds for i in 1:(n_occ - 1), j in (i + 1):n_occ
        target_pos[i] > target_pos[j] && (inv_cnt += 1)
    end
    sgn = iseven(inv_cnt) ? 1.0 : -1.0
    return hole_pos, part_orb, sgn
end

function _md_build_spin_excitations(occ0::Vector{Int}, occ_lists::Vector{Vector{Int}})
    n_dets = length(occ_lists)
    raw = Vector{Tuple{Vector{Int},Vector{Int},Float64}}(undef, n_dets)
    hole_set = Set{Int}()
    vir_set = Set{Int}()
    for I in 1:n_dets
        hp, po, sgn = _md_exc_from_occ(occ0, occ_lists[I])
        raw[I] = (hp, po, sgn)
        union!(hole_set, hp)
        union!(vir_set, po)
    end
    hole_pool = sort!(collect(hole_set))
    vir_pool = sort!(collect(vir_set))
    hole_map = Dict{Int,Int}(h => idx for (idx, h) in enumerate(hole_pool))
    vir_map = Dict{Int,Int}(v => idx for (idx, v) in enumerate(vir_pool))

    uniq = _MDSpinExc[]
    key_to_uid = Dict{Tuple{Vector{Int},Vector{Int}},Int}()
    det_uid = Vector{Int}(undef, n_dets)
    det_sgn = Vector{Float64}(undef, n_dets)
    for I in 1:n_dets
        hp, po, sgn = raw[I]
        key = (hp, po)
        uid = get(key_to_uid, key, 0)
        if uid == 0
            hp_idx = Int[hole_map[h] for h in hp]
            po_idx = Int[vir_map[v] for v in po]
            push!(uniq, _MDSpinExc(length(hp), hp, hp_idx, po, po_idx, sgn))
            uid = length(uniq)
            key_to_uid[key] = uid
        end
        det_uid[I] = uid
        det_sgn[I] = sgn
    end
    return hole_pool, vir_pool, uniq, det_uid, det_sgn
end

function _md_build_wick_ref(
    ref_idx::Int,
    coeffs::Vector{Float64},
    up_occ_lists::Vector{Vector{Int}},
    dn_occ_lists::Vector{Vector{Int}},
    C_mo_up::Matrix{Float64},
    C_mo_dn::Matrix{Float64},
    H0::Matrix{Float64},
    modes::Vector{Matrix{Float64}},
):: _MDWickRef
    M = size(C_mo_up, 1)
    k = length(modes)
    occ0_up = copy(up_occ_lists[ref_idx])
    occ0_dn = copy(dn_occ_lists[ref_idx])
    n_up = length(occ0_up)
    n_dn = length(occ0_dn)

    hole_pool_up, vir_pool_up, uniq_up, u_id, sgn_u = _md_build_spin_excitations(occ0_up, up_occ_lists)
    hole_pool_dn, vir_pool_dn, uniq_dn, d_id, sgn_d = _md_build_spin_excitations(occ0_dn, dn_occ_lists)
    c_eff = Float64[coeffs[I] * sgn_u[I] * sgn_d[I] for I in eachindex(coeffs)]

    C_0_up = Matrix{Float64}(C_mo_up[:, occ0_up])
    C_0_dn = Matrix{Float64}(C_mo_dn[:, occ0_dn])
    C_vir_up = Matrix{Float64}(C_mo_up[:, vir_pool_up])
    C_vir_dn = Matrix{Float64}(C_mo_dn[:, vir_pool_dn])

    h0_half_0_up = ComplexF64.(transpose(C_0_up) * H0)
    h0_half_0_dn = ComplexF64.(transpose(C_0_dn) * H0)

    V_u = length(vir_pool_up)
    V_d = length(vir_pool_dn)
    L_stack_0_up = Matrix{Float64}(undef, k * n_up, M)
    L_stack_0_dn = Matrix{Float64}(undef, k * n_dn, M)
    L_stack_vir_up = Matrix{Float64}(undef, k * V_u, M)
    L_stack_vir_dn = Matrix{Float64}(undef, k * V_d, M)

    for g in 1:k
        Lg = modes[g]
        if n_up > 0
            copyto!(view(L_stack_0_up, ((g - 1) * n_up + 1):(g * n_up), :), transpose(C_0_up) * Lg)
        end
        if n_dn > 0
            copyto!(view(L_stack_0_dn, ((g - 1) * n_dn + 1):(g * n_dn), :), transpose(C_0_dn) * Lg)
        end
        if V_u > 0
            copyto!(view(L_stack_vir_up, ((g - 1) * V_u + 1):(g * V_u), :), transpose(C_vir_up) * Lg)
        end
        if V_d > 0
            copyto!(view(L_stack_vir_dn, ((g - 1) * V_d + 1):(g * V_d), :), transpose(C_vir_dn) * Lg)
        end
    end

    return _MDWickRef(
        ref_idx, occ0_up, occ0_dn,
        hole_pool_up, vir_pool_up, hole_pool_dn, vir_pool_dn,
        uniq_up, uniq_dn, u_id, d_id, c_eff,
        C_0_up, C_0_dn, C_vir_up, C_vir_dn,
        h0_half_0_up, h0_half_0_dn,
        L_stack_0_up, L_stack_0_dn, L_stack_vir_up, L_stack_vir_dn,
    )
end
