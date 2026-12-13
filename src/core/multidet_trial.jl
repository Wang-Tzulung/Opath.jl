"""
    MultiDetTrial

A real CI trial in the Hamiltonian's spatial basis. Store normalized
coefficients, sorted one-based occupations for each spin, and the orbital
basis matrices. `E_casci` records the CI solver energy before any truncation.
"""
struct MultiDetTrial
    coeffs::Vector{Float64}
    up_occ_lists::Vector{Vector{Int}}
    dn_occ_lists::Vector{Vector{Int}}
    C_mo_up::Matrix{Float64}
    C_mo_dn::Matrix{Float64}
    E_casci::Float64
end

# Multi-determinant CASCI trial construction and active-space orbital rotation helpers.

# Multi-determinant CASCI trial construction and phaseless imaginary-time AFQMC
# preserving the signed-mode LRFEP auxiliary-field backbone.
# Uses shared-orbital generalized Wick contractions (reference determinant + exact
# cofactor/adjugate updates with SVD fallback for rank>=4 and dynamic reference
# switching near reference nodes) so overlap, force bias, and mixed local energy
# remain exact and fast for multi-determinant trials.

function _md_factor_to_isdf(fac::OrbitalLRFEPFactor)::ISDFHamiltonian
    H1 = _sp_bare_one_body(fac)
    P = fac.pivots
    lambdas = Float64[]
    L_ops = Matrix{Float64}[]
    for (B, sgn) in ((fac.B_pos, 1.0), (fac.B_neg, -1.0))
        for c in axes(B, 2)
            L = (P .* transpose(view(B, :, c))) * transpose(P)
            L = _isdf_symmetric_average.(L, transpose(L))
            all(iszero, L) && continue
            push!(lambdas, sgn)
            push!(L_ops, L)
        end
    end
    return ISDFHamiltonian(fac.M, H1, lambdas, L_ops, fac.E_nn, Int[], 0.0, length(lambdas))
end

function _md_select_active_space(
    M::Int, n_up::Int, n_dn::Int,
    active_orbitals, core_orbitals,
    n_active_occ, n_active_vir,
)
    n_dbl = min(n_up, n_dn)
    n_top = max(n_up, n_dn)

    if active_orbitals !== nothing
        active_idx = sort!(unique(collect(Int, active_orbitals)))
        all(i -> 1 <= i <= M, active_idx) || throw(ArgumentError("active_orbitals out of bounds 1:$M"))
        isempty(active_idx) && throw(ArgumentError("active_orbitals must be nonempty"))
        core_idx = if core_orbitals === nothing
            [i for i in 1:n_dbl if !(i in active_idx)]
        else
            sort!(unique(collect(Int, core_orbitals)))
        end
        all(i -> 1 <= i <= M, core_idx) || throw(ArgumentError("core_orbitals out of bounds 1:$M"))
        isempty(intersect(core_idx, active_idx)) || throw(ArgumentError("core_orbitals and active_orbitals must be disjoint"))
        n_up_act = n_up - length(core_idx)
        n_dn_act = n_dn - length(core_idx)
        0 <= n_up_act <= length(active_idx) && 0 <= n_dn_act <= length(active_idx) ||
            throw(ArgumentError("active electron count ($n_up_act, $n_dn_act) incompatible with active space size $(length(active_idx))"))
        dim = _isdf_sector_dimension(length(active_idx), n_up_act, n_dn_act)
        dim <= 2500 || throw(ArgumentError("active-space FCI dimension $dim exceeds limit 2500"))
        return active_idx, core_idx, n_up_act, n_dn_act
    end

    if core_orbitals !== nothing
        core_idx = sort!(unique(collect(Int, core_orbitals)))
        all(i -> 1 <= i <= M, core_idx) || throw(ArgumentError("core_orbitals out of bounds 1:$M"))
        n_up_act = n_up - length(core_idx)
        n_dn_act = n_dn - length(core_idx)
        0 <= n_up_act && 0 <= n_dn_act || throw(ArgumentError("too many core orbitals for ($n_up, $n_dn) electrons"))
        rem = setdiff(1:M, core_idx)
        occ_pool = [i for i in rem if i <= n_top]
        vir_pool = [i for i in rem if i > n_top]
        min_occ = max(n_up_act, n_dn_act)
        length(occ_pool) >= min_occ || throw(ArgumentError("not enough non-core occupied orbitals for active electrons"))
        no = n_active_occ === nothing ? max(min_occ, min(3, length(occ_pool))) : clamp(Int(n_active_occ), min_occ, length(occ_pool))
        nv = n_active_vir === nothing ? min(3, length(vir_pool)) : clamp(Int(n_active_vir), 0, length(vir_pool))
        while _isdf_sector_dimension(no + nv, n_up_act, n_dn_act) > 2500
            if nv > 1 && (nv >= no - min_occ || no <= min_occ)
                nv -= 1
            elseif no > min_occ
                no -= 1
            elseif nv > 0
                nv -= 1
            else
                throw(ArgumentError("cannot fit active space within sector dimension <= 2500"))
            end
        end
        active_idx = vcat(occ_pool[(end - no + 1):end], vir_pool[1:nv])
        return active_idx, core_idx, n_up_act, n_dn_act
    end

    singly = collect((n_dbl + 1):n_top)
    n_singly = length(singly)
    vir_avail = M - n_top
    no = n_active_occ === nothing ? min(3, n_dbl) : clamp(Int(n_active_occ), 0, n_dbl)
    nv = n_active_vir === nothing ? min(3, vir_avail) : clamp(Int(n_active_vir), 0, vir_avail)
    if no + n_singly == 0 && n_top > 0
        no = min(1, n_dbl)
    end
    n_up_act = n_up - (n_dbl - no)
    n_dn_act = n_dn - (n_dbl - no)
    while _isdf_sector_dimension(no + n_singly + nv, n_up_act, n_dn_act) > 2500
        if nv > 1 && (nv >= no || no <= 1)
            nv -= 1
        elseif no > 1
            no -= 1
        elseif nv > 0
            nv -= 1
        elseif no > 0
            no -= 1
        else
            throw(ArgumentError("cannot fit active space within sector dimension <= 2500"))
        end
        n_up_act = n_up - (n_dbl - no)
        n_dn_act = n_dn - (n_dbl - no)
    end
    core_idx = collect(1:(n_dbl - no))
    active_idx = vcat(collect((n_dbl - no + 1):n_dbl), singly, collect((n_top + 1):(n_top + nv)))
    isempty(active_idx) && throw(ArgumentError("selected active space is empty"))
    return active_idx, core_idx, n_up_act, n_dn_act
end

function _md_rotate_hf(hf, M::Int, rotation::AbstractMatrix{<:Real})
    size(rotation) == (M, M) || throw(ArgumentError("orbital_rotation must have size ($M, $M)"))
    U = Matrix{Float64}(rotation)
    maximum(abs, transpose(U) * U - I) < 1.0e-8 ||
        throw(ArgumentError("orbital_rotation must be orthogonal"))
    return merge(hf, (; C_up=hf.C_up * U, C_dn=hf.C_dn * U))
end

"""
    lrfep_multidet_trial(ham_or_factor, n_up::Int, n_dn::Int;
                         hf=nothing, orbital_rotation=nothing,
                         active_orbitals=nothing, core_orbitals=nothing,
                         n_active_occ=nothing, n_active_vir=nothing,
                         n_dets=32, coeff_tol=1e-4) -> NamedTuple

Construct a compact CASCI multi-determinant trial wavefunction around the HF HOMO/LUMO
using `lrfep_active_space_factor` and `solve_fci_isdf`. Selects up to `n_dets` leading
Slater determinants with `|c_I| >= coeff_tol`, renormalizes `coeffs`, and returns
`(; coeffs, up_occ_lists, dn_occ_lists, C_mo_up, E_casci, active_idx, core_idx, hf)`.
The CASCI uses a common spatial basis for both spins. An orthogonal
`orbital_rotation` right-multiplies the HF orbitals before selecting the active
space. Active and core indices refer to the resulting column order.
"""
function lrfep_multidet_trial(
    ham_or_factor::Union{OrbitalLRFEPFactor,ISDFHamiltonian}, n_up::Int, n_dn::Int;
    hf=nothing,
    orbital_rotation::Union{Nothing,AbstractMatrix{<:Real}}=nothing,
    active_orbitals=nothing,
    core_orbitals=nothing,
    n_active_occ=nothing,
    n_active_vir=nothing,
    n_dets::Int=32,
    coeff_tol::Real=1.0e-4,
)
    n_dets >= 1 || throw(ArgumentError("n_dets must be >= 1"))
    ctol = _lrfep_nonnegative(coeff_tol, "coeff_tol")
    M = ham_or_factor.M
    _validate_isdf_spin(M, n_up, n_dn)

    hf_use = hf === nothing ? lrfep_saddle_hf(ham_or_factor, n_up, n_dn) : hf
    if orbital_rotation !== nothing
        hf_use = _md_rotate_hf(hf_use, M, orbital_rotation)
    end
    active_idx, core_idx, n_up_act, n_dn_act = _md_select_active_space(
        M, n_up, n_dn, active_orbitals, core_orbitals, n_active_occ, n_active_vir
    )

    fac_act = lrfep_active_space_factor(ham_or_factor, hf_use, active_idx; core_idx=core_idx, compress=true)
    ham_act = _md_factor_to_isdf(fac_act)
    fci_res = solve_fci_isdf(ham_act, n_up_act, n_dn_act)
    E_casci = fci_res.energy
    v = fci_res.vec

    perm = sortperm(v; by=abs, rev=true)
    kept = Int[]
    for idx in perm
        length(kept) >= n_dets && break
        if abs(v[idx]) >= ctol || isempty(kept)
            push!(kept, idx)
        end
    end

    coeffs = Float64[v[idx] for idx in kept]
    nrm = norm(coeffs)
    nrm > 0.0 || throw(ArgumentError("selected trial wavefunction has zero norm"))
    coeffs ./= nrm
    if coeffs[1] < 0.0
        coeffs .*= -1.0
    end

    M_act = length(active_idx)
    up_occ_lists = Vector{Vector{Int}}(undef, length(kept))
    dn_occ_lists = Vector{Vector{Int}}(undef, length(kept))
    for (k, det_idx) in enumerate(kept)
        ma, mb = fci_res.dets[det_idx]
        act_up = _occ_list(ma, M_act)
        act_dn = _occ_list(mb, M_act)
        up_occ_lists[k] = vcat(core_idx, active_idx[act_up])
        dn_occ_lists[k] = vcat(core_idx, active_idx[act_dn])
    end

    C_mo_up = Matrix{Float64}(hf_use.C_up)
    return (; coeffs, up_occ_lists, dn_occ_lists, C_mo_up, E_casci, active_idx, core_idx, hf=hf_use)
end

