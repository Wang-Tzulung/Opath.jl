# Zero- and finite-temperature DF-MP2, SCS/SOS-MP2, Laplace-THC MP2, and MP2 natural orbitals.

function _sp_spin_mo_pivots(factor::OrbitalLRFEPFactor, hf)
    return transpose(hf.C_up) * factor.pivots, transpose(hf.C_dn) * factor.pivots
end

function _sp_laplace_grid(dmin::Float64, dmax::Float64, n_tau::Int)
    n_tau >= 8 || throw(ArgumentError("n_tau must be >= 8"))
    x_lo = log(1.0e-10 / max(dmax, 1.0e-3))
    x_hi = log(38.0 / max(dmin, 1.0e-4))
    h = (x_hi - x_lo) / (n_tau - 1)
    taus = Vector{Float64}(undef, n_tau)
    weights = Vector{Float64}(undef, n_tau)
    @inbounds for q in 1:n_tau
        x = x_lo + (q - 1) * h
        tau = exp(x)
        taus[q] = tau
        wt = (q == 1 || q == n_tau) ? 0.5 * h : h
        weights[q] = wt * tau
    end
    return taus, weights
end

function _sp_accumulate_pair_df_blocks(P_mo::Matrix{Float64}, occ_idx::UnitRange{Int}, vir_idx::UnitRange{Int},
    B_pos::Matrix{Float64}, B_neg::Matrix{Float64})
    nv = length(vir_idx)
    R = size(P_mo, 2)
    no = length(occ_idx)
    kp = size(B_pos, 2)
    kn = size(B_neg, 2)
    Lp = Vector{Matrix{Float64}}(undef, no)
    Ln = Vector{Matrix{Float64}}(undef, no)
    D = Matrix{Float64}(undef, nv, R)
    @inbounds for (idx, i) in enumerate(occ_idx)
        for mu in 1:R
            pi_mu = P_mo[i, mu]
            for (b, a) in enumerate(vir_idx)
                D[b, mu] = pi_mu * P_mo[a, mu]
            end
        end
        Lp[idx] = kp > 0 ? D * B_pos : zeros(Float64, nv, 0)
        Ln[idx] = kn > 0 ? D * B_neg : zeros(Float64, nv, 0)
    end
    return Lp, Ln
end

function _sp_accumulate_pair_df_blocks_isdf(C_mo::Matrix{Float64}, occ_idx::UnitRange{Int}, vir_idx::UnitRange{Int},
    modes::Vector{Matrix{Float64}}, k_pos::Int, k_neg::Int)
    no = length(occ_idx)
    nv = length(vir_idx)
    Lp = [Matrix{Float64}(undef, nv, k_pos) for _ in 1:no]
    Ln = [Matrix{Float64}(undef, nv, k_neg) for _ in 1:no]
    _sp_transform_isdf_ov(C_mo, occ_idx, vir_idx, modes) do vo, g
        blocks, col = g <= k_pos ? (Lp, g) : (Ln, g - k_pos)
        @inbounds for ii in 1:no
            copyto!(blocks[ii], (col - 1) * nv + 1, vo, (ii - 1) * nv + 1, nv)
        end
    end
    return Lp, Ln
end

function _sp_transform_isdf_ov(store, C_mo, occ_idx, vir_idx, modes)
    no, nv = length(occ_idx), length(vir_idx)
    (no == 0 || nv == 0 || isempty(modes)) && return nothing
    C_occ, C_vir = view(C_mo, :, occ_idx), view(C_mo, :, vir_idx)
    nchunks = length(modes) >= 16 ? min(Threads.nthreads(), length(modes)) : 1
    function transform_chunk(chunk)
        tmp = Matrix{Float64}(undef, size(C_mo, 1), min(no, nv))
        vo = Matrix{Float64}(undef, nv, no)
        for g in _sp_chunk_indices(length(modes), chunk, nchunks)
            # Store (C_occ' * L * C_vir)' so virtual indices are contiguous.
            if no <= nv
                mul!(tmp, transpose(modes[g]), C_occ)
                mul!(vo, transpose(C_vir), tmp)
            else
                mul!(tmp, modes[g], C_vir)
                mul!(vo, transpose(tmp), C_occ)
            end
            store(vo, g)
        end
        return nothing
    end
    if nchunks == 1
        transform_chunk(1)
    else
        Threads.@threads for chunk in 1:nchunks
            transform_chunk(chunk)
        end
    end
    return nothing
end

function _sp_df_pair!(K, Lp1, Ln1, Lp2, Ln2, k_neg)
    mul!(K, Lp1, transpose(Lp2))
    k_neg > 0 && mul!(K, Ln1, transpose(Ln2), -1.0, 1.0)
    return K
end

function _sp_mp2_density_channel!(D, occ1, vir1, eps1, L1, occ2, vir2, eps2, L2,
    k_neg, same_spin)
    no, nv1, nv2 = length(occ1), length(vir1), length(vir2)
    (min(no, nv1, nv2) == 0 || isempty(occ2)) && return 0.0
    Lp1, Ln1 = L1
    Lp2, Ln2 = L2
    D_oo, D_vv = view(D, occ1, occ1), view(D, vir1, vir1)
    K = Matrix{Float64}(undef, nv1, nv2)
    A = similar(K)
    slab = Matrix{Float64}(undef, nv1 * nv2, no)
    weight = same_spin ? 0.5 : 1.0
    energy = 0.0
    for (jj, j) in enumerate(occ2)
        for (ii, i) in enumerate(occ1)
            _sp_df_pair!(K, Lp1[ii], Ln1[ii], Lp2[jj], Ln2[jj], k_neg)
            ei, ej = eps1[i], eps2[j]
            @inbounds for (bb, b) in enumerate(vir2), (aa, a) in enumerate(vir1)
                denom = eps1[a] + eps2[b] - ei - ej
                v = same_spin ? K[aa, bb] - K[bb, aa] : K[aa, bb]
                amp = abs(denom) < 1.0e-12 ? 0.0 : -v / denom
                A[aa, bb] = amp
                energy += v * amp
            end
            BLAS.syrk!('U', 'N', weight, A, 1.0, D_vv)
            copyto!(slab, (ii - 1) * length(A) + 1, A, 1, length(A))
        end
        BLAS.syrk!('U', 'T', -weight, slab, 1.0, D_oo)
    end
    return 0.5 * weight * energy
end

function _sp_natural_block!(occupations, U, density, orbitals)
    isempty(orbitals) && return nothing
    e = eigen(Symmetric(view(density, orbitals, orbitals)))
    order = sortperm(e.values; rev=true)
    occupations[orbitals] = e.values[order]
    U[orbitals, orbitals] = e.vectors[:, order]
    return nothing
end

"""
    lrfep_mp2_natural_orbitals(factor_or_ham, hf; frozen_core=0, occ_threshold=1e-3)

Build the spin-summed unrelaxed MP2 density from zero-temperature canonical HF
orbitals and return occupations, the rotation `U_no` from `hf.C_up`, rotated
orbitals `C_no`, and the correlation energy `E_mp2_check`. Restricted rotations
preserve the occupied and virtual spaces. For unrestricted HF, express both
spin densities in the alpha basis and diagonalize their sum outside the frozen
alpha orbitals. Each frozen alpha orbital keeps its original column and reports
the corresponding diagonal entry of the spin-summed density. The unrestricted
active window splits at the larger spin population. Suggested counts use
depletion from two and occupation above zero for the occupied and virtual groups,
respectively.

With `preserve_occupation_blocks=true`, express the density in the majority-spin
basis and diagonalize the nonfrozen double, single, and virtual blocks separately.
Apply the returned rotation to each spin’s own canonical coefficients to preserve
both unrestricted reference projectors.

Occupations are the raw second-order values and can leave [0, 2] when the
perturbation is large. Denominators below the exact-DF cutoff are skipped.
"""
function lrfep_mp2_natural_orbitals(
    factor_or_ham::Union{OrbitalLRFEPFactor,ISDFHamiltonian}, hf;
    frozen_core::Int=0, occ_threshold::Real=1.0e-3, preserve_occupation_blocks::Bool=false,
)
    t0 = time_ns()
    isinf(hf.beta) || throw(ArgumentError("MP2 natural orbitals require a zero-temperature HF reference"))
    isfinite(occ_threshold) && occ_threshold >= 0 ||
        throw(ArgumentError("occ_threshold must be finite and nonnegative"))
    M = factor_or_ham.M
    n_up, n_dn = round(Int, sum(hf.occ_up)), round(Int, sum(hf.occ_dn))
    0 <= frozen_core <= min(n_up, n_dn) ||
        throw(ArgumentError("invalid frozen_core=$frozen_core for spin counts ($n_up, $n_dn)"))
    occ_up, occ_dn = (frozen_core + 1):n_up, (frozen_core + 1):n_dn
    vir_up, vir_dn = (n_up + 1):M, (n_dn + 1):M
    restricted = n_up == n_dn && hf.C_up == hf.C_dn && hf.eps_up == hf.eps_dn
    D_up = Matrix(Diagonal(hf.occ_up))
    D_dn = restricted ? D_up : Matrix(Diagonal(hf.occ_dn))
    E_mp2_check = 0.0

    if factor_or_ham isa ISDFHamiltonian
        data = _sp_extract_isdf_modes(factor_or_ham)
        k_neg = data.k_neg
        n_modes = length(data.modes)
        df_blocks = (C, occ, vir) ->
            _sp_accumulate_pair_df_blocks_isdf(C, occ, vir, data.modes, data.k_pos, data.k_neg)
    else
        factor = factor_or_ham
        k_neg = size(factor.B_neg, 2)
        n_modes = size(factor.B_pos, 2) + k_neg
        df_blocks = (C, occ, vir) ->
            _sp_accumulate_pair_df_blocks(transpose(C) * factor.pivots, occ, vir, factor.B_pos, factor.B_neg)
    end
    if n_modes > 0 && (!(isempty(occ_up) || isempty(vir_up)) || !(isempty(occ_dn) || isempty(vir_dn)))
        L_up = df_blocks(hf.C_up, occ_up, vir_up)
        L_dn = restricted ? L_up : df_blocks(hf.C_dn, occ_dn, vir_dn)
        up = (occ_up, vir_up, hf.eps_up, L_up)
        dn = (occ_dn, vir_dn, hf.eps_dn, L_dn)
        E_mp2_check += _sp_mp2_density_channel!(D_up, up..., up..., k_neg, true)
        E_mp2_check += _sp_mp2_density_channel!(D_up, up..., dn..., k_neg, false)
        if restricted
            E_mp2_check *= 2.0
        else
            E_mp2_check += _sp_mp2_density_channel!(D_dn, dn..., dn..., k_neg, true)
            E_mp2_check += _sp_mp2_density_channel!(D_dn, dn..., up..., k_neg, false)
        end
    end

    use_dn_basis = preserve_occupation_blocks && n_dn > n_up
    C_ref = use_dn_basis ? hf.C_dn : hf.C_up
    density = if restricted
        2.0 .* Matrix(Symmetric(D_up))
    elseif use_dn_basis
        overlap = transpose(hf.C_dn) * hf.C_up
        Matrix(Symmetric(D_dn)) + overlap * Symmetric(D_up) * transpose(overlap)
    else
        overlap = transpose(hf.C_up) * hf.C_dn
        Matrix(Symmetric(D_up)) + overlap * Symmetric(D_dn) * transpose(overlap)
    end
    U_no = Matrix{Float64}(I, M, M)
    occ_nums = diag(density)
    n_occ = max(n_up, n_dn)
    if restricted || preserve_occupation_blocks
        d = min(n_up, n_dn)
        for block in (frozen_core+1:d, d+1:n_occ, n_occ+1:M)
            _sp_natural_block!(occ_nums, U_no, density, block)
        end
    else
        _sp_natural_block!(occ_nums, U_no, density, (frozen_core + 1):M)
    end
    occ_nums_occ = occ_nums[1:n_occ]
    occ_nums_vir = occ_nums[(n_occ + 1):M]
    suggested_active_occ = count(x -> 2.0 - x > occ_threshold, view(occ_nums_occ, (frozen_core + 1):n_occ))
    suggested_active_vir = count(>(occ_threshold), occ_nums_vir)
    C_no = C_ref * U_no
    return (; occ_nums, occ_nums_occ, occ_nums_vir, U_no, C_no, E_mp2_check,
        suggested_active_occ, suggested_active_vir, elapsed_sec=(time_ns() - t0) * 1.0e-9)
end
