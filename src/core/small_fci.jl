function _orbital_beta(beta::Real)
    bf = Float64(beta)
    isfinite(bf) && bf > 0 || throw(ArgumentError("beta must be finite and positive"))
    return bf
end

function _validate_isdf_spin(M::Int, n_up::Int, n_dn::Int)
    0 <= n_up <= M && 0 <= n_dn <= M && M >= 1 ||
        throw(ArgumentError("require at least one spatial orbital and 0 <= n_up, n_dn <= M"))
    return nothing
end

_isdf_sector_dimension(M, n_up, n_dn) = binomial(big(M), n_up) * binomial(big(M), n_dn)

@inline function _check_slater_dimension(M::Int)
    M >= 0 || throw(ArgumentError("M=$M must be nonnegative"))
    M <= 64 || throw(ArgumentError("M=$M exceeds 64 orbitals supported by UInt64 Slater bitmasks"))
    return nothing
end

@inline function _check_slater_mask(mask::UInt64, M::Int)
    mask >> M == 0 || throw(ArgumentError("Slater bitmask has occupied orbitals above M=$M"))
    return nothing
end

function _enumerate_bitmasks(M::Int, n_occ::Int)::Vector{UInt64}
    _check_slater_dimension(M)
    out = UInt64[]
    function rec(start_idx::Int, left::Int, cur::UInt64)
        if left == 0
            push!(out, cur)
            return
        end
        for i in start_idx:(M - left + 1)
            rec(i + 1, left - 1, cur | (UInt64(1) << (i - 1)))
        end
    end
    0 <= n_occ <= M || throw(ArgumentError("n_occ=$n_occ invalid for M=$M"))
    rec(1, n_occ, UInt64(0))
    return out
end

@inline function _occ_list(mask::UInt64, M::Int)::Vector{Int}
    _check_slater_dimension(M)
    _check_slater_mask(mask, M)
    occ = Int[]
    while !iszero(mask)
        push!(occ, trailing_zeros(mask) + 1)
        mask &= mask - UInt64(1)
    end
    return occ
end

@inline function _single_exc_phase(mask::UInt64, i::Int, a::Int)::Float64
    1 <= i <= 64 && 1 <= a <= 64 || throw(ArgumentError("orbital indices must lie in 1:64"))
    i == a && return 1.0
    lo = min(i, a)
    hi = max(i, a)
    between_mask = ((UInt64(1) << (hi - 1)) - UInt64(1)) & ~((UInt64(1) << lo) - UInt64(1))
    cnt = count_ones(mask & between_mask)
    return iseven(cnt) ? 1.0 : -1.0
end

function _det_matrix_elem(
    h1::Matrix{T},
    eri::Array{T,4},
    M::Int,
    ma1::UInt64, mb1::UInt64,
    ma2::UInt64, mb2::UInt64
)::T where {T<:Number}
    da = count_ones(ma1 ⊻ ma2)
    db = count_ones(mb1 ⊻ mb2)
    diff = da + db
    diff > 4 && return zero(T)
    # A bit difference can also be a particle-number change, for example
    # vacuum versus two occupied orbitals. The Hamiltonian preserves each spin count.
    count_ones(ma1) == count_ones(ma2) && count_ones(mb1) == count_ones(mb2) || return zero(T)

    if diff == 0
        val = zero(T)
        oa = _occ_list(ma1, M)
        ob = _occ_list(mb1, M)
        for p in oa
            val += h1[p, p]
        end
        for q in ob
            val += h1[q, q]
        end
        for ii in 1:length(oa), jj in (ii + 1):length(oa)
            p = oa[ii]; q = oa[jj]
            val += eri[p, p, q, q] - eri[p, q, q, p]
        end
        for ii in 1:length(ob), jj in (ii + 1):length(ob)
            p = ob[ii]; q = ob[jj]
            val += eri[p, p, q, q] - eri[p, q, q, p]
        end
        for p in oa, q in ob
            val += eri[p, p, q, q]
        end
        return val
    elseif da == 2 && db == 0
        rem = trailing_zeros(ma1 & ~ma2) + 1
        ins = trailing_zeros(ma2 & ~ma1) + 1
        sgn = _single_exc_phase(ma1, rem, ins)
        val = h1[ins, rem]
        for p in _occ_list(ma1, M)
            p == rem && continue
            val += eri[ins, rem, p, p] - eri[ins, p, p, rem]
        end
        for q in _occ_list(mb1, M)
            val += eri[ins, rem, q, q]
        end
        return sgn * val
    elseif da == 0 && db == 2
        rem = trailing_zeros(mb1 & ~mb2) + 1
        ins = trailing_zeros(mb2 & ~mb1) + 1
        sgn = _single_exc_phase(mb1, rem, ins)
        val = h1[ins, rem]
        for q in _occ_list(mb1, M)
            q == rem && continue
            val += eri[ins, rem, q, q] - eri[ins, q, q, rem]
        end
        for p in _occ_list(ma1, M)
            val += eri[ins, rem, p, p]
        end
        return sgn * val
    elseif da == 2 && db == 2
        ra = trailing_zeros(ma1 & ~ma2) + 1
        ia = trailing_zeros(ma2 & ~ma1) + 1
        rb = trailing_zeros(mb1 & ~mb2) + 1
        ib = trailing_zeros(mb2 & ~mb1) + 1
        return _single_exc_phase(ma1, ra, ia) * _single_exc_phase(mb1, rb, ib) * eri[ia, ra, ib, rb]
    elseif da == 4 && db == 0
        rem_mask = ma1 & ~ma2
        ins_mask = ma2 & ~ma1
        i = trailing_zeros(rem_mask) + 1; j = trailing_zeros(rem_mask & (rem_mask - UInt64(1))) + 1
        a = trailing_zeros(ins_mask) + 1; b = trailing_zeros(ins_mask & (ins_mask - UInt64(1))) + 1
        m_ij = ma1 ⊻ rem_mask
        p1 = count_ones(ma1 & ((UInt64(1) << (i - 1)) - UInt64(1)))
        mi = ma1 ⊻ (UInt64(1) << (i - 1))
        p2 = count_ones(mi & ((UInt64(1) << (j - 1)) - UInt64(1)))
        p3 = count_ones(m_ij & ((UInt64(1) << (b - 1)) - UInt64(1)))
        mb_t = m_ij | (UInt64(1) << (b - 1))
        p4 = count_ones(mb_t & ((UInt64(1) << (a - 1)) - UInt64(1)))
        sgn = iseven(p1 + p2 + p3 + p4) ? 1.0 : -1.0
        return sgn * (eri[a, i, b, j] - eri[a, j, b, i])
    elseif da == 0 && db == 4
        rem_mask = mb1 & ~mb2
        ins_mask = mb2 & ~mb1
        i = trailing_zeros(rem_mask) + 1; j = trailing_zeros(rem_mask & (rem_mask - UInt64(1))) + 1
        a = trailing_zeros(ins_mask) + 1; b = trailing_zeros(ins_mask & (ins_mask - UInt64(1))) + 1
        m_ij = mb1 ⊻ rem_mask
        p1 = count_ones(mb1 & ((UInt64(1) << (i - 1)) - UInt64(1)))
        mi = mb1 ⊻ (UInt64(1) << (i - 1))
        p2 = count_ones(mi & ((UInt64(1) << (j - 1)) - UInt64(1)))
        p3 = count_ones(m_ij & ((UInt64(1) << (b - 1)) - UInt64(1)))
        mb_t = m_ij | (UInt64(1) << (b - 1))
        p4 = count_ones(mb_t & ((UInt64(1) << (a - 1)) - UInt64(1)))
        sgn = iseven(p1 + p2 + p3 + p4) ? 1.0 : -1.0
        return sgn * (eri[a, i, b, j] - eri[a, j, b, i])
    end
    return zero(T)
end

function _isdf_fci_matrix(ham::ISDFHamiltonian, n_up::Int, n_dn::Int)
    M = ham.M
    _check_slater_dimension(M)
    0 <= n_up <= M && 0 <= n_dn <= M ||
        throw(ArgumentError("invalid particle numbers ($n_up, $n_dn) for M=$M"))
    dim = _isdf_sector_dimension(M, n_up, n_dn)
    dim <= 2500 || throw(ArgumentError("FCI dimension $dim exceeds exact dense reference limit"))
    up = _enumerate_bitmasks(M, n_up)
    down = _enumerate_bitmasks(M, n_dn)
    dets = [(a, b) for b in down for a in up]

    eri = Array{Float64,4}(undef, M, M, M, M)
    @inbounds for s in 1:M, r in 1:M, q in 1:M, p in 1:M
        eri[p, q, r, s] = isdf_eri(ham, p, q, r, s)
    end
    H = Matrix{Float64}(undef, length(dets), length(dets))
    for (j, (aj, bj)) in enumerate(dets), i in 1:j
        ai, bi = dets[i]
        H[i, j] = _det_matrix_elem(ham.H1, eri, M, ai, bi, aj, bj)
    end
    return Symmetric(H, :U), up, down, dets
end

"""
    solve_fci_isdf(ham::ISDFHamiltonian, n_up::Int, n_dn::Int) -> NamedTuple

Exact spin-conserving FCI reference solver on `ISDFHamiltonian` in blocked
`(up..., dn...)` Slater determinant convention. Returns
`(energy, vec, a_dets, b_dets, dets)`.
"""
function solve_fci_isdf(ham::ISDFHamiltonian, n_up::Int, n_dn::Int)
    H, a_dets, b_dets, dets = _isdf_fci_matrix(ham, n_up, n_dn)
    ev = eigen!(H)
    return (; energy=first(ev.values) + ham.E_nn, vec=ev.vectors[:, 1], a_dets, b_dets, dets)
end

"""
    _canonical_orbital_trace(levels, beta)

Canonical log partition function, partition function and mean energy from a complete
finite-sector spectrum. Reuse the same levels for all temperatures. For large beta,
logZ and the energy remain usable when Z underflows or overflows in Float64.
"""
function _canonical_orbital_trace(levels::AbstractVector{<:Real}, beta::Real)
    !isempty(levels) && all(isfinite, levels) || throw(ArgumentError("finite nonempty spectrum required"))
    isfinite(beta) && beta >= 0 || throw(ArgumentError("finite nonnegative beta required"))
    values = float.(levels)
    if iszero(beta)
        Z = float(length(values))
        energy = mean(values)
        isfinite(energy) || (energy = sum(values ./ Z))
        return (; logZ=log(Z), Z, energy)
    end
    if eltype(values) === Float64 && beta isa Float64
        result = _orbital_canonical_thermo(values, beta)
        return (; result.logZ, result.Z, result.energy)
    end

    e0 = minimum(values)
    gaps = values .- e0
    finite_gaps = all(isfinite, gaps)
    # Half gaps avoid overflow when finite energies have opposite signs.
    weights = finite_gaps ? exp.(-beta .* gaps) :
        map(e -> exp(-2 * (beta * (e / 2 - e0 / 2))), values)
    n_ground = 0
    z_exc = zero(eltype(weights))
    for (gap, weight) in zip(gaps, weights)
        if iszero(gap)
            n_ground += 1
        else
            z_exc += weight
        end
    end
    log_z = log(oftype(z_exc, n_ground)) + log1p(z_exc / n_ground)
    probabilities = weights ./ (n_ground + z_exc)
    energy = finite_gaps ? e0 + dot(gaps, probabilities) : dot(values, probabilities)
    logZ = -beta * e0 + log_z
    return (; logZ, Z=exp(logZ), energy)
end

@noinline function _wide_canonical_thermo(levels, beta::Float64, shift::Float64;
                                        high_temperature::Bool=false)
    # The uniform sum can cancel across the full Float64 exponent range.
    return _lrfep_with_precision(high_temperature ? 2304 : 256) do
        values = BigFloat.(levels)
        b = BigFloat(beta)
        e0 = minimum(values)
        ground = e0 + BigFloat(shift)
        gaps = values .- e0
        scaled_gaps = b .* gaps
        weights = exp.(-scaled_gaps)
        n_ground = count(iszero, gaps)
        z_exc = sum((w for (d, w) in zip(gaps, weights) if !iszero(d)); init=zero(b))
        z = n_ground + z_exc
        log_z = log(BigFloat(n_ground)) + log1p(z_exc / n_ground)

        energy = if maximum(scaled_gaps) < 0.5
            uniform = mean(values)
            correction = dot(values .- uniform, expm1.(-scaled_gaps)) / z
            (uniform + BigFloat(shift)) + correction
        else
            ground + dot(gaps, weights) / z
        end
        mean_gap = dot(scaled_gaps, weights) / z
        heat_capacity = dot(weights, abs2.(scaled_gaps .- mean_gap)) / z
        logZ = log_z - b * ground
        return (; logZ=Float64(logZ), Z=Float64(exp(logZ)), energy=Float64(energy),
                free_energy=Float64(ground - log_z / b), entropy=Float64(log_z + mean_gap),
                heat_capacity=Float64(heat_capacity), E0=Float64(ground), levels=levels .+ shift)
    end
end

function _orbital_canonical_thermo(levels, beta::Float64, shift::Float64=0.0)
    !isempty(levels) && all(isfinite, levels) || throw(ArgumentError("finite nonempty spectrum required"))
    E0 = minimum(levels)
    ground_energy = E0 + shift
    gaps = levels .- E0
    if !isfinite(ground_energy) || !all(isfinite, gaps)
        return _wide_canonical_thermo(levels, beta, shift)
    end

    # A common energy shift leaves the weights, entropy and variance invariant.
    # Evaluate entropy and heat capacity in units of beta times the excitation gap.
    scaled_gaps = beta .* gaps
    weights = exp.(-scaled_gaps)
    n_ground = 0
    z_exc = first_moment = second_moment = 0.0
    largest_gap = 0.0
    for (delta, gap, weight) in zip(gaps, scaled_gaps, weights)
        if iszero(delta)
            n_ground += 1
            continue
        end
        largest_gap = max(largest_gap, gap)
        # A subnormal or vanished weight can still give a normal energy moment.
        if 700.0 <= gap <= 1500.0
            return _wide_canonical_thermo(levels, beta, shift)
        end
        iszero(weight) && continue
        z_exc += weight
        first_moment += weight * gap
        second_moment += weight * gap^2
    end
    z = n_ground + z_exc
    mean_gap = first_moment / z
    log_z = log(n_ground) + log1p(z_exc / n_ground)
    log_z_over_beta = log_z / beta
    if n_ground < length(levels) && largest_gap < 1.0e-5
        return _wide_canonical_thermo(levels, beta, shift; high_temperature=true)
    end
    if !isfinite(log_z_over_beta)
        return _wide_canonical_thermo(levels, beta, shift)
    end
    # Apply the scalar offset before adding the excitation energy.
    excitation = dot(gaps, weights ./ z)
    energy = ground_energy + excitation
    if !isfinite(energy) || abs(energy) < 1.0e-8 * max(abs(ground_energy), excitation)
        return _wide_canonical_thermo(levels, beta, shift)
    end
    entropy = log_z + mean_gap
    heat_capacity = max(0.0, second_moment / z - mean_gap^2)
    # Combine the energy offsets before applying beta to preserve log(z).
    logZ = muladd(-beta, ground_energy, log_z)
    free_energy = ground_energy - log_z_over_beta
    return (; logZ, Z=exp(logZ), energy, free_energy,
            entropy, heat_capacity, E0=ground_energy, levels=levels .+ shift)
end

"""
    solve_isdf_thermal_fci(ham, n_up, n_dn, beta)

Compute exact canonical thermodynamics from the spatial Slater–Condon spectrum.
Energies include the scalar offset in `ham.E_nn`.
"""
function solve_isdf_thermal_fci(ham::ISDFHamiltonian, n_up::Int, n_dn::Int, beta::Real)
    bf = _orbital_beta(beta)
    _validate_isdf_spin(ham.M, n_up, n_dn)
    H, _, _, _ = _isdf_fci_matrix(ham, n_up, n_dn)
    levels = eigvals!(H)
    return _orbital_canonical_thermo(levels, bf, ham.E_nn)
end
