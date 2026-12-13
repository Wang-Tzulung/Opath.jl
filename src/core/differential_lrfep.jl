_field_signs(f::OrbitalLRFEPFactor) = vcat(fill(1, size(f.B_pos, 2)), fill(-1, size(f.B_neg, 2)))
_field_signs(h::ISDFHamiltonian) = last(_fs_extract_modes(h))

function _mode_overlap(a::OrbitalLRFEPFactor, b::OrbitalLRFEPFactor, orbital)
    cross = a.pivots' * (isnothing(orbital) ? b.pivots : orbital * b.pivots)
    return hcat(a.B_pos, a.B_neg)' * (cross .^ 2) * hcat(b.B_pos, b.B_neg)
end

function _mode_overlap(a, b, orbital)
    left = _fs_extract_modes(a)[3]
    right = _fs_extract_modes(b)[3]
    isnothing(orbital) || (right = [orbital * L * orbital' for L in right])
    return [dot(L, K) for L in left, K in right]
end

function _mode_strength(f::OrbitalLRFEPFactor)
    gram = (f.pivots' * f.pivots) .^ 2
    return dot(f.B_pos, gram * f.B_pos) + dot(f.B_neg, gram * f.B_neg)
end
_mode_strength(h::ISDFHamiltonian) = sum(L -> sum(abs2,L), _fs_extract_modes(h)[3]; init=0.0)

"""Align independent Gaussian HS channels within each sign. The rows of
`[Q_match Q_perp]` are orthonormal. The score is the coupled mode overlap divided
by the product of the endpoint mode norms."""
function lrfep_align_auxiliary_fields(a, b; mode=:auto, orbital_overlap=nothing)
    mode in (:auto, :procrustes, :index, :none) || throw(ArgumentError("unknown alignment $mode"))
    orbital_overlap === I && a.M == b.M && (orbital_overlap = nothing)
    orbital_overlap === nothing || size(orbital_overlap) == (a.M, b.M) ||
        throw(DimensionMismatch("orbital overlap must span both orbital bases"))
    compatible = a.M == b.M || orbital_overlap !== nothing
    mode === :auto && (mode = compatible ? :procrustes : :index)
    mode === :procrustes && !compatible && throw(DimensionMismatch("supply an orbital overlap"))
    s, t = _field_signs(a), _field_signs(b)
    if mode !== :none && (isnothing(orbital_overlap) || orbital_overlap == I) &&
       (a === b || (typeof(a) === typeof(b) &&
                    all(k -> isequal(getfield(a,k), getfield(b,k)), fieldnames(typeof(a)))))
        n = length(s)
        return (; Q_match=Matrix{Float64}(I,n,n), Q_perp=zeros(n,0), alignment_mode=mode,
            alignment_score=_mode_strength(a) > 0 ? 1.0 : NaN)
    end
    Q = zeros(length(t), length(s))
    extra = Matrix{Float64}[]
    overlap = compatible && mode !== :none ? _mode_overlap(a, b, orbital_overlap) : nothing
    attained = 0.0
    for sign in (1, -1)
        i, j = findall(==(sign), s), findall(==(sign), t)
        isempty(j) && continue
        n = mode === :none ? 0 : min(length(i), length(j))
        V = Matrix{Float64}(I, length(j), length(j))
        if n > 0
            M = isnothing(overlap) ? nothing : overlap[i,j]
            if mode === :procrustes
                F = svd(M; full=true)
                V = F.V
                Q[j,i] = V[:,1:n] * F.U[:,1:n]'
            else
                Q[j[1:n], i[1:n]] = I(n)
            end
            if M !== nothing
                attained += dot(M, Q[j,i]')
            end
        end
        if n < length(j)
            complement = zeros(length(t), length(j)-n)
            complement[j,:] = V[:,n+1:end]
            push!(extra, complement)
        end
    end
    scale = isnothing(overlap) ? 0.0 : sqrt(_mode_strength(a)) * sqrt(_mode_strength(b))
    return (; Q_match=Q, Q_perp=hcat(zeros(length(t),0), extra...), alignment_mode=mode,
        alignment_score=scale > 0 ? attained / scale : mode === :none ? 0.0 : NaN)
end

# Compare stored values directly so a last-bit perturbation in a later field
# cannot scramble the ordering of endpoints already distinguished earlier.
_value_before(::Nothing, ::Nothing) = false
_value_before(::Nothing, _) = true
_value_before(_, ::Nothing) = false
_value_before(a::Complex, b::Complex) = isequal(real(a), real(b)) ? isless(imag(a), imag(b)) : isless(real(a), real(b))
function _value_before(a::AbstractArray, b::AbstractArray)
    size(a) == size(b) || return isless(size(a), size(b))
    for (x, y) in zip(a, b)
        isequal(x, y) || return _value_before(x, y)
    end
    return false
end
function _value_before(a, b)
    a === b && return false
    typeof(a) === typeof(b) || return isless(string(typeof(a)), string(typeof(b)))
    fields = fieldnames(typeof(a))
    isempty(fields) && return isless(a, b)
    for field in fields
        x, y = getfield(a, field), getfield(b, field)
        isequal(x, y) || return _value_before(x, y)
    end
    return false
end

const _DIFF_MD_ONLY_KWS = (:n_dets, :orbital_rotation, :active_orbitals, :core_orbitals, :n_active_occ, :n_active_vir)
const _DIFF_SD_ONLY_KWS = (:unrestricted, :mix_angle)

function _filter_kwargs(nt::NamedTuple, drop::Tuple)
    pairs = Pair{Symbol,Any}[]
    for (k, v) in Base.pairs(nt)
        k in drop || push!(pairs, k => v)
    end
    return (; pairs...)
end

function _effective_trial_signature(f, trial, hf, n_up::Int, n_dn::Int, kwargs)
    if isnothing(trial)
        unrestricted = Bool(get(kwargs, :unrestricted, false))
        mix_angle = get(kwargs, :mix_angle, 0.0)
        hf_use = isnothing(hf) ? lrfep_saddle_hf(f, n_up, n_dn; unrestricted, mix_angle) : hf
        return (0, Float64(hf_use.energy), Matrix{Float64}(hf_use.C_up[:, 1:n_up]), Matrix{Float64}(hf_use.C_dn[:, 1:n_dn]))
    end
    n_dets = get(kwargs, :n_dets, nothing)
    if trial isa Tuple && length(trial) == 3
        coeffs = Float64.(trial[1])
        up_occ = [collect(Int, x) for x in trial[2]]
        dn_occ = [collect(Int, x) for x in trial[3]]
        hf_use = isnothing(hf) ? lrfep_saddle_hf(f, n_up, n_dn) : hf
        C_up = Matrix{Float64}(hf_use.C_up)
        C_dn = C_up
    else
        coeffs = Float64.(trial.coeffs)
        up_occ = [collect(Int, x) for x in trial.up_occ_lists]
        dn_occ = [collect(Int, x) for x in trial.dn_occ_lists]
        if hasproperty(trial, :C_mo_up)
            C_up = Matrix{Float64}(trial.C_mo_up)
        else
            has_hf = hasproperty(trial, :hf) && trial.hf !== nothing
            hf_use = has_hf ? trial.hf : (isnothing(hf) ? lrfep_saddle_hf(f, n_up, n_dn) : hf)
            C_up = Matrix{Float64}(hf_use.C_up)
        end
        C_dn = hasproperty(trial, :C_mo_dn) ? Matrix{Float64}(trial.C_mo_dn) : C_up
    end
    if n_dets !== nothing && length(coeffs) > Int(n_dets)
        perm = sortperm(coeffs; by=abs, rev=true)[1:Int(n_dets)]
        coeffs = coeffs[perm]
        up_occ = up_occ[perm]
        dn_occ = dn_occ[perm]
    end
    cn = norm(coeffs)
    cn > 0 && (coeffs ./= cn)
    dets = [(coeffs[k], Matrix{Float64}(C_up[:, up_occ[k]]), Matrix{Float64}(C_dn[:, dn_occ[k]]))
        for k in eachindex(coeffs)]
    return (1, dets)
end

function _canonical_order(a, b, orbital_overlap, trial_hf1, trial_hf2, trial1, trial2, n_up::Int, n_dn::Int, kwargs)
    _value_before(b, a) && return (true, false)
    _value_before(a, b) && return (false, false)
    if orbital_overlap isa AbstractMatrix
        Ut, U = Matrix(orbital_overlap'), Matrix(orbital_overlap)
        _value_before(Ut, U) && return (true, false)
        _value_before(U, Ut) && return (false, false)
    end
    sig1 = _effective_trial_signature(a, trial1, trial_hf1, n_up, n_dn, kwargs)
    sig2 = _effective_trial_signature(b, trial2, trial_hf2, n_up, n_dn, kwargs)
    _value_before(sig2, sig1) && return (true, false)
    _value_before(sig1, sig2) && return (false, false)
    return (false, true)
end

"""Estimate E₂ − E₁ and its standard error from paired phaseless block energies."""
function lrfep_crn_phaseless_diff(a, b, n_up::Int, n_dn::Int; align_fields=:auto,
    orbital_overlap=nothing, trial_hf1=nothing, trial_hf2=nothing, trial1=nothing, trial2=nothing,
    n_walkers=32, n_blocks=20, steps_per_block=40, n_equil=200, kwargs...)
    align_fields in (:auto, :procrustes, :index, :none) || throw(ArgumentError("unknown alignment $align_fields"))
    reverse, symmetric_tie = _canonical_order(a, b, orbital_overlap, trial_hf1, trial_hf2, trial1, trial2, n_up, n_dn, kwargs)
    left, right = reverse ? (b,a) : (a,b)
    orbital = reverse && orbital_overlap !== nothing ? orbital_overlap' : orbital_overlap
    effective_mode = symmetric_tie && align_fields !== :none ? :index : align_fields
    align = lrfep_align_auxiliary_fields(left, right; mode=effective_mode, orbital_overlap=orbital)
    right_map = hcat(align.Q_match, align.Q_perp)
    k = size(align.Q_match, 2)
    width = size(right_map, 2)
    left_map = Matrix{Float64}(I, k, width)
    map1, map2 = reverse ? (right_map,left_map) : (left_map,right_map)
    options = (; n_walkers, n_blocks, steps_per_block, n_equil, kwargs...)
    sd_options = _filter_kwargs(options, _DIFF_MD_ONLY_KWS)
    md_options = _filter_kwargs(options, _DIFF_SD_ONLY_KWS)
    function sample(f, map, hf, trial)
        isnothing(trial) && return _fs_phaseless(f, n_up, n_dn, width; field_map=map, trial_hf=hf, sd_options...)
        return lrfep_multidet_phaseless_afqmc(f, n_up, n_dn; field_map=map, hf, trial, md_options...)
    end
    r1, r2 = sample(a,map1,trial_hf1,trial1), sample(b,map2,trial_hf2,trial2)
    diffs = r2.blocks - r1.blocks
    delta_se = std(diffs) / sqrt(n_blocks)
    independent_var = r1.energy_se^2 + r2.energy_se^2
    vrf = iszero(independent_var) ? 1.0 : independent_var / delta_se^2
    correlation = iszero(r1.energy_se * r2.energy_se) ? NaN : cor(r1.blocks, r2.blocks)
    telemetry = haskey(r1, :telemetry) ? (; telemetry_1=r1.telemetry, telemetry_2=r2.telemetry) : (;)
    return (; telemetry..., delta_energy=mean(diffs), delta_se, energy_1=r1.energy, se_1=r1.energy_se,
        energy_2=r2.energy, se_2=r2.energy_se, correlation, vrf, align.alignment_mode,
        align.alignment_score, propagator_1=r1.propagator, propagator_2=r2.propagator,
        paired_blocks=(endpoint_1=r1.blocks, endpoint_2=r2.blocks),
        energy1=r1.energy, se1=r1.energy_se, energy2=r2.energy, se2=r2.energy_se,
        variance_reduction_est=vrf, paired_correlation=correlation, blocks1=r1.blocks, blocks2=r2.blocks)
end

"""Run Differential LRFEP for two endpoints in the phaseless regime."""
function lrfep_differential(args...; regime=:phaseless, kwargs...)
    regime === :phaseless || throw(ArgumentError("supported differential regime is :phaseless"))
    return lrfep_crn_phaseless_diff(args...; kwargs...)
end
