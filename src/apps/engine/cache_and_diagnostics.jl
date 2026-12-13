@inline function _engine_mix_key(unrestricted::Bool, mix_angle::Real)::Float64
    return unrestricted ? round(Float64(mix_angle); digits=6) : 0.0
end

function _engine_ensure_factor!(eng::OpathEngine, hits::Vector{Symbol})::OrbitalLRFEPFactor
    eng.factor_cache !== nothing && (_engine_push_hit!(hits, :factor); return eng.factor_cache)
    t0 = time_ns()
    factor = _engine_build_factor!(eng.source, eng, hits)
    eng.factor_cache = factor
    eng.M = factor.M
    eng.build_times[:factor] = (time_ns() - t0) * 1.0e-9
    return factor
end

function _engine_ensure_ham!(eng::OpathEngine, hits::Vector{Symbol})::ISDFHamiltonian
    eng.ham_cache !== nothing && (_engine_push_hit!(hits, :ham); return eng.ham_cache)
    t0 = time_ns()
    ham = _engine_build_ham!(eng.source, eng, hits)
    eng.ham_cache = ham
    eng.M = ham.M
    eng.build_times[:ham] = (time_ns() - t0) * 1.0e-9
    return ham
end

function _engine_build_factor!(source, eng, hits)
    ham = _engine_ensure_ham!(eng, hits)
    return build_orbital_lrfep_factor(ham; representation=:auto)
end

_engine_build_ham!(ham::ISDFHamiltonian, eng, hits) = ham

function _engine_build_ham!(factor::OrbitalLRFEPFactor, eng, hits)
    _engine_push_hit!(hits, :factor)
    return _md_factor_to_isdf(factor)
end

function _engine_best_rep!(eng::OpathEngine, hits::Vector{Symbol}; require_factor::Bool=false)
    if require_factor
        return _engine_ensure_factor!(eng, hits)
    elseif eng.factor_cache !== nothing
        _engine_push_hit!(hits, :factor)
        return eng.factor_cache
    elseif _engine_prefers_factor(eng.source)
        return _engine_ensure_factor!(eng, hits)
    else
        return _engine_ensure_ham!(eng, hits)
    end
end

function _engine_ensure_hf!(
    eng::OpathEngine, hits::Vector{Symbol};
    beta::Real=Inf,
    unrestricted::Bool=false,
    mix_angle::Real=0.0,
    hf_kwargs...,
)
    bf = Float64(beta)
    mkey = _engine_mix_key(unrestricted, mix_angle)
    key = (bf, unrestricted, mkey)
    custom_hf = !isempty(hf_kwargs)
    if !custom_hf && haskey(eng.hf_cache, key)
        _engine_push_hit!(hits, :hf)
        return eng.hf_cache[key]
    end
    rep = _engine_best_rep!(eng, hits)
    hf = lrfep_saddle_hf(rep, eng.n_up, eng.n_dn; beta=bf, unrestricted, mix_angle, hf_kwargs...)
    custom_hf || (eng.hf_cache[key] = hf)
    return hf
end

function _engine_ensure_active_factor!(
    eng::OpathEngine, hits::Vector{Symbol},
    core_idx::Vector{Int}, active_idx::Vector{Int};
    C_basis=nothing, compress::Bool=true, canonical::Bool=isnothing(C_basis),
)::OrbitalLRFEPFactor
    hf_ref = _engine_ensure_hf!(eng, hits; beta=Inf, unrestricted=false)
    C_canon = eng.n_up >= eng.n_dn ? hf_ref.C_up : hf_ref.C_dn
    cache = eng.active_cache
    isempty(cache.canonical[]) && (cache.canonical[] = copy(C_canon))
    if isnothing(C_basis)
        C_basis = C_canon
    end
    key = (core_idx, active_idx, C_basis, compress)
    if haskey(cache.entries, key)
        _engine_push_hit!(hits, :active_factor)
        return cache.entries[key]
    end
    rep = _engine_best_rep!(eng, hits)
    f_act = lrfep_active_space_factor(rep, (; C_up=C_basis), active_idx; core_idx, compress)
    saved_basis = copy(C_basis)
    cache.entries[(copy(core_idx), copy(active_idx), saved_basis, compress)] = f_act
    return f_act
end

function _engine_default_active_space(M::Int, n_up::Int, n_dn::Int,
    n_active_occ::Union{Nothing,Int}, n_active_vir::Union{Nothing,Int})
    n_occ = min(n_up, n_dn)
    n_vir = M - max(n_up, n_dn)
    n_ao = something(n_active_occ, min(n_occ, 2))
    0 <= n_ao <= n_occ || throw(ArgumentError("n_active_occ=$n_ao exceeds closed-shell occupied orbitals $n_occ"))
    n_ao == 0 && throw(ArgumentError("need at least 1 active occupied orbital (n_up=$n_up, n_dn=$n_dn)"))
    n_av = something(n_active_vir, min(n_vir, max(1, 6 - n_ao)))
    0 <= n_av <= n_vir || throw(ArgumentError("n_active_vir=$n_av exceeds virtual orbitals $n_vir"))
    n_core = n_occ - n_ao
    core_idx = collect(1:n_core)
    active_idx = collect((n_core + 1):(max(n_up, n_dn) + n_av))
    return core_idx, active_idx
end

function _engine_record!(
    eng::OpathEngine, res::OpathTierResult;
    tier_class::Union{Nothing,Symbol}=nothing,
    tier_family::Union{Nothing,Symbol}=nothing,
    plugin::Union{Nothing,Symbol}=nothing,
)::OpathTierResult
    tc = tier_class !== nothing ? tier_class :
        (hasproperty(res.details, :tier_class) ? res.details.tier_class :
         (res.tier in _ENGINE_EXPERIMENTAL_TIERS ? :experimental : :production))
    tf = tier_family !== nothing ? tier_family :
        (hasproperty(res.details, :tier_family) ? res.details.tier_family :
         (res.tier in _ENGINE_ENHANCEMENT_TIERS ? :enhancement : :lrfep))
    extra = plugin === nothing ?
        (; tier_class=tc, tier_family=tf) :
        (; tier_class=tc, tier_family=tf, plugin=plugin)
    tagged = OpathTierResult(res.tier, res.energy, res.energy_se, res.free_energy,
        res.beta, res.elapsed_sec, res.cache_hits, res.raw,
        merge(res.details, extra))
    eng.results[tagged.tier] = tagged
    push!(eng.history, tagged)
    return tagged
end

_engine_has_separated_fragments(eng::OpathEngine) = _engine_has_separated_fragments(eng.source)

"""
    engine_diagnose!(eng::OpathEngine; beta=Inf, target_tol=2e-3,
                     allow_fci=true, max_fci_dim=2500, n_omega=32) -> OpathDiagnosis

Inspect problem size, RHF HOMO-LUMO gap, optional UHF symmetry-breaking drop, and
`|E(MP2) - E(dRPA)|` (reusing cached intermediates) to classify correlation regime
and recommend the fastest tier expected to meet `target_tol`. For molecules with
multiple fragments, the rationale includes the direct RPA dispersion advisory.
"""
function engine_diagnose!(
    eng::OpathEngine;
    beta::Real=Inf,
    target_tol::Real=2.0e-3,
    allow_fci::Bool=true,
    max_fci_dim::Int=2500,
    n_omega::Int=32,
)::OpathDiagnosis
    bf = Float64(beta)
    ttol = _lrfep_positive(Float64(target_tol), "target_tol")
    mp2_handler = _engine_lookup_registered(:mp2)
    rpa_handler = _engine_lookup_registered(:drpa)
    has_tails = mp2_handler !== nothing && rpa_handler !== nothing
    key = (has_tails, bf, ttol, allow_fci, max_fci_dim, n_omega)
    haskey(eng.diagnosis_cache, key) && return eng.diagnosis_cache[key]

    hits = Symbol[]
    hf = _engine_ensure_hf!(eng, hits; beta=bf, unrestricted=false)
    M = eng.M
    n_up, n_dn = eng.n_up, eng.n_dn

    fci_cap = min(max_fci_dim, 2500)
    fci_dim = if M <= 64
        d = _isdf_sector_dimension(M, n_up, n_dn)
        d <= fci_cap ? Int(d) : nothing
    else
        nothing
    end

    gap_up = (1 <= n_up < M) ? (hf.eps_up[n_up + 1] - hf.eps_up[n_up]) : Inf
    gap_dn = (1 <= n_dn < M) ? (hf.eps_dn[n_dn + 1] - hf.eps_dn[n_dn]) : Inf
    homo_lumo_gap = min(gap_up, gap_dn)

    uhf_energy_drop = 0.0
    if isinf(bf) && n_up == n_dn && 1 <= n_up < M
        hf_u = _engine_ensure_hf!(eng, hits; beta=bf, unrestricted=true, mix_angle=0.35)
        uhf_energy_drop = max(0.0, hf.energy - hf_u.energy)
    end

    mp2_corr = has_tails ? mp2_handler.handler(eng, hits; beta=bf).raw.E_corr : NaN
    rpa = has_tails ? rpa_handler.handler(eng, hits; beta=bf, n_omega).raw : nothing
    drpa_corr = has_tails ? rpa.E_corr : NaN
    mp2_drpa_diff = abs(mp2_corr - drpa_corr)

    strong_rel = mp2_drpa_diff / max(abs(drpa_corr), 0.05)
    regime = if homo_lumo_gap < 0.20 || uhf_energy_drop > 0.015 ||
                (mp2_drpa_diff > 0.08 && strong_rel > 0.35) || (has_tails && rpa.unstable)
        :strong_multiref
    elseif homo_lumo_gap < 0.35 || uhf_energy_drop > 1.0e-4 || mp2_drpa_diff > 0.03
        :moderate_corr
    else
        :weak_single_ref
    end

    use_uhf_trial = (regime !== :weak_single_ref) && (uhf_energy_drop > 1.0e-4)

    recommended_tier = if allow_fci && fci_dim !== nothing && fci_dim <= max_fci_dim
        :fci
    elseif !isinf(bf)
        if has_tails && ttol >= 0.015 && regime === :weak_single_ref
            :drpa
        elseif ttol >= 0.008 && M <= 24
            :contour
        else
            :adaptive
        end
    elseif has_tails && ttol >= 0.025
        regime === :weak_single_ref ? :mp2 : :drpa
    elseif has_tails && ttol >= 0.010
        :drpa
    elseif regime === :strong_multiref
        :multidet_phaseless
    else
        :phaseless
    end

    rationale = "Regime=$regime, orbital gap=$(round(homo_lumo_gap; digits=3)) Ha, UHF energy drop=$(round(uhf_energy_drop; digits=4)) Ha."
    if has_tails
        rationale *= " MP2/dRPA difference=$(round(mp2_drpa_diff; digits=4)) Ha."
        if _engine_has_separated_fragments(eng)
            rationale *= " Separated molecular fragments detected. " * _ENGINE_DRPA_DISPERSION_ADVISORY
        end
    end
    rationale *= " Selected :$recommended_tier."
    diag = OpathDiagnosis(
        regime, recommended_tier, use_uhf_trial, fci_dim, homo_lumo_gap,
        uhf_energy_drop, mp2_corr, drpa_corr, mp2_drpa_diff, bf, ttol, rationale,
    )
    eng.diagnosis_cache[key] = diag
    return diag
end
