using ..Core: _fs_extract_modes

const _ENGINE_ENHANCEMENT_TIERS = (:hf,)
const _ENGINE_LRFEP_TIERS = (
    :small_p,
    :contour,
    :phaseless,
    :multidet_phaseless,
    :adaptive,
    :fci,
    :auto,
)

const _ENGINE_PRODUCTION_TIERS = (_ENGINE_ENHANCEMENT_TIERS..., _ENGINE_LRFEP_TIERS...)

const _ENGINE_EXPERIMENTAL_TIERS = (
    :spa,
    :gaussian_cv,
)

const _ENGINE_CANONICAL_TIERS = (_ENGINE_PRODUCTION_TIERS..., _ENGINE_EXPERIMENTAL_TIERS...)
const _ENGINE_DRPA_DISPERSION_ADVISORY =
    "Bare direct RPA lacks particle-hole second-order exchange and can underbind " *
    "noncovalent van der Waals complexes. For weak dispersion, compare an " *
    "exchange-corrected RPA plugin tier, :phaseless, or :multidet_phaseless."

const _ENGINE_TIER_REGISTRY_LOCK = ReentrantLock()
const _ENGINE_REGISTERED_TIERS = Dict{
    Symbol,
    NamedTuple{(:handler, :tier_class, :tier_family, :plugin),Tuple{Function,Symbol,Symbol,Symbol}},
}()

"""
    register_engine_tier!(tier::Symbol, handler::Function;
                          tier_class::Symbol=:side_branch,
                          tier_family::Symbol=:side_branch,
                          plugin::Symbol=:external) -> Symbol

Register an external side-branch or experimental solver tier into `OpathEngine`.
Built-in LRFEP and enhancement tiers cannot be overridden.
"""
function register_engine_tier!(
    tier::Symbol,
    handler::Function;
    tier_class::Symbol=:side_branch,
    tier_family::Symbol=:side_branch,
    plugin::Symbol=:external,
)::Symbol
    if tier in _ENGINE_CANONICAL_TIERS || tier === :lrfep
        throw(ArgumentError("cannot override built-in engine tier :$tier"))
    end
    tier_class in (:side_branch, :experimental) ||
        throw(ArgumentError("tier_class must be :side_branch or :experimental, got :$tier_class"))
    tier_family in (:side_branch, :enhancement, :lrfep) ||
        throw(ArgumentError("tier_family must be :side_branch, :enhancement, or :lrfep, got :$tier_family"))
    lock(_ENGINE_TIER_REGISTRY_LOCK) do
        _ENGINE_REGISTERED_TIERS[tier] = (; handler, tier_class, tier_family, plugin)
    end
    return tier
end

"""
    unregister_engine_tier!(tier::Symbol) -> Bool

Unregister a previously registered external tier from `OpathEngine`.
"""
function unregister_engine_tier!(tier::Symbol)::Bool
    lock(_ENGINE_TIER_REGISTRY_LOCK) do
        haskey(_ENGINE_REGISTERED_TIERS, tier) || return false
        delete!(_ENGINE_REGISTERED_TIERS, tier)
        return true
    end
end

function _engine_lookup_registered(tier::Symbol)
    lock(_ENGINE_TIER_REGISTRY_LOCK) do
        return get(_ENGINE_REGISTERED_TIERS, tier, nothing)
    end
end

"""
    engine_tiers() -> NamedTuple

Return canonical `OpathEngine` tiers partitioned into `:lrfep` core solvers,
`:enhancements` foundational non-LRFEP components, `:production` (union of both),
`:experimental` comparison tiers, and dynamically registered `:side_branches`.
"""
function engine_tiers()
    snap = lock(_ENGINE_TIER_REGISTRY_LOCK) do
        copy(_ENGINE_REGISTERED_TIERS)
    end
    sorted_keys = sort!(collect(keys(snap)); by=string)
    reg_all = Tuple(sorted_keys)
    reg_exp = Tuple(k for k in sorted_keys if snap[k].tier_class === :experimental)
    reg_sb = Tuple(k for k in sorted_keys if snap[k].tier_family === :side_branch)
    return (;
        lrfep=_ENGINE_LRFEP_TIERS,
        enhancements=_ENGINE_ENHANCEMENT_TIERS,
        production=_ENGINE_PRODUCTION_TIERS,
        experimental=(_ENGINE_EXPERIMENTAL_TIERS..., reg_exp...),
        side_branches=reg_sb,
        registered=reg_all,
        all=(_ENGINE_CANONICAL_TIERS..., reg_all...),
    )
end

"""Regime diagnosis and recommended tier produced by `engine_diagnose!`."""
struct OpathDiagnosis
    regime::Symbol
    recommended_tier::Symbol
    use_uhf_trial::Bool
    fci_dim::Union{Int,Nothing}
    homo_lumo_gap::Float64
    uhf_energy_drop::Float64
    mp2_corr::Float64
    drpa_corr::Float64
    mp2_drpa_diff::Float64
    beta::Float64
    target_tol::Float64
    rationale::String
end

"""Unified result returned by `engine_solve!` and `opath_solve(obj; tier=...)`."""
struct OpathTierResult
    tier::Symbol
    energy::Float64
    energy_se::Float64
    free_energy::Float64
    beta::Float64
    elapsed_sec::Float64
    cache_hits::Vector{Symbol}
    raw::Any
    details::NamedTuple
end

# The two-index read is the legacy view of canonical, compressed projections.
const _ActiveFactorKey = Tuple{Vector{Int},Vector{Int},Matrix{Float64},Bool}
struct _ActiveFactorCache <: AbstractDict{_ActiveFactorKey,OrbitalLRFEPFactor}
    entries::Dict{_ActiveFactorKey,OrbitalLRFEPFactor}
    canonical::Base.RefValue{Matrix{Float64}}
end
_ActiveFactorCache() = _ActiveFactorCache(Dict(), Ref(zeros(0,0)))
_active_cache_key(cache::_ActiveFactorCache, key::_ActiveFactorKey) = key
_active_cache_key(cache::_ActiveFactorCache, key::Tuple{AbstractVector{Int},AbstractVector{Int}}) =
    (collect(Int, key[1]), collect(Int, key[2]), cache.canonical[], true)
Base.iterate(cache::_ActiveFactorCache, state...) = iterate(cache.entries, state...)
Base.getindex(cache::_ActiveFactorCache, key::_ActiveFactorKey) = cache.entries[key]
Base.getindex(cache::_ActiveFactorCache, key::Tuple{AbstractVector{Int},AbstractVector{Int}}) =
    cache.entries[_active_cache_key(cache, key)]
Base.haskey(cache::_ActiveFactorCache, key::_ActiveFactorKey) = haskey(cache.entries, key)
Base.haskey(cache::_ActiveFactorCache, key::Tuple{AbstractVector{Int},AbstractVector{Int}}) =
    haskey(cache.entries, _active_cache_key(cache, key))
Base.get(cache::_ActiveFactorCache, key::_ActiveFactorKey, default) = get(cache.entries, key, default)
Base.get(cache::_ActiveFactorCache, key::Tuple{AbstractVector{Int},AbstractVector{Int}}, default) =
    get(cache.entries, _active_cache_key(cache, key), default)
Base.get(f::Union{Function,Type}, cache::_ActiveFactorCache, key::_ActiveFactorKey) = get(f, cache.entries, key)
Base.get(f::Union{Function,Type}, cache::_ActiveFactorCache, key::Tuple{AbstractVector{Int},AbstractVector{Int}}) =
    get(f, cache.entries, _active_cache_key(cache, key))
Base.length(cache::_ActiveFactorCache) = length(cache.entries)
Base.empty!(cache::_ActiveFactorCache) = (empty!(cache.entries); cache.canonical[] = zeros(0,0); cache)

"""
    OpathEngine

Stateful multi-fidelity solver engine built around LRFEP core tiers (`:small_p`,
`:contour`, `:phaseless`, `:multidet_phaseless`, `:adaptive`,
`:fci`, `:auto`) and the HF reference (`:hf`), with pluggable hook registration for external
side-branch plugins and automatic intermediate state caching and reuse.
For a differential calculation, pass two engines to `engine_solve_diff!`.
"""
mutable struct OpathEngine
    name::String
    source_kind::Symbol
    source::Any
    n_up::Int
    n_dn::Int
    M::Int
    source_options::NamedTuple
    source_cache::Any
    ham_cache::Union{Nothing,ISDFHamiltonian}
    factor_cache::Union{Nothing,OrbitalLRFEPFactor}
    hf_cache::Dict{Tuple{Float64,Bool,Float64},Any}
    plugin_caches::Dict{Symbol,Dict{Tuple,Any}}
    active_cache::_ActiveFactorCache
    diagnosis_cache::Dict{Tuple{Bool,Float64,Float64,Bool,Int,Int},OpathDiagnosis}
    results::Dict{Symbol,OpathTierResult}
    history::Vector{OpathTierResult}
    build_times::Dict{Symbol,Float64}
end

# Extensions define source-specific builders by dispatching on the engine source.
function _engine_build_ham! end
function _engine_build_factor! end

_engine_prefers_factor(source) = false
_engine_has_separated_fragments(source) = false

function _engine_from_source(source, kind, n_up, n_dn, M, name;
    options=(;), ham=nothing, factor=nothing)
    times = Dict{Symbol,Float64}()
    ham === nothing || (times[:ham] = 0.0)
    factor === nothing || (times[:factor] = 0.0)
    return OpathEngine(
        String(name), kind, source, n_up, n_dn, M, options, nothing, ham, factor,
        Dict{Tuple{Float64,Bool,Float64},Any}(),
        Dict{Symbol,Dict{Tuple,Any}}(), _ActiveFactorCache(),
        Dict{Tuple{Bool,Float64,Float64,Bool,Int,Int},OpathDiagnosis}(),
        Dict{Symbol,OpathTierResult}(), OpathTierResult[], times,
    )
end

"""
    opath_engine(ham::ISDFHamiltonian, n_up, n_dn; name="isdf_system")
    opath_engine(factor::OrbitalLRFEPFactor, n_up, n_dn; name="factor_system")
    opath_engine(path::AbstractString[, n_up, n_dn]; name=basename(path))

Create a stateful solver for a fixed spin sector. Paths accept FCIDUMP
(`FCIDUMP`, `.fcidump`, or `.fcidump.txt`) and binary density-fitting data
(`.df` or `.opathdf`). Use the spin populations from the file or override both.
"""
function opath_engine(ham::ISDFHamiltonian, n_up::Int, n_dn::Int; name::AbstractString="isdf_system")
    _validate_isdf_spin(ham.M, n_up, n_dn)
    return _engine_from_source(ham, :isdf, n_up, n_dn, ham.M, name; ham)
end

function opath_engine(factor::OrbitalLRFEPFactor, n_up::Int, n_dn::Int; name::AbstractString="factor_system")
    _validate_isdf_spin(factor.M, n_up, n_dn)
    return _engine_from_source(factor, :factor, n_up, n_dn, factor.M, name; factor)
end

function _engine_path_format(path)
    low = lowercase(basename(path))
    if low == "fcidump" || endswith(low, ".fcidump") || endswith(low, ".fcidump.txt")
        return Val(:fcidump)
    elseif endswith(low, ".df") || endswith(low, ".opathdf") || endswith(low, ".oapthdf")
        return Val(:df)
    end
    extension = splitext(low)[2]
    return Val(Symbol(isempty(extension) ? "" : extension[2:end]))
end

function _engine_read_input(kind, path, args...; kwargs...)
    throw(ArgumentError("unsupported Hamiltonian file format: $path"))
end

function _engine_read_input(kind::Union{Val{:fcidump},Val{:df}}, path, args...;
    name::Union{Nothing,AbstractString}=nothing)
    input = kind isa Val{:fcidump} ? read_fcidump(path) : read_df_isdf(path)
    n_up, n_dn = if isempty(args)
        (input.n_up, input.n_dn)
    elseif length(args) == 2
        (Int(args[1]), Int(args[2]))
    else
        throw(ArgumentError("provide both spin populations when overriding the file header"))
    end
    return opath_engine(input.ham, n_up, n_dn; name=something(name, basename(path)))
end

opath_engine(path::AbstractString, args...; kwargs...) =
    _engine_read_input(_engine_path_format(path), path, args...; kwargs...)


@inline function _engine_push_hit!(hits::Vector{Symbol}, sym::Symbol)
    sym in hits || push!(hits, sym)
    return hits
end

@inline function _engine_normalize_tier(tier::Symbol)::Symbol
    tier === :lrfep && return :adaptive
    if tier in _ENGINE_CANONICAL_TIERS || _engine_lookup_registered(tier) !== nothing
        return tier
    end
    throw(ArgumentError(
        "unknown solver tier :$tier; available tiers are $(engine_tiers().all). " *
        "Load optional side-branch plugins to register external tiers.",
    ))
end
