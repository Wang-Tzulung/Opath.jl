function _engine_rotate_hf(hf, U::Matrix{Float64})
    gu = transpose(U) * hf.gamma_up * U
    gu = 0.5 .* (gu .+ transpose(gu))
    gd = transpose(U) * hf.gamma_dn * U
    gd = 0.5 .* (gd .+ transpose(gd))
    return (;
        energy=hf.energy,
        free_energy=hf.free_energy,
        beta=hf.beta,
        C_up=transpose(U) * hf.C_up,
        C_dn=transpose(U) * hf.C_dn,
        gamma_up=gu,
        gamma_dn=gd,
        eps_up=hf.eps_up,
        eps_dn=hf.eps_dn,
        occ_up=hf.occ_up,
        occ_dn=hf.occ_dn,
    )
end

"""
    engine_solve!(eng::OpathEngine, tier::Symbol=:auto; beta=Inf, active_solver=:auto, kwargs...)

Solve `eng` at the requested accuracy tier and reuse cached intermediates. See
[`engine_tiers`](@ref) for the supported tiers.

Use `:hf` or `:fci` for references, `:phaseless` or `:multidet_phaseless` for
zero-temperature projection, and `:small_p`, `:contour` or `:adaptive` with an
explicit positive inverse temperature for thermal sampling. With `:auto`,
inspect the returned `tier` and `details.diagnosis`. The routing parameter
`target_tol` is independent of the adaptive sampling tolerance `tol`.
Use `engine_solve_diff!` for a pair of Hamiltonians.
"""
function engine_solve!(eng::OpathEngine, tier::Symbol=:auto;
    beta::Real=Inf, active_solver::Symbol=:auto, kwargs...,
)::OpathTierResult
    t0 = time_ns()
    canon = _engine_normalize_tier(tier)
    bf = Float64(beta)
    hits = Symbol[]

    if canon === :auto
        target_tol = Float64(get(kwargs, :target_tol, 2.0e-3))
        allow_fci = Bool(get(kwargs, :allow_fci, true))
        max_fci_dim = Int(get(kwargs, :max_fci_dim, 2500))
        n_omega_diag = Int(get(kwargs, :n_omega, 32))
        diag = engine_diagnose!(eng; beta=bf, target_tol, allow_fci, max_fci_dim, n_omega=n_omega_diag)
        fwd_pairs = Pair{Symbol,Any}[k => v for (k, v) in pairs(kwargs)
                     if !(k in (:target_tol, :allow_fci, :max_fci_dim))]
        if diag.recommended_tier === :phaseless && !haskey(kwargs, :unrestricted)
            push!(fwd_pairs, :unrestricted => diag.use_uhf_trial)
            diag.use_uhf_trial && !haskey(kwargs, :mix_angle) && push!(fwd_pairs, :mix_angle => 0.35)
        end
        res = engine_solve!(eng, diag.recommended_tier; beta=bf, active_solver, NamedTuple(fwd_pairs)...)
        return OpathTierResult(
            res.tier, res.energy, res.energy_se, res.free_energy, res.beta,
            res.elapsed_sec, res.cache_hits, res.raw,
            merge(res.details, (; requested_tier=:auto, diagnosis=diag)),
        )
    end

    reg = _engine_lookup_registered(canon)
    if reg !== nothing
        options = active_solver === :auto ? (; kwargs...) : (; kwargs..., active_solver)
        res = reg.handler(eng, hits; beta=bf, options...)::OpathTierResult
        return _engine_record!(eng, res;
            tier_class=reg.tier_class, tier_family=reg.tier_family, plugin=reg.plugin)
    end

    # Each built-in solver owns its defaults, output fields and cache record.
    return _solve_builtin!(Val(canon), eng, hits, bf, t0, kwargs)
end

"""
    engine_escalate!(eng::OpathEngine; tiers=(:hf, :phaseless),
                     beta=Inf, stop_diff=nothing, tier_kwargs=Dict(), kwargs...)

Run a sequence of accuracy tiers on `eng`, reusing all cached intermediates across
steps. When `stop_diff` is set, stops early as soon as two consecutive correlated
tiers agree within `stop_diff` (in Hartree).
"""
function engine_escalate!(
    eng::OpathEngine;
    tiers=(:hf, :phaseless),
    beta::Real=Inf,
    stop_diff::Union{Nothing,Real}=nothing,
    tier_kwargs=Dict{Symbol,NamedTuple}(),
    kwargs...,
)
    tier_list = collect(Symbol, tiers)
    isempty(tier_list) && throw(ArgumentError("tiers must be nonempty"))
    sd = stop_diff === nothing ? nothing : _lrfep_positive(Float64(stop_diff), "stop_diff")
    trajectory = OpathTierResult[]
    stopped_early = false

    for t in tier_list
        specific = haskey(tier_kwargs, t) ? tier_kwargs[t] : NamedTuple()
        merged = merge(NamedTuple(kwargs), NamedTuple(specific))
        res = engine_solve!(eng, t; beta, merged...)
        push!(trajectory, res)
        if sd !== nothing && length(trajectory) >= 2 && trajectory[end - 1].tier !== :hf
            if abs(trajectory[end].energy - trajectory[end - 1].energy) <= sd
                stopped_early = true
                break
            end
        end
    end
    return (; trajectory, final=trajectory[end], stopped_early, engine=eng)
end

"""Return a structured summary of cached representations and tier trajectory on `eng`."""
function engine_summary(eng::OpathEngine)
    return (;
        eng.name,
        eng.source_kind,
        M=eng.M,
        spin=(eng.n_up, eng.n_dn),
        cached=(
            source=eng.source_cache !== nothing,
            ham=eng.ham_cache !== nothing,
            factor=eng.factor_cache !== nothing,
            n_hf=length(eng.hf_cache),
            plugin_entries=Dict(t => length(cache) for (t, cache) in eng.plugin_caches),
            n_active=length(eng.active_cache),
        ),
        build_times=copy(eng.build_times),
        tiers_run=[r.tier for r in eng.history],
        history=eng.history,
    )
end

"""Clear solver caches on `eng`. Set `keep_frontend=false` to also drop cached source intermediates and derived Hamiltonian representations."""
function engine_clear_cache!(eng::OpathEngine; keep_frontend::Bool=true)
    empty!(eng.hf_cache)
    empty!(eng.plugin_caches)
    empty!(eng.active_cache)
    empty!(eng.diagnosis_cache)
    empty!(eng.results)
    empty!(eng.history)
    if !keep_frontend
        eng.source_cache = nothing
        eng.ham_cache = (eng.source_kind === :isdf ? (eng.source::ISDFHamiltonian) : nothing)
        eng.factor_cache = (eng.source_kind === :factor ? (eng.source::OrbitalLRFEPFactor) : nothing)
    end
    return eng
end

# ---------------------------------------------------------------------------
# Top-level solver entry points
# ---------------------------------------------------------------------------

"""
    opath_solve(source, args...; tier=:auto, kwargs...)

Solve an engine, orbital Hamiltonian, factor, or integral file with the selected
solver tier. For a new input, `return_engine=true` also returns its reusable engine.
"""
function opath_solve(eng::OpathEngine; tier::Symbol=:auto, kwargs...)::OpathTierResult
    return engine_solve!(eng, tier; kwargs...)
end

function opath_solve(
    obj::Union{ISDFHamiltonian,OrbitalLRFEPFactor}, n_up::Integer, n_dn::Integer;
    tier::Symbol=:auto, return_engine::Bool=false,
    name::AbstractString=obj isa ISDFHamiltonian ? "isdf_system" : "factor_system",
    kwargs...,
)
    eng = opath_engine(obj, Int(n_up), Int(n_dn); name)
    return _engine_solve_input(eng, tier, return_engine; kwargs...)
end

function opath_solve(path::AbstractString, args...; kwargs...)
    return _engine_solve_path(_engine_path_format(path), path, args...; kwargs...)
end

function _engine_solve_path(kind, path, args...; tier::Symbol=:auto,
    return_engine::Bool=false, name::Union{Nothing,AbstractString}=nothing, kwargs...)
    eng = _engine_read_input(kind, path, args...; name)
    return _engine_solve_input(eng, tier, return_engine; kwargs...)
end

function _engine_solve_input(eng, tier, return_engine; kwargs...)
    result = engine_solve!(eng, tier; kwargs...)
    return return_engine ? (; result, engine=eng) : result
end
