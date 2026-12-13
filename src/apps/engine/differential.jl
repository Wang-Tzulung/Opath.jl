function _endpoint_trial(rep, engine, hf, kwargs)
    keys = (:n_dets, :active_orbitals, :core_orbitals, :n_active_occ, :n_active_vir, :orbital_rotation)
    options = (; (k => kwargs[k] for k in keys if get(kwargs, k, nothing) !== nothing)...)
    return lrfep_multidet_trial(rep, engine.n_up, engine.n_dn; hf, options...)
end

"""
    engine_solve_diff!(a, b; tier=:phaseless, trial1=nothing, trial2=nothing, kwargs...)

Estimate E₂ − E₁ for two engines with matching spin populations. Supply
`orbital_overlap` when the orbital bases differ. With `:multidet_phaseless`,
build missing trials at the corresponding endpoints. The default tier also
accepts explicit multideterminant trials. Inspect `delta_energy`, `delta_se`
and `paired_blocks` together. A small paired error does not bound trial bias.
"""
function engine_solve_diff!(a::OpathEngine, b::OpathEngine;
    tier=:phaseless, trial1=nothing, trial2=nothing, kwargs...,
)
    (a.n_up, a.n_dn) == (b.n_up, b.n_dn) || throw(ArgumentError("electron sectors differ"))
    tier in (:phaseless, :multidet_phaseless) || throw(ArgumentError("unsupported differential tier $tier"))
    require_factor = tier === :multidet_phaseless && get(kwargs, :backend, :auto) === :thc
    left = _engine_best_rep!(a, Symbol[]; require_factor)
    right = _engine_best_rep!(b, Symbol[]; require_factor)

    if tier === :multidet_phaseless
        if isnothing(trial1)
            trial1 = _endpoint_trial(left, a, get(kwargs, :trial_hf1, nothing), kwargs)
        end
        if isnothing(trial2)
            trial2 = _endpoint_trial(right, b, get(kwargs, :trial_hf2, nothing), kwargs)
        end
        # The rotation has already been applied by the trial builder.
        kwargs = (; (k => v for (k, v) in pairs(kwargs) if k !== :orbital_rotation)...)
    end
    return lrfep_differential(left, right, a.n_up, a.n_dn; trial1, trial2, kwargs...)
end

engine_solve_diff!(a, b, n_up::Int, n_dn::Int; kwargs...) =
    lrfep_differential(a, b, n_up, n_dn; kwargs...)
