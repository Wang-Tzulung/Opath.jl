# The two trial families use different equilibration and block lengths.
# Keep all shared conversions here so single and multideterminant runs agree.
function _projection_options(kwargs; equilibration, block_length)
    optional = (:backend, :thc_propagator, :thc_t4_guard, :pure_t4_bound,
                :propagator_telemetry, :store_block_energies, :on_block)
    return (;
        dt=Float64(get(kwargs, :dt, 0.01)),
        n_walkers=Int(get(kwargs, :n_walkers, 128)),
        n_equil=Int(get(kwargs, :n_equil, equilibration)),
        n_blocks=Int(get(kwargs, :n_blocks, 20)),
        steps_per_block=Int(get(kwargs, :steps_per_block, block_length)),
        measure_every=Int(get(kwargs, :measure_every, 5)),
        ortho_every=Int(get(kwargs, :ortho_every, 5)),
        reconf_every=Int(get(kwargs, :reconf_every, 10)),
        force_bias_cap=Float64(get(kwargs, :force_bias_cap, 1.0)),
        seed=Int(get(kwargs, :seed, 42)),
        threaded=Bool(get(kwargs, :threaded, true)),
        (key => kwargs[key] for key in optional if haskey(kwargs, key))...,
    )
end

function _solve_builtin!(::Val{:phaseless}, eng, hits, beta, t0, kwargs)
    isinf(beta) || throw(ArgumentError(":phaseless is a zero-temperature (beta=Inf) tier"))
    rep = _engine_best_rep!(eng, hits)
    M = eng.M
    unrest_arg = get(kwargs, :unrestricted, false)
    unrestricted = if unrest_arg === :auto
        if eng.n_up == eng.n_dn && 1 <= eng.n_up < M
            hf_r = _engine_ensure_hf!(eng, hits; beta=Inf, unrestricted=false)
            hf_u = _engine_ensure_hf!(eng, hits; beta=Inf, unrestricted=true, mix_angle=0.35)
            (hf_r.energy - hf_u.energy) > 1.0e-4
        else
            false
        end
    else
        Bool(unrest_arg)
    end
    mix_angle = Float64(get(kwargs, :mix_angle, unrestricted ? 0.35 : 0.0))
    hf = _engine_ensure_hf!(eng, hits; beta=Inf, unrestricted, mix_angle)
    options = _projection_options(kwargs; equilibration=200, block_length=50)
    raw = lrfep_phaseless_afqmc(rep, eng.n_up, eng.n_dn;
        trial_hf=hf, unrestricted, mix_angle, options...)
    res = OpathTierResult(
        :phaseless, raw.energy, raw.energy_se, raw.energy, Inf,
        (time_ns() - t0) * 1.0e-9, hits, raw,
        (; unrestricted, raw.trial_energy, raw.avg_cos, raw.n_clipped,
           raw.n_killed, raw.dt, raw.n_walkers, raw.n_blocks, raw.propagator, raw.reblocked_se, raw.tau_int,
           (haskey(raw, :telemetry) ? (; raw.telemetry) : (;))...),
    )
    return _engine_record!(eng, res)
end

function _solve_builtin!(::Val{:multidet_phaseless}, eng, hits, beta, t0, kwargs)
    isinf(beta) || throw(ArgumentError(":multidet_phaseless is a zero-temperature (beta=Inf) tier"))
    rep = _engine_best_rep!(eng, hits)
    trial = get(kwargs, :trial, nothing)
    hf_arg = get(kwargs, :hf, nothing)
    hf_use = hf_arg === nothing ? _engine_ensure_hf!(eng, hits; beta=Inf, unrestricted=false) : hf_arg
    n_dets_arg = get(kwargs, :n_dets, nothing)
    n_dets = n_dets_arg === nothing ? nothing : Int(n_dets_arg)
    active_orbitals = get(kwargs, :active_orbitals, nothing)
    core_orbitals = get(kwargs, :core_orbitals, nothing)
    n_active_occ = get(kwargs, :n_active_occ, nothing)
    n_active_vir = get(kwargs, :n_active_vir, nothing)
    options = _projection_options(kwargs; equilibration=150, block_length=40)
    raw = lrfep_multidet_phaseless_afqmc(rep, eng.n_up, eng.n_dn;
        trial, hf=hf_use, n_dets, active_orbitals, core_orbitals,
        n_active_occ, n_active_vir, options...)
    res = OpathTierResult(
        :multidet_phaseless, raw.energy, raw.energy_se, raw.energy, Inf,
        (time_ns() - t0) * 1.0e-9, hits, raw,
        (; raw.trial_energy, raw.E_casci, raw.n_dets, raw.avg_cos, raw.n_clipped,
           raw.n_killed, raw.dt, raw.n_walkers, raw.n_blocks, raw.propagator, raw.reblocked_se, raw.tau_int,
           (haskey(raw, :telemetry) ? (; raw.telemetry) : (;))...),
    )
    return _engine_record!(eng, res)
end
