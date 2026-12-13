function _solve_builtin!(::Val{:hf}, eng, hits, beta, t0, kwargs)
    unrestricted = Bool(get(kwargs, :unrestricted, false))
    mix_angle = Float64(get(kwargs, :mix_angle, unrestricted ? 0.35 : 0.0))
    hf_extra = (; [k => v for (k, v) in pairs(kwargs) if k in (:max_iter, :tol_scf, :damping, :use_diis, :diis_space)]...)
    hf = _engine_ensure_hf!(eng, hits; beta=beta, unrestricted, mix_angle, hf_extra...)
    res = OpathTierResult(
        :hf, hf.energy, 0.0, hf.free_energy, hf.beta,
        (time_ns() - t0) * 1.0e-9, hits, hf,
        (; unrestricted, converged=hf.converged, iters=hf.iters, entropy=hf.entropy),
    )
    return _engine_record!(eng, res)
end

function _solve_builtin!(::Val{:fci}, eng, hits, beta, t0, kwargs)
    ham = _engine_ensure_ham!(eng, hits)
    max_fci_dim = Int(get(kwargs, :max_fci_dim, 2500))
    eng.M <= 64 || throw(ArgumentError("FCI orbital count $(eng.M) exceeds Core limit 64"))
    fci_cap = min(max_fci_dim, 2500)
    d_raw = _isdf_sector_dimension(eng.M, eng.n_up, eng.n_dn)
    d_raw <= fci_cap ||
        throw(ArgumentError("FCI sector dimension $d_raw exceeds limit $fci_cap"))
    dim = Int(d_raw)
    raw = isinf(beta) ?
        solve_fci_isdf(ham, eng.n_up, eng.n_dn) :
        solve_isdf_thermal_fci(ham, eng.n_up, eng.n_dn, beta)
    free_e = isinf(beta) ? raw.energy : raw.free_energy
    res = OpathTierResult(
        :fci, raw.energy, 0.0, free_e, beta,
        (time_ns() - t0) * 1.0e-9, hits, raw,
        (; dim, logZ=(isinf(beta) ? nothing : raw.logZ)),
    )
    return _engine_record!(eng, res)
end
