function _solve_builtin!(::Val{:small_p}, eng, hits, beta, t0, kwargs)
    beta_use = isinf(beta) ? Float64(get(kwargs, :default_beta, 10.0)) : beta
    P = Int(get(kwargs, :P, 4))
    max_paths = Int(get(kwargs, :max_paths, 2048))
    batch_paths = Int(get(kwargs, :batch_paths, 256))
    max_time_sec = Float64(get(kwargs, :max_time_sec, 10.0))
    seed = Int(get(kwargs, :seed, 42))
    centering = Symbol(get(kwargs, :centering, :hartree))
    factor = _engine_ensure_factor!(eng, hits)
    raw = lrfep_small_p_sample(factor, eng.n_up, eng.n_dn, beta_use;
        P, max_paths, batch_paths, max_time_sec, seed, centering)
    res = OpathTierResult(
        :small_p, raw.energy, raw.energy_se, raw.free_energy, beta_use,
        (time_ns() - t0) * 1.0e-9, hits, raw,
        (; raw.P, raw.n_paths, raw.ess, raw.avg_phase, raw.stop_reason,
           requested_beta=beta),
    )
    return _engine_record!(eng, res)
end

function _solve_builtin!(::Val{:contour}, eng, hits, beta, t0, kwargs)
    beta_use = isinf(beta) ? Float64(get(kwargs, :default_beta, 5.0)) : beta
    P = Int(get(kwargs, :P, 4))
    n_paths = Int(get(kwargs, :n_paths, 512))
    seed = Int(get(kwargs, :seed, 42))
    mode = Symbol(get(kwargs, :mode, :rpa_smooth))
    alpha = Float64(get(kwargs, :alpha, 1.0))
    radius = Float64(get(kwargs, :radius, 3.5))
    n_opt_iters = Int(get(kwargs, :n_opt_iters, 8))
    n_opt_paths = Int(get(kwargs, :n_opt_paths, 96))
    n_val_paths = Int(get(kwargs, :n_val_paths, 128))
    factor = _engine_ensure_factor!(eng, hits)
    hf = _engine_ensure_hf!(eng, hits; beta=beta_use, unrestricted=false)
    raw = lrfep_contour_sample(factor, eng.n_up, eng.n_dn, beta_use;
        P, n_paths, seed, mode, alpha, radius, n_opt_iters, n_opt_paths, n_val_paths, hf)
    shift_improved = raw.shift_info === nothing ? false : raw.shift_info.improved
    res = OpathTierResult(
        :contour, raw.energy, raw.energy_se, raw.free_energy, beta_use,
        (time_ns() - t0) * 1.0e-9, hits, raw,
        (; raw.mode, raw.P, raw.n_paths, raw.ess, raw.ess_ratio, raw.avg_phase,
           raw.opt_sec, raw.setup_sec, raw.sample_sec, shift_improved, requested_beta=beta),
    )
    return _engine_record!(eng, res)
end

function _solve_builtin!(::Val{:adaptive}, eng, hits, beta, t0, kwargs)
    beta_use = isinf(beta) ? Float64(get(kwargs, :default_beta, 12.0)) : beta
    factor = _engine_ensure_factor!(eng, hits)
    adaptive_extra = (; [k => v for (k, v) in pairs(kwargs)
                         if k in (:tol, :centering, :energy_estimator, :use_richardson, :P_init, :P_min,
                                  :P_max, :batch_paths, :min_paths, :max_paths, :min_ess, :max_time_sec,
                                  :seed, :warn_on_fuse)]...)
    sol = lrfep_solve_adaptive(factor, eng.n_up, eng.n_dn, beta_use; adaptive_extra...)
    res = OpathTierResult(
        :adaptive, sol.energy, sol.energy_se, sol.free_energy, beta_use,
        (time_ns() - t0) * 1.0e-9, hits, sol,
        (; sol.converged, sol.stop_reason, sol.ess, sol.P_coarse, sol.P_fine,
           sol.n_paths_used, actual_backend=sol.details.actual_backend, requested_beta=beta),
    )
    return _engine_record!(eng, res)
end

function _solve_builtin!(::Val{:gaussian_cv}, eng, hits, beta, t0, kwargs)
    beta_use = isinf(beta) ? Float64(get(kwargs, :default_beta, 5.0)) : beta
    P = Int(get(kwargs, :P, 4))
    n_pairs = Int(get(kwargs, :n_pairs, 256))
    seed = Int(get(kwargs, :seed, 42))
    centering = Symbol(get(kwargs, :centering, :hartree))
    factor = _engine_ensure_factor!(eng, hits)
    hf = _engine_ensure_hf!(eng, hits; beta=beta_use, unrestricted=false)
    raw = lrfep_gaussian_cv_sample(factor, eng.n_up, eng.n_dn, beta_use;
        P, n_pairs, seed, centering, hf)
    res = OpathTierResult(
        :gaussian_cv, raw.energy_cv, raw.se_cv, NaN, beta_use,
        (time_ns() - t0) * 1.0e-9, hits, raw,
        (; raw.energy_plain, raw.se_plain, raw.vrf_cv, raw.vrf_anti, raw.avg_phase,
           raw.ess_plain, raw.setup_sec, raw.sample_sec, raw.ols_sec,
           P=raw.P, n_paths=raw.n_paths, requested_beta=beta),
    )
    return _engine_record!(eng, res)
end

function _solve_builtin!(::Val{:spa}, eng, hits, beta, t0, kwargs)
    beta_use = isinf(beta) ? Float64(get(kwargs, :default_beta, 2.0)) : beta
    n_pairs = Int(get(kwargs, :n_pairs, 512))
    seed = Int(get(kwargs, :seed, 42))
    antithetic = Bool(get(kwargs, :antithetic, true))
    centering = Symbol(get(kwargs, :centering, :hartree))
    rep = _engine_best_rep!(eng, hits)
    hf = centering === :hartree ? _engine_ensure_hf!(eng, hits; beta=beta_use, unrestricted=false) : nothing
    raw = lrfep_spa_sample(rep, eng.n_up, eng.n_dn, beta_use;
        n_pairs, seed, antithetic, centering, hf)
    res = OpathTierResult(
        :spa, raw.energy, raw.energy_se, raw.free_energy, beta_use,
        (time_ns() - t0) * 1.0e-9, hits, raw,
        (; raw.avg_phase, raw.ess, raw.n_paths, raw.antithetic_used, requested_beta=beta),
    )
    return _engine_record!(eng, res)
end
