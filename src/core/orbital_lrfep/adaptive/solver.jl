# Refine the grid and allocate the remaining sampling budget.

function _lrfep_initial_P(centered::_LRFEPCompactCentered, beta::Float64, cfg::LRFEPAdaptiveConfig)
    cfg.P_init !== nothing && return cfg.P_init
    vals = eigvals(Symmetric(centered.factor.H1_eff))
    eig_span = isempty(vals) ? 1.0 : max(1.0, last(vals) - first(vals))
    upper = 2 * fld(clamp(32, cfg.P_min, cfg.P_max ÷ 2), 2)
    half_P = clamp(0.35 * beta * sqrt(eig_span / max(cfg.tol, 1.0e-4)), cfg.P_min / 2, upper / 2)
    return 2 * ceil(Int, half_P)
end

function _lrfep_initial_P(centered::OrbitalLRFEPFactor, beta::Float64, cfg::LRFEPAdaptiveConfig)
    return _lrfep_initial_P(_lrfep_as_compact(centered), beta, cfg)
end

function Base.show(io::IO, ::MIME"text/plain", s::LRFEPAdaptiveSolution)
    print(io, "LRFEPAdaptiveSolution  ", s.converged ? "converged" : "stopped",
        " (", s.stop_reason, ")",
        "\n  energy=", s.energy, " Ha  SE=", s.energy_se, " Ha",
        "\n  estimated error=", s.achieved_err, " Ha  tolerance=", s.tol, " Ha",
        "\n  paths=", s.n_paths_used, "  ESS=", s.ess)
    phase = get(s.details, :avg_phase, nothing)
    phase isa Real && print(io, "  average phase=", phase)
    print(io, "\n  elapsed=", round(s.elapsed_sec; digits=3), " s")
    backend = get(s.details, :actual_backend, nothing)
    backend isa Symbol && print(io, "  backend=", backend)
    return nothing
end

function _lrfep_adaptive_deadline(start_ns::UInt64, max_time_sec::Float64)
    budget_ns = max_time_sec * 1.0e9
    budget_ns < Float64(typemax(UInt64) - start_ns) || return typemax(UInt64)
    return start_ns + round(UInt64, budget_ns)
end

function _lrfep_cpu_details(requested_backend, delegation_reason, spread0, replays, fallbacks,
    elapsed, cfg)
    return (; requested_backend, actual_backend=:cpu, delegation_reason, spread0,
        udv_threshold=_LRFEP_UDV_THRESHOLD, udv_replay_count=replays,
        endpoint_fallback_count=fallbacks, deadline_overshoot_sec=max(0.0, elapsed - cfg.max_time_sec))
end

const _LRFEP_EMPTY_EVALUATION = (;
    energy=NaN, free_energy=NaN, logZ=NaN, energy_se=NaN, free_energy_se=NaN,
    trotter_err=Inf, u_coarse=0.0, u_fine=0.0, se_fine=0.0, dU_trot=0.0, se_trot=0.0,
    bias_removed=0.0, Z_mean_f=0.0, Z_mean_grid=:fine, avg_phase=0.0, max_w_frac=0.0,
    ess=0.0, valid=false,
)

"""
    lrfep_solve_adaptive(factor_or_ham, n_up, n_dn, beta; tol=:medium, centering=:hartree, ...)

Solve finite-temperature orbital LRFEP to a requested target accuracy `tol`
(`:loose` = 10 mHa, `:medium` = 5 mHa, `:chemical` = 1.6 mHa, `:sub_mha` = 0.5 mHa,
or custom positive Float64 in Hartree). Uses zero-bias thermal Hartree–Fock saddle-point
centering, paired Brownian-tree `(P, 2P)` Trotter refinement + Richardson extrapolation,
two-stage coarse/fine transition when Trotter bias is subdominant, block Quenouille jackknife
`O(1/L)` bias removal, and adaptive batch sampling with circuit breakers.
The default `energy_estimator=:analytic` inserts the physical Hamiltonian in
the canonical trace at `beta`. Set `energy_estimator=:fd` for a temperature
derivative whose error estimate includes the finite-difference contribution.
Noninteracting orbital Hamiltonians without shell dressing use the canonical thermal trace directly.
For sampled solves, `max_time_sec` limits the launch of new microbatches.
The Hamiltonian overload accepts `frozen_core`, the number of
lowest-index spatial orbitals to keep doubly occupied.
`details.Z_mean_fine` is the unshifted mean partition weight at the lower
finite-difference endpoint of the grid identified by `details.Z_mean_grid`.
With the analytic estimator it is the unshifted mean at `beta`.
"""
function lrfep_solve_adaptive(
    factor::OrbitalLRFEPFactor, n_up::Int, n_dn::Int, beta::Real;
    tol::Union{Real,Symbol}=:medium,
    centering::Symbol=:hartree,
    energy_estimator::Symbol=:analytic,
    use_richardson::Bool=true,
    P_init::Union{Nothing,Int}=nothing,
    P_min::Int=8,
    P_max::Int=128,
    batch_paths::Int=256,
    min_paths::Int=256,
    max_paths::Int=(energy_estimator === :analytic ? 65_536 : 16_384),
    min_ess::Real=24.0,
    max_time_sec::Real=25.0,
    seed::Int=42,
    warn_on_fuse::Bool=false,
    config::Union{Nothing,LRFEPAdaptiveConfig}=nothing,
    _t_start_ns::UInt64=time_ns(),
    _requested_backend::Symbol=:cpu,
    _delegation_reason::Symbol=:none,
)::LRFEPAdaptiveSolution
    t_start = _t_start_ns
    _validate_isdf_spin(factor.M, n_up, n_dn)
    bf = _orbital_beta(beta)
    cfg = config === nothing ? LRFEPAdaptiveConfig(;
        tol, centering, energy_estimator, use_richardson, P_init, P_min, P_max,
        batch_paths, min_paths, max_paths, min_ess, max_time_sec, seed, warn_on_fuse
    ) : config

    deadline_ns = _lrfep_adaptive_deadline(t_start, cfg.max_time_sec)
    if factor.R_eff == 0 && factor.shell_M === nothing
        exact = _lrfep_adaptive_exact_thermo(factor, n_up, n_dn, bf)
        converged = isfinite(exact.energy) && exact.roundoff <= cfg.tol
        stop_reason = converged ? :target_reached : :roundoff_limit
        elapsed = (time_ns() - t_start) * 1.0e-9
        details = (;
            config=cfg, centering=cfg.centering, grid_mode=:analytic, max_w_frac=0.0,
            P_stages=0, u_coarse=exact.energy, u_fine=exact.energy, se_fine=0.0,
            dU_trot=0.0, se_trot=0.0, bias_removed=0.0,
            Z_mean_f=exp(exact.logZ), Z_mean_fine=exp(exact.logZ), Z_mean_grid=:analytic,
            fd_step=0.0, fd_err_est=0.0, roundoff_err_est=exact.roundoff,
            avg_phase=1.0,
            _lrfep_cpu_details(_requested_backend, _delegation_reason, 0.0, 0, 0, elapsed, cfg)...,
        )
        return LRFEPAdaptiveSolution(exact.energy, exact.free_energy, exact.logZ, 0.0, 0.0,
            0.0, exact.roundoff, cfg.tol, converged, stop_reason, 0, 0, 0, 0, Inf, bf, elapsed, details)
    end

    analytic = cfg.energy_estimator === :analytic
    expired = time_ns() >= deadline_ns
    centered = expired ? nothing : _lrfep_apply_centering_compact(factor, n_up, n_dn, bf, cfg.centering)
    P_c = expired ? something(cfg.P_init, cfg.P_min) : _lrfep_initial_P(centered, bf, cfg)
    h, fd_err_est = analytic || expired ? (0.0, 0.0) :
        _lrfep_adaptive_fd_step(centered, n_up, n_dn, bf, cfg.tol)
    initial_factor = expired ? factor : centered.factor
    eig = factor.R_eff == 0 && expired ? nothing : eigen(Symmetric(initial_factor.H1_eff))
    spread = eig === nothing ? 0.0 : (bf + h) * _lrfep_udv_energy_span(eig, initial_factor)
    spread0 = iszero(factor.R_eff) ? 0.0 : spread
    data = analytic && time_ns() < deadline_ns ? _lrfep_wick_data(factor) : nothing
    acc = analytic ? _LRFEPAnalyticAccum(P_c) : _LRFEPPairedAccum(P_c, h)
    rng = Xoshiro(cfg.seed)
    n_partial_init = (n_up == factor.M ? 0 : n_up) + (n_dn == factor.M ? 0 : n_dn)
    udv_static = n_partial_init > 0 && spread > _LRFEP_UDV_THRESHOLD
    micro_cap = udv_static ?
        min(cfg.batch_paths, factor.M >= 16 ? 4 : 8) :
        clamp(cfg.batch_paths, 32, max(32, 4 * nthreads()))

    total_drawn = 0
    udv_replays = 0
    endpoint_fallbacks = 0
    stage = 0
    grid_mode = :paired
    locked_trot_err = 0.0
    confirmed_once = false
    last_eval = nothing
    stop_reason = :max_paths_fuse
    converged = false

    while true
        if time_ns() >= deadline_ns
            stop_reason = :max_time_fuse
            break
        end
        cur_L = _lrfep_adaptive_path_count(acc, grid_mode)
        step_batch = cur_L == 0 ? min(cfg.min_paths, cfg.max_paths - total_drawn) :
                     min(cfg.batch_paths, cfg.max_paths - total_drawn)
        if step_batch <= 0
            stop_reason = :max_paths_fuse
            break
        end
        batch_options = (; deadline_ns, micro_cap, eig, spread)
        if analytic && grid_mode === :paired
            _lrfep_paired_analytic_batch!(acc, centered, data, n_up, n_dn, bf, step_batch, rng; batch_options...)
        elseif analytic
            _lrfep_single_analytic_batch!(acc, centered, data, n_up, n_dn, bf, step_batch, rng, grid_mode; batch_options...)
        elseif grid_mode === :paired
            _lrfep_paired_brownian_batch!(acc, centered, n_up, n_dn, bf, step_batch, rng; batch_options...)
        else
            _lrfep_single_brownian_batch!(acc, centered, n_up, n_dn, bf, step_batch, rng, grid_mode; batch_options...)
        end
        L = _lrfep_adaptive_path_count(acc, grid_mode)
        total_drawn += L - cur_L
        if L > cur_L
            last_eval = _lrfep_evaluate_paired_accum(acc, bf, cfg.use_richardson; grid_mode, locked_trot_err)
        end
        if time_ns() >= deadline_ns
            stop_reason = :max_time_fuse
            break
        end

        if L >= max(32, min(cfg.min_paths, 2 * cfg.batch_paths)) && (!last_eval.valid || last_eval.ess < 2.5)
            stop_reason = :phase_wall_fuse
            break
        end

        reliable = last_eval.valid && L >= cfg.min_paths &&
            last_eval.ess >= cfg.min_ess && last_eval.max_w_frac <= 0.15
        if grid_mode === :paired && reliable
            delta = abs(last_eval.dU_trot)
            se_trot = last_eval.se_trot
            raw_trot_bias = _lrfep_trotter_estimate(delta, 0.0, cfg.use_richardson)
            needs_fine_P = delta > 2.0 * se_trot && raw_trot_bias > 0.35 * cfg.tol &&
                P_c <= cfg.P_max ÷ 4 && cfg.max_paths - total_drawn >= cfg.min_paths &&
                fd_err_est < cfg.tol

            if needs_fine_P
                if time_ns() >= deadline_ns
                    stop_reason = :max_time_fuse
                    break
                end
                P_c = 2 * P_c
                stage += 1
                udv_replays += acc.udv_replay_count
                endpoint_fallbacks += acc.endpoint_fallback_count
                acc = analytic ? _LRFEPAnalyticAccum(P_c) : _LRFEPPairedAccum(P_c, h)
                last_eval = nothing
                continue
            else
                fine_bound = _lrfep_trotter_estimate(delta, 0.0, false) + se_trot
                coarse_bound = 2.0 * fine_bound
                if cfg.use_richardson && coarse_bound <= 0.25 * cfg.tol
                    grid_mode, locked_trot_err = :coarse_only, coarse_bound
                elseif fine_bound <= 0.25 * cfg.tol
                    grid_mode, locked_trot_err = :fine_only, fine_bound
                end
                if grid_mode !== :paired
                    last_eval = _lrfep_evaluate_paired_accum(acc, bf, cfg.use_richardson; grid_mode, locked_trot_err)
                end
            end
        end

        se_guarded = last_eval.valid ? last_eval.energy_se * sqrt(1.0 + 16.0 / max(last_eval.ess, 1.0)) : Inf
        achieved = last_eval.valid ? (last_eval.trotter_err + fd_err_est + se_guarded) : Inf
        if last_eval.valid && L >= cfg.min_paths && last_eval.ess >= cfg.min_ess &&
           last_eval.max_w_frac <= 0.15 && achieved <= cfg.tol
            if L == cfg.min_paths && !confirmed_once && achieved > 0.75 * cfg.tol &&
               total_drawn + cfg.batch_paths <= cfg.max_paths && time_ns() < deadline_ns
                confirmed_once = true
                continue
            end
            stop_reason = :target_reached
            converged = true
            break
        end

        if total_drawn >= cfg.max_paths
            stop_reason = :max_paths_fuse
            break
        end
    end

    last_eval = something(last_eval, _LRFEP_EMPTY_EVALUATION)
    n_paths_used = _lrfep_adaptive_path_count(acc, grid_mode)
    se_guarded = !last_eval.valid ? Inf :
        last_eval.energy_se * sqrt(1.0 + 16.0 / max(last_eval.ess, 1.0))
    achieved_err = last_eval.valid ? last_eval.trotter_err + fd_err_est + se_guarded : Inf
    if !converged && cfg.warn_on_fuse
        @warn "lrfep_solve_adaptive stopped before target tol=$(cfg.tol) Ha" stop_reason achieved_err P_c n_paths=n_paths_used
    end
    elapsed = (time_ns() - t_start) * 1.0e-9
    details = (;
        config = cfg,
        centering = cfg.centering,
        grid_mode = grid_mode,
        max_w_frac = last_eval.max_w_frac,
        P_stages = stage + 1,
        u_coarse = last_eval.u_coarse,
        u_fine = last_eval.u_fine,
        se_fine = last_eval.se_fine,
        dU_trot = last_eval.dU_trot,
        se_trot = last_eval.se_trot,
        bias_removed = last_eval.bias_removed,
        Z_mean_f = last_eval.Z_mean_f,
        Z_mean_fine = last_eval.Z_mean_f,
        Z_mean_grid = last_eval.Z_mean_grid,
        fd_step = h,
        fd_err_est = fd_err_est,
        avg_phase = last_eval.avg_phase,
        _lrfep_cpu_details(_requested_backend, _delegation_reason, spread0,
            udv_replays + acc.udv_replay_count, endpoint_fallbacks + acc.endpoint_fallback_count,
            elapsed, cfg)...,
    )
    return LRFEPAdaptiveSolution(
        last_eval.energy,
        last_eval.free_energy,
        last_eval.logZ,
        last_eval.energy_se,
        last_eval.free_energy_se,
        last_eval.trotter_err,
        achieved_err,
        cfg.tol,
        converged,
        stop_reason,
        P_c,
        2 * P_c,
        n_paths_used,
        total_drawn,
        last_eval.ess,
        bf,
        elapsed,
        details,
    )
end

function lrfep_solve_adaptive(ham::ISDFHamiltonian, n_up::Int, n_dn::Int, beta::Real;
    frozen_core::Int=0, kwargs...)
    0 <= frozen_core <= min(n_up, n_dn) ||
        throw(ArgumentError("frozen_core must be between zero and min(n_up, n_dn)"))
    if frozen_core > 0
        _validate_isdf_spin(ham.M, n_up, n_dn)
        ham = freeze_core_hamiltonian(ham, frozen_core)
        n_up -= frozen_core
        n_dn -= frozen_core
    end
    factor = build_orbital_lrfep_factor(ham)
    return lrfep_solve_adaptive(factor, n_up, n_dn, beta; kwargs...)
end
