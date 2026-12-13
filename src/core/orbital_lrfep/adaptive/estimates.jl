# Combine sampled weights into energies, errors and diagnostics.

function _lrfep_ess_and_maxfrac(w)
    sum_abs = 0.0; sum_sq = 0.0; max_w = 0.0
    @inbounds for x in w
        ax = abs(x)
        sum_abs += ax
        sum_sq += ax * ax
        ax > max_w && (max_w = ax)
    end
    ess = (sum_abs > 0.0 && sum_sq > 0.0) ? (sum_abs^2 / sum_sq) : 0.0
    max_frac = sum_abs > 0.0 ? (max_w / sum_abs) : 1.0
    return ess, max_frac
end

function _lrfep_avg_phase(w::AbstractVector{Float64})::Float64
    scale = 0.0
    @inbounds for x in w
        isfinite(x) || return 0.0
        scale = max(scale, abs(x))
    end
    iszero(scale) && return 0.0

    sum_signed = 0.0
    sum_abs = 0.0
    @inbounds for x in w
        y = x / scale
        sum_signed += y
        sum_abs += abs(y)
    end
    return min(1.0, abs(sum_signed) / sum_abs)
end

function _lrfep_eval_single_grid(
    logs_lo::Vector{Float64}, signs_lo::Vector{Float64},
    logs_hi::Vector{Float64}, signs_hi::Vector{Float64},
    h::Float64, beta::Float64, locked_trot_err::Float64, is_coarse::Bool
)
    off_lo = maximum(logs_lo); off_hi = maximum(logs_hi)
    w_lo = _lrfep_scaled_values(logs_lo, signs_lo, off_lo)
    w_hi = _lrfep_scaled_values(logs_hi, signs_hi, off_hi)
    u_fn(x, y) = (x > 0 && y > 0) ? ((log(x) - log(y)) + (off_lo - off_hi)) / (2h) : NaN
    f_fn(x, y) = (x > 0 && y > 0) ? -0.5 * ((log(x) + off_lo) + (log(y) + off_hi)) / beta : NaN
    ess, max_w_frac = _lrfep_ess_and_maxfrac(w_lo)
    avg_phase = _lrfep_avg_phase(w_lo)
    jc_u = _lrfep_block_jackknife(u_fn, max_w_frac, ess, w_lo, w_hi)
    jc_f = _lrfep_block_jackknife(f_fn, max_w_frac, ess, w_lo, w_hi)
    zm = mean(w_lo)
    logZ = isfinite(jc_f.est) ? -beta * jc_f.est : (zm > 0 ? log(zm) + off_lo : NaN)
    valid = jc_u.valid && zm > 0 && mean(w_hi) > 0 && isfinite(jc_u.est) && isfinite(jc_u.se)
    return (;
        energy=jc_u.est, free_energy=jc_f.est, logZ, energy_se=jc_u.se, free_energy_se=jc_f.se,
        trotter_err=locked_trot_err, dU_trot=locked_trot_err, se_trot=0.0,
        u_coarse=(is_coarse ? jc_u.est : NaN),
        u_fine=(is_coarse ? NaN : jc_u.est),
        se_fine=(is_coarse ? NaN : jc_u.se),
        Z_mean_f=zm > 0 ? exp(log(zm) + off_lo) : 0.0,
        Z_mean_grid=is_coarse ? :coarse : :fine,
        ess, max_w_frac, avg_phase, bias_removed=jc_u.bias_removed, valid,
    )
end

_lrfep_extrapolate(coarse, fine) = 2 * fine - coarse
# The fine-only estimate adds headroom for subleading bias in the grid gap.
_lrfep_trotter_estimate(delta, se, richardson) =
    (richardson ? 2 / 3 : 1.125) * abs(delta) + 0.5 * se

function _lrfep_evaluate_paired_accum(
    acc::_LRFEPPairedAccum, beta::Float64, use_richardson::Bool;
    grid_mode::Symbol=:paired, locked_trot_err::Float64=0.0
)
    h = acc.h
    if grid_mode === :coarse_only
        return _lrfep_eval_single_grid(acc.logs_c_lo, acc.signs_c_lo, acc.logs_c_hi, acc.signs_c_hi,
            h, beta, locked_trot_err, true)
    elseif grid_mode === :fine_only
        return _lrfep_eval_single_grid(acc.logs_f_lo, acc.signs_f_lo, acc.logs_f_hi, acc.signs_f_hi,
            h, beta, locked_trot_err, false)
    end

    off_cl = maximum(acc.logs_c_lo); off_ch = maximum(acc.logs_c_hi)
    off_fl = maximum(acc.logs_f_lo); off_fh = maximum(acc.logs_f_hi)

    w_cl = _lrfep_scaled_values(acc.logs_c_lo, acc.signs_c_lo, off_cl)
    w_ch = _lrfep_scaled_values(acc.logs_c_hi, acc.signs_c_hi, off_ch)
    w_fl = _lrfep_scaled_values(acc.logs_f_lo, acc.signs_f_lo, off_fl)
    w_fh = _lrfep_scaled_values(acc.logs_f_hi, acc.signs_f_hi, off_fh)

    u_c_fn(x, y) = (x > 0 && y > 0) ? ((log(x) - log(y)) + (off_cl - off_ch)) / (2h) : NaN
    u_f_fn(x, y) = (x > 0 && y > 0) ? ((log(x) - log(y)) + (off_fl - off_fh)) / (2h) : NaN
    f_c_fn(x, y) = (x > 0 && y > 0) ? -0.5 * ((log(x) + off_cl) + (log(y) + off_ch)) / beta : NaN
    f_f_fn(x, y) = (x > 0 && y > 0) ? -0.5 * ((log(x) + off_fl) + (log(y) + off_fh)) / beta : NaN

    u_rich_fn(xc, yc, xf, yf) = _lrfep_extrapolate(u_c_fn(xc, yc), u_f_fn(xf, yf))
    f_rich_fn(xc, yc, xf, yf) = _lrfep_extrapolate(f_c_fn(xc, yc), f_f_fn(xf, yf))
    dU_fn(xc, yc, xf, yf) = u_f_fn(xf, yf) - u_c_fn(xc, yc)

    ess, max_w_frac = _lrfep_ess_and_maxfrac(w_fl)
    avg_phase = _lrfep_avg_phase(w_fl)
    jc_u_c = _lrfep_block_jackknife(u_c_fn, max_w_frac, ess, w_cl, w_ch)
    jc_u_f = _lrfep_block_jackknife(u_f_fn, max_w_frac, ess, w_fl, w_fh)
    jc_f_f = _lrfep_block_jackknife(f_f_fn, max_w_frac, ess, w_fl, w_fh)
    jc_u_r = _lrfep_block_jackknife(u_rich_fn, max_w_frac, ess, w_cl, w_ch, w_fl, w_fh)
    jc_f_r = _lrfep_block_jackknife(f_rich_fn, max_w_frac, ess, w_cl, w_ch, w_fl, w_fh)
    jc_dt  = _lrfep_block_jackknife(dU_fn, max_w_frac, ess, w_cl, w_ch, w_fl, w_fh)

    zm_f = mean(w_fl)
    logZ_f = zm_f > 0 ? log(zm_f) + off_fl : NaN

    dU_abs = isfinite(jc_dt.est) ? abs(jc_dt.est) : Inf
    se_dt = isfinite(jc_dt.se) ? jc_dt.se : Inf

    if use_richardson
        energy = jc_u_r.est
        energy_se = jc_u_r.se
        free_energy = jc_f_r.est
        free_energy_se = jc_f_r.se
        logZ = isfinite(free_energy) ? -beta * free_energy : logZ_f
    else
        energy = jc_u_f.est
        energy_se = jc_u_f.se
        free_energy = jc_f_f.est
        free_energy_se = jc_f_f.se
        logZ = isfinite(free_energy) ? -beta * free_energy : logZ_f
    end
    # First-order extrapolation leaves twice the fine-grid error when
    # the leading term is quadratic. That is two thirds of the grid gap.
    trotter_err = _lrfep_trotter_estimate(dU_abs, se_dt, use_richardson)

    return (;
        energy, free_energy, logZ, energy_se, free_energy_se, trotter_err,
        dU_trot=jc_dt.est, se_trot=se_dt,
        u_coarse=jc_u_c.est, u_fine=jc_u_f.est, se_fine=jc_u_f.se,
        Z_mean_f=zm_f > 0 ? exp(logZ_f) : 0.0, Z_mean_grid=:fine, ess, max_w_frac, avg_phase,
        bias_removed=use_richardson ? jc_u_r.bias_removed : jc_u_f.bias_removed,
        valid=jc_u_f.valid && jc_u_c.valid && zm_f > 0 && isfinite(energy) && isfinite(energy_se),
    )
end

function _lrfep_analytic_samples(paths, constant_log::Float64=0.0)
    z_offset = maximum(x -> iszero(x[2]) ? -Inf : x[1], paths)
    e_offset = maximum(x -> iszero(x[3]) ? -Inf : x[1], paths)
    den = [iszero(w) ? 0.0 : w * exp(lc - z_offset) for (lc, w, _) in paths]
    num = [iszero(n) ? 0.0 : n * exp(lc - e_offset) for (lc, _, n) in paths]
    z_mean = mean(den)
    logZ = z_mean > 0 ? log(z_mean) + z_offset + constant_log : NaN
    ratio_scale = isfinite(e_offset) && isfinite(z_offset) ? exp(e_offset - z_offset) : 0.0
    return (; den, num, z_offset, constant_log, z_mean, logZ, ratio_scale)
end

_lrfep_analytic_ratio(samples, den, num) = den > 0 ? (num / den) * samples.ratio_scale : NaN
_lrfep_analytic_free(samples, den, beta) =
    den > 0 ? -(log(den) + samples.z_offset + samples.constant_log) / beta : NaN

function _lrfep_evaluate_paired_accum(
    acc::_LRFEPAnalyticAccum, beta::Float64, use_richardson::Bool;
    grid_mode::Symbol=:paired, locked_trot_err::Float64=0.0
)
    coarse_only = grid_mode === :coarse_only
    fine = _lrfep_analytic_samples(coarse_only ? acc.coarse : acc.fine, acc.constant_log)
    ess, max_w_frac = _lrfep_ess_and_maxfrac(fine.den)
    avg_phase = _lrfep_avg_phase(fine.den)
    energy_f(d, n) = _lrfep_analytic_ratio(fine, d, n)
    free_f(d) = _lrfep_analytic_free(fine, d, beta)
    u_f = _lrfep_block_jackknife(energy_f, max_w_frac, ess, fine.den, fine.num)
    f_f = _lrfep_block_jackknife(free_f, max_w_frac, ess, fine.den)
    u, f = u_f, f_f
    u_coarse = coarse_only ? u_f.est : NaN
    dU_trot, se_trot, trotter_err = locked_trot_err, 0.0, locked_trot_err
    valid = u_f.valid && fine.z_mean > 0

    if grid_mode === :paired
        coarse = _lrfep_analytic_samples(acc.coarse, acc.constant_log)
        energy_c(d, n) = _lrfep_analytic_ratio(coarse, d, n)
        free_c(d) = _lrfep_analytic_free(coarse, d, beta)
        energy_diff(dc, nc, df, nf) = energy_f(df, nf) - energy_c(dc, nc)
        energy_rich(dc, nc, df, nf) = _lrfep_extrapolate(energy_c(dc, nc), energy_f(df, nf))
        free_rich(dc, df) = _lrfep_extrapolate(free_c(dc), free_f(df))
        samples = (coarse.den, coarse.num, fine.den, fine.num)
        u_c = _lrfep_block_jackknife(energy_c, max_w_frac, ess, coarse.den, coarse.num)
        delta = _lrfep_block_jackknife(energy_diff, max_w_frac, ess, samples...)
        u_coarse, dU_trot, se_trot = u_c.est, delta.est, delta.se
        trotter_err = delta.valid ? _lrfep_trotter_estimate(dU_trot, se_trot, use_richardson) : Inf
        valid &= u_c.valid
        if use_richardson
            u = _lrfep_block_jackknife(energy_rich, max_w_frac, ess, samples...)
            f = _lrfep_block_jackknife(free_rich, max_w_frac, ess, coarse.den, fine.den)
        end
    end

    return (;
        energy=u.est, free_energy=f.est, logZ=isfinite(f.est) ? -beta * f.est : fine.logZ,
        energy_se=u.se, free_energy_se=f.se, trotter_err, dU_trot, se_trot, u_coarse,
        u_fine=coarse_only ? NaN : u_f.est, se_fine=coarse_only ? NaN : u_f.se,
        Z_mean_f=fine.z_mean > 0 ? exp(fine.logZ) : 0.0,
        Z_mean_grid=coarse_only ? :coarse : :fine,
        ess, max_w_frac, avg_phase, bias_removed=u.bias_removed, valid=valid && u.valid,
    )
end
