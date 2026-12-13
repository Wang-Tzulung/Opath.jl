# Block jackknife and paired samples on coarse and fine grids.

function _lrfep_quenouille_jackknife(estimator, samples...)
    L = length(first(samples))
    L >= 2 || return (; est=estimator(map(mean, samples)...), raw=estimator(map(mean, samples)...),
        se=NaN, bias_removed=0.0, valid=false)
    means = map(mean, samples)
    raw = estimator(means...)
    isfinite(raw) || return (; est=NaN, raw=raw, se=NaN, bias_removed=0.0, valid=false)
    sums = map(sum, samples)
    loo = Vector{Float64}(undef, L)
    inv_Lm1 = inv(Float64(L - 1))
    @inbounds for i in 1:L
        m_i = map((s, v) -> (s - v[i]) * inv_Lm1, sums, samples)
        val = estimator(m_i...)
        isfinite(val) || return (; est=raw, raw=raw, se=NaN, bias_removed=0.0, valid=false)
        loo[i] = val - raw
    end
    mean_loo = mean(loo)
    bc = muladd(-(L - 1), mean_loo, raw)
    se = ((L - 1) / sqrt(L)) * std(loo; mean=mean_loo)
    return (; est=bc, raw, se, bias_removed=raw - bc, valid=true)
end

function _lrfep_block_jackknife(estimator, max_w_frac::Float64, ess::Float64, samples...)
    L = length(first(samples))
    L < 256 && return _lrfep_quenouille_jackknife(estimator, samples...)
    B = min(64, L ÷ 4)
    means = map(mean, samples)
    raw = estimator(means...)
    isfinite(raw) || return (; est=NaN, raw=raw, se=NaN, bias_removed=0.0, valid=false)
    sums = map(sum, samples)
    q, rem_b = divrem(L, B)
    loo = Vector{Float64}(undef, B)
    offset = 1
    @inbounds for b in 1:B
        nb = q + (b <= rem_b ? 1 : 0)
        hi = offset + nb - 1
        r = offset:hi
        inv_rem = inv(Float64(L - nb))
        m_b = map((tot, v) -> (tot - sum(@view v[r])) * inv_rem, sums, samples)
        val = estimator(m_b...)
        isfinite(val) || return (; est=raw, raw=raw, se=NaN, bias_removed=0.0, valid=false)
        loo[b] = val
        offset = hi + 1
    end
    mean_loo = mean(loo)
    se = ((B - 1) / sqrt(B)) * std(loo; mean=mean_loo)
    bc = raw
    @inbounds for b in 1:B
        nb = q + (b <= rem_b ? 1 : 0)
        bc += ((L - nb) / L) * (raw - loo[b])
    end
    use_bc = (ess >= 64.0 && max_w_frac <= 0.08 && isfinite(se) && abs(raw - bc) <= 1.5 * se)
    est = use_bc ? bc : raw
    return (; est, raw, se, bias_removed=(use_bc ? raw - est : 0.0), valid=true)
end

mutable struct _LRFEPPairedAccum
    P_c::Int
    h::Float64
    signs_c_lo::Vector{Float64}
    logs_c_lo::Vector{Float64}
    signs_c_hi::Vector{Float64}
    logs_c_hi::Vector{Float64}
    signs_f_lo::Vector{Float64}
    logs_f_lo::Vector{Float64}
    signs_f_hi::Vector{Float64}
    logs_f_hi::Vector{Float64}
    udv_replay_count::Int
    endpoint_fallback_count::Int
end

function _LRFEPPairedAccum(P_c::Int, h::Float64)
    return _LRFEPPairedAccum(P_c, h,
        Float64[], Float64[], Float64[], Float64[],
        Float64[], Float64[], Float64[], Float64[], 0, 0)
end

mutable struct _LRFEPAnalyticAccum
    P_c::Int
    constant_log::Float64
    coarse::Vector{NTuple{3,Float64}}
    fine::Vector{NTuple{3,Float64}}
    udv_replay_count::Int
    endpoint_fallback_count::Int
end

_LRFEPAnalyticAccum(P_c, constant_log, coarse, fine) =
    _LRFEPAnalyticAccum(P_c, constant_log, coarse, fine, 0, 0)
_LRFEPAnalyticAccum(P_c) = _LRFEPAnalyticAccum(P_c, 0.0, NTuple{3,Float64}[], NTuple{3,Float64}[])
_lrfep_adaptive_path_count(acc::_LRFEPPairedAccum, grid_mode) =
    grid_mode === :coarse_only ? length(acc.logs_c_lo) : length(acc.logs_f_lo)
_lrfep_adaptive_path_count(acc::_LRFEPAnalyticAccum, grid_mode) =
    grid_mode === :coarse_only ? length(acc.coarse) : length(acc.fine)
