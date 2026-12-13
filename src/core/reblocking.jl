struct _ReblockLevel
    count::Int
    mean::Float64
    m2::Float64
    pending::Float64
end

"""
    OnlineReblocker()

Accumulate Flyvbjerg–Petersen blocking statistics with `push!(r, sample)`.
Each level keeps a running mean, sum of squared deviations, and at most one
unpaired value. Storage is logarithmic in the number of input samples.
Call `reblock_analysis(r)` to inspect the current estimates.
"""
struct OnlineReblocker
    levels::Vector{_ReblockLevel}
end

OnlineReblocker() = OnlineReblocker([_ReblockLevel(0, 0.0, 0.0, 0.0)])
Base.length(r::OnlineReblocker) = r.levels[1].count

function Base.push!(r::OnlineReblocker, sample::Real)
    x = Float64(sample)
    for i in 1:length(r.levels)
        previous = r.levels[i]
        count = previous.count + 1
        delta = x - previous.mean
        mean = previous.mean + delta / count
        r.levels[i] = _ReblockLevel(count, mean, previous.m2 + delta * (x - mean), x)
        isodd(count) && return r
        x = 0.5 * previous.pending + 0.5 * x
    end
    push!(r.levels, _ReblockLevel(1, x, 0.0, x))
    return r
end

_reblock_variance(l::_ReblockLevel) = l.count > 1 ? l.m2 / (l.count - 1) : NaN
_reblock_se2(l::_ReblockLevel) = _reblock_variance(l) / l.count

function _reblock_summary(r::OnlineReblocker)
    first = r.levels[1]
    naive_se2 = _reblock_se2(first)
    se2 = naive_se2
    level = 0
    if naive_se2 > 0
        # Lee et al. (2011), doi:10.1103/PhysRevE.83.066706. Require
        # B^3 > 2N (SE(B)/SE(1))^4 and at least 50 complete blocks.
        for i in 2:length(r.levels)
            current = r.levels[i]
            current.count >= 50 || break
            level, se2 = i - 1, _reblock_se2(current)
            B = exp2(level)
            B^3 > 2.0 * first.count * (se2 / naive_se2)^2 && break
        end
    end
    return (; mean=first.count > 0 ? first.mean : NaN, naive_se=sqrt(naive_se2),
        reblocked_se=sqrt(se2), tau_int=iszero(naive_se2) ? 1.0 : se2 / naive_se2, level)
end

"""
    reblock_analysis(samples)
    reblock_analysis(r::OnlineReblocker)

Report per-level sample variances and standard errors of the mean, starting
at level zero. Each subsequent level averages consecutive pairs and discards
the unpaired tail for that level. Only levels with at least two values are
reported. The returned `level` selects the first level meeting the block-size
criterion of Lee et al. with at least 50 complete blocks, falling back to the
deepest eligible level (or the raw level for short series).

`tau_int` is `(reblocked_se / naive_se)^2`, in units of input samples and
normalized to one for independent samples. Constant series with at least two
samples return zero errors and `tau_int=1`; fewer than two give `NaN` errors.
"""
function reblock_analysis(r::OnlineReblocker)
    levels = [(; level=i-1, block_size=1 << (i-1), l.count, variance=_reblock_variance(l),
        se=sqrt(_reblock_se2(l))) for (i, l) in enumerate(r.levels) if l.count >= 2]
    return (; _reblock_summary(r)..., levels)
end

function reblock_analysis(samples)
    r = OnlineReblocker()
    for sample in samples
        push!(r, sample)
    end
    return reblock_analysis(r)
end

function _record_phaseless_block!(r, history, on_block, block_energy, t0)
    push!(r, block_energy)
    history === nothing || push!(history, block_energy)
    on_block === nothing && return false
    stats = _reblock_summary(r)
    result = on_block((; block=length(r), block_energy, running_mean=stats.mean,
        running_se=stats.naive_se, stats.reblocked_se, stats.tau_int,
        elapsed_sec=(time_ns() - t0) * 1e-9))
    return result === :stop || result === false
end

function _phaseless_constant_blocks(energy, n_blocks, on_block, t0)
    on_block === nothing && return (; n_blocks, energy_se=0.0, reblocked_se=0.0, tau_int=1.0)
    r = OnlineReblocker()
    for _ in 1:n_blocks
        _record_phaseless_block!(r, nothing, on_block, energy, t0) && break
    end
    stats = _reblock_summary(r)
    return (; n_blocks=length(r), energy_se=stats.naive_se, stats.reblocked_se, stats.tau_int)
end
