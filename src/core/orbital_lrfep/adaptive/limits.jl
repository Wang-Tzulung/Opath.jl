# Exact noninteracting limit and finite-difference step selection.

function _lrfep_adaptive_canonical_spin(levels, n::Int, beta::Float64)
    ground = sum(view(levels, 1:n))
    n in (0, length(levels)) && return ground, 0.0, 0.0

    # For each particle count, store the partition sum and mean excitation
    # relative to its own filled-lowest-orbitals reference.
    logz = fill(-Inf, n + 1)
    logz[1] = 0.0
    excitation = zeros(n + 1)
    for (i, level) in pairs(levels)
        for k in min(i, n):-1:1
            gap = level - levels[k]
            include_log = logz[k] - beta * gap
            exclude_log = logz[k + 1]
            largest = max(include_log, exclude_log)
            ratio = exp(min(include_log, exclude_log) - largest)
            logz[k + 1] = largest + log1p(ratio)
            if !iszero(ratio) || include_log >= exclude_log
                included = excitation[k] + gap
                excitation[k + 1] = if include_log >= exclude_log
                    included + (ratio / (1 + ratio)) * (excitation[k + 1] - included)
                else
                    excitation[k + 1] + (ratio / (1 + ratio)) * (included - excitation[k + 1])
                end
            end
        end
    end
    return ground, logz[n + 1], excitation[n + 1]
end

function _lrfep_adaptive_exact_thermo(factor, n_up, n_dn, beta)
    eig = eigen(Symmetric(factor.H1_eff))
    if _lrfep_needs_udv(eig, beta, factor)
        eig = _lrfep_udv_refine_eigenvalues(factor.H1_eff, eig)
    end
    levels = eig.values
    up = _lrfep_adaptive_canonical_spin(levels, n_up, beta)
    dn = n_up == n_dn ? up : _lrfep_adaptive_canonical_spin(levels, n_dn, beta)
    ground = (up[1] + dn[1]) + factor.E_nn
    logz_rel = up[2] + dn[2]
    energy = ground + up[3] + dn[3]
    free_energy = ground - logz_rel / beta
    logZ = muladd(-beta, ground, logz_rel)
    scale = abs(factor.E_nn) + (n_up + n_dn) * maximum(abs, levels)
    roundoff = 8 * eps(Float64) * max(1.0, scale)
    return (; energy, free_energy, logZ, roundoff)
end

function _lrfep_adaptive_fd_step(centered, n_up, n_dn, beta, tol)
    factor = centered.factor
    levels = eigvals(Symmetric(factor.H1_eff))
    N = n_up + n_dn
    n_full = Int(n_up == factor.M) + Int(n_dn == factor.M)
    n_active = Int(0 < n_up < factor.M) + Int(0 < n_dn < factor.M)
    span = 0.0
    magnitude = abs(factor.E_nn) + N * maximum(abs, levels)
    for n in (n_up, n_dn)
        span += sum(levels[factor.M - n + k] - levels[k] for k in 1:n; init=0.0)
    end
    if factor.shell_M !== nothing && !isempty(factor.shell_M)
        shell_levels = eigvals(Symmetric(factor.shell_M))
        lo, hi = extrema(shell_levels)
        span += N * (max(0.0, hi) - min(0.0, lo))
        magnitude += N * max(abs(lo), abs(hi))
    end
    # Bound each signed HS channel square from the spectral interval of its
    # centered one-body lift. A rank-one projector can have at most one
    # occupant per spin and has exactly one occupant in a filled spin block.
    for (B, centers) in ((factor.B_pos, centered.s_pos), (factor.B_neg, centered.s_neg))
        for j in axes(B, 2)
            lo = hi = -N * centers[j]
            for mu in axes(B, 1)
                value = B[mu, j] * centered.pivot_nrm2[mu]
                base = n_full * value
                extra = n_active * value
                lo += base + min(0.0, extra)
                hi += base + max(0.0, extra)
            end
            upper = max(abs(lo), abs(hi))^2
            lower = lo <= 0 <= hi ? 0.0 : min(abs(lo), abs(hi))^2
            span += (upper - lower) / 2
            magnitude += upper / 2
        end
    end

    # The third log-partition derivative is a third central energy moment.
    # Its absolute value is at most span^3. Include log-ratio roundoff,
    # accounting for both the common energy scale and sector multiplicity.
    h_max = 1.0e-3 * beta
    h_max > 0 && beta + h_max > beta ||
        throw(ArgumentError("beta is too small for temperature differencing"))
    roundoff = 8 * eps(Float64) * max(1.0, beta * magnitude + factor.M * log(4.0))
    truncation = span^3 / 6
    h_budget = sqrt((tol / 32) / truncation)
    h_opt = cbrt(roundoff / (2 * truncation))
    h = clamp(max(h_budget, h_opt), eps(beta), h_max)
    return h, truncation * h^2 + roundoff / h
end
