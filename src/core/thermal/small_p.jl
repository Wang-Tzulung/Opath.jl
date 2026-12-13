# Fixed-grid thermal sampler using the adaptive solver’s analytic estimator.

"""
    lrfep_small_p_sample(ham_or_factor, n_up::Int, n_dn::Int, beta::Real;
                         P=2, max_paths=2048, batch_paths=256, max_time_sec=10.0,
                         seed=42, centering=:hartree)

Fast single-grid finite-temperature orbital LRFEP with a small fixed Trotter slice count
`P` (`P = 2, 4, ...`, no Richardson doubling), running on `Opath.Core`'s analytic Wick
engine with deadline control and block jackknife bias removal.
"""
function lrfep_small_p_sample(
    ham_or_factor::Union{OrbitalLRFEPFactor,ISDFHamiltonian}, n_up::Int, n_dn::Int, beta::Real;
    P::Int=2,
    max_paths::Int=2048,
    batch_paths::Int=256,
    max_time_sec::Real=10.0,
    seed::Int=42,
    centering::Symbol=:hartree,
)
    t0 = time_ns()
    bf = _orbital_beta(beta)
    P >= 1 || throw(ArgumentError("P must be >= 1"))
    max_paths >= 16 || throw(ArgumentError("max_paths must be >= 16"))
    factor = _sp_as_factor(ham_or_factor)
    _validate_isdf_spin(factor.M, n_up, n_dn)

    if factor.R_eff == 0 && factor.shell_M === nothing
        exact = _lrfep_adaptive_exact_thermo(factor, n_up, n_dn, bf)
        return (; energy=exact.energy, energy_se=0.0, free_energy=exact.free_energy,
            avg_phase=1.0, ess=Inf, n_paths=0, P, stop_reason=:exact,
            elapsed_sec=(time_ns() - t0) * 1.0e-9)
    end

    centered = _lrfep_apply_centering_compact(factor, n_up, n_dn, bf, centering)
    data = _lrfep_wick_data(factor)
    eig = eigen(Symmetric(centered.factor.H1_eff))
    spread = bf * _lrfep_udv_energy_span(eig, centered.factor)
    n_partial = (n_up == factor.M ? 0 : n_up) + (n_dn == factor.M ? 0 : n_dn)
    udv_static = n_partial > 0 && spread > _LRFEP_UDV_THRESHOLD
    micro_cap = udv_static ? min(batch_paths, factor.M >= 16 ? 4 : 8) :
        clamp(batch_paths, 32, max(32, 4 * nthreads()))

    acc = _LRFEPAnalyticAccum(P)
    rng = Xoshiro(seed)
    budget_ns = Float64(max_time_sec) * 1.0e9
    deadline_ns = budget_ns < Float64(typemax(UInt64) - t0) ? (t0 + round(UInt64, budget_ns)) : typemax(UInt64)

    drawn = 0
    stop_reason = :max_paths
    while drawn < max_paths
        if time_ns() >= deadline_ns
            stop_reason = :max_time_fuse
            break
        end
        step_b = min(batch_paths, max_paths - drawn)
        _lrfep_single_analytic_batch!(acc, centered, data, n_up, n_dn, bf, step_b, rng, :coarse_only;
            deadline_ns, micro_cap, eig, spread)
        drawn = length(acc.coarse)
    end
    ev = _lrfep_evaluate_paired_accum(acc, bf, false; grid_mode=:coarse_only, locked_trot_err=0.0)
    return (; energy=ev.energy, energy_se=ev.energy_se, free_energy=ev.free_energy,
        avg_phase=ev.avg_phase, ess=ev.ess, n_paths=length(acc.coarse), P, stop_reason,
        elapsed_sec=(time_ns() - t0) * 1.0e-9)
end
