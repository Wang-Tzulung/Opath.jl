# Batch finite-difference paths on coupled time grids.

function _lrfep_paired_brownian_batch!(
    acc::_LRFEPPairedAccum,
    factor_in::Union{OrbitalLRFEPFactor,_LRFEPCompactCentered},
    n_up::Int,
    n_dn::Int,
    beta::Float64,
    batch_paths::Int,
    rng::Xoshiro;
    deadline_ns=typemax(UInt64), micro_cap=batch_paths, eig=nothing, spread=nothing,
)
    time_ns() >= deadline_ns && return acc
    centered = _lrfep_as_compact(factor_in)
    factor = centered.factor
    M, N = factor.M, n_up + n_dn
    n_full = Int(n_up == M) + Int(n_dn == M)
    up_rem = n_up == M ? 0 : n_up
    dn_rem = n_dn == M ? 0 : n_dn
    n_partial = up_rem + dn_rem
    n_cols = n_partial == 0 ? 0 : M

    P_c = acc.P_c
    P_f = 2 * P_c
    h = acc.h
    times = (beta - h, beta + h)
    tau_c = (times[1] / P_c, times[2] / P_c)
    tau_f = (times[1] / P_f, times[2] / P_f)
    hr_c = (sqrt(tau_c[1]) / 2, sqrt(tau_c[2]) / 2)
    hr_f = (sqrt(tau_f[1]) / 2, sqrt(tau_f[2]) / 2)

    eig === nothing && (eig = eigen(Symmetric(factor.H1_eff)))
    spread === nothing && (spread = last(times) * _lrfep_udv_energy_span(eig, factor))
    stabilized = n_partial > 0 && spread > _LRFEP_UDV_THRESHOLD
    stabilized && (eig = _lrfep_udv_refine_eigenvalues(factor.H1_eff, eig))
    E_nn = factor.E_nn
    full_coeffs = nothing
    if n_full > 0
        shell_tr = _lrfep_shell_trace(factor)
        E_nn += n_full * (tr(factor.H1_eff) + shell_tr)
        full_coeffs = vec(sum(abs2, factor.pivots; dims=1))
    end
    energy_ref = muladd(n_partial, first(eig.values), E_nn)

    Hc, Sc, Uc = _lrfep_adaptive_steps(factor, eig, tau_c, n_partial, stabilized)
    Hf, Sf, Uf = _lrfep_adaptive_steps(factor, eig, tau_f, n_partial, stabilized)
    fallback = Uc === nothing ? nothing : (; coarse=Uc, fine=Uf, spread)

    k_pos = size(factor.B_pos, 2)
    k_neg = size(factor.B_neg, 2)

    make_scratch = () -> _lrfep_make_paired_scratch(M, n_cols, factor.R_eff, k_pos, k_neg, Hc[1], fallback)
    targets = (acc.signs_c_lo, acc.logs_c_lo, acc.signs_c_hi, acc.logs_c_hi,
        acc.signs_f_lo, acc.logs_f_lo, acc.signs_f_hi, acc.logs_f_hi)
    return _lrfep_adaptive_microbatches!(
        make_scratch, acc, targets, batch_paths, rng, deadline_ns, micro_cap) do scr, seeds, indices, buffers
        s_cl, l_cl, s_ch, l_ch, s_fl, l_fl, s_fh, l_fh = buffers
        chunk_replays = chunk_fallbacks = 0
        for i in indices
            path_rng = seeds === nothing ? rng : Xoshiro(seeds[i])
            (c1, c2, f1, f2), nr, nf = _lrfep_paired_single_path!(
                scr, centered, P_c, N, n_cols, n_partial, n_full, up_rem, dn_rem,
                times, hr_c, hr_f, Hc, Hf, Sc, Sf, full_coeffs, energy_ref, path_rng, Val(true),
            )
            @inbounds begin
                s_cl[i], l_cl[i] = c1
                s_ch[i], l_ch[i] = c2
                s_fl[i], l_fl[i] = f1
                s_fh[i], l_fh[i] = f2
            end
            chunk_replays += nr
            chunk_fallbacks += nf
        end
        return chunk_replays, chunk_fallbacks
    end
end

function _lrfep_single_brownian_batch!(
    acc::_LRFEPPairedAccum,
    factor_in::Union{OrbitalLRFEPFactor,_LRFEPCompactCentered},
    n_up::Int,
    n_dn::Int,
    beta::Float64,
    batch_paths::Int,
    rng::Xoshiro,
    grid_mode::Symbol;
    deadline_ns=typemax(UInt64), micro_cap=batch_paths, eig=nothing, spread=nothing,
)
    time_ns() >= deadline_ns && return acc
    centered = _lrfep_as_compact(factor_in)
    factor = centered.factor
    M, N = factor.M, n_up + n_dn
    n_full = Int(n_up == M) + Int(n_dn == M)
    up_rem = n_up == M ? 0 : n_up
    dn_rem = n_dn == M ? 0 : n_dn
    n_partial = up_rem + dn_rem
    n_cols = n_partial == 0 ? 0 : M

    P_grid = grid_mode === :coarse_only ? acc.P_c : 2 * acc.P_c
    h = acc.h
    times = (beta - h, beta + h)
    tau = (times[1] / P_grid, times[2] / P_grid)
    hr = (sqrt(tau[1]) / 2, sqrt(tau[2]) / 2)

    eig === nothing && (eig = eigen(Symmetric(factor.H1_eff)))
    spread === nothing && (spread = last(times) * _lrfep_udv_energy_span(eig, factor))
    stabilized = n_partial > 0 && spread > _LRFEP_UDV_THRESHOLD
    stabilized && (eig = _lrfep_udv_refine_eigenvalues(factor.H1_eff, eig))
    E_nn = factor.E_nn
    full_coeffs = nothing
    if n_full > 0
        shell_tr = _lrfep_shell_trace(factor)
        E_nn += n_full * (tr(factor.H1_eff) + shell_tr)
        full_coeffs = vec(sum(abs2, factor.pivots; dims=1))
    end
    energy_ref = muladd(n_partial, first(eig.values), E_nn)

    H_mats, S_mats, U_mats = _lrfep_adaptive_steps(factor, eig, tau, n_partial, stabilized)
    fallback = U_mats === nothing ? nothing : (; coarse=U_mats, spread)
    k_pos = size(factor.B_pos, 2)
    k_neg = size(factor.B_neg, 2)

    target_slo = grid_mode === :coarse_only ? acc.signs_c_lo : acc.signs_f_lo
    target_llo = grid_mode === :coarse_only ? acc.logs_c_lo  : acc.logs_f_lo
    target_shi = grid_mode === :coarse_only ? acc.signs_c_hi : acc.signs_f_hi
    target_lhi = grid_mode === :coarse_only ? acc.logs_c_hi  : acc.logs_f_hi

    make_scratch = () -> _lrfep_make_paired_scratch(M, n_cols, factor.R_eff, k_pos, k_neg, H_mats[1], fallback)
    targets = (target_slo, target_llo, target_shi, target_lhi)
    return _lrfep_adaptive_microbatches!(
        make_scratch, acc, targets, batch_paths, rng, deadline_ns, micro_cap) do scr, seeds, indices, buffers
        s_lo, l_lo, s_hi, l_hi = buffers
        chunk_replays = chunk_fallbacks = 0
        for i in indices
            path_rng = seeds === nothing ? rng : Xoshiro(seeds[i])
            (g1, g2), nr, nf = _lrfep_single_grid_path!(
                scr, centered, P_grid, N, n_cols, n_partial, n_full, up_rem, dn_rem,
                times, hr, H_mats, S_mats, full_coeffs, energy_ref, path_rng, Val(true),
            )
            @inbounds begin
                s_lo[i], l_lo[i] = g1
                s_hi[i], l_hi[i] = g2
            end
            chunk_replays += nr
            chunk_fallbacks += nf
        end
        return chunk_replays, chunk_fallbacks
    end
end
