# Experimental cross-fitted control variates for the thermal energy.

function _fs_eval_fixed_grid_path!(
    scr, centered::_LRFEPCompactCentered, data, setup,
    Z_pos::AbstractMatrix{Float64}, Z_neg::AbstractMatrix{Float64},
    grids=setup.grids
)
    factor = centered.factor
    grid = grids[1]
    V = scr.Vc
    _lrfep_reset_adaptive_propagator!(V)
    log_n = 0.0
    noise = 0.0 + 0.0im
    norms = centered.pivot_nrm2
    replay = scr.replay
    spread = setup.spread

    for s in 1:setup.P
        iszero(setup.N) && break
        copyto!(scr.xi_p1, view(Z_pos, :, s))
        copyto!(scr.xi_n1, view(Z_neg, :, s))
        _lrfep_field!(scr.Yp1, factor.B_pos, scr.xi_p1)
        _lrfep_field!(scr.Yn1, factor.B_neg, scr.xi_n1)

        if replay !== nothing
            spread = _lrfep_accumulate_real_spread(spread, norms, scr.Yn1, grid.hr)
            if spread > _LRFEP_UDV_THRESHOLD
                return _fs_eval_fixed_grid_path!(
                    replay.scratch, centered, data, setup, Z_pos, Z_neg, setup.replay)
            end
        end

        noise += _lrfep_analytic_noise(centered, setup, scr.xi_p1, scr.xi_n1, scr.Yp1, scr.Yn1)
        iszero(setup.n_partial) && continue
        log_n += _lrfep_analytic_slice!(V, grid, centered, scr.Yp1, scr.Yn1, scr.ws)
    end
    return _lrfep_analytic_endpoint!(scr, data, setup, V, grid, log_n, noise, Val(false))
end

function _fs_static_rpa_cov(factor::OrbitalLRFEPFactor, n_up::Int, n_dn::Int, beta::Float64; hf=nothing)
    hf_use = hf === nothing ? lrfep_saddle_hf(factor, n_up, n_dn; beta) : hf
    M, R = factor.M, factor.R_eff
    B_all = hcat(factor.B_pos, factor.B_neg)
    k = size(B_all, 2)
    k == 0 && return zeros(0, 0)
    P_up, P_dn = _sp_spin_mo_pivots(factor, hf_use)
    same_spin = (hf_use.C_up == hf_use.C_dn) && (hf_use.eps_up == hf_use.eps_dn) && (hf_use.mu_up == hf_use.mu_dn)

    L_off_up, L_diag_up = _sp_ft_spin_pair_blocks(P_up, B_all)
    n_pairs = M * (M - 1) ÷ 2
    M_mat = zeros(Float64, k, k)
    W_off = similar(L_off_up)
    W_diag = similar(L_diag_up)

    function accum_spin!(L_off, L_diag, eps, occ, scale::Float64)
        if n_pairs > 0
            row = 0
            @inbounds for q in 2:M, p in 1:(q - 1)
                row += 1
                d = eps[q] - eps[p]
                df = occ[p] - occ[q]
                chi = abs(d) < 1.0e-11 ? (2.0 * beta * 0.5 * (occ[p] + occ[q]) * (1.0 - 0.5 * (occ[p] + occ[q]))) :
                    (2.0 * df / d)
                for j in 1:k
                    W_off[row, j] = (scale * chi) * L_off[row, j]
                end
            end
            mul!(M_mat, transpose(L_off), W_off, 1.0, 1.0)
        end
        @inbounds for j in 1:k, p in 1:M
            f = occ[p]
            W_diag[p, j] = (scale * beta * f * (1.0 - f)) * L_diag[p, j]
        end
        mul!(M_mat, transpose(L_diag), W_diag, 1.0, 1.0)
    end

    accum_spin!(L_off_up, L_diag_up, hf_use.eps_up, hf_use.occ_up, same_spin ? 2.0 : 1.0)
    if !same_spin
        L_off_dn, L_diag_dn = _sp_ft_spin_pair_blocks(P_dn, B_all)
        accum_spin!(L_off_dn, L_diag_dn, hf_use.eps_dn, hf_use.occ_dn, 1.0)
    end
    Xi = _isdf_symmetric_average.(M_mat, transpose(M_mat))
    # Clamp tiny negative numerical eigenvalues so det(I + Xi) > 0 strictly
    sp = eigen(Symmetric(Xi))
    vals = max.(sp.values, 0.0)
    return sp.vectors * Diagonal(vals) * transpose(sp.vectors)
end

function _fs_ols_weights(C_mat::Matrix{Float64}, y::Vector{Float64})
    # Regularized small 3x3 OLS on centered control features
    m = size(C_mat, 1)
    m == 0 && return zeros(size(C_mat, 2))
    G = transpose(C_mat) * C_mat
    d = size(G, 1)
    tr_g = tr(G)
    @inbounds for i in 1:d
        G[i, i] += 1.0e-10 * max(tr_g, 1.0)
    end
    return G \ (transpose(C_mat) * y)
end

"""
    lrfep_gaussian_cv_sample(ham_or_factor, n_up::Int, n_dn::Int, beta::Real;
                             P=8, n_pairs=512, seed=42, centering=:hartree)

Compare equal-budget finite-temperature canonical orbital LRFEP estimators across
`n_paths = 2 * n_pairs` auxiliary-field evaluations:
- **Plain**: standard i.i.d. estimator on `n_paths` paths.
- **Antithetic**: paired `(Z, -Z)` cancellation (`n_pairs` pairs = `n_paths` evals; note
  when `B_neg` is empty, `W(-Z) == W(+Z)` identically by complex conjugation).
- **Gaussian/RPA-CV**: 2-fold out-of-sample cross-fitted control variate on the same
  `n_paths` i.i.d. paths using exact zero-mean Gaussian/RPA functionals `(c1, c2, c3, c4)`,
  with control coefficients fitted on the opposite fold.
"""
function lrfep_gaussian_cv_sample(
    ham_or_factor::Union{OrbitalLRFEPFactor,ISDFHamiltonian}, n_up::Int, n_dn::Int, beta::Real;
    P::Int=8,
    n_pairs::Int=512,
    seed::Int=42,
    centering::Symbol=:hartree,
    hf=nothing,
)
    t0 = time_ns()
    bf = _orbital_beta(beta)
    P >= 1 || throw(ArgumentError("P must be >= 1"))
    n_pairs >= 16 || throw(ArgumentError("n_pairs must be >= 16"))
    factor = _sp_as_factor(ham_or_factor)
    _validate_isdf_spin(factor.M, n_up, n_dn)
    centered = _lrfep_apply_centering_compact(factor, n_up, n_dn, bf, centering)
    data = _lrfep_wick_data(factor)
    setup = _lrfep_analytic_setup(centered, n_up, n_dn, bf, P, false)

    kp = size(factor.B_pos, 2)
    kn = size(factor.B_neg, 2)
    k = kp + kn

    Xi_raw = _fs_static_rpa_cov(factor, n_up, n_dn, bf; hf)
    tr_xi = tr(Xi_raw)
    Xi = tr_xi > 0.0 ? Xi_raw : zeros(k, k)
    Xi_s = tr_xi > 0.0 ? (Xi_raw ./ (1.0 + 0.1 * tr_xi)) : zeros(k, k)
    exact_gauss_mean = k > 0 ? inv(sqrt(det(Symmetric(Matrix{Float64}(I, k, k) .+ Xi_s)))) : 1.0

    n_paths = 2 * n_pairs
    logs_iid = Vector{Float64}(undef, n_paths)
    ws_iid = Vector{Float64}(undef, n_paths)
    ns_iid = Vector{Float64}(undef, n_paths)
    logs_m = Vector{Float64}(undef, n_pairs)
    ws_m = Vector{Float64}(undef, n_pairs)
    ns_m = Vector{Float64}(undef, n_pairs)
    C_feat = zeros(Float64, n_paths, 4)

    nt = max(1, nthreads())
    scratches = [_lrfep_make_analytic_scratch(centered, data, setup) for _ in 1:nt]
    t_setup_done = time_ns()
    setup_sec = (t_setup_done - t0) * 1.0e-9

    @threads for tid in 1:nt
        scr = scratches[tid]
        Z_pos = Matrix{Float64}(undef, kp, P)
        Z_neg = Matrix{Float64}(undef, kn, P)
        Z_neg_p = Matrix{Float64}(undef, kp, P)
        Z_neg_n = Matrix{Float64}(undef, kn, P)
        z_bar = Vector{Float64}(undef, k)
        z_s = Vector{Float64}(undef, k)
        tmp = Vector{Float64}(undef, k)
        inv_rtP = inv(sqrt(Float64(P)))

        for m in tid:nt:n_paths
            prng = Xoshiro(seed + m)
            randn!(prng, Z_pos)
            randn!(prng, Z_neg)

            lp, wp, np_v = _fs_eval_fixed_grid_path!(scr, centered, data, setup, Z_pos, Z_neg)
            logs_iid[m], ws_iid[m], ns_iid[m] = lp, wp, np_v

            if m <= n_pairs
                if kn == 0
                    # Purely imaginary HS channels obey exact conjugate symmetry: W(-Z) == W(+Z)
                    logs_m[m], ws_m[m], ns_m[m] = lp, wp, np_v
                else
                    @. Z_neg_p = -Z_pos
                    @. Z_neg_n = -Z_neg
                    lm, wm, nm_v = _fs_eval_fixed_grid_path!(scr, centered, data, setup, Z_neg_p, Z_neg_n)
                    logs_m[m], ws_m[m], ns_m[m] = lm, wm, nm_v
                end
            end

            if k > 0
                fill!(z_bar, 0.0)
                c2_sum = 0.0
                @inbounds for s in 1:P
                    for i in 1:kp
                        v = Z_pos[i, s]
                        z_s[i] = v
                        z_bar[i] += v
                    end
                    for i in 1:kn
                        v = Z_neg[i, s]
                        z_s[kp + i] = v
                        z_bar[kp + i] += v
                    end
                    mul!(tmp, Xi, z_s)
                    c2_sum += dot(z_s, tmp) - tr_xi
                end
                @. z_bar *= inv_rtP
                mul!(tmp, Xi, z_bar)
                c1 = dot(z_bar, tmp) - tr_xi
                c2 = c2_sum / P
                c3 = dot(z_bar, z_bar) - Float64(k)
                mul!(tmp, Xi_s, z_bar)
                q_s = dot(z_bar, tmp)
                c4 = exp(-0.5 * clamp(q_s, 0.0, 100.0)) - exact_gauss_mean
                C_feat[m, 1] = c1
                C_feat[m, 2] = c2
                C_feat[m, 3] = c3
                C_feat[m, 4] = c4
            end
        end
    end

    t_sample_done = time_ns()
    sample_sec = (t_sample_done - t_setup_done) * 1.0e-9

    off = max(maximum(logs_iid), maximum(logs_m))
    w_iid = _lrfep_scaled_values(logs_iid, ws_iid, off)
    n_iid = _lrfep_scaled_values(logs_iid, ns_iid, off)
    w_m = _lrfep_scaled_values(logs_m, ws_m, off)
    n_m = _lrfep_scaled_values(logs_m, ns_m, off)

    w_anti = 0.5 .* (view(w_iid, 1:n_pairs) .+ w_m)
    n_anti = 0.5 .* (view(n_iid, 1:n_pairs) .+ n_m)

    ess_plain, max_f_p = _lrfep_ess_and_maxfrac(w_iid)
    ess_anti, max_f_a = _lrfep_ess_and_maxfrac(w_anti)
    avg_phase = _lrfep_avg_phase(w_iid)

    ratio_fn(num, den) = (isfinite(num) && isfinite(den) && den > 0.0) ? (num / den) : NaN
    jk_p = _lrfep_block_jackknife(ratio_fn, max_f_p, ess_plain, n_iid, w_iid)
    jk_a = _lrfep_block_jackknife(ratio_fn, max_f_a, ess_anti, n_anti, w_anti)

    energy_plain = jk_p.est
    se_plain = jk_p.se
    energy_anti = jk_a.est
    se_anti = jk_a.se

    # Out-of-sample 2-fold cross-fitted control variate adjustment on the n_paths i.i.d. draws
    t_ols_start = time_ns()
    half = div(n_paths, 2)
    fold1 = 1:half
    fold2 = (half + 1):n_paths
    n_cv = copy(n_iid)
    w_cv = copy(w_iid)
    if k > 0
        C1 = C_feat[fold1, :]
        C2 = C_feat[fold2, :]
        an1 = _fs_ols_weights(C1, n_iid[fold1])
        aw1 = _fs_ols_weights(C1, w_iid[fold1])
        an2 = _fs_ols_weights(C2, n_iid[fold2])
        aw2 = _fs_ols_weights(C2, w_iid[fold2])
        n_cv[fold1] .-= C1 * an2
        w_cv[fold1] .-= C1 * aw2
        n_cv[fold2] .-= C2 * an1
        w_cv[fold2] .-= C2 * aw1
    end
    jk_cv = _lrfep_block_jackknife(ratio_fn, max_f_p, ess_plain, n_cv, w_cv)
    ols_sec = (time_ns() - t_ols_start) * 1.0e-9
    energy_cv = jk_cv.est
    se_cv = jk_cv.se

    cv_z = [
        begin
            s = std(view(C_feat, :, j))
            s > 0.0 ? mean(view(C_feat, :, j)) / (s / sqrt(n_paths)) : 0.0
        end for j in 1:4
    ]

    vrf_anti = (se_plain > 0.0 && se_anti > 0.0) ? (se_plain / se_anti)^2 : NaN
    vrf_cv = (se_plain > 0.0 && se_cv > 0.0) ? (se_plain / se_cv)^2 : NaN

    return (; energy_plain, se_plain, energy_anti, se_anti, energy_cv, se_cv,
        vrf_anti, vrf_cv, avg_phase, ess_plain, ess_anti,
        cv_mean_zscores=cv_z, n_paths, P,
        setup_sec, sample_sec, ols_sec,
        elapsed_sec=(time_ns() - t0) * 1.0e-9)
end
