# Unbiased complex contour deformation for auxiliary-field orbital LRFEP:
#   Level 1 (lrfep_optimize_contour_shift): sign/variance-minimizing constant complex
#     shift (theta_pos, theta_neg) via Cauchy deformation + independent CRN guard.
#   Level 2 (lrfep_contour_sample): orthogonal Matsubara Fourier transform + smooth
#     bounded-tail RPA bijection with exact Jacobian + Gaussian weight correction.

function _cd_eval_path_moments!(
    scr, centered::_LRFEPCompactCentered, data, setup,
    Z_pos::AbstractMatrix{Float64}, Z_neg::AbstractMatrix{Float64},
    mom_re::Vector{Float64}, grids=setup.grids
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
                return _cd_eval_path_moments!(
                    replay.scratch, centered, data, setup, Z_pos, Z_neg, mom_re, setup.replay)
            end
        end

        noise += _lrfep_analytic_noise(centered, setup, scr.xi_p1, scr.xi_n1, scr.Yp1, scr.Yn1)
        iszero(setup.n_partial) && continue
        log_n += _lrfep_analytic_slice!(V, grid, centered, scr.Yp1, scr.Yn1, scr.ws)
    end

    up, dn, M = setup.up, setup.dn, setup.M
    step = grid.H
    basis = V isa _LRFEPUDV ? step.basis : nothing
    coeffs = if V isa Matrix
        if 1 < up < M || 1 < dn < M
            _lrfep_hessenberg_elem_sym!(scr.hess_e, scr.hess_A, scr.hess_v, scr.hess_w, scr.hess_f, V)
        end
        scr.hess_e
    else
        nothing
    end

    k_tot = length(mom_re)
    fill!(mom_re, 0.0)
    z = 0.0 + 0.0im
    energy = 0.0 + 0.0im
    scale = 0.0

    if up > 0 && dn > 0
        zu, eu, lu, _ = _lrfep_wick_spin!(scr.wick.up, scr.wick, data, V, up, M, true, coeffs, basis)
        if up == dn
            zd, ed, ld = zu, eu, lu
            dn_mom = scr.wick.up
        else
            zd, ed, ld, _ = _lrfep_wick_spin!(scr.wick.dn, scr.wick, data, V, dn, M, true, coeffs, basis)
            dn_mom = scr.wick.dn
        end
        z = zu * zd
        energy = data.scalar * z + eu * zd + zu * ed
        scale = lu + ld
        @inbounds for a in eachindex(data.signs)
            energy += data.signs[a] * scr.wick.up[a] * dn_mom[a]
        end
        if abs(zu) > 1.0e-14 && abs(zd) > 1.0e-14
            inv_zu = inv(zu)
            inv_zd = inv(zd)
            @inbounds for a in 1:k_tot
                mom_re[a] = real(scr.wick.up[a] * inv_zu + dn_mom[a] * inv_zd)
            end
        end
    else
        nz_n = max(up, dn)
        z_nz, e_nz, l_nz, _ = _lrfep_wick_spin!(scr.wick.up, scr.wick, data, V, nz_n, M, true, coeffs, basis)
        z = z_nz
        energy = data.scalar * z_nz + e_nz
        scale = l_nz
        if abs(z_nz) > 1.0e-14
            inv_z = inv(z_nz)
            @inbounds for a in 1:k_tot
                mom_re[a] = real(scr.wick.up[a] * inv_z)
            end
        end
    end

    scale_var = scale + setup.n_partial * log_n + 2.0 * grid.hr * real(noise)
    phase = cis(2.0 * grid.hr * imag(noise))
    weight = real(phase * z)
    numerator = real(phase * energy)
    m = max(abs(weight), abs(numerator))
    abs_z = abs(z)
    log_mag_z = (iszero(abs_z) || !isfinite(scale_var)) ? -Inf : (scale_var + log(abs_z))
    sample = if iszero(m) || !isfinite(scale_var)
        (-Inf, 0.0, 0.0)
    else
        (scale_var + log(m), weight / m, numerator / m)
    end
    return log_mag_z, sample
end

function _cd_eval_batch(
    centered::_LRFEPCompactCentered, data, n_up::Int, n_dn::Int, beta::Float64, P::Int,
    Zp_list::Vector{Matrix{Float64}}, Zn_list::Vector{Matrix{Float64}};
    eig=nothing, spread=nothing
)
    setup = (eig !== nothing && spread !== nothing) ?
        _lrfep_analytic_setup(centered, n_up, n_dn, beta, P, false; eig, spread) :
        _lrfep_analytic_setup(centered, n_up, n_dn, beta, P, false)
    factor = centered.factor
    kp = size(factor.B_pos, 2)
    kn = size(factor.B_neg, 2)
    k_tot = kp + kn
    n_paths = length(Zp_list)

    log_mags = Vector{Float64}(undef, n_paths)
    logs_w = Vector{Float64}(undef, n_paths)
    ws = Vector{Float64}(undef, n_paths)
    mom_mat = Matrix{Float64}(undef, k_tot, n_paths)
    xneg_sums = Matrix{Float64}(undef, kn, n_paths)

    nt = max(1, nthreads())
    scratches = [_lrfep_make_analytic_scratch(centered, data, setup) for _ in 1:nt]
    @threads for tid in 1:nt
        scr = scratches[tid]
        mom_buf = Vector{Float64}(undef, k_tot)
        for m in tid:nt:n_paths
            Zp = Zp_list[m]
            Zn = Zn_list[m]
            lmz, (lw, w_s, _) = _cd_eval_path_moments!(scr, centered, data, setup, Zp, Zn, mom_buf)
            log_mags[m] = lmz
            logs_w[m] = lw
            ws[m] = w_s
            @inbounds for a in 1:k_tot
                mom_mat[a, m] = mom_buf[a]
            end
            @inbounds for b in 1:kn
                s_b = 0.0
                for p in 1:P
                    s_b += Zn[b, p]
                end
                xneg_sums[b, m] = s_b
            end
        end
    end

    # Include constant_log so E[|g|^2] across different shift parameters is strictly comparable!
    clog = setup.constant_log
    m_max = maximum(log_mags)
    if !isfinite(m_max)
        return (; log_m2=Inf, ess_ratio=0.0, avg_phase=0.0,
            pq_mom_pos=zeros(Float64, kp), pq_xneg_sum=zeros(Float64, kn))
    end

    g2_rel = Vector{Float64}(undef, n_paths)
    @inbounds for m in 1:n_paths
        lm = log_mags[m]
        g2_rel[m] = isfinite(lm) ? exp(clamp(2.0 * (lm - m_max), -700.0, 0.0)) : 0.0
    end
    sum_g2 = sum(g2_rel)
    if !(sum_g2 > 0.0 && isfinite(sum_g2))
        return (; log_m2=Inf, ess_ratio=0.0, avg_phase=0.0,
            pq_mom_pos=zeros(Float64, kp), pq_xneg_sum=zeros(Float64, kn))
    end
    log_m2 = 2.0 * (clog + m_max) + log(sum_g2 / n_paths)

    pq_mom_pos = zeros(Float64, kp)
    inv_sg2 = inv(sum_g2)
    @inbounds for m in 1:n_paths
        wm = g2_rel[m] * inv_sg2
        wm == 0.0 && continue
        for a in 1:kp
            pq_mom_pos[a] += wm * mom_mat[a, m]
        end
    end
    pq_xneg_sum = zeros(Float64, kn)
    @inbounds for m in 1:n_paths
        wm = g2_rel[m] * inv_sg2
        wm == 0.0 && continue
        for b in 1:kn
            pq_xneg_sum[b] += wm * xneg_sums[b, m]
        end
    end

    off_w = maximum(logs_w)
    w_vals = _lrfep_scaled_values(logs_w, ws, off_w)
    ess, _ = _lrfep_ess_and_maxfrac(w_vals)
    avg_phase = _lrfep_avg_phase(w_vals)
    return (; log_m2, ess_ratio=ess / n_paths, avg_phase, pq_mom_pos, pq_xneg_sum)
end

function _cd_sample_field_batch(kp::Int, kn::Int, P::Int, n_paths::Int, base_seed::Int)
    Zp_list = Vector{Matrix{Float64}}(undef, n_paths)
    Zn_list = Vector{Matrix{Float64}}(undef, n_paths)
    for m in 1:n_paths
        prng = Xoshiro(base_seed + m)
        Zp_list[m] = randn(prng, kp, P)
        Zn_list[m] = randn(prng, kn, P)
    end
    return Zp_list, Zn_list
end

"""
    lrfep_optimize_contour_shift(ham_or_factor, n_up::Int, n_dn::Int, beta::Real;
                                 P=4, n_iters=10, n_opt_paths=96, n_val_paths=128,
                                 lr=0.6, max_step=1.5, seed=1001, init=:hartree, hf=nothing)

Optimize constant complex auxiliary-field contour shifts `(theta_pos, theta_neg)`
to minimize the second-moment variance proxy `log E[|g|^2]` using exact channel
moments (`Re <L_a>`) and score gradients, guarded by an independent common-random-number
validation batch. Preserves strict Cauchy-integral unbiasedness and adds zero runtime
overhead during production sampling.
"""
function lrfep_optimize_contour_shift(
    ham_or_factor::Union{OrbitalLRFEPFactor,ISDFHamiltonian}, n_up::Int, n_dn::Int, beta::Real;
    P::Int=4,
    n_iters::Int=10,
    n_opt_paths::Int=96,
    n_val_paths::Int=128,
    lr::Real=0.6,
    max_step::Real=1.5,
    seed::Int=1001,
    init::Symbol=:hartree,
    hf=nothing,
)
    t0 = time_ns()
    bf = _orbital_beta(beta)
    P >= 1 || throw(ArgumentError("P must be >= 1"))
    n_iters >= 0 || throw(ArgumentError("n_iters must be >= 0"))
    init in (:hartree, :none) || throw(ArgumentError("init must be :hartree or :none"))
    factor = _sp_as_factor(ham_or_factor)
    _validate_isdf_spin(factor.M, n_up, n_dn)
    N = n_up + n_dn
    kp = size(factor.B_pos, 2)
    kn = size(factor.B_neg, 2)

    if N == 0 || factor.R_eff == 0 || (kp + kn) == 0
        tp0 = zeros(Float64, kp)
        tn0 = zeros(Float64, kn)
        return (; theta_pos=tp0, theta_neg=tn0, centered=_lrfep_as_compact(factor),
            improved=false, val_log_m2_init=0.0, val_log_m2_opt=0.0,
            val_ess_init=1.0, val_ess_opt=1.0, val_phase_init=1.0, val_phase_opt=1.0,
            elapsed_sec=(time_ns() - t0) * 1.0e-9)
    end

    theta_pos = zeros(Float64, kp)
    theta_neg = zeros(Float64, kn)
    if init === :hartree
        hf_use = hf === nothing ? lrfep_saddle_hf(factor, n_up, n_dn; beta=bf) : hf
        gamma_tot = hf_use.gamma_up .+ hf_use.gamma_dn
        GP = gamma_tot * factor.pivots
        s = Vector{Float64}(undef, factor.R_eff)
        @inbounds for mu in 1:factor.R_eff
            acc = 0.0
            for i in 1:factor.M
                acc += factor.pivots[i, mu] * GP[i, mu]
            end
            s[mu] = acc
        end
        kp > 0 && mul!(theta_pos, transpose(factor.B_pos), s)
        kn > 0 && mul!(theta_neg, transpose(factor.B_neg), s)
    end

    data = _lrfep_wick_data(factor)
    Zval_p, Zval_n = _cd_sample_field_batch(kp, kn, P, n_val_paths, seed + 777_777)

    best_tp = copy(theta_pos)
    best_tn = copy(theta_neg)
    best_centered = _lrfep_build_compact_shifted(factor, best_tp, best_tn, N)
    val0 = _cd_eval_batch(best_centered, data, n_up, n_dn, bf, P, Zval_p, Zval_n)
    val_log_m2_init = val0.log_m2
    best_log_m2 = val0.log_m2
    val_ess_init = val0.ess_ratio
    best_ess = val0.ess_ratio
    val_phase_init = val0.avg_phase
    best_phase = val0.avg_phase

    cur_lr = Float64(lr)
    mstep = Float64(max_step)
    tau = bf / P
    neg_scale = sqrt(tau) / (2.0 * bf)
    cur_centered = best_centered

    for it in 1:n_iters
        Zopt_p, Zopt_n = _cd_sample_field_batch(kp, kn, P, n_opt_paths, seed + 10_000 * it)
        opt_stat = _cd_eval_batch(cur_centered, data, n_up, n_dn, bf, P, Zopt_p, Zopt_n)
        isfinite(opt_stat.log_m2) || break

        cand_tp = copy(theta_pos)
        cand_tn = copy(theta_neg)
        @inbounds for a in 1:kp
            d = clamp(opt_stat.pq_mom_pos[a] - theta_pos[a], -mstep, mstep)
            cand_tp[a] += cur_lr * d
        end
        @inbounds for b in 1:kn
            d = clamp(neg_scale * opt_stat.pq_xneg_sum[b], -mstep, mstep)
            cand_tn[b] += cur_lr * d
        end

        cand_centered = _lrfep_build_compact_shifted(factor, cand_tp, cand_tn, N)
        val_cand = _cd_eval_batch(cand_centered, data, n_up, n_dn, bf, P, Zval_p, Zval_n)
        if val_cand.log_m2 < best_log_m2 - 1.0e-7
            best_log_m2 = val_cand.log_m2
            best_tp .= cand_tp
            best_tn .= cand_tn
            best_centered = cand_centered
            best_ess = val_cand.ess_ratio
            best_phase = val_cand.avg_phase
            theta_pos .= cand_tp
            theta_neg .= cand_tn
            cur_centered = cand_centered
        else
            cur_lr *= 0.7
            cur_lr < 0.05 && break
        end
    end

    return (;
        theta_pos=best_tp,
        theta_neg=best_tn,
        centered=best_centered,
        improved=(best_log_m2 < val_log_m2_init - 1.0e-6),
        val_log_m2_init,
        val_log_m2_opt=best_log_m2,
        val_ess_init,
        val_ess_opt=best_ess,
        val_phase_init,
        val_phase_opt=best_phase,
        elapsed_sec=(time_ns() - t0) * 1.0e-9,
    )
end

# ------------------------------------------------------------------------------
# Level 2: Orthogonal Real Matsubara + Smooth Bounded-Tail RPA Contour
# ------------------------------------------------------------------------------

function _cd_real_fourier_matrix(P::Int)
    F = Matrix{Float64}(undef, P, P)
    omegas = Vector{Float64}(undef, P)
    rt1_P = inv(sqrt(Float64(P)))
    rt2_P = sqrt(2.0 / Float64(P))

    # Zero Matsubara frequency (m = 0)
    @inbounds for p in 1:P
        F[p, 1] = rt1_P
    end
    omegas[1] = 0.0

    col = 2
    n_pairs = div(P - 1, 2)
    @inbounds for m in 1:n_pairs
        for p in 1:P
            ang = 2.0 * pi * m * (p - 1) / P
            F[p, col] = rt2_P * cos(ang)
            F[p, col + 1] = rt2_P * sin(ang)
        end
        omegas[col] = Float64(m)
        omegas[col + 1] = Float64(m)
        col += 2
    end
    if iseven(P)
        @inbounds for p in 1:P
            F[p, col] = isodd(p) ? rt1_P : -rt1_P
        end
        omegas[col] = 0.5 * Float64(P)
    end
    return F, omegas
end

function _cd_matsubara_rpa_cov(factor::OrbitalLRFEPFactor, hf, beta::Float64, omega_m::Float64)
    M, R = factor.M, factor.R_eff
    kp = size(factor.B_pos, 2)
    kp == 0 && return zeros(Float64, 0, 0)
    B_pos = factor.B_pos
    P_up, P_dn = _sp_spin_mo_pivots(factor, hf)
    same_spin = (hf.C_up == hf.C_dn) && (hf.eps_up == hf.eps_dn) && (hf.mu_up == hf.mu_dn)

    L_off_up, L_diag_up = _sp_ft_spin_pair_blocks(P_up, B_pos)
    n_pairs = M * (M - 1) ÷ 2
    M_mat = zeros(Float64, kp, kp)
    W_off = similar(L_off_up)
    W_diag = similar(L_diag_up)
    zero_mode = iszero(omega_m)
    w2 = omega_m * omega_m

    function accum_spin!(L_off, L_diag, eps, occ, scale::Float64)
        if n_pairs > 0
            row = 0
            @inbounds for q in 2:M, p in 1:(q - 1)
                row += 1
                d = eps[q] - eps[p]
                df = occ[p] - occ[q]
                chi = if zero_mode && abs(d) < 1.0e-11
                    fmid = 0.5 * (occ[p] + occ[q])
                    2.0 * beta * fmid * (1.0 - fmid)
                else
                    (2.0 * d * df) / (d * d + w2)
                end
                for j in 1:kp
                    W_off[row, j] = (scale * chi) * L_off[row, j]
                end
            end
            mul!(M_mat, transpose(L_off), W_off, 1.0, 1.0)
        end
        if zero_mode
            w_diag = Vector{Float64}(undef, M)
            @inbounds for p in 1:M
                f = occ[p]
                w_p = beta * f * (1.0 - f)
                w_diag[p] = w_p
                for j in 1:kp
                    W_diag[p, j] = (scale * w_p) * L_diag[p, j]
                end
            end
            mul!(M_mat, transpose(L_diag), W_diag, 1.0, 1.0)
            sum_w = sum(w_diag)
            if sum_w > 1.0e-14
                v_mean = transpose(L_diag) * w_diag
                mul!(M_mat, v_mean, transpose(v_mean), -scale / sum_w, 1.0)
            end
        end
    end

    accum_spin!(L_off_up, L_diag_up, hf.eps_up, hf.occ_up, same_spin ? 2.0 : 1.0)
    if !same_spin
        L_off_dn, L_diag_dn = _sp_ft_spin_pair_blocks(P_dn, B_pos)
        accum_spin!(L_off_dn, L_diag_dn, hf.eps_dn, hf.occ_dn, 1.0)
    end
    Xi = _isdf_symmetric_average.(M_mat, transpose(M_mat))
    sp = eigen(Symmetric(Xi))
    vals = max.(sp.values, 0.0)
    return sp.vectors * Diagonal(vals) * transpose(sp.vectors)
end

function _cd_build_rpa_modes(factor::OrbitalLRFEPFactor, n_up::Int, n_dn::Int, beta::Float64, P::Int,
    alpha::Float64, hf)
    F, m_ints = _cd_real_fourier_matrix(P)
    Ft = Matrix(transpose(F))
    kp = size(factor.B_pos, 2)
    hf_use = hf === nothing ? lrfep_saddle_hf(factor, n_up, n_dn; beta) : hf

    # Cache Matsubara covariances by integer frequency index (sine/cosine pairs share omega_m)
    cov_cache = Dict{Float64,Tuple{Matrix{Float64},Vector{Float64}}}()
    Q_modes = Vector{Matrix{Float64}}(undef, P)
    a_modes = Vector{Vector{Float64}}(undef, P)
    for c in 1:P
        m_val = m_ints[c]
        if haskey(cov_cache, m_val)
            Q_modes[c], a_modes[c] = cov_cache[m_val]
        else
            omega = (2.0 * pi / beta) * m_val
            Pi_m = _cd_matsubara_rpa_cov(factor, hf_use, beta, omega)
            sp = kp > 0 ? eigen(Symmetric(Pi_m)) : nothing
            if sp === nothing
                Q_m = zeros(Float64, 0, 0)
                a_m = zeros(Float64, 0)
            else
                Q_m = sp.vectors
                a_m = [inv(sqrt(1.0 + alpha * max(v, 0.0))) for v in sp.values]
            end
            cov_cache[m_val] = (Q_m, a_m)
            Q_modes[c], a_modes[c] = Q_m, a_m
        end
    end
    return (; F, Ft, Q_modes, a_modes, hf=hf_use)
end

@inline function _cd_smooth_deform_1d(u::Float64, a::Float64, r::Float64)
    abs(1.0 - a) < 1.0e-15 && return u, 0.0
    t = tanh(u / r)
    xi = u - (1.0 - a) * r * t
    jac = 1.0 - (1.0 - a) * (1.0 - t * t)
    dlogw = log(jac) + 0.5 * (u * u - xi * xi)
    return xi, dlogw
end

function _cd_deform_matrix!(U_freq::Matrix{Float64}, X_freq::Matrix{Float64}, Z_out::Matrix{Float64},
    Ft::Matrix{Float64}, Q_modes::Vector{Matrix{Float64}}, a_modes::Vector{Vector{Float64}}, r::Float64,
    y_buf::Vector{Float64}, xi_buf::Vector{Float64})::Float64
    kp, P = size(U_freq)
    kp == 0 && return 0.0
    dlogw_total = 0.0
    for c in 1:P
        Q_m = Q_modes[c]
        a_m = a_modes[c]
        u_col = view(U_freq, :, c)
        mul!(y_buf, transpose(Q_m), u_col)
        @inbounds for j in 1:kp
            xi_j, dlw = _cd_smooth_deform_1d(y_buf[j], a_m[j], r)
            xi_buf[j] = xi_j
            dlogw_total += dlw
        end
        mul!(view(X_freq, :, c), Q_m, xi_buf)
    end
    mul!(Z_out, X_freq, Ft)
    return dlogw_total
end

"""
    lrfep_contour_sample(ham_or_factor, n_up::Int, n_dn::Int, beta::Real;
                         P=4, n_paths=512, seed=42, mode=:full,
                         alpha=1.0, radius=3.5, n_opt_iters=8, n_opt_paths=96,
                         n_val_paths=128, hf=nothing)

Strictly unbiased finite-temperature canonical orbital LRFEP sampler with
Cauchy-theorem-exact complex contour deformation:
- `mode=:shift_only`: Level-1 sign/variance-optimized constant complex shift only.
- `mode=:rpa_smooth`: Level-2 smooth bounded-tail Matsubara-RPA contour compression
  around thermal Hartree centering (guaranteed finite variance for all modes).
- `mode=:full`: combines Level-1 optimized constant shift and Level-2 smooth Matsubara-RPA
  contour compression.
"""
function lrfep_contour_sample(
    ham_or_factor::Union{OrbitalLRFEPFactor,ISDFHamiltonian}, n_up::Int, n_dn::Int, beta::Real;
    P::Int=4,
    n_paths::Int=512,
    seed::Int=42,
    mode::Symbol=:full,
    alpha::Real=1.0,
    radius::Real=3.5,
    n_opt_iters::Int=8,
    n_opt_paths::Int=96,
    n_val_paths::Int=128,
    hf=nothing,
)
    t0 = time_ns()
    bf = _orbital_beta(beta)
    P >= 1 || throw(ArgumentError("P must be >= 1"))
    n_paths >= 16 || throw(ArgumentError("n_paths must be >= 16"))
    mode in (:shift_only, :rpa_smooth, :full) ||
        throw(ArgumentError("mode must be :shift_only, :rpa_smooth, or :full"))
    af = _lrfep_nonnegative(Float64(alpha), "alpha")
    rf = _lrfep_positive(Float64(radius), "radius")

    factor = _sp_as_factor(ham_or_factor)
    _validate_isdf_spin(factor.M, n_up, n_dn)
    hf_use = hf === nothing ? lrfep_saddle_hf(factor, n_up, n_dn; beta=bf) : hf

    if factor.R_eff == 0 && factor.shell_M === nothing
        exact = _lrfep_adaptive_exact_thermo(factor, n_up, n_dn, bf)
        return (; energy=exact.energy, energy_se=0.0, free_energy=exact.free_energy,
            avg_phase=1.0, ess=Float64(n_paths), ess_ratio=1.0, n_paths, P, mode,
            shift_info=nothing, opt_sec=0.0, setup_sec=0.0, sample_sec=0.0,
            elapsed_sec=(time_ns() - t0) * 1.0e-9)
    end

    use_shift = mode in (:shift_only, :full)
    use_rpa = mode in (:rpa_smooth, :full)

    shift_info = if use_shift
        lrfep_optimize_contour_shift(factor, n_up, n_dn, bf; P, n_iters=n_opt_iters,
            n_opt_paths, n_val_paths, seed=(seed + 900_000), init=:hartree, hf=hf_use)
    else
        nothing
    end
    opt_sec = shift_info === nothing ? 0.0 : shift_info.elapsed_sec

    t_setup = time_ns()
    centered = shift_info === nothing ?
        _lrfep_apply_centering_compact(factor, n_up, n_dn, bf, :hartree) :
        shift_info.centered
    data = _lrfep_wick_data(factor)
    setup = _lrfep_analytic_setup(centered, n_up, n_dn, bf, P, false)
    kp = size(factor.B_pos, 2)
    kn = size(factor.B_neg, 2)
    rpa_modes = use_rpa ? _cd_build_rpa_modes(factor, n_up, n_dn, bf, P, af, hf_use) : nothing
    setup_sec = (time_ns() - t_setup) * 1.0e-9

    t_samp = time_ns()
    logs = Vector{Float64}(undef, n_paths)
    ws = Vector{Float64}(undef, n_paths)
    ns = Vector{Float64}(undef, n_paths)

    nt = max(1, nthreads())
    scratches = [_lrfep_make_analytic_scratch(centered, data, setup) for _ in 1:nt]

    @threads for tid in 1:nt
        scr = scratches[tid]
        U_freq = Matrix{Float64}(undef, kp, P)
        X_freq = Matrix{Float64}(undef, kp, P)
        Z_pos = Matrix{Float64}(undef, kp, P)
        Z_neg = Matrix{Float64}(undef, kn, P)
        y_buf = Vector{Float64}(undef, kp)
        xi_buf = Vector{Float64}(undef, kp)

        for m in tid:nt:n_paths
            prng = Xoshiro(seed + m)
            randn!(prng, Z_neg)
            dlogw = 0.0
            if use_rpa && kp > 0
                randn!(prng, U_freq)
                dlogw = _cd_deform_matrix!(U_freq, X_freq, Z_pos, rpa_modes.Ft,
                    rpa_modes.Q_modes, rpa_modes.a_modes, rf, y_buf, xi_buf)
            else
                randn!(prng, Z_pos)
            end
            lp, wp, np_v = _fs_eval_fixed_grid_path!(scr, centered, data, setup, Z_pos, Z_neg)
            logs[m] = isfinite(lp) ? (lp + dlogw) : -Inf
            ws[m] = wp
            ns[m] = np_v
        end
    end
    sample_sec = (time_ns() - t_samp) * 1.0e-9

    off = maximum(logs)
    w_vals = _lrfep_scaled_values(logs, ws, off)
    n_vals = _lrfep_scaled_values(logs, ns, off)
    ess, max_f = _lrfep_ess_and_maxfrac(w_vals)
    avg_phase = _lrfep_avg_phase(w_vals)
    ratio_fn(num, den) = (isfinite(num) && isfinite(den) && den > 0.0) ? (num / den) : NaN
    jk = _lrfep_block_jackknife(ratio_fn, max_f, ess, n_vals, w_vals)
    zm = mean(w_vals)
    logZ = zm > 0.0 ? (setup.constant_log + off + log(zm)) : NaN
    free_energy = isfinite(logZ) ? (-logZ / bf) : NaN

    return (;
        energy=jk.est,
        energy_se=jk.se,
        free_energy,
        avg_phase,
        ess,
        ess_ratio=ess / n_paths,
        n_paths,
        P,
        mode,
        shift_info,
        opt_sec,
        setup_sec,
        sample_sec,
        elapsed_sec=(time_ns() - t0) * 1.0e-9,
    )
end
