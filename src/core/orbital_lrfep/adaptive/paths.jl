# One path with finite-difference endpoints, including stabilized replay.

_lrfep_adaptive_propagator(M, n_cols, step) = zeros(ComplexF64, M, n_cols)
_lrfep_adaptive_propagator(M, n_cols, step::NamedTuple) = _lrfep_udv_init(M, n_cols)

function _lrfep_make_paired_scratch(M::Int, n_cols::Int, R_eff::Int, k_pos::Int, k_neg::Int,
    step=nothing, fallback=nothing)
    replay = if fallback === nothing
        nothing
    else
        (; fallback..., rng=Xoshiro(0),
            scratch=_lrfep_make_paired_scratch(M, n_cols, R_eff, k_pos, k_neg, fallback.coarse[1]))
    end
    return (;
        replay,
        Vc = ntuple(_ -> _lrfep_adaptive_propagator(M, n_cols, step), 2),
        Vf = ntuple(_ -> _lrfep_adaptive_propagator(M, n_cols, step), 2),
        ws = OrbitalLRFEPWorkspace(M, n_cols, R_eff),
        hess_A = Matrix{ComplexF64}(undef, n_cols, n_cols),
        hess_v = Vector{ComplexF64}(undef, n_cols),
        hess_w = Vector{ComplexF64}(undef, n_cols),
        hess_f = Matrix{ComplexF64}(undef, n_cols + 1, n_cols + 1),
        hess_e = Vector{ComplexF64}(undef, n_cols + 1),
        xi_p1 = zeros(Float64, k_pos), xi_p2 = zeros(Float64, k_pos), xi_pc = zeros(Float64, k_pos),
        xi_n1 = zeros(Float64, k_neg), xi_n2 = zeros(Float64, k_neg), xi_nc = zeros(Float64, k_neg),
        Yp1 = zeros(Float64, R_eff), Yp2 = zeros(Float64, R_eff), Ypc = zeros(Float64, R_eff),
        Yn1 = zeros(Float64, R_eff), Yn2 = zeros(Float64, R_eff), Ync = zeros(Float64, R_eff),
    )
end

function _lrfep_reset_adaptive_propagator!(V::Matrix)
    fill!(V, 0)
    @inbounds for i in axes(V, 2)
        V[i, i] = 1
    end
    return nothing
end

_lrfep_reset_adaptive_propagator!(V::_LRFEPUDV) = _lrfep_udv_reset!(V)

@inline function _lrfep_adaptive_slice!(V::Matrix, step, pivots, norms, inv_norms, R, yp, yn, hr, shell, ws)
    _lrfep_slice_fast!(V, step, pivots, norms, inv_norms, R, yp, yn, hr, shell, ws)
    return _lrfep_rescale!(V)
end

@inline function _lrfep_adaptive_slice!(V::_LRFEPUDV, step, pivots, norms, inv_norms, R, yp, yn, hr, shell, ws)
    _lrfep_udv_slice!(V, step, yp, yn, ws)
    return 0.0
end

@inline function _lrfep_adaptive_sector_log(scr, U::Matrix, up, dn, phase, off)
    z = _lrfep_sector_trace_fast!(scr.hess_e, scr.hess_A, scr.hess_v, scr.hess_w, scr.hess_f, U, up, dn)
    w = real(z * phase)
    return sign(w), _lrfep_path_log(w, off)
end

function _lrfep_adaptive_sector_log(scr, U::_LRFEPUDV, up, dn, phase, off)
    z, log_z = _lrfep_udv_sector_log(U, up, dn)
    w = real(z * phase)
    return sign(w), _lrfep_path_log(w, off + log_z)
end

@inline function _lrfep_adaptive_sector_log(scr, U, up, dn, phase, off, ::Val{false})
    return _lrfep_adaptive_sector_log(scr, U, up, dn, phase, off)
end

@inline function _lrfep_adaptive_sector_log(scr, U::Matrix, up, dn, phase, off, ::Val{true})
    return (_lrfep_adaptive_sector_log(scr, U, up, dn, phase, off)..., 0)
end

function _lrfep_adaptive_sector_log(scr, U::_LRFEPUDV, up, dn, phase, off, ::Val{true})
    z, log_z, fallbacks = _lrfep_udv_sector_log(U, up, dn, Val(true))
    w = real(z * phase)
    return sign(w), _lrfep_path_log(w, off + log_z), fallbacks
end

@inline function _lrfep_record_path_endpoint!(scr, U, log_n::Float64, t::Float64, energy_ref::Float64,
    N::Int, n_partial::Int, n_full::Int, up_rem::Int, dn_rem::Int,
    fp::Float64, fn::Float64, sc_p::Float64, sc_n::Float64, rt_tau::Float64,
    track::Val{D}=Val(false),
) where {D}
    full_re = n_full * rt_tau * fn - N * rt_tau * sc_n
    full_im = n_full * rt_tau * fp - N * rt_tau * sc_p
    off = muladd(n_partial, log_n, -t * energy_ref) + full_re
    full_phase = cis(full_im)
    if iszero(n_partial)
        w = real(full_phase)
        endpoint = (sign(w), _lrfep_path_log(w, off))
        return D ? (endpoint..., 0) : endpoint
    end
    return _lrfep_adaptive_sector_log(scr, U, up_rem, dn_rem, full_phase, off, track)
end

_lrfep_note_replay(::Val{false}, result) = result
_lrfep_note_replay(::Val{true}, (endpoints, replays, fallbacks)) = (endpoints, replays + 1, fallbacks)

_lrfep_fd_path_result(::Val{false}, points) = points
_lrfep_fd_path_result(::Val{true}, points) = (map(p -> (p[1], p[2]), points), 0, sum(last, points))

function _lrfep_paired_single_path!(
    scr, centered::_LRFEPCompactCentered, P_c::Int, N::Int, n_cols::Int, n_partial::Int, n_full::Int,
    up_rem::Int, dn_rem::Int, times, hr_c, hr_f, Hc, Hf, Sc, Sf, full_coeffs, energy_ref::Float64,
    rng::Xoshiro, track::Val=Val(false),
)
    factor = centered.factor
    pivots = factor.pivots
    R_eff = factor.R_eff
    nrm2s = centered.pivot_nrm2
    inv_nrm2s = centered.pivot_inv_nrm2
    has_shift = centered.has_scalar_shift
    s_pos = centered.s_pos
    s_neg = centered.s_neg
    inv_rt2 = inv(sqrt(2.0))
    k_pos = length(scr.xi_p1)
    k_neg = length(scr.xi_n1)
    replay = scr.replay
    spread_c, spread_f = 0.0, 0.0
    if replay !== nothing
        copy!(replay.rng, rng)
        spread_c = spread_f = replay.spread
    end

    V_c1, V_c2 = scr.Vc[1], scr.Vc[2]
    V_f1, V_f2 = scr.Vf[1], scr.Vf[2]
    _lrfep_reset_adaptive_propagator!(V_c1)
    _lrfep_reset_adaptive_propagator!(V_c2)
    _lrfep_reset_adaptive_propagator!(V_f1)
    _lrfep_reset_adaptive_propagator!(V_f2)
    ln_c1 = 0.0; ln_c2 = 0.0; ln_f1 = 0.0; ln_f2 = 0.0
    full_p_c = 0.0; full_n_c = 0.0; full_p_f = 0.0; full_n_f = 0.0
    sc_p_c = 0.0; sc_n_c = 0.0; sc_p_f = 0.0; sc_n_f = 0.0

    Hc1, Hc2 = Hc[1], Hc[2]
    Hf1, Hf2 = Hf[1], Hf[2]
    Sc1, Sc2 = Sc[1], Sc[2]
    Sf1, Sf2 = Sf[1], Sf[2]
    hrc1, hrc2 = hr_c[1], hr_c[2]
    hrf1, hrf2 = hr_f[1], hr_f[2]
    ws = scr.ws

    for _ in 1:P_c
        N == 0 && break
        randn!(rng, scr.xi_p1); randn!(rng, scr.xi_p2)
        randn!(rng, scr.xi_n1); randn!(rng, scr.xi_n2)
        @inbounds for k in 1:k_pos
            scr.xi_pc[k] = (scr.xi_p1[k] + scr.xi_p2[k]) * inv_rt2
        end
        @inbounds for k in 1:k_neg
            scr.xi_nc[k] = (scr.xi_n1[k] + scr.xi_n2[k]) * inv_rt2
        end
        _lrfep_field!(scr.Yp1, factor.B_pos, scr.xi_p1)
        _lrfep_field!(scr.Yp2, factor.B_pos, scr.xi_p2)
        _lrfep_field!(scr.Ypc, factor.B_pos, scr.xi_pc)
        _lrfep_field!(scr.Yn1, factor.B_neg, scr.xi_n1)
        _lrfep_field!(scr.Yn2, factor.B_neg, scr.xi_n2)
        _lrfep_field!(scr.Ync, factor.B_neg, scr.xi_nc)

        if replay !== nothing
            spread_c = _lrfep_accumulate_real_spread(spread_c, nrm2s, scr.Ync, hrc2)
            spread_f = _lrfep_accumulate_real_spread(spread_f, nrm2s, scr.Yn1, hrf2)
            spread_f = _lrfep_accumulate_real_spread(spread_f, nrm2s, scr.Yn2, hrf2)
            if max(spread_c, spread_f) > _LRFEP_UDV_THRESHOLD
                # Replay both grids from the start to preserve their coupling.
                copy!(rng, replay.rng)
                shells = (nothing, nothing)
                result = _lrfep_paired_single_path!(replay.scratch, centered, P_c, N, n_cols,
                    n_partial, n_full, up_rem, dn_rem, times, hr_c, hr_f, replay.coarse,
                    replay.fine, shells, shells, full_coeffs, energy_ref, rng, track)
                return _lrfep_note_replay(track, result)
            end
        end

        if has_shift
            sc_p_c += dot(s_pos, scr.xi_pc)
            sc_n_c += dot(s_neg, scr.xi_nc)
            sc_p_f += dot(s_pos, scr.xi_p1) + dot(s_pos, scr.xi_p2)
            sc_n_f += dot(s_neg, scr.xi_n1) + dot(s_neg, scr.xi_n2)
        end
        if full_coeffs !== nothing
            full_p_c += dot(full_coeffs, scr.Ypc)
            full_n_c += dot(full_coeffs, scr.Ync)
            full_p_f += dot(full_coeffs, scr.Yp1) + dot(full_coeffs, scr.Yp2)
            full_n_f += dot(full_coeffs, scr.Yn1) + dot(full_coeffs, scr.Yn2)
        end
        n_partial == 0 && continue

        ln_c1 += _lrfep_adaptive_slice!(V_c1, Hc1, pivots, nrm2s, inv_nrm2s, R_eff, scr.Ypc, scr.Ync, hrc1, Sc1, ws)
        ln_c2 += _lrfep_adaptive_slice!(V_c2, Hc2, pivots, nrm2s, inv_nrm2s, R_eff, scr.Ypc, scr.Ync, hrc2, Sc2, ws)

        ln_f1 += _lrfep_adaptive_slice!(V_f1, Hf1, pivots, nrm2s, inv_nrm2s, R_eff, scr.Yp1, scr.Yn1, hrf1, Sf1, ws)
        ln_f1 += _lrfep_adaptive_slice!(V_f1, Hf1, pivots, nrm2s, inv_nrm2s, R_eff, scr.Yp2, scr.Yn2, hrf1, Sf1, ws)

        ln_f2 += _lrfep_adaptive_slice!(V_f2, Hf2, pivots, nrm2s, inv_nrm2s, R_eff, scr.Yp1, scr.Yn1, hrf2, Sf2, ws)
        ln_f2 += _lrfep_adaptive_slice!(V_f2, Hf2, pivots, nrm2s, inv_nrm2s, R_eff, scr.Yp2, scr.Yn2, hrf2, Sf2, ws)
    end

    c1 = _lrfep_record_path_endpoint!(scr, V_c1, ln_c1, times[1], energy_ref, N, n_partial, n_full, up_rem, dn_rem, full_p_c, full_n_c, sc_p_c, sc_n_c, 2 * hrc1, track)
    c2 = _lrfep_record_path_endpoint!(scr, V_c2, ln_c2, times[2], energy_ref, N, n_partial, n_full, up_rem, dn_rem, full_p_c, full_n_c, sc_p_c, sc_n_c, 2 * hrc2, track)
    f1 = _lrfep_record_path_endpoint!(scr, V_f1, ln_f1, times[1], energy_ref, N, n_partial, n_full, up_rem, dn_rem, full_p_f, full_n_f, sc_p_f, sc_n_f, 2 * hrf1, track)
    f2 = _lrfep_record_path_endpoint!(scr, V_f2, ln_f2, times[2], energy_ref, N, n_partial, n_full, up_rem, dn_rem, full_p_f, full_n_f, sc_p_f, sc_n_f, 2 * hrf2, track)
    return _lrfep_fd_path_result(track, (c1, c2, f1, f2))
end

function _lrfep_single_grid_path!(
    scr, centered::_LRFEPCompactCentered, P_grid::Int, N::Int, n_cols::Int, n_partial::Int, n_full::Int,
    up_rem::Int, dn_rem::Int, times, hr, H_mats, S_mats, full_coeffs, energy_ref::Float64,
    rng::Xoshiro, track::Val=Val(false),
)
    factor = centered.factor
    pivots = factor.pivots
    R_eff = factor.R_eff
    nrm2s = centered.pivot_nrm2
    inv_nrm2s = centered.pivot_inv_nrm2
    has_shift = centered.has_scalar_shift
    s_pos = centered.s_pos
    s_neg = centered.s_neg
    ws = scr.ws
    replay = scr.replay
    spread = 0.0
    if replay !== nothing
        copy!(replay.rng, rng)
        spread = replay.spread
    end

    V1, V2 = scr.Vc[1], scr.Vc[2]
    _lrfep_reset_adaptive_propagator!(V1)
    _lrfep_reset_adaptive_propagator!(V2)
    ln1 = 0.0; ln2 = 0.0
    full_p = 0.0; full_n = 0.0
    sc_p = 0.0; sc_n = 0.0
    H1, H2 = H_mats[1], H_mats[2]
    S1, S2 = S_mats[1], S_mats[2]
    hr1, hr2 = hr[1], hr[2]

    for _ in 1:P_grid
        N == 0 && break
        randn!(rng, scr.xi_p1)
        randn!(rng, scr.xi_n1)
        _lrfep_field!(scr.Yp1, factor.B_pos, scr.xi_p1)
        _lrfep_field!(scr.Yn1, factor.B_neg, scr.xi_n1)
        if replay !== nothing
            spread = _lrfep_accumulate_real_spread(spread, nrm2s, scr.Yn1, hr2)
            if spread > _LRFEP_UDV_THRESHOLD
                copy!(rng, replay.rng)
                result = _lrfep_single_grid_path!(replay.scratch, centered, P_grid, N, n_cols,
                    n_partial, n_full, up_rem, dn_rem, times, hr, replay.coarse,
                    (nothing, nothing), full_coeffs, energy_ref, rng, track)
                return _lrfep_note_replay(track, result)
            end
        end
        if has_shift
            sc_p += dot(s_pos, scr.xi_p1)
            sc_n += dot(s_neg, scr.xi_n1)
        end
        if full_coeffs !== nothing
            full_p += dot(full_coeffs, scr.Yp1)
            full_n += dot(full_coeffs, scr.Yn1)
        end
        n_partial == 0 && continue
        ln1 += _lrfep_adaptive_slice!(V1, H1, pivots, nrm2s, inv_nrm2s, R_eff, scr.Yp1, scr.Yn1, hr1, S1, ws)
        ln2 += _lrfep_adaptive_slice!(V2, H2, pivots, nrm2s, inv_nrm2s, R_eff, scr.Yp1, scr.Yn1, hr2, S2, ws)
    end

    g1 = _lrfep_record_path_endpoint!(scr, V1, ln1, times[1], energy_ref, N, n_partial, n_full, up_rem, dn_rem, full_p, full_n, sc_p, sc_n, 2 * hr1, track)
    g2 = _lrfep_record_path_endpoint!(scr, V2, ln2, times[2], energy_ref, N, n_partial, n_full, up_rem, dn_rem, full_p, full_n, sc_p, sc_n, 2 * hr2, track)
    return _lrfep_fd_path_result(track, (g1, g2))
end
