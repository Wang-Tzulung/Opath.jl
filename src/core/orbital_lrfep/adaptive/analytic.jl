# Wick contractions on single or paired Brownian paths.

function _lrfep_adaptive_steps(factor, eig, tau, n_partial, stabilized)
    empty_steps = (nothing, nothing)
    n_partial == 0 && return empty_steps, empty_steps, nothing
    if stabilized
        return map(t -> _lrfep_udv_step(factor, eig, t), tau), empty_steps, nothing
    end
    fallback = isempty(factor.B_neg) ? nothing : map(t -> _lrfep_udv_step(factor, eig, t), tau)
    return map(t -> _lrfep_onebody_step_real(eig, t), tau),
        map(t -> _lrfep_shell_step(factor, t), tau), fallback
end

function _lrfep_analytic_setup(centered, up, dn, beta, P, paired;
    eig=eigen(Symmetric(centered.factor.H1_eff)), spread=beta * _lrfep_udv_energy_span(eig, centered.factor))
    factor = centered.factor
    M, N = factor.M, up + dn
    n_full = Int(up == M) + Int(dn == M)
    n_partial = N - M * n_full
    n_cols = iszero(n_partial) ? 0 : M
    stabilized = n_partial > 0 && spread > _LRFEP_UDV_THRESHOLD
    stabilized && (eig = _lrfep_udv_refine_eigenvalues(factor.H1_eff, eig))
    shell_trace = _lrfep_shell_trace(factor)
    energy_ref = n_partial * first(eig.values) + factor.E_nn +
        n_full * (tr(factor.H1_eff) + shell_trace)
    tau = paired ? (beta / P, beta / (2P)) : (beta / P,)
    H, S, U = _lrfep_adaptive_steps(factor, eig, tau, n_partial, stabilized)
    grids = ntuple(i -> (; H=H[i], shell=S[i], hr=sqrt(tau[i]) / 2), length(tau))
    replay = U === nothing ? nothing :
        ntuple(i -> (; H=U[i], shell=nothing, hr=grids[i].hr), length(tau))
    return (; grids, replay, P, M, N, n_cols, up, dn, n_full, n_partial, spread,
        constant_log=-beta * energy_ref)
end

function _lrfep_make_analytic_scratch(centered, data, setup, grids=setup.grids)
    factor = centered.factor
    n_cols = setup.n_cols
    R = factor.R_eff
    p, n = size(factor.B_pos, 2), size(factor.B_neg, 2)
    replay = if grids === setup.grids && setup.replay !== nothing
        (; rng=Xoshiro(0), scratch=_lrfep_make_analytic_scratch(centered, data, setup, setup.replay))
    else
        nothing
    end
    return (;
        replay,
        Vc=_lrfep_adaptive_propagator(setup.M, n_cols, grids[1].H),
        Vf=length(grids) == 2 ? _lrfep_adaptive_propagator(setup.M, n_cols, grids[2].H) : nothing,
        ws=OrbitalLRFEPWorkspace(setup.M, n_cols, R),
        wick=_lrfep_make_wick_scratch(n_cols, length(data.modes)),
        hess_A=Matrix{ComplexF64}(undef, n_cols, n_cols),
        hess_v=Vector{ComplexF64}(undef, n_cols),
        hess_w=Vector{ComplexF64}(undef, n_cols),
        hess_f=Matrix{ComplexF64}(undef, n_cols + 1, n_cols + 1),
        hess_e=Vector{ComplexF64}(undef, n_cols + 1),
        xi_p1=zeros(p), xi_p2=zeros(p), xi_pc=zeros(p),
        xi_n1=zeros(n), xi_n2=zeros(n), xi_nc=zeros(n),
        Yp1=zeros(R), Yp2=zeros(R), Ypc=zeros(R),
        Yn1=zeros(R), Yn2=zeros(R), Ync=zeros(R),
    )
end

@inline function _lrfep_analytic_noise(centered, setup, xp, xn, yp, yn)
    noise = 0.0 + 0.0im
    if centered.has_scalar_shift
        noise = -setup.N * complex(dot(centered.s_neg, xn), dot(centered.s_pos, xp))
    end
    if setup.n_full > 0
        norms = centered.pivot_nrm2
        noise += setup.n_full * complex(dot(norms, yn), dot(norms, yp))
    end
    return noise
end

@inline function _lrfep_analytic_slice!(V, grid, centered, yp, yn, ws)
    factor = centered.factor
    return _lrfep_adaptive_slice!(V, grid.H, factor.pivots, centered.pivot_nrm2,
        centered.pivot_inv_nrm2, factor.R_eff, yp, yn, grid.hr, grid.shell, ws)
end

function _lrfep_analytic_moments!(scr, data, U::Matrix, setup, step, ::Val{D}=Val(false)) where {D}
    M, up, dn = setup.M, setup.up, setup.dn
    if 1 < up < M || 1 < dn < M
        _lrfep_hessenberg_elem_sym!(scr.hess_e, scr.hess_A, scr.hess_v, scr.hess_w, scr.hess_f, U)
    end
    if D
        return _lrfep_wick_sector!(scr.wick, data, U, up, dn, scr.hess_e, nothing, Val(true))
    end
    return _lrfep_wick_sector!(scr.wick, data, U, up, dn, scr.hess_e)
end

function _lrfep_analytic_moments!(scr, data, U::_LRFEPUDV, setup, step, ::Val{D}=Val(false)) where {D}
    if D
        return _lrfep_wick_sector!(scr.wick, data, U, setup.up, setup.dn, nothing, step.basis, Val(true))
    end
    return _lrfep_wick_sector!(scr.wick, data, U, setup.up, setup.dn, nothing, step.basis)
end

@inline function _lrfep_analytic_endpoint!(scr, data, setup, U, grid, log_n, noise,
    track::Val{D}=Val(false)) where {D}
    moments = _lrfep_analytic_moments!(scr, data, U, setup, grid.H, track)
    z, energy, scale = moments
    scale_var = scale + setup.n_partial * log_n + 2 * grid.hr * real(noise)
    phase = cis(2 * grid.hr * imag(noise))
    weight = real(phase * z)
    numerator = real(phase * energy)
    m = max(abs(weight), abs(numerator))
    sample = if iszero(m) || !isfinite(scale_var)
        (-Inf, 0.0, 0.0)
    else
        (scale_var + log(m), weight / m, numerator / m)
    end
    return D ? (sample, moments[4]) : sample
end

function _lrfep_analytic_path!(scr, centered, data, setup, grids, rng::Xoshiro,
    track::Val{D}=Val(false)) where {D}
    factor = centered.factor
    coarse = grids[1]
    paired = length(grids) == 2
    fine = paired ? grids[2] : nothing
    Vc, Vf = scr.Vc, scr.Vf
    _lrfep_reset_adaptive_propagator!(Vc)
    paired && _lrfep_reset_adaptive_propagator!(Vf)
    log_c, log_f = 0.0, 0.0
    noise_c, noise_f = 0.0 + 0.0im, 0.0 + 0.0im
    norms = centered.pivot_nrm2
    replay = scr.replay
    spread_c = spread_f = setup.spread
    replay === nothing || copy!(replay.rng, rng)
    inv_rt2 = inv(sqrt(2.0))

    for _ in 1:setup.P
        iszero(setup.N) && break
        randn!(rng, scr.xi_p1)
        paired && randn!(rng, scr.xi_p2)
        randn!(rng, scr.xi_n1)
        paired && randn!(rng, scr.xi_n2)
        _lrfep_field!(scr.Yp1, factor.B_pos, scr.xi_p1)
        _lrfep_field!(scr.Yn1, factor.B_neg, scr.xi_n1)
        if paired
            @. scr.xi_pc = (scr.xi_p1 + scr.xi_p2) * inv_rt2
            @. scr.xi_nc = (scr.xi_n1 + scr.xi_n2) * inv_rt2
            _lrfep_field!(scr.Ypc, factor.B_pos, scr.xi_pc)
            _lrfep_field!(scr.Ync, factor.B_neg, scr.xi_nc)
            _lrfep_field!(scr.Yp2, factor.B_pos, scr.xi_p2)
            _lrfep_field!(scr.Yn2, factor.B_neg, scr.xi_n2)
            xp, xn, yp, yn = scr.xi_pc, scr.xi_nc, scr.Ypc, scr.Ync
        else
            xp, xn, yp, yn = scr.xi_p1, scr.xi_n1, scr.Yp1, scr.Yn1
        end

        if replay !== nothing
            spread_c = _lrfep_accumulate_real_spread(spread_c, norms, yn, coarse.hr)
            if paired
                spread_f = _lrfep_accumulate_real_spread(spread_f, norms, scr.Yn1, fine.hr)
                spread_f = _lrfep_accumulate_real_spread(spread_f, norms, scr.Yn2, fine.hr)
            end
            if max(spread_c, spread_f) > _LRFEP_UDV_THRESHOLD
                copy!(rng, replay.rng)
                result = _lrfep_analytic_path!(replay.scratch, centered, data, setup, setup.replay, rng, track)
                return _lrfep_note_replay(track, result)
            end
        end

        noise_c += _lrfep_analytic_noise(centered, setup, xp, xn, yp, yn)
        if paired
            noise_f += _lrfep_analytic_noise(centered, setup, scr.xi_p1, scr.xi_n1, scr.Yp1, scr.Yn1) +
                _lrfep_analytic_noise(centered, setup, scr.xi_p2, scr.xi_n2, scr.Yp2, scr.Yn2)
        end
        iszero(setup.n_partial) && continue
        log_c += _lrfep_analytic_slice!(Vc, coarse, centered, yp, yn, scr.ws)
        if paired
            log_f += _lrfep_analytic_slice!(Vf, fine, centered, scr.Yp1, scr.Yn1, scr.ws)
            log_f += _lrfep_analytic_slice!(Vf, fine, centered, scr.Yp2, scr.Yn2, scr.ws)
        end
    end
    c = _lrfep_analytic_endpoint!(scr, data, setup, Vc, coarse, log_c, noise_c, track)
    f = paired ? _lrfep_analytic_endpoint!(scr, data, setup, Vf, fine, log_f, noise_f, track) : c
    if D
        return (c[1], f[1]), 0, c[2] + (paired ? f[2] : 0)
    end
    return c, f
end

function _lrfep_analytic_chunk!(buffers, seeds, indices, centered, data, setup, rng, scr)
    replays = fallbacks = 0
    for i in indices
        path_rng = seeds === nothing ? rng : Xoshiro(seeds[i])
        (c, f), nr, nf = _lrfep_analytic_path!(scr, centered, data, setup, setup.grids, path_rng, Val(true))
        @inbounds first(buffers)[i] = c
        length(buffers) == 2 && (@inbounds last(buffers)[i] = f)
        replays += nr
        fallbacks += nf
    end
    return replays, fallbacks
end

function _lrfep_analytic_batch!(acc, coarse, fine, centered, data, setup, batch_paths, rng;
    deadline_ns=typemax(UInt64), micro_cap=batch_paths)
    make_scratch = () -> _lrfep_make_analytic_scratch(centered, data, setup)
    targets = fine === nothing ? (coarse,) : (coarse, fine)
    return _lrfep_adaptive_microbatches!(
        make_scratch, acc, targets, batch_paths, rng, deadline_ns, micro_cap) do scr, seeds, indices, buffers
        _lrfep_analytic_chunk!(buffers, seeds, indices, centered, data, setup, rng, scr)
    end
end

function _lrfep_paired_analytic_batch!(acc, centered, data, up, dn, beta, batch_paths, rng;
    deadline_ns=typemax(UInt64), micro_cap=batch_paths,
    eig=eigen(Symmetric(centered.factor.H1_eff)), spread=beta * _lrfep_udv_energy_span(eig, centered.factor))
    time_ns() >= deadline_ns && return acc
    setup = _lrfep_analytic_setup(centered, up, dn, beta, acc.P_c, true; eig, spread)
    acc.constant_log = setup.constant_log
    return _lrfep_analytic_batch!(acc, acc.coarse, acc.fine, centered, data, setup, batch_paths, rng;
        deadline_ns, micro_cap)
end

function _lrfep_single_analytic_batch!(acc, centered, data, up, dn, beta, batch_paths, rng, mode;
    deadline_ns=typemax(UInt64), micro_cap=batch_paths,
    eig=eigen(Symmetric(centered.factor.H1_eff)), spread=beta * _lrfep_udv_energy_span(eig, centered.factor))
    time_ns() >= deadline_ns && return acc
    coarse = mode === :coarse_only
    P = coarse ? acc.P_c : 2 * acc.P_c
    setup = _lrfep_analytic_setup(centered, up, dn, beta, P, false; eig, spread)
    acc.constant_log = setup.constant_log
    return _lrfep_analytic_batch!(acc, coarse ? acc.coarse : acc.fine, nothing,
        centered, data, setup, batch_paths, rng; deadline_ns, micro_cap)
end
