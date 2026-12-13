# Single-determinant phaseless projection, including shared random streams.

"""
    lrfep_phaseless_afqmc(ham_or_factor, n_up::Int, n_dn::Int;
                          trial_hf=nothing, unrestricted=false, mix_angle=0.0,
                          dt=0.01, n_walkers=128, n_equil=200, n_blocks=20,
                          steps_per_block=50, measure_every=5, ortho_every=5,
                          reconf_every=10, force_bias_cap=1.0, seed=42, threaded=true,
                          backend=:auto, store_block_energies=true, on_block=nothing)

Zero-temperature phaseless imaginary-time auxiliary-field path-integral approximation
preserving the signed-mode LRFEP Hamiltonian backbone around a mean-field trial state
(`RHF` or symmetry-broken `UHF`). Uses optimal dynamic force bias, cosine phase projection,
periodic thin-QR reorthogonalization, and stochastic comb population control.

Use `backend=:thc` to contract an `OrbitalLRFEPFactor` on its pivot grid or
`backend=:dense` to use expanded orbital modes. `:auto` selects THC for
nonempty factors with at least 48 orbitals and dense otherwise.
The default THC propagator, `:pure_t4_guarded`, takes one fourth-order Taylor
step when `gram_norm * maximum(abs, d) <= pure_t4_bound` (default 4.0).
Here `d` is the assembled field and `gram_norm` bounds the squared spectral
norm of the native pivot matrix, so the product bounds the spectral norm
of `P * Diagonal(d) * P'`. Larger bounds use the existing adaptive Taylor
kernel. Set `thc_propagator=:adaptive` to use that kernel at every step. `:pure_t4` always
uses one fourth-order step on valid fields. Set `propagator_telemetry=true`
to append fallback and population-restart counts, cumulative walker
propagation seconds and block energies to the result under `telemetry`.
Set `store_block_energies=false` to omit the energy history. `energy_se` is
the naive standard error, with `reblocked_se` and `tau_int` estimated by
`reblock_analysis`. `on_block` receives the running estimates after each block
and can return `:stop` or `false` to finish early.
"""
function lrfep_phaseless_afqmc(
    ham_or_factor::Union{OrbitalLRFEPFactor,ISDFHamiltonian}, n_up::Int, n_dn::Int;
    kwargs...,
)
    return _fs_phaseless(ham_or_factor, n_up, n_dn, nothing; kwargs...)
end

function _fs_phaseless(ham_or_factor, n_up, n_dn, pair_width;
    trial_hf=nothing,
    unrestricted::Bool=false,
    mix_angle::Real=0.0,
    dt::Real=0.01,
    n_walkers::Int=128,
    n_equil::Int=200,
    n_blocks::Int=20,
    steps_per_block::Int=50,
    measure_every::Int=5,
    ortho_every::Int=5,
    reconf_every::Int=10,
    force_bias_cap::Real=1.0,
    seed::Int=42,
    threaded::Bool=true,
    backend::Symbol=:auto,
    thc_propagator::Symbol=:pure_t4_guarded,
    pure_t4_bound::Real=4.0,
    thc_t4_guard::Real=pure_t4_bound,
    field_map=nothing,
    propagator_telemetry::Bool=false,
    store_block_energies::Bool=true,
    on_block=nothing,
)
    thc_propagator in (:adaptive, :pure_t4_guarded, :pure_t4, :legacy_t6) ||
        throw(ArgumentError("unknown thc_propagator: $thc_propagator"))
    guard = Float64(thc_t4_guard)
    isfinite(guard) && guard >= 0 || throw(ArgumentError("thc_t4_guard must be finite and nonnegative"))
    t0 = time_ns()
    dtf = _lrfep_positive(dt, "dt")
    n_walkers >= 4 || throw(ArgumentError("n_walkers must be >= 4"))
    n_blocks >= 2 || throw(ArgumentError("n_blocks must be >= 2"))
    steps_per_block >= 1 || throw(ArgumentError("steps_per_block must be >= 1"))
    use_backend = _fs_phaseless_backend(ham_or_factor, backend)
    _validate_isdf_spin(ham_or_factor.M, n_up, n_dn)
    options = (; t0, dtf, n_walkers, n_equil, n_blocks, steps_per_block, measure_every,
        ortho_every, reconf_every, force_bias_cap, seed, threaded, pair_width, field_map, thc_propagator, guard,
        propagator_telemetry, store_block_energies, on_block)

    if use_backend === :thc
        return _fs_phaseless_afqmc_thc(ham_or_factor, n_up, n_dn, trial_hf, unrestricted, mix_angle, options)
    end

    H0, E_nn, modes, signs = _fs_extract_modes(ham_or_factor)
    hf = trial_hf === nothing ?
        lrfep_saddle_hf(ham_or_factor, n_up, n_dn; unrestricted, mix_angle) : trial_hf
    isempty(modes) && return _fs_phaseless_noninteracting(hf.energy, hf.energy, options)
    return _fs_run_phaseless(Val(:dense), (modes, signs), H0, E_nn, hf, n_up, n_dn, unrestricted, options)
end

function _fs_phaseless_noninteracting(energy, trial_energy, options)
    (; t0, dtf, n_walkers, n_blocks) = options
    stats = _phaseless_constant_blocks(energy, n_blocks, options.on_block, t0)
    result = (; propagator=:noninteracting, energy, stats..., avg_cos=1.0, n_clipped=0, n_killed=0,
        trial_energy, dt=dtf, n_walkers, elapsed_sec=(time_ns() - t0) * 1.0e-9)
    paired = options.pair_width !== nothing
    block_energies = paired || (options.propagator_telemetry && options.store_block_energies) ?
        fill(energy, stats.n_blocks) : nothing
    if options.propagator_telemetry
        result = (; result..., telemetry=(; fallbacks=0, extinctions=0, propagation_sec=0.0,
            block_energies=options.store_block_energies ? block_energies : nothing))
    end
    return paired ? (; result..., blocks=block_energies) : result
end

function _fs_phaseless_afqmc_thc(factor::OrbitalLRFEPFactor, n_up, n_dn, trial_hf, unrestricted, mix_angle, options)
    H0 = _sp_bare_one_body(factor)
    if factor.R_eff == 0 || size(factor.B_pos, 2) + size(factor.B_neg, 2) == 0
        levels = eigvals(Symmetric(H0))
        energy = factor.E_nn + sum(view(levels, 1:n_up)) + sum(view(levels, 1:n_dn))
        trial_energy = trial_hf === nothing ? energy : trial_hf.energy
        return _fs_phaseless_noninteracting(energy, trial_energy, options)
    end
    hf = trial_hf === nothing ? lrfep_saddle_hf(factor, n_up, n_dn; unrestricted, mix_angle) : trial_hf
    return _fs_run_phaseless(Val(:thc), factor, H0, factor.E_nn, hf, n_up, n_dn, unrestricted, options)
end

function _fs_run_phaseless(backend::Val, interactions, H0, E_nn, hf, n_up, n_dn, unrestricted, options)
    (; t0, dtf, n_walkers, n_equil, n_blocks, steps_per_block, measure_every,
        ortho_every, reconf_every, force_bias_cap, seed, threaded) = options
    C_T_up = Matrix{Float64}(hf.C_up[:, 1:n_up])
    C_T_dn = Matrix{Float64}(hf.C_dn[:, 1:n_dn])
    # An explicit unrestricted run uses separate spin channels even for equal trials.
    same_spin = !unrestricted && (n_up == n_dn) && (C_T_up == C_T_dn)

    # Each chunk owns its temporary buffers. Walker state and RNGs belong to slots.
    n_chunks = threaded ? min(nthreads(), n_walkers) : 1
    workspace = _fs_ph_workspace(backend, interactions, H0, E_nn, C_T_up, C_T_dn,
        same_spin, n_walkers, n_chunks)
    propagation_ns = zeros(UInt64, n_chunks)
    extinctions = Ref(0)
    (; H1_mf, e0_mf, v_bar, signs, scratches) = workspace
    k = length(signs)

    eig_mf = eigen(Symmetric(H1_mf))
    P_half = eig_mf.vectors * Diagonal(exp.(-0.5 * dtf .* eig_mf.values)) * transpose(eig_mf.vectors)
    P_half = _isdf_symmetric_average.(P_half, transpose(P_half))

    alpha_vec = ComplexF64[s > 0 ? im * sqrt(dtf) : complex(sqrt(dtf)) for s in signs]
    h0_half_up = ComplexF64.(transpose(C_T_up) * H0)
    h0_half_dn = same_spin ? nothing : ComplexF64.(transpose(C_T_dn) * H0)

    # Initial walker state at trial determinant
    Phi_up = [Matrix{ComplexF64}(C_T_up) for _ in 1:n_walkers]
    Phi_dn = same_spin ? nothing : [Matrix{ComplexF64}(C_T_dn) for _ in 1:n_walkers]
    weights = ones(Float64, n_walkers)
    old_overlaps = Vector{ComplexF64}(undef, n_walkers)
    cos_vals = ones(Float64, n_walkers)
    e_locals = fill(hf.energy, n_walkers)
    rngs = [Xoshiro(seed + w) for w in 1:n_walkers]

    # Replay equal-width draws for every slot at every step, including dead slots.
    shared = isnothing(options.pair_width) ? nothing : zeros(options.pair_width, n_walkers)
    active_walkers = Vector{Int}(undef, n_walkers)
    # Each batch holds all real columns followed by all imaginary columns so both
    # contractions use real GEMM with the same real channel coefficients.
    Vmix_batch = Matrix{Float64}(undef, k, 2 * n_walkers)
    AX_batch = similar(Vmix_batch)
    mean_field_terms = Vector{ComplexF64}(undef, n_walkers)
    shift_norms = similar(mean_field_terms)

    channels = (findall(>(0), signs), findall(<(0), signs))
    biases = [Vector{ComplexF64}(undef, k) for _ in 1:n_chunks]
    fb_cap = Float64(force_bias_cap)
    fb_cap >= 0 || throw(ArgumentError("force_bias_cap must be nonnegative"))
    re_cap = 2.0 * sqrt(dtf)
    eloc_cap = max(2.0 / sqrt(dtf), 5.0)
    E_shift = hf.energy
    killed = Atomic{Int}(0)
    clipped = Atomic{Int}(0)

    function walker_overlap!(w::Int, scr)
        det_u = _fs_ph_theta_and_det!(scr.up.overlap, scr.up.inverse, C_T_up, Phi_up[w], scr.up.theta, n_up)
        same_spin && return det_u * det_u
        det_d = _fs_ph_theta_and_det!(scr.dn.overlap, scr.dn.inverse, C_T_dn, Phi_dn[w], scr.dn.theta, n_dn)
        return det_u * det_d
    end

    function kill_walker!(w::Int)
        weights[w] = 0.0
        cos_vals[w] = 0.0
        atomic_add!(killed, 1)
        return nothing
    end

    function step_walkers!(measure::Bool, energy_shift)
        if shared !== nothing
            for w in 1:n_walkers
                randn!(rngs[w], view(shared, :, w))
            end
        end
        n_active = 0
        for w in 1:n_walkers
            if weights[w] > 0.0
                n_active += 1
                active_walkers[n_active] = w
            end
        end
        n_act = n_active
        n_act == 0 && return
        cols = 1:(2 * n_act)

        # Overlap and projected density for the force-bias GEMM.
        _fs_for_walkers(n_act, n_chunks) do col, chunk
            w = active_walkers[col]
            scr = scratches[chunk]
            O_old = walker_overlap!(w, scr)
            old_overlaps[w] = O_old
            valid = isfinite(O_old) && abs(O_old) > 1.0e-300
            valid || kill_walker!(w)
            _fs_ph_pack_force!(backend, workspace, scr, Phi_up[w], same_spin ? nothing : Phi_dn[w],
                col, n_act + col, valid)
        end

        _fs_ph_force_batch!(backend, workspace, view(Vmix_batch, :, cols), cols)

        # Draw only after the old overlap check, using the walker's original slot.
        _fs_for_walkers(n_act, n_chunks) do col, chunk
            w = active_walkers[col]
            imag_col = n_act + col
            if weights[w] <= 0.0
                fill!(view(AX_batch, :, col), 0.0)
                fill!(view(AX_batch, :, imag_col), 0.0)
                return
            end
            scr = scratches[chunk]
            if shared === nothing
                randn!(rngs[w], scr.z)
            else
                if options.field_map === nothing
                    copyto!(scr.z, view(shared, 1:k, w))
                else
                    mul!(scr.z, options.field_map, view(shared, :, w))
                end
            end
            bias = _fs_clip_force_bias!(biases[chunk], channels, fb_cap, alpha_vec, Vmix_batch, col, imag_col, v_bar)
            shift_norm = zero(ComplexF64)
            c_mf = zero(ComplexF64)
            @inbounds for g in 1:k
                ag = alpha_vec[g]
                xb = bias[g]
                zg = scr.z[g]
                xg = zg - xb
                axg = ag * xg
                AX_batch[g, col] = real(axg)
                AX_batch[g, imag_col] = imag(axg)
                c_mf -= axg * v_bar[g]
                shift_norm += zg * xb - 0.5 * xb * xb
            end
            mean_field_terms[col] = c_mf
            shift_norms[col] = shift_norm
        end

        mul!(view(workspace.assembled_batch, :, cols), workspace.field_matrix, view(AX_batch, :, cols))

        # Apply the assembled fields and update each walker's weight and energy.
        _fs_for_walkers(n_act, n_chunks) do col, chunk
            w = active_walkers[col]
            weights[w] <= 0.0 && return
            scr = scratches[chunk]
            phi_u, phi_d = Phi_up[w], same_spin ? nothing : Phi_dn[w]
            tick = options.propagator_telemetry ? time_ns() : UInt64(0)
            valid = _fs_ph_propagate!(backend, workspace, scr, P_half, phi_u, phi_d, col,
                n_act + col, options.thc_propagator, options.guard)
            options.propagator_telemetry && (propagation_ns[chunk] += time_ns() - tick)
            if !valid
                kill_walker!(w)
                return
            end

            O_new = walker_overlap!(w, scr)
            if abs(O_new) <= 1.0e-300 || !isfinite(O_new)
                kill_walker!(w)
                return
            end

            ratio = O_new / old_overlaps[w]
            log_imp = log(ratio) - dtf * (e0_mf - energy_shift) + mean_field_terms[col] + shift_norms[col]
            if !isfinite(log_imp)
                kill_walker!(w)
                return
            end
            cf = max(0.0, cos(imag(log_imp)))
            re_log = clamp(real(log_imp), -re_cap, re_cap)
            weights[w] *= exp(re_log) * cf
            cos_vals[w] = cf

            if measure
                el = _fs_ph_measure(backend, workspace, scr, E_nn, h0_half_up, h0_half_dn, phi_u, phi_d)
                er = real(el)
                if !isfinite(er) || abs(er - hf.energy) > eloc_cap
                    er = isfinite(er) ? clamp(er, hf.energy - eloc_cap, hf.energy + eloc_cap) : hf.energy
                    atomic_add!(clipped, 1)
                end
                e_locals[w] = er
            end
        end
    end

    function ortho_walkers!()
        _fs_for_walkers(n_walkers, n_chunks) do w, _
            weights[w] <= 0.0 && return
            if n_up > 0
                Phi_up[w] = Matrix(qr!(Phi_up[w]).Q)
            end
            if !same_spin && n_dn > 0
                Phi_dn[w] = Matrix(qr!(Phi_dn[w]).Q)
            end
        end
    end

    # Slot w uses seed + w, including at large walker counts.
    comb_rng = Xoshiro(seed + max(10_000, n_walkers + 1))
    Phi_up_copy = [similar(Phi_up[1]) for _ in 1:n_walkers]
    Phi_dn_copy = same_spin ? nothing : [similar(Phi_dn[1]) for _ in 1:n_walkers]

    function reconf_walkers!()
        paired_offset = shared === nothing ? 0.0 : rand(comb_rng) / n_walkers
        tot = sum(weights)
        if tot <= 0.0 || !isfinite(tot)
            extinctions[] += 1
            for w in 1:n_walkers
                copyto!(Phi_up[w], C_T_up)
                same_spin || copyto!(Phi_dn[w], C_T_dn)
                weights[w] = 1.0
            end
            return
        end
        for w in 1:n_walkers
            copyto!(Phi_up_copy[w], Phi_up[w])
            same_spin || copyto!(Phi_dn_copy[w], Phi_dn[w])
        end
        cdf = cumsum(weights) ./ tot
        u0 = shared === nothing ? rand(comb_rng) / n_walkers : paired_offset
        j = 1
        for w in 1:n_walkers
            target = u0 + (w - 1) / n_walkers
            while j < n_walkers && cdf[j] < target
                j += 1
            end
            copyto!(Phi_up[w], Phi_up_copy[j])
            same_spin || copyto!(Phi_dn[w], Phi_dn_copy[j])
            weights[w] = 1.0
        end
    end

    for step in 1:n_equil
        meas = (step % ortho_every == 0) && step >= div(n_equil, 2)
        step_walkers!(meas, E_shift)
        step % ortho_every == 0 && ortho_walkers!()
        if meas
            wt = sum(weights)
            if wt > 0.0
                e_est = dot(weights, e_locals) / wt
                if isfinite(e_est) && abs(e_est - hf.energy) < eloc_cap
                    E_shift = 0.9 * E_shift + 0.1 * e_est
                end
            end
        end
        step % reconf_every == 0 && reconf_walkers!()
    end

    reblocker = OnlineReblocker()
    block_energies = shared !== nothing || (options.propagator_telemetry && options.store_block_energies) ?
        Float64[] : nothing
    cos_sum = 0.0
    cos_cnt = 0
    for _ in 1:n_blocks
        num = 0.0
        den = 0.0
        for s in 1:steps_per_block
            meas = (s % measure_every == 0)
            step_walkers!(meas, E_shift)
            if meas
                @inbounds for w in 1:n_walkers
                    wt = weights[w]
                    wt > 0.0 || continue
                    num += wt * e_locals[w]
                    den += wt
                    cos_sum += cos_vals[w]
                    cos_cnt += 1
                end
            end
            s % ortho_every == 0 && ortho_walkers!()
            s % reconf_every == 0 && reconf_walkers!()
        end
        block_energy = den > 0.0 ? num / den : hf.energy
        _record_phaseless_block!(reblocker, block_energies, options.on_block, block_energy, t0) && break
    end

    stats = _reblock_summary(reblocker)
    avg_cos = cos_cnt > 0 ? cos_sum / cos_cnt : 1.0
    result = (; propagator=backend isa Val{:thc} ? options.thc_propagator : :dense,
        energy=stats.mean, energy_se=stats.naive_se, stats.reblocked_se, stats.tau_int,
        avg_cos, n_clipped=clipped[], n_killed=killed[], trial_energy=hf.energy, dt=dtf, n_walkers,
        n_blocks=length(reblocker),
        elapsed_sec=(time_ns() - t0) * 1.0e-9)
    if options.propagator_telemetry
        fallbacks = backend isa Val{:thc} ? sum(scr -> scr.fallbacks[], scratches) : 0
        result = (; result..., telemetry=(; fallbacks, extinctions=extinctions[],
            propagation_sec=sum(propagation_ns) * 1e-9,
            block_energies=options.store_block_energies ? block_energies : nothing))
    end
    return shared === nothing ? result : (; result..., blocks=block_energies)
end
