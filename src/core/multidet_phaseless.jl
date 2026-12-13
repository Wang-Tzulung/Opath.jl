# Multi-determinant CASCI trial construction and phaseless imaginary-time AFQMC
# preserving the signed-mode LRFEP auxiliary-field backbone.

include("multidet_trial.jl")
include("multidet_wick.jl")
include("multidet_thc.jl")

function _md_extract_trial_bundle(
    ham_or_factor, n_up::Int, n_dn::Int,
    trial, hf, n_dets::Union{Nothing,Int},
    active_orbitals, core_orbitals, n_active_occ, n_active_vir, orbital_rotation,
)
    if trial === nothing
        nd = n_dets === nothing ? 32 : Int(n_dets)
        return lrfep_multidet_trial(
            ham_or_factor, n_up, n_dn;
            hf=hf, orbital_rotation=orbital_rotation, active_orbitals=active_orbitals, core_orbitals=core_orbitals,
            n_active_occ=n_active_occ, n_active_vir=n_active_vir, n_dets=nd
        )
    elseif trial isa Tuple && length(trial) == 3
        coeffs_raw, up_raw, dn_raw = trial
        hf_use = hf === nothing ? lrfep_saddle_hf(ham_or_factor, n_up, n_dn) : hf
        coeffs = Float64.(coeffs_raw)
        up_occ = [collect(Int, x) for x in up_raw]
        dn_occ = [collect(Int, x) for x in dn_raw]
        if n_dets !== nothing && length(coeffs) > n_dets
            perm = sortperm(coeffs; by=abs, rev=true)[1:n_dets]
            coeffs = coeffs[perm]
            up_occ = up_occ[perm]
            dn_occ = dn_occ[perm]
        end
        coeffs ./= norm(coeffs)
        C_mo_up = Matrix{Float64}(hf_use.C_up)
        return (; coeffs, up_occ_lists=up_occ, dn_occ_lists=dn_occ, C_mo_up, E_casci=NaN,
            active_idx=Int[], core_idx=Int[], hf=hf_use)
    else
        coeffs = Float64.(trial.coeffs)
        up_occ = [collect(Int, x) for x in trial.up_occ_lists]
        dn_occ = [collect(Int, x) for x in trial.dn_occ_lists]
        if n_dets !== nothing && length(coeffs) > n_dets
            perm = sortperm(coeffs; by=abs, rev=true)[1:n_dets]
            coeffs = coeffs[perm]
            up_occ = up_occ[perm]
            dn_occ = dn_occ[perm]
        end
        coeffs ./= norm(coeffs)
        hf_use = hasproperty(trial, :hf) && trial.hf !== nothing ? trial.hf : hf
        if hasproperty(trial, :C_mo_up)
            C_mo_up = Matrix{Float64}(trial.C_mo_up)
        else
            hf_use === nothing && (hf_use = lrfep_saddle_hf(ham_or_factor, n_up, n_dn))
            C_mo_up = Matrix{Float64}(hf_use.C_up)
        end
        C_mo_dn = hasproperty(trial, :C_mo_dn) ? Matrix{Float64}(trial.C_mo_dn) : C_mo_up
        E_casci = hasproperty(trial, :E_casci) ? Float64(trial.E_casci) : NaN
        active_idx = hasproperty(trial, :active_idx) ? collect(Int, trial.active_idx) : Int[]
        core_idx = hasproperty(trial, :core_idx) ? collect(Int, trial.core_idx) : Int[]
        return (; coeffs, up_occ_lists=up_occ, dn_occ_lists=dn_occ, C_mo_up, C_mo_dn, E_casci,
            active_idx, core_idx, hf=hf_use)
    end
end


"""
    lrfep_multidet_phaseless_afqmc(ham_or_factor, n_up::Int, n_dn::Int;
                                   trial=nothing, hf=nothing, n_dets=nothing, orbital_rotation=nothing,
                                   active_orbitals=nothing, core_orbitals=nothing,
                                   n_active_occ=nothing, n_active_vir=nothing,
                                   dt=0.01, n_walkers=128, n_equil=150, n_blocks=20,
                                   steps_per_block=40, measure_every=5, ortho_every=5,
                                   reconf_every=10, force_bias_cap=1.0, seed=42,
                                   threaded=true, backend=:auto) -> NamedTuple

Zero-temperature multi-determinant phaseless imaginary-time AFQMC preserving the
signed-mode LRFEP auxiliary-field backbone. Computes exact multi-determinant overlaps,
dynamic force bias `<Psi_T | L_g | Phi> / <Psi_T | Phi>`, and mixed local energies
via shared-orbital generalized Wick contractions with cosine phase projection,
periodic thin-QR reorthogonalization, and stochastic comb population control.
When constructing the trial internally, `orbital_rotation` selects the MO basis
for CASCI before the active and core orbitals are selected.
The `:thc` backend uses the signed grid factors of an `OrbitalLRFEPFactor`.
The default selects it for factors with at least 48 orbitals, positive grid rank,
and at least one signed channel. `ISDFHamiltonian` uses the `:dense` backend.
`energy_se` is the naive standard error. `reblocked_se` and `tau_int` account
for serial correlation. `on_block` receives running estimates and can return
`:stop` or `false` to finish early. Set `store_block_energies=false` to omit
the block history from telemetry.
"""
function lrfep_multidet_phaseless_afqmc(
    ham_or_factor::Union{OrbitalLRFEPFactor,ISDFHamiltonian}, n_up::Int, n_dn::Int;
    trial=nothing,
    hf=nothing,
    orbital_rotation::Union{Nothing,AbstractMatrix{<:Real}}=nothing,
    n_dets::Union{Nothing,Int}=nothing,
    active_orbitals=nothing,
    core_orbitals=nothing,
    n_active_occ=nothing,
    n_active_vir=nothing,
    dt::Real=0.01,
    n_walkers::Int=128,
    n_equil::Int=150,
    n_blocks::Int=20,
    steps_per_block::Int=40,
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
    trial !== nothing && orbital_rotation !== nothing &&
        throw(ArgumentError("orbital_rotation requires internally constructing the trial"))
    use_thc = _md_resolve_backend(ham_or_factor, backend) === :thc
    model = use_thc ? _md_thc_model(ham_or_factor) : nothing
    H0, E_nn, modes, signs = use_thc ? (model.H0, model.E_nn, nothing, model.signs) :
        _fs_extract_modes(ham_or_factor)
    M = size(H0, 1)
    _validate_isdf_spin(M, n_up, n_dn)
    k = length(signs)

    tb = _md_extract_trial_bundle(
        ham_or_factor, n_up, n_dn, trial, hf, n_dets,
        active_orbitals, core_orbitals, n_active_occ, n_active_vir, orbital_rotation
    )
    coeffs = tb.coeffs
    up_occ_lists = tb.up_occ_lists
    dn_occ_lists = tb.dn_occ_lists
    C_mo_up = tb.C_mo_up
    C_mo_dn = hasproperty(tb, :C_mo_dn) ? tb.C_mo_dn : C_mo_up
    n_det_used = length(coeffs)
    n_det_used >= 1 || throw(ArgumentError("trial must contain at least one determinant"))
    length(up_occ_lists) == n_det_used && length(dn_occ_lists) == n_det_used ||
        throw(DimensionMismatch("coeffs, up_occ_lists, dn_occ_lists must have equal length"))
    all(x -> length(x) == n_up && all(i -> 1 <= i <= M, x), up_occ_lists) ||
        throw(ArgumentError("invalid up_occ_lists"))
    all(x -> length(x) == n_dn && all(i -> 1 <= i <= M, x), dn_occ_lists) ||
        throw(ArgumentError("invalid dn_occ_lists"))
    same_walker = (n_up == n_dn) && (C_mo_up == C_mo_dn) && (up_occ_lists[1] == dn_occ_lists[1])

    td = use_thc ? _md_build_thc_trial(model, coeffs, up_occ_lists, dn_occ_lists,
        C_mo_up, C_mo_dn; same_walker) : nothing
    trial_density, trial_energy = if use_thc
        # During initialization the CI ket spans both occupation lists.
        td_init = same_walker && up_occ_lists != dn_occ_lists ?
            _md_build_thc_trial(model, coeffs, up_occ_lists, dn_occ_lists, C_mo_up, C_mo_dn) : td
        _md_thc_trial_grid_and_energy(model, td_init, coeffs, up_occ_lists, dn_occ_lists,
            C_mo_up, C_mo_dn)
    else
        _md_trial_rdm_and_energy(
            coeffs, up_occ_lists, dn_occ_lists, C_mo_up, C_mo_dn, H0, E_nn, modes, signs
        )
    end

    if k == 0
        stats = _phaseless_constant_blocks(trial_energy, n_blocks, on_block, t0)
        result = (; propagator=:noninteracting, energy=trial_energy, stats..., avg_cos=1.0, n_clipped=0, n_killed=0,
            trial_energy, E_casci=tb.E_casci, n_dets=n_det_used, dt=dtf, n_walkers,
            elapsed_sec=(time_ns() - t0) * 1.0e-9)
        block_energies = field_map !== nothing || (propagator_telemetry && store_block_energies) ?
            fill(trial_energy, stats.n_blocks) : nothing
        field_map === nothing || (result = (; result..., blocks=block_energies))
        return propagator_telemetry ? (; result..., telemetry=(; fallbacks=0, propagation_sec=0.0,
            block_energies=store_block_energies ? block_energies : nothing)) : result
    end

    H1_mf, e0_mf, v_bar = if use_thc
        _md_thc_mean_field(model, trial_density)
    else
        _, H1, e0, v = _fs_mean_field_decomp(H0, E_nn, modes, signs, trial_density)
        H1, e0, v
    end
    eig_mf = eigen(Symmetric(H1_mf))
    P_half = eig_mf.vectors * Diagonal(exp.(-0.5 * dtf .* eig_mf.values)) * transpose(eig_mf.vectors)
    P_half = _isdf_symmetric_average.(P_half, transpose(P_half))

    alpha_vec = ComplexF64[s > 0 ? im * sqrt(dtf) : complex(sqrt(dtf)) for s in signs]
    P_half_c = use_thc ? complex.(P_half) : nothing
    channel_map = if use_thc
        model.B
    else
        L_flat = Matrix{Float64}(undef, M * M, k)
        for g in 1:k
            copyto!(view(L_flat, :, g), vec(modes[g]))
        end
        L_flat
    end
    ref1 = use_thc ? nothing :
        _md_build_wick_ref(1, coeffs, up_occ_lists, dn_occ_lists, C_mo_up, C_mo_dn, H0, modes)

    D1_up = Matrix{ComplexF64}(C_mo_up[:, up_occ_lists[1]])
    D1_dn = same_walker ? D1_up : Matrix{ComplexF64}(C_mo_dn[:, dn_occ_lists[1]])

    Phi_up = [copy(D1_up) for _ in 1:n_walkers]
    Phi_dn = same_walker ? Phi_up : [copy(D1_dn) for _ in 1:n_walkers]
    weights = ones(Float64, n_walkers)
    cos_vals = ones(Float64, n_walkers)
    e_locals = fill(trial_energy, n_walkers)
    shared = isnothing(field_map) ? nothing : zeros(size(field_map, 2), n_walkers)
    rngs = [Xoshiro(seed + w) for w in 1:n_walkers]

    nt = threaded ? max(1, nthreads()) : 1
    scratches = if use_thc
        R = size(model.P, 2)
        [(; z=zeros(k), field=zeros(ComplexF64, R), fallbacks=Ref(0),
            up=_md_thc_propagator_scratch(D1_up, R),
            dn=same_walker ? nothing : _md_thc_propagator_scratch(D1_dn, R)) for _ in 1:n_walkers]
    else
        [_md_build_scratch(ref1, M, k, n_up, n_dn; same_walker) for _ in 1:n_walkers]
    end
    active = Vector{Int}(undef, n_walkers)
    old_overlaps = Vector{ComplexF64}(undef, n_walkers)
    log_corrections = similar(old_overlaps)
    mean_field_logs = similar(old_overlaps)
    # Consecutive columns hold the real and imaginary parts of each walker.
    G_batch = Matrix{Float64}(undef, size(channel_map, 1), 2 * n_walkers)
    Vmix_batch = Matrix{Float64}(undef, k, 2 * n_walkers)
    AX_batch = similar(Vmix_batch)
    V_batch = similar(G_batch)
    thc_ws = use_thc ? (; assembled_batch=V_batch, P=model.Pc, same_spin=same_walker,
        gram_norm=_fs_thc_gram_norm(model.P)) : nothing
    propagation_ns = propagator_telemetry ? zeros(UInt64, n_walkers) : nothing

    channels = (findall(>(0), signs), findall(<(0), signs))
    biases = [Vector{ComplexF64}(undef, k) for _ in 1:n_walkers]
    fb_cap = Float64(force_bias_cap)
    fb_cap >= 0 || throw(ArgumentError("force_bias_cap must be nonnegative"))
    re_cap = 2.0 * sqrt(dtf)
    eloc_cap = max(2.0 / sqrt(dtf), 5.0)
    E_shift = trial_energy
    killed = Atomic{Int}(0)
    clipped = Atomic{Int}(0)

    function kill_walker!(w::Int)
        weights[w] = 0.0
        cos_vals[w] = 0.0
        atomic_add!(killed, 1)
        return nothing
    end

    function pack_green!(col::Int)
        w = active[col]
        scr = scratches[w]
        O_old, green, ok = if use_thc
            overlap, grid, _, valid = _md_thc_eval(
                model, td, Phi_up[w], Phi_dn[w]; measure=false
            )
            overlap, grid, valid
        else
            overlap, _, valid = _md_eval_green_and_overlap!(
                ref1, scr, C_mo_up, C_mo_dn, Phi_up[w], Phi_dn[w]
            )
            if !valid
                overlap, _, valid = _md_fallback_eval(
                    coeffs, up_occ_lists, dn_occ_lists, C_mo_up, C_mo_dn, H0, E_nn, modes, signs,
                    Phi_up[w], Phi_dn[w], false; green_out=scr.G_tot_vec, same_walker
                )
            end
            overlap, scr.G_tot_vec, valid
        end
        (!ok || abs(O_old) <= 1.0e-300 || !isfinite(O_old)) && return kill_walker!(w)
        old_overlaps[w] = O_old
        @inbounds for idx in eachindex(green)
            value = green[idx]
            G_batch[idx, 2 * col - 1] = real(value)
            G_batch[idx, 2 * col] = imag(value)
        end
        return nothing
    end

    function pack_fields!(col::Int)
        w = active[col]
        z = scratches[w].z
        if isnothing(shared)
            randn!(rngs[w], z)
        else
            mul!(z, field_map, view(shared, :, w))
        end
        bias = _fs_clip_force_bias!(biases[w], channels, fb_cap, alpha_vec, Vmix_batch, 2 * col - 1, 2 * col, v_bar)
        shift_norm = zero(ComplexF64)
        c_mf = zero(ComplexF64)
        @inbounds for g in 1:k
            ag = alpha_vec[g]
            xb = bias[g]
            zg = z[g]
            axg = ag * (zg - xb)
            AX_batch[g, 2 * col - 1] = real(axg)
            AX_batch[g, 2 * col] = imag(axg)
            c_mf -= axg * v_bar[g]
            shift_norm += zg * xb - 0.5 * xb * xb
        end
        log_corrections[w] = shift_norm
        mean_field_logs[w] = c_mf
        return nothing
    end

    function advance_walker!(col::Int, measure::Bool, shift_energy::Float64)
        w = active[col]
        scr = scratches[w]
        start_ns = propagator_telemetry ? time_ns() : zero(UInt64)
        O_new, el_val, ok = if use_thc
            propagated = _fs_ph_propagate!(Val(:thc), thc_ws, scr, P_half_c,
                Phi_up[w], Phi_dn[w], 2 * col - 1, 2 * col, thc_propagator, guard)
            propagator_telemetry && (propagation_ns[w] += time_ns() - start_ns)
            propagated || return kill_walker!(w)
            overlap, _, local_energy, valid = _md_thc_eval(
                model, td, Phi_up[w], Phi_dn[w]; compute_grid=false, measure
            )
            overlap, local_energy, valid
        else
            @inbounds for idx in eachindex(scr.V_mat)
                scr.V_mat[idx] = complex(V_batch[idx, 2 * col - 1], V_batch[idx, 2 * col])
            end
            _fs_apply_propagator!(Phi_up[w], P_half, scr.V_mat, scr.t1_up, scr.t2_up, scr.acc_up)
            if !same_walker
                _fs_apply_propagator!(Phi_dn[w], P_half, scr.V_mat, scr.t1_dn, scr.t2_dn, scr.acc_dn)
            end

            propagator_telemetry && (propagation_ns[w] += time_ns() - start_ns)
            overlap, W_new, valid = _md_eval_green_and_overlap!(
                ref1, scr, C_mo_up, C_mo_dn, Phi_up[w], Phi_dn[w]; compute_green=measure
            )
            local_energy = zero(ComplexF64)
            if !valid
                overlap, local_energy, valid = _md_fallback_eval(
                    coeffs, up_occ_lists, dn_occ_lists, C_mo_up, C_mo_dn, H0, E_nn, modes, signs,
                    Phi_up[w], Phi_dn[w], measure; same_walker
                )
            elseif measure && abs(overlap) > 1.0e-300 && isfinite(overlap)
                local_energy = _md_eval_local_energy(ref1, scr, E_nn, H0, signs, W_new)
            end
            overlap, local_energy, valid
        end
        (!ok || abs(O_new) <= 1.0e-300 || !isfinite(O_new)) && return kill_walker!(w)

        ratio = O_new / old_overlaps[w]
        log_imp = log(ratio) - dtf * (e0_mf - shift_energy) + mean_field_logs[w] + log_corrections[w]
        isfinite(log_imp) || return kill_walker!(w)
        cf = max(0.0, cos(imag(log_imp)))
        re_log = clamp(real(log_imp), -re_cap, re_cap)
        weights[w] *= exp(re_log) * cf
        cos_vals[w] = cf

        if measure
            er = real(el_val)
            if !isfinite(er) || abs(er - trial_energy) > eloc_cap
                er = isfinite(er) ? clamp(er, trial_energy - eloc_cap, trial_energy + eloc_cap) : trial_energy
                atomic_add!(clipped, 1)
            end
            e_locals[w] = er
        end
        return nothing
    end

    function step_walkers!(measure::Bool)
        if shared !== nothing
            for w in 1:n_walkers
                randn!(rngs[w], view(shared, :, w))
            end
        end
        n_active = 0
        for w in 1:n_walkers
            weights[w] <= 0.0 && continue
            n_active += 1
            active[n_active] = w
        end
        n_active == 0 && return nothing
        if nt > 1
            @threads for col in 1:n_active
                pack_green!(col)
            end
        else
            for col in 1:n_active
                pack_green!(col)
            end
        end

        # A failed overlap leaves an uninitialized column pair. Pack survivors before GEMM.
        n_surviving = 0
        pair_length = 2 * size(G_batch, 1)
        for col in 1:n_active
            w = active[col]
            weights[w] <= 0.0 && continue
            n_surviving += 1
            if n_surviving != col
                active[n_surviving] = w
                copyto!(G_batch, (n_surviving - 1) * pair_length + 1,
                        G_batch, (col - 1) * pair_length + 1, pair_length)
            end
        end
        n_surviving == 0 && return nothing
        columns = 1:(2 * n_surviving)
        mul!(view(Vmix_batch, :, columns), transpose(channel_map), view(G_batch, :, columns))

        if nt > 1
            @threads for col in 1:n_surviving
                pack_fields!(col)
            end
        else
            for col in 1:n_surviving
                pack_fields!(col)
            end
        end
        mul!(view(V_batch, :, columns), channel_map, view(AX_batch, :, columns))

        shift_energy = E_shift
        if nt > 1
            @threads for col in 1:n_surviving
                advance_walker!(col, measure, shift_energy)
            end
        else
            for col in 1:n_surviving
                advance_walker!(col, measure, shift_energy)
            end
        end
        return nothing
    end

    function ortho_walker!(w::Int)
        weights[w] <= 0.0 && return
        if n_up > 0
            Phi_up[w] = Matrix(qr!(Phi_up[w]).Q)
        end
        if !same_walker && n_dn > 0
            Phi_dn[w] = Matrix(qr!(Phi_dn[w]).Q)
        end
        return nothing
    end

    function ortho_walkers!()
        if nt > 1
            @threads for w in 1:n_walkers
                ortho_walker!(w)
            end
        else
            for w in 1:n_walkers
                ortho_walker!(w)
            end
        end
    end

    comb_rng = Xoshiro(seed + max(10_000, n_walkers + 1))
    Phi_up_copy = [similar(Phi_up[1]) for _ in 1:n_walkers]
    Phi_dn_copy = same_walker ? Phi_up_copy : [similar(Phi_dn[1]) for _ in 1:n_walkers]

    function reconf_walkers!()
        paired_offset = shared === nothing ? 0.0 : rand(comb_rng) / n_walkers
        tot = sum(weights)
        if tot <= 0.0 || !isfinite(tot)
            for w in 1:n_walkers
                copyto!(Phi_up[w], D1_up)
                same_walker || copyto!(Phi_dn[w], D1_dn)
                weights[w] = 1.0
            end
            return
        end
        for w in 1:n_walkers
            copyto!(Phi_up_copy[w], Phi_up[w])
            same_walker || copyto!(Phi_dn_copy[w], Phi_dn[w])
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
            same_walker || copyto!(Phi_dn[w], Phi_dn_copy[j])
            weights[w] = 1.0
        end
    end

    for step in 1:n_equil
        meas = (step % ortho_every == 0) && step >= div(n_equil, 2)
        step_walkers!(meas)
        step % ortho_every == 0 && ortho_walkers!()
        if meas
            wt = sum(weights)
            if wt > 0.0
                e_est = dot(weights, e_locals) / wt
                if isfinite(e_est) && abs(e_est - trial_energy) < eloc_cap
                    E_shift = 0.9 * E_shift + 0.1 * e_est
                end
            end
        end
        step % reconf_every == 0 && reconf_walkers!()
    end

    reblocker = OnlineReblocker()
    block_energies = field_map !== nothing || (propagator_telemetry && store_block_energies) ?
        Float64[] : nothing
    cos_sum = 0.0
    cos_cnt = 0
    for _ in 1:n_blocks
        num = 0.0
        den = 0.0
        for s in 1:steps_per_block
            meas = (s % measure_every == 0)
            step_walkers!(meas)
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
        block_energy = den > 0.0 ? num / den : trial_energy
        _record_phaseless_block!(reblocker, block_energies, on_block, block_energy, t0) && break
    end

    stats = _reblock_summary(reblocker)
    avg_cos = cos_cnt > 0 ? cos_sum / cos_cnt : 1.0
    result = (; propagator=use_thc ? thc_propagator : :dense,
        energy=stats.mean, energy_se=stats.naive_se, stats.reblocked_se, stats.tau_int,
        avg_cos, n_clipped=clipped[], n_killed=killed[], trial_energy, E_casci=tb.E_casci,
        n_dets=n_det_used, dt=dtf, n_walkers, n_blocks=length(reblocker),
        elapsed_sec=(time_ns() - t0) * 1.0e-9)
    field_map === nothing || (result = (; result..., blocks=block_energies))
    if propagator_telemetry
        fallbacks = use_thc ? sum(scr -> scr.fallbacks[], scratches) : 0
        return (; result..., telemetry=(; fallbacks, propagation_sec=sum(propagation_ns) * 1e-9,
            block_energies=store_block_energies ? block_energies : nothing))
    end
    return result
end

"""Run phaseless AFQMC with a multi-determinant trial."""
const lrfep_multidet_phaseless = lrfep_multidet_phaseless_afqmc
