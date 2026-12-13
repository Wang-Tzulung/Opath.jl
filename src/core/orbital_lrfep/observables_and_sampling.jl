# Physical insertions are shared by every path, including paths sampled
# with a shifted auxiliary-field measure.
function _lrfep_wick_data(factor::OrbitalLRFEPFactor)
    h = ComplexF64.(factor.H1_raw)
    if factor.shell_M !== nothing
        h .+= factor.shell_Q * factor.shell_M * transpose(factor.shell_Q)
    end
    modes = Matrix{ComplexF64}[]
    signs = Int[]
    for (B, s) in ((factor.B_pos, 1), (factor.B_neg, -1)), a in axes(B, 2)
        push!(modes, (factor.pivots .* transpose(view(B, :, a))) * transpose(factor.pivots))
        push!(signs, s)
    end
    traces = map(tr, modes)
    full = tr(h)
    for a in eachindex(modes)
        full += (signs[a] / 2) * (traces[a]^2 - _lrfep_trace_product(modes[a], modes[a]))
    end
    return (; h, modes, signs, traces, full, scalar=factor.E_nn)
end

@inline function _lrfep_trace_product(A, B)
    value = zero(eltype(B))
    @inbounds for j in axes(B, 2), i in axes(B, 1)
        value += A[j, i] * B[i, j]
    end
    return value
end

function _lrfep_make_wick_scratch(M, k, ::Type{F}=Float64) where {F}
    mat() = Matrix{Complex{F}}(undef, M, M)
    return (; lu=mat(), rhs=mat(), green=mat(), product=mat(), scaled=mat(),
        diag=Vector{F}(undef, M), up=zeros(Complex{F}, k), dn=zeros(Complex{F}, k))
end

# Factor the node matrix in place and solve all its right-hand sides. Apply
# row swaps and forward elimination to the right-hand sides as they occur.
function _lrfep_wick_solve!(A, B, pivot_floor)
    M = size(A, 1)
    phase = one(eltype(A))
    offset = zero(pivot_floor)
    @inbounds for j in 1:M
        p = j
        best = abs(A[j, j])
        for i in j+1:M
            x = abs(A[i, j])
            if x > best
                p, best = i, x
            end
        end
        best > pivot_floor || return zero(phase), offset
        if p != j
            for k in j:M
                A[j, k], A[p, k] = A[p, k], A[j, k]
            end
            for k in 1:M
                B[j, k], B[p, k] = B[p, k], B[j, k]
            end
            phase = -phase
        end
        pivot = A[j, j]
        phase *= pivot / best
        offset += log(best)
        for i in j+1:M
            A[i, j] /= pivot
        end
        for k in j+1:M, i in j+1:M
            A[i, k] -= A[i, j] * A[j, k]
        end
        for k in 1:M, i in j+1:M
            B[i, k] -= A[i, j] * B[j, k]
        end
    end
    @inbounds for k in 1:M, j in M:-1:1
        for i in j+1:M
            B[j, k] -= A[j, i] * B[i, k]
        end
        B[j, k] /= A[j, j]
    end
    return phase, offset
end

function _lrfep_wick_insert!(moments, G, work, data, weight, same_spin, cross_spin)
    body = _lrfep_trace_product(data.h, G)
    (same_spin || cross_spin) || return weight * body
    @inbounds for a in eachindex(data.modes)
        mode = data.modes[a]
        moment = _lrfep_trace_product(mode, G)
        if same_spin
            mul!(work.product, mode, G)
            body += (data.signs[a] / 2) *
                (moment^2 - _lrfep_trace_product(work.product, work.product))
        end
        if cross_spin
            moments[a] += weight * moment
        end
    end
    return weight * body
end

_lrfep_wick_green!(work, ::Nothing) = work.rhs
_lrfep_wick_green!(work, Q) = mul!(work.green, Q, work.rhs)

function _lrfep_wick_fourier!(moments, work, data, n, cross_spin, Q, FQ)
    M = size(FQ, 1)
    T = eltype(work.diag)
    scaled = work.scaled
    pivot_floor = sqrt(eps(T))
    # Distinct rotations of the quadrature grid avoid poles. Each pole can
    # intersect at most one of these grids.
    for attempt in 0:M
        fill!(moments, 0)
        z = zero(eltype(FQ))
        energy = zero(z)
        offset = T(-Inf)
        total_weight = zero(T)
        complete = true
        for q in 0:M
            angle = (2q + (T(attempt) + T(0.5)) / (M + 1)) / (M + 1)
            omega = cispi(angle)
            @inbounds for j in 1:M, i in 1:M
                work.lu[i, j] = omega * FQ[i, j]
                work.rhs[i, j] = omega * scaled[i, j]
            end
            @inbounds for i in 1:M
                work.lu[i, i] += work.diag[i]
            end
            phase, logdet = _lrfep_wick_solve!(work.lu, work.rhs, pivot_floor)
            if iszero(phase)
                complete = false
                break
            end
            if logdet > offset
                scale = exp(offset - logdet)
                z *= scale
                energy *= scale
                moments .*= scale
                total_weight *= scale
                offset = logdet
            end
            weight = phase * cispi(-n * angle) * exp(logdet - offset)
            z += weight
            total_weight += abs(weight)
            G = _lrfep_wick_green!(work, Q)
            energy += _lrfep_wick_insert!(moments, G, work, data, weight, n > 1, cross_spin)
        end
        complete && return z, energy, offset - log(T(M + 1)), total_weight
    end
    return zero(eltype(FQ)), zero(eltype(FQ)), T(-Inf), T(Inf)
end

function _lrfep_wick_dense_fourier!(moments, work, data, U, n, cross_spin, log_r)
    fill!(work.diag, exp(-max(zero(log_r), log_r)))
    work.scaled .= exp(min(zero(log_r), log_r)) .* U
    z, energy, offset, total_weight =
        _lrfep_wick_fourier!(moments, work, data, n, cross_spin, nothing, work.scaled)
    return z, energy, offset + size(U, 1) * max(zero(log_r), log_r) - n * log_r, total_weight
end

function _lrfep_wick_wide_data(data)
    return (; h=Complex{BigFloat}.(data.h), modes=map(A -> Complex{BigFloat}.(A), data.modes),
        signs=data.signs)
end

function _lrfep_wick_dense_wide!(moments, data, U, n, cross_spin, log_r)
    return _lrfep_with_precision(256) do
        work = _lrfep_make_wick_scratch(size(U, 1), length(moments), BigFloat)
        z, energy, offset, weight = _lrfep_wick_dense_fourier!(
            work.up, work, _lrfep_wick_wide_data(data), U, n, cross_spin, BigFloat(log_r))
        isinf(weight) && throw(ErrorException("could not find a nonsingular canonical projection grid"))
        copyto!(moments, work.up)
        return ComplexF64(z), ComplexF64(energy), Float64(offset)
    end
end

function _lrfep_wick_partial!(moments, work, data, U::Matrix, n, cross_spin, coeffs, basis)
    if n == 1
        fill!(moments, 0)
        energy = _lrfep_wick_insert!(moments, U, work, data, one(eltype(U)), false, cross_spin)
        return tr(U), energy, 0.0, 0
    end
    lo, hi = abs(coeffs[n]), abs(coeffs[n + 2])
    log_r = (iszero(lo) || iszero(hi)) ? 0.0 : clamp((log(lo) - log(hi)) / 2, -24.0, 24.0)
    z, energy, offset, weight = _lrfep_wick_dense_fourier!(moments, work, data, U, n, cross_spin, log_r)
    if !(abs(z) > 1e-5 * weight && isfinite(energy))
        return (_lrfep_wick_dense_wide!(moments, data, U, n, cross_spin, log_r)..., 1)
    end
    return z, energy, offset, 0
end

function _lrfep_wick_udv_fourier!(moments, data, U, n, cross_spin, basis, Q0, ell, bits)
    return _lrfep_with_precision(bits) do
        log_r = -(BigFloat(ell[n]) + BigFloat(ell[n + 1])) / 2
        frame = Complex{BigFloat}.(basis)
        Q_spin = Complex{BigFloat}.(Q0)
        Q = frame * Q_spin
        right = U.T * transpose(frame)
        # Form the determinant matrix in the propagation basis. Multiplying
        # the two rotated factors would insert the roundoff in frame' * frame.
        FQ = U.T * Q_spin
        wide = _lrfep_make_wick_scratch(length(ell), length(moments), BigFloat)
        for i in eachindex(ell)
            shift = BigFloat(U.log_d[i]) + log_r
            wide.diag[i] = exp(-max(shift, 0))
            scale = exp(min(shift, 0))
            for j in eachindex(ell)
                wide.scaled[i, j] = scale * right[i, j]
                FQ[i, j] *= scale
            end
        end
        z, energy, offset, weight = _lrfep_wick_fourier!(
            wide.up, wide, _lrfep_wick_wide_data(data), n, cross_spin, Q, FQ)
        copyto!(moments, wide.up)
        return ComplexF64(z), ComplexF64(energy), Float64(offset),
            isfinite(weight), abs(z) > 1e-5 * weight
    end
end

@noinline function _lrfep_wick_udv_rank1!(moments, work, data, U::_LRFEPUDV, cross_spin, basis)
    U.Q_wide === nothing && !isempty(U.log_d) || return nothing
    offset = maximum(U.log_d)
    d_rel = map(l -> exp(max(l - offset, -1000.0)), U.log_d)
    B_frame = ComplexF64.(basis)
    Q_basis = B_frame * U.Q
    T_scaled = Diagonal(d_rel) * ComplexF64.(U.T)
    U_scaled = Q_basis * (T_scaled * transpose(B_frame))
    all(isfinite, U_scaled) || return nothing
    z_fast = tr(U_scaled)
    diag_abs = sum(i -> abs(U_scaled[i, i]), 1:size(U_scaled, 1))
    (isfinite(z_fast) && abs(z_fast) > 1.0e-5 * diag_abs) || return nothing
    fill!(moments, 0)
    energy_fast = _lrfep_wick_insert!(moments, U_scaled, work, data, one(ComplexF64), false, cross_spin)
    (isfinite(energy_fast) && all(isfinite, moments)) || return nothing
    return z_fast, energy_fast, offset, 0
end

function _lrfep_wick_partial!(moments, work, data, U::_LRFEPUDV, n, cross_spin, coeffs, basis)
    if n == 1
        fast = _lrfep_wick_udv_rank1!(moments, work, data, U, cross_spin, basis)
        fast === nothing || return fast
    end
    Q = something(U.Q_wide, U.Q)
    ell = sort(U.log_d; rev=true)
    q_bits = U.Q_wide === nothing ? 0 : maximum(_lrfep_complex_precision, U.Q_wide)
    bits = max(256, maximum(_lrfep_complex_precision, U.T), q_bits)
    z, energy, offset, complete, resolved =
        _lrfep_wick_udv_fourier!(moments, data, U, n, cross_spin, basis, Q, ell, bits)
    fallbacks = 0
    if !resolved
        t_lo, t_hi = _lrfep_component_exponents(U.T)
        q_lo, q_hi = _lrfep_component_exponents(Q)
        spread = ceil(Int, (first(ell) - last(ell)) / log(2.0))
        wide_bits = max(bits, 64 + length(ell) * (spread + t_hi - t_lo + q_hi - q_lo + 53))
        if wide_bits > bits
            z, energy, offset, complete, _ =
                _lrfep_wick_udv_fourier!(moments, data, U, n, cross_spin, basis, Q, ell, wide_bits)
            fallbacks = 1
        end
    end
    complete || throw(ErrorException("could not find a nonsingular stabilized projection grid"))
    return z, energy, sum(view(ell, 1:n)) + offset, fallbacks
end

function _lrfep_wick_spin!(moments, work, data, U, n, M, cross_spin, coeffs, basis)
    if n == 0
        fill!(moments, 0)
        return 1.0 + 0.0im, 0.0 + 0.0im, 0.0, 0
    elseif n == M
        # The propagator determinant of a filled spin lives in the path scalar.
        copyto!(moments, data.traces)
        return 1.0 + 0.0im, data.full, 0.0, 0
    end
    return _lrfep_wick_partial!(moments, work, data, U, n, cross_spin, coeffs, basis)
end

function _lrfep_wick_sector!(work, data, U, up, dn, coeffs=nothing, basis=nothing,
    ::Val{D}=Val(false)) where {D}
    M = size(data.h, 1)
    cross_spin = up > 0 && dn > 0
    zu, eu, lu, fallbacks = _lrfep_wick_spin!(work.up, work, data, U, up, M, cross_spin, coeffs, basis)
    if up == dn
        zd, ed, ld = zu, eu, lu
        down_moments = work.up
    else
        zd, ed, ld, down_fallbacks = _lrfep_wick_spin!(work.dn, work, data, U, dn, M, cross_spin, coeffs, basis)
        fallbacks += down_fallbacks
        down_moments = work.dn
    end
    z = zu * zd
    numerator = data.scalar * z + eu * zd + zu * ed
    if cross_spin
        @inbounds for a in eachindex(data.signs)
            numerator += data.signs[a] * work.up[a] * down_moments[a]
        end
    end
    result = (z, numerator, lu + ld)
    return D ? (result..., fallbacks) : result
end

function _lrfep_udv_sector_log(state::_LRFEPUDV, n_up, n_dn, ::Val{D}=Val(false)) where {D}
    up, log_up, fallbacks = _lrfep_udv_elem_sym_log_with_fallback(state, n_up)
    if n_up == n_dn
        dn, log_dn = up, log_up
    else
        dn, log_dn, down_fallbacks = _lrfep_udv_elem_sym_log_with_fallback(state, n_dn)
        fallbacks += down_fallbacks
    end
    result = (up * dn, log_up + log_dn)
    return D ? (result..., fallbacks) : result
end

function _lrfep_udv_spin_logs(state::_LRFEPUDV, n)
    em2, em1, e0, ep1, ep2 = ntuple(j -> _lrfep_udv_elem_sym_log(state, n + j - 3), 5)
    mz0 = (e0[1]^2, 2 * e0[2])
    mz1 = (ep1[1] * em1[1], ep1[2] + em1[2])
    mz2 = (ep2[1] * em2[1], ep2[2] + em2[2])
    return mz0, mz1, mz2
end

function _lrfep_udv_spin_difference(a, b, phase)
    offset = max(a[2], b[2])
    offset == -Inf && return (0.0, -Inf)
    weight = real(phase * (a[1] * exp(a[2] - offset) - b[1] * exp(b[2] - offset)))
    return sign(weight), _lrfep_path_log(weight, offset)
end

function _lrfep_field!(Y, B, xi)
    if isempty(xi)
        fill!(Y, 0.0)
    else
        mul!(Y, B, xi)
    end
    return nothing
end

function _lrfep_draw_fields!(rng, factor, ws, xi_pos, xi_neg)
    return _lrfep_draw_fields!(rng, (factor.B_pos, factor.B_neg), ws, xi_pos, xi_neg)
end

function _lrfep_draw_fields!(rng, fields::Tuple, ws, xi_pos, xi_neg)
    randn!(rng, xi_pos)
    randn!(rng, xi_neg)
    _lrfep_field!(ws.Y_pos, fields[1], xi_pos)
    _lrfep_field!(ws.Y_neg, fields[2], xi_neg)
    return nothing
end

function _lrfep_rescale!(V, dV=nothing)
    scale = maximum(abs, V; init=0.0)
    isfinite(scale) || throw(OverflowError("orbital slice overflowed before rescaling; increase P"))
    iszero(scale) && return 0.0
    V ./= scale
    # Differentiate the physical path with these numerical scales held fixed.
    dV === nothing || (dV ./= scale)
    return log(scale)
end

function _lrfep_coordinate_orbitals!(V, rng, selected, offset)
    remaining = length(selected)
    M = size(V, 1)
    col = 0
    for row in 1:M
        remaining == 0 && break
        if rand(rng) * (M - row + 1) < remaining
            col += 1
            selected[col] = row
            V[row, offset + col] = 1
            remaining -= 1
        end
    end
    return nothing
end

function _lrfep_probe_contraction(V, up, dn)
    n_up = length(up)
    l_up, s_up = logabsdet(view(V, up, 1:n_up))
    l_dn, s_dn = logabsdet(view(V, dn, (n_up + 1):size(V, 2)))
    return s_up * s_dn, l_up + l_dn
end

function _lrfep_path_log(weight, log_scale)
    iszero(weight) && return -Inf
    return log(abs(weight)) + log_scale
end

function _lrfep_scaled_values(logs, signs, offset)
    return [iszero(s) ? 0.0 : s * exp(l - offset) for (l, s) in zip(logs, signs)]
end

function _lrfep_restore(value, offset)
    iszero(value) && return 0.0
    return copysign(exp(log(abs(value)) + offset), value)
end

# Center L_mu = dΓ(p_mu*p_mu') about s_mu = N*tr(p_mu*p_mu')/M in the
# fixed-N sector. Expanding (L-s)' C (L-s)/2 gives the compensating
# one-body update dΓ(sum_mu (C*s)_mu p_mu*p_mu') and scalar -s'C*s/2.
function _lrfep_center_spin_fields(factor, N)
    pivots = factor.pivots
    centers = vec(sum(abs2, pivots; dims=1)) ./ factor.M
    s = N .* centers
    response = factor.B_pos * (transpose(factor.B_pos) * s) -
               factor.B_neg * (transpose(factor.B_neg) * s)
    H = factor.H1_eff + (pivots .* transpose(response)) * transpose(pivots)
    return H, factor.E_nn - dot(s, response) / 2, centers
end

function _lrfep_udv_orbital_path(factor, eig, step, beta, P, mode, rng, xi_pos, xi_neg,
    up, dn, centers, full_field_coeffs, log_dim)
    M = factor.M
    basis = step === nothing ? eig.vectors : step.basis
    states = if mode === :slater_probe
        map((up, dn)) do selected
            state = _lrfep_udv_init(M, length(selected))
            state.Q .= transpose(basis[selected, :])
            state, OrbitalLRFEPWorkspace(M, length(selected), factor.R_eff)
        end
    else
        ((_lrfep_udv_init(M), OrbitalLRFEPWorkspace(M, M, factor.R_eff)),)
    end
    ws = first(states)[2]
    spin_center, full_field = 0.0 + 0.0im, 0.0 + 0.0im
    if step === nothing
        # In the one-body eigenbasis the product has no mixing at all.
        first(states)[1].log_d .= -beta .* (eig.values .- first(eig.values))
    else
        for _ in 1:P
            _lrfep_draw_fields!(rng, factor, ws, xi_pos, xi_neg)
            if full_field_coeffs !== nothing
                full_field += ComplexF64(dot(full_field_coeffs, ws.Y_neg), dot(full_field_coeffs, ws.Y_pos))
            end
            if centers !== nothing
                spin_center -= 2step.half_root * ComplexF64(dot(centers, ws.Y_neg), dot(centers, ws.Y_pos))
            end
            for (state, work) in states
                isempty(state.log_d) || _lrfep_udv_slice!(state, step, ws.Y_pos, ws.Y_neg, work)
            end
        end
    end
    if mode === :spin
        n = length(up)
        mz0, mz1, mz2 = _lrfep_udv_spin_logs(first(states)[1], n)
        phase = cis(2n * imag(spin_center))
        s, log_s = _lrfep_udv_spin_difference(mz0, mz1, phase)
        t, log_t = _lrfep_udv_spin_difference(mz1, mz2, phase)
        scale = 2n * real(spin_center)
        return s, log_s + scale, t, log_t + scale + log(3.0)
    end
    if mode === :slater_probe
        minors = map((up, dn), states) do selected, (state, _)
            log_q, phase_q = logabsdet(basis[selected, :] * state.Q)
            log_t, phase_t = _lrfep_with_precision(() -> logabsdet(state.T), 256)
            return phase_q * ComplexF64(phase_t), log_q + Float64(log_t) + sum(state.log_d)
        end
        phase = minors[1][1] * minors[2][1]
        log_z = minors[1][2] + minors[2][2] + log_dim
    else
        phase, log_z = _lrfep_udv_sector_log(first(states)[1], length(up), length(dn))
    end
    weight = real(phase * cis(imag(full_field)))
    return sign(weight), _lrfep_path_log(weight, log_z + real(full_field)), 0.0, -Inf
end

function _lrfep_orbital_paths(factor, n_up, n_dn, beta, P, n_paths, mode, seed;
    relative_energy=false, center_spin::Bool=true)
    M, N = factor.M, n_up + n_dn
    # A filled spatial block contributes det(U). Track it through the
    # slice factors so a tiny singular value of U cannot erase the block.
    n_full = mode === :spin ? 0 : Int(n_up == M) + Int(n_dn == M)
    if n_full > 0
        n_up = n_up == M ? 0 : n_up
        n_dn = n_dn == M ? 0 : n_dn
    end
    n_partial = n_up + n_dn
    n_cols = mode === :slater_probe || n_partial == 0 ? n_partial : M
    V = zeros(ComplexF64, M, n_cols)
    ws = OrbitalLRFEPWorkspace(M, n_cols, factor.R_eff)
    xi_pos = zeros(size(factor.B_pos, 2))
    xi_neg = zeros(size(factor.B_neg, 2))
    tau = beta / P
    H1_eff, E_nn, centers = mode === :spin && center_spin ? _lrfep_center_spin_fields(factor, N) :
        (factor.H1_eff, factor.E_nn, nothing)
    E_nn = _lrfep_finite_energy(E_nn, "E_nn")
    eig = eigen(Symmetric(H1_eff))
    spread_bound = beta * _lrfep_udv_energy_span(eig, factor)
    diagonal_path = n_partial > 0 && spread_bound > _LRFEP_UDV_BLOCK_SPREAD &&
        mode !== :slater_probe && isempty(xi_pos) && isempty(xi_neg) &&
        (factor.shell_Q === nothing || isempty(factor.shell_Q))
    stabilized = diagonal_path || (n_partial > 0 && spread_bound > _LRFEP_UDV_THRESHOLD)
    if stabilized
        eig = _lrfep_udv_refine_eigenvalues(H1_eff, eig)
    end
    udv_step = stabilized && !diagonal_path ? _lrfep_udv_step(factor, eig, tau) : nothing
    H = stabilized || n_partial == 0 ? nothing : _lrfep_onebody_step(eig, tau)
    shell = stabilized || n_partial == 0 ? nothing : _lrfep_shell_step(factor, tau)
    half_root = sqrt(tau) / 2
    full_field_coeffs = nothing
    if n_full > 0
        shell_trace = _lrfep_shell_trace(factor)
        E_nn += n_full * (tr(H1_eff) + shell_trace)
        full_field_coeffs = (n_full * sqrt(tau)) .* vec(sum(abs2, factor.pivots; dims=1))
    end
    energy_ref = muladd(n_partial, first(eig.values), E_nn)
    log_origin = -beta * energy_ref
    path_origin = relative_energy ? 0.0 : log_origin
    track_field_spread = !stabilized && n_partial > 0 && !isempty(xi_neg)
    field_norms = track_field_spread ? vec(sum(abs2, factor.pivots; dims=1)) : Float64[]
    up, dn = Vector{Int}(undef, n_up), Vector{Int}(undef, n_dn)
    log_dim = mode === :slater_probe ? Float64(log(_isdf_sector_dimension(M, n_up, n_dn))) : 0.0
    # Distinct RNG streams give both trace modes the same field paths.
    rng, probes = Xoshiro(seed), Xoshiro(seed + one(seed))
    signs, logs = zeros(n_paths), fill(-Inf, n_paths)
    triplet_signs = mode === :spin ? zeros(n_paths) : Float64[]
    triplet_logs = mode === :spin ? fill(-Inf, n_paths) : Float64[]
    start = time_ns()
    for path in 1:n_paths
        fill!(V, 0)
        if mode === :slater_probe
            _lrfep_coordinate_orbitals!(V, probes, up, 0)
            _lrfep_coordinate_orbitals!(V, probes, dn, n_up)
        else
            for i in axes(V, 2)
                V[i, i] = 1
            end
        end
        wide_path = stabilized
        log_norm, full_field = 0.0, zero(ComplexF64)
        if !wide_path
            path_rng = track_field_spread ? copy(rng) : rng
            spread = spread_bound
            for _ in 1:P
                N == 0 && break
                _lrfep_draw_fields!(rng, factor, ws, xi_pos, xi_neg)
                if full_field_coeffs !== nothing
                    full_field += ComplexF64(dot(full_field_coeffs, ws.Y_neg),
                        dot(full_field_coeffs, ws.Y_pos))
                end
                n_partial == 0 && continue
                if track_field_spread
                    spread = _lrfep_accumulate_real_spread(spread, field_norms, ws.Y_neg, half_root)
                    if spread > _LRFEP_UDV_THRESHOLD
                        # Replay the same draws from the start, before a
                        # small direction can be lost in the dense product.
                        wide_path = true
                        rng = path_rng
                        break
                    end
                end
                _lrfep_slice!(V, H, factor, ws.Y_pos, ws.Y_neg, half_root, shell, ws)
                if centers !== nothing
                    # Scalars commute through the whole rank-one palindrome.
                    V .*= cis(-2half_root * dot(centers, ws.Y_pos))
                    log_norm -= 2half_root * dot(centers, ws.Y_neg)
                end
                log_norm += _lrfep_rescale!(V)
            end
        end
        if wide_path
            if udv_step === nothing && !diagonal_path
                udv_step = _lrfep_udv_step(factor, eig, tau)
            end
            s, log_s, t, log_t = _lrfep_udv_orbital_path(factor, eig, udv_step, beta, P, mode, rng,
                xi_pos, xi_neg, up, dn, centers, full_field_coeffs, log_dim)
            signs[path], logs[path] = s, log_s + path_origin
            if mode === :spin
                triplet_signs[path], triplet_logs[path] = t, log_t + path_origin
            end
            continue
        end
        offset = muladd(n_partial, log_norm, path_origin) + real(full_field)
        full_phase = cis(imag(full_field))
        if mode === :slater_probe
            phase, log_minor = _lrfep_probe_contraction(V, up, dn)
            weight = real(phase * full_phase)
            offset += log_minor + log_dim
        elseif mode === :spin && n_partial > 0
            weights = _lrfep_spin_weights(lrfep_hessenberg_elem_sym(V), n_up)
            weight, t_weight = real(weights.Z_S0), real(weights.Z_T)
            triplet_signs[path] = sign(t_weight)
            triplet_logs[path] = _lrfep_path_log(t_weight, offset)
        else
            weight = n_partial == 0 ? real(full_phase) :
                real(lrfep_sector_trace(V, n_up, n_dn) * full_phase)
        end
        signs[path] = sign(weight)
        logs[path] = _lrfep_path_log(weight, offset)
    end
    return (; signs, logs, triplet_signs, triplet_logs, log_origin,
        per_path_sec=(time_ns() - start) * 1e-9 / n_paths)
end

function _lrfep_check_sampling(P, n_paths)
    P > 0 && n_paths > 0 || throw(ArgumentError("P and n_paths must be positive"))
    return nothing
end

"""
    run_orbital_lrfep(factor, n_up, n_dn, beta; P=16, n_paths=512, mode=:hessenberg, seed=42)

Estimate the canonical partition function by exact fieldwise traces or uniform
coordinate Slater probes. A fully occupied spin block contributes the product
of slice determinants. `variance` is the sample variance of path weights.
`logZ` is available for a positive sample mean even when `Z` is outside the
Float64 exponent range. `Z_se` and `variance` are undefined with one path.
"""
function run_orbital_lrfep(factor::OrbitalLRFEPFactor, n_up::Int, n_dn::Int, beta::Real;
    P::Int=16, n_paths::Int=512, mode::Symbol=:hessenberg, seed::Int=42)
    bf = _orbital_beta(beta)
    _validate_isdf_spin(factor.M, n_up, n_dn)
    _lrfep_check_sampling(P, n_paths)
    mode in (:hessenberg, :slater_probe) || throw(ArgumentError("unknown orbital trace mode: $mode"))
    paths = _lrfep_orbital_paths(factor, n_up, n_dn, bf, P, n_paths, mode, seed)
    offset = maximum(paths.logs)
    values = _lrfep_scaled_values(paths.logs, paths.signs, offset)
    average = mean(values)
    sigma = std(values; mean=average)
    logZ = average > 0 ? log(average) + offset : average == 0 ? -Inf : NaN
    return (; Z=_lrfep_restore(average, offset), Z_se=_lrfep_restore(sigma / sqrt(n_paths), offset),
        variance=_lrfep_restore(sigma^2, 2offset), logZ, free_energy=-logZ / bf, paths.per_path_sec)
end

function _lrfep_jackknife(estimator, n_paths, samples...)
    n_paths == 1 && return NaN
    sums = map(sum, samples)
    leave_one_out = Vector{Float64}(undef, n_paths)
    for i in 1:n_paths
        means = map((total, values) -> (total - values[i]) / (n_paths - 1), sums, samples)
        leave_one_out[i] = estimator(means...)
    end
    return ((n_paths - 1) / sqrt(n_paths)) * std(leave_one_out)
end

function _lrfep_path_correlation(a, b)
    length(a) > 1 || return NaN
    # A theoretically constant sector (e.g. two fully occupied traceless
    # orbitals) can still differ across paths by accumulated roundoff.
    for samples in (a, b)
        std(samples) > 64eps(Float64) * maximum(abs, samples) || return NaN
    end
    return cor(a, b)
end

"""
    estimate_lrfep_exchange_splitting(factor, N_even, beta; P=16, n_paths=512,
                                      kappa=3, m_floor=1e-12, b_floor=1e-6, seed=42)

Estimate the degeneracy-corrected finite-temperature singlet–triplet gap
`J_est` using common centered fields. Scalar centering preserves the
fixed-particle Hamiltonian. The denominator floor `m_floor` is measured
relative to the largest absolute path weight after degeneracy correction.
`m_floor_clipped` and `b_floor_clipped` indicate which floors the full sample
mean reached, and `clipped` is their logical OR.
`J_se` is the paired jackknife standard error, and `corr` is undefined if a
sector weight is constant to roundoff. Ground-state interpretation requires
singlet and triplet ground multiplets to dominate their sectors.
"""
function estimate_lrfep_exchange_splitting(factor::OrbitalLRFEPFactor, N_even::Int, beta::Real;
    P::Int=16, n_paths::Int=512, kappa::Real=3.0, m_floor::Real=1e-12,
    b_floor::Real=1e-6, seed::Int=42)
    bf = _orbital_beta(beta)
    n = _lrfep_spin_count(factor.M, N_even)
    0 < n < factor.M || throw(ArgumentError("exchange splitting requires a nonempty triplet sector"))
    _lrfep_check_sampling(P, n_paths)
    κ, m, b = _orbital_beta(kappa), _orbital_beta(m_floor), _orbital_beta(b_floor)
    logκ = log(κ)
    paths = _lrfep_orbital_paths(factor, n, n, bf, P, n_paths, :spin, seed; relative_energy=true)
    offset = max(maximum(paths.logs), maximum(paths.triplet_logs) - logκ)
    singlet = _lrfep_scaled_values(paths.logs, paths.signs, offset)
    triplet = _lrfep_scaled_values(paths.triplet_logs, paths.triplet_signs, offset + logκ)
    log_b = log(b)
    function unclipped_log_ratio(s, t)
        den = max(m, s)
        num = (den - s) + t
        return num > 0 ? log(num) - log(den) : -Inf
    end
    gap(s, t) = -(logκ - log(3.0) + max(log_b, unclipped_log_ratio(s, t))) / bf
    s, t = mean(singlet), mean(triplet)
    m_floor_clipped = s <= m
    b_floor_clipped = unclipped_log_ratio(s, t) <= log_b
    return (; J_est=gap(s, t), J_se=_lrfep_jackknife(gap, n_paths, singlet, triplet),
        corr=_lrfep_path_correlation(singlet, triplet),
        Z_S=_lrfep_restore(s, offset + paths.log_origin),
        Z_T=_lrfep_restore(t, offset + logκ + paths.log_origin),
        clipped=m_floor_clipped || b_floor_clipped, m_floor_clipped, b_floor_clipped, paths.per_path_sec)
end
