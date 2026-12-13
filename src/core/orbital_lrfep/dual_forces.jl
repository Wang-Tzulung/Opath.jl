function _lrfep_halfstep_derivative(A, dH1, tau)
    M = length(A)
    padded = zeros(2M, 2M)
    for j in 1:M
        padded[j, j] = padded[M + j, M + j] = A[j]
    end
    padded[1:M, (M + 1):2M] .= (-tau / 2) .* dH1
    return Matrix{ComplexF64}(view(exp(padded), 1:M, (M + 1):2M))
end

# Scaling and squaring in the working precision, including for the block
# exponential that produces the Fréchet derivative of the one-body step.
function _lrfep_wide_matrix_exp(A)
    radius = maximum(row -> sum(abs, row), eachrow(A))
    iszero(radius) && return Matrix{eltype(A)}(I, size(A)...)
    shift = max(0, exponent(radius) + 2)
    B = ldexp.(A, -shift)
    result = Matrix{eltype(A)}(I, size(A)...)
    term = copy(result)
    degree = 1
    while true
        term = (term * B) ./ degree
        result .+= term
        maximum(abs, term) <= eps(BigFloat) * maximum(abs, result) && break
        degree += 1
    end
    for _ in 1:shift
        result = result * result
    end
    return result
end

function _lrfep_dual_wide_step(H, dH, shell, t, count, spread)
    tau = BigFloat(t) / count
    blocks = _lrfep_udv_blocks(tau * spread / 2)
    sub_tau = tau / blocks
    M = size(H, 1)
    rows, tangent_rows = 1:M, (M + 1):2M
    generator = zeros(BigFloat, 2M, 2M)
    generator[rows, rows] .= generator[tangent_rows, tangent_rows] .= (-sub_tau / 2) .* H
    generator[rows, tangent_rows] .= (-sub_tau / 2) .* dH
    propagator = _lrfep_wide_matrix_exp(generator)
    dressed = shell === nothing ? nothing : _lrfep_wide_matrix_exp((-sub_tau / 4) .* shell)
    return (; body=propagator[rows, rows], dH=propagator[rows, tangent_rows],
        shell=dressed, blocks, half_root=sqrt(tau) / 2)
end

function _lrfep_dual_stabilize!(V, dV, n_up, dlog_norm)
    log_norm = 0.0
    phase = one(ComplexF64)
    for cols in (1:n_up, (n_up + 1):size(V, 2))
        isempty(cols) && continue
        primal, tangent = view(V, :, cols), view(dV, :, cols)
        factors = qr(primal, ColumnNorm())
        R, p = factors.R, factors.p
        k = length(cols)
        r = something(findfirst(iszero, diag(R)), k + 1) - 1
        active, residual = 1:r, (r + 1):k
        Q = Matrix(factors.Q)
        permuted_tangent = tangent[:, p]
        for j in 1:k
            for i in 1:(j - 1)
                p[i] > p[j] && (phase = -phase)
            end
        end
        if r > 0
            primal[:, active] .= view(Q, :, active)
            d_active = view(permuted_tangent, :, active)
            rdiv!(d_active, UpperTriangular(view(R, active, active)))
            if r == k
                # The in-span tangent acts on the overlap by its trace.
                # Keep that scalar instead of propagating ill-conditioned
                # changes of coordinates inside the occupied frame.
                frame = view(Q, :, active)
                in_span = adjoint(frame) * d_active
                dlog_norm[] += tr(in_span)
                if k == size(V, 1)
                    fill!(d_active, 0)
                else
                    mul!(d_active, frame, in_span, -1.0, 1.0)
                end
            end
            tangent[:, active] .= d_active
            for j in active
                log_norm += log(abs(R[j, j]))
                phase *= sign(R[j, j])
            end
        end
        if r < k
            primal[:, residual] .= view(Q, :, residual) * view(R, residual, residual)
            tangent[:, residual] .= view(permuted_tangent, :, residual) -
                view(tangent, :, active) * view(R, active, residual)
            for j in residual
                v, dv = view(primal, :, j), view(tangent, :, j)
                log_norm += all(iszero, v) ? _lrfep_rescale!(dv) : _lrfep_rescale!(v, dv)
            end
        end
    end
    return log_norm, phase
end

function _lrfep_dual_stabilize!(V::Matrix{Complex{BigFloat}}, dV, n_up, dlog_norm)
    log_norm = zero(BigFloat)
    for j in axes(V, 2)
        primal, tangent = view(V, :, j), view(dV, :, j)
        scale = maximum(abs, primal; init=zero(BigFloat))
        iszero(scale) && (scale = maximum(abs, tangent; init=zero(BigFloat)))
        iszero(scale) && continue
        shift = exponent(scale)
        primal .= _lrfep_ldexp.(primal, -shift)
        tangent .= _lrfep_ldexp.(tangent, -shift)
        log_norm += shift * log(BigFloat(2))
    end
    return log_norm, one(eltype(V))
end

function _lrfep_dual_shell!(V, dV, n_up, dlog_norm, shell, blocks, ws)
    log_norm = real(zero(eltype(V)))
    phase = one(eltype(V))
    shell === nothing && return log_norm, phase
    for _ in 1:blocks
        _lrfep_apply_shell!(V, shell, ws)
        _lrfep_apply_shell!(dV, shell, ws)
        log_block, phase_block = _lrfep_dual_stabilize!(V, dV, n_up, dlog_norm)
        log_norm += log_block
        phase *= phase_block
    end
    return log_norm, phase
end

function _lrfep_dual_body!(V, dV, body::AbstractVector, dH, ws)
    mul!(ws.dense, dH, V)
    dV .= body .* dV .+ ws.dense
    V .*= body
    return nothing
end

function _lrfep_dual_body!(V, dV, body::AbstractMatrix, dH, ws)
    mul!(ws.dense, body, dV)
    mul!(ws.dense, dH, V, 1, 1)
    copyto!(dV, ws.dense)
    mul!(ws.dense, body, V)
    copyto!(V, ws.dense)
    return nothing
end

function _lrfep_dual_halfstep!(V, dV, n_up, dlog_norm, step, ws)
    body, dH, shell = step.body, step.dH, step.shell
    log_norm, phase = _lrfep_dual_shell!(V, dV, n_up, dlog_norm, shell, step.blocks, ws)
    for _ in 1:step.blocks
        _lrfep_dual_body!(V, dV, body, dH, ws)
        log_block, phase_block = _lrfep_dual_stabilize!(V, dV, n_up, dlog_norm)
        log_norm += log_block
        phase *= phase_block
    end
    log_shell, phase_shell = _lrfep_dual_shell!(V, dV, n_up, dlog_norm, shell, step.blocks, ws)
    return log_norm + log_shell, phase * phase_shell
end

function _lrfep_dual_rank1!(V, dV, p, dp, alpha, dalpha)
    pmax = maximum(abs, p; init=zero(eltype(p)))
    iszero(pmax) && return nothing
    shift = -exponent(pmax)
    u = ldexp.(p, shift)
    nrm2 = sum(abs2, u)
    alpha_scaled = _lrfep_ldexp(alpha, -shift)
    z = _lrfep_ldexp(alpha_scaled * nrm2, -shift)
    contracting = real(z) < -0.5
    norm_parts = if contracting && eltype(u) === Float64 && eltype(dp) === Float64 && eltype(V) === ComplexF64
        _lrfep_compensated_norm2(u, 1.0, 0)
    end
    if norm_parts === nothing
        u_dp = dot(u, dp)
        dp_projection = u_dp / nrm2
    else
        nrm2, norm_lo = norm_parts
        dp_hi = dp_lo = 0.0
        @inbounds for i in eachindex(u, dp)
            dp_hi, dp_lo = _lrfep_add_product(dp_hi, dp_lo, u[i], dp[i])
        end
        u_dp, dp_lo = _lrfep_two_sum(dp_hi, dp_lo)
        dp_projection = _lrfep_projection_quotient(u_dp, dp_lo, nrm2, norm_lo)
        z = _lrfep_ldexp(alpha_scaled * nrm2, -shift)
    end
    exp_z = exp(z)
    em1 = expm1(z)
    # The pivot scale is held fixed in the derivative. This product stays
    # finite for small pivots even when dividing dp by their scale would overflow.
    em1_du = ((alpha_scaled * _lrfep_rank1_phi(z)) * nrm2) .* (dp .- dp_projection .* u)
    exp_z_dz = _lrfep_ldexp((exp_z * _lrfep_ldexp(dalpha, -shift)) * nrm2, -shift) +
        2 * ((exp_z * alpha_scaled) * u_dp)
    coeff = contracting ? exp_z : em1
    @inbounds for j in axes(V, 2)
        projection = d_projection = du_projection = zero(eltype(V))
        if norm_parts === nothing
            for i in axes(V, 1)
                projection += u[i] * V[i, j]
                d_projection += u[i] * dV[i, j]
            end
            projection = complex(real(projection) / nrm2, imag(projection) / nrm2)
            d_projection = complex(real(d_projection) / nrm2, imag(d_projection) / nrm2)
        else
            projection = _lrfep_compensated_projection(V, j, u, 1.0, 0, norm_parts...)
            d_projection = _lrfep_compensated_projection(dV, j, u, 1.0, 0, norm_parts...)
        end
        for i in axes(V, 1)
            du_projection += em1_du[i] * V[i, j]
        end
        du_projection /= nrm2
        a = coeff * projection
        da = coeff * d_projection + du_projection + exp_z_dz * projection
        for i in axes(V, 1)
            v, dv = V[i, j], dV[i, j]
            if contracting
                v -= u[i] * projection
                dv -= u[i] * d_projection
            end
            dV[i, j] = dv + u[i] * da + em1_du[i] * projection
            V[i, j] = v + u[i] * a
        end
    end
    return nothing
end

function _lrfep_dual_slice!(V, dV, n_up, dlog_norm, pivots, dpivots, dY, step, ws)
    half_root = step.half_root
    log_norm, phase = _lrfep_dual_halfstep!(V, dV, n_up, dlog_norm, step, ws)
    spread = zero(half_root)
    R = size(pivots, 2)
    for indices in (1:R, R:-1:1), μ in indices
        p, dp = view(pivots, :, μ), view(dpivots, :, μ)
        alpha = half_root * eltype(V)(ws.Y_neg[μ], ws.Y_pos[μ])
        dalpha = half_root * eltype(V)(dY[2][μ], dY[1][μ])
        r = norm(p)
        iszero(r) && continue
        range = (abs(real(alpha)) * r) * r
        blocks = _lrfep_udv_blocks(range)
        block_spread = range / blocks
        for _ in 1:blocks
            if spread + block_spread > _LRFEP_UDV_BLOCK_SPREAD
                log_block, phase_block = _lrfep_dual_stabilize!(V, dV, n_up, dlog_norm)
                log_norm += log_block
                phase *= phase_block
                spread = zero(half_root)
            end
            _lrfep_dual_rank1!(V, dV, p, dp, alpha / blocks, dalpha / blocks)
            spread += block_spread
        end
    end
    if spread > 0
        log_block, phase_block = _lrfep_dual_stabilize!(V, dV, n_up, dlog_norm)
        log_norm += log_block
        phase *= phase_block
    end
    log_half, phase_half = _lrfep_dual_halfstep!(V, dV, n_up, dlog_norm, step, ws)
    return log_norm + log_half, phase * phase_half
end

# The derivative of det(A) is polynomial in A, so it also exists at singular
# overlaps. In SVD coordinates the diagonal cofactors are products of all
# but one singular value. Factor out the largest such product in log units.
function _lrfep_scaled_det_derivative(A, dA)
    isempty(A) && return one(ComplexF64), zero(ComplexF64), 0.0
    factors = svd(A)
    s = factors.S
    smallest = last(s)
    if length(s) > 1 && iszero(s[end - 1])
        return zero(ComplexF64), zero(ComplexF64), -Inf
    end
    d_rotated = adjoint(factors.U) * dA * adjoint(factors.Vt)
    derivative = d_rotated[end, end]
    scale = 0.0
    for i in 1:(length(s) - 1)
        scale += log(s[i])
        derivative += (smallest / s[i]) * d_rotated[i, i]
    end
    phase = det(factors.U) * det(factors.Vt)
    return phase * smallest, phase * derivative, scale
end

@inline _lrfep_det2(a, b, c, d) = a * d - b * c

function _lrfep_scaled_det_derivative(A::Matrix{Complex{BigFloat}}, dA)
    # Multilinearity also gives the tangent at a singular overlap. The wide
    # exponent range can hold these determinants before conversion to logs.
    k = size(A, 1)
    z, scale = zero(eltype(A)), zero(BigFloat)
    k == 0 && return one(z), z, scale
    k == 1 && return A[1, 1], dA[1, 1], scale
    if k == 2
        a, b, c, d = A[1, 1], A[1, 2], A[2, 1], A[2, 2]
        derivative = _lrfep_det2(dA[1, 1], b, dA[2, 1], d) +
            _lrfep_det2(a, dA[1, 2], c, dA[2, 2])
        return _lrfep_det2(a, b, c, d), derivative, scale
    end

    duplicate = nothing
    for j in 2:k, i in 1:(j - 1)
        if view(A, :, i) == view(A, :, j)
            duplicate = (i, j)
            break
        end
    end
    determinant = duplicate === nothing ? det(A) : z
    work = copy(A)
    norms = map(norm, eachcol(A))
    tol = 1024 * eps(BigFloat)
    if duplicate !== nothing || abs(determinant) <= tol * prod(norms)
        # Pivoted QR resolves the numerical rank in wide arithmetic. Remove
        # column scales first so a tiny independent column still counts.
        for j in axes(A, 2)
            iszero(norms[j]) && continue
            work[:, j] .= _lrfep_ldexp.(view(A, :, j), -exponent(norms[j]))
        end
        rank = count(x -> abs(x) > tol, diag(qr!(work, ColumnNorm()).R))
        rank < k - 1 && return z, z, scale
        copyto!(work, A)
        if duplicate !== nothing
            # Subtract the earlier column before forming the derivative.
            # Equal tangent columns then give an exact zero as well.
            i, j = duplicate
            work[:, j] .= view(dA, :, j) .- view(dA, :, i)
            return z, det(work), scale
        end
        rank == k - 1 && (determinant = z)
    end
    derivative = z
    for j in axes(A, 2)
        work[:, j] .= view(dA, :, j)
        derivative += det(work)
        work[:, j] .= view(A, :, j)
    end
    return determinant, derivative, scale
end

function _lrfep_dual_overlap(V, dV, left, n_up, phase=one(ComplexF64), dlog_norm=zero(ComplexF64))
    up, dn = 1:n_up, (n_up + 1):size(V, 2)
    a, da, log_a = _lrfep_scaled_det_derivative(left[1] * view(V, :, up),
        left[1] * view(dV, :, up))
    b, db, log_b = _lrfep_scaled_det_derivative(left[2] * view(V, :, dn),
        left[2] * view(dV, :, dn))
    z = a * b
    dz = da * b + a * db + dlog_norm * z
    return real(phase * z), real(phase * dz), log_a + log_b
end

"""
    run_orbital_lrfep_dual_force(factor, dH1_eff, dpivots, dB_pos, dE_nn,
                                 phi_up, phi_dn, T, Delta; P1=16, P2=20, ...)

Differentiate projected Slater overlaps at two horizons using the same
Gaussian draws where the slice indices coincide. Trial orbitals and any shell
dressing are fixed. The returned force is the difference of clipped
log-normalization derivatives divided by `Delta`. Its paired jackknife
standard error measures sampling uncertainty. The denominator floor `m_floor`
is relative to the largest absolute overlap at each horizon.
`floor_clipped_1` and `floor_clipped_2` report which sample means reached their
floors, and `floor_clipped` is their logical OR.
"""
function run_orbital_lrfep_dual_force(factor::OrbitalLRFEPFactor,
    dH1_eff::AbstractMatrix{<:Real}, dpivots::AbstractMatrix{<:Real},
    dB_pos::AbstractMatrix{<:Real}, dE_nn::Real,
    phi_up::AbstractMatrix{<:Real}, phi_dn::AbstractMatrix{<:Real}, T::Real, Delta::Real;
    P1::Int=16, P2::Int=20, n_paths::Int=256, m_floor::Real=1e-12,
    dB_neg::AbstractMatrix{<:Real}=zeros(size(factor.B_neg)), seed::Int=42)
    t1, delta = _orbital_beta(T), _orbital_beta(Delta)
    times = (t1, _orbital_beta(t1 + delta))
    floor_scaled = _orbital_beta(m_floor)
    E_nn = _lrfep_finite_energy(factor.E_nn, "E_nn")
    dE = _lrfep_finite_energy(dE_nn, "dE_nn")
    _lrfep_check_sampling(P1, n_paths)
    _lrfep_check_sampling(P2, n_paths)
    M, n_up, n_dn = factor.M, size(phi_up, 2), size(phi_dn, 2)
    _validate_isdf_spin(M, n_up, n_dn)
    size(phi_up, 1) == size(phi_dn, 1) == M ||
        throw(DimensionMismatch("trial Slater orbitals must have M rows"))
    size(dH1_eff) == (M, M) && size(dpivots) == size(factor.pivots) &&
        size(dB_pos) == size(factor.B_pos) && size(dB_neg) == size(factor.B_neg) ||
        throw(DimensionMismatch("derivatives must match the associated orbital factors"))

    N = n_up + n_dn
    eig = eigen(Symmetric(factor.H1_eff))
    P = (P1, P2)
    spread = _lrfep_udv_energy_span(eig, factor)
    thermal_spread = last(times) * spread
    if N > 0 && thermal_spread > 10.0 && !isdiag(factor.H1_eff)
        bits = max(256, 64 + ceil(Int, 2 * thermal_spread / log(2.0)))
        return _lrfep_with_precision(bits) do
            # In the original coordinates there is no rounded eigenbasis
            # projection. Only use the Float64 eigenvalue for scalar centering.
            H = BigFloat.(Matrix(Symmetric(factor.H1_eff)))
            energy_shift = BigFloat(first(eig.values))
            for i in 1:M
                H[i, i] -= energy_shift
            end
            dH = Matrix{BigFloat}(dH1_eff)
            shell = nothing
            if factor.shell_Q !== nothing && !isempty(factor.shell_Q)
                Q = BigFloat.(factor.shell_Q)
                shell = Q * BigFloat.(factor.shell_M) * transpose(Q)
            end
            steps = map((t, count) -> _lrfep_dual_wide_step(H, dH, shell, t, count, spread), times, P)
            right = Matrix{Complex{BigFloat}}(hcat(phi_up, phi_dn))
            ws = (; dense=similar(right), Y_pos=zeros(BigFloat, factor.R_eff), Y_neg=zeros(BigFloat, factor.R_eff))
            energy_ref = N * energy_shift + BigFloat(E_nn)
            _lrfep_dual_force_paths(factor, right, BigFloat.(factor.pivots), Matrix{BigFloat}(dpivots),
                (dB_pos, dB_neg), dE, n_up, times, P, steps, ws, energy_ref, delta, n_paths, floor_scaled, seed)
        end
    end
    basis = eig.vectors
    # Keep the one-body factors diagonal between checkpoints. Rebuilding
    # their dense matrices can leak a growing component into a cold orbital.
    trial = Matrix{Float64}(hcat(phi_up, phi_dn))
    # Form products before summing so exactly opposite products cancel in
    # a cold trial projection even when the dense BLAS kernel uses FMA.
    right = Matrix{ComplexF64}(undef, M, N)
    @inbounds for j in 1:N, i in 1:M
        overlap = 0.0
        for row in 1:M
            overlap += basis[row, i] * trial[row, j]
        end
        right[i, j] = overlap
    end
    pivots = transpose(basis) * factor.pivots
    d_pivots = transpose(basis) * Matrix{Float64}(dpivots)
    dH = transpose(basis) * Matrix{Float64}(dH1_eff) * basis
    energy_ref = muladd(N, first(eig.values), E_nn)
    steps = map(times, P) do t, count
        tau = t / count
        blocks = _lrfep_udv_blocks((tau / 2) * spread)
        sub_tau = tau / blocks
        body_logs = (-sub_tau / 2) .* (eig.values .- first(eig.values))
        shell = _lrfep_shell_step(factor, sub_tau)
        shell = shell === nothing ? nothing : (transpose(basis) * shell[1], shell[2])
        (; body=exp.(body_logs), dH=_lrfep_halfstep_derivative(body_logs, dH, sub_tau),
            shell, blocks, half_root=sqrt(tau) / 2)
    end
    ws = OrbitalLRFEPWorkspace(M, N, factor.R_eff)
    return _lrfep_dual_force_paths(factor, right, pivots, d_pivots, (dB_pos, dB_neg),
        dE, n_up, times, P, steps, ws, energy_ref, delta, n_paths, floor_scaled, seed)
end

function _lrfep_dual_force_paths(factor, right::Matrix{Complex{F}}, pivots, d_pivots, d_B,
    dE, n_up, times, P, steps, ws, energy_ref, delta, n_paths, floor_scaled, seed) where {F}
    N = size(right, 2)
    left = (adjoint(view(right, :, 1:n_up)), adjoint(view(right, :, (n_up + 1):N)))
    V = (similar(right), similar(right))
    dV = (similar(right), similar(right))
    B = (convert(Matrix{F}, factor.B_pos), convert(Matrix{F}, factor.B_neg))
    d_B = map(Matrix{F}, d_B)
    log_origins = map(t -> -t * energy_ref, times)
    xi_pos, xi_neg = zeros(size(factor.B_pos, 2)), zeros(size(factor.B_neg, 2))
    dY = (zeros(F, factor.R_eff), zeros(F, factor.R_eff))
    log_norm = zeros(F, 2)
    phases = ones(Complex{F}, 2)
    dlog_norm = (Ref(zero(Complex{F})), Ref(zero(Complex{F})))
    z_signs, dz_signs = zeros(F, n_paths, 2), zeros(F, n_paths, 2)
    z_logs, dz_logs = fill(F(-Inf), n_paths, 2), fill(F(-Inf), n_paths, 2)
    rng = Xoshiro(seed)
    start = time_ns()
    for path in 1:n_paths
        for j in 1:2
            copyto!(V[j], right)
            fill!(dV[j], 0)
            dlog_norm[j][] = 0
        end
        fill!(log_norm, 0)
        fill!(phases, 1)
        for slice in 1:max(P...)
            N == 0 && break
            _lrfep_draw_fields!(rng, B, ws, xi_pos, xi_neg)
            _lrfep_field!(dY[1], d_B[1], xi_pos)
            _lrfep_field!(dY[2], d_B[2], xi_neg)
            for j in 1:2
                slice <= P[j] || continue
                log_slice, phase_slice = _lrfep_dual_slice!(V[j], dV[j], n_up, dlog_norm[j],
                    pivots, d_pivots, dY, steps[j], ws)
                log_norm[j] += log_slice
                phases[j] *= phase_slice
            end
        end
        for j in 1:2
            z, dz, log_det = _lrfep_dual_overlap(V[j], dV[j], left, n_up, phases[j], dlog_norm[j][])
            dz -= times[j] * dE * z
            offset = log_norm[j] + log_det
            z_signs[path, j], dz_signs[path, j] = sign(z), sign(dz)
            z_logs[path, j], dz_logs[path, j] = _lrfep_path_log(z, offset), _lrfep_path_log(dz, offset)
        end
    end
    per_path_sec = (time_ns() - start) * 1e-9 / n_paths
    z_offsets = ntuple(2) do j
        offset = maximum(view(z_logs, :, j))
        # An identically zero overlap supplies no path scale. In that case
        # use unit scale in the energy-centered coordinates.
        return offset == -Inf ? 0.0 : offset
    end
    dz_offsets = ntuple(j -> maximum(view(dz_logs, :, j)), 2)
    z = ntuple(j -> _lrfep_scaled_values(view(z_logs, :, j), view(z_signs, :, j), z_offsets[j]), 2)
    dz = ntuple(j -> _lrfep_scaled_values(view(dz_logs, :, j), view(dz_signs, :, j), dz_offsets[j]), 2)
    function ratio(zj, dzj, j)
        log_ratio_scale = (dz_offsets[j] - z_offsets[j]) - log(max(floor_scaled, zj))
        return _lrfep_restore(dzj, log_ratio_scale)
    end
    force(z1, z2, dz1, dz2) = (ratio(z2, dz2, 2) - ratio(z1, dz1, 1)) / delta
    m_z, m_dz = map(mean, z), map(mean, dz)
    floor_clipped_1, floor_clipped_2 = map(zj -> zj <= floor_scaled, m_z)
    return (; F_est=Float64(force(m_z..., m_dz...)), F_se=Float64(_lrfep_jackknife(force, n_paths, z..., dz...)),
        Z1=Float64(_lrfep_restore(m_z[1], z_offsets[1] + log_origins[1])),
        dZ1=Float64(_lrfep_restore(m_dz[1], dz_offsets[1] + log_origins[1])),
        Z2=Float64(_lrfep_restore(m_z[2], z_offsets[2] + log_origins[2])),
        dZ2=Float64(_lrfep_restore(m_dz[2], dz_offsets[2] + log_origins[2])),
        floor_clipped=floor_clipped_1 || floor_clipped_2, floor_clipped_1, floor_clipped_2, per_path_sec)
end
