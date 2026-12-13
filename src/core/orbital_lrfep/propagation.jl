"""
    OrbitalLRFEPWorkspace

Preallocated scratch buffers for thread-safe orbital LRFEP palindromic slice propagation
and Hessenberg elementary-symmetric trace evaluation.
"""
struct OrbitalLRFEPWorkspace
    dense::Matrix{ComplexF64}
    projection::Vector{ComplexF64}
    shell_in::Matrix{ComplexF64}
    shell_out::Matrix{ComplexF64}
    Y_pos::Vector{Float64}
    Y_neg::Vector{Float64}
end

function OrbitalLRFEPWorkspace(M::Int, k_cols::Int, R_eff::Int)
    return OrbitalLRFEPWorkspace(Matrix{ComplexF64}(undef, M, k_cols),
        Vector{ComplexF64}(undef, k_cols), Matrix{ComplexF64}(undef, M, k_cols),
        Matrix{ComplexF64}(undef, M, k_cols), zeros(R_eff), zeros(R_eff))
end

@inline function _lrfep_rank1_phi(z)
    abs(z) < 1e-4 && return 1 + z * (1 / 2 + z * (1 / 6 + z / 24))
    return expm1(z) / z
end

_lrfep_rank1_phi(z::Complex{BigFloat}) = iszero(z) ? one(z) : expm1(z) / z

@inline _lrfep_ldexp(x::Real, shift) = ldexp(float(x), shift)
@inline _lrfep_ldexp(x::Complex, shift) = complex(_lrfep_ldexp(real(x), shift), _lrfep_ldexp(imag(x), shift))

@inline _lrfep_scaled_pivot(p, scale, shift) = isfinite(scale) ? p * scale : ldexp(p, shift)

@inline function _lrfep_two_sum(a, b)
    s = a + b
    b_rounded = s - a
    return s, (a - (s - b_rounded)) + (b - b_rounded)
end

@inline function _lrfep_add_product(hi, lo, a, b)
    product = a * b
    sum_hi, sum_error = _lrfep_two_sum(hi, product)
    return sum_hi, lo + (sum_error + fma(a, b, -product))
end

@inline function _lrfep_compensated_norm2(p, scale, shift)
    hi = lo = 0.0
    @inbounds for i in eachindex(p)
        u = _lrfep_scaled_pivot(p[i], scale, shift)
        hi, lo = _lrfep_add_product(hi, lo, u, u)
    end
    return _lrfep_two_sum(hi, lo)
end

@inline function _lrfep_projection_quotient(hi, lo, norm_hi, norm_lo)
    q = hi / norm_hi
    isfinite(q) || return q
    residual = lo + fma(-q, norm_hi, hi)
    return q + fma(-q, norm_lo, residual) / norm_hi
end

@inline function _lrfep_compensated_projection(V, j, p, scale, shift, norm_hi, norm_lo)
    re_hi = re_lo = im_hi = im_lo = 0.0
    @inbounds for i in axes(V, 1)
        u, v = _lrfep_scaled_pivot(p[i], scale, shift), V[i, j]
        re_hi, re_lo = _lrfep_add_product(re_hi, re_lo, u, real(v))
        im_hi, im_lo = _lrfep_add_product(im_hi, im_lo, u, imag(v))
    end
    re_hi, re_lo = _lrfep_two_sum(re_hi, re_lo)
    im_hi, im_lo = _lrfep_two_sum(im_hi, im_lo)
    return ComplexF64(_lrfep_projection_quotient(re_hi, re_lo, norm_hi, norm_lo),
        _lrfep_projection_quotient(im_hi, im_lo, norm_hi, norm_lo))
end

@inline function _lrfep_pivot_norm2(p, scale, shift)
    nrm2 = zero(eltype(p))
    @inbounds @simd for i in eachindex(p)
        pi_ = _lrfep_scaled_pivot(p[i], scale, shift)
        nrm2 += pi_ * pi_
    end
    return nrm2
end

"""Apply `exp(alpha * p*p')` to the columns of `V` using caller-owned scratch."""
function apply_rank1_exponential!(
    V::AbstractMatrix{ComplexF64}, p::AbstractVector{Float64}, alpha::Number,
    tmp::AbstractVector{ComplexF64}
)
    length(p) == size(V, 1) ||
        throw(DimensionMismatch("rank-one pivot must have one entry per propagator row"))
    _lrfep_apply_rank1_projection!(V, p, alpha)
    return V
end

@inline function _lrfep_apply_rank1_projection!(V, p, alpha)
    pmax = maximum(abs, p; init=0.0)
    iszero(pmax) && return nothing
    shift = -exponent(pmax)
    scale = ldexp(1.0, shift)
    nrm2 = _lrfep_pivot_norm2(p, scale, shift)
    alpha_scaled = _lrfep_ldexp(alpha, -shift)
    z = ComplexF64(_lrfep_ldexp(alpha_scaled * nrm2, -shift))
    if real(z) < -0.5
        # Recover the parallel coefficient before subtracting it from V.
        # Rounded dots alone can leave a residual larger than exp(z) * V.
        norm_hi, norm_lo = _lrfep_compensated_norm2(p, scale, shift)
        coeff = exp(ComplexF64(_lrfep_ldexp(alpha_scaled * norm_hi, -shift)))
        @inbounds for j in axes(V, 2)
            projection = _lrfep_compensated_projection(V, j, p, scale, shift, norm_hi, norm_lo)
            a = coeff * projection
            @simd for i in axes(V, 1)
                u = _lrfep_scaled_pivot(p[i], scale, shift)
                V[i, j] = (V[i, j] - u * projection) + u * a
            end
        end
        return nothing
    end
    return _lrfep_apply_rank1_projection!(V, p, nrm2, scale, shift, z)
end

@inline function _lrfep_apply_rank1_projection!(V, p, nrm2, scale, shift, z)
    coeff = expm1(z) * inv(nrm2)
    M, K = size(V)
    @inbounds for j in 1:K
        pr = 0.0; pi_ = 0.0
        @simd for i in 1:M
            pv = _lrfep_scaled_pivot(p[i], scale, shift)
            vij = V[i, j]
            pr += pv * real(vij)
            pi_ += pv * imag(vij)
        end
        a = coeff * ComplexF64(pr, pi_)
        @simd for i in 1:M
            u = _lrfep_scaled_pivot(p[i], scale, shift)
            V[i, j] += u * a
        end
    end
    return nothing
end

@inline function _apply_rank1_exp_fast!(
    V::Matrix{ComplexF64}, pivots::Matrix{Float64}, mu::Int,
    nrm2::Float64, inv_nrm2::Float64, y_neg::Float64, y_pos::Float64, half_root::Float64
)
    p = view(pivots, :, mu)
    alpha = ComplexF64(half_root * y_neg, half_root * y_pos)
    # Use the cached norm for ordinary updates and scale the pivot before
    # subtracting a large parallel component or handling an extreme norm.
    if floatmin(Float64) <= nrm2 < Inf && isfinite(inv_nrm2) && !iszero(inv_nrm2)
        shift = -(exponent(nrm2) ÷ 2)
        scale = ldexp(1.0, shift)
        z = alpha * nrm2
        if real(z) >= -0.5
            return _lrfep_apply_rank1_projection!(V, p, ldexp(nrm2, 2shift), scale, shift, z)
        end
    end
    return _lrfep_apply_rank1_projection!(V, p, alpha)
end

function _lrfep_mul_real_complex!(C::Matrix{ComplexF64}, A::Matrix{Float64}, B::Matrix{ComplexF64})
    M, K = size(B)
    fill!(C, zero(ComplexF64))
    @inbounds for col in 1:K
        for p in 1:M
            b = B[p, col]
            @simd for row in 1:M
                C[row, col] += A[row, p] * b
            end
        end
    end
    return C
end

function _lrfep_halfstep_real!(V::Matrix{ComplexF64}, H_real::Matrix{Float64}, shell, ws)
    _lrfep_apply_shell!(V, shell, ws)
    _lrfep_mul_real_complex!(ws.dense, H_real, V)
    copyto!(V, ws.dense)
    _lrfep_apply_shell!(V, shell, ws)
    return nothing
end

function _lrfep_slice_fast!(
    V::Matrix{ComplexF64}, H_real::Matrix{Float64},
    pivots::Matrix{Float64}, nrm2s::Vector{Float64}, inv_nrm2s::Vector{Float64}, R_eff::Int,
    Y_pos::Vector{Float64}, Y_neg::Vector{Float64}, half_root::Float64, shell, ws::OrbitalLRFEPWorkspace
)
    _lrfep_halfstep_real!(V, H_real, shell, ws)
    @inbounds for mu in 1:R_eff
        _apply_rank1_exp_fast!(V, pivots, mu, nrm2s[mu], inv_nrm2s[mu], Y_neg[mu], Y_pos[mu], half_root)
    end
    @inbounds for mu in R_eff:-1:1
        _apply_rank1_exp_fast!(V, pivots, mu, nrm2s[mu], inv_nrm2s[mu], Y_neg[mu], Y_pos[mu], half_root)
    end
    _lrfep_halfstep_real!(V, H_real, shell, ws)
    return V
end

function _lrfep_shell_step(factor, tau)
    Q, shell = factor.shell_Q, factor.shell_M
    (Q === nothing || isempty(Q)) && return nothing
    eig = eigen(Symmetric(shell))
    delta = eig.vectors * Diagonal(expm1.((-tau / 4) .* eig.values)) * transpose(eig.vectors)
    return ComplexF64.(Q), ComplexF64.(delta)
end

_lrfep_apply_shell!(V, ::Nothing, ws) = nothing
function _lrfep_apply_shell!(V, shell::AbstractMatrix, ws)
    mul!(ws.dense, shell, V)
    copyto!(V, ws.dense)
    return nothing
end

function _lrfep_apply_shell!(V, shell, ws)
    Q, delta = shell
    rows = 1:size(Q, 2)
    A, B = view(ws.shell_in, rows, :), view(ws.shell_out, rows, :)
    mul!(A, adjoint(Q), V)
    mul!(B, delta, A)
    mul!(V, Q, B, 1.0, 1.0)
    return nothing
end

function _lrfep_halfstep!(V, H, shell, ws)
    _lrfep_apply_shell!(V, shell, ws)
    mul!(ws.dense, H, V)
    copyto!(V, ws.dense)
    _lrfep_apply_shell!(V, shell, ws)
    return nothing
end

function _lrfep_slice!(V, H, factor, Y_pos, Y_neg, half_root, shell, ws)
    _lrfep_halfstep!(V, H, shell, ws)
    for indices in (1:factor.R_eff, factor.R_eff:-1:1)
        for μ in indices
            alpha = half_root * ComplexF64(Y_neg[μ], Y_pos[μ])
            apply_rank1_exponential!(V, view(factor.pivots, :, μ), alpha, ws.projection)
        end
    end
    _lrfep_halfstep!(V, H, shell, ws)
    return V
end

"""
    apply_rank1_palindromic_slice!(V, H1_half, factor, Y_pos, Y_neg, tau; ws=nothing)

Apply the supplied one-body half-step on both sides of the rank-one palindrome.
With shell dressing, each half-step is `D*H1_half*D`, where
`D = exp(-tau * Q_L*M_L*Q_L' / 4)`.
"""
function apply_rank1_palindromic_slice!(V::AbstractMatrix{ComplexF64}, H1_half,
    factor::OrbitalLRFEPFactor, Y_pos, Y_neg, tau::Real; ws=nothing)
    M, k = size(V)
    M == factor.M && size(H1_half) == (M, M) ||
        throw(DimensionMismatch("incompatible orbital matrix dimensions"))
    length(Y_pos) == length(Y_neg) == factor.R_eff ||
        throw(DimensionMismatch("expected one field value of each sign per rank-one channel"))
    tau_f = _lrfep_nonnegative(tau, "tau")
    work = ws === nothing ? OrbitalLRFEPWorkspace(M, k, factor.R_eff) : ws
    return _lrfep_slice!(V, H1_half, factor, Y_pos, Y_neg, sqrt(tau_f) / 2,
        _lrfep_shell_step(factor, tau_f), work)
end

"""Return the coefficients `[e₀, …, e_M]` of `det(I + z*U)` by Hessenberg similarity."""
function lrfep_hessenberg_elem_sym(U::AbstractMatrix{<:Number})
    M, columns = size(U)
    M == columns || throw(DimensionMismatch("orbital propagator must be square"))
    if _lrfep_wide_coefficients(U)
        return _lrfep_wide_hessenberg(e -> ComplexF64.(e), U)
    end
    return _lrfep_hessenberg_coefficients(U, Float64)
end

function _lrfep_hessenberg_coefficients(U, ::Type{T}) where {T}
    M = size(U, 1)
    A = Matrix{Complex{T}}(undef, M, M)
    v = Vector{Complex{T}}(undef, M)
    w = Vector{Complex{T}}(undef, M)
    f = Matrix{Complex{T}}(undef, M + 1, M + 1)
    e_out = Vector{Complex{T}}(undef, M + 1)
    _lrfep_hessenberg_elem_sym!(e_out, A, v, w, f, U)
    return e_out
end

# Leave room for degree-M products and for the product of two coefficients.
# Reserve a wide exponent range for tiny nonzero entries on ill-scaled inputs.
function _lrfep_wide_coefficients(U, degree=size(U, 1))
    limit = exp(600.0 / max(1, degree))
    min_a, max_a = Inf, 0.0
    for entry in U
        a = max(abs(float(real(entry))), abs(float(imag(entry))))
        isfinite(a) || return true
        iszero(a) && continue
        min_a, max_a = min(min_a, a), max(max_a, a)
    end
    short_product = min(size(U, 1), degree) - 1
    return max_a > limit || min_a < 1e-50 || (degree >= 20 && min_a < inv(limit)) ||
        max_a / min_a > 1e100 || (min_a < 1e-20 && short_product * log(min_a) < -680.0)
end

function _lrfep_balance!(A)
    M = size(A, 1)
    # Osborne balancing by powers of two. Work at wide exponent range so
    # neither the similarity nor the coefficient recurrence clips entries.
    for _ in 1:M
        changed = false
        for i in 1:M
            row = sum(j -> j == i ? zero(BigFloat) : abs(A[i, j]), 1:M)
            col = sum(j -> j == i ? zero(BigFloat) : abs(A[j, i]), 1:M)
            (iszero(row) || iszero(col) || !isfinite(row + col)) && continue
            shift = (exponent(row) - exponent(col)) ÷ 2
            iszero(shift) && continue
            ldexp(row, -shift) + ldexp(col, shift) < 0.95 * (row + col) || continue
            scale = ldexp(one(BigFloat), shift)
            for j in 1:M
                j == i && continue
                A[i, j] /= scale
                A[j, i] *= scale
            end
            changed = true
        end
        changed || break
    end
    return A
end

const _LRFEP_HESSENBERG_PRECISION_LOCK = ReentrantLock()

function _lrfep_with_precision(f, bits)
    @static if VERSION >= v"1.12"
        return setprecision(f, BigFloat, bits)
    else
        # Older Julia uses process-wide precision during setprecision.
        return lock(_LRFEP_HESSENBERG_PRECISION_LOCK) do
            setprecision(f, BigFloat, bits)
        end
    end
end

function _lrfep_wide_hessenberg(f, U)
    A = Matrix{Complex{BigFloat}}(U)
    lo, hi = 0, 0
    for entry in A, value in (real(entry), imag(entry))
        (iszero(value) || !isfinite(value)) && continue
        exp2 = exponent(value)
        lo, hi = min(lo, exp2), max(hi, exp2)
    end
    # Products in one coefficient can differ by this many bits. Keep the
    # low-order terms through cancellations before converting to Float64.
    bits = max(precision(BigFloat), 64 + size(A, 1) * (hi - lo + 53))
    return _lrfep_with_precision(bits) do
        f(_lrfep_hessenberg_coefficients(_lrfep_balance!(A), BigFloat))
    end
end

function _lrfep_hessenberg_elem_sym!(
    e_out::Vector{Complex{T}}, A::Matrix{Complex{T}}, v::Vector{Complex{T}},
    w::Vector{Complex{T}}, f::Matrix{Complex{T}}, U::AbstractMatrix{<:Number}
) where {T}
    M = size(U, 1)
    M == 0 && (e_out[1] = one(Complex{T}); return e_out)
    copyto!(A, U)
    @inbounds for k in 1:(M - 2)
        m_len = M - k
        sigma = zero(T)
        for i in 2:m_len
            sigma = hypot(sigma, abs(A[k + i, k]))
        end
        iszero(sigma) && continue
        x1 = A[k + 1, k]
        ax1 = abs(x1)
        normx = hypot(ax1, sigma)
        phase = iszero(ax1) ? one(Complex{T}) : complex(real(x1) / ax1, imag(x1) / ax1)
        tau = 1 + ax1 / normx
        v[1] = one(Complex{T})
        for i in 2:m_len
            x = A[k + i, k]
            v[i] = complex(real(x) / normx, imag(x) / normx) * (conj(phase) / tau)
        end
        A[k + 1, k] = -phase * normx
        for i in 2:m_len
            A[k + i, k] = zero(Complex{T})
        end
        # Left similarity: A[(k+1):M, (k+1):M] -= tau * v * (v' * A[(k+1):M, (k+1):M])
        for j in (k + 1):M
            dot_vx = A[k + 1, j]
            for i in 2:m_len
                dot_vx += conj(v[i]) * A[k + i, j]
            end
            sc = tau * dot_vx
            A[k + 1, j] -= sc
            for i in 2:m_len
                A[k + i, j] -= sc * v[i]
            end
        end
        # Right similarity: A[1:M, (k+1):M] -= (tau * A[1:M, (k+1):M] * v) * v'
        for r in 1:M
            w[r] = A[r, k + 1]
        end
        for i in 2:m_len
            vi = v[i]
            ci = k + i
            @simd for r in 1:M
                w[r] += A[r, ci] * vi
            end
        end
        for i in 1:m_len
            tv = tau * conj(v[i])
            ci = k + i
            @simd for r in 1:M
                A[r, ci] -= w[r] * tv
            end
        end
    end

    fill!(f, zero(Complex{T}))
    f[1, 1] = one(Complex{T})
    @inbounds for k in 1:M
        akk = A[k, k]
        for i in 1:k
            term = f[i, k]
            f[i, k + 1] -= akk * term
            f[i + 1, k + 1] += term
        end
        product = one(Complex{T})
        for j in (k - 1):-1:1
            product *= A[j + 1, j]
            a = A[j, k] * product
            for i in 1:j
                f[i, k + 1] -= a * f[i, j]
            end
        end
    end
    @inbounds for j in 0:M
        val = f[M + 1 - j, M + 1]
        e_out[j + 1] = isodd(j) ? -val : val
    end
    # e₁ is the trace. Sum the original diagonal with compensation to
    # retain terms that would disappear in the Hessenberg recurrence.
    re_hi = re_lo = im_hi = im_lo = zero(T)
    @inbounds for i in 1:M
        entry = U[i, i]
        re_hi, re_error = _lrfep_two_sum(re_hi, T(real(entry)))
        im_hi, im_error = _lrfep_two_sum(im_hi, T(imag(entry)))
        re_lo += re_error
        im_lo += im_error
    end
    e_out[2] = complex(re_hi + re_lo, im_hi + im_lo)
    return e_out
end

function _lrfep_sector_trace_fast!(
    e_out::Vector{ComplexF64}, A::Matrix{ComplexF64}, v::Vector{ComplexF64},
    w::Vector{ComplexF64}, f::Matrix{ComplexF64}, U::AbstractMatrix{<:Number},
    n_up::Int, n_dn::Int
)
    _lrfep_hessenberg_elem_sym!(e_out, A, v, w, f, U)
    return @inbounds e_out[n_up + 1] * e_out[n_dn + 1]
end

_lrfep_e(e, j) = 0 <= j < length(e) ? e[j + 1] : zero(eltype(e))

function _lrfep_spin_weights(e, n)
    mz0 = _lrfep_e(e, n)^2
    mz1 = _lrfep_e(e, n + 1) * _lrfep_e(e, n - 1)
    mz2 = _lrfep_e(e, n + 2) * _lrfep_e(e, n - 2)
    return (; e, Z_S0=mz0 - mz1, Z_T_mz1=mz1 - mz2, Z_T=3 * (mz1 - mz2))
end

"""Fieldwise singlet and triplet traces for a spin-independent orbital propagator."""
function lrfep_hessenberg_spin_traces(U::AbstractMatrix{<:Number}, N_even::Int)
    M, columns = size(U)
    n = _lrfep_spin_count(M, N_even)
    M == columns || throw(DimensionMismatch("orbital propagator must be square"))
    if _lrfep_wide_coefficients(U, max(M, 2n + 2))
        return _lrfep_wide_hessenberg(U) do e
            weights = _lrfep_spin_weights(e, n)
            return (; e=ComplexF64.(e), Z_S0=ComplexF64(weights.Z_S0),
                Z_T_mz1=ComplexF64(weights.Z_T_mz1), Z_T=ComplexF64(weights.Z_T))
        end
    end
    return _lrfep_spin_weights(_lrfep_hessenberg_coefficients(U, Float64), n)
end

function _lrfep_spin_count(M, N_even)
    iseven(N_even) && 0 <= N_even ÷ 2 <= M ||
        throw(ArgumentError("require an even particle count between 0 and 2M"))
    return N_even ÷ 2
end

"""Fieldwise trace in the fixed `(n_up, n_dn)` sector."""
function lrfep_sector_trace(U::AbstractMatrix{<:Number}, n_up::Int, n_dn::Int)
    M, columns = size(U)
    M == columns || throw(DimensionMismatch("orbital propagator must be square"))
    (0 <= n_up <= M && 0 <= n_dn <= M) || return zero(ComplexF64)
    if _lrfep_wide_coefficients(U, max(M, n_up + n_dn))
        return _lrfep_wide_hessenberg(e -> ComplexF64(e[n_up + 1] * e[n_dn + 1]), U)
    end
    e = _lrfep_hessenberg_coefficients(U, Float64)
    return e[n_up + 1] * e[n_dn + 1]
end

function _lrfep_onebody_step_real(eig, tau)
    centered = eig.values .- first(eig.values)
    return eig.vectors * Diagonal(exp.((-tau / 2) .* centered)) * transpose(eig.vectors)
end

function _lrfep_onebody_step(eig, tau)
    return ComplexF64.(_lrfep_onebody_step_real(eig, tau))
end

const _LRFEP_UDV_THRESHOLD = 20.0
# Limit the conditioning of each operator applied before the next QR.
const _LRFEP_UDV_BLOCK_SPREAD = 8.0

function _lrfep_udv_energy_span(eig, factor)
    span = last(eig.values) - first(eig.values)
    if factor.shell_M !== nothing && !isempty(factor.shell_M)
        shell = eigvals(Symmetric(factor.shell_M))
        lo, hi = extrema(shell)
        span += max(0.0, hi) - min(0.0, lo)
    end
    return span
end

_lrfep_needs_udv(eig, beta, factor) = beta * _lrfep_udv_energy_span(eig, factor) > _LRFEP_UDV_THRESHOLD

function _lrfep_udv_refine_eigenvalues(H, eig)
    # Rayleigh quotients suppress the first-order effect of eigensolver
    # errors on the Boltzmann exponents. Retain the orthonormal eigenbasis.
    applied = Symmetric(H) * eig.vectors
    values = map(eachindex(eig.values)) do j
        basis = view(eig.vectors, :, j)
        dot(basis, view(applied, :, j)) / dot(basis, basis)
    end
    order = sortperm(values)
    return (; values=values[order], vectors=eig.vectors[:, order])
end

mutable struct _LRFEPUDV
    Q::Matrix{ComplexF64}
    log_d::Vector{Float64}
    T::Matrix{Complex{BigFloat}}
    Q_wide::Union{Nothing,Matrix{Complex{BigFloat}}}
end

function _lrfep_udv_init(M, k=M)
    return _LRFEPUDV(Matrix{ComplexF64}(I, M, k), zeros(k), Matrix{Complex{BigFloat}}(I, k, k), nothing)
end

function _lrfep_udv_reset!(state::_LRFEPUDV)
    fill!(state.Q, 0)
    fill!(state.log_d, 0)
    fill!(state.T, 0)
    state.Q_wide = nothing
    for j in eachindex(state.log_d)
        state.Q[j, j] = state.T[j, j] = 1
    end
    return state
end

# Factor (B*Q)*D after B has already acted on Q. Apply the Householder
# reflectors to unscaled columns and include log(D) in the pivot scores.
# With column permutation p, R*D[p] = D_new*R_scaled; R_scaled is stored
# in the original column order, so its product with T absorbs p as well.
function _lrfep_udv_qr!(state::_LRFEPUDV)
    Q, log_d = state.Q, state.log_d
    isempty(log_d) && return state
    lo, hi = _lrfep_component_exponents(Q)
    entry_span = hi - lo
    wide = entry_span > 265 || maximum(log_d) - minimum(log_d) > 100.0
    bits = max(256, maximum(_lrfep_complex_precision, state.T))
    entry_span > 265 && (bits = max(bits, 64 + size(Q, 2) * (entry_span + 53)))
    return _lrfep_with_precision(bits) do
        work = wide ? Matrix{Complex{BigFloat}}(Q) : Q
        _lrfep_udv_qr_reflect!(state, work)
    end
end

function _lrfep_component_exponents(A)
    lo, hi = typemax(Int), typemin(Int)
    for entry in A, value in (real(entry), imag(entry))
        (iszero(value) || !isfinite(value)) && continue
        exp2 = exponent(value)
        lo, hi = min(lo, exp2), max(hi, exp2)
    end
    return lo <= hi ? (lo, hi) : (0, 0)
end

function _lrfep_udv_qr_reflect!(state, Q::Matrix{Complex{F}}) where {F}
    log_d, T = state.log_d, state.T
    M, k = size(Q)
    p = collect(1:k)
    log_next = similar(log_d)
    R_scaled = zeros(Complex{BigFloat}, k, k)
    taus = zeros(F, k)
    swaps = zeros(Int, k)
    for i in 1:k
        rows = i:M
        best, pivot_norm, score = i, zero(F), F(-Inf)
        for j in i:k
            candidate_norm = norm(view(Q, rows, p[j]))
            candidate_score = F(log_d[p[j]]) + log(candidate_norm)
            if candidate_score > score
                best, pivot_norm, score = j, candidate_norm, candidate_score
            end
        end
        isfinite(score) || throw(OverflowError("stabilized orbital factor became singular or nonfinite"))
        p[i], p[best] = p[best], p[i]
        reflector = view(Q, rows, p[i])
        leading = reflector[1]
        phase = iszero(leading) ? one(leading) : sign(leading)
        tail = view(reflector, 2:length(reflector))
        if all(iszero, tail)
            # The column already has its final direction.
        elseif iszero(leading) && count(!iszero, tail) == 1
            # An exact swap avoids leaving a roundoff component in row i.
            swap = findfirst(!iszero, tail) + 1
            swaps[i] = swap
            phase = sign(reflector[swap])
        else
            tau = 1 + abs(leading) / pivot_norm
            tail ./= pivot_norm
            tail ./= tau
            tail .*= conj(phase)
            reflector[1] = 1
            taus[i] = tau
            phase = -phase
        end
        log_next[i] = score
        # The stored log scale is rounded, so use it consistently for the
        # diagonal and off-diagonal entries of the triangular factor.
        R_scaled[i, p[i]] = F === BigFloat ? phase * exp(score - BigFloat(log_next[i])) : phase
        for j in (i + 1):k
            col = p[j]
            column = view(Q, rows, col)
            _lrfep_udv_reflect!(column, reflector, taus[i], swaps[i])
            entry = column[1]
            if !iszero(entry)
                scale = exp(BigFloat(log_d[col]) - BigFloat(log_next[i]))
                R_scaled[i, col] = Complex{BigFloat}(entry) * scale
            end
        end
    end
    Q_next = Matrix{Complex{F}}(I, M, k)
    for i in k:-1:1
        rows = i:M
        reflector = view(Q, rows, p[i])
        for j in i:k
            column = view(Q_next, rows, j)
            _lrfep_udv_reflect!(column, reflector, taus[i], swaps[i])
        end
    end
    copyto!(state.Q, Q_next)
    state.Q_wide = F === BigFloat ? Q_next : nothing
    copyto!(log_d, log_next)
    copyto!(T, R_scaled * T)
    return state
end

@inline function _lrfep_udv_reflect!(column, reflector, tau, swap)
    if !iszero(swap)
        column[1], column[swap] = column[swap], column[1]
    elseif !iszero(tau)
        axpy!(-tau * dot(reflector, column), reflector, column)
    end
    return nothing
end

function _lrfep_udv_blocks(spread)
    isfinite(spread) || throw(OverflowError("nonfinite orbital slice spread"))
    return max(1, ceil(Int, spread / _LRFEP_UDV_BLOCK_SPREAD))
end

function _lrfep_udv_commuting_basis(factor, eig)
    basis = eig.vectors
    pivots = transpose(basis) * factor.pivots
    # Inside a degenerate one-body eigenspace the basis can follow the
    # commuting field projectors. Keep those projectors exactly diagonal.
    if first(eig.values) != last(eig.values) ||
            (factor.shell_Q !== nothing && !isempty(factor.shell_Q)) ||
            all(p -> count(!iszero, p) <= 1, eachcol(pivots))
        return basis, pivots
    end
    M, R = size(pivots)
    directions = zeros(M, min(M, R))
    diagonal_pivots = zeros(M, R)
    used = 0
    tol = 8 * eps(Float64) * M
    for mu in 1:R
        pivot = view(pivots, :, mu)
        scale = norm(pivot)
        iszero(scale) && continue
        direction = pivot ./ scale
        row = 0
        for j in 1:used
            previous = view(directions, :, j)
            overlap = dot(previous, direction)
            if all(i -> isapprox(direction[i], overlap * previous[i]; rtol=tol), 1:M)
                row = j
                break
            end
            # A genuinely small overlap can matter in a very long or strong
            # field. Allow only cancellation at the arithmetic error scale.
            abs(overlap) <= tol * sum(i -> abs(previous[i] * direction[i]), 1:M) ||
                return basis, pivots
        end
        if iszero(row)
            used < size(directions, 2) || return basis, pivots
            used += 1
            directions[:, used] = direction
            row = used
        end
        diagonal_pivots[row, mu] = scale
    end
    iszero(used) && return basis, pivots
    frame = qr(view(directions, :, 1:used)).Q * Matrix{Float64}(I, M, M)
    return basis * frame, diagonal_pivots
end

function _lrfep_accumulate_real_spread(spread, norms, fields, half_root)
    @inbounds for mu in eachindex(norms, fields)
        nrm2 = norms[mu]
        iszero(nrm2) && continue
        exponent = (half_root * abs(fields[mu])) * nrm2
        exponent > _LRFEP_UDV_BLOCK_SPREAD && return Inf
        spread += 2 * exponent
    end
    return spread
end

function _lrfep_udv_step(factor, eig, tau)
    body_logs = (-tau / 2) .* (eig.values .- first(eig.values))
    body_blocks = _lrfep_udv_blocks(-last(body_logs))
    body = exp.(body_logs ./ body_blocks)
    basis, pivots = _lrfep_udv_commuting_basis(factor, eig)
    pivot_norms = vec(sum(abs2, pivots; dims=1))
    pivot_rows = map(eachcol(pivots)) do p
        count(!iszero, p) == 1 ? findfirst(!iszero, p)::Int : 0
    end
    shell, shell_blocks = nothing, 0
    if factor.shell_Q !== nothing && !isempty(factor.shell_Q)
        eig_shell = eigen(Symmetric(factor.shell_M))
        shell_logs = (-tau / 4) .* eig_shell.values
        lo, hi = extrema(shell_logs)
        shell_blocks = _lrfep_udv_blocks(max(0.0, hi) - min(0.0, lo))
        shell_basis = (transpose(basis) * factor.shell_Q) * eig_shell.vectors
        shell = (ComplexF64.(shell_basis), Diagonal(ComplexF64.(expm1.(shell_logs ./ shell_blocks))))
    end
    return (; body, body_blocks, basis, pivots, pivot_norms, pivot_rows, shell, shell_blocks, half_root=sqrt(tau) / 2)
end

function _lrfep_udv_shell!(state, step, ws)
    for _ in 1:step.shell_blocks
        _lrfep_apply_shell!(state.Q, step.shell, ws)
        _lrfep_udv_qr!(state)
    end
    return nothing
end

function _lrfep_udv_halfstep!(state, step, ws)
    _lrfep_udv_shell!(state, step, ws)
    for _ in 1:step.body_blocks
        state.Q .*= step.body
        _lrfep_udv_qr!(state)
    end
    _lrfep_udv_shell!(state, step, ws)
    return nothing
end

function _lrfep_udv_slice!(state::_LRFEPUDV, step, Y_pos, Y_neg, ws)
    _lrfep_udv_halfstep!(state, step, ws)
    R = length(step.pivot_norms)
    spread = 0.0
    for indices in (1:R, R:-1:1), μ in indices
        nrm2 = step.pivot_norms[μ]
        iszero(nrm2) && continue
        alpha = step.half_root * ComplexF64(Y_neg[μ], Y_pos[μ])
        iszero(alpha) && continue
        range = abs(real(alpha)) * nrm2
        blocks = _lrfep_udv_blocks(range)
        row = step.pivot_rows[μ]
        diagonal = row == 0 ? zero(alpha) : exp((alpha * nrm2) / blocks)
        for _ in 1:blocks
            if spread + range / blocks > _LRFEP_UDV_BLOCK_SPREAD
                _lrfep_udv_qr!(state)
                spread = 0.0
            end
            if row == 0
                apply_rank1_exponential!(state.Q, view(step.pivots, :, μ), alpha / blocks, ws.projection)
            else
                view(state.Q, row, :) .*= diagonal
            end
            spread += range / blocks
        end
    end
    # The second half-step must start from an orthonormal basis if the
    # real fields used up part of its condition-number budget.
    spread > 0 && _lrfep_udv_qr!(state)
    _lrfep_udv_halfstep!(state, step, ws)
    return state
end

# Return the complex phase and log-magnitude of the k-particle trace.
# At the radius midway between the neighboring log scales, exactly k
# row scales dominate (ties are harmless). With A=T*Q, the Fourier
# samples are det(D_big^-1 + ω D_small A) times prod(D_big). The positive
# and negative exponentials below both have arguments <= 0.
function _lrfep_udv_elem_sym_log(state::_LRFEPUDV, k::Int)
    phase, offset, _ = _lrfep_udv_elem_sym_log_with_fallback(state, k)
    return phase, offset
end

function _lrfep_udv_elem_sym_log_with_fallback(state::_LRFEPUDV, k::Int)
    Q, log_d, T = state.Q, state.log_d, state.T
    M = length(log_d)
    0 <= k <= M || return (0.0 + 0.0im, -Inf, 0)
    k == 0 && return (1.0 + 0.0im, 0.0, 0)
    if k == M
        log_q, phase_q = logabsdet(Q)
        bits = max(256, maximum(_lrfep_complex_precision, T))
        log_t, phase_t = _lrfep_with_precision(() -> logabsdet(T), bits)
        return phase_q * ComplexF64(phase_t), sum(log_d) + log_q + Float64(log_t), 0
    end
    if state.Q_wide !== nothing
        lo, hi = _lrfep_component_exponents(state.Q_wide)
        hi - lo > 265 && return (_lrfep_udv_elem_sym_wide(state, k)..., 1)
    end
    ell = sort(log_d; rev=true)
    log_r = -ell[k] / 2 - ell[k + 1] / 2
    shifted = log_d .+ log_r
    inv_big = exp.(-max.(shifted, 0.0))
    A = _lrfep_with_precision(max(256, maximum(_lrfep_complex_precision, T))) do
        basis = state.Q_wide === nothing ? Matrix{Complex{BigFloat}}(Q) : state.Q_wide
        Matrix{ComplexF64}(exp.(BigFloat.(min.(shifted, 0.0))) .* (T * basis))
    end
    determinant = similar(A)
    phases, logs = Vector{ComplexF64}(undef, M + 1), Vector{Float64}(undef, M + 1)
    for j in 0:M
        theta = 2j / (M + 1)
        determinant .= cispi(theta) .* A
        for i in 1:M
            determinant[i, i] += inv_big[i]
        end
        logs[j + 1], phase = logabsdet(determinant)
        phases[j + 1] = phase * cispi(-k * theta)
    end
    log_max = maximum(logs)
    log_max == -Inf && return (_lrfep_udv_elem_sym_wide(state, k)..., 1)
    weights = exp.(logs .- log_max)
    coefficient_sum = sum(phases .* weights)
    abs(coefficient_sum) < 1e-4 * sum(weights) && return (_lrfep_udv_elem_sym_wide(state, k)..., 1)
    # prod(D_big)/r^k = prod of the k largest D entries.
    return sign(coefficient_sum), log(abs(coefficient_sum)) - log(M + 1) + log_max + sum(view(ell, 1:k)), 0
end

_lrfep_complex_precision(z::Complex{BigFloat}) = max(precision(real(z)), precision(imag(z)))

function _lrfep_udv_elem_sym_wide(state, k)
    Q, log_d, T = something(state.Q_wide, state.Q), state.log_d, state.T
    lo, hi = extrema(log_d)
    center = lo / 2 + hi / 2
    offset_bits = ceil(Int, (hi - lo) / log(2.0))
    t_lo, t_hi = _lrfep_component_exponents(T)
    q_lo, q_hi = _lrfep_component_exponents(Q)
    bits = max(256, maximum(_lrfep_complex_precision, T),
        64 + length(log_d) * (offset_bits + (t_hi - t_lo) + (q_hi - q_lo) + 53))
    return _lrfep_with_precision(bits) do
        scales = exp.(BigFloat.(log_d) .- BigFloat(center))
        U = scales .* (T * Matrix{Complex{BigFloat}}(Q))
        coefficient = _lrfep_hessenberg_coefficients(_lrfep_balance!(U), BigFloat)[k + 1]
        iszero(coefficient) && return (0.0 + 0.0im, -Inf)
        return ComplexF64(sign(coefficient)), Float64(log(abs(coefficient)) + k * BigFloat(center))
    end
end
