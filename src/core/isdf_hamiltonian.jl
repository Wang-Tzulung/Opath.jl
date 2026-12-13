"""
    ISDFHamiltonian(h, weights, factors; E_nn=0.0)

Construct an orbital Hamiltonian from real symmetric one-body and interaction
matrices. The constructor copies its inputs to Float64 storage. Each signed
weight multiplies one factor pair. Pass an unshifted h and put nuclear or
frozen-core constants in E_nn. Existing factorization metadata can instead
be supplied with the eight-field constructor.

Real orbital Hamiltonian in an orthonormal basis. The unshifted one-body
matrix is `H1`, the scalar offset is `E_nn`, and the chemists' two-electron
integrals are `(pq|rs) = sum(k -> lambdas[k] * L_ops[k][p,q] * L_ops[k][r,s], eachindex(lambdas))`.
"""
struct ISDFHamiltonian
    M::Int
    H1::Matrix{Float64}
    lambdas::Vector{Float64}
    L_ops::Vector{Matrix{Float64}}
    E_nn::Float64
    pivots::Vector{Int}
    max_prod_rel_err::Float64
    M_aux::Int
end

function ISDFHamiltonian(h::AbstractMatrix{<:Real}, weights::AbstractVector{<:Real},
                         factors::AbstractVector{<:AbstractMatrix{<:Real}}; E_nn::Real=0.0)
    m = size(h, 1)
    m > 0 && size(h, 2) == m || throw(ArgumentError("h must be nonempty and square"))
    h1 = Matrix{Float64}(h)
    all(isfinite, h1) && issymmetric(h1) ||
        throw(ArgumentError("h must be finite and symmetric"))
    offset = Float64(E_nn)
    isfinite(offset) || throw(ArgumentError("E_nn must be finite"))
    modes = Matrix{Float64}[Matrix{Float64}(L) for L in factors]
    ham = ISDFHamiltonian(m, h1, Vector{Float64}(weights), modes, offset, Int[], 0.0, length(modes))
    _validate_isdf_factors(ham)
    return ham
end

@inline function _isdf_symmetric_average(a::Float64, b::Float64)
    total = a + b
    return isfinite(total) ? 0.5 * total : 0.5 * a + 0.5 * b
end

function _isdf_symmetrize!(A::Matrix{Float64}, sign::Float64=1.0)
    @inbounds for j in axes(A, 2), i in 1:j
        v = sign * _isdf_symmetric_average(A[i, j], A[j, i])
        A[i, j] = v
        A[j, i] = v
    end
    return A
end

@noinline function _isdf_eri_wide(ham::ISDFHamiltonian, p::Int, q::Int, r::Int, s::Int)
    low, high = typemax(Int), typemin(Int)
    @inbounds for k in eachindex(ham.lambdas)
        L = ham.L_ops[k]
        a, b, c = ham.lambdas[k], L[p, q], L[r, s]
        isfinite(a) && isfinite(b) && isfinite(c) || continue
        (iszero(a) || iszero(b) || iszero(c)) && continue
        scale = last(frexp(a)) + last(frexp(b)) + last(frexp(c))
        low, high = min(low, scale), max(high, scale)
    end
    # Each normalized product has at most 3 * 53 significand bits. Retain
    # widely separated products and the carry bits of their sum as well.
    bits = 256
    if low <= high
        carry_bits = 8 * sizeof(Int) - leading_zeros(length(ham.lambdas))
        bits = max(bits, 3 * 53 + (high - low) + carry_bits)
    end
    return _lrfep_with_precision(bits) do
        acc = zero(BigFloat)
        @inbounds for k in eachindex(ham.lambdas)
            L = ham.L_ops[k]
            acc += BigFloat(ham.lambdas[k]) * BigFloat(L[p, q]) * BigFloat(L[r, s])
        end
        Float64(acc)
    end
end

"""
    isdf_eri(ham::ISDFHamiltonian, p::Int, q::Int, r::Int, s::Int) -> Float64

Evaluate the physicist-indexed chemist-pair two-electron integral `(pq|rs)` represented by
`sum_k lambdas[k] * L_ops[k][p,q] * L_ops[k][r,s]`, using extended precision if needed.
"""
@inline function isdf_eri(ham::ISDFHamiltonian, p::Int, q::Int, r::Int, s::Int)::Float64
    acc = abs_sum = 0.0
    @inbounds for k in eachindex(ham.lambdas)
        L = ham.L_ops[k]
        a, b, c = ham.lambdas[k], L[p, q], L[r, s]
        partial = a * b
        term = partial * c
        if !isfinite(term) || (min(abs(partial), abs(term)) < floatmin(Float64) &&
                !iszero(a) && !iszero(b) && !iszero(c))
            return _isdf_eri_wide(ham, p, q, r, s)
        end
        acc += term
        abs_sum += abs(term)
    end
    if !isfinite(abs_sum) || abs(acc) < 1.0e-8 * abs_sum
        return _isdf_eri_wide(ham, p, q, r, s)
    end
    return acc
end
