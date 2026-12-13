@inline _erf_real(x::Float64) = ccall((:erf, Base.Math.libm), Float64, (Float64,), x)
@inline _erf_real(x::Float32) = Float32(_erf_real(Float64(x)))
function _erf_real(x::T) where {T<:AbstractFloat}
    x < zero(T) && return -_erf_real(-x)
    x == zero(T) && return zero(T)
    if x <= T(6)
        two_x2 = T(2) * x * x
        term = x
        acc = term
        for n in 1:400
            term *= two_x2 / T(2 * n + 1)
            acc += term
            abs(term) <= eps(T) * abs(acc) && break
        end
        return (T(2) / sqrt(T(π))) * exp(-x * x) * acc
    end
    # Modified Lentz continued fraction for erfc(x) when x > 6
    tiny = floatmin(T) * T(1e6)
    b = x
    c = x
    d = zero(T)
    f = x
    for n in 1:200
        a = T(n) / T(2)
        d = b + a * d
        abs(d) < tiny && (d = tiny)
        c = b + a / c
        abs(c) < tiny && (c = tiny)
        d = one(T) / d
        delta = c * d
        f *= delta
        abs(delta - one(T)) <= eps(T) && break
    end
    erfc_val = exp(-x * x) / (sqrt(T(π)) * f)
    return one(T) - erfc_val
end

@inline _erfc64(x::Float64) = ccall((:erfc, Base.Math.libm), Float64, (Float64,), x)

"""
    check_permutation(perm, N::Int)

Validate that `perm` is a bijection on `1:N`. Throws `ArgumentError` otherwise.
"""
function check_permutation(perm::AbstractVector{Int}, N::Int)
    length(perm) == N || throw(ArgumentError("permutation length $(length(perm)) != N=$N"))
    if N <= 64
        mask = zero(UInt64)
        @inbounds for p in perm
            (1 <= p <= N) || throw(ArgumentError("permutation entry $p out of 1:$N"))
            bit = UInt64(1) << (p - 1)
            (mask & bit) != 0 && throw(ArgumentError("duplicate entry $p in permutation"))
            mask |= bit
        end
        return nothing
    end
    seen = falses(N)
    @inbounds for p in perm
        (1 <= p <= N) || throw(ArgumentError("permutation entry $p out of 1:$N"))
        seen[p] && throw(ArgumentError("duplicate entry $p in permutation"))
        seen[p] = true
    end
    return nothing
end

check_permutation(::Nothing, ::Int) = nothing

"""
    cycle_decomposition(perm::AbstractVector{Int}) -> Vector{Vector{Int}}

Decompose a permutation `perm` on `1:N` into disjoint cycles.
"""
function cycle_decomposition(perm::AbstractVector{Int})
    N = length(perm)
    check_permutation(perm, N)
    visited = falses(N)
    cycles = Vector{Int}[]
    for i in 1:N
        if !visited[i]
            cyc = Int[]
            curr = i
            while !visited[curr]
                visited[curr] = true
                push!(cyc, curr)
                curr = perm[curr]
            end
            push!(cycles, cyc)
        end
    end
    return cycles
end

"""
    permutation_sign(perm::AbstractVector{Int}) -> Int

Return sgn(σ) = (-1)^{N - c(σ)} ∈ {+1, -1}, where c(σ) is the number of disjoint cycles.
"""
function permutation_sign(perm::AbstractVector{Int})
    N = length(perm)
    check_permutation(perm, N)
    if N <= 64
        visited = zero(UInt64)
        n_cycles = 0
        @inbounds for i in 1:N
            bit = UInt64(1) << (i - 1)
            if (visited & bit) == 0
                n_cycles += 1
                curr = i
                cbit = UInt64(1) << (curr - 1)
                while (visited & cbit) == 0
                    visited |= cbit
                    curr = perm[curr]
                    cbit = UInt64(1) << (curr - 1)
                end
            end
        end
        return iseven(N - n_cycles) ? 1 : -1
    end
    cycles = cycle_decomposition(perm)
    parity = N - length(cycles)
    return iseven(parity) ? 1 : -1
end

"""
    all_permutations(N::Int) -> Vector{Vector{Int}}

Return all N! permutations of `1:N` (intended for few-body multi-sector sums, N ≤ 7).
"""
function all_permutations(N::Int)
    N >= 1 || throw(ArgumentError("N must be ≥ 1"))
    N <= 8 || throw(ArgumentError("all_permutations is intended for few-body systems (N ≤ 8)"))
    result = Vector{Int}[]
    arr = collect(1:N)
    function _permute!(k::Int)
        if k == N
            push!(result, copy(arr))
            return
        end
        for i in k:N
            arr[k], arr[i] = arr[i], arr[k]
            _permute!(k + 1)
            arr[k], arr[i] = arr[i], arr[k]
        end
    end
    _permute!(1)
    return result
end

@inline function _r2_stopped_mark(rng, a::Float64, vartheta::Float64)
    kill_probability = vartheta * a
    rand(rng) < kill_probability && return (true, -Inf)
    # At vartheta = 1 a surviving mark carries unit weight, even near a = 1.
    vartheta == 1.0 && return (false, 0.0)
    return (false, log1p(-a) - log1p(-kill_probability))
end

@inline function _random_so3!(Q::Matrix{Float64}, rng::AbstractRNG)
    # Uniform Haar-distributed SO(3) rotation via normalized quaternion
    u1, u2, u3, u4 = randn(rng), randn(rng), randn(rng), randn(rng)
    inv_n = 1.0 / max(sqrt(u1 * u1 + u2 * u2 + u3 * u3 + u4 * u4), 1.0e-12)
    w = u1 * inv_n; x = u2 * inv_n; y = u3 * inv_n; z = u4 * inv_n
    @inbounds begin
        Q[1, 1] = 1.0 - 2.0 * (y * y + z * z)
        Q[1, 2] = 2.0 * (x * y - z * w)
        Q[1, 3] = 2.0 * (x * z + y * w)
        Q[2, 1] = 2.0 * (x * y + z * w)
        Q[2, 2] = 1.0 - 2.0 * (x * x + z * z)
        Q[2, 3] = 2.0 * (y * z - x * w)
        Q[3, 1] = 2.0 * (x * z - y * w)
        Q[3, 2] = 2.0 * (y * z + x * w)
        Q[3, 3] = 1.0 - 2.0 * (x * x + y * y)
    end
    return Q
end

function _lrfep_positive(x::Real, name)
    y = Float64(x)
    isfinite(y) && y > 0 || throw(ArgumentError("$name must be positive and finite"))
    return y
end
