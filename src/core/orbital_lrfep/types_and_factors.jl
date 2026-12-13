using LinearAlgebra: Diagonal, I, axpy!, det, dot, eigen, eigvals, hessenberg, isdiag, logabsdet, mul!, norm, qr, svd, tr
using Random: Xoshiro, rand, randn!
using Statistics: cor, mean, std

"""
Spatial factors for correlated rank-one auxiliary-field propagation.

Column `pivots[:, μ]` defines `pμ*pμ'`. The signed covariance of the channels
is `B_pos*B_pos' - B_neg*B_neg'`. The same spatial factors act in both spin
blocks. `H1_eff` includes the one-body normal-ordering subtraction.
"""
struct OrbitalLRFEPFactor
    M::Int
    R_piv::Int
    R_eff::Int
    H1_raw::Matrix{Float64}
    H1_eff::Matrix{Float64}
    E_nn::Float64
    pivots::Matrix{Float64}
    B_pos::Matrix{Float64}
    B_neg::Matrix{Float64}
    shell_Q::Union{Nothing,Matrix{Float64}}
    shell_M::Union{Nothing,Matrix{Float64}}
end

function _lrfep_nonnegative(value, name)
    x = Float64(value)
    isfinite(x) && x >= 0 || throw(ArgumentError("$name must be finite and nonnegative"))
    return x
end

function _lrfep_finite_energy(value, name)
    energy = Float64(value)
    isfinite(energy) || throw(ArgumentError("$name must be finite"))
    return energy
end

function _lrfep_covariance_factors(K, tol)
    isempty(K) && return zeros(0, 0), zeros(0, 0)
    spectrum = eigen(Symmetric(K))
    cutoff = tol * maximum(abs, spectrum.values)
    positive = findall(>(cutoff), spectrum.values)
    negative = findall(<(-cutoff), spectrum.values)
    B_pos = spectrum.vectors[:, positive] .* transpose(sqrt.(spectrum.values[positive]))
    B_neg = spectrum.vectors[:, negative] .* transpose(sqrt.(-spectrum.values[negative]))
    return B_pos, B_neg
end

function _lrfep_isdf_one_body(H1_orb, M)
    size(H1_orb) == (M, M) || throw(DimensionMismatch("one-body matrix size mismatch"))
    H = Matrix{Float64}(H1_orb)
    all(isfinite, H) || throw(ArgumentError("one-body matrix must be finite"))
    return _isdf_symmetric_average.(H, transpose(H))
end

function _lrfep_fit_pair_factor(P, V, scale, H1, E_nn, tol_chol)
    M, R = size(P)
    if iszero(scale) || iszero(R)
        factor = OrbitalLRFEPFactor(M, R, R, H1, copy(H1), E_nn,
            P, zeros(R, 0), zeros(R, 0), nothing, nothing)
        return (; factor, max_eri_err=scale, rel_eri_err=iszero(scale) ? 0.0 : 1.0)
    end

    pairs, Q, lift = _isdf_pair_frame(P)
    reduced = transpose(Q) * (V * Q)
    # Apply the spectral cutoff in orthonormal pair coordinates. A cutoff on
    # the nonorthogonal pivot core can discard physical modes when pivots nearly coincide.
    pos, neg = _lrfep_covariance_factors(_isdf_symmetric_average.(reduced, transpose(reduced)), tol_chol)
    B_pos, B_neg = lift * pos, lift * neg
    pos_modes, neg_modes = pairs * B_pos, pairs * B_neg
    fitted = pos_modes * transpose(pos_modes) - neg_modes * transpose(neg_modes)
    residual = V - fitted

    # Contract the actual lifted modes before squaring to avoid cancellation
    # in the pivot covariance of a nearly dependent pair frame.
    shift = zeros(M, M)
    for (modes, sign) in ((pos_modes, 1.0), (neg_modes, -1.0)), a in axes(modes, 2)
        mode = reshape(view(modes, :, a), M, M)
        mul!(shift, mode, mode, -sign / 2, 1.0)
    end
    H1_eff = fma.(scale, _isdf_symmetric_average.(shift, transpose(shift)), H1)
    all(isfinite, H1_eff) || throw(ArgumentError("normal-ordered one-body matrix must be finite"))
    B_pos .*= sqrt(scale)
    B_neg .*= sqrt(scale)
    factor = OrbitalLRFEPFactor(M, R, R, H1, H1_eff, E_nn,
        P, B_pos, B_neg, nothing, nothing)
    return (; factor, max_eri_err=maximum(abs, residual) * scale, rel_eri_err=norm(residual) / norm(V))
end

"""
    build_spatial_isdf_lrfep_factor(Phi_grid, weights, H1_orb, E_nn, eri_4d;
                                   rank_max=nothing, tol_piv=1e-6, tol_chol=1e-8)

Fit chemists' ERIs `(ab|cd)` using weighted pair-product pivots on an arbitrary
quadrature grid. Rows of `Phi_grid` are grid points, columns are orbitals, and
`weights` are finite and nonnegative. The default pivot cap is
`min(max(6M, 16), M(M+1)÷2, size(Phi_grid, 1))`.

Return the `factor`, the selected grid row indices `pivots`, the maximum
absolute ERI error `max_eri_err`, and the relative Frobenius error `rel_eri_err`
after the signed spectral cutoff in the fitted pair space.
"""
function build_spatial_isdf_lrfep_factor(
    Phi_grid::AbstractMatrix{<:Real}, weights::AbstractVector{<:Real},
    H1_orb::AbstractMatrix{<:Real}, E_nn::Real, eri_4d::AbstractArray{<:Real,4};
    rank_max::Union{Nothing,Integer}=nothing, tol_piv::Real=1e-6, tol_chol::Real=1e-8
)
    n_grid, M = size(Phi_grid)
    length(weights) == n_grid || throw(DimensionMismatch("grid weight count must match Phi_grid rows"))
    size(eri_4d) == (M, M, M, M) || throw(DimensionMismatch("ERI dimensions must match the orbital count"))
    max_pairs = M * (M + 1) ÷ 2
    cap = Int(min(something(rank_max, max(6 * M, 16)), max_pairs, n_grid))
    cap > 0 || throw(ArgumentError("at least one grid point, orbital and permitted pivot is required"))
    piv_tol = _lrfep_nonnegative(tol_piv, "tol_piv")
    chol_tol = _lrfep_nonnegative(tol_chol, "tol_chol")
    H1 = _lrfep_isdf_one_body(H1_orb, M)
    nuclear = _lrfep_finite_energy(E_nn, "E_nn")

    phi = Matrix{Float64}(Phi_grid)
    w = Vector{Float64}(weights)
    all(isfinite, phi) || throw(ArgumentError("Phi_grid must be finite"))
    all(x -> isfinite(x) && x >= 0, w) || throw(ArgumentError("weights must be finite and nonnegative"))
    active = w .> 0.0
    any(active) || throw(ArgumentError("weighted Phi_grid vanishes on grid"))
    phi_scale = maximum(abs, view(phi, active, :); init=0.0)
    phi_scale > 0 || throw(ArgumentError("weighted Phi_grid vanishes on grid"))
    wmax = maximum(w)
    phi[.!active, :] .= 0.0
    phi ./= phi_scale
    weighted = (sqrt.(sqrt.(w)) ./ sqrt(sqrt(wmax))) .* phi
    weighted_scale = maximum(abs, weighted)
    weighted_scale > 0 || throw(ArgumentError("weighted Phi_grid vanishes on grid"))
    weighted ./= weighted_scale
    pivots = _isdf_pair_pivots(weighted, cap, piv_tol)
    P = permutedims(phi[pivots, :])
    for μ in axes(P, 2)
        p = view(P, :, μ)
        p ./= norm(p)
    end

    eri = Array{Float64,4}(eri_4d)
    all(isfinite, eri) || throw(ArgumentError("ERI tensor must be finite"))
    V = reshape(eri, M^2, M^2)
    scale = maximum(abs, V)
    iszero(scale) || (V ./= scale)
    for axes_order in ((2, 1, 3, 4), (1, 2, 4, 3), (3, 4, 1, 2))
        isapprox(eri, PermutedDimsArray(eri, axes_order); rtol=1e-12, atol=0.0) ||
            throw(ArgumentError("ERI tensor must have chemists' pair symmetries"))
    end
    result = _lrfep_fit_pair_factor(P, V, scale, H1, nuclear, chol_tol)
    return (; result.factor, pivots, result.max_eri_err, result.rel_eri_err)
end

function _lrfep_thc_pencil(modes, M, cap, rng)
    n = size(modes, 2)
    reference = eigen(Symmetric(reshape(modes * randn(rng, n), M, M)))
    cutoff = 1e-11 * maximum(abs, reference.values)
    keep = findall(x -> abs(x) > cutoff, reference.values)
    1 <= length(keep) <= cap || return nothing
    Q = reference.vectors[:, keep]
    second = reshape(modes * randn(rng, n), M, M)
    quotient = (transpose(Q) * second * Q) / Diagonal(reference.values[keep])
    frame = eigen(quotient)
    isreal(frame.vectors) || return nothing
    P = Q * real(frame.vectors)
    for p in eachcol(P)
        p ./= norm(p)
    end
    return P
end

function _lrfep_thc_dictionary(modes, M, cap, rng)
    n_modes = min(size(modes, 2), max(4, cld(4 * cap, M)))
    candidates = Matrix{Float64}(undef, M, M * n_modes + cap)
    weights = zeros(size(candidates, 2))
    for a in 1:n_modes
        eig = eigen(Symmetric(reshape(view(modes, :, a), M, M)))
        slots = ((a - 1) * M + 1):(a * M)
        candidates[:, slots] .= eig.vectors
        weights[slots] .= abs.(eig.values)
    end
    random = view(candidates, :, (M * n_modes + 1):size(candidates, 2))
    randn!(rng, random)
    for p in eachcol(random)
        p ./= norm(p)
    end
    weights[(M * n_modes + 1):end] .= 0.01 * maximum(weights)
    order = qr(_isdf_pair_products(candidates) .* transpose(weights), ColumnNorm()).p
    return candidates[:, order[1:cap]]
end

function _lrfep_thc_full_dictionary(M, active=trues(M * (M + 1) ÷ 2))
    P = zeros(M, count(active))
    column = 0
    for i in 1:M
        active[i] || continue
        column += 1
        P[i, column] = 1
    end
    μ = M
    for j in 2:M, i in 1:(j - 1)
        μ += 1
        active[μ] || continue
        column += 1
        P[i, column] = P[j, column] = inv(sqrt(2.0))
    end
    return P
end

function _lrfep_thc_refine(P, modes, niter, tol_eri)
    M, R = size(P)
    residual_tol = norm(modes) * (tol_eri / 2)
    previous = Inf
    for _ in 1:niter
        pairs, Q, lift = _isdf_pair_frame(P)
        coefficients = lift * (transpose(Q) * modes)
        residual = modes - pairs * coefficients
        err = norm(residual)
        (err <= residual_tol || previous - err <= 32 * eps(Float64) * err) && break
        previous = err
        for μ in 1:R
            weights = view(coefficients, μ, :)
            all(iszero, weights) && continue
            pair = view(pairs, :, μ)
            # Put back this column, optimize its unit vector, then subtract it again.
            BLAS.ger!(1.0, pair, weights, residual)
            update = Symmetric(reshape(residual * weights, M, M))
            p = view(P, :, μ)
            p .= vec(eigen(update, M:M).vectors)
            reshape(pair, M, M) .= p .* transpose(p)
            BLAS.ger!(-1.0, pair, weights, residual)
        end
    end
    return P
end

"""
    build_thc_lrfep_factor(ham; rank=nothing, tol_eri=1e-4, tol_chol=1e-8,
                           max_iter=80, seed=42, max_bytes=128*1024^2)

Fit a shared rank-one orbital dictionary to a real `ISDFHamiltonian` without
a grid. With an automatic rank, increase the pivot count up to `max(8M, 16)`
or the dimension of the symmetric pair space, whichever is smaller. A fixed
`rank` is a pivot cap. Return the `factor`, the maximum and relative Frobenius
ERI errors, and `compression_ratio` (unreduced pivot count divided by fitted
pivot count). `tol_eri` is a target for the relative error. The returned error
reports fit quality at the achieved rank.
`max_bytes` limits the size of a single dense Float64 pair matrix. Fitting
can require several such matrices. Use `build_shared_pair_lrfep_factor`
when an exact fit without the dense pair matrix is needed.
"""
function build_thc_lrfep_factor(
    ham::ISDFHamiltonian; rank::Union{Nothing,Integer}=nothing,
    tol_eri::Real=1e-4, tol_chol::Real=1e-8, max_iter::Integer=80, seed::Integer=42,
    max_bytes::Integer=128 * 1024^2
)
    M = ham.M
    _validate_isdf_spin(M, 0, 0)
    max_bytes > 0 || throw(ArgumentError("max_bytes must be positive"))
    pair_bytes = big(M)^4 * sizeof(Float64)
    pair_bytes <= max_bytes || throw(ArgumentError(
        "THC fitting for $M orbitals needs $pair_bytes bytes per dense pair matrix, " *
        "exceeding max_bytes=$max_bytes. Increase max_bytes or use build_shared_pair_lrfep_factor."))
    max_pairs = M * (M + 1) ÷ 2
    cap = Int(min(something(rank, max(8 * M, 16)), max_pairs))
    cap > 0 || throw(ArgumentError("rank must be positive"))
    max_iter >= 0 || throw(ArgumentError("max_iter must be nonnegative"))
    target = _lrfep_nonnegative(tol_eri, "tol_eri")
    cutoff = _lrfep_nonnegative(tol_chol, "tol_chol")
    H1 = _lrfep_isdf_one_body(ham.H1, M)
    nuclear = _lrfep_finite_energy(ham.E_nn, "E_nn")
    V, unreduced_rank = _isdf_dense_pair_matrix(ham)
    scale = maximum(abs, V)
    fit(P) = _lrfep_fit_pair_factor(P, V, scale, H1, nuclear, cutoff)
    best = fit(zeros(M, 0))

    if !iszero(scale)
        V ./= scale
        eig = eigen(Symmetric(V))
        order = sortperm(abs.(eig.values); rev=true)
        values = eig.values[order]
        keep = order[abs.(values) .> eps(Float64) * length(values) * abs(first(values))]
        modes = eig.vectors[:, keep] .* transpose(sqrt.(abs.(eig.values[keep])))
        rng = Xoshiro(seed)

        if size(modes, 2) <= min(cap, M)
            P = _lrfep_thc_pencil(modes, M, cap, rng)
            P === nothing || (best = fit(P))
        end

        if best.rel_eri_err > target
            start = rank === nothing ? min(max(4 * M, 8), cap) : cap
            ranks = collect(start:(2 * M):cap)
            last(ranks) == cap || push!(ranks, cap)
            dictionary_cap = last(ranks) == max_pairs ? maximum(ranks[1:(end - 1)]; init=0) : cap
            dictionary = dictionary_cap > 0 ? _lrfep_thc_dictionary(modes, M, dictionary_cap, rng) : zeros(M, 0)
            niter, extra = divrem(max_iter, length(ranks))
            for (i, r) in enumerate(ranks)
                P = r == max_pairs ? _lrfep_thc_full_dictionary(M) : dictionary[:, 1:r]
                candidate = fit(P)
                candidate.rel_eri_err < best.rel_eri_err && (best = candidate)
                (best.rel_eri_err <= target || r == max_pairs) && break
                candidate = fit(_lrfep_thc_refine(copy(P), modes, niter + (i <= extra), target))
                candidate.rel_eri_err < best.rel_eri_err && (best = candidate)
                best.rel_eri_err <= target && break
            end
        end
    end
    compressed_rank = best.factor.R_eff
    compression_ratio = iszero(unreduced_rank) ? 1.0 : unreduced_rank / compressed_rank
    return (; best..., compression_ratio)
end

function _lrfep_isdf_factor_inputs(ham)
    nuclear = _lrfep_finite_energy(ham.E_nn, "E_nn")
    M = ham.M
    _validate_isdf_spin(M, 0, 0)
    length(ham.L_ops) == length(ham.lambdas) ||
        throw(DimensionMismatch("ISDF mode operators and weights must have equal length"))
    all(isfinite, ham.lambdas) || throw(ArgumentError("ISDF mode weights must be finite"))
    return _lrfep_isdf_one_body(ham.H1, M), nuclear
end

function _lrfep_symmetric_isdf_mode(L, M, tolerance)
    size(L) == (M, M) || throw(DimensionMismatch("ISDF mode matrix size mismatch"))
    isapprox(L, transpose(L); rtol=tolerance, atol=0.0) && all(isfinite, L) ||
        throw(ArgumentError("ISDF mode matrices must be finite and symmetric"))
    return _isdf_symmetric_average.(L, transpose(L))
end

"""
    build_shared_pair_lrfep_factor(ham::ISDFHamiltonian; tol=1e-12)

Convert the retained ISDF modes exactly to a shared dictionary of coordinate
projectors and normalized pair-sum projectors. Keep one Gaussian coordinate
per nonzero mode and omit projector rows that vanish in both signed blocks.
`tol` is the relative symmetry tolerance for the input modes.
"""
function build_shared_pair_lrfep_factor(ham::ISDFHamiltonian; tol::Real=1e-12)::OrbitalLRFEPFactor
    tolerance = _lrfep_nonnegative(tol, "tol")
    H1_raw, nuclear = _lrfep_isdf_factor_inputs(ham)
    return _lrfep_shared_pair_factor(ham, H1_raw, nuclear, tolerance)
end

function _lrfep_shared_pair_factor(ham, H1_raw, nuclear, tolerance)
    M = ham.M
    max_pairs = M * (M + 1) ÷ 2
    B_pos = zeros(max_pairs, count(>(0), ham.lambdas))
    B_neg = zeros(max_pairs, count(<(0), ham.lambdas))
    H1_eff = copy(H1_raw)
    pos = neg = 0
    for (λ, L) in zip(ham.lambdas, ham.L_ops)
        iszero(λ) && continue
        L_sym = _lrfep_symmetric_isdf_mode(L, M, tolerance)
        all(iszero, L_sym) && continue
        mul!(H1_eff, L_sym, L_sym, -λ / 2, 1.0)
        if λ > 0
            pos += 1
            coefficients = view(B_pos, :, pos)
        else
            neg += 1
            coefficients = view(B_neg, :, neg)
        end
        weight = sqrt(abs(λ))
        row = M
        @inbounds for j in 2:M, i in 1:(j - 1)
            row += 1
            entry = L_sym[i, j]
            coefficients[row] = (2 * weight) * entry
            coefficients[i] += entry
            coefficients[j] += entry
        end
        # Compute the coordinate residual before weighting it so exact zero
        # coefficients stay zero even when the mode weight has a rounded root.
        @inbounds for i in 1:M
            coefficients[i] = weight * (L_sym[i, i] - coefficients[i])
        end
    end
    active = BitVector(!all(iszero, view(B_pos, row, :)) ||
        !all(iszero, view(B_neg, row, :)) for row in 1:max_pairs)
    pivots = _lrfep_thc_full_dictionary(M, active)
    R = size(pivots, 2)
    return OrbitalLRFEPFactor(M, R, R, H1_raw, H1_eff, nuclear,
        pivots, B_pos[active, 1:pos], B_neg[active, 1:neg], nothing, nothing)
end

"""
    build_orbital_lrfep_factor(ham::ISDFHamiltonian; tol=1e-12, representation=:auto)

Convert the retained ISDF modes without a spectral rank cutoff. `:mode` uses
the eigenprojectors of each mode and `:shared_pair` uses the canonical shared
pair dictionary. `:auto` switches to the shared dictionary when the number of
mode eigenprojectors would exceed `M*(M+1)÷2`. Rank-one terms for a given mode
share one Gaussian coordinate. The finite-step palindromic propagation error
depends on the projector decomposition. `tol` controls the input symmetry check.
"""
function build_orbital_lrfep_factor(ham::ISDFHamiltonian; tol::Real=1e-12, representation::Symbol=:auto)
    representation in (:auto, :mode, :shared_pair) ||
        throw(ArgumentError("representation must be :auto, :mode, or :shared_pair"))
    representation === :shared_pair && return build_shared_pair_lrfep_factor(ham; tol)
    tolerance = _lrfep_nonnegative(tol, "tol")
    H1_raw, nuclear = _lrfep_isdf_factor_inputs(ham)
    M = ham.M
    max_pairs = M * (M + 1) ÷ 2
    H1_eff = copy(H1_raw)
    spectra = Tuple{Float64,Vector{Float64},Matrix{Float64}}[]
    R = n_pos = n_neg = 0
    for (λ, L) in zip(ham.lambdas, ham.L_ops)
        iszero(λ) && continue
        L_sym = _lrfep_symmetric_isdf_mode(L, M, tolerance)
        decomposition = eigen(Symmetric(L_sym))
        kept = findall(!iszero, decomposition.values)
        isempty(kept) && continue
        R += length(kept)
        if representation === :auto && R > max_pairs
            return _lrfep_shared_pair_factor(ham, H1_raw, nuclear, tolerance)
        end
        push!(spectra, (λ, decomposition.values[kept], decomposition.vectors[:, kept]))
        n_pos += λ > 0
        n_neg += λ < 0
        mul!(H1_eff, L_sym, L_sym, -λ / 2, 1.0)
    end
    pivots = Matrix{Float64}(undef, M, R)
    B_pos, B_neg = zeros(R, n_pos), zeros(R, n_neg)
    offset = pos = neg = 0
    for (λ, values, vectors) in spectra
        channels = (offset + 1):(offset + length(values))
        pivots[:, channels] .= vectors
        if λ > 0
            pos += 1
            B_pos[channels, pos] .= sqrt(λ) .* values
        else
            neg += 1
            B_neg[channels, neg] .= sqrt(-λ) .* values
        end
        offset += length(values)
    end
    return OrbitalLRFEPFactor(M, ham.M_aux, R, H1_raw, H1_eff, nuclear,
        pivots, B_pos, B_neg, nothing, nothing)
end

"""
    freeze_core_hamiltonian(ham::ISDFHamiltonian, n_core::Int)

Restrict the Hamiltonian to determinants with both spin orbitals occupied in
each spatial orbital `1:n_core`. The active orbitals retain their order.
Core energy is included in the returned scalar and core Coulomb and exchange
terms in the active one-body matrix. With zero core orbitals, return a clean
copy.
"""
function freeze_core_hamiltonian(ham::ISDFHamiltonian, n_core::Int)::ISDFHamiltonian
    M = ham.M
    0 <= n_core < M || throw(ArgumentError("require 0 <= n_core < the number of orbitals"))
    n_core == 0 && return deepcopy(ham)
    H1, nuclear = _lrfep_isdf_factor_inputs(ham)
    core, active = 1:n_core, (n_core + 1):M
    H1_active = H1[active, active]
    nuclear += 2 * tr(view(H1, core, core))
    weights = Float64[]
    modes = Matrix{Float64}[]
    for (λ, L) in zip(ham.lambdas, ham.L_ops)
        iszero(λ) && continue
        L_sym = _lrfep_symmetric_isdf_mode(L, M, 1e-12)
        core_block = view(L_sym, core, core)
        mixed = view(L_sym, active, core)
        active_block = L_sym[active, active]
        core_trace = tr(core_block)
        nuclear += λ * (2 * core_trace^2 - sum(abs2, core_block))
        H1_active .+= (2 * λ * core_trace) .* active_block
        mul!(H1_active, mixed, transpose(mixed), -λ, 1.0)
        all(iszero, active_block) && continue
        push!(weights, λ)
        push!(modes, active_block)
    end
    return ISDFHamiltonian(length(active), H1_active, weights, modes, nuclear,
        Int[], ham.max_prod_rel_err, length(modes))
end

"""Attach a fixed spatial shell operator `Q_L * M_L * Q_L'` in an orthonormal channel basis."""
function with_nonlocal_shell_dressing(
    factor::OrbitalLRFEPFactor, Q_L::AbstractMatrix{<:Real}, M_L::AbstractMatrix{<:Real}
)
    M, d = size(Q_L)
    M == factor.M && size(M_L) == (d, d) ||
        throw(DimensionMismatch("incompatible orbital and shell matrix dimensions"))
    Q, W = Matrix{Float64}(Q_L), Matrix{Float64}(M_L)
    isapprox(transpose(Q) * Q, I; rtol=1e-10, atol=1e-12) ||
        throw(ArgumentError("shell basis columns must be orthonormal"))
    isapprox(W, transpose(W); rtol=1e-10, atol=0.0) ||
        throw(ArgumentError("shell matrix must be symmetric"))
    return OrbitalLRFEPFactor(factor.M, factor.R_piv, factor.R_eff, factor.H1_raw,
        factor.H1_eff, factor.E_nn, factor.pivots, factor.B_pos, factor.B_neg,
        Q, (W + transpose(W)) / 2)
end

@inline function _lrfep_shell_trace(factor::OrbitalLRFEPFactor)
    factor.shell_Q !== nothing && factor.shell_M !== nothing || return 0.0
    return dot(factor.shell_Q, factor.shell_Q * factor.shell_M)
end


_isdf_pair_pivots(Phi_t, cap, tol_piv) =
    first(_isdf_pair_pivots(Phi_t, cap, tol_piv, typemax(UInt64)))

function _isdf_pair_pivots(Phi_t, cap, tol_piv, deadline_ns::UInt64)
    pivots, _, timed_out = _isdf_pair_cholesky(Phi_t, cap, tol_piv, deadline_ns)
    return pivots, timed_out
end

function _isdf_pair_cholesky(Phi_t, cap, tol_piv, deadline_ns::UInt64)
    N_tot, M = size(Phi_t)
    # Matrix-free pivoted Cholesky on G_{gg'} = (sum_p Phi_t[g,p] Phi_t[g',p])^2
    d = Vector{Float64}(undef, N_tot)
    @inbounds for g in 1:N_tot
        s = 0.0
        for p in 1:M
            val = Phi_t[g, p]
            s += val * val
        end
        d[g] = s * s
    end
    d0 = maximum(d)
    d0 > 0.0 || throw(ArgumentError("Phi vanishes on grid"))
    pivot_floor = eps(Float64) * d0
    pivot_tol = max(tol_piv * d0, pivot_floor)

    V = Matrix{Float64}(undef, N_tot, 0)
    pivots = Int[]
    row_g = Vector{Float64}(undef, M)
    c_col = Vector{Float64}(undef, N_tot)

    for mu in 1:cap
        if mu > 1 && time_ns() >= deadline_ns
            return pivots, view(V, :, 1:length(pivots)), true
        end
        p_mu = argmax(d)
        d_max = d[p_mu]
        mu > 1 && d_max <= pivot_tol && break

        @inbounds for p in 1:M
            row_g[p] = Phi_t[p_mu, p]
        end
        mul!(c_col, Phi_t, row_g)
        @inbounds for g in 1:N_tot
            v = c_col[g]
            c_col[g] = v * v
        end
        if mu > 1
            prev = mu - 1
            mul!(c_col, view(V, :, 1:prev), view(V, p_mu, 1:prev), -1.0, 1.0)
        end

        r_piv = c_col[p_mu]
        r_piv <= pivot_floor && break
        if mu > size(V, 2)
            capacity = min(cap, max(32, 2 * size(V, 2)))
            grown = Matrix{Float64}(undef, N_tot, capacity)
            copyto!(grown, 1, V, 1, length(V))
            V = grown
        end
        inv_s = 1.0 / sqrt(r_piv)
        @inbounds for g in 1:N_tot
            vg = c_col[g] * inv_s
            V[g, mu] = vg
            d[g] = max(0.0, d[g] - vg * vg)
        end
        push!(pivots, p_mu)
    end
    return pivots, view(V, :, 1:length(pivots)), false
end

function _isdf_pair_products(P)
    M, R = size(P)
    pairs = Matrix{Float64}(undef, M^2, R)
    @inbounds for μ in 1:R, b in 1:M, a in 1:M
        pairs[a + (b - 1) * M, μ] = P[a, μ] * P[b, μ]
    end
    return pairs
end

function _isdf_pair_frame(P)
    pairs = _isdf_pair_products(P)
    overlap = transpose(P) * P
    spectrum = eigen(Symmetric(overlap .^ 2))
    cutoff = max(size(P)...) * eps(Float64) * last(spectrum.values)
    keep = findall(>(cutoff), spectrum.values)
    lift = spectrum.vectors[:, keep] .* transpose(inv.(sqrt.(spectrum.values[keep])))
    # Orthogonalize the retained image before fitting the Coulomb operator.
    # Keep the change of basis so the resulting modes can be lifted to pivots.
    frame = qr(pairs * lift)
    return pairs, Matrix(frame.Q), lift / frame.R
end

function _isdf_dense_pair_matrix(ham::ISDFHamiltonian)
    M = ham.M
    length(ham.lambdas) == length(ham.L_ops) ||
        throw(DimensionMismatch("ISDF mode operators and weights must have equal length"))
    modes = zeros(M^2, length(ham.lambdas))
    signs = zeros(length(ham.lambdas))
    unreduced_rank = 0
    wide = false
    largest_mode = 0.0
    for (a, (λ, mode)) in enumerate(zip(ham.lambdas, ham.L_ops))
        isfinite(λ) || throw(ArgumentError("ISDF mode weights must be finite"))
        size(mode) == (M, M) || throw(DimensionMismatch("ISDF mode matrix size mismatch"))
        all(isfinite, mode) || throw(ArgumentError("ISDF mode matrices must be finite"))
        iszero(λ) && continue
        isapprox(mode, transpose(mode); rtol=1e-12, atol=0.0) ||
            throw(ArgumentError("ISDF mode matrices must be symmetric"))
        L = _isdf_symmetric_average.(mode, transpose(mode))
        unreduced_rank += count(!iszero, eigen(Symmetric(L)).values)
        signs[a] = sign(λ)
        modes[:, a] .= sqrt(abs(λ)) .* vec(L)
        scale = maximum(abs, view(modes, :, a))
        largest_mode = max(largest_mode, scale)
        wide |= !iszero(scale) && (scale < sqrt(floatmin(Float64)) ||
            scale > sqrt(floatmax(Float64) / max(1, length(signs))))
    end
    V = wide ? zeros(M^2, M^2) : modes * Diagonal(signs) * transpose(modes)
    if wide
        eri = reshape(V, M, M, M, M)
        @inbounds for d in 1:M, c in 1:M, b in 1:M, a in 1:M
            eri[a, b, c, d] = isdf_eri(ham, a, b, c, d)
        end
    else
        abs_modes = abs.(modes)
        V_abs_4d = reshape(abs_modes * transpose(abs_modes), M, M, M, M)
        eri = reshape(V, M, M, M, M)
        @inbounds for d in 1:M, c in 1:M, b in 1:M, a in 1:M
            if abs(eri[a, b, c, d]) < 1e-8 * V_abs_4d[a, b, c, d]
                eri[a, b, c, d] = isdf_eri(ham, a, b, c, d)
            end
        end
    end
    all(isfinite, V) || throw(ArgumentError("ISDF pair integrals must be finite"))
    return _isdf_symmetric_average.(V, transpose(V)), unreduced_rank
end
