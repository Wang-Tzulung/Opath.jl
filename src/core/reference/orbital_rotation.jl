# Orthogonal orbital transformation enhancement for ISDFHamiltonian & OrbitalLRFEPFactor.
# Pure Julia stdlib (LinearAlgebra).

function _validate_orbital_unitary(U::AbstractMatrix{<:Real}, M::Int; atol::Float64=1.0e-8)
    size(U) == (M, M) || throw(DimensionMismatch("orbital rotation matrix must be ($M, $M), got $(size(U))"))
    Umat = Matrix{Float64}(U)
    all(isfinite, Umat) || throw(ArgumentError("orbital rotation matrix must be finite"))
    err = maximum(abs, transpose(Umat) * Umat - Matrix{Float64}(I, M, M))
    err <= atol || throw(ArgumentError("orbital rotation matrix must be orthogonal (max |U'U - I| = $err)"))
    return Umat
end

"""
    lrfep_rotate_orbitals(ham_or_factor, U)

Apply an orthogonal `M × M` orbital transformation `phi_new = phi_old * U` to an
`ISDFHamiltonian` or `OrbitalLRFEPFactor`, preserving all eigenvalues and FCI/HF energies.
"""
function lrfep_rotate_orbitals(ham::ISDFHamiltonian, U::AbstractMatrix{<:Real})::ISDFHamiltonian
    M = ham.M
    Umat = _validate_orbital_unitary(U, M)
    H1_rot = transpose(Umat) * ham.H1 * Umat
    H1_sym = _isdf_symmetric_average.(H1_rot, transpose(H1_rot))
    L_rot = Vector{Matrix{Float64}}(undef, length(ham.L_ops))
    tmp = Matrix{Float64}(undef, M, M)
    buf = Matrix{Float64}(undef, M, M)
    for (idx, L) in enumerate(ham.L_ops)
        mul!(tmp, transpose(Umat), L)
        mul!(buf, tmp, Umat)
        L_rot[idx] = _isdf_symmetric_average.(buf, transpose(buf))
    end
    return ISDFHamiltonian(M, H1_sym, copy(ham.lambdas), L_rot, ham.E_nn,
        Int[], ham.max_prod_rel_err, ham.M_aux)
end

function lrfep_rotate_orbitals(factor::OrbitalLRFEPFactor, U::AbstractMatrix{<:Real})::OrbitalLRFEPFactor
    M = factor.M
    Umat = _validate_orbital_unitary(U, M)
    H1_raw_rot = transpose(Umat) * factor.H1_raw * Umat
    H1_raw_sym = _isdf_symmetric_average.(H1_raw_rot, transpose(H1_raw_rot))
    H1_eff_rot = transpose(Umat) * factor.H1_eff * Umat
    H1_eff_sym = _isdf_symmetric_average.(H1_eff_rot, transpose(H1_eff_rot))
    pivots_rot = transpose(Umat) * factor.pivots
    shell_Q_rot = factor.shell_Q === nothing ? nothing : transpose(Umat) * factor.shell_Q
    shell_M_rot = factor.shell_M === nothing ? nothing : copy(factor.shell_M)
    return OrbitalLRFEPFactor(M, factor.R_piv, factor.R_eff, H1_raw_sym, H1_eff_sym,
        factor.E_nn, pivots_rot, copy(factor.B_pos), copy(factor.B_neg),
        shell_Q_rot, shell_M_rot)
end

function _er_rotate_columns!(A, p, q, c, s)
    for i in axes(A, 1)
        a, b = A[i, p], A[i, q]
        A[i, p], A[i, q] = c*a + s*b, c*b - s*a
    end
end

function _localize_jacobi!(modes, signs, blocks, M, max_iter, tol)
    U = Matrix{Float64}(I, M, M)
    rotations = 0
    for _ in 1:max_iter
        changed = false
        for block in blocks, p in block, q in p+1:last(block)
            a = b = 0.0
            for (L, sign) in zip(modes, signs)
                d, x = (L[p,p] - L[q,q])/2, L[p,q]
                a += sign * (d*d - x*x)
                b += sign * 2d*x
            end
            # Gain in the pair objective is a*cos(4θ) + b*sin(4θ) - a.
            hypot(a,b) - a <= tol && continue
            s, c = sincos(atan(b,a)/4)
            _er_rotate_columns!(U, p, q, c, s)
            for L in modes
                _er_rotate_columns!(L, p, q, c, s)
                _er_rotate_columns!(transpose(L), p, q, c, s)
            end
            rotations += 1
            changed = true
        end
        changed || break
    end
    return U, rotations
end

function _er_localize(ham, hf, blocks, max_iter, tol)
    _, _, modes, signs = _fs_extract_modes(ham)
    modes = [hf.C_up' * L * hf.C_up for L in modes]
    U, rotations = _localize_jacobi!(modes, signs, blocks, ham.M, max_iter, tol)
    spread(block) = sum((v * L[p,p]^2 for p in block for (L,v) in zip(modes, signs)); init=0.0)
    n_occ = last(blocks[end-1])
    loc = (; C_loc=hf.C_up*U, U_rot=U, occupied_spread=spread(1:n_occ),
        virtual_spread=spread(n_occ+1:ham.M), rotations)
    return loc, modes, signs
end

"""
    lrfep_localize_orbitals(ham, n_up, n_dn; hf=nothing, frozen_core=0, max_iter=80, tol=1e-10)

Jacobi-maximize the signed Edmiston–Ruedenberg objective in the canonical
spatial orbitals of the majority spin. Lock the first `frozen_core` columns
and preserve the remaining doubly occupied, singly
occupied and virtual index blocks. The reported spreads are sums of the
localized orbital self-repulsions. `U_rot` acts in the canonical basis.
"""
function lrfep_localize_orbitals(ham, n_up::Int, n_dn::Int; hf=nothing, frozen_core::Int=0, max_iter=80, tol=1e-10)
    _validate_isdf_spin(ham.M, n_up, n_dn)
    max_iter >= 0 && isfinite(tol) && tol >= 0 || throw(ArgumentError("invalid Jacobi controls"))
    hf = isnothing(hf) ? lrfep_saddle_hf(ham, n_up, n_dn) : hf
    basis = (; C_up=n_up >= n_dn ? hf.C_up : hf.C_dn)
    lo, hi = minmax(n_up, n_dn)
    0 <= frozen_core <= lo || throw(ArgumentError("invalid frozen_core"))
    return first(_er_localize(ham, basis, (frozen_core+1:lo, lo+1:hi, hi+1:ham.M), max_iter, tol))
end

# Source-specific orbital localization and atomic population analysis.
function _lrfep_external_localization end
function _lrfep_population_scores end

function _localized_basis(ham, hf, orbital_basis, rotation, ks, frozen)
    n_up, n_dn = round(Int, sum(hf.occ_up)), round(Int, sum(hf.occ_dn))
    C_ref = n_up >= n_dn ? hf.C_up : hf.C_dn
    if !isnothing(rotation)
        U = _validate_orbital_unitary(rotation, ham.M)
        if frozen > 0
            (norm(U[1:frozen, 1:frozen] - I) < 1e-12 &&
             norm(U[1:frozen, (frozen+1):end]) < 1e-12 &&
             norm(U[(frozen+1):end, 1:frozen]) < 1e-12) ||
                throw(ArgumentError("orbital_rotation must preserve frozen core columns 1:$frozen"))
        end
        return C_ref * U, U, :custom, nothing
    elseif orbital_basis === :canonical
        return C_ref, Matrix{Float64}(I, ham.M, ham.M), orbital_basis, nothing
    elseif orbital_basis === :er
        loc = lrfep_localize_orbitals(ham, n_up, n_dn; hf, frozen_core=frozen)
        return loc.C_loc, loc.U_rot, orbital_basis, nothing
    elseif orbital_basis === :mp2_no
        no = lrfep_mp2_natural_orbitals(ham, hf; frozen_core=frozen, preserve_occupation_blocks=true)
        return no.C_no, no.U_no, orbital_basis, no.occ_nums
    end
    return _lrfep_external_localization(Val(orbital_basis), ks, hf, frozen)
end

function _lrfep_external_localization(::Val{B}, source, hf, frozen) where {B}
    throw(ArgumentError("orbital_basis=$B is unavailable for the given source"))
end

"""Select active orbitals in the requested basis. Counts cap each occupation
block. Explicit seeds and all singly occupied orbitals are retained. Each hop
adds neighbors of the previous frontier with exchange above the threshold.
Without a cap, expansion can reach every connected orbital."""
function lrfep_localized_active_space(ham, hf; orbital_basis=:er, orbital_rotation=nothing,
    ks=nothing, target_atoms=nothing, seed_orbitals=nothing, n_active_occ=nothing,
    n_active_vir=nothing, shell_hops=0, coupling_threshold=0.0, frozen_core=0, required_active=nothing)
    m = ham.M
    lo, hi = minmax(round(Int,sum(hf.occ_up)), round(Int,sum(hf.occ_dn)))
    0 <= frozen_core <= lo || throw(ArgumentError("invalid frozen_core"))
    shell_hops isa Integer && shell_hops >= 0 && isfinite(coupling_threshold) && coupling_threshold >= 0 ||
        throw(ArgumentError("invalid shell controls"))
    C_basis, U_basis, basis, occupations = _localized_basis(ham, hf, orbital_basis, orbital_rotation, ks, frozen_core)
    occ, vir = frozen_core+1:lo, hi+1:m
    scores = zeros(m)
    if target_atoms !== nothing
        scores .= _lrfep_population_scores(ks, C_basis, target_atoms)
    elseif occupations !== nothing
        scores[occ] = 2 .- occupations[occ]
        scores[vir] = occupations[vir]
    else
        scores[occ] = collect(occ)
        scores[vir] = .-collect(vir)
    end

    seeds = isnothing(seed_orbitals) ? Int[] : collect(Int, seed_orbitals)
    allunique(seeds) && all(in(frozen_core+1:m), seeds) || throw(ArgumentError("invalid seed_orbitals"))
    retained = isnothing(required_active) ? Int[] : collect(Int, required_active)
    allunique(retained) && all(in(frozen_core+1:m), retained) || throw(ArgumentError("invalid required_active"))
    chosen = union(seeds, retained, collect(lo+1:hi))
    caps = (something(n_active_occ, length(occ)), something(n_active_vir, length(vir)))
    blocks = (occ, vir)
    defaults = (min(2,length(occ)), min(length(vir), max(1,6-something(n_active_occ,min(2,length(occ))))))
    for (b, block) in enumerate(blocks)
        count(in(block), chosen) <= caps[b] <= length(block) || throw(ArgumentError("invalid active count for block $b"))
        requested = (n_active_occ, n_active_vir)[b]
        if (isempty(seeds) && isempty(retained)) ||
           (target_atoms !== nothing && count(in(block), chosen) == 0 && caps[b] > 0) ||
           (shell_hops == 0 && requested !== nothing)
            default_count = isnothing(target_atoms) ? defaults[b] : min(1, caps[b])
            n = shell_hops > 0 ? min(1,caps[b]) : something(requested, default_count)
            remaining = sort(setdiff(block, chosen); by=i->-scores[i])
            append!(chosen, first(remaining, max(0, n-count(in(block), chosen))))
        end
    end
    isempty(chosen) && throw(ArgumentError("empty active space"))
    shells = [sort(copy(chosen))]
    if shell_hops > 0
        _, _, modes, _ = _fs_extract_modes(ham)
        exchange = zeros(m,m)
        for L in modes
            exchange .+= abs2.(C_basis' * L * C_basis)
        end
        for _ in 1:shell_hops
            strength = vec(maximum(abs.(exchange[:,last(shells)]); dims=2))
            layer = Int[]
            for (block, cap) in zip(blocks, caps)
                candidates = filter(i->strength[i] > coupling_threshold, setdiff(block, chosen))
                sort!(candidates; by=i->(-strength[i],-scores[i],i))
                append!(layer, first(candidates, cap-count(in(block),chosen)))
            end
            isempty(layer) && break
            append!(chosen, layer)
            push!(shells, layer)
        end
    end
    return (; C_basis, U_basis, core_orbitals=setdiff(1:lo,chosen), active_orbitals=sort!(chosen),
        orbital_basis=basis, weights_or_scores=scores, diagnostics=(; shells, occupations))
end

"""Find a one-to-one maximum-total-absolute-overlap assignment. Supply the
reference-to-candidate AO overlap as S for different AO bases. Flag individual
assignments below warning_threshold via the minimum overlap."""
function lrfep_match_active_orbitals(C_ref_active, C_cand; S=nothing, warning_threshold=0.5)
    overlap = abs.(isnothing(S) ? C_ref_active' * C_cand : C_ref_active' * S * C_cand)
    n, m = size(overlap)
    0 < n <= m && all(isfinite, overlap) || throw(ArgumentError("invalid overlap matrix"))
    # Rectangular Hungarian assignment. Column 1 is the unmatched sentinel.
    u, v = zeros(n), zeros(m+1)
    owner, previous = zeros(Int,m+1), zeros(Int,m+1)
    for i in 1:n
        owner[1] = i
        j = 1
        slack, visited = fill(Inf,m+1), falses(m+1)
        while owner[j] != 0
            visited[j] = true
            row = owner[j]
            step, next = Inf, 0
            for k in 2:m+1
                visited[k] && continue
                cost = -overlap[row,k-1] - u[row] - v[k]
                if cost < slack[k]
                    slack[k], previous[k] = cost, j
                end
                if slack[k] < step
                    step, next = slack[k], k
                end
            end
            for k in 1:m+1
                if visited[k]
                    u[owner[k]] += step
                    v[k] -= step
                else
                    slack[k] -= step
                end
            end
            j = next
        end
        while j != 1
            k = previous[j]
            owner[j] = owner[k]
            j = k
        end
    end
    indices = zeros(Int,n)
    for j in 2:m+1
        owner[j] != 0 && (indices[owner[j]] = j-1)
    end
    overlaps = [overlap[i,indices[i]] for i in 1:n]
    min_overlap = minimum(overlaps)
    return (; indices, overlaps, min_overlap, warning=min_overlap < warning_threshold)
end

"""Measure transfer-sector coupling after expanding the embedded bath J."""
function lrfep_leakage_gate(ham,b,n_alpha::Int,n_beta::Int;threshold=1e-6,max_dim=2500)
    _validate_isdf_spin(ham.M,n_alpha,n_beta)
    isfinite(threshold) && threshold >= 0 || throw(ArgumentError("invalid leakage threshold"))
    binomial(big(ham.M),n_alpha)*binomial(big(ham.M),n_beta) <= max_dim ||
        throw(ArgumentError("leakage determinant dimension exceeds max_dim"))
    m = size(b.J,2)
    core = size(b.C_core,2)
    all(n->0<=n-core<=m,(n_alpha,n_beta)) || throw(ArgumentError("empty embedded sector"))
    U = hcat(b.J,b.C_core,b.C_vir)
    rot = lrfep_rotate_orbitals(ham,U)
    H,_,_,d = _isdf_fci_matrix(rot isa OrbitalLRFEPFactor ? _md_factor_to_isdf(rot) : rot,n_alpha,n_beta)
    mask = (1<<m)-1
    frozen = ((1<<core)-1)<<m
    P = findall(det->all(z->(z & ~mask)==frozen,det),d)
    Q = setdiff(eachindex(d),P)
    sector(i) = sum(z->count_ones(z & mask),d[i])-(n_alpha+n_beta-2core)
    sector_norms = Dict(t=>begin
        rows = filter(i->sector(i)==t,Q)
        isempty(rows) ? 0.0 : opnorm(H[rows,P])
    end for t in -2:2)
    max_new_block_leakage = maximum(sector_norms[t] for t in (-2,-1,1,2))
    accepted = max_new_block_leakage <= threshold
    (;sector_norms,max_new_block_leakage,threshold,accepted,requires_merge=!accepted)
end

"""Return the C² quintic weight for coord across the interval [a,b]."""
function lrfep_quintic_switch_weight(coord,a,b)
    b > a || throw(ArgumentError("switch interval must have positive width"))
    x = clamp((coord-a)/(b-a),0,1)
    x^3*(10+x*(-15+6x))
end

"""Interpolate two energies using the clamped C² quintic weight."""
lrfep_quintic_soft_switch(low,high,coord,a,b) = low+lrfep_quintic_switch_weight(coord,a,b)*(high-low)
