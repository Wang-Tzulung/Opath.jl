# Zero-expansion signed THC multi-determinant contractions, low-rank updates, and SVD singular cofactor branch.

function _md_resolve_backend(ham_or_factor, backend::Symbol)
    backend in (:auto, :dense, :thc) ||
        throw(ArgumentError("backend must be :auto, :dense, or :thc"))
    if ham_or_factor isa ISDFHamiltonian
        backend === :thc && throw(ArgumentError("backend=:thc requires an OrbitalLRFEPFactor"))
        return :dense
    end
    backend !== :auto && return backend
    fac = ham_or_factor
    k = size(fac.B_pos, 2) + size(fac.B_neg, 2)
    return fac.M >= 48 && fac.R_eff > 0 && k > 0 ? :thc : :dense
end

function _md_thc_model(fac::OrbitalLRFEPFactor)
    P = fac.pivots
    B = hcat(fac.B_pos, fac.B_neg)
    W = fac.B_pos * transpose(fac.B_pos) - fac.B_neg * transpose(fac.B_neg)
    signs = vcat(ones(Int, size(fac.B_pos, 2)), -ones(Int, size(fac.B_neg, 2)))
    H0 = _sp_bare_one_body(fac)
    return (; P, B, W, signs, H0, E_nn=fac.E_nn, Pc=complex.(P), H0c=complex.(H0))
end

struct _MDTHCExc
    holes::Vector{Int}
    rows::Matrix{ComplexF64}
    grid_rows::Matrix{ComplexF64}
end

function _md_thc_spin_trial(C, occ_lists, Pc)
    occ0 = first(occ_lists)
    _, _, excitations, ids, phases = _md_build_spin_excitations(occ0, occ_lists)
    C0t = Matrix{ComplexF64}(transpose(view(C, :, occ0)))
    T0 = C0t * Pc
    updates = _MDTHCExc[]
    for exc in excitations
        holes = exc.hole_pos
        rows = Matrix{ComplexF64}(transpose(view(C, :, exc.part_orb))) - C0t[holes, :]
        push!(updates, _MDTHCExc(holes, rows, rows * Pc))
    end
    return (; C0t, T0, updates, ids, phases)
end

function _md_build_thc_trial(model, coeffs, up_occ, dn_occ, C_up, C_dn; same_walker::Bool=false)
    n_dets = length(coeffs)
    up = _md_thc_spin_trial(C_up, same_walker ? vcat(up_occ, dn_occ) : up_occ, model.Pc)
    dn = same_walker ? up : _md_thc_spin_trial(C_dn, dn_occ, model.Pc)
    up_ids = up.ids[1:n_dets]
    dn_range = same_walker ? ((n_dets + 1):(2 * n_dets)) : (1:n_dets)
    dn_ids = dn.ids[dn_range]
    phase_coeffs = coeffs .* up.phases[1:n_dets] .* dn.phases[dn_range]
    return (; up, dn, up_ids, dn_ids, phase_coeffs, same_walker)
end

function _md_thc_grid_diag(A, B)
    diagonal = zeros(ComplexF64, size(A, 1))
    @inbounds for j in axes(A, 2), i in axes(A, 1)
        diagonal[i] += A[i, j] * B[j, i]
    end
    return diagonal
end

# The products are bilinear even for complex walkers.
function _md_thc_pair(W, K, g, J, f)
    result = zero(ComplexF64)
    @inbounds for j in axes(W, 2), i in axes(W, 1)
        result += W[i, j] * (g[i] * f[j] - K[i, j] * J[j, i])
    end
    return result
end

function _md_thc_svd_spin!(grid, W, S, T, U, h)
    n = size(S, 1)
    if n == 1
        @views @. grid = U[:, 1] * T[1, :]
        return S[1, 1], h === nothing ? zero(ComplexF64) : h[1, 1]
    end

    # Facts ddbffc7e7068f340 and ba01d1f795fae468. Keep the two smallest
    # singular values in the cofactors without dividing by either of them.
    dec = svd(S)
    r = n - 2
    a = r == 0 ? 1.0 : dec.S[r]
    iszero(a) && return zero(ComplexF64), zero(ComplexF64)
    x, y = dec.S[n - 1], dec.S[n]
    mu = det(dec.U) * det(dec.Vt) * prod(view(dec.S, 1:r))
    V = adjoint(dec.Vt)
    grid_left = U * V
    grid_right = adjoint(dec.U) * T
    @views grid_right[1:r, :] .*= a ./ dec.S[1:r]
    g0 = _md_thc_grid_diag(view(grid_left, :, 1:r), view(grid_right, 1:r, :))
    @views g1 = grid_left[:, n - 1] .* grid_right[n - 1, :]
    @views g2 = grid_left[:, n] .* grid_right[n, :]
    @. grid = mu * ((x / a) * y * g0 + y * g1 + x * g2)
    D = mu * x * y
    h === nothing && return D, zero(ComplexF64)

    transformed_h = adjoint(dec.U) * h * V
    h0 = zero(ComplexF64)
    @inbounds for j in 1:r
        h0 += (a / dec.S[j]) * transformed_h[j, j]
    end
    e1 = (x / a) * y * h0 + y * transformed_h[n - 1, n - 1] + x * transformed_h[n, n]
    @views K1 = grid_left[:, (n - 1):(n - 1)] * grid_right[(n - 1):(n - 1), :]
    @views K2 = grid_left[:, n:n] * grid_right[n:n, :]
    e2 = _md_thc_pair(W, K1, g1, K2, g2)
    if r > 0
        @views K0 = grid_left[:, 1:r] * grid_right[1:r, :]
        e2 += 0.5 * (x / a) * (y / a) * _md_thc_pair(W, K0, g0, K0, g0) +
            (y / a) * _md_thc_pair(W, K0, g0, K1, g1) +
            (x / a) * _md_thc_pair(W, K0, g0, K2, g2)
    end
    return D, mu * (e1 + e2)
end

function _md_thc_spin_eval(model, spin, Phi, need_grid::Bool, measure::Bool)
    R, n = size(model.Pc, 2), size(Phi, 2)
    count = length(spin.updates)
    overlaps = zeros(ComplexF64, count)
    grids = zeros(ComplexF64, need_grid ? R : 0, count)
    energies = zeros(ComplexF64, count)
    n == 0 && return (; overlaps=fill!(overlaps, 1), grids, energies)

    S0 = spin.C0t * Phi
    lu0 = lu(S0; check=false)
    A0 = issuccess(lu0) ? inv(lu0) : nothing
    use_ref = A0 !== nothing && max(1.0, opnorm(S0, Inf)) * opnorm(A0, Inf) < 1.0e5
    D0 = use_ref ? det(lu0) : zero(ComplexF64)
    U = need_grid ? transpose(model.Pc) * Phi : nothing
    hPhi = measure ? model.H0c * Phi : nothing
    T_h = measure ? spin.C0t * hPhi : nothing
    Q0 = use_ref && need_grid ? A0 * spin.T0 : nothing
    Z0 = use_ref && measure ? A0 * T_h : nothing
    K0 = Q0 !== nothing && measure && n > 1 ? U * Q0 : nothing
    g0 = K0 === nothing ? (Q0 === nothing ? nothing : _md_thc_grid_diag(U, Q0)) : diag(K0)
    K = K0 === nothing ? nothing : similar(K0)
    e1_ref = Z0 === nothing ? zero(ComplexF64) : tr(Z0)
    e2_ref = K0 === nothing ? zero(ComplexF64) : 0.5 * _md_thc_pair(model.W, K0, g0, K0, g0)

    for (a, exc) in enumerate(spin.updates)
        holes = exc.holes
        if use_ref && isempty(holes)
            overlaps[a] = D0
            need_grid && (@views grids[:, a] .= D0 .* g0)
            measure && (energies[a] = D0 * (e1_ref + e2_ref))
            continue
        end
        F = exc.rows * Phi
        if use_ref
            A = A0[:, holes]
            H = F * A
            @inbounds for i in axes(H, 1)
                H[i, i] += 1
            end
            well_conditioned = if length(holes) == 1
                abs(H[1, 1]) > 1.0e-5
            else
                singular_values = svdvals(H)
                last(singular_values) > 1.0e-5 * max(1.0, first(singular_values))
            end
            if well_conditioned
                # Fact 188547e2a3747464: solve the excitation-sized overlap only.
                small_lu = lu(H)
                D = D0 * det(small_lu)
                overlaps[a] = D
                if need_grid
                    X = A / small_lu
                    left = U * X
                    right = exc.grid_rows - F * Q0
                    g = if K === nothing
                        _md_thc_grid_diag(left, right) .+ g0
                    else
                        # Complete the rank update before the quadratic contraction.
                        # An excitation can have a small grid even when K0 is large.
                        copyto!(K, K0)
                        mul!(K, left, right, 1, 1)
                        diag(K)
                    end
                    @views @. grids[:, a] = D * g
                    if measure
                        delta_h = _md_bilinear_sum(exc.rows * hPhi - F * Z0, transpose(X))
                        e2 = K === nothing ? zero(ComplexF64) : 0.5 * _md_thc_pair(model.W, K, g, K, g)
                        energies[a] = D * (e1_ref + delta_h + e2)
                    end
                end
                continue
            end
        end

        S = copy(S0)
        @views S[holes, :] .+= F
        if need_grid
            T = copy(spin.T0)
            @views T[holes, :] .+= exc.grid_rows
            h = measure ? copy(T_h) : nothing
            measure && (@views h[holes, :] .+= exc.rows * hPhi)
            overlaps[a], energies[a] = _md_thc_svd_spin!(view(grids, :, a), model.W, S, T, U, h)
        else
            overlaps[a] = det(S)
        end
    end
    return (; overlaps, grids, energies)
end

function _md_thc_numerators(model, trial, Phi_up, Phi_dn, compute_grid::Bool, measure::Bool)
    need_grid = compute_grid || measure
    up = _md_thc_spin_eval(model, trial.up, Phi_up, need_grid, measure)
    dn = trial.same_walker ? up : _md_thc_spin_eval(model, trial.dn, Phi_dn, need_grid, measure)
    weighted_dn = measure ? model.W * dn.grids : nothing
    grid = zeros(ComplexF64, size(up.grids, 1))
    overlap = zero(ComplexF64)
    numerator = zero(ComplexF64)
    @inbounds for i in eachindex(trial.phase_coeffs)
        u, d = trial.up_ids[i], trial.dn_ids[i]
        c = trial.phase_coeffs[i]
        Du, Dd = up.overlaps[u], dn.overlaps[d]
        overlap += c * Du * Dd
        if compute_grid
            for p in eachindex(grid)
                grid[p] += c * (up.grids[p, u] * Dd + dn.grids[p, d] * Du)
            end
        end
        if measure
            opposite_spin = zero(ComplexF64)
            for p in axes(up.grids, 1)
                opposite_spin += up.grids[p, u] * weighted_dn[p, d]
            end
            numerator += c * (up.energies[u] * Dd + dn.energies[d] * Du + opposite_spin)
        end
    end
    return overlap, grid, numerator
end

function _md_thc_eval(model, trial, Phi_up, Phi_dn; compute_grid::Bool=true, measure::Bool=true)
    overlap, grid, numerator = _md_thc_numerators(model, trial, Phi_up, Phi_dn, compute_grid, measure)
    ok = isfinite(overlap) && abs(overlap) > 1.0e-300
    ok && compute_grid && (grid ./= overlap)
    energy = ok && measure ? model.E_nn + numerator / overlap : zero(ComplexF64)
    return overlap, grid, energy, ok
end

function _md_thc_trial_grid_and_energy(model, td, coeffs, up_occ, dn_occ, C_up, C_dn)
    grid = zeros(Float64, size(model.P, 2))
    numerator = 0.0
    norm_sq = 0.0
    for j in eachindex(coeffs)
        Phi_up = Matrix{ComplexF64}(C_up[:, up_occ[j]])
        Phi_dn = td.same_walker ? Phi_up : Matrix{ComplexF64}(C_dn[:, dn_occ[j]])
        overlap, g, energy = _md_thc_numerators(model, td, Phi_up, Phi_dn, true, true)
        c = coeffs[j]
        @. grid += c * real(g)
        numerator += c * real(energy)
        norm_sq += c * real(overlap)
    end
    return grid ./ norm_sq, model.E_nn + numerator / norm_sq
end

function _md_thc_mean_field(model, trial_grid)
    P, W = model.P, model.W
    v_bar = transpose(model.B) * trial_grid
    grid_term = Diagonal(W * trial_grid) - 0.5 .* (W .* (transpose(P) * P))
    H1 = model.H0 + (P * grid_term) * transpose(P)
    H1 = _isdf_symmetric_average.(H1, transpose(H1))
    e0 = model.E_nn - 0.5 * sum(model.signs .* abs2.(v_bar))
    return H1, e0, v_bar
end

function _md_thc_propagator_scratch(Phi, R)
    return (; base=similar(Phi), acc=similar(Phi), left=similar(Phi, R, size(Phi, 2)))
end

