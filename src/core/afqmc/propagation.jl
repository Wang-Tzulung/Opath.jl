# Project forces, advance orbitals and measure the mixed energy on either backend.

function _fs_ph_pack_force!(::Val{:dense}, ws, scr, Phi_up, Phi_dn, col, imag_col, valid)
    isempty(Phi_up) || _fs_pack_theta!(ws.force_up, scr.up.theta, col, imag_col, valid)
    if !ws.same_spin && !isempty(Phi_dn)
        _fs_pack_theta!(ws.force_dn, scr.dn.theta, col, imag_col, valid)
    end
    return nothing
end

function _fs_ph_force_batch!(::Val{:dense}, ws, vmix, cols)
    if isempty(ws.force_up)
        fill!(vmix, 0.0)
    else
        mul!(vmix, ws.up.force, view(ws.force_up, :, cols), ws.same_spin ? 2.0 : 1.0, 0.0)
    end
    if !ws.same_spin && !isempty(ws.force_dn)
        mul!(vmix, ws.dn.force, view(ws.force_dn, :, cols), 1.0, 1.0)
    end
    return nothing
end

function _fs_thc_project!(spin, g, P, trial_grid, Phi, scale)
    isempty(Phi) && return nothing
    mul!(spin.left, transpose(P), Phi)
    mul!(spin.right, spin.inverse, trial_grid)
    @inbounds for mu in eachindex(g)
        value = zero(ComplexF64)
        for i in axes(Phi, 2)
            value += spin.left[mu, i] * spin.right[i, mu]
        end
        g[mu] += scale * value
    end
    return nothing
end

function _fs_thc_project_spins!(ws, scr, Phi_up, Phi_dn)
    fill!(scr.g, 0.0)
    _fs_thc_project!(scr.up, scr.g, ws.P, ws.up, Phi_up, ws.same_spin ? 2.0 : 1.0)
    ws.same_spin || _fs_thc_project!(scr.dn, scr.g, ws.P, ws.dn, Phi_dn, 1.0)
    return nothing
end

function _fs_ph_pack_force!(::Val{:thc}, ws, scr, Phi_up, Phi_dn, col, imag_col, valid)
    if valid
        _fs_thc_project_spins!(ws, scr, Phi_up, Phi_dn)
    else
        fill!(scr.g, 0.0)
    end
    @inbounds for mu in eachindex(scr.g)
        value = scr.g[mu]
        ws.G_batch[mu, col] = real(value)
        ws.G_batch[mu, imag_col] = imag(value)
    end
    return nothing
end

function _fs_ph_force_batch!(::Val{:thc}, ws, vmix, cols)
    mul!(vmix, transpose(ws.field_matrix), view(ws.G_batch, :, cols))
    return nothing
end

function _fs_thc_taylor_orders(bound::Float64)
    # Work with ||A / substeps||₂ ≤ 1. The omitted tail is at most twice
    # its first term there. Budget the Taylor error across all substeps.
    substeps = max(1, ceil(Int, bound))
    scaled_bound = bound / substeps
    target = eps(Float64) / (2 * Float64(substeps))
    degree = 0
    omitted = scaled_bound
    while omitted > target
        degree += 1
        omitted *= scaled_bound / (degree + 1)
    end
    return degree, substeps
end

# A real half step on complex walkers uses an allocating mixed-type
# matrix product on Julia 1.10. Reuse the square orbital kernel there.
@inline function _fs_thc_halfstep!(out, half, orbitals)
    @static if VERSION < v"1.11"
        if half isa Matrix{Float64}
            return _lrfep_mul_real_complex!(out, half, orbitals)
        end
    end
    return mul!(out, half, orbitals)
end

function _fs_thc_apply_propagator!(Phi, P_half, P, scaled_diagonal, spin, degree, substeps)
    isempty(Phi) && return Phi
    base, acc, grid = spin.base, spin.acc, spin.left
    _fs_thc_halfstep!(base, P_half, Phi)
    for step in 1:substeps
        step == 1 || copyto!(base, acc)
        copyto!(acc, base)
        for order in degree:-1:1
            mul!(grid, transpose(P), acc)
            @inbounds for i in axes(grid, 2), mu in axes(grid, 1)
                grid[mu, i] *= scaled_diagonal[mu]
            end
            mul!(acc, P, grid, inv(Float64(order)), 0.0)
            axpy!(1.0, base, acc)
        end
    end
    _fs_thc_halfstep!(Phi, P_half, acc)
    return Phi
end

function _fs_ph_propagate!(::Val{:dense}, ws, scr, P_half, Phi_up, Phi_dn, col, imag_col, method=:adaptive, guard=4.0)
    @inbounds for i in eachindex(scr.field)
        scr.field[i] = complex(ws.assembled_batch[i, col], ws.assembled_batch[i, imag_col])
    end
    up = scr.up
    _fs_apply_propagator!(Phi_up, P_half, scr.field, up.t1, up.t2, up.acc)
    if !ws.same_spin
        dn = scr.dn
        _fs_apply_propagator!(Phi_dn, P_half, scr.field, dn.t1, dn.t2, dn.acc)
    end
    return true
end

function _fs_ph_propagate!(::Val{:thc}, ws, scr, P_half, Phi_up, Phi_dn, col, imag_col, method=:adaptive, guard=4.0)
    @inbounds for mu in eachindex(scr.field)
        scr.field[mu] = complex(ws.assembled_batch[mu, col], ws.assembled_batch[mu, imag_col])
    end
    bound = ws.gram_norm * maximum(abs, scr.field)
    (isfinite(bound) && bound < typemax(Int)) || return false
    fallback = method === :pure_t4_guarded && bound > guard
    fallback && (scr.fallbacks[] += 1)
    degree, substeps = method === :adaptive || fallback ? _fs_thc_taylor_orders(bound) : (method === :legacy_t6 ? 6 : 4, 1)
    substeps == 1 || (scr.field ./= substeps)
    _fs_thc_apply_propagator!(Phi_up, P_half, ws.P, scr.field, scr.up, degree, substeps)
    ws.same_spin || _fs_thc_apply_propagator!(Phi_dn, P_half, ws.P, scr.field, scr.dn, degree, substeps)
    return true
end

function _fs_ph_measure(::Val{:dense}, ws, scr, E_nn, h0_up, h0_dn, Phi_up, Phi_dn)
    dn = scr.dn
    return _fs_ph_local_energy(E_nn, h0_up, h0_dn, ws.up.stack, ws.same_spin ? nothing : ws.dn.stack,
        ws.signs, scr.up.theta, ws.same_spin ? nothing : dn.theta, scr.up.F, ws.same_spin ? nothing : dn.F,
        size(h0_up, 1), ws.same_spin ? size(h0_up, 1) : size(h0_dn, 1), ws.same_spin)
end

function _fs_thc_exchange_tile!(spin, rows, cols)
    forward = view(spin.forward, 1:length(rows), 1:length(cols))
    mul!(forward, view(spin.left, rows, :), view(spin.right, :, cols))
    rows == cols && return forward, forward
    backward = view(spin.backward, 1:length(cols), 1:length(rows))
    mul!(backward, view(spin.left, cols, :), view(spin.right, :, rows))
    return forward, backward
end

function _fs_thc_two_body(W, g, up, dn, same_spin, tile_size)
    e2 = zero(ComplexF64)
    exchange_up_scale = same_spin ? 2.0 : 1.0
    R = length(g)
    for j0 in 1:tile_size:R
        cols = j0:min(j0 + tile_size - 1, R)
        for i0 in 1:tile_size:j0
            rows = i0:min(i0 + tile_size - 1, R)
            up_forward, up_backward = _fs_thc_exchange_tile!(up, rows, cols)
            dn_forward, dn_backward = same_spin ? (nothing, nothing) : _fs_thc_exchange_tile!(dn, rows, cols)
            tile_energy = zero(ComplexF64)
            @inbounds for (j, nu) in enumerate(cols), (i, mu) in enumerate(rows)
                # The transition density is bilinear, including for complex walkers.
                exchange = exchange_up_scale * up_forward[i, j] * up_backward[j, i]
                same_spin || (exchange += dn_forward[i, j] * dn_backward[j, i])
                tile_energy += W[mu, nu] * (g[mu] * g[nu] - exchange)
            end
            e2 += i0 == j0 ? 0.5 * tile_energy : tile_energy
        end
    end
    return e2
end

function _fs_thc_one_body(h0_half, Phi, spin)
    isempty(Phi) && return zero(ComplexF64)
    mul!(spin.base, Phi, spin.inverse)
    energy = zero(ComplexF64)
    @inbounds for i in axes(Phi, 2), p in axes(Phi, 1)
        energy += h0_half[i, p] * spin.base[p, i]
    end
    return energy
end

function _fs_ph_measure(::Val{:thc}, ws, scr, E_nn, h0_up, h0_dn, Phi_up, Phi_dn)
    _fs_thc_project_spins!(ws, scr, Phi_up, Phi_dn)
    e_up = _fs_thc_one_body(h0_up, Phi_up, scr.up)
    e_dn = ws.same_spin ? e_up : _fs_thc_one_body(h0_dn, Phi_dn, scr.dn)
    return E_nn + e_up + e_dn + _fs_thc_two_body(ws.W, scr.g, scr.up, scr.dn, ws.same_spin, ws.tile_size)
end
