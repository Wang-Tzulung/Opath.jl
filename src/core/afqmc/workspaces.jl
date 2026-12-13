# Choose dense or THC storage and allocate scratch space once per walker chunk.

function _fs_phaseless_backend(ham_or_factor, backend::Symbol)
    backend in (:auto, :dense, :thc) || throw(ArgumentError("backend must be :auto, :dense, or :thc"))
    if ham_or_factor isa ISDFHamiltonian
        backend === :thc && throw(ArgumentError(":thc backend requires an OrbitalLRFEPFactor"))
        return :dense
    end
    backend !== :auto && return backend
    factor = ham_or_factor
    has_channels = size(factor.B_pos, 2) + size(factor.B_neg, 2) > 0
    return factor.M >= 48 && factor.R_eff > 0 && has_channels ? :thc : :dense
end

function _fs_dense_spin_modes(modes, C_T)
    M, n_occ = size(C_T)
    k = length(modes)
    stack = Matrix{Float64}(undef, k * n_occ, M)
    force = Matrix{Float64}(undef, k, n_occ * M)
    if n_occ > 0
        for g in 1:k
            rotated = transpose(C_T) * modes[g]
            copyto!(view(stack, ((g - 1) * n_occ + 1):(g * n_occ), :), rotated)
            copyto!(view(force, g, :), vec(rotated))
        end
    end
    return (; stack, force)
end

function _fs_dense_spin_scratch(M, n_occ, k)
    return (; overlap=Matrix{ComplexF64}(undef, n_occ, n_occ),
        inverse=Matrix{ComplexF64}(undef, n_occ, n_occ),
        theta=Matrix{ComplexF64}(undef, M, n_occ), t1=Matrix{ComplexF64}(undef, M, n_occ),
        t2=Matrix{ComplexF64}(undef, M, n_occ), acc=Matrix{ComplexF64}(undef, M, n_occ),
        F=Matrix{ComplexF64}(undef, k * n_occ, n_occ))
end

function _fs_ph_workspace(::Val{:dense}, interactions, H0, E_nn, C_T_up, C_T_dn,
    same_spin, n_walkers, n_chunks)
    modes, signs = interactions
    M, n_up = size(C_T_up)
    n_dn = size(C_T_dn, 2)
    k = length(signs)
    gamma_tot = C_T_up * transpose(C_T_up)
    if same_spin
        gamma_tot .*= 2.0
    else
        gamma_tot .+= C_T_dn * transpose(C_T_dn)
    end
    _, H1_mf, e0_mf, v_bar = _fs_mean_field_decomp(H0, E_nn, modes, signs, gamma_tot)

    field_matrix = Matrix{Float64}(undef, M * M, k)
    for g in 1:k
        copyto!(view(field_matrix, :, g), vec(modes[g]))
    end
    up = _fs_dense_spin_modes(modes, C_T_up)
    dn = same_spin ? nothing : _fs_dense_spin_modes(modes, C_T_dn)
    scratches = [(;
        up=_fs_dense_spin_scratch(M, n_up, k),
        dn=same_spin ? nothing : _fs_dense_spin_scratch(M, n_dn, k),
        z=Vector{Float64}(undef, k), field=Matrix{ComplexF64}(undef, M, M),
    ) for _ in 1:n_chunks]
    return (; H1_mf, e0_mf, v_bar, signs, up, dn, same_spin, scratches, field_matrix,
        force_up=Matrix{Float64}(undef, n_up * M, 2 * n_walkers),
        force_dn=same_spin ? nothing : Matrix{Float64}(undef, n_dn * M, 2 * n_walkers),
        assembled_batch=Matrix{Float64}(undef, M * M, 2 * n_walkers))
end

function _fs_thc_gram_norm(P, gram=transpose(P) * P)
    gram_norm = opnorm(gram, Inf)
    if size(P, 1) < size(P, 2)
        # Both Gram matrices have largest eigenvalue ||P||₂².
        gram_norm = min(gram_norm, opnorm(P * transpose(P), Inf))
    end
    return gram_norm
end

function _fs_thc_mean_field_decomp(H0, E_nn, P, B_all, W, trial_grid_up, trial_grid_dn)
    # Signed normal ordering and mean-field shift (Danus fact 6c6c7cf63d399246).
    gram = transpose(P) * P
    gram_norm = _fs_thc_gram_norm(P, gram)
    gram .*= W
    H1_eff = copy(H0)
    mul!(H1_eff, P * gram, transpose(P), -0.5, 1.0)
    _sp_symmetrize!(H1_eff)

    g = vec(sum(abs2, trial_grid_up; dims=1))
    if trial_grid_dn === nothing
        g .*= 2.0
    else
        g .+= vec(sum(abs2, trial_grid_dn; dims=1))
    end
    v_bar = transpose(B_all) * g
    shifted_grid = W * g
    e0_mf = E_nn - 0.5 * dot(g, shifted_grid)
    H1_mf = copy(H1_eff)
    mul!(H1_mf, P .* transpose(shifted_grid), transpose(P), 1.0, 1.0)
    return H1_eff, _sp_symmetrize!(H1_mf), e0_mf, v_bar, gram_norm
end

function _fs_thc_spin_scratch(M, n_occ, R, tile_size)
    return (; overlap=Matrix{ComplexF64}(undef, n_occ, n_occ),
        inverse=Matrix{ComplexF64}(undef, n_occ, n_occ), theta=nothing,
        left=Matrix{ComplexF64}(undef, R, n_occ), right=Matrix{ComplexF64}(undef, n_occ, R),
        base=Matrix{ComplexF64}(undef, M, n_occ), acc=Matrix{ComplexF64}(undef, M, n_occ),
        forward=Matrix{ComplexF64}(undef, tile_size, tile_size),
        backward=Matrix{ComplexF64}(undef, tile_size, tile_size))
end

function _fs_ph_workspace(::Val{:thc}, factor::OrbitalLRFEPFactor, H0, E_nn, C_T_up, C_T_dn,
    same_spin, n_walkers, n_chunks)
    P, B_pos, B_neg = factor.pivots, factor.B_pos, factor.B_neg
    M, R = size(P)
    n_up, n_dn = size(C_T_up, 2), size(C_T_dn, 2)
    signs = vcat(fill(1, size(B_pos, 2)), fill(-1, size(B_neg, 2)))
    k = length(signs)
    B_all = hcat(B_pos, B_neg)
    W = B_pos * transpose(B_pos)
    mul!(W, B_neg, transpose(B_neg), -1.0, 1.0)
    _sp_symmetrize!(W)
    up = transpose(C_T_up) * P
    dn = same_spin ? nothing : transpose(C_T_dn) * P
    _, H1_mf, e0_mf, v_bar, gram_norm = _fs_thc_mean_field_decomp(H0, E_nn, P, B_all, W, up, dn)

    tile_size = min(R, 64)
    scratches = [(;
        up=_fs_thc_spin_scratch(M, n_up, R, tile_size),
        dn=same_spin ? nothing : _fs_thc_spin_scratch(M, n_dn, R, tile_size),
        z=Vector{Float64}(undef, k), field=Vector{ComplexF64}(undef, R),
        g=Vector{ComplexF64}(undef, R), fallbacks=Ref(0),
    ) for _ in 1:n_chunks]
    return (; H1_mf, e0_mf, v_bar, signs, P=ComplexF64.(P), W, gram_norm, tile_size,
        up=ComplexF64.(up), dn=same_spin ? nothing : ComplexF64.(dn), same_spin, scratches,
        field_matrix=B_all, G_batch=Matrix{Float64}(undef, R, 2 * n_walkers),
        assembled_batch=Matrix{Float64}(undef, R, 2 * n_walkers))
end
