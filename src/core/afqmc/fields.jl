# Signed fields, one-body shifts, local energy and force bias.

function _fs_extract_modes(factor::OrbitalLRFEPFactor)
    M = factor.M
    H0 = _sp_bare_one_body(factor)
    P = factor.pivots
    kp = size(factor.B_pos, 2)
    kn = size(factor.B_neg, 2)
    k = kp + kn
    modes = Vector{Matrix{Float64}}(undef, k)
    signs = Vector{Int}(undef, k)
    idx = 0
    for (B, s) in ((factor.B_pos, 1), (factor.B_neg, -1))
        for c in axes(B, 2)
            idx += 1
            L = (P .* transpose(view(B, :, c))) * transpose(P)
            modes[idx] = _isdf_symmetric_average.(L, transpose(L))
            signs[idx] = s
        end
    end
    return H0, factor.E_nn, modes, signs
end

function _fs_extract_modes(ham::ISDFHamiltonian)
    M = ham.M
    H0_raw, E_nn = _lrfep_isdf_factor_inputs(ham)
    H0 = _isdf_symmetric_average.(H0_raw, transpose(H0_raw))
    modes = Matrix{Float64}[]
    signs = Int[]
    for (lam, L) in zip(ham.lambdas, ham.L_ops)
        iszero(lam) && continue
        L_sym = _lrfep_symmetric_isdf_mode(L, M, 1.0e-12)
        all(iszero, L_sym) && continue
        push!(modes, sqrt(abs(lam)) .* L_sym)
        push!(signs, lam > 0 ? 1 : -1)
    end
    return H0, E_nn, modes, signs
end

function _fs_mean_field_decomp(H0::Matrix{Float64}, E_nn::Float64, modes::Vector{Matrix{Float64}},
    signs::Vector{Int}, gamma_tot::Matrix{Float64})
    M = size(H0, 1)
    k = length(modes)
    H1_eff = copy(H0)
    v_bar = Vector{Float64}(undef, k)
    H1_mf = copy(H0)
    sq_buf = Matrix{Float64}(undef, M, M)
    e0_mf = E_nn
    @inbounds for g in 1:k
        Lg = modes[g]
        sg = Float64(signs[g])
        mul!(sq_buf, Lg, Lg)
        @. H1_eff -= 0.5 * sg * sq_buf
        vg = dot(Lg, gamma_tot)
        v_bar[g] = vg
        e0_mf -= 0.5 * sg * vg * vg
        axpy!(sg * vg, Lg, H1_mf)
    end
    H1_mf .-= (H0 .- H1_eff)
    H1_eff = _isdf_symmetric_average.(H1_eff, transpose(H1_eff))
    H1_mf = _isdf_symmetric_average.(H1_mf, transpose(H1_mf))
    return H1_eff, H1_mf, e0_mf, v_bar
end

function _fs_ph_local_energy(
    E_nn::Float64, h0_half_up::Matrix{ComplexF64}, h0_half_dn::Union{Nothing,Matrix{ComplexF64}},
    L_stack_up::Matrix{Float64}, L_stack_dn::Union{Nothing,Matrix{Float64}}, signs::Vector{Int},
    Theta_up::Matrix{ComplexF64}, Theta_dn::Union{Nothing,Matrix{ComplexF64}},
    F_up::Matrix{ComplexF64}, F_dn::Union{Nothing,Matrix{ComplexF64}},
    n_up::Int, n_dn::Int, same_spin::Bool
)::ComplexF64
    e_up = zero(ComplexF64)
    @inbounds for i in 1:n_up, p in axes(Theta_up, 1)
        e_up += h0_half_up[i, p] * Theta_up[p, i]
    end
    e1 = complex(E_nn) + e_up
    if same_spin
        e1 += e_up
    elseif n_dn > 0
        e_dn = zero(ComplexF64)
        @inbounds for i in 1:n_dn, p in axes(Theta_dn, 1)
            e_dn += h0_half_dn[i, p] * Theta_dn[p, i]
        end
        e1 += e_dn
    end
    k = length(signs)
    k == 0 && return e1

    n_up > 0 && mul!(F_up, L_stack_up, Theta_up)
    if !same_spin && n_dn > 0
        mul!(F_dn, L_stack_dn, Theta_dn)
    end

    e2 = zero(ComplexF64)
    @inbounds for g in 1:k
        sg = Float64(signs[g])
        tr_up = zero(ComplexF64)
        tr_up2 = zero(ComplexF64)
        if n_up > 0
            off = (g - 1) * n_up
            for i in 1:n_up
                tr_up += F_up[off + i, i]
                for j in 1:n_up
                    tr_up2 += F_up[off + i, j] * F_up[off + j, i]
                end
            end
        end
        tr_dn = zero(ComplexF64)
        tr_dn2 = zero(ComplexF64)
        if same_spin
            tr_dn = tr_up
            tr_dn2 = tr_up2
        elseif n_dn > 0
            off = (g - 1) * n_dn
            for i in 1:n_dn
                tr_dn += F_dn[off + i, i]
                for j in 1:n_dn
                    tr_dn2 += F_dn[off + i, j] * F_dn[off + j, i]
                end
            end
        end
        tot = tr_up + tr_dn
        e2 += 0.5 * sg * (tot * tot - tr_up2 - tr_dn2)
    end
    return e1 + e2
end

function _fs_ph_theta_and_det!(O_inv_mat::Matrix{ComplexF64}, rhs::Matrix{ComplexF64},
    C_T::Matrix{Float64}, Phi::Matrix{ComplexF64},
    Theta::Union{Nothing,Matrix{ComplexF64}}, n_occ::Int)::ComplexF64
    n_occ == 0 && return one(ComplexF64)
    mul!(O_inv_mat, transpose(C_T), Phi)
    F = lu!(O_inv_mat; check=false)
    issuccess(F) || return zero(ComplexF64)
    det_val = one(ComplexF64)
    @inbounds for i in 1:n_occ
        det_val *= F.U[i, i]
        F.ipiv[i] != i && (det_val = -det_val)
    end
    (isfinite(det_val) && abs(det_val) > 1.0e-300) || return zero(ComplexF64)
    fill!(rhs, zero(ComplexF64))
    @inbounds for i in 1:n_occ
        rhs[i, i] = one(ComplexF64)
    end
    ldiv!(F, rhs)
    Theta === nothing || mul!(Theta, Phi, rhs)
    return det_val
end

function _fs_apply_propagator!(Phi::Matrix{ComplexF64}, P_half::Matrix{Float64},
    V_mat::Matrix{ComplexF64}, tmp1::Matrix{ComplexF64}, tmp2::Matrix{ComplexF64},
    acc::Matrix{ComplexF64})
    size(Phi, 2) == 0 && return Phi
    mul!(tmp1, P_half, Phi)
    copyto!(acc, tmp1)
    inv_f = 1.0
    for order in 1:6
        inv_f /= order
        mul!(tmp2, V_mat, tmp1)
        axpy!(inv_f, tmp2, acc)
        copyto!(tmp1, tmp2)
    end
    mul!(Phi, P_half, acc)
    return Phi
end

function _fs_pack_theta!(batch, Theta, col::Int, imag_col::Int, valid::Bool)
    if valid
        i = 0
        @inbounds for p in axes(Theta, 1), occ in axes(Theta, 2)
            i += 1
            value = Theta[p, occ]
            batch[i, col] = real(value)
            batch[i, imag_col] = imag(value)
        end
    else
        fill!(view(batch, :, col), 0.0)
        fill!(view(batch, :, imag_col), 0.0)
    end
    return nothing
end

function _fs_for_walkers(f, n::Int, max_chunks::Int)
    n_chunks = min(n, max_chunks)
    if n_chunks > 1
        @threads for chunk in 1:n_chunks
            for i in _sp_chunk_indices(n, chunk, n_chunks)
                f(i, chunk)
            end
        end
    else
        for i in 1:n
            f(i, 1)
        end
    end
    return nothing
end

# Each sign channel has its own Euclidean ball. A fixed radius also preserves
# the shift when zero modes are appended to an equivalent representation.
function _fs_clip_force_bias!(bias, channels, cap, alpha, mixed, col, imag_col, reference)
    for indices in channels
        @inbounds for g in indices
            bias[g] = -alpha[g] * (complex(mixed[g,col], mixed[g,imag_col]) - reference[g])
        end
        magnitude = norm(view(bias, indices))
        if magnitude > cap
            scale = cap / magnitude
            @inbounds for g in indices
                bias[g] *= scale
            end
        end
    end
    return bias
end
