# Thermal mean fields and shifts of the auxiliary-field representation.

function _lrfep_fermi_dirac_rdm(eig, n_elec::Int, beta::Float64)
    M = length(eig.values)
    n_elec == 0 && return zeros(Float64, M, M)
    n_elec == M && return Matrix{Float64}(I, M, M)
    lo = minimum(eig.values) - 50.0 / max(beta, 1.0e-3) - 10.0
    hi = maximum(eig.values) + 50.0 / max(beta, 1.0e-3) + 10.0
    for _ in 1:64
        mu = 0.5 * (lo + hi)
        occ = 0.0
        @inbounds for e in eig.values
            occ += inv(1.0 + exp(clamp(beta * (e - mu), -60.0, 60.0)))
        end
        if occ < n_elec
            lo = mu
        else
            hi = mu
        end
    end
    mu = 0.5 * (lo + hi)
    occ_vec = Vector{Float64}(undef, M)
    @inbounds for i in 1:M
        occ_vec[i] = inv(1.0 + exp(clamp(beta * (eig.values[i] - mu), -60.0, 60.0)))
    end
    return eig.vectors * Diagonal(occ_vec) * transpose(eig.vectors)
end

function _lrfep_thermal_hf_rdms(factor::OrbitalLRFEPFactor, n_up::Int, n_dn::Int, beta::Float64;
    max_iter::Int=30, damping::Real=0.5, tol_scf::Real=1.0e-10
)
    M = factor.M
    H0 = copy(factor.H1_raw)
    if factor.shell_Q !== nothing && factor.shell_M !== nothing
        H0 .+= factor.shell_Q * factor.shell_M * transpose(factor.shell_Q)
    end
    H0_sym = Symmetric(0.5 .* (H0 .+ transpose(H0)))
    eig0 = eigen(H0_sym)
    gamma_up = _lrfep_fermi_dirac_rdm(eig0, n_up, beta)
    gamma_dn = n_dn == n_up ? copy(gamma_up) : _lrfep_fermi_dirac_rdm(eig0, n_dn, beta)

    factor.R_eff == 0 && return gamma_up, gamma_dn, true, 0

    P = factor.pivots
    C = factor.B_pos * transpose(factor.B_pos) - factor.B_neg * transpose(factor.B_neg)
    R = factor.R_eff
    damp = Float64(damping)
    G_up = Matrix{Float64}(undef, R, R)
    G_dn = Matrix{Float64}(undef, R, R)
    Pt_gamma = Matrix{Float64}(undef, R, M)
    s_vec = Vector{Float64}(undef, R)
    C_s = Vector{Float64}(undef, R)
    K_mat = Matrix{Float64}(undef, R, R)
    PK = Matrix{Float64}(undef, M, R)
    F_buf = Matrix{Float64}(undef, M, M)

    converged = false
    iters = 0
    for it in 1:max_iter
        iters = it
        gamma_tot = gamma_up .+ gamma_dn
        mul!(Pt_gamma, transpose(P), gamma_tot)
        @inbounds for mu in 1:R
            acc = 0.0
            for p in 1:M
                acc += Pt_gamma[mu, p] * P[p, mu]
            end
            s_vec[mu] = acc
        end
        mul!(C_s, C, s_vec)
        # Hartree J = P * Diagonal(C_s) * P'
        J_mat = (P .* transpose(C_s)) * transpose(P)

        function build_fock_spin!(F_out, gamma_s)
            mul!(Pt_gamma, transpose(P), gamma_s)
            mul!(G_up, Pt_gamma, P) # reuse G_up buffer
            @inbounds for j in 1:R, i in 1:R
                K_mat[i, j] = C[i, j] * G_up[i, j]
            end
            mul!(PK, P, K_mat)
            mul!(F_out, PK, transpose(P))
            @inbounds for j in 1:M, i in 1:M
                F_out[i, j] = H0_sym[i, j] + J_mat[i, j] - F_out[i, j]
            end
            return Symmetric(0.5 .* (F_out .+ transpose(F_out)))
        end

        F_up = build_fock_spin!(F_buf, gamma_up)
        gamma_up_new = _lrfep_fermi_dirac_rdm(eigen(F_up), n_up, beta)
        gamma_dn_new = if n_dn == n_up
            copy(gamma_up_new)
        else
            F_dn = build_fock_spin!(F_buf, gamma_dn)
            _lrfep_fermi_dirac_rdm(eigen(F_dn), n_dn, beta)
        end

        diff = max(opnorm(gamma_up_new - gamma_up), opnorm(gamma_dn_new - gamma_dn))
        gamma_up .= (1.0 - damp) .* gamma_up .+ damp .* gamma_up_new
        gamma_dn .= (1.0 - damp) .* gamma_dn .+ damp .* gamma_dn_new
        if diff < tol_scf
            converged = true
            break
        end
    end
    return gamma_up, gamma_dn, converged, iters
end

"""
    lrfep_hartree_center_factor(factor::OrbitalLRFEPFactor, n_up::Int, n_dn::Int, beta::Real;
                                max_iter=30, damping=0.5, tol_scf=1e-10) -> OrbitalLRFEPFactor

Shift the signed rank-one auxiliary channels around the thermal Hartree–Fock
saddle-point density expectation `s_mu = p_mu' * gamma_HF(beta) * p_mu` in the
fixed total-particle sector `N = n_up + n_dn`. Because `sum_i gamma_HF[i, i] = N`,
the identity subtraction cancels identically in every `(m_up, m_dn)` sector with
`m_up + m_dn == N`, preserving exactness while collapsing polar/ionic phase variance.
"""
function lrfep_hartree_center_factor(
    factor::OrbitalLRFEPFactor, n_up::Int, n_dn::Int, beta::Real;
    max_iter::Int=30, damping::Real=0.5, tol_scf::Real=1.0e-10
)::OrbitalLRFEPFactor
    _validate_isdf_spin(factor.M, n_up, n_dn)
    bf = _orbital_beta(beta)
    N = n_up + n_dn
    (N == 0 || factor.R_eff == 0) && return factor

    gamma_up, gamma_dn, _, _ = _lrfep_thermal_hf_rdms(factor, n_up, n_dn, bf; max_iter, damping, tol_scf)
    gamma_tot = gamma_up .+ gamma_dn
    P = factor.pivots
    M, R = factor.M, factor.R_eff
    s = Vector{Float64}(undef, R)
    @inbounds for mu in 1:R
        p_mu = view(P, :, mu)
        s[mu] = dot(p_mu, gamma_tot * p_mu)
    end
    per_elec = s ./ N
    response = factor.B_pos * (transpose(factor.B_pos) * s) -
               factor.B_neg * (transpose(factor.B_neg) * s)
    H1 = factor.H1_eff + (P .* transpose(response)) * transpose(P)
    H1 = 0.5 .* (H1 .+ transpose(H1))
    scalar = factor.E_nn - dot(s, response) / 2
    pivots = hcat(P, Matrix{Float64}(I, M, M))
    pos = vcat(factor.B_pos, repeat(-(transpose(per_elec) * factor.B_pos), M, 1))
    neg = vcat(factor.B_neg, repeat(-(transpose(per_elec) * factor.B_neg), M, 1))
    return OrbitalLRFEPFactor(M, factor.R_piv, R + M, factor.H1_raw, H1,
        scalar, pivots, pos, neg, factor.shell_Q, factor.shell_M)
end

struct _LRFEPCompactCentered
    factor::OrbitalLRFEPFactor
    pivot_nrm2::Vector{Float64}
    pivot_inv_nrm2::Vector{Float64}
    s_pos::Vector{Float64}
    s_neg::Vector{Float64}
    has_scalar_shift::Bool
end

function _lrfep_as_compact(c::_LRFEPCompactCentered)
    return c
end

function _lrfep_as_compact(factor::OrbitalLRFEPFactor)
    P = factor.pivots
    R = factor.R_eff
    nrm2 = Vector{Float64}(undef, R)
    inv_nrm2 = Vector{Float64}(undef, R)
    @inbounds for mu in 1:R
        v = 0.0
        for i in 1:size(P, 1)
            p = P[i, mu]
            v += p * p
        end
        nrm2[mu] = v
        inv_nrm2[mu] = iszero(v) ? 0.0 : inv(v)
    end
    return _LRFEPCompactCentered(factor, nrm2, inv_nrm2,
        zeros(size(factor.B_pos, 2)), zeros(size(factor.B_neg, 2)), false)
end

function _lrfep_build_compact_centered(factor::OrbitalLRFEPFactor, s::Vector{Float64}, N::Int)
    M, R = factor.M, factor.R_eff
    P = factor.pivots
    per_elec = s ./ N
    s_pos = transpose(factor.B_pos) * per_elec
    s_neg = transpose(factor.B_neg) * per_elec
    resp_pos = factor.B_pos * (transpose(factor.B_pos) * s)
    resp_neg = factor.B_neg * (transpose(factor.B_neg) * s)
    response = resp_pos .- resp_neg
    H1 = factor.H1_eff + (P .* transpose(response)) * transpose(P)
    H1 = 0.5 .* (H1 .+ transpose(H1))
    scalar = factor.E_nn - dot(s, response) / 2
    nrm2 = Vector{Float64}(undef, R)
    inv_nrm2 = Vector{Float64}(undef, R)
    @inbounds for mu in 1:R
        v = 0.0
        for i in 1:M
            p = P[i, mu]
            v += p * p
        end
        nrm2[mu] = v
        inv_nrm2[mu] = iszero(v) ? 0.0 : inv(v)
    end
    fac_out = OrbitalLRFEPFactor(M, factor.R_piv, R, factor.H1_raw, H1,
        scalar, P, factor.B_pos, factor.B_neg, factor.shell_Q, factor.shell_M)
    has_shift = any(!iszero, s_pos) || any(!iszero, s_neg)
    return _LRFEPCompactCentered(fac_out, nrm2, inv_nrm2, s_pos, s_neg, has_shift)
end

function _lrfep_build_compact_shifted(factor::OrbitalLRFEPFactor,
    theta_pos::AbstractVector{<:Real}, theta_neg::AbstractVector{<:Real}, N::Int)
    M, R = factor.M, factor.R_eff
    kp = size(factor.B_pos, 2)
    kn = size(factor.B_neg, 2)
    length(theta_pos) == kp || throw(DimensionMismatch("theta_pos length $(length(theta_pos)) != $kp"))
    length(theta_neg) == kn || throw(DimensionMismatch("theta_neg length $(length(theta_neg)) != $kn"))
    tp = Float64.(theta_pos)
    tn = Float64.(theta_neg)
    P = factor.pivots
    inv_N = N > 0 ? inv(Float64(N)) : 0.0
    s_pos = inv_N .* tp
    s_neg = inv_N .* tn
    response = zeros(Float64, R)
    if kp > 0 && R > 0
        mul!(response, factor.B_pos, tp, 1.0, 1.0)
    end
    if kn > 0 && R > 0
        mul!(response, factor.B_neg, tn, -1.0, 1.0)
    end
    H1 = factor.H1_eff + (P .* transpose(response)) * transpose(P)
    H1 = 0.5 .* (H1 .+ transpose(H1))
    scalar = factor.E_nn - 0.5 * (dot(tp, tp) - dot(tn, tn))
    nrm2 = Vector{Float64}(undef, R)
    inv_nrm2 = Vector{Float64}(undef, R)
    @inbounds for mu in 1:R
        v = 0.0
        for i in 1:M
            p = P[i, mu]
            v += p * p
        end
        nrm2[mu] = v
        inv_nrm2[mu] = iszero(v) ? 0.0 : inv(v)
    end
    fac_out = OrbitalLRFEPFactor(M, factor.R_piv, R, factor.H1_raw, H1,
        scalar, P, factor.B_pos, factor.B_neg, factor.shell_Q, factor.shell_M)
    has_shift = any(!iszero, s_pos) || any(!iszero, s_neg)
    return _LRFEPCompactCentered(fac_out, nrm2, inv_nrm2, s_pos, s_neg, has_shift)
end

function _lrfep_apply_centering_compact(factor::OrbitalLRFEPFactor, n_up::Int, n_dn::Int, beta::Float64, mode::Symbol)
    _validate_isdf_spin(factor.M, n_up, n_dn)
    N = n_up + n_dn
    (mode === :none || N == 0 || factor.R_eff == 0) && return _lrfep_as_compact(factor)
    mode === :contour && return lrfep_optimize_contour_shift(factor, n_up, n_dn, beta).centered
    P = factor.pivots
    M, R = factor.M, factor.R_eff
    if mode === :uniform
        centers = vec(sum(abs2, P; dims=1)) ./ M
        return _lrfep_build_compact_centered(factor, N .* centers, N)
    end
    gamma_up, gamma_dn, _, _ = _lrfep_thermal_hf_rdms(factor, n_up, n_dn, beta)
    gamma_tot = gamma_up .+ gamma_dn
    GP = gamma_tot * P
    s = Vector{Float64}(undef, R)
    @inbounds for mu in 1:R
        acc = 0.0
        for i in 1:M
            acc += P[i, mu] * GP[i, mu]
        end
        s[mu] = acc
    end
    return _lrfep_build_compact_centered(factor, s, N)
end

function _lrfep_center_sector_factor(factor, N)
    factor.R_eff == 0 && return factor
    H1, scalar, centers = _lrfep_center_spin_fields(factor, N)
    M = factor.M
    # All appended rank-one projectors commute with one another. Together
    # they contribute the common scalar phase/amplitude at the center of
    # the palindrome, including in partially filled spin sectors.
    pivots = hcat(factor.pivots, Matrix{Float64}(I, M, M))
    pos = vcat(factor.B_pos, repeat(-(centers' * factor.B_pos), M, 1))
    neg = vcat(factor.B_neg, repeat(-(centers' * factor.B_neg), M, 1))
    return OrbitalLRFEPFactor(M, factor.R_piv, factor.R_eff + M, factor.H1_raw, H1,
        scalar, pivots, pos, neg, factor.shell_Q, factor.shell_M)
end

function _lrfep_apply_centering(factor::OrbitalLRFEPFactor, n_up::Int, n_dn::Int, beta::Float64, mode::Symbol)
    mode === :none && return factor
    mode === :uniform && return _lrfep_center_sector_factor(factor, n_up + n_dn)
    return lrfep_hartree_center_factor(factor, n_up, n_dn, beta)
end
