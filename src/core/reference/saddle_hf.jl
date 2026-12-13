# Signed THC/ISDF Hartree-Fock saddle-point reference solver and zero-allocation Fock kernels.

# Deterministic saddle-point Hartree-Fock, THC/DF-MP2, THC/DF-dRPA, and composite active-space helpers.
# Works directly on OrbitalLRFEPFactor (including signed B_pos / B_neg channels) and ISDFHamiltonian.

function _sp_as_factor(factor::OrbitalLRFEPFactor)::OrbitalLRFEPFactor
    return factor
end

function _sp_as_factor(ham::ISDFHamiltonian)::OrbitalLRFEPFactor
    return build_orbital_lrfep_factor(ham; representation=:auto)
end

function _sp_is_symmetric_tol(L::Matrix{Float64}, tol::Float64)
    issymmetric(L) && return true
    scale = maximum(abs, L; init=0.0)
    scale == 0.0 && return true
    norm_sq, asym_sq = 0.0, 0.0
    @inbounds for j in axes(L, 2)
        norm_sq += (L[j, j] / scale)^2
        for i in 1:(j - 1)
            u, v = L[i, j] / scale, L[j, i] / scale
            norm_sq += u^2 + v^2
            asym_sq += 2.0 * (u - v)^2
        end
    end
    return asym_sq <= tol^2 * norm_sq
end

function _sp_symmetrize!(A::Matrix{Float64})
    @inbounds for j in axes(A, 2), i in 1:(j - 1)
        v = _isdf_symmetric_average(A[i, j], A[j, i])
        A[i, j] = A[j, i] = v
    end
    return A
end

function _sp_extract_isdf_modes(ham::ISDFHamiltonian)
    M = ham.M
    H0, E_nn = _lrfep_isdf_factor_inputs(ham)
    pos_modes = Matrix{Float64}[]
    neg_modes = Matrix{Float64}[]
    for (lam, L) in zip(ham.lambdas, ham.L_ops)
        iszero(lam) && continue
        size(L) == (M, M) || throw(DimensionMismatch("ISDF mode matrix size mismatch"))
        all(isfinite, L) && _sp_is_symmetric_tol(L, 1.0e-12) ||
            throw(ArgumentError("ISDF mode matrices must be finite and symmetric"))
        all(iszero, L) && continue
        mode = abs(lam) == 1.0 ? L : sqrt(abs(lam)) .* _isdf_symmetric_average.(L, transpose(L))
        if lam > 0
            push!(pos_modes, mode)
        else
            push!(neg_modes, mode)
        end
    end
    k_pos = length(pos_modes)
    k_neg = length(neg_modes)
    modes = vcat(pos_modes, neg_modes)
    signs = vcat(fill(1, k_pos), fill(-1, k_neg))
    return (; H0, E_nn, modes, signs, k_pos, k_neg)
end

_sp_chunk_indices(n, part, parts) =
    (fld(n * (part - 1), parts) + 1):fld(n * part, parts)

function _sp_isdf_fock_buffers(M, nmodes, restricted, nx_up, nx_dn)
    # Keep the same reduction groups across thread counts.
    nchunks = nmodes >= 16 ? 4 : 1
    return [(
        F_up=zeros(M, M), F_dn=restricted ? zeros(0, 0) : zeros(M, M),
        J=zeros(M, M), tmp=zeros(M, M), X_up=zeros(M, nx_up),
        X_dn=restricted ? zeros(M, 0) : zeros(M, nx_dn),
    ) for _ in 1:nchunks]
end

function _sp_occupied_factor(C::Matrix{Float64}, occ::Vector{Float64})
    keep = findall(>(1.0e-14), occ)
    isempty(keep) && return zeros(Float64, size(C, 1), 0)
    X = Matrix{Float64}(undef, size(C, 1), length(keep))
    @inbounds for (j, p) in enumerate(keep)
        s = sqrt(occ[p])
        for i in axes(C, 1)
            X[i, j] = C[i, p] * s
        end
    end
    return X
end

function _sp_fock_matrices_isdf(
    H0::Matrix{Float64}, modes::Vector{Matrix{Float64}}, signs::Vector{Int},
    gamma_up::Matrix{Float64}, gamma_dn::Matrix{Float64}, same_spin::Bool,
    X_up::Matrix{Float64}, X_dn::Matrix{Float64}, gamma_factored::Bool,
    bufs::NTuple{6,Matrix{Float64}}
)
    # The κ-OOMP2 caller reuses a single set of scratch matrices for both Fock builds.
    F_up, F_dn, J, tmp, X_up_buf, X_dn_buf = bufs
    chunk = (; F_up, F_dn, J, tmp, X_up=X_up_buf, X_dn=X_dn_buf)
    return _sp_fock_matrices_isdf(H0, modes, signs, gamma_up, gamma_dn, same_spin,
        X_up, X_dn, gamma_factored, (chunk,))
end

function _sp_fock_matrices_isdf(
    H0::Matrix{Float64}, modes::Vector{Matrix{Float64}}, signs::Vector{Int},
    gamma_up::Matrix{Float64}, gamma_dn::Matrix{Float64}, same_spin::Bool,
    X_up::Matrix{Float64}, X_dn::Matrix{Float64}, gamma_factored::Bool,
    bufs
)
    M = size(H0, 1)
    F_up, F_dn, J_mat = bufs[1].F_up, bufs[1].F_dn, bufs[1].J
    if isempty(modes)
        copyto!(F_up, H0)
        same_spin || copyto!(F_dn, H0)
        return Symmetric(F_up), same_spin ? Symmetric(F_up) : Symmetric(F_dn)
    end
    function accumulate_chunk(chunk)
        buf = bufs[chunk]
        fill!(buf.J, 0.0)
        fill!(buf.F_up, 0.0)
        same_spin || fill!(buf.F_dn, 0.0)
        xu, xd = size(X_up, 2), size(X_dn, 2)
        use_x_up = gamma_factored && xu <= size(buf.X_up, 2)
        use_x_dn = gamma_factored && xd <= size(buf.X_dn, 2)
        tmp_x_up = view(buf.X_up, :, 1:(use_x_up ? xu : 0))
        tmp_x_dn = same_spin ? tmp_x_up : view(buf.X_dn, :, 1:(use_x_dn ? xd : 0))
        @inbounds for idx in _sp_chunk_indices(length(modes), chunk, length(bufs))
            Lg = modes[idx]
            weight = Float64(signs[idx])
            c_tot = same_spin ? 2.0 * dot(Lg, gamma_up) : (dot(Lg, gamma_up) + dot(Lg, gamma_dn))
            axpy!(weight * c_tot, Lg, buf.J)
            _sp_isdf_exchange!(buf.F_up, Lg, gamma_up, X_up, buf.tmp, tmp_x_up, use_x_up, weight)
            same_spin || _sp_isdf_exchange!(buf.F_dn, Lg, gamma_dn, X_dn, buf.tmp, tmp_x_dn, use_x_dn, weight)
        end
        return nothing
    end
    if length(bufs) > 1 && Threads.nthreads() > 1
        Threads.@threads for chunk in eachindex(bufs)
            accumulate_chunk(chunk)
        end
    else
        foreach(accumulate_chunk, eachindex(bufs))
    end
    for chunk in 2:length(bufs)
        axpy!(1.0, bufs[chunk].J, J_mat)
        axpy!(1.0, bufs[chunk].F_up, F_up)
        same_spin || axpy!(1.0, bufs[chunk].F_dn, F_dn)
    end
    @inbounds for j in 1:M, i in 1:j
        h = H0[i, j] + _isdf_symmetric_average(J_mat[i, j], J_mat[j, i])
        F_up[i, j] = h - F_up[i, j]
        same_spin || (F_dn[i, j] = h - F_dn[i, j])
    end
    return Symmetric(F_up), same_spin ? Symmetric(F_up) : Symmetric(F_dn)
end

function _sp_isdf_exchange!(K, L, gamma, X, tmp, tmp_x, use_x, weight)
    if use_x
        if !isempty(X)
            mul!(tmp_x, L, X)
            BLAS.syrk!('U', 'N', weight, tmp_x, 1.0, K)
        end
    else
        mul!(tmp, L, gamma)
        mul!(K, tmp, transpose(L), weight, 1.0)
    end
    return nothing
end

function _sp_validate_beta(beta::Real)::Float64
    bf = Float64(beta)
    !isnan(bf) && bf > 0.0 || throw(ArgumentError("beta must be positive (finite or Inf)"))
    return bf
end

function _sp_bare_one_body(factor::OrbitalLRFEPFactor)::Matrix{Float64}
    H0 = copy(factor.H1_raw)
    if factor.shell_Q !== nothing && factor.shell_M !== nothing
        mul!(H0, factor.shell_Q * factor.shell_M, transpose(factor.shell_Q), 1.0, 1.0)
    end
    return _isdf_symmetric_average.(H0, transpose(H0))
end

@inline function _sp_fermi_occ(de::Float64, beta::Float64)::Float64
    x = beta * de
    x >= 60.0 && return 0.0
    x <= -60.0 && return 1.0
    return inv(1.0 + exp(x))
end

function _sp_occupations(eig, n_elec::Int, beta::Float64)
    vals = eig.values
    M = length(vals)
    occ = Vector{Float64}(undef, M)
    if n_elec == 0
        fill!(occ, 0.0)
        return occ, vals[1] - 10.0, 0.0
    elseif n_elec == M
        fill!(occ, 1.0)
        return occ, vals[M] + 10.0, 0.0
    end
    if isinf(beta)
        @inbounds for p in 1:M
            occ[p] = p <= n_elec ? 1.0 : 0.0
        end
        mu = 0.5 * (vals[n_elec] + vals[n_elec + 1])
        return occ, mu, 0.0
    end
    lo = minimum(vals) - 50.0 / max(beta, 1.0e-3) - 10.0
    hi = maximum(vals) + 50.0 / max(beta, 1.0e-3) + 10.0
    for _ in 1:72
        mu = 0.5 * (lo + hi)
        s = 0.0
        @inbounds for e in vals
            s += _sp_fermi_occ(e - mu, beta)
        end
        if s < n_elec
            lo = mu
        else
            hi = mu
        end
    end
    mu = 0.5 * (lo + hi)
    entropy = 0.0
    @inbounds for p in 1:M
        f = _sp_fermi_occ(vals[p] - mu, beta)
        occ[p] = f
        if f > 1.0e-15 && f < 1.0 - 1.0e-15
            entropy -= f * log(f) + (1.0 - f) * log1p(-f)
        end
    end
    return occ, mu, entropy
end

function _sp_fock_matrices(
    H0::Matrix{Float64}, P::Matrix{Float64}, C_chan::Matrix{Float64},
    gamma_up::Matrix{Float64}, gamma_dn::Matrix{Float64}, same_spin::Bool,
    bufs
)
    M, R = size(P)
    F_up, F_dn, Pt_g, G_buf, K_buf, PK, s_vec, C_s = bufs
    if R == 0
        copyto!(F_up, H0)
        same_spin || copyto!(F_dn, H0)
        return Symmetric(F_up), same_spin ? Symmetric(F_up) : Symmetric(F_dn)
    end
    mul!(Pt_g, transpose(P), gamma_up)
    mul!(G_buf, Pt_g, P)
    spin_scale = same_spin ? 2.0 : 1.0
    @inbounds for mu in 1:R
        s_vec[mu] = spin_scale * G_buf[mu, mu]
    end
    @. K_buf = C_chan * G_buf
    mul!(PK, P, K_buf)
    mul!(F_up, PK, transpose(P), -1.0, 0.0)

    if !same_spin
        mul!(Pt_g, transpose(P), gamma_dn)
        mul!(G_buf, Pt_g, P)
        @inbounds for mu in 1:R
            s_vec[mu] += G_buf[mu, mu]
        end
        @. K_buf = C_chan * G_buf
        mul!(PK, P, K_buf)
        mul!(F_dn, PK, transpose(P), -1.0, 0.0)
    end

    # Both spin blocks share the Coulomb term, so scale the pivot columns once.
    mul!(C_s, C_chan, s_vec)
    @inbounds for j in 1:R, i in 1:M
        PK[i, j] = P[i, j] * C_s[j]
    end
    mul!(F_up, PK, transpose(P), 1.0, 1.0)
    F_up .+= H0
    _sp_symmetrize!(F_up)
    if !same_spin
        mul!(F_dn, PK, transpose(P), 1.0, 1.0)
        F_dn .+= H0
        _sp_symmetrize!(F_dn)
    end
    return Symmetric(F_up), same_spin ? Symmetric(F_up) : Symmetric(F_dn)
end

# Molecular and periodic HF share the same coefficient rejection threshold.
_sp_diis_weights(errors; regularize::Bool=false) =
    _pulay_weights(errors; regularize, weight_limit=25.0)

function _sp_diis_extrapolate(f_hist::Vector{Tuple{Matrix{Float64},Matrix{Float64},Vector{Float64}}};
    regularize::Bool=false)
    weights = _sp_diis_weights(map(last, f_hist); regularize)
    weights === nothing && return nothing
    M = size(f_hist[1][1], 1)
    restricted = f_hist[1][1] === f_hist[1][2]
    F_up = zeros(Float64, M, M)
    F_dn = restricted ? F_up : zeros(Float64, M, M)
    @inbounds for k in eachindex(weights)
        wk = weights[k]
        axpy!(wk, f_hist[k][1], F_up)
        restricted || axpy!(wk, f_hist[k][2], F_dn)
    end
    _sp_symmetrize!(F_up)
    restricted || _sp_symmetrize!(F_dn)
    return F_up, F_dn
end

"""
    lrfep_saddle_hf(factor_or_ham, n_up::Int, n_dn::Int;
                    beta=Inf, max_iter=120, tol_scf=1e-11, damping=0.5,
                    use_diis=true, diis_space=8, unrestricted=false, mix_angle=0.0)

Solve the zero-temperature (`beta=Inf`) or finite-temperature (`0 < beta < Inf`)
Hartree-Fock saddle-point equations (with full exchange) directly on an
`OrbitalLRFEPFactor` or `ISDFHamiltonian`. Uses Pulay DIIS in the commutator residual
and returns orbital energies, MO coefficients, density matrices, variational energy,
entropy, and Helmholtz free energy. If the initial `max_iter` iterations do not
converge, restart from the best orbital density with adaptive damping and a
temporary virtual level shift at zero temperature.
"""
function lrfep_saddle_hf(
    factor_or_ham::Union{OrbitalLRFEPFactor,ISDFHamiltonian}, n_up::Int, n_dn::Int;
    beta::Real=Inf,
    max_iter::Int=120,
    tol_scf::Real=1.0e-11,
    damping::Real=0.5,
    use_diis::Bool=true,
    diis_space::Int=8,
    unrestricted::Bool=false,
    mix_angle::Real=0.0,
)
    t0 = time_ns()
    isdf_data = factor_or_ham isa ISDFHamiltonian ? _sp_extract_isdf_modes(factor_or_ham) : nothing
    factor = isdf_data === nothing ? (factor_or_ham::OrbitalLRFEPFactor) : nothing
    M = isdf_data === nothing ? factor.M : (factor_or_ham::ISDFHamiltonian).M
    R = isdf_data === nothing ? factor.R_eff : length(isdf_data.modes)
    E_nn = isdf_data === nothing ? factor.E_nn : isdf_data.E_nn
    _validate_isdf_spin(M, n_up, n_dn)
    bf = _sp_validate_beta(beta)
    max_iter >= 1 || throw(ArgumentError("max_iter must be >= 1"))
    tol = _lrfep_positive(tol_scf, "tol_scf")
    damp = Float64(damping)
    0.0 < damp <= 1.0 || throw(ArgumentError("damping must lie in (0, 1]"))
    diis_space >= 2 || throw(ArgumentError("diis_space must be >= 2"))

    H0 = isdf_data === nothing ? _sp_bare_one_body(factor) : isdf_data.H0
    eig0 = eigen(Symmetric(H0))
    restricted = !unrestricted && (n_up == n_dn)

    C_up = Matrix(eig0.vectors)
    C_dn = copy(C_up)
    if unrestricted && n_up == n_dn && mix_angle != 0.0 && 1 <= n_up < M
        theta = Float64(mix_angle)
        c, s = cos(theta), sin(theta)
        v1 = copy(view(eig0.vectors, :, n_up))
        v2 = copy(view(eig0.vectors, :, n_up + 1))
        @. C_up[:, n_up] = c * v1 + s * v2
        @. C_up[:, n_up + 1] = -s * v1 + c * v2
        @. C_dn[:, n_up] = c * v1 - s * v2
        @. C_dn[:, n_up + 1] = s * v1 + c * v2
    end

    occ_up, mu_up, ent_up = _sp_occupations(eig0, n_up, bf)
    occ_dn, mu_dn, ent_dn = n_dn == n_up ? (copy(occ_up), mu_up, ent_up) : _sp_occupations(eig0, n_dn, bf)
    gamma_up = (C_up .* transpose(occ_up)) * transpose(C_up)
    gamma_dn = restricted ? copy(gamma_up) : (C_dn .* transpose(occ_dn)) * transpose(C_dn)
    eps_up = copy(eig0.values)
    eps_dn = copy(eig0.values)

    if R == 0
        e_el = 0.5 * (dot(gamma_up, H0 .+ H0) + dot(gamma_dn, H0 .+ H0))
        energy = E_nn + e_el
        entropy = ent_up + ent_dn
        free_energy = isinf(bf) ? energy : energy - entropy / bf
        return (; energy, free_energy, entropy, mu_up, mu_dn, eps_up, eps_dn,
            occ_up, occ_dn, C_up, C_dn, gamma_up, gamma_dn,
            F_up=copy(H0), F_dn=copy(H0), converged=true, iters=0, grad_norm=0.0,
            beta=bf, elapsed_sec=(time_ns() - t0) * 1.0e-9)
    end

    if isdf_data === nothing
        P = factor.pivots
        C_chan = factor.B_pos * transpose(factor.B_pos) - factor.B_neg * transpose(factor.B_neg)
        bufs = (
            Matrix{Float64}(undef, M, M),
            Matrix{Float64}(undef, M, M),
            Matrix{Float64}(undef, R, M),
            Matrix{Float64}(undef, R, R),
            Matrix{Float64}(undef, R, R),
            Matrix{Float64}(undef, M, R),
            Vector{Float64}(undef, R),
            Vector{Float64}(undef, R),
        )
        isdf_bufs = nothing
        X_up = zeros(Float64, 0, 0)
        X_dn = zeros(Float64, 0, 0)
    else
        P = zeros(Float64, 0, 0)
        C_chan = zeros(Float64, 0, 0)
        bufs = nothing
        X_up = _sp_occupied_factor(C_up, occ_up)
        X_dn = restricted ? X_up : _sp_occupied_factor(C_dn, occ_dn)
        nx_up = isinf(bf) ? min(n_up, M ÷ 2) : M ÷ 2
        nx_dn = isinf(bf) ? min(n_dn, M ÷ 2) : M ÷ 2
        isdf_bufs = _sp_isdf_fock_buffers(M, R, restricted, nx_up, nx_dn)
    end
    gamma_factored = true

    hist = Tuple{Matrix{Float64},Matrix{Float64},Vector{Float64}}[]
    converged = false
    iters = 0
    grad_norm = Inf
    prev_energy = NaN
    prev_grad = Inf
    best_energy = Inf
    best_gamma_up = similar(gamma_up)
    best_gamma_dn = restricted ? best_gamma_up : similar(gamma_dn)
    best_X_up, best_X_dn = X_up, X_dn
    best_ent_up, best_ent_dn = ent_up, ent_dn
    recovery_damp = 0.45
    residual_checkpoint = Inf
    recovery_iters = max(2 * max_iter, 240)
    total_iters = max_iter + recovery_iters

    for it in 1:total_iters
        recovery = it - max_iter
        if recovery == 1
            if isfinite(best_energy)
                copyto!(gamma_up, best_gamma_up)
                copyto!(gamma_dn, best_gamma_dn)
                X_up, X_dn = best_X_up, best_X_dn
                ent_up, ent_dn = best_ent_up, best_ent_dn
                gamma_factored = true
            end
            empty!(hist)
            prev_energy, prev_grad = NaN, Inf
        end
        iters = it
        F_up_sym, F_dn_sym = isdf_data === nothing ?
            _sp_fock_matrices(H0, P, C_chan, gamma_up, gamma_dn, restricted, bufs) :
            _sp_fock_matrices_isdf(H0, isdf_data.modes, isdf_data.signs,
                gamma_up, gamma_dn, restricted, X_up, X_dn, gamma_factored, isdf_bufs)
        F_up_cur = Matrix(F_up_sym)
        F_dn_cur = restricted ? F_up_cur : Matrix(F_dn_sym)

        res_up = F_up_cur * gamma_up - gamma_up * F_up_cur
        if restricted
            grad_norm = norm(res_up)
            err_vec = vec(res_up)
        else
            res_dn = F_dn_cur * gamma_dn - gamma_dn * F_dn_cur
            grad_norm = sqrt(sum(abs2, res_up) + sum(abs2, res_dn))
            err_vec = vcat(vec(res_up), vec(res_dn))
        end

        e_up = dot(gamma_up, H0) + dot(gamma_up, F_up_cur)
        e_dn = restricted ? e_up : dot(gamma_dn, H0) + dot(gamma_dn, F_dn_cur)
        e_cur = E_nn + 0.5 * (e_up + e_dn)
        objective = isinf(bf) ? e_cur : e_cur - (ent_up + ent_dn) / bf
        if gamma_factored && objective < best_energy
            best_energy = objective
            copyto!(best_gamma_up, gamma_up)
            restricted || copyto!(best_gamma_dn, gamma_dn)
            best_X_up, best_X_dn = X_up, X_dn
            best_ent_up, best_ent_dn = ent_up, ent_dn
        end
        if grad_norm < tol && (it > 1 && isfinite(prev_energy) && abs(e_cur - prev_energy) < tol)
            # A commuting density can occupy the wrong eigenvectors, particularly
            # when the occupied and virtual levels exchanged at the previous step.
            if _sp_scf_fixed_point(F_up_cur, gamma_up, n_up, bf, tol) &&
                (restricted || _sp_scf_fixed_point(F_dn_cur, gamma_dn, n_dn, bf, tol))
                converged = true
                break
            end
        end
        it == total_iters && break
        it == max_iter && continue

        shift = if recovery > 0 && isinf(bf)
            recovery <= 8 ? 0.25 : (recovery <= 24 ? 0.1 : 0.0)
        else
            0.0
        end
        if recovery > 0
            energy_rise = e_cur > prev_energy + max(16 * tol, 1.0e-8 * abs(e_cur))
            residual_rise = grad_norm > 1.5 * prev_grad && grad_norm > 10 * tol
            stalled = recovery % 8 == 0 && grad_norm > 0.8 * residual_checkpoint
            if energy_rise || residual_rise || stalled || recovery == 25
                empty!(hist)
                recovery_damp = max(0.005, 0.6 * recovery_damp)
            elseif grad_norm < 0.8 * prev_grad
                recovery_damp = min(0.65, 1.12 * recovery_damp)
            end
            recovery % 8 == 0 && (residual_checkpoint = grad_norm)
        end
        prev_energy, prev_grad = e_cur, grad_norm

        ext = nothing
        if use_diis
            push!(hist, (F_up_cur, F_dn_cur, err_vec))
            length(hist) > diis_space && popfirst!(hist)
            length(hist) >= 2 && (ext = _sp_diis_extrapolate(hist; regularize=recovery > 0))
        end
        F_ext_up, F_ext_dn = ext === nothing ? (F_up_cur, F_dn_cur) : ext

        eig_up = eigen(Symmetric(iszero(shift) ? F_ext_up : F_ext_up .- shift .* gamma_up))
        occ_up_new, _, ent_up_new = _sp_occupations(eig_up, n_up, bf)
        gamma_up_new = (eig_up.vectors .* transpose(occ_up_new)) * transpose(eig_up.vectors)

        if restricted
            gamma_dn_new = copy(gamma_up_new)
            eig_dn, occ_dn_new, ent_dn_new = eig_up, occ_up_new, ent_up_new
        else
            eig_dn = eigen(Symmetric(iszero(shift) ? F_ext_dn : F_ext_dn .- shift .* gamma_dn))
            occ_dn_new, _, ent_dn_new = _sp_occupations(eig_dn, n_dn, bf)
            gamma_dn_new = (eig_dn.vectors .* transpose(occ_dn_new)) * transpose(eig_dn.vectors)
        end

        weight = recovery > 0 ? recovery_damp : damp
        full_step = if recovery <= 0
            weight == 1.0 || (use_diis && length(hist) >= 2)
        else
            ext !== nothing
        end
        if full_step
            gamma_up = gamma_up_new
            gamma_dn = gamma_dn_new
            ent_up, ent_dn = ent_up_new, ent_dn_new
            gamma_factored = true
            if isdf_data !== nothing
                X_up = _sp_occupied_factor(eig_up.vectors, occ_up_new)
                X_dn = restricted ? X_up : _sp_occupied_factor(eig_dn.vectors, occ_dn_new)
            end
        else
            @. gamma_up = (1.0 - weight) * gamma_up + weight * gamma_up_new
            @. gamma_dn = (1.0 - weight) * gamma_dn + weight * gamma_dn_new
            gamma_factored = false
        end
    end

    if !converged && isfinite(best_energy)
        gamma_up, gamma_dn = best_gamma_up, best_gamma_dn
        X_up, X_dn = best_X_up, best_X_dn
        gamma_factored = true
    end

    # Variational final evaluation of Fock, canonical eigenvalues, and energy at the converged density
    F_up_sym, F_dn_sym = isdf_data === nothing ?
        _sp_fock_matrices(H0, P, C_chan, gamma_up, gamma_dn, restricted, bufs) :
        _sp_fock_matrices_isdf(H0, isdf_data.modes, isdf_data.signs,
            gamma_up, gamma_dn, restricted, X_up, X_dn, gamma_factored, isdf_bufs)
    F_up = Matrix(F_up_sym)
    F_dn = restricted ? copy(F_up) : Matrix(F_dn_sym)
    eig_up_final = eigen(Symmetric(F_up))
    occ_up, mu_up, ent_up = _sp_occupations(eig_up_final, n_up, bf)
    C_up = Matrix(eig_up_final.vectors)
    eps_up = eig_up_final.values
    if restricted
        eig_dn_final = eig_up_final
        occ_dn, mu_dn, ent_dn = copy(occ_up), mu_up, ent_up
        C_dn = copy(C_up)
        eps_dn = copy(eps_up)
    else
        eig_dn_final = eigen(Symmetric(F_dn))
        occ_dn, mu_dn, ent_dn = _sp_occupations(eig_dn_final, n_dn, bf)
        C_dn = Matrix(eig_dn_final.vectors)
        eps_dn = eig_dn_final.values
    end

    res_up = F_up * gamma_up - gamma_up * F_up
    grad_norm = restricted ? norm(res_up) : sqrt(sum(abs2, res_up) + sum(abs2, F_dn * gamma_dn - gamma_dn * F_dn))
    energy = E_nn + 0.5 * (dot(gamma_up, H0 .+ F_up) + dot(gamma_dn, H0 .+ F_dn))
    entropy = ent_up + ent_dn
    free_energy = isinf(bf) ? energy : energy - entropy / bf

    return (; energy, free_energy, entropy, mu_up, mu_dn, eps_up, eps_dn,
        occ_up, occ_dn, C_up, C_dn, gamma_up, gamma_dn, F_up, F_dn,
        converged, iters, grad_norm, beta=bf, elapsed_sec=(time_ns() - t0) * 1.0e-9)
end

function _sp_scf_fixed_point(F, gamma, n_elec, beta, tol)
    eig = eigen(Symmetric(F))
    occ, _, _ = _sp_occupations(eig, n_elec, beta)
    updated = (eig.vectors .* transpose(occ)) * transpose(eig.vectors)
    return norm(updated - gamma) <= 10 * tol
end


"""Audit the fitted Hamiltonian HF energy and its signed error against an optional reference."""
function lrfep_hamiltonian_fidelity(factor, n_up, n_dn; reference_hf=nothing, kwargs...)
    hf = lrfep_saddle_hf(factor, n_up, n_dn; kwargs...)
    return (; E_hf_factor=hf.energy, reference_hf,
        error=isnothing(reference_hf) ? nothing : hf.energy - reference_hf, hf.converged)
end
