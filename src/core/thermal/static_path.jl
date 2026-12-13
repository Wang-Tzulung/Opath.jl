# Static-path diagnostic. The energy estimator fails a one-electron check.

function _fs_spa_canonical_occ(evals::AbstractVector{ComplexF64}, n_occ::Int, beta::Float64)
    M = length(evals)
    n_occ == 0 && return 0.0 + 0.0im, zeros(ComplexF64, M)
    n_occ == M && return -beta * sum(evals), ones(ComplexF64, M)

    # Shift real parts by the mean of the lowest n_occ real eigenvalues to prevent underflow/overflow
    re_sorted = sort(real.(evals))
    ref_shift = mean(view(re_sorted, 1:n_occ))
    u = Vector{ComplexF64}(undef, M)
    @inbounds for j in 1:M
        d = clamp(-beta * real(evals[j] - ref_shift), -650.0, 650.0)
        u[j] = exp(complex(d, -beta * imag(evals[j])))
    end

    # Full e[0:n_occ] via standard DP
    e = zeros(ComplexF64, n_occ + 1)
    e[1] = one(ComplexF64)
    @inbounds for j in 1:M
        uj = u[j]
        for r in min(j, n_occ):-1:1
            e[r + 1] += uj * e[r]
        end
    end
    zn = e[n_occ + 1]
    if abs(zn) < 1.0e-280 || !isfinite(zn)
        # BigFloat fallback for extreme dynamic range
        eb = [BigFloat(real(x)) + im * BigFloat(imag(x)) for x in evals]
        rb = BigFloat(ref_shift)
        bb = BigFloat(beta)
        ub = [exp(-bb * (x - rb)) for x in eb]
        eB = zeros(Complex{BigFloat}, n_occ + 1)
        eB[1] = one(Complex{BigFloat})
        for j in 1:M, r in min(j, n_occ):-1:1
            eB[r + 1] += ub[j] * eB[r]
        end
        logZ = -beta * n_occ * ref_shift + log(eB[n_occ + 1])
        occ = Vector{ComplexF64}(undef, M)
        e_sub = zeros(Complex{BigFloat}, n_occ)
        for j in 1:M
            fill!(e_sub, zero(Complex{BigFloat}))
            e_sub[1] = one(Complex{BigFloat})
            cnt = 0
            for m in 1:M
                m == j && continue
                cnt += 1
                for r in min(cnt, n_occ - 1):-1:1
                    e_sub[r + 1] += ub[m] * e_sub[r]
                end
            end
            occ[j] = ComplexF64((ub[j] * e_sub[n_occ]) / eB[n_occ + 1])
        end
        return ComplexF64(logZ), occ
    end

    logZ = complex(-beta * n_occ * ref_shift, 0.0) + log(zn)
    occ = Vector{ComplexF64}(undef, M)
    e_sub = Vector{ComplexF64}(undef, n_occ)
    inv_zn = inv(zn)
    @inbounds for j in 1:M
        fill!(e_sub, zero(ComplexF64))
        e_sub[1] = one(ComplexF64)
        cnt = 0
        for m in 1:M
            m == j && continue
            cnt += 1
            um = u[m]
            for r in min(cnt, n_occ - 1):-1:1
                e_sub[r + 1] += um * e_sub[r]
            end
        end
        occ[j] = (u[j] * e_sub[n_occ]) * inv_zn
    end
    return logZ, occ
end

function _fs_spa_wick_energy(H0::Matrix{Float64}, E_nn::Float64,
    modes::Vector{Matrix{Float64}}, signs::Vector{Int},
    G_up::Matrix{ComplexF64}, G_dn::Matrix{ComplexF64},
    T1::Matrix{ComplexF64}=Matrix{ComplexF64}(undef, size(H0, 1), size(H0, 1)))::ComplexF64
    e1 = complex(E_nn) + dot(transpose(H0), G_up) + dot(transpose(H0), G_dn)
    e2 = zero(ComplexF64)
    k = length(modes)
    M = size(H0, 1)
    @inbounds for g in 1:k
        Lg = modes[g]
        sg = Float64(signs[g])
        tu = dot(transpose(Lg), G_up)
        td = dot(transpose(Lg), G_dn)
        tot = tu + td
        mul!(T1, Lg, G_up)
        tr_u2 = zero(ComplexF64)
        for j in 1:M, i in 1:M
            tr_u2 += T1[i, j] * T1[j, i]
        end
        mul!(T1, Lg, G_dn)
        tr_d2 = zero(ComplexF64)
        for j in 1:M, i in 1:M
            tr_d2 += T1[i, j] * T1[j, i]
        end
        e2 += 0.5 * sg * (tot * tot - tr_u2 - tr_d2)
    end
    return e1 + e2
end

"""
    lrfep_spa_sample(ham_or_factor, n_up::Int, n_dn::Int, beta::Real;
                     n_pairs=512, seed=42, antithetic=true, centering=:hartree)

Static-Path Approximation (`P = 1`): sample a single time-independent auxiliary field
`z ~ N(0, I_k)` over `[0, beta]` and estimate canonical sector thermodynamics via
shifted complex symmetric eigendecomposition. The energy estimator fails a
one-electron check. Use only as an experimental diagnostic.
"""
function lrfep_spa_sample(
    ham_or_factor::Union{OrbitalLRFEPFactor,ISDFHamiltonian}, n_up::Int, n_dn::Int, beta::Real;
    n_pairs::Int=512,
    seed::Int=42,
    antithetic::Bool=true,
    centering::Symbol=:hartree,
    hf=nothing,
)
    @warn "Experimental SPA energy fails a one-electron check. Use only for diagnostics." maxlog=1
    t0 = time_ns()
    bf = _orbital_beta(beta)
    centering in (:hartree, :none) || throw(ArgumentError("centering must be :hartree or :none"))
    H0, E_nn, modes, signs = _fs_extract_modes(ham_or_factor)
    M = size(H0, 1)
    _validate_isdf_spin(M, n_up, n_dn)
    k = length(modes)

    if k == 0
        eig0 = eigen(Symmetric(H0))
        lu, pu = _fs_spa_canonical_occ(ComplexF64.(eig0.values), n_up, bf)
        ld, pd = _fs_spa_canonical_occ(ComplexF64.(eig0.values), n_dn, bf)
        Gu = eig0.vectors * Diagonal(pu) * transpose(eig0.vectors)
        Gd = eig0.vectors * Diagonal(pd) * transpose(eig0.vectors)
        e0 = real(_fs_spa_wick_energy(H0, E_nn, modes, signs, ComplexF64.(Gu), ComplexF64.(Gd)))
        logZ = -bf * E_nn + real(lu + ld)
        return (; energy=e0, energy_se=0.0, free_energy=-logZ / bf, avg_phase=1.0,
            ess=Float64(n_pairs), n_paths=1, antithetic_used=false,
            elapsed_sec=(time_ns() - t0) * 1.0e-9)
    end

    gamma_tot = if centering === :hartree
        hf_use = hf === nothing ? lrfep_saddle_hf(ham_or_factor, n_up, n_dn; beta=bf) : hf
        hf_use.gamma_up .+ hf_use.gamma_dn
    else
        zeros(Float64, M, M)
    end
    _, H1_mf, e0_mf, v_bar = _fs_mean_field_decomp(H0, E_nn, modes, signs, gamma_tot)
    alpha_vec = ComplexF64[s > 0 ? im * sqrt(bf) : complex(sqrt(bf)) for s in signs]

    # Purely imaginary HS channels (all signs > 0) obey exact conjugate symmetry: eval_z(-z) == eval_z(+z).
    antithetic_used = antithetic && any(<(0), signs)
    n_samples = antithetic_used ? n_pairs : 2 * n_pairs
    n_evals = 2 * n_pairs

    function eval_z(z::Vector{Float64}, Heff::Matrix{ComplexF64}, T1::Matrix{ComplexF64})
        @inbounds for j in 1:M, i in 1:M
            Heff[i, j] = complex(H1_mf[i, j])
        end
        scalar_log = complex(-bf * e0_mf, 0.0)
        @inbounds for g in 1:k
            c = alpha_vec[g] * z[g]
            scalar_log += c * v_bar[g]
            axpy!(c / bf, modes[g], Heff)
        end
        F = eigen!(Heff)
        V = F.vectors
        V_inv = inv(V)
        lu, pu = _fs_spa_canonical_occ(ComplexF64.(F.values), n_up, bf)
        ld, pd = n_dn == n_up ? (lu, pu) : _fs_spa_canonical_occ(ComplexF64.(F.values), n_dn, bf)
        Gu = (V .* transpose(pu)) * V_inv
        Gd = n_dn == n_up ? Gu : (V .* transpose(pd)) * V_inv
        en = _fs_spa_wick_energy(H0, E_nn, modes, signs, Gu, Gd, T1)
        lz_tot = scalar_log + lu + ld
        r_log = real(lz_tot)
        ph = cis(imag(lz_tot))
        return r_log, real(ph), real(ph * en)
    end

    logs = Vector{Float64}(undef, n_samples)
    w_signs = Vector{Float64}(undef, n_samples)
    n_signs = Vector{Float64}(undef, n_samples)

    nt = max(1, nthreads())
    @threads for tid in 1:nt
        Heff = Matrix{ComplexF64}(undef, M, M)
        T1 = Matrix{ComplexF64}(undef, M, M)
        z = Vector{Float64}(undef, k)
        for m in tid:nt:n_samples
            prng = Xoshiro(seed + m)
            randn!(prng, z)
            if antithetic_used
                lp, wp, np_v = eval_z(z, Heff, T1)
                @. z = -z
                lm, wm, nm_v = eval_z(z, Heff, T1)
                lmax = max(lp, lm)
                logs[m] = lmax
                w_signs[m] = 0.5 * (wp * exp(lp - lmax) + wm * exp(lm - lmax))
                n_signs[m] = 0.5 * (np_v * exp(lp - lmax) + nm_v * exp(lm - lmax))
            else
                l, w, n = eval_z(z, Heff, T1)
                logs[m] = l
                w_signs[m] = w
                n_signs[m] = n
            end
        end
    end

    off = maximum(logs)
    w_vals = _lrfep_scaled_values(logs, w_signs, off)
    n_vals = _lrfep_scaled_values(logs, n_signs, off)
    ess, max_w = _lrfep_ess_and_maxfrac(w_vals)
    avg_phase = _lrfep_avg_phase(w_vals)
    ratio_fn(num, den) = (isfinite(num) && isfinite(den) && den > 0.0) ? (num / den) : NaN
    jk = _lrfep_block_jackknife(ratio_fn, max_w, ess, n_vals, w_vals)
    zm = mean(w_vals)
    logZ = zm > 0.0 ? log(zm) + off : NaN
    return (; energy=jk.est, energy_se=jk.se, free_energy=-logZ / bf,
        avg_phase, ess, n_paths=n_evals, antithetic_used, elapsed_sec=(time_ns() - t0) * 1.0e-9)
end
