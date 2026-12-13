# Bilinear contractions and determinant derivatives, including singular overlaps.

@inline function _md_bilinear_sum(A::AbstractMatrix{ComplexF64}, B::AbstractMatrix{ComplexF64})::ComplexF64
    s = zero(ComplexF64)
    @inbounds for idx in eachindex(A, B)
        s += A[idx] * B[idx]
    end
    return s
end

@inline function _md_submatrix_bilinear(
    adj::Matrix{ComplexF64},
    A_pool::Matrix{ComplexF64},
    part_idx::Vector{Int},
    hole_idx::Vector{Int},
)::ComplexF64
    r = length(part_idx)
    r == 0 && return zero(ComplexF64)
    if r == 1
        return A_pool[part_idx[1], hole_idx[1]]
    elseif r == 2
        p1, p2 = part_idx[1], part_idx[2]
        h1, h2 = hole_idx[1], hole_idx[2]
        @inbounds return adj[1, 1] * A_pool[p1, h1] + adj[2, 1] * A_pool[p1, h2] +
                         adj[1, 2] * A_pool[p2, h1] + adj[2, 2] * A_pool[p2, h2]
    elseif r == 3
        p1, p2, p3 = part_idx[1], part_idx[2], part_idx[3]
        h1, h2, h3 = hole_idx[1], hole_idx[2], hole_idx[3]
        @inbounds return adj[1, 1] * A_pool[p1, h1] + adj[2, 1] * A_pool[p1, h2] + adj[3, 1] * A_pool[p1, h3] +
                         adj[1, 2] * A_pool[p2, h1] + adj[2, 2] * A_pool[p2, h2] + adj[3, 2] * A_pool[p2, h3] +
                         adj[1, 3] * A_pool[p3, h1] + adj[2, 3] * A_pool[p3, h2] + adj[3, 3] * A_pool[p3, h3]
    else
        s = zero(ComplexF64)
        @inbounds for m in 1:r
            hm = hole_idx[m]
            for n in 1:r
                s += adj[m, n] * A_pool[part_idx[n], hm]
            end
        end
        return s
    end
end

struct _MDSVDData
    U::Matrix{ComplexF64}
    sv::Vector{Float64}
    Vt::Matrix{ComplexF64}
    uv_det::ComplexF64
    A_rot::Matrix{ComplexF64}
    tmp::Matrix{ComplexF64}
    M_work::Matrix{ComplexF64}
end

function _md_make_svd_data(r::Int)
    return _MDSVDData(
        Matrix{ComplexF64}(undef, r, r),
        Vector{Float64}(undef, r),
        Matrix{ComplexF64}(undef, r, r),
        one(ComplexF64),
        Matrix{ComplexF64}(undef, r, r),
        Matrix{ComplexF64}(undef, r, r),
        Matrix{ComplexF64}(undef, r, r),
    )
end

function _md_det_and_adj!(
    det_out::Vector{ComplexF64},
    adj_out::Vector{Matrix{ComplexF64}},
    svd_cache::Vector{Union{Nothing,_MDSVDData}},
    uniqs::Vector{_MDSpinExc},
    tilde_Theta::Matrix{ComplexF64},
)
    @inbounds for u in eachindex(uniqs)
        ex = uniqs[u]
        r = ex.rank
        if r == 0
            det_out[u] = one(ComplexF64)
        elseif r == 1
            det_out[u] = tilde_Theta[ex.part_orb[1], ex.hole_pos[1]]
            adj_out[u][1, 1] = one(ComplexF64)
        elseif r == 2
            a1, a2 = ex.part_orb[1], ex.part_orb[2]
            i1, i2 = ex.hole_pos[1], ex.hole_pos[2]
            m11 = tilde_Theta[a1, i1]
            m12 = tilde_Theta[a1, i2]
            m21 = tilde_Theta[a2, i1]
            m22 = tilde_Theta[a2, i2]
            det_out[u] = m11 * m22 - m12 * m21
            A = adj_out[u]
            A[1, 1] = m22
            A[1, 2] = -m12
            A[2, 1] = -m21
            A[2, 2] = m11
        elseif r == 3
            a1, a2, a3 = ex.part_orb[1], ex.part_orb[2], ex.part_orb[3]
            i1, i2, i3 = ex.hole_pos[1], ex.hole_pos[2], ex.hole_pos[3]
            m11 = tilde_Theta[a1, i1]; m12 = tilde_Theta[a1, i2]; m13 = tilde_Theta[a1, i3]
            m21 = tilde_Theta[a2, i1]; m22 = tilde_Theta[a2, i2]; m23 = tilde_Theta[a2, i3]
            m31 = tilde_Theta[a3, i1]; m32 = tilde_Theta[a3, i2]; m33 = tilde_Theta[a3, i3]
            c11 = m22 * m33 - m23 * m32
            c12 = m23 * m31 - m21 * m33
            c13 = m21 * m32 - m22 * m31
            det_out[u] = m11 * c11 + m12 * c12 + m13 * c13
            A = adj_out[u]
            A[1, 1] = c11
            A[2, 1] = c12
            A[3, 1] = c13
            A[1, 2] = m13 * m32 - m12 * m33
            A[2, 2] = m11 * m33 - m13 * m31
            A[3, 2] = m12 * m31 - m11 * m32
            A[1, 3] = m12 * m23 - m13 * m22
            A[2, 3] = m13 * m21 - m11 * m23
            A[3, 3] = m11 * m22 - m12 * m21
        else
            sd = svd_cache[u]::_MDSVDData
            Mw = sd.M_work
            for m in 1:r
                hm = ex.hole_pos[m]
                for n in 1:r
                    Mw[n, m] = tilde_Theta[ex.part_orb[n], hm]
                end
            end
            F = svd!(Mw)
            copyto!(sd.U, F.U)
            copyto!(sd.sv, F.S)
            copyto!(sd.Vt, F.Vt)
            uv = det(sd.U) * det(sd.Vt)
            d_all = one(Float64)
            for k in 1:r
                d_all *= sd.sv[k]
            end
            det_out[u] = uv * d_all
            # Store adj(M) = uv * Vt' * diag(prod_{l != k} sv[l]) * U'
            # Compute tmp = diag(d_k) * U'
            for k in 1:r
                dk = one(Float64)
                for l in 1:r
                    l == k && continue
                    dk *= sd.sv[l]
                end
                fac = uv * dk
                for j in 1:r
                    sd.tmp[k, j] = fac * conj(sd.U[j, k])
                end
            end
            mul!(adj_out[u], adjoint(sd.Vt), sd.tmp)
            svd_cache[u] = _MDSVDData(sd.U, sd.sv, sd.Vt, uv, sd.A_rot, sd.tmp, sd.M_work)
        end
    end
end

function _md_second_deriv_det(
    ex:: _MDSpinExc,
    tilde_Theta::Matrix{ComplexF64},
    A_pool::Matrix{ComplexF64},
    svd_data::Union{Nothing,_MDSVDData},
)::ComplexF64
    r = ex.rank
    r < 2 && return zero(ComplexF64)
    if r == 2
        p1, p2 = ex.part_pool_idx[1], ex.part_pool_idx[2]
        h1, h2 = ex.hole_pool_idx[1], ex.hole_pool_idx[2]
        @inbounds return A_pool[p1, h1] * A_pool[p2, h2] - A_pool[p1, h2] * A_pool[p2, h1]
    elseif r == 3
        p1, p2, p3 = ex.part_pool_idx[1], ex.part_pool_idx[2], ex.part_pool_idx[3]
        h1, h2, h3 = ex.hole_pool_idx[1], ex.hole_pool_idx[2], ex.hole_pool_idx[3]
        o1, o2, o3 = ex.part_orb[1], ex.part_orb[2], ex.part_orb[3]
        c1, c2, c3 = ex.hole_pos[1], ex.hole_pos[2], ex.hole_pos[3]
        @inbounds begin
            m11 = tilde_Theta[o1, c1]; m12 = tilde_Theta[o1, c2]; m13 = tilde_Theta[o1, c3]
            m21 = tilde_Theta[o2, c1]; m22 = tilde_Theta[o2, c2]; m23 = tilde_Theta[o2, c3]
            m31 = tilde_Theta[o3, c1]; m32 = tilde_Theta[o3, c2]; m33 = tilde_Theta[o3, c3]

            a11 = A_pool[p1, h1]; a12 = A_pool[p1, h2]; a13 = A_pool[p1, h3]
            a21 = A_pool[p2, h1]; a22 = A_pool[p2, h2]; a23 = A_pool[p2, h3]
            a31 = A_pool[p3, h1]; a32 = A_pool[p3, h2]; a33 = A_pool[p3, h3]

            # Sum over choosing 1 row from M and 2 rows from A
            return (
                m11 * (a22 * a33 - a23 * a32) - m12 * (a21 * a33 - a23 * a31) + m13 * (a21 * a32 - a22 * a31) -
                m21 * (a12 * a33 - a13 * a32) + m22 * (a11 * a33 - a13 * a31) - m23 * (a11 * a32 - a12 * a31) +
                m31 * (a12 * a23 - a13 * a22) - m32 * (a11 * a23 - a13 * a21) + m33 * (a11 * a22 - a12 * a21)
            )
        end
    else
        sd = svd_data::_MDSVDData
        Mw = sd.M_work
        @inbounds for m in 1:r
            hm = ex.hole_pool_idx[m]
            for n in 1:r
                Mw[n, m] = A_pool[ex.part_pool_idx[n], hm]
            end
        end
        mul!(sd.tmp, adjoint(sd.U), Mw)
        mul!(sd.A_rot, sd.tmp, adjoint(sd.Vt))
        sv = sd.sv
        Ar = sd.A_rot
        acc = zero(ComplexF64)
        @inbounds for k in 1:(r - 1), l in (k + 1):r
            d_kl = one(Float64)
            for m in 1:r
                (m == k || m == l) && continue
                d_kl *= sv[m]
            end
            d_kl == 0.0 && continue
            acc += d_kl * (Ar[k, k] * Ar[l, l] - Ar[k, l] * Ar[l, k])
        end
        return sd.uv_det * acc
    end
end
