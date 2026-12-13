function _pulay_weights(errors; regularize::Bool=false, weight_limit=Inf, pseudoinverse=false)
    m = length(errors)
    if pseudoinverse
        # Preserve the RSH Gram product, positive constraint and SVD cutoff.
        E = stack(errors)
        gram = E' * E
        aug = [gram ones(m); ones(m)' 0.]
        return (pinv(aug) * [zeros(m); 1.])[1:m]
    end
    B = zeros(Float64, m + 1, m + 1)
    @inbounds for i in 1:m
        ei = errors[i]
        for j in 1:i
            v = real(dot(ei, errors[j]))
            B[i, j] = v
            B[j, i] = v
        end
        B[i, m + 1] = -1.0
        B[m + 1, i] = -1.0
    end
    if regularize
        ridge = 32 * eps(Float64) * maximum(i -> B[i, i], 1:m)
        for i in 1:m
            B[i, i] += ridge
        end
    end
    rhs = zeros(Float64, m + 1)
    rhs[m + 1] = -1.0
    c = try
        B \ rhs
    catch
        return nothing
    end
    all(isfinite, c) || return nothing
    weights = view(c, 1:m)
    maximum(abs, weights) <= weight_limit || return nothing
    return weights
end
