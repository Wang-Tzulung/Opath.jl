# Tolerance presets, BLAS thread policy and solution fields.

using Base.Threads: Atomic, atomic_add!, nthreads
using LinearAlgebra: BLAS, Diagonal, I, Symmetric, dot, eigen, eigvals, mul!, opnorm, tr
using Random: Xoshiro, rand, randn!
using Statistics: mean, std

const _LRFEP_BLAS_LOCK = ReentrantLock()
const _LRFEP_BLAS_USERS = Ref(0)
const _LRFEP_BLAS_PREVIOUS = Ref(1)

function _lrfep_with_single_blas(f)
    lock(_LRFEP_BLAS_LOCK) do
        if iszero(_LRFEP_BLAS_USERS[])
            _LRFEP_BLAS_PREVIOUS[] = BLAS.get_num_threads()
            BLAS.set_num_threads(1)
        end
        _LRFEP_BLAS_USERS[] += 1
    end
    try
        return f()
    finally
        lock(_LRFEP_BLAS_LOCK) do
            _LRFEP_BLAS_USERS[] -= 1
            if iszero(_LRFEP_BLAS_USERS[])
                BLAS.set_num_threads(_LRFEP_BLAS_PREVIOUS[])
            end
        end
    end
end

const _LRFEP_TOL_PRESETS = (
    loose = 10.0e-3,
    fast = 10.0e-3,
    medium = 5.0e-3,
    chemical = 1.6e-3,
    tight = 1.6e-3,
    sub_mha = 0.5e-3,
)

"""
    lrfep_resolve_tolerance(tol::Union{Real,Symbol}) -> Float64

Resolve a target convergence tolerance in Hartree from a preset symbol
(`:loose` / `:fast` = `10 mHa`, `:medium` = `5.0 mHa`, `:chemical` / `:tight` = `1.6 mHa`,
`:sub_mha` = `0.5 mHa`) or a finite positive numeric tolerance in Hartree.
"""
function lrfep_resolve_tolerance(tol::Symbol)::Float64
    haskey(_LRFEP_TOL_PRESETS, tol) ||
        throw(ArgumentError("unknown tol preset :$tol; expected :loose, :fast, :medium, :chemical, :tight, or :sub_mha"))
    return getfield(_LRFEP_TOL_PRESETS, tol)
end

lrfep_resolve_tolerance(tol::Real)::Float64 = _lrfep_positive(tol, "tol")

"""
    LRFEPAdaptiveConfig(; tol=:medium, centering=:hartree, use_richardson=true, ...)

Controls target-accuracy adaptive LRFEP convergence:
- `tol`: target error estimate including time slicing, temperature differencing and sampling, preset or positive Hartree value.
- `centering`: `:hartree` (zero-bias thermal HF saddle-point), `:uniform`, or `:none`.
- `energy_estimator`: `:analytic` (canonical Hamiltonian insertion) or `:fd` (temperature differencing).
- `use_richardson`: paired Brownian-tree `(P, 2P)` extrapolation canceling `O(tau)` time-slicing bias.
- Circuit breakers: `max_paths` (65,536 for `:analytic`, 16,384 for `:fd` by default),
  `max_time_sec`, `P_max`, and `:phase_wall_fuse`.
"""
struct LRFEPAdaptiveConfig
    tol::Float64
    centering::Symbol
    energy_estimator::Symbol
    use_richardson::Bool
    P_init::Union{Nothing,Int}
    P_min::Int
    P_max::Int
    batch_paths::Int
    min_paths::Int
    max_paths::Int
    min_ess::Float64
    max_time_sec::Float64
    seed::Int
    warn_on_fuse::Bool

    function LRFEPAdaptiveConfig(;
        tol::Union{Real,Symbol}=:medium,
        centering::Symbol=:hartree,
        energy_estimator::Symbol=:analytic,
        use_richardson::Bool=true,
        P_init::Union{Nothing,Int}=nothing,
        P_min::Int=8,
        P_max::Int=128,
        batch_paths::Int=256,
        min_paths::Int=256,
        max_paths::Int=(energy_estimator === :analytic ? 65_536 : 16_384),
        min_ess::Real=24.0,
        max_time_sec::Real=25.0,
        seed::Int=42,
        warn_on_fuse::Bool=false,
    )
        tol_val = lrfep_resolve_tolerance(tol)
        centering in (:hartree, :uniform, :none, :contour) ||
            throw(ArgumentError("centering must be :hartree, :uniform, :none, or :contour"))
        energy_estimator in (:analytic, :fd) ||
            throw(ArgumentError("energy_estimator must be :analytic or :fd"))
        P_min >= 2 && iseven(P_min) || throw(ArgumentError("P_min must be an even integer >= 2"))
        P_max >= 2 * P_min || throw(ArgumentError("P_max must be >= 2 * P_min"))
        if P_init !== nothing
            (P_init >= 2 && iseven(P_init) && P_init <= P_max ÷ 2) ||
                throw(ArgumentError("P_init must be even and in [2, P_max ÷ 2]"))
        end
        batch_paths >= 8 || throw(ArgumentError("batch_paths must be >= 8"))
        min_paths >= 8 || throw(ArgumentError("min_paths must be >= 8"))
        max_paths >= min_paths || throw(ArgumentError("max_paths must be >= min_paths"))
        ess_min = _lrfep_positive(min_ess, "min_ess")
        t_cap = Float64(max_time_sec)
        t_cap >= 0 || throw(ArgumentError("max_time_sec must be nonnegative"))
        return new(tol_val, centering, energy_estimator, use_richardson, P_init, P_min, P_max,
            batch_paths, min_paths, max_paths, ess_min, t_cap, seed, warn_on_fuse)
    end
end

"""
    LRFEPAdaptiveSolution{D<:NamedTuple}

Result container returned by `lrfep_solve_adaptive` containing the estimated energy,
Helmholtz free energy, `logZ`, stochastic standard errors, Trotter error estimate,
convergence flags, Kish ESS, inverse temperature `beta`, wall time, and diagnostic
`details` (including `avg_phase`, `(P_coarse, P_fine)` counts, and variance breakdown).
"""
struct LRFEPAdaptiveSolution{D<:NamedTuple}
    energy::Float64
    free_energy::Float64
    logZ::Float64
    energy_se::Float64
    free_energy_se::Float64
    trotter_err_est::Float64
    achieved_err::Float64
    tol::Float64
    converged::Bool
    stop_reason::Symbol
    P_coarse::Int
    P_fine::Int
    n_paths_used::Int
    total_paths_drawn::Int
    ess::Float64
    beta::Float64
    elapsed_sec::Float64
    details::D
end
