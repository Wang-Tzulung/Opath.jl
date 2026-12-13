module Apps

using LinearAlgebra, Printf, Random, Statistics
using Base.Threads: Atomic, atomic_add!, nthreads
using ..Core
using ..Core: _validate_isdf_spin, _isdf_sector_dimension, _md_factor_to_isdf,
    _lrfep_positive, _lrfep_nonnegative

include("engine.jl")

export engine_solve_diff!
export OpathEngine, OpathTierResult, OpathDiagnosis
export opath_engine, opath_solve, engine_tiers, register_engine_tier!, unregister_engine_tier!
export engine_solve!, engine_escalate!, engine_diagnose!, engine_summary, engine_clear_cache!

# Named primitives used by external solver plugins. Aliases preserve dispatch and inference.
"""Retrieve or construct the preferred Hamiltonian representation."""
const engine_best_rep! = _engine_best_rep!
export engine_best_rep!
"""Populate the engine Hartree–Fock cache and return its reference."""
const engine_ensure_hf! = _engine_ensure_hf!
export engine_ensure_hf!
"""Rotate a Hartree–Fock reference into the specified basis."""
const engine_rotate_hf = _engine_rotate_hf
export engine_rotate_hf

end
