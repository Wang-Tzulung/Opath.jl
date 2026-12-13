module Opath

include("core/Core.jl")
include("apps/Apps.jl")

using .Core
using .Apps

"""
    opath_architecture_summary()

Describe the installed CPU package. Use `engine_tiers()` to inspect the
current process, including any separately registered solver extensions.
"""
opath_architecture_summary() = (
    layers=(
        core=(module_name=:Core, path="src/core",
            provides="Orbital Hamiltonians, integral I/O, exact spin sectors, thermal LRFEP and AFQMC"),
        enhancements=(module_name=:Core, path="src/core/reference",
            provides="Hartree–Fock references, active spaces and orbital rotations"),
        apps=(module_name=:Apps, path="src/apps",
            provides="Solver engine, diagnostics, paired energy differences and extension hooks"),
    ),
)

"""Stateful solvers, diagnostics, cache management and extension hooks."""
Apps
export Apps, opath_architecture_summary

# Engine lifecycle, routing and extensions
export OpathEngine, OpathTierResult, OpathDiagnosis, opath_engine, opath_solve
export engine_tiers, register_engine_tier!, unregister_engine_tier!
export engine_solve!, engine_solve_diff!, engine_escalate!, engine_diagnose!
export engine_summary, engine_clear_cache!

# Orbital input, basis transformations and reference states
export ISDFHamiltonian, isdf_eri, read_fcidump, write_fcidump, read_df_isdf, write_df_isdf
export OrbitalLRFEPFactor, build_orbital_lrfep_factor, build_shared_pair_lrfep_factor
export build_spatial_isdf_lrfep_factor, build_thc_lrfep_factor, freeze_core_hamiltonian
export lrfep_saddle_hf, lrfep_rotate_orbitals, lrfep_active_space_factor
export lrfep_mp2_natural_orbitals, lrfep_hamiltonian_fidelity
export solve_fci_isdf, solve_isdf_thermal_fci

# Canonical traces and thermal sampling
export with_nonlocal_shell_dressing, run_orbital_lrfep, run_orbital_lrfep_dual_force
export lrfep_optimize_contour_shift, lrfep_contour_sample, lrfep_small_p_sample
export LRFEPAdaptiveConfig, LRFEPAdaptiveSolution, lrfep_resolve_tolerance, lrfep_solve_adaptive
export lrfep_hartree_center_factor, estimate_lrfep_exchange_splitting

# Ground-state projection, paired differences and uncertainty estimates
export MultiDetTrial, lrfep_phaseless_afqmc, lrfep_multidet_trial
export lrfep_multidet_phaseless_afqmc, lrfep_multidet_phaseless
export lrfep_crn_phaseless_diff, lrfep_align_auxiliary_fields, lrfep_differential
export OnlineReblocker, reblock_analysis

end
