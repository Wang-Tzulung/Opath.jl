module Core

using Base.Threads, LinearAlgebra, Printf, Random, Statistics

include("math_helpers.jl")
include("diis_utils.jl")
include("isdf_hamiltonian.jl")
include("fcidump_io.jl")
include("small_fci.jl")
include("orbital_lrfep.jl")
include("reference/saddle_hf.jl")
include("reference/natural_orbitals.jl")
include("reference/factor_contractions.jl")
include("reference/orbital_rotation.jl")
include("reblocking.jl")
include("fast_sampling.jl")
include("contour_deformation.jl")
include("multidet_phaseless.jl")
include("differential_lrfep.jl")

export lrfep_multidet_phaseless, lrfep_crn_phaseless_diff, lrfep_align_auxiliary_fields, lrfep_differential, lrfep_hamiltonian_fidelity

export read_fcidump, write_fcidump, read_df_isdf, write_df_isdf
export ISDFHamiltonian, isdf_eri, solve_fci_isdf, solve_isdf_thermal_fci
export OrbitalLRFEPFactor, OrbitalLRFEPWorkspace, build_orbital_lrfep_factor, with_nonlocal_shell_dressing
export build_spatial_isdf_lrfep_factor, build_thc_lrfep_factor
export build_shared_pair_lrfep_factor, freeze_core_hamiltonian
export apply_rank1_exponential!, apply_rank1_palindromic_slice!, lrfep_hessenberg_elem_sym
export lrfep_hessenberg_spin_traces, lrfep_sector_trace, run_orbital_lrfep, run_orbital_lrfep_dual_force
export estimate_lrfep_exchange_splitting
export lrfep_solve_adaptive
export LRFEPAdaptiveConfig, LRFEPAdaptiveSolution, lrfep_resolve_tolerance, lrfep_hartree_center_factor
export lrfep_leakage_gate, lrfep_quintic_switch_weight, lrfep_quintic_soft_switch
export lrfep_saddle_hf
export lrfep_active_space_factor, lrfep_mp2_natural_orbitals, lrfep_rotate_orbitals
export lrfep_localized_active_space, lrfep_match_active_orbitals
export lrfep_phaseless_afqmc, lrfep_gaussian_cv_sample, lrfep_spa_sample, lrfep_small_p_sample
export OnlineReblocker, reblock_analysis
export lrfep_optimize_contour_shift, lrfep_contour_sample
export MultiDetTrial, lrfep_multidet_trial, lrfep_multidet_phaseless_afqmc

# Named primitives used by external solver plugins. Aliases preserve dispatch and inference.
"""Compact centered factor used by orbital propagators."""
const LRFEPCompactCentered = _LRFEPCompactCentered
export LRFEPCompactCentered
"""Apply a rank-one exponential using cached pivot norms."""
const apply_rank1_exp_fast! = _apply_rank1_exp_fast!
export apply_rank1_exp_fast!
"""Apply an auxiliary-field propagator to walker orbitals."""
const fs_apply_propagator! = _fs_apply_propagator!
export fs_apply_propagator!
"""Extract one-body and interaction modes from a factorization."""
const fs_extract_modes = _fs_extract_modes
export fs_extract_modes
"""Compute the mean-field decomposition of the interaction."""
const fs_mean_field_decomp = _fs_mean_field_decomp
export fs_mean_field_decomp
"""Evaluate the phaseless local energy."""
const fs_ph_local_energy = _fs_ph_local_energy
export fs_ph_local_energy
"""Update the mixed density and return the trial overlap determinant."""
const fs_ph_theta_and_det! = _fs_ph_theta_and_det!
export fs_ph_theta_and_det!
"""Build the configuration interaction matrix in the selected spin sector."""
const isdf_fci_matrix = _isdf_fci_matrix
export isdf_fci_matrix
"""Return the symmetric average of a matrix."""
const isdf_symmetric_average = _isdf_symmetric_average
export isdf_symmetric_average
"""Symmetrize a matrix in place."""
const isdf_symmetrize! = _isdf_symmetrize!
export isdf_symmetrize!
"""Center a compact factor for the specified spin sector."""
const lrfep_apply_centering_compact = _lrfep_apply_centering_compact
export lrfep_apply_centering_compact
"""Convert an orbital factor to its compact representation."""
const lrfep_as_compact = _lrfep_as_compact
export lrfep_as_compact
"""Estimate blocked-sample uncertainty by jackknife resampling."""
const lrfep_block_jackknife = _lrfep_block_jackknife
export lrfep_block_jackknife
"""Return effective sample size and the largest normalized weight."""
const lrfep_ess_and_maxfrac = _lrfep_ess_and_maxfrac
export lrfep_ess_and_maxfrac
"""Accumulate an auxiliary field into a work buffer."""
const lrfep_field! = _lrfep_field!
export lrfep_field!
"""Apply a real one-body half step in place."""
const lrfep_halfstep_real! = _lrfep_halfstep_real!
export lrfep_halfstep_real!
"""Validate a nonnegative numerical parameter."""
const lrfep_nonnegative = _lrfep_nonnegative
export lrfep_nonnegative
"""Construct a real one-body imaginary-time step."""
const lrfep_onebody_step_real = _lrfep_onebody_step_real
export lrfep_onebody_step_real
"""Validate a strictly positive numerical parameter."""
const lrfep_positive = _lrfep_positive
export lrfep_positive
"""Record signed endpoint weights and observables."""
const lrfep_record_path_endpoint! = _lrfep_record_path_endpoint!
export lrfep_record_path_endpoint!
"""Rescale a propagator and return the logarithmic scale change."""
const lrfep_rescale! = _lrfep_rescale!
export lrfep_rescale!
"""Convert signed logarithmic weights to a common scale."""
const lrfep_scaled_values = _lrfep_scaled_values
export lrfep_scaled_values
"""Construct imaginary-time shell propagation factors."""
const lrfep_shell_step = _lrfep_shell_step
export lrfep_shell_step
"""Compute spin-sector weights from elementary symmetric polynomials."""
const lrfep_spin_weights = _lrfep_spin_weights
export lrfep_spin_weights
"""Compute finite-temperature spin-resolved Hartree–Fock density matrices."""
const lrfep_thermal_hf_rdms = _lrfep_thermal_hf_rdms
export lrfep_thermal_hf_rdms
"""Return the fermionic phase of a single excitation."""
const single_exc_phase = _single_exc_phase
export single_exc_phase
"""Extract the bare one-body Hamiltonian."""
const sp_bare_one_body = _sp_bare_one_body
export sp_bare_one_body
"""Build mode couplings between occupied and virtual orbitals."""
const sp_build_mo_excitation_L = _sp_build_mo_excitation_L
export sp_build_mo_excitation_L
"""Build excitation couplings directly from ISDF pivots."""
const sp_build_mo_excitation_L_isdf = _sp_build_mo_excitation_L_isdf
export sp_build_mo_excitation_L_isdf
"""Extract interaction modes for perturbation theory."""
const sp_extract_isdf_modes = _sp_extract_isdf_modes
export sp_extract_isdf_modes
"""Build spin-resolved Fock matrices from interaction modes."""
const sp_fock_matrices = _sp_fock_matrices
export sp_fock_matrices
"""Build spin-resolved Fock matrices using ISDF factors."""
const sp_fock_matrices_isdf = _sp_fock_matrices_isdf
export sp_fock_matrices_isdf
"""Prepare buffers for ISDF Fock contractions."""
const sp_isdf_fock_buffers = _sp_isdf_fock_buffers
export sp_isdf_fock_buffers
"""Transform ISDF pivots to spin-resolved molecular orbitals."""
const sp_spin_mo_pivots = _sp_spin_mo_pivots
export sp_spin_mo_pivots
"""Validate the inverse temperature."""
const sp_validate_beta = _sp_validate_beta
export sp_validate_beta
"""Check spin-sector occupations against the orbital dimension."""
const validate_isdf_spin = _validate_isdf_spin
export validate_isdf_spin

end
