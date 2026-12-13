using Test
include("orbital_fixture.jl")

profile = get(ENV, "OPATH_TEST_PROFILE", "full")
profile in ("fast", "full") || error("Unknown OPATH_TEST_PROFILE '$profile'. Choose fast or full.")

# Keep the full suite in dependency order. The flag selects fast coverage.
suite = [
    ("test_standalone.jl", true),
    ("test_lrfep_architecture.jl", true),
    ("test_lrfep_orbital.jl", false),
    ("test_lrfep_analytic_energy.jl", false),
    ("test_fix_v4_core.jl", true),
    ("test_fix_v4_r7_orbital.jl", false),
    ("test_p0_shared_rank1_fcore.jl", true),
    ("test_p0_deadline_diagnostics.jl", false),
    ("test_reblocking.jl", true),
    ("test_fast_sampling.jl", false),
    ("test_differential_lrfep.jl", true),
    ("test_pure_t4_guarded.jl", true),
    ("test_contour_deformation.jl", false),
    ("test_multidet_phaseless.jl", false),
    ("test_unified_engine.jl", true),
    ("test_df_io.jl", true),
]
selected = [file for (file, fast) in suite if profile == "full" || fast]
@info "Opath test profile" profile selected_files=length(selected) total_files=length(suite)
@testset verbose=true "Opath LRFEP" begin
    for file in selected
        include(file)
    end
end
