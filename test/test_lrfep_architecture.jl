using Opath, Test

@testset "Orbital mainline package boundary" begin
    public_names = setdiff(names(Opath), [:Opath])
    required = (:ISDFHamiltonian, :OrbitalLRFEPFactor, :opath_engine, :opath_solve,
        :read_fcidump, :write_fcidump, :read_df_isdf, :write_df_isdf, :solve_fci_isdf,
        :lrfep_multidet_phaseless, :engine_solve_diff!, :lrfep_differential,
        :lrfep_crn_phaseless_diff, :lrfep_align_auxiliary_fields, :lrfep_hamiltonian_fidelity,
        :lrfep_solve_adaptive, :build_thc_lrfep_factor)
    @test all(in(public_names), required)
    @test all(n -> !startswith(String(n), "_"), public_names)
    @test all(n -> !occursin(r"Molecular|Becke|RealSpace|Periodic", String(n)), public_names)
    for mod in (Opath, Opath.Core, Opath.Apps), name in names(mod)
        name === nameof(mod) && continue
        binding = Base.Docs.Binding(mod, name)
        # Julia stores a module's docstring in the module itself.
        owner = getfield(mod, name) isa Module ? getfield(mod, name) : binding.mod
        docs = Base.Docs.meta(owner; autoinit=false)
        @test isdefined(mod, name) && docs !== nothing && haskey(docs, binding)
    end
    blocked = r"BeckeGrid|MolecularSystem|RealSpace|PeriodicDF|OpathSideBranches|R2ECPDMC|PeriodicFermionPIMC|FeynmanVernonBath"
    src = joinpath(@__DIR__, "..", "src")
    for (dir, _, files) in walkdir(src), file in files
        endswith(file, ".jl") || continue
        source = read(joinpath(dir, file), String)
        @test !occursin(blocked, source)
        if startswith(dir, joinpath(src, "core"))
            @test !occursin(r"\bApps\b", source)
        end
    end

    extracted = ("OpathFrontend", "OpathRealSpace", "OpathPeriodic")
    @test all(id -> id.name ∉ (extracted..., "OpathSideBranches"), keys(Base.loaded_modules))
    inventory = opath_architecture_summary()
    @test inventory.layers.core.module_name === :Core
    @test inventory.layers.enhancements.path == "src/core/reference"
    @test inventory.layers.apps.module_name === :Apps
    @test inventory.layers.apps.module_name === :Apps
    @test isempty(engine_tiers().registered)
    @test isempty(engine_tiers().side_branches)
    @test !hasproperty(inventory, :production)
end
