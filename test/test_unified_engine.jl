using Test
using LinearAlgebra
using Random
using Opath
using Opath.Apps

@testset "Unified multi-fidelity engine & direct ISDF parity" begin
    @testset "Architecture invariants" begin
        @test isdefined(Opath.Apps, :OpathEngine)
        @test isdefined(Opath.Apps, :opath_engine)
        @test isdefined(Opath.Apps, :engine_solve!)
        @test isdefined(Opath.Apps, :engine_escalate!)
        @test isdefined(Opath.Apps, :engine_diagnose!)
        tiers = engine_tiers()
        @test :multidet_phaseless in tiers.lrfep
        @test :contour in tiers.lrfep
        @test :hf in tiers.enhancements
        @test :mp2 ∉ tiers.all
        @test :drpa ∉ tiers.all
        @test all(in(tiers.production), tiers.lrfep)
        @test all(in(tiers.production), tiers.enhancements)
        @test isempty(intersect(tiers.lrfep, tiers.enhancements))
        @test tiers.experimental == (:spa, :gaussian_cv)
        @test isempty(tiers.side_branches)
        @test isempty(intersect(tiers.production, tiers.experimental))
        @test isdefined(Opath.Apps, :register_engine_tier!)
        @test isdefined(Opath.Apps, :unregister_engine_tier!)
    end

    @testset "Pluggable tier registration & orbital rotation enhancement" begin
        @test_throws ArgumentError register_engine_tier!(:hf, (eng, hits; kwargs...) -> error())
        @test_throws ArgumentError engine_solve!(opath_engine(orbital_fixture("h2_eq_sz"), 1, 1), :mp2)
        @test_throws ArgumentError register_engine_tier!(:phaseless, (eng, hits; kwargs...) -> error())
        @test_throws ArgumentError register_engine_tier!(:lrfep, (eng, hits; kwargs...) -> error())
        @test_throws ArgumentError register_engine_tier!(:bad_class, (eng, hits; kwargs...) -> error(); tier_class=:production)
        @test_throws ArgumentError register_engine_tier!(:bad_fam, (eng, hits; kwargs...) -> error(); tier_family=:unknown)

        H1 = Matrix(Diagonal([-0.6, 0.15]))
        L1 = [0.25 0.09; 0.09 0.18]
        ham = ISDFHamiltonian(2, H1, [1.0], [L1], 0.12, Int[], 0.0, 1)
        fac = build_orbital_lrfep_factor(ham; representation=:auto)
        theta = 0.37
        U = [cos(theta) -sin(theta); sin(theta) cos(theta)]
        ham_rot = Opath.Core.lrfep_rotate_orbitals(ham, U)
        fac_rot = Opath.Core.lrfep_rotate_orbitals(fac, U)
        @test isapprox(Opath.Core.lrfep_saddle_hf(ham_rot, 1, 1).energy,
            Opath.Core.lrfep_saddle_hf(ham, 1, 1).energy; atol=1e-11)
        @test isapprox(Opath.Core.lrfep_saddle_hf(fac_rot, 1, 1).energy,
            Opath.Core.lrfep_saddle_hf(fac, 1, 1).energy; atol=1e-11)
        @test isapprox(solve_fci_isdf(ham_rot, 1, 1).energy, solve_fci_isdf(ham, 1, 1).energy; atol=1e-11)

        eng = opath_engine(ham, 1, 1)
        hf = engine_solve!(eng, :hf).raw
        orbitals = Opath.Core.lrfep_mp2_natural_orbitals(ham, hf)
        @test sum(orbitals.occ_nums) ≈ 2.0
        @test Opath.Core.lrfep_active_space_factor(ham, hf, [1, 2]).M == 2
        diagnosis = engine_diagnose!(eng; allow_fci=false, target_tol=0.03)
        @test diagnosis.recommended_tier in (:phaseless, :multidet_phaseless)
        @test isnan(diagnosis.mp2_corr) && isnan(diagnosis.drpa_corr)
        @test engine_solve!(eng, :auto).tier === :fci
        try
            sym = register_engine_tier!(:dummy_sb,
                (e, hits; beta=Inf, shift=0.0, kwargs...) -> begin
                    hf = Opath.Apps._engine_ensure_hf!(e, hits; beta=Float64(beta))
                    OpathTierResult(:dummy_sb, hf.energy + Float64(shift), 0.0, hf.free_energy + Float64(shift),
                        hf.beta, 0.0, hits, hf, (; shift=Float64(shift)))
                end;
                tier_class=:side_branch, tier_family=:side_branch, plugin=:TestPlugin,
            )
            @test sym === :dummy_sb
            tiers = engine_tiers()
            @test :dummy_sb in tiers.side_branches
            @test :dummy_sb in tiers.registered
            @test !(:dummy_sb in tiers.production)
            r = engine_solve!(eng, :dummy_sb; shift=0.05)
            @test r.tier === :dummy_sb
            @test r.details.tier_class === :side_branch
            @test r.details.tier_family === :side_branch
            @test r.details.plugin === :TestPlugin
            @test :hf in r.cache_hits
            @test r.energy ≈ engine_solve!(eng, :hf).energy + 0.05
        finally
            @test unregister_engine_tier!(:dummy_sb)
            @test !unregister_engine_tier!(:dummy_sb)
        end
        @test isempty(engine_tiers().side_branches)
    end

    @testset "Engine input and integral file parity" begin
        ham = orbital_fixture("h2_eq_sz")
        expected = solve_fci_isdf(ham, 1, 1).energy
        out = opath_solve(ham, 1, 1; tier=:fci, return_engine=true)
        @test out.result.energy ≈ expected atol=1e-12
        @test opath_solve(out.engine; tier=:fci).energy ≈ expected atol=1e-12
        mktempdir() do dir
            for (file, write_integrals) in (("FCIDUMP", write_fcidump), ("h2.df", write_df_isdf))
                path = joinpath(dir, file)
                write_integrals(path, ham, 1, 1)
                @test opath_solve(path; tier=:fci).energy ≈ expected atol=1e-10
                @test opath_engine(path, 1, 0).n_dn == 0
                @test_throws ArgumentError opath_engine(path, 1)
            end
        end
    end

end
