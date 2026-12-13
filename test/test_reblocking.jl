using Opath, Random, Statistics, Test

@testset "Flyvbjerg–Petersen reblocking" begin
    white = randn(Xoshiro(456), 2^18 + 3)
    ar = copy(white)
    rho = 0.7
    for i in 2:length(ar)
        ar[i] += rho * ar[i-1]
    end

    for samples in (white, ar)
        online = OnlineReblocker()
        foreach(x -> push!(online, x), samples)
        actual = reblock_analysis(online)
        @test actual == reblock_analysis(samples)
        @test length(online) == length(samples)
        @test length(online.levels) == floor(Int, log2(length(samples))) + 1

        # Independently materialize the successive dyadic block averages.
        blocks = samples
        for level in actual.levels
            @test level.count == length(blocks)
            @test level.variance ≈ var(blocks) atol=1e-12 rtol=0
            @test level.se ≈ std(blocks) / sqrt(length(blocks)) atol=1e-12 rtol=0
            n = 2 * (length(blocks) ÷ 2)
            blocks = (blocks[1:2:n] + blocks[2:2:n]) / 2
        end
        expected_tau = samples === white ? 1.0 : (1 + rho) / (1 - rho)
        @test actual.tau_int ≈ expected_tau rtol=0.10
        @test actual.reblocked_se ≈ sqrt(actual.tau_int) * actual.naive_se
    end

    empty_series = reblock_analysis(Float64[])
    @test isnan(empty_series.mean) && isempty(empty_series.levels)
    @test isnan(reblock_analysis([3.0]).reblocked_se)
    constant = reblock_analysis(fill(-2.0, 129))
    @test constant.naive_se == constant.reblocked_se == 0.0
    @test constant.tau_int == 1.0
end

@testset "CPU phaseless block callbacks and streaming" begin
    ham = ISDFHamiltonian(2, [-0.6 0.1; 0.1 0.3], [1.0], [[0.4 0.05; 0.05 0.1]],
        0.1, Int[], 0.0, 1)
    for solver in (lrfep_phaseless_afqmc, lrfep_multidet_phaseless_afqmc)
        settings = (; n_walkers=4, n_equil=1, steps_per_block=1, measure_every=1,
            threaded=false, propagator_telemetry=true)
        saved = solver(ham, 1, 1; settings..., n_blocks=120)
        observed = Float64[]
        function callback(block)
            push!(observed, block.block_energy)
            expected = reblock_analysis(observed)
            @test isequal(block.running_se, expected.naive_se)
            @test isequal(block.reblocked_se, expected.reblocked_se)
            @test isequal(block.tau_int, expected.tau_int)
            return block.block == 120 ? :stop : nothing
        end
        streamed = solver(ham, 1, 1; settings..., n_blocks=100_000_000,
            on_block=callback, store_block_energies=false)
        @test streamed.n_blocks == length(observed) == 120
        @test observed == saved.telemetry.block_energies
        @test streamed.telemetry.block_energies === nothing
        expected = reblock_analysis(observed)
        @test streamed.energy == saved.energy == expected.mean
        @test streamed.energy_se == saved.energy_se == expected.naive_se
        @test streamed.reblocked_se == saved.reblocked_se == expected.reblocked_se
        @test streamed.tau_int == saved.tau_int == expected.tau_int
    end
end
