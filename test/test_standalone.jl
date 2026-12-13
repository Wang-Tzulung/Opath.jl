using Opath, Test

@testset "Public orbital constructor" begin
    h = [0.0 -1.0; -1.0 0.0]
    sites = [[1.0 0.0; 0.0 0.0], [0.0 0.0; 0.0 1.0]]
    weights = [4.0, 4.0]
    ham = ISDFHamiltonian(h, weights, sites; E_nn=0.25)
    h[1, 1] = weights[1] = sites[1][1, 1] = 9
    @test ham.H1[1, 1] == 0
    @test isdf_eri(ham, 1, 1, 1, 1) == 4
    @test engine_solve!(opath_engine(ham, 1, 1), :fci).energy ≈ 2 - sqrt(8) + 0.25
    @test isdf_eri(ISDFHamiltonian([0;;], [-2], [[1;;]]), 1, 1, 1, 1) == -2
    @test isempty(ISDFHamiltonian([0;;], Float64[], Matrix{Float64}[]).L_ops)
    @test_throws ArgumentError ISDFHamiltonian(zeros(2, 1), weights, sites)
    @test_throws ArgumentError ISDFHamiltonian([1 1; 0 1], weights, sites)
    @test_throws ArgumentError ISDFHamiltonian([NaN;;], [1], [[1;;]])
    @test_throws ArgumentError ISDFHamiltonian(h, [1], sites)
    @test_throws ArgumentError ISDFHamiltonian(h, [1], [[1;;]])
    @test_throws ArgumentError ISDFHamiltonian(h, [1], [[1 0; 1 1]])
    @test_throws ArgumentError ISDFHamiltonian(h, [Inf, 0], sites)
    @test_throws ArgumentError ISDFHamiltonian(h, weights, sites; E_nn=Inf)
end
