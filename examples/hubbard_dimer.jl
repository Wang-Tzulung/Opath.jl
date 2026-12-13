# From the repository root: julia --startup-file=no --project=. examples/hubbard_dimer.jl
using Opath
using Printf

# Half-filled, two-site Hubbard model in the sector (N_up, N_down) = (1, 1).
# The integral representation takes the bare one-body matrix, with no HS shift.
t, U = 1.0, 4.0
h = [0.0 -t; -t 0.0]
sites = [[1.0 0.0; 0.0 0.0], [0.0 0.0; 0.0 1.0]]
ham = ISDFHamiltonian(h, [U, U], sites)
eng = opath_engine(ham, 1, 1)

# Four analytic eigenvalues in this spin sector. Energies use Hartree.
gap = hypot(U, 4t)
levels = [(U - gap) / 2, 0.0, U, (U + gap) / 2]
ground = engine_solve!(eng, :fci)
@assert ground.details.dim == length(levels)
@assert isapprox(ground.energy, first(levels); atol=1e-11)
@printf("Ground state     E = %.9f Ha\n", ground.energy)

# Canonical internal energy and Helmholtz free energy at beta = 1 Ha^-1.
beta = 1.0
weights = exp.(-beta .* levels)
thermal = engine_solve!(eng, :fci; beta)
@assert isapprox(thermal.energy, sum(levels .* weights) / sum(weights); atol=1e-11)
@assert isapprox(thermal.free_energy, -log(sum(weights)) / beta; atol=1e-11)
@printf("Canonical        U = %.9f Ha, F = %.9f Ha\n", thermal.energy, thermal.free_energy)
