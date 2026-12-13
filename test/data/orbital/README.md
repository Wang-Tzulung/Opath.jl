# Fixed orbital Hamiltonians

The packed OAPTHDF1 files freeze the H₂, LiH, H₄ and H₂O integrals from
the pre-split regression fixtures. Small-core tests read the one-body matrices,
signed interaction modes, scalar offsets and spin populations directly. The
H₂ trace test also uses frozen pivots and covariance in `test/orbital_fixture.jl`.
The H₂ differential test uses the original cross-geometry overlap matrix.

The four FCIDUMP files preserve the H₂, H₂O and N₂ benchmarks and
reference energies from the multideterminant trajectory and zero-variance tests.
