# Reference energies

English | [中文](../../zh/guide/deterministic_methods.md)

At zero temperature use `engine_solve!(eng, :hf)` and inspect `details.converged`. Repeat with `unrestricted=true` when spin symmetry breaking is plausible. Compare states in the same basis and electron sector.

Use `:fci` for a fixed spin sector with at most 64 orbitals and 2,500 determinants. With finite `beta` it returns canonical internal energy and Helmholtz free energy. Thermal HF uses mean occupations. Its ensemble can differ from the exact fixed-particle trace.

FCI is exact for the supplied finite Hamiltonian. It cannot measure errors in fitting, frozen-core selection or basis truncation. Check orbital rotations and active-space choices separately.
