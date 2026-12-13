# Opath.jl

[![CI](https://github.com/GDufenshuoo/Opath.jl/actions/workflows/cpu.yml/badge.svg?branch=main)](https://github.com/GDufenshuoo/Opath.jl/actions/workflows/cpu.yml)
[![Julia 1.10+](https://img.shields.io/badge/Julia-1.10%2B-9558B2)](https://julialang.org/downloads/)
[![Documentation](https://img.shields.io/badge/docs-online-2563eb)](https://blog.zilongwang.site/Opath-docs/en/)

Opath computes ground-state energies, canonical thermodynamics and energy differences
for low-rank electronic Hamiltonians in a real orthonormal orbital basis.
It includes Hartree–Fock (HF), full configuration interaction (FCI) and auxiliary-field
Monte Carlo (AFQMC) solvers for CPUs.

[API reference](https://blog.zilongwang.site/Opath-docs/en/reference/api/) · [Examples](examples/) · [Contributing](CONTRIBUTING.md)

## Installation

Use Julia 1.10 or later in the 1.x series. The package uses only Julia standard libraries at runtime.
Run the following in a Julia REPL with your project environment active.

```julia
using Pkg
Pkg.add(url="https://github.com/GDufenshuoo/Opath.jl.git")
```

## Quick start

Find the ground state and thermal energy of a half-filled Hubbard dimer with one electron of each spin.

```julia
using Opath

h = [0.0 -1.0; -1.0 0.0]
sites = [[1.0 0.0; 0.0 0.0], [0.0 0.0; 0.0 1.0]]
ham = ISDFHamiltonian(h, [4.0, 4.0], sites)
engine = opath_engine(ham, 1, 1)
ground = engine_solve!(engine, :fci)
thermal = engine_solve!(engine, :fci; beta=1.0)
@assert ground.energy ≈ 2 - sqrt(8)
@show ground.energy thermal.energy thermal.free_energy
```

The four-state sector gives a ground energy of −0.828427125 Ha.
At β = 1 Ha⁻¹ the internal energy is −0.538287172 Ha and the Helmholtz free energy is −1.198768044 Ha.
[The dimer example](examples/hubbard_dimer.jl) checks all three against the analytic spectrum.

## Examples

| Calculation | What to check |
| --- | --- |
| [HF and FCI](docs/src/en/guide/deterministic_methods.md) | SCF convergence and determinant count |
| [Thermal sampling](examples/thermal.jl) | Grid refinement, phase and effective sample size |
| [Phaseless AFQMC](examples/afqmc.jl) | Trial state, walker population, time step and projection length |
| [Differential LRFEP](examples/differential.jl) | Compare paired differences with FCI to detect trial bias even at high correlation |

For molecular calculations, load integrals with `read_fcidump(path)` or `read_df_isdf(path)`,
or build them from coordinates with [OpathFrontend.jl](https://github.com/GDufenshuoo/OpathFrontend.jl).
Keep the basis, spin sector and constant offset fixed when comparing solvers.

See the [method table](docs/src/en/reference/methods_cheatsheet.md) for solver selection.
`:auto` selects a single-endpoint solver and records it in `tier`.
It excludes the experimental `:gaussian_cv` and `:spa` methods. Use `:spa` only for diagnostics
because of a known one-electron defect.

## Development

Clone the repositories you need into a common parent directory. Reuse any existing checkouts.

```sh
git clone https://github.com/GDufenshuoo/Opath.jl.git
cd Opath.jl
julia --project=. -e 'using Pkg; Pkg.instantiate()'
julia --project=. -e 'using Pkg; Pkg.test()'
```

See [CONTRIBUTING.md](CONTRIBUTING.md) for fast tests and the documentation build.

## Citation and license

If you use Opath.jl in your research, please [cite the software](CITATION.cff).

Copyright © 2026 Zilong Wang. Released under the [MIT License](LICENSE).
