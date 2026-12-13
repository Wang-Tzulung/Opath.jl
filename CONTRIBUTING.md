# Developing the standalone CPU package

Use a separate checkout. Runtime code depends only on Julia standard libraries. Keep orbital kernels in `src/core`, references in `src/core/reference` and stateful dispatch in `src/apps`. List the intended user interface explicitly in `src/Opath.jl`. A backend, solver alias or precision mode belongs with the original method.

## How to follow a calculation

| Start at | Follow the computation |
|---|---|
| [Public API](src/Opath.jl) | Grouped exports and the two modules that own them |
| [Engine dispatch](src/apps/engine/dispatch.jl) | Automatic selection and extensions, then [references](src/apps/engine/references.jl), [thermal tiers](src/apps/engine/thermal.jl) or [projection](src/apps/engine/projection.jl) |
| [Adaptive sampling](src/core/orbital_lrfep/adaptive_sampling.jl) | [Grid controller](src/core/orbital_lrfep/adaptive/solver.jl), [path estimates](src/core/orbital_lrfep/adaptive/estimates.jl) and [batch scheduling](src/core/orbital_lrfep/adaptive/batches.jl) |
| [Phaseless projection](src/core/afqmc/driver.jl) | [Walker storage](src/core/afqmc/workspaces.jl), [propagation](src/core/afqmc/propagation.jl) and [multideterminant Wick contractions](src/core/multidet_wick.jl) |
| [Paired calculations](src/apps/engine/differential.jl) | [Field matching and paired statistics](src/core/differential_lrfep.jl) |

## Checks from the repository root

```sh
export JULIA_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1
julia --startup-file=no --project=. scripts/check_catalog.jl
julia --startup-file=no --project=. examples/hubbard_dimer.jl
julia --startup-file=no --project=. -e 'foreach(include, ARGS)' examples/thermal.jl examples/afqmc.jl examples/differential.jl
OPATH_TEST_PROFILE=fast julia --startup-file=no --project=. test/runtests.jl
julia --startup-file=no --project=. -e 'using Pkg; Pkg.test()'
```

The fast profile covers public entry points, architecture, selected propagators, reblocking, paired differences and file I/O. The default suite adds thermal, contour and multideterminant regressions. Fixed [orbital inputs](test/data/orbital/README.md) ship with the tests. The water FCIDUMP in `test/data/dcsd` is retained for contour regression.

## Documentation

```sh
julia --startup-file=no --project=docs -e 'using Pkg; Pkg.instantiate()'
julia --startup-file=no --project=docs docs/make.jl
```

Open `docs/build/index.html`. Keep English and Chinese page paths and section order aligned. API entries are generated from exported docstrings. The catalog check compares the single-endpoint names in both tables with the runtime registry.

For the hosted layout build with `CI=true`. Run `python3 scripts/check_site.py` to verify links and the static file list. Publish only the checked output of `docs/build/` to the separate documentation repository. Review generated API pages before publication. Never push the source repository to the documentation remote.

## Method review

- Document the physical quantity, units, particle sector, inputs, defaults, approximation and failure behavior. Cite the underlying algorithm and identify the specific changes being evaluated.
- Include a minimal example, a limiting or invalid case and a same-Hamiltonian reference. Explain time and memory scaling in the variables controlling cost. Separate preprocessing from repeated measurements.
- For stochastic methods record random streams, independent repetitions, time steps, equilibration, population and block diagnostics. Compare errors at equal cost. A smaller statistical error alone cannot demonstrate improved accuracy.
- For changes to automatic selection, test routing and fallbacks with and without external registrations. Retain counterexamples and state limitations in the method table.

## Before public distribution

Confirm authorship, licensing and citation metadata with the maintainers. Review fixture provenance, redistribution scope and repository history. Verify the target Julia versions in a clean environment.
