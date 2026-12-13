# Engine state and extensions

English | [中文](../../zh/guide/engine_and_plugins.md)

Create one engine per Hamiltonian and spin sector. Treat the source arrays as immutable while the engine caches intermediates. Use `engine_summary(eng)` to inspect the history and `engine_clear_cache!(eng)` to reset it.

`engine_diagnose!(eng)` recommends a tier. For reproducible comparisons, specify a tier, record the resolved `result.tier` and save the solver options. `target_tol` affects routing. For adaptive sampling configure `tol` separately.

`engine_tiers().registered` lists process-wide extensions. A registered handler receives an engine, cache hits and keyword arguments including `beta` and returns an `OpathTierResult`. Use a unique name and unregister it in a `finally` block. This checkout includes no external solvers.
