# Choosing a method

English | [中文](../../zh/reference/methods_cheatsheet.md)

Call `engine_solve!(eng, tier)` for one endpoint. Use Ha for energies and Ha⁻¹ for inverse temperature.

| Tier | Purpose and limits |
|---|---|
| `:hf` | HF/UHF reference. Check SCF convergence. |
| `:fci` | Ground or canonical reference for small sectors. |
| `:small_p` | Fixed-grid thermal estimate. Refine P. |
| `:contour` | Thermal contour sampling. Compare at equal cost. |
| `:adaptive` | Paired grids. Check the stopping reason. |
| `:phaseless` | Ground state with a single determinant. Check projection bias. |
| `:multidet_phaseless` | Ground state with a trial expansion. Vary the active space. |
| `:auto` | Diagnostic routing. Inspect the selected tier. |
| `:gaussian_cv` | Experimental internal energy. Free energy is unavailable. |
| `:spa` | Diagnostic only. Known one-electron energy error. |

For two endpoints see [paired differences](../guide/differential.md). Experimental tiers are excluded from automatic selection.
