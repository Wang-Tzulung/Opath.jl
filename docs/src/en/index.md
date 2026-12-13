# Opath.jl

English | [中文](../zh/index.md)

Opath computes electronic energies in a real orthonormal orbital basis. This guide covers the CPU package, from its first calculation to the interpretation of statistical errors.

## Start with your input

| What you have | First calculation |
|---|---|
| No integral files | [Build a Hubbard dimer](getting_started.md) and verify three quantities against its four energy levels. |
| FCIDUMP or packed DF integrals | [Read a molecule](guide/frontend_and_io.md) and check the electron count, constant offset and [reference energies](guide/deterministic_methods.md). |
| A pair of Hamiltonians | [Estimate an energy change](guide/differential.md) using coupled random fields. Check the sign and trial dependence. |

## Plan a comparison

Choose a [solver and observable](reference/methods_cheatsheet.md). Start with a small sector that admits full configuration interaction (FCI). Use that reference to test [thermal sampling or ground-state projection](guide/lrfep_and_afqmc.md) before increasing the problem size.

See [engine state](guide/engine_and_plugins.md) for caching and extensions. The [API reference](reference/api.md) lists the exported types and functions.

Run the Julia examples from the Opath.jl checkout.
