# Orbital input and files

English | [中文](../../zh/guide/frontend_and_io.md)

Run this example from the repository root. The fixed H₂ input gives approximately −1.061211271 Ha.

```julia
using Opath
input = read_df_isdf("test/data/orbital/h2_eq_sz.df")
eng = opath_engine(input.ham, input.n_up, input.n_dn)
@show engine_solve!(eng, :fci).energy
```

Use `read_fcidump(path)` for text integrals. Check `n_up`, `n_dn`, the constant energy offset and the integral convention. FCIDUMP factorization can truncate modes. Record `discarded_frobenius` and the threshold when comparing fits.

For direct construction, pass an unshifted one-body matrix and a vector of signed weights and symmetric matrices to `ISDFHamiltonian`. Include the nuclear and frozen-core constants once in `E_nn`. Prepare integrals externally if starting from an XYZ geometry.
