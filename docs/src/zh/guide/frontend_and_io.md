# 轨道输入和文件

[English](../../en/guide/frontend_and_io.md) | 中文

在仓库根目录运行以下示例。固定的 H₂ 输入应得到约 −1.061211271 Ha。

```julia
using Opath
input = read_df_isdf("test/data/orbital/h2_eq_sz.df")
eng = opath_engine(input.ham, input.n_up, input.n_dn)
@show engine_solve!(eng, :fci).energy
```

文本积分使用 `read_fcidump(path)`。核对 `n_up`、`n_dn`、常数项和积分约定。FCIDUMP 分解可能截断部分模态，比较拟合时请记录 `discarded_frobenius` 和阈值。

直接构造 `ISDFHamiltonian` 时提供未做辅助场平移的单体矩阵、有符号权重及对应的对称矩阵。核排斥能和冻芯常数在 `E_nn` 中计入一次。只有 XYZ 几何时需要先在外部生成积分。
