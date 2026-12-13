using LinearAlgebra, Opath

orbital_fixture(name) = read_df_isdf(joinpath(@__DIR__, "data", "orbital", name * ".df")).ham

# Independent rank-one fits to the two H2 trace Hamiltonians. The frozen
# pivots and covariance reproduce the original propagation and random draws.
function orbital_trace_factor(ham, name)
    P, K = if name == "h2_trace_eq"
        ([0.5763084162198159 0.5894606353635123 0.9870777179155997;
          0.8172322860693937 -0.8077971028400909 0.16024225034157377],
         [0.39751598830883766 0.16856049224440411 0.16033598905783075;
          0.16856049224440411 0.5172995281300472 0.19836539406901663;
          0.16033598905783075 0.19836539406901663 0.14020409955940694])
    else
        ([-0.6212339570435349 -0.6212339570434451 -0.9998952217418603;
           0.783625146748132 -0.7836251467482033 0.014475687817708926],
         [0.46961788916702296 0.15668250982894377 0.1199253040875371;
          0.15668250982894377 0.47680981448770793 0.12196308279016757;
          0.1199253040875371 0.12196308279016757 0.06853728052158962])
    end
    B_pos, B_neg = Opath.Core._lrfep_covariance_factors(K, 1e-10)
    correction = P * (K .* (P' * P)) * P'
    return OrbitalLRFEPFactor(ham.M, size(P, 2), size(P, 2), ham.H1,
        ham.H1 - (correction + correction') / 4, ham.E_nn, P, B_pos, B_neg, nothing, nothing)
end
