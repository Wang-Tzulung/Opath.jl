function Base.show(io::IO, ::MIME"text/plain", d::OpathDiagnosis)
    @printf(io, "OpathDiagnosis(regime=:%s, recommended=:%s, uhf_trial=%s, gap=%.4f Ha, dUHF=%.4f Ha, |MP2-dRPA|=%.4f Ha)",
        d.regime, d.recommended_tier, d.use_uhf_trial, d.homo_lumo_gap, d.uhf_energy_drop, d.mp2_drpa_diff)
    print(io, '\n', d.rationale)
end

function Base.show(io::IO, ::MIME"text/plain", r::OpathTierResult)
    hits_str = isempty(r.cache_hits) ? "none" : join(string.(r.cache_hits), ",")
    @printf(io, "OpathTierResult(tier=:%s, E=%.8f Ha ± %.2e, F=%.8f Ha, beta=%s, time=%.3fs, reused=[%s])",
        r.tier, r.energy, r.energy_se, r.free_energy,
        isinf(r.beta) ? "Inf" : @sprintf("%.2f", r.beta),
        r.elapsed_sec, hits_str)
    if hasproperty(r.details, :dispersion_advisory)
        print(io, '\n', r.details.dispersion_advisory)
    end
end

function Base.show(io::IO, ::MIME"text/plain", eng::OpathEngine)
    println(io, "OpathEngine(\"$(eng.name)\", source=:$(eng.source_kind), spin=($(eng.n_up), $(eng.n_dn)), M=$(eng.M))")
    println(io, "  cached: source=$(eng.source_cache !== nothing), ham=$(eng.ham_cache !== nothing), factor=$(eng.factor_cache !== nothing), hf=$(length(eng.hf_cache)), plugin caches=$(length(eng.plugin_caches)), active=$(length(eng.active_cache))")
    if !isempty(eng.history)
        print(io, "  trajectory: ")
        print(io, join(["$(r.tier)=$(round(r.energy; digits=6))" for r in eng.history], " -> "))
    end
end
