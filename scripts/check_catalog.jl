# Keep both language versions synchronized with a fresh engine process.
using Opath
tiers = engine_tiers()
isempty(tiers.registered) || error("Check the catalog without external tiers")
for language in ("en", "zh")
    path = joinpath(@__DIR__, "..", "docs", "src", language, "reference", "methods_cheatsheet.md")
    names = Symbol[]
    for line in eachline(path)
        m = match(r"^\| `:(\w+)` \|", line)
        isnothing(m) || push!(names, Symbol(m[1]))
    end
    allunique(names) || error("Duplicate tier in $path")
    Set(names) == Set(tiers.all) || error("Check tier names in $path against $(tiers.all)")
    println(language, " catalog matches ", length(names), " built-in tier names")
end
