# Resolve the checkout, documentation tools and bundled standard libraries only.
empty!(LOAD_PATH)
append!(LOAD_PATH, [dirname(@__DIR__), @__DIR__, "@stdlib"])
using Documenter
using Opath

lang = isempty(ARGS) ? "all" :
    length(ARGS) == 2 && first(ARGS) == "--lang" ? last(ARGS) : ""
lang in ("en", "zh", "all") || error("Usage: make.jl [--lang en|zh|all]")
pretty = get(ENV, "CI", nothing) == "true"
guides = ["guide/$name.md" for name in
    ("frontend_and_io", "deterministic_methods", "lrfep_and_afqmc", "differential", "engine_and_plugins")]
refs = ["reference/methods_cheatsheet.md", "reference/api.md"]

# Each Documenter run owns one language. Resolve the sibling-site link before
# Documenter checks links, leaving GitHub's Markdown targets intact on disk.
function prepare_source(root, language)
    src = joinpath(@__DIR__, "src", language)
    dest = joinpath(root, "src", language)
    mkpath(dirname(dest))
    cp(src, dest)
    cp(joinpath(@__DIR__, "assets"), joinpath(dest, "assets"); force=true)
    other = language == "en" ? "zh" : "en"
    label = language == "en" ? "中文" : "English"
    for (dir, _, files) in walkdir(dest), file in files
        endswith(file, ".md") || continue
        path = joinpath(dir, file)
        page = relpath(path, dest)
        counterpart = joinpath(@__DIR__, "src", other, page)
        isfile(counterpart) || error("Missing translation: $page")
        target = relpath(counterpart, dirname(joinpath(src, page)))
        lines = readlines(path)
        idx = findfirst(l -> occursin("[$label]($target)", l), lines)
        isnothing(idx) && error("Missing language link: $path")
        html = pretty && file != "index.md" ? joinpath(splitext(page)[1], "index.html") :
            splitext(page)[1] * ".html"
        href = relpath(joinpath(other, html), dirname(joinpath(language, html)))
        home = relpath("index.html", dirname(joinpath(language, html)))
        lines[idx] = """```@raw html
        <p><a data-language data-home="$home" lang="$other" href="$href">$label</a></p>
        ```"""
        count(l -> occursin(r"^#+ ", l), lines) ==
            count(l -> occursin(r"^#+ ", l), readlines(counterpart)) ||
            error("Translation headings differ for $page")
        # Matching section IDs keep bookmarks usable across translations.
        section = 0
        for i in eachindex(lines)
            m = match(r"^(#+) (.+)$", lines[i])
            isnothing(m) && continue
            section += 1
            lines[i] = "$(m[1]) [$(m[2])](@id $(replace(splitext(page)[1], "/" => "-"))-$section)"
        end
        write(path, join(lines, "\n") * "\n")
    end
end

for language in (lang == "all" ? ("en", "zh") : (lang,))
    en = language == "en"
    mktempdir() do root
        prepare_source(root, language)
        makedocs(; root, source="src/$language", build=joinpath(@__DIR__, "build", language),
            modules=[Opath, Opath.Core, Opath.Apps], checkdocs=:exports, warnonly=false,
            remotes=nothing, sitename=en ? "Opath.jl" : "Opath.jl 中文文档",
            pages=["index.md", "getting_started.md", (en ? "Guides" : "指南") => guides,
                (en ? "Reference" : "参考") => refs],
            format=Documenter.HTML(; prettyurls=pretty, lang=language, edit_link=nothing,
                inventory_version=string(pkgversion(Opath)), size_threshold_warn=150 * 1024,
                repolink=nothing,
                assets=["assets/reading.css", "assets/navigation.js"]))
    end
end

# The site is published as a single unversioned snapshot.
build = joinpath(@__DIR__, "build")
write(joinpath(build, "versions.js"), "// Single version.\n")
for language in (lang == "all" ? ("en", "zh") : (lang,))
    write(joinpath(build, language, "siteinfo.js"), "// Single version.\n")
end
if lang == "all"
    home = read(joinpath(@__DIR__, "index.html"), String)
    home = replace(home, "{{VERSION}}" => string(pkgversion(Opath)))
    if !pretty
        home = replace(home, "getting_started/index.html" => "getting_started.html")
    end
    write(joinpath(build, "index.html"), home)
    touch(joinpath(build, ".nojekyll"))
end
