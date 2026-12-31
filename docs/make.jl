# Builds the JuliaBetaBurstsGA documentation with Documenter.jl.
#
#   julia --project=docs -e 'using Pkg; Pkg.instantiate()'   # first time only
#   julia --project=docs docs/make.jl
#
# The site is written to docs/build (open docs/build/index.html). On GitHub,
# the Documentation workflow builds it and pushes it to the gh-pages branch.

using Documenter

# The GA code is a set of scripts rather than a package, so here it is
# loaded into a module of its own (the same way the tests load it), which
# gives Documenter a module to read the docstrings from. Nothing is run:
# config/ is not read and no log is started.
module JuliaBetaBurstsGA
    using TOML, LinearAlgebra, StaticArrays, Random, Parameters, Dates, MAT,
          DelimitedFiles, JSON3, ProgressMeter, Statistics, DSP, StatsBase, JLD2
    const PENALTY_FITNESS = 1e9
    include(joinpath(@__DIR__, "..", "src", "load_code.jl"))
end

# The API reference has one page per folder of src/. The pages are written
# here from the folder listing on every build, so a new source file appears
# in the docs without anyone having to add it by hand.
const API_FOLDERS = [
    # folder     page title                    what is in it
    ("model",    "The neural mass model",      "The single-region neural mass model, its parameters and their coding as genes, and the Euler-Maruyama solver."),
    ("bursts",   "Burst statistics",           "Burst statistics from the HMM (through HMMMAR.jl) or the threshold method, and the MEG reference."),
    ("fitness",  "Fitness",                    "Simulating a generation of phenotypes and scoring their bursts against the MEG."),
    ("ga",       "Genetic algorithm",          "The GA loop: selection, duplicate checks, diversity, mutation and crossover."),
    ("search",   "Sweep, CMA-ES and search",   "The parameter sweep, CMA-ES, and the search that combines them."),
    ("settings", "Settings",                   "Every setting with its allowed values, reading and checking them, and which ones a carried-on run keeps."),
    ("io",       "Logging and output",         "The log, saving and loading phenotypes, generation reports, plots and emails."),
    ("network",  "Network",                    "The 78-region network: connectome, network model, fitting the network to the MEG, regional heterogeneity, functional connectivity, analysis, settings and plots."),
]

"""Write docs/src/api/<folder>.md: a title, a short intro, the list of files
and an `@autodocs` block for every `.jl` file in `src/<folder>/`."""
function write_api_page(folder, title, intro)
    src_dir = joinpath(@__DIR__, "..", "src", folder)
    files = sort(filter(f -> endswith(f, ".jl"), readdir(src_dir)))
    file_list  = join(("- `src/$folder/$f`" for f in files), "\n")
    page_names = join(("    \"$folder/$f\"," for f in files), "\n")
    page = """
    # $title

    $intro

    Files:

    $file_list

    ```@autodocs
    Modules = [JuliaBetaBurstsGA]
    Pages = [
    $page_names
    ]
    ```
    """
    write(joinpath(@__DIR__, "src", "api", "$folder.md"), page)
end

for (folder, title, intro) in API_FOLDERS
    write_api_page(folder, title, intro)
end

makedocs(
    sitename = "JuliaBetaBurstsGA",
    modules  = [JuliaBetaBurstsGA, JuliaBetaBurstsGA.ThresholdBursts],
    format   = Documenter.HTML(
        prettyurls = get(ENV, "CI", nothing) == "true",
        edit_link  = "main",
        inventory_version = "dev",
        # the GA API page is long; only fail past 500 KiB
        size_threshold_warn = 200 * 1024,
        size_threshold      = 500 * 1024,
    ),
    pages = [
        "Home"                          => "index.md",
        "Command examples"              => "commands.md",
        "Running the GA"                => "running.md",
        "Running on a cloud spot VM"    => "cloud.md",
        "CMA-ES optimiser"              => "cmaes.md",
        "Slow gate on the noise"        => "gate.md",
        "Thalamic input"                => "thalamus.md",
        "Basal ganglia loop"            => "basal_ganglia.md",
        "Tracking a run and plotting"   => "tracking.md",
        "Parameter sweep and analysis"  => "sweep.md",
        "78-region network"             => "network.md",
        "Drive plane: bifurcations and noise" => "dynamics.md",
        "How HMMMAR.jl is used"         => "hmmmar.md",
        "Threshold burst method"        => "threshold.md",
        "Scripts"                       => "scripts.md",
        "API reference" => [
            "Types and parameter table"  => "api/types.md",
            "The neural mass model"      => "api/model.md",
            "Burst statistics"           => "api/bursts.md",
            "Fitness"                    => "api/fitness.md",
            "Genetic algorithm"          => "api/ga.md",
            "Sweep, CMA-ES and search"   => "api/search.md",
            "Settings"                   => "api/settings.md",
            "Logging and output"         => "api/io.md",
            "Network"                    => "api/network.md",
        ],
    ],
    # every docstring in the code must appear somewhere in the docs
    checkdocs = :all,
)

deploydocs(
    repo      = "github.com/Jamesafross/JuliaBetaBurstsGA.git",
    devbranch = "main",
    push_preview = false,
)
