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
# config.toml is not read and no log is started.
module JuliaBetaBurstsGA
    using TOML, LinearAlgebra, StaticArrays, Random, Parameters, Dates, MAT,
          DelimitedFiles, JSON3, ProgressMeter, Statistics, DSP, StatsBase, JLD2
    const PENALTY_FITNESS = 1e9
    include(joinpath(@__DIR__, "..", "src", "load_code.jl"))
end

makedocs(
    sitename = "JuliaBetaBurstsGA",
    modules  = [JuliaBetaBurstsGA],
    format   = Documenter.HTML(
        prettyurls = get(ENV, "CI", nothing) == "true",
        edit_link  = "main",
        inventory_version = "dev",
    ),
    pages = [
        "Home"                          => "index.md",
        "Command examples"              => "commands.md",
        "Running the GA"                => "running.md",
        "CMA-ES optimiser"              => "cmaes.md",
        "Tracking a run and plotting"   => "tracking.md",
        "Parameter sweep and analysis"  => "sweep.md",
        "78-region network"             => "network.md",
        "Drive plane: bifurcations and noise" => "dynamics.md",
        "How HMMMAR.jl is used"         => "hmmmar.md",
        "Scripts"                       => "scripts.md",
        "API reference" => [
            "Types and parameter table"  => "api/types.md",
            "The neural mass model"      => "api/model.md",
            "Genetic algorithm"          => "api/ga.md",
            "Burst statistics"           => "api/bursts.md",
            "Config, logging and output" => "api/io.md",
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
