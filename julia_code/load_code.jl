# Loads all GA code (types and functions) without reading config.toml or
# starting the logger, so tests can use it on its own. init.jl includes this.

include(joinpath(@__DIR__, "structures.jl"))

for sub in ("utils", "neural_mass_model", "genetic_algorithm", "thresholding", "hmm")
    dir = joinpath(@__DIR__, sub)
    for file in sort(readdir(dir))
        endswith(file, ".jl") && include(joinpath(dir, file))
    end
end
