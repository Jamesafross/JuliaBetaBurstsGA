# Print the fitness of one evaluated phenotype.
#
#   julia --project=. scripts/fitness_of_phenotype.jl GEN PHENOTYPE

include(joinpath(@__DIR__, "..", "init.jl"))

gen = parse(Int, get(script_args(), 1, "1"))
ph  = parse(Int, get(script_args(), 2, "1"))
println(fitness_terms(meg_data_dir, joinpath(ga_data_dir, "Gen$gen", "Phenotype$ph"); fitness_options...))
