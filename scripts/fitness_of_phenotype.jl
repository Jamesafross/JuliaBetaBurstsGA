# Print the fitness of one evaluated phenotype.
#
#   julia --project=. scripts/fitness_of_phenotype.jl GEN PHENOTYPE

include(joinpath(@__DIR__, "..", "init.jl"))

gen = parse(Int, get(ARGS, 1, "1"))
ph  = parse(Int, get(ARGS, 2, "1"))
println(calculate_fitness(meg_data_dir, joinpath(ga_data_dir, "Gen$gen", "Phenotype$ph")))
