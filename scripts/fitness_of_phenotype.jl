# Print the fitness of one evaluated phenotype.
#
#   julia scripts/fitness_of_phenotype.jl GEN PHENOTYPE

include(joinpath(@__DIR__, "..", "src", "setup", "init.jl"))

gen = parse(Int, get(script_args(), 1, "1"))
phenotype  = parse(Int, get(script_args(), 2, "1"))
println(fitness_terms(meg_data_dir, joinpath(generation_dir(ga_data_dir, gen), "Phenotype$phenotype"); fitness_options...))
