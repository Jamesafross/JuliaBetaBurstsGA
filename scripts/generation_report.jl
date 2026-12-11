# Print (again) the report of a finished generation: the top phenotypes by
# mean fitness and their burst statistics next to the MEG data.
#
#   julia --project=. scripts/generation_report.jl GEN [N_TOP]

include(joinpath(@__DIR__, "..", "init.jl"))

gen   = parse(Int, ARGS[1])
n_top = parse(Int, get(ARGS, 2, string(ga_settings.n_top)))
gen_dir = joinpath(ga_data_dir, "Gen$gen")
n = count(d -> startswith(d, "Phenotype"), readdir(gen_dir))
population = make_population_from_data(gen_dir, n)
fitnesses = [last(ph.fitness_history) for ph in population]
print(generation_report(gen, gen_dir, population, fitnesses, meg_data_dir; n_top))
