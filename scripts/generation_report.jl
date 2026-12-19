# Print (again) the report of a finished generation, the top phenotypes by
# mean fitness and their burst statistics next to the MEG data, and redraw
# its violin plot (Gen<GEN>/violins.png).
#
#   julia scripts/generation_report.jl GEN [N_TOP]

include(joinpath(@__DIR__, "..", "src", "setup", "init.jl"))

gen   = parse(Int, script_args()[1])
n_top = parse(Int, get(script_args(), 2, string(ga_settings.n_top)))
gen_dir = generation_dir(ga_data_dir, gen)
n = count(d -> startswith(d, "Phenotype"), readdir(gen_dir))
population = make_population_from_data(gen_dir, n)
fitnesses = [last(phenotype.fitness_history) for phenotype in population]
print(generation_report(gen, gen_dir, population, fitnesses, meg_data_dir; n_top))
top = sortperm(mean_fitness.(population))[1:min(n_top, n)]
println("Saved ", plot_generation_violins(joinpath(gen_dir, "violins.png"), gen_dir, top, meg_data_dir;
                                          gen, fitness = mean_fitness.(population[top])))
