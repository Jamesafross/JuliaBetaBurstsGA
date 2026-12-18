# How spread out a saved GA generation is, to see whether the best phenotypes
# have converged onto one point and to choose [diversity] elite_min_distance.
#
#   julia scripts/population_diversity.jl GEN [N_TOP]
#
# Prints the gene spread (mean root mean square gene distance; uniformly
# random phenotypes are about 0.41 apart) of the whole generation and of its
# N_TOP best (default 10), then for each of the N_TOP best its mean fitness
# and its distance to the best and to its nearest better phenotype. Distances
# are in gene units (genes run 0-1 between each parameter's bounds).

include(joinpath(@__DIR__, "..", "src", "setup", "init.jl"))

args = script_args()
isempty(args) && error("usage: julia scripts/population_diversity.jl GEN [N_TOP]")
gen = parse(Int, args[1])
n_top = parse(Int, get(args, 2, "10"))

population = make_population_from_data(generation_dir(ga_data_dir, gen), ga_settings.pop_size)
scored = [phenotype for phenotype in population if !isempty(phenotype.fitness_history) && mean_fitness(phenotype) < PENALTY_FITNESS]
best_first = sort(scored; by = mean_fitness)
top = best_first[1:min(n_top, length(best_first))]

println("Generation $gen: $(length(scored)) of $(length(population)) phenotypes scored")
println("Gene spread, all scored:  $(round(gene_spread(scored); digits = 3))")
println("Gene spread, best $(length(top)):     $(round(gene_spread(top); digits = 3))")
println()
println(rpad("rank", 6), rpad("fitness", 10), rpad("to best", 10), "to nearest better")
for (rank, phenotype) in enumerate(top)
    to_best = gene_distance(phenotype, top[1])
    to_nearest_better = rank == 1 ? NaN : minimum(gene_distance(phenotype, better) for better in top[1:(rank - 1)])
    println(rpad(rank, 6), rpad(round(mean_fitness(phenotype); digits = 3), 10),
            rpad(round(to_best; digits = 3), 10), round(to_nearest_better; digits = 3))
end
