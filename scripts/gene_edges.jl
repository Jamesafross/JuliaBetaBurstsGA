# Where the best phenotypes of a saved GA generation sit within each
# parameter's bounds (PARAM_BOUNDS in src/types.jl), to see whether the
# search range is too narrow for any parameter.
#
#   julia scripts/gene_edges.jl GEN [N_TOP]
#
# For each parameter it prints the bounds, the lowest, median and highest
# value among the N_TOP best phenotypes (default 20), the same as genes
# (0 = lower bound, 1 = upper bound, on the log10 scale for log-coded
# parameters), the gene spread (std) and a flag when the top phenotypes press
# against a bound: "LOW" or "HIGH" when more than half of them have their gene
# within `edge` (0.05) of that bound. A parameter flagged in the best
# phenotypes is one whose range may be worth widening.

include(joinpath(@__DIR__, "..", "src", "setup", "init.jl"))

args = script_args()
isempty(args) && error("usage: julia scripts/gene_edges.jl GEN [N_TOP]")
gen = parse(Int, args[1])
n_top = parse(Int, get(args, 2, "20"))
edge = 0.05

population = make_population_from_data(generation_dir(ga_data_dir, gen), ga_settings.pop_size)
scored = [phenotype for phenotype in population if !isempty(phenotype.fitness_history) && mean_fitness(phenotype) < PENALTY_FITNESS]
best_first = sort(scored; by = mean_fitness)
top = best_first[1:min(n_top, length(best_first))]

"""A number rounded to 4 significant digits, padded to `width` characters."""
cell(x, width = 11) = rpad(string(round(x; sigdigits = 4)), width)

println("Generation $gen: best $(length(top)) of $(length(scored)) scored phenotypes ",
        "(fitness $(round(mean_fitness(top[1]); digits = 3)) to $(round(mean_fitness(top[end]); digits = 3)))")
println("Genes run 0-1 between the bounds; flagged when over half the best are within $edge of a bound.\n")
println(rpad("parameter", 10), rpad("bounds", 18), rpad("lowest", 11), rpad("median", 11), rpad("highest", 11),
        rpad("genes (low median high)", 26), rpad("spread", 8), "flag")
for (i, name) in enumerate(GA_PARAM_ORDER)
    haskey(FIXED_PARAMS, name) && continue   # held at a fixed value: no gene
    values = [phenotype.param_vec[i] for phenotype in top]
    genes = [encode_param(name, phenotype.param_vec[i]) for phenotype in top]
    low, high = PARAM_BOUNDS[name]
    near_low = count(<=(edge), genes) / length(genes)
    near_high = count(>=(1 - edge), genes) / length(genes)
    flag = near_low > 0.5 ? "LOW" : near_high > 0.5 ? "HIGH" : ""
    scale = is_log_scaled(name) ? " log" : ""
    gene_summary = join(round.((minimum(genes), median(genes), maximum(genes)); digits = 2), "  ")
    println(rpad(string(name), 10), rpad("$low to $high$scale", 18),
            cell(minimum(values)), cell(median(values)), cell(maximum(values)),
            rpad(gene_summary, 26), rpad(round(std(genes); digits = 2), 8), flag)
end
