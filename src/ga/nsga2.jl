# Multi-objective selection in the style of NSGA-II (Deb et al. 2002), used
# when config/ga has `[ga] mode = "nsga2"`.
#
# The usual GA adds the fitness terms (duration, amplitude, rate, ...) into
# one number. Here each term is kept as its own objective, and phenotypes are
# ranked by Pareto dominance instead: phenotype A dominates B if A is no worse
# than B on every term and better on at least one. The phenotypes nobody
# dominates form the first Pareto front; take them away and the next ones
# nobody dominates form the second front, and so on. Within a front,
# phenotypes in sparse regions (large crowding distance) are preferred, which
# keeps the whole front covered instead of piling up in one corner.
#
# The front answers a question the summed fitness cannot: if improving the
# rate term can only be bought by making duration or amplitude worse, the
# front shows that trade-off directly.
#
# Fitness is noisy, so:
#   - each objective is the mean of that term over all of a phenotype's
#     evaluations (survivors are re-scored every generation, on that
#     generation's shared trials, so their means firm up over time);
#   - `[nsga2] dominance_tolerance` makes dominance need a clear margin: A
#     only dominates B if A is better by more than the tolerance on some term
#     and not worse by more than the tolerance on any term.
#
# One final fit is picked from the first front by `[nsga2] pick`:
#   "lowest_sum": the front member with the lowest summed fitness (the same
#                 number the single-objective GA minimises);
#   "knee":       each term is rescaled to 0-1 across the front, and the
#                 member closest to the ideal corner (0, 0, ...) is picked:
#                 the best compromise, with no term sacrificed.
#
# Survivors, children and random phenotypes are made in the same proportions
# as the single-objective GA (see `next_generation_nsga2`), so the run is
# otherwise the same: shared noise per generation, early stopping, adaptive
# mutation, progress.csv, summary.txt and restart.jl all work as before.

"""How a final fit is picked from the first Pareto front (`[nsga2] pick`)."""
const NSGA2_PICK_RULES = ("lowest_sum", "knee")

"""
    nsga2_settings_from_config(cfg) -> NamedTuple

The `[nsga2]` settings: `dominance_tolerance` (fitness units) and `pick`
(one of `NSGA2_PICK_RULES`, as a Symbol).
"""
function nsga2_settings_from_config(cfg::AbstractDict)
    section = get(cfg, "nsga2", Dict{String,Any}())
    return (dominance_tolerance = Float64(get(section, "dominance_tolerance", 0.0)),
            pick = Symbol(get(section, "pick", "lowest_sum")))
end

"""
    mean_objectives(phenotype, n_objectives) -> Vector{Float64}

Each fitness term averaged over the phenotype's evaluations
(`objective_history`). Evaluations with a different number of terms (scored
before the fitness settings changed, e.g. width terms turned on) are left
out. A phenotype with no recorded terms gets `PENALTY_FITNESS` for every
term, so it is ranked last.
"""
function mean_objectives(phenotype::Phenotype, n_objectives::Integer)
    history = filter(terms -> length(terms) == n_objectives, phenotype.objective_history)
    isempty(history) && return fill(Float64(PENALTY_FITNESS), n_objectives)
    return [mean(terms[k] for terms in history) for k in 1:n_objectives]
end

"""
    dominates(a, b; tolerance = 0.0) -> Bool

Whether objective vector `a` dominates `b` (lower is better): `a` is better
than `b` by more than `tolerance` on at least one objective and worse by no
more than `tolerance` on any. With `tolerance = 0` this is plain Pareto
dominance. Two vectors can never dominate each other.
"""
function dominates(a::AbstractVector, b::AbstractVector; tolerance::Real = 0.0)
    clearly_better_somewhere = false
    for k in eachindex(a, b)
        a[k] > b[k] + tolerance && return false
        a[k] < b[k] - tolerance && (clearly_better_somewhere = true)
    end
    return clearly_better_somewhere
end

"""
    pareto_fronts(objectives; tolerance = 0.0) -> Vector{Vector{Int}}

Sort points into Pareto fronts. `objectives[i]` is the objective vector of
point `i`. The first front holds the indices of the points no other point
dominates (see `dominates`), the second front those that only points of the
first front dominate, and so on. Every point is in exactly one front.

With a tolerance, dominance can (rarely) go round in a circle; if no point
of those left is undominated, they all go into one last front.
"""
function pareto_fronts(objectives::AbstractVector; tolerance::Real = 0.0)
    remaining = collect(eachindex(objectives))
    fronts = Vector{Int}[]
    while !isempty(remaining)
        front = [i for i in remaining
                 if !any(j -> j != i && dominates(objectives[j], objectives[i]; tolerance), remaining)]
        isempty(front) && (front = copy(remaining))
        push!(fronts, front)
        remaining = setdiff(remaining, front)
    end
    return fronts
end

"""
    crowding_distances(objectives, front) -> Vector{Float64}

NSGA-II crowding distance of each point in `front` (indices into
`objectives`), in the same order as `front`. For each objective the points
are sorted, the two end points get `Inf`, and every other point adds the
gap between its two neighbours divided by the objective's range on the
front. A large distance means the point sits in a sparse part of the front.
"""
function crowding_distances(objectives::AbstractVector, front::AbstractVector{<:Integer})
    n = length(front)
    distances = zeros(n)
    n <= 2 && return fill(Inf, n)
    for k in eachindex(objectives[first(front)])
        values = [objectives[i][k] for i in front]
        order = sortperm(values)
        value_range = values[order[end]] - values[order[1]]
        distances[order[1]] = distances[order[end]] = Inf
        value_range > 0 || continue
        for position in 2:(n - 1)
            gap = values[order[position + 1]] - values[order[position - 1]]
            distances[order[position]] += gap / value_range
        end
    end
    return distances
end

"""
    pareto_ranking(population, n_objectives; tolerance = 0.0)
        -> (objectives, front_number, crowding, fronts)

Rank the evaluated `population` on its `mean_objectives`:
`front_number[i]` is the Pareto front phenotype `i` is in (1 = best),
`crowding[i]` its crowding distance within that front, and `fronts` the
fronts themselves (see `pareto_fronts`).
"""
function pareto_ranking(population::Vector{Phenotype}, n_objectives::Integer; tolerance::Real = 0.0)
    objectives = [mean_objectives(phenotype, n_objectives) for phenotype in population]
    fronts = pareto_fronts(objectives; tolerance)
    front_number = zeros(Int, length(population))
    crowding = zeros(length(population))
    for (number, front) in enumerate(fronts)
        front_number[front] .= number
        crowding[front] .= crowding_distances(objectives, front)
    end
    return objectives, front_number, crowding, fronts
end

"""
    nsga2_order(front_number, crowding) -> Vector{Int}

Indices from best to worst: by front, and within a front by decreasing
crowding distance (the NSGA-II "crowded comparison").
"""
nsga2_order(front_number::AbstractVector, crowding::AbstractVector) =
    sortperm(collect(zip(front_number, -crowding)))

"""
    nsga2_tournament_select(population, front_number, crowding, n_selected; k = 2)
        -> Vector{Phenotype}

Pick `n_selected` parents. Each is the winner of `k` phenotypes drawn at
random, with replacement: the one on the better front, or, on the same
front, the one with the larger crowding distance.
"""
function nsga2_tournament_select(population::Vector{Phenotype}, front_number::AbstractVector,
                                 crowding::AbstractVector, n_selected::Integer; k::Integer = 2)
    better(i, j) = (front_number[i], -crowding[i]) < (front_number[j], -crowding[j])
    selected = Vector{Phenotype}(undef, n_selected)
    for s in 1:n_selected
        winner = rand(eachindex(population))
        for _ in 2:k
            challenger = rand(eachindex(population))
            better(challenger, winner) && (winner = challenger)
        end
        selected[s] = population[winner]
    end
    return selected
end

"""
    pick_from_front(objectives, front; rule = :lowest_sum) -> Int

The index (into `objectives`) of the one fit picked from `front`, by
`rule` (see `NSGA2_PICK_RULES`): `:lowest_sum` takes the lowest summed
objectives; `:knee` rescales each objective to 0-1 across the front and
takes the point closest to the ideal corner where every objective is 0.
"""
function pick_from_front(objectives::AbstractVector, front::AbstractVector{<:Integer};
                         rule::Symbol = :lowest_sum)
    rule === :lowest_sum && return front[argmin([sum(objectives[i]) for i in front])]
    rule === :knee || throw(ArgumentError("unknown pick rule :$rule; use one of $NSGA2_PICK_RULES"))
    n_objectives = length(objectives[first(front)])
    lowest  = [minimum(objectives[i][k] for i in front) for k in 1:n_objectives]
    highest = [maximum(objectives[i][k] for i in front) for k in 1:n_objectives]
    span = [highest[k] > lowest[k] ? highest[k] - lowest[k] : 1.0 for k in 1:n_objectives]
    distance_to_ideal(i) = sqrt(sum(((objectives[i] .- lowest) ./ span) .^ 2))
    return front[argmin([distance_to_ideal(i) for i in front])]
end

"""
    next_generation_nsga2(population, gen, settings; mutation_rate, mutation_strength)
        -> Vector{Phenotype}

The NSGA-II version of `next_generation`, with the same sizes:

1. `n_elites_min + n_elites_mean` survivors, the best by front and then
   crowding distance (`nsga2_order`), flagged `elite` and carried over
   unchanged (so they are re-scored on the next generation's trials);
2. `n_children` children: `n_elite_offspring` bred from the survivors with
   the elite offspring mutation, the rest from `n_selected` parents chosen by
   `nsga2_tournament_select` with the adaptive mutation;
3. random phenotypes to fill up to `pop_size` (`[diversity] n_local_random`
   of them near the survivors).

Duplicates are dropped before ranking and never created, as in
`next_generation`. The objectives are the `[fitness] stats` terms and the
ranking uses `settings.nsga2.dominance_tolerance`.
"""
function next_generation_nsga2(population::Vector{Phenotype}, gen::Integer, settings;
                               mutation_rate::Real, mutation_strength::Real)
    mutation = get(settings, :mutation, DEFAULT_MUTATION_SETTINGS)
    diversity = get(settings, :diversity, DEFAULT_DIVERSITY_SETTINGS)
    tolerance = settings.nsga2.dominance_tolerance

    population = remove_duplicates(population)
    n_objectives = length(fitness_options_term_names())
    _, front_number, crowding, _ = pareto_ranking(population, n_objectives; tolerance)

    n_survivors = min(settings.n_elites_min + settings.n_elites_mean, length(population))
    survivors = population[nsga2_order(front_number, crowding)[1:n_survivors]]
    foreach(phenotype -> phenotype.elite = true, survivors)
    log_info("Kept $n_survivors survivors by Pareto front and crowding distance")

    children = Phenotype[]
    if length(survivors) > 1 && settings.n_elite_offspring > 0
        append!(children, make_children(survivors, gen, settings.n_elite_offspring;
                                        crossover_probability = mutation.crossover_probability,
                                        mutation_rate = mutation.elite_offspring_rate,
                                        mutation_strength = mutation.elite_offspring_strength,
                                        min_genes_mutated = mutation.min_genes_mutated,
                                        existing = survivors))
    end
    parents = nsga2_tournament_select(population, front_number, crowding, settings.n_selected;
                                      k = mutation.tournament_size)
    append!(children, make_children(parents, gen, settings.n_children - length(children);
                                    crossover_probability = mutation.crossover_probability,
                                    mutation_rate = Float64(mutation_rate),
                                    mutation_strength = Float64(mutation_strength),
                                    min_genes_mutated = mutation.min_genes_mutated,
                                    existing = vcat(survivors, children)))

    next_population = vcat(survivors, children)
    n_random = settings.pop_size - length(next_population)
    n_local = min(diversity.n_local_random, n_random)
    append!(next_population, local_random_phenotypes(n_local, survivors, next_population;
                                                     spread = diversity.local_random_spread,
                                                     birth_gen = gen))
    append!(next_population, unique_random_phenotypes(n_random - n_local, next_population; birth_gen = gen))
    log_info("Next population: $n_survivors survivors, $(length(children)) children, $n_random random")
    @assert length(next_population) == settings.pop_size "population needs to be of size $(settings.pop_size)"
    return next_population
end

"""
    save_pareto_front_csv(path, population, objectives, front_number, crowding,
                          picked, stat_names) -> path

Write every phenotype of the generation to `path` (`Gen<g>/pareto_front.csv`),
best first: its index, front number, crowding distance, mean of each
fitness term over its evaluations, their sum, its number of evaluations, and
whether it is the picked fit. `scripts/plot_pareto_front.py` reads this.
"""
function save_pareto_front_csv(path::AbstractString, population::Vector{Phenotype},
                               objectives, front_number, crowding, picked::Integer, stat_names)
    open(path, "w") do io
        println(io, join(["phenotype", "front", "crowding", string.(stat_names)..., "sum",
                          "n_evaluations", "picked"], ","))
        for i in nsga2_order(front_number, crowding)
            row = Any[i, front_number[i], round(crowding[i]; digits = 4),
                      round.(objectives[i]; digits = 5)..., round(sum(objectives[i]); digits = 5),
                      length(population[i].fitness_history), i == picked ? 1 : 0]
            println(io, join(string.(row), ","))
        end
    end
    return path
end

"""
    pareto_report(objectives, fronts, picked, stat_names, rule) -> String

Text for the generation summary: the size of the first front, its members
sorted by summed fitness (mean of each term), and the picked fit.
"""
function pareto_report(objectives, fronts, picked::Integer, stat_names, rule::Symbol)
    first_front = sort(fronts[1]; by = i -> sum(objectives[i]))
    lines = ["Pareto front 1: $(length(first_front)) phenotypes (mean terms over evaluations); " *
             "picked by $rule: Phenotype$picked"]
    header = rpad("  phenotype", 13) * join(rpad.(short_stat.(Symbol.(stat_names)), 9)) * "sum"
    push!(lines, header)
    for i in first_front[1:min(15, end)]
        marker = i == picked ? " *" : ""
        push!(lines, rpad("  $i", 13) * join(rpad.(fmt.(objectives[i]), 9)) *
                     fmt(sum(objectives[i])) * marker)
    end
    length(first_front) > 15 && push!(lines, "  ... $(length(first_front) - 15) more in pareto_front.csv")
    return join(lines, "\n") * "\n"
end

"""
    record_pareto_front(population, gen_dir, settings) -> NamedTuple

Rank the evaluated generation, save `gen_dir/pareto_front.csv` and return
`(report, front_size, picked, picked_sum)`: the text for the generation
summary (`pareto_report`), the size of the first front, the index of the
fit picked by `settings.nsga2.pick`, and its summed mean fitness.
"""
function record_pareto_front(population::Vector{Phenotype}, gen_dir::AbstractString, settings)
    stat_names = fitness_options_term_names()
    objectives, front_number, crowding, fronts =
        pareto_ranking(population, length(stat_names); tolerance = settings.nsga2.dominance_tolerance)
    picked = pick_from_front(objectives, fronts[1]; rule = settings.nsga2.pick)
    save_pareto_front_csv(joinpath(gen_dir, "pareto_front.csv"), population, objectives,
                          front_number, crowding, picked, stat_names)
    report = pareto_report(objectives, fronts, picked, stat_names, settings.nsga2.pick)
    return (; report, front_size = length(fronts[1]), picked, picked_sum = sum(objectives[picked]))
end
