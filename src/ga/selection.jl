# Choosing who survives and who breeds. Fitness is a distance to the MEG
# data, so lower is better. Phenotypes are compared by their mean fitness
# over all their evaluations (or over their most recent ones), not by their
# single best score, which would favour lucky noise.

"""Mean fitness over all of a phenotype's evaluations."""
mean_fitness(phenotype::Phenotype) = mean(phenotype.fitness_history)

"""Mean of a phenotype's last `last_k` fitness values (or all, if fewer)."""
function recent_mean_fitness(phenotype::Phenotype, last_k::Int)
    history = phenotype.fitness_history
    k = min(last_k, length(history))
    return mean(@view history[(end - k + 1):end])
end

"""
    tournament_select(population, n_selected; k = 3) -> Vector{Phenotype}

Pick `n_selected` parents. Each is the fittest (lowest mean fitness) of `k`
phenotypes drawn at random, with replacement, from the population.
"""
function tournament_select(population::Vector{Phenotype}, n_selected::Int; k::Int = 3)
    @assert n_selected > 0 "n_selected must be positive"
    @assert !isempty(population) "population must be non-empty"
    @assert k ≥ 1 "tournament size k must be at least 1"
    selected = Vector{Phenotype}(undef, n_selected)
    for i in 1:n_selected
        winner = rand(population)
        for _ in 2:k
            challenger = rand(population)
            if mean_fitness(challenger) < mean_fitness(winner)
                winner = challenger
            end
        end
        selected[i] = winner
    end
    return selected
end

"""
    select_elites_best(population, n_elites; min_distance = 0.0,
                       already_chosen = Phenotype[]) -> Vector{Phenotype}

The `n_elites` phenotypes with the lowest mean fitness. With
`min_distance > 0`, a phenotype closer than that (`gene_distance`) to a
better elite or to one in `already_chosen` is skipped, so the elites are
spread out instead of being near copies of the best. With
`max_fitness_ratio > 0`, only phenotypes within that ratio of the best
fitness may take a spaced slot; slots left over go to the next best
(see `pick_spread_out`).
"""
function select_elites_best(population::Vector{Phenotype}, n_elites::Int;
                            min_distance::Real = 0.0,
                            max_fitness_ratio::Real = 0.0,
                            already_chosen::Vector{Phenotype} = Phenotype[])::Vector{Phenotype}
    @assert 0 < n_elites ≤ length(population)
    @assert all(!isempty(phenotype.fitness_history) for phenotype in population) "Empty fitness_history found"
    best_first = sort(population; by = mean_fitness)
    return pick_spread_out(best_first, n_elites; min_distance, already_chosen, max_fitness_ratio)
end

"""
    select_elites_mean(population, n_elites; min_history_len = 6, last_k = 6,
                       min_distance = 0.0, max_fitness_ratio = 0.0) -> (elites, remainder)

Long-run elites: among phenotypes evaluated at least `min_history_len`
times, the `n_elites` with the lowest mean of their last `last_k` fitness
values (skipping any closer than `min_distance` to a better one, see
`select_elites_best`). Returns them and the rest of the population (in its
original order).
"""
function select_elites_mean(population::Vector{Phenotype}, n_elites::Int;
                            min_history_len::Int = 6,
                            last_k::Int = 6,
                            min_distance::Real = 0.0,
                            max_fitness_ratio::Real = 0.0)::Tuple{Vector{Phenotype}, Vector{Phenotype}}
    @assert n_elites ≥ 0
    n_elites == 0 && return Phenotype[], population
    candidates = [phenotype for phenotype in population if length(phenotype.fitness_history) ≥ min_history_len]
    isempty(candidates) && return Phenotype[], population

    sort!(candidates; by = phenotype -> recent_mean_fitness(phenotype, last_k))
    elites = pick_spread_out(candidates, n_elites; min_distance, max_fitness_ratio,
                             fitness = phenotype -> recent_mean_fitness(phenotype, last_k))
    remainder = [phenotype for phenotype in population if !any(elite -> elite === phenotype, elites)]
    return elites, remainder
end

"""
    select_top_best(population) -> (phenotype, index)

The phenotype with the lowest mean fitness, and its index.
"""
function select_top_best(population::Vector{Phenotype})::Tuple{Phenotype, Int}
    @assert !isempty(population) "Population is empty"
    @assert all(!isempty(phenotype.fitness_history) for phenotype in population) "Empty fitness_history found"
    best_index = argmin(mean_fitness.(population))
    return population[best_index], best_index
end

"""
    select_top_mean(population; min_history_len = 6, last_k = 6) -> (phenotype, index)

The phenotype with the lowest mean of its last `last_k` fitness values,
among those evaluated at least `min_history_len` times. Returns
`(nothing, nothing)` if no phenotype has been evaluated that often.
"""
function select_top_mean(population::Vector{Phenotype};
                         min_history_len::Int = 6,
                         last_k::Int = 6)::Tuple{Union{Nothing,Phenotype}, Union{Nothing,Int}}
    best_phenotype = nothing
    best_index = nothing
    best_mean = Inf
    for (i, phenotype) in enumerate(population)
        length(phenotype.fitness_history) ≥ min_history_len || continue
        recent_mean = recent_mean_fitness(phenotype, last_k)
        if recent_mean < best_mean
            best_mean = recent_mean
            best_phenotype = phenotype
            best_index = i
        end
    end
    return best_phenotype, best_index
end
