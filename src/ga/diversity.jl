# Keeping the population spread out. Distances between phenotypes are
# measured on their genes (the chromosome, in [0, 1]) as the root mean square
# difference per gene, so 0.1 means "about 10% of each parameter's range".
# Two uniformly random phenotypes are about 0.41 apart.
#
# Three tools live here:
#   - gene_spread: how spread out a group of phenotypes is (logged each generation),
#   - pick_spread_out: choose the best phenotypes but skip near copies of ones
#     already chosen (used for the elites when [diversity] elite_min_distance > 0),
#   - local_random_phenotypes: random phenotypes scattered around the elites
#     (random immigrants that are near good regions, so they can compete).

"""
    gene_distance(a, b) -> Float64

Root mean square difference between the genes of phenotypes `a` and `b`.
"""
function gene_distance(a::Phenotype, b::Phenotype)
    return sqrt(mean((a.chromosome .- b.chromosome) .^ 2))
end

"""
    gene_spread(phenotypes) -> Float64

Mean `gene_distance` over all pairs of `phenotypes` (NaN for fewer than
two). Near 0 when they have converged onto one point, about 0.41 for
uniformly random phenotypes.
"""
function gene_spread(phenotypes::AbstractVector{Phenotype})
    n = length(phenotypes)
    n < 2 && return NaN
    total = 0.0
    for i in 1:n, j in (i + 1):n
        total += gene_distance(phenotypes[i], phenotypes[j])
    end
    return total / (n * (n - 1) / 2)
end

"""
    pick_spread_out(candidates, n; min_distance = 0.0, already_chosen = Phenotype[],
                    fitness = mean_fitness, max_fitness_ratio = 0.0) -> Vector{Phenotype}

Choose `n` of `candidates` (sorted best first), preferring ones that are
spread out:

1. go through the candidates in order and keep each one that is at least
   `min_distance` away from every phenotype kept so far and from every
   phenotype in `already_chosen`. With `max_fitness_ratio > 0`, only
   candidates whose `fitness` is at most `max_fitness_ratio` × the best
   candidate's take part, so a collapsed population does not hand its elite
   slots to far-away but poor phenotypes;
2. if that leaves slots free, fill them with the best candidates not yet
   chosen (near copies included).

Returns `n` phenotypes (fewer only if there are fewer candidates). With
`min_distance = 0` it is simply the first `n` candidates.
"""
function pick_spread_out(candidates::AbstractVector{Phenotype}, n::Integer;
                         min_distance::Real = 0.0,
                         already_chosen::AbstractVector{Phenotype} = Phenotype[],
                         fitness = mean_fitness,
                         max_fitness_ratio::Real = 0.0)
    chosen = Phenotype[]
    isempty(candidates) && return chosen
    fitness_limit = max_fitness_ratio > 0 ? max_fitness_ratio * fitness(candidates[1]) : Inf

    # 1. spread-out candidates that are good enough
    for candidate in candidates
        length(chosen) ≥ n && break
        fitness(candidate) > fitness_limit && break
        too_close = any(other -> gene_distance(candidate, other) < min_distance,
                        vcat(already_chosen, chosen))
        too_close || push!(chosen, candidate)
    end

    # 2. free slots go to the best of the rest
    for candidate in candidates
        length(chosen) ≥ n && break
        any(other -> other === candidate, chosen) || push!(chosen, candidate)
    end
    return chosen
end

"""
    local_random_phenotypes(n, centres, existing; spread = 0.1, birth_gen = 0)
        -> Vector{Phenotype}

`n` new phenotypes, each made by picking one of `centres` (e.g. the elites)
at random and adding Gaussian noise with standard deviation `spread` to
every gene (clamped to [0, 1]). Unlike a normal child, every gene moves, so
these land anywhere in a wide neighbourhood of a good phenotype. None
repeats a phenotype in `existing` or another new one.
"""
function local_random_phenotypes(n::Integer, centres::AbstractVector{Phenotype}, existing;
                                 spread::Real = 0.1, birth_gen::Integer = 0)
    @assert !isempty(centres) "local_random_phenotypes needs at least one centre"
    new_phenotypes = Phenotype[]
    while length(new_phenotypes) < n
        centre = rand(centres)
        chromosome = clamp.(centre.chromosome .+ spread .* randn(length(centre.chromosome)), 0.0, 1.0)
        candidate = from_chromosome_phenotype(chromosome, birth_gen)
        if !is_duplicate(candidate, existing) && !is_duplicate(candidate, new_phenotypes)
            push!(new_phenotypes, candidate)
        end
    end
    return new_phenotypes
end
