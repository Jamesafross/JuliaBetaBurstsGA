# Making children: blend crossover of two parents' chromosomes followed by
# Gaussian mutation. Chromosomes are parameters scaled to [0, 1].

"""
    make_children(parents, gen, n_children; crossover_probability = 0.9, mutation_rate = 0.1,
                  mutation_strength = 0.1, min_genes_mutated = 0,
                  existing = Phenotype[]) -> Vector{Phenotype}

Breed `n_children` children born in generation `gen`. Each time, two
different parents are picked at random, crossed over (with probability
`crossover_probability`) into two children, and both children are mutated (see `mutate`).

Every child is new: a child with the same genes as a parent, as a
phenotype in `existing` (e.g. the elites already in the next generation),
or as an earlier child is thrown away and another one is bred (see
`is_duplicate`). Gives up with an error after `max_attempts` children in
a row have been thrown away.
"""
function make_children(parents::Vector{Phenotype}, gen::Int, n_children::Int;
                       crossover_probability::Float64 = 0.9,
                       mutation_rate::Float64 = 0.1,
                       mutation_strength::Float64 = 0.1,
                       min_genes_mutated::Int = 0,
                       existing = Phenotype[],
                       max_attempts::Int = 10_000)::Vector{Phenotype}
    @assert length(parents) ≥ 2 "Need at least two parents for crossover"
    children = Phenotype[]
    sizehint!(children, n_children)
    failed_attempts = 0
    while length(children) < n_children
        i = rand(1:length(parents))
        j = rand(1:length(parents))
        i == j && continue
        for child in crossover(parents[i], parents[j], gen; crossover_probability)
            length(children) ≥ n_children && break
            child = mutate(child, gen; mutation_rate, mutation_strength, min_genes_mutated)
            if is_duplicate(child, parents) || is_duplicate(child, existing) ||
               is_duplicate(child, children)
                failed_attempts += 1
                failed_attempts ≥ max_attempts && error(
                    "make_children: $max_attempts children in a row were duplicates; " *
                    "are all the parents the same, with no mutation?")
            else
                push!(children, child)
                failed_attempts = 0
            end
        end
    end
    return children
end

"""
    crossover(parent1, parent2, gen; crossover_probability = 0.9) -> (child1, child2)

Two children born in generation `gen` from the blend crossover of the
parents' chromosomes (see `crossover_intermediate`).
"""
function crossover(parent1::Phenotype, parent2::Phenotype, gen::Int; crossover_probability = 0.9)
    chromosome1, chromosome2 = crossover_intermediate(parent1.chromosome, parent2.chromosome; crossover_probability)
    return from_chromosome_phenotype(chromosome1, gen), from_chromosome_phenotype(chromosome2, gen)
end

"""
    crossover_intermediate(chromosome1, chromosome2; crossover_probability = 0.9) -> (child1, child2)

Blend crossover. With probability `crossover_probability`, each gene of the children is a
random weighted average of the parents' genes: `w * g1 + (1 - w) * g2` and
`(1 - w) * g1 + w * g2`, with a new `w ~ U(0, 1)` per gene. Otherwise the
children are copies of the parents.
"""
function crossover_intermediate(chromosome1::Vector{Float64}, chromosome2::Vector{Float64};
                                crossover_probability::Float64 = 0.9)
    rand() > crossover_probability && return copy(chromosome1), copy(chromosome2)
    @assert length(chromosome1) == length(chromosome2)
    child1 = similar(chromosome1)
    child2 = similar(chromosome2)
    for i in eachindex(chromosome1)
        w = rand()
        child1[i] = w * chromosome1[i] + (1 - w) * chromosome2[i]
        child2[i] = (1 - w) * chromosome1[i] + w * chromosome2[i]
    end
    return child1, child2
end

"""
    mutate(phenotype, gen; mutation_rate = 0.1, mutation_strength = 0.1,
           min_genes_mutated = 0) -> Phenotype

A mutated copy born in generation `gen`: each gene, with probability
`mutation_rate`, gets Gaussian noise with standard deviation
`mutation_strength` added and is clamped back into [0, 1]. If fewer than
`min_genes_mutated` genes were picked that way, more genes are picked at
random until there are that many, so every child really moves.
"""
function mutate(phenotype::Phenotype, gen::Int;
                mutation_rate::Float64 = 0.1,
                mutation_strength::Float64 = 0.1,
                min_genes_mutated::Int = 0)::Phenotype
    chromosome = copy(phenotype.chromosome)
    genes_to_mutate = [i for i in eachindex(chromosome) if rand() < mutation_rate]
    if length(genes_to_mutate) < min_genes_mutated
        others = shuffle(setdiff(eachindex(chromosome), genes_to_mutate))
        n_extra = min(min_genes_mutated - length(genes_to_mutate), length(others))
        append!(genes_to_mutate, others[1:n_extra])
    end
    for i in genes_to_mutate
        chromosome[i] = clamp(chromosome[i] + randn() * mutation_strength, 0.0, 1.0)
    end
    return from_chromosome_phenotype(chromosome, gen)
end
