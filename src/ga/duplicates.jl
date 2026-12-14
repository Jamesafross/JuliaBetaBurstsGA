# Keeping every phenotype in a generation different. Two phenotypes are
# duplicates when their genes (the chromosome, in [0, 1]) all agree to within
# a small tolerance. A duplicate wastes a slot: it is simulated on the same
# trials (common random numbers), so it gets exactly the same fitness as its
# twin, and both can end up as elites.
#
# Duplicates mostly come from breeding: with probability 1 - pc the parents
# are copied without crossover, and at a low mutation rate no gene may change
# (0.95^25 ≈ 28% of the time at rate 0.05), so the child is a clone.

"""Largest difference between two genes for them to count as the same."""
const DUPLICATE_GENE_TOLERANCE = 1e-6

"""
    same_genes(a, b; tol = DUPLICATE_GENE_TOLERANCE) -> Bool

True if phenotypes `a` and `b` have the same genes, to within `tol`.
"""
function same_genes(a::Phenotype, b::Phenotype; tol::Real = DUPLICATE_GENE_TOLERANCE)
    return maximum(abs.(a.chromosome .- b.chromosome)) ≤ tol
end

"""
    is_duplicate(phenotype, others; tol = DUPLICATE_GENE_TOLERANCE) -> Bool

True if `phenotype` has the same genes as any phenotype in `others`.
"""
function is_duplicate(phenotype::Phenotype, others; tol::Real = DUPLICATE_GENE_TOLERANCE)
    return any(other -> same_genes(phenotype, other; tol), others)
end

"""
    duplicate_indices(population; tol = DUPLICATE_GENE_TOLERANCE) -> Vector{Int}

Indices of the phenotypes in `population` that repeat another one. From
each group of duplicates the copy evaluated most often (the longest fitness
history; the first one on a tie) is kept and the others are listed here.
Twins are scored on the same trials, so the shorter history adds nothing.
"""
function duplicate_indices(population::Vector{Phenotype}; tol::Real = DUPLICATE_GENE_TOLERANCE)
    # visit the longest histories first, so they are the copies that are kept
    order = sortperm([length(phenotype.fitness_history) for phenotype in population]; rev = true, alg = MergeSort)
    kept = Phenotype[]
    duplicates = Int[]
    for i in order
        if is_duplicate(population[i], kept; tol)
            push!(duplicates, i)
        else
            push!(kept, population[i])
        end
    end
    return sort(duplicates)
end

"""
    remove_duplicates(population; tol = DUPLICATE_GENE_TOLERANCE) -> Vector{Phenotype}

`population` without its duplicates (see `duplicate_indices`), in its
original order.
"""
function remove_duplicates(population::Vector{Phenotype}; tol::Real = DUPLICATE_GENE_TOLERANCE)
    duplicates = duplicate_indices(population; tol)
    return population[setdiff(eachindex(population), duplicates)]
end

"""
    replace_duplicates_with_random!(population, birth_gen) -> number replaced

Swap every duplicate in `population` (see `duplicate_indices`) for a new
random phenotype born in `birth_gen`, keeping the population size. Used
when restarting from a generation saved before duplicates were prevented.
"""
function replace_duplicates_with_random!(population::Vector{Phenotype}, birth_gen::Integer)
    duplicates = duplicate_indices(population)
    for i in duplicates
        others = population[setdiff(eachindex(population), [i])]
        population[i] = unique_random_phenotypes(1, others; birth_gen)[1]
    end
    return length(duplicates)
end

"""
    unique_random_phenotypes(n, existing; birth_gen = 0) -> Vector{Phenotype}

`n` random phenotypes, none of them a duplicate of each other or of any
phenotype in `existing`.
"""
function unique_random_phenotypes(n::Integer, existing; birth_gen::Integer = 0)
    randoms = Phenotype[]
    while length(randoms) < n
        candidate = random_phenotype(; birth_gen)
        if !is_duplicate(candidate, existing) && !is_duplicate(candidate, randoms)
            push!(randoms, candidate)
        end
    end
    return randoms
end
