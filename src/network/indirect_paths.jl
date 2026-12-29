# How strongly two regions are linked by paths through other regions, not only
# by their direct connection: measures of network communication computed from
# the structural weights alone, without a simulation. Used by
# scripts/network/indirect_paths.jl.
#
# All take a symmetric weight matrix with a zero diagonal and return a matrix
# that is larger for a closer link, with a zero diagonal.

"""
    normalised_weights(weights) -> Matrix

`weights[i, j] / √(strength[i] strength[j])`, with `strength` each region's total
weight, so that hubs do not dominate the longer paths. An unconnected region stays at 0.
"""
function normalised_weights(weights::AbstractMatrix)
    scale = [s > 0 ? 1 / sqrt(s) : 0.0 for s in vec(sum(weights; dims = 2))]
    return Diagonal(scale) * weights * Diagonal(scale)
end

"""`matrix` with zeros on its diagonal."""
zero_diagonal(matrix::AbstractMatrix) = matrix .* .!I(size(matrix, 1))

"""
    two_step_paths(weights) -> Matrix

Only the paths through exactly one other region: the square of the
normalised weights. The direct connection does not count.
"""
two_step_paths(weights::AbstractMatrix) = zero_diagonal(normalised_weights(weights)^2)

"""
    communicability(weights) -> Matrix

Paths of every length, a path of k steps weighted by 1/k!: the matrix
exponential of the normalised weights (Crofts & Higham 2009, J R Soc Interface 6).
"""
communicability(weights::AbstractMatrix) = zero_diagonal(exp(Symmetric(normalised_weights(weights))))

"""
    shortest_paths(weights) -> (; lengths, next_region)

The shortest path between every two regions when a connection's length is
1 / weight (Floyd-Warshall). `next_region[i, j]` is the first region
after `i` on the path to `j` (0 if there is no path).
"""
function shortest_paths(weights::AbstractMatrix)
    n = size(weights, 1)
    lengths = [i == j ? 0.0 : weights[i, j] > 0 ? 1 / weights[i, j] : Inf for i in 1:n, j in 1:n]
    next_region = [weights[i, j] > 0 ? j : 0 for i in 1:n, j in 1:n]
    for via in 1:n, j in 1:n, i in 1:n
        through = lengths[i, via] + lengths[via, j]
        if through < lengths[i, j]
            lengths[i, j] = through
            next_region[i, j] = next_region[i, via]
        end
    end
    return (; lengths, next_region)
end

"""
    path_efficiency(weights) -> Matrix

1 / length of the shortest path (see `shortest_paths`). Equal to the weight
itself wherever the direct connection is the shortest path.
"""
path_efficiency(weights::AbstractMatrix) = zero_diagonal(1 ./ shortest_paths(weights).lengths)

"""
    shortest_path_probability(weights) -> Matrix

The chance that a random walker, choosing each connection in proportion to its
weight, takes exactly the shortest path from `i` to `j`. Minus its log2 is
the search information of Goñi et al. (2014, PNAS 111); the probability is
used because `without_region_strengths` needs values that are 0 for no link.
Not symmetric.
"""
function shortest_path_probability(weights::AbstractMatrix)
    n = size(weights, 1)
    next_region = shortest_paths(weights).next_region
    strengths = vec(sum(weights; dims = 2))
    probability = zeros(n, n)
    for j in 1:n, i in 1:n
        (i == j || next_region[i, j] == 0) && continue
        chance, here = 1.0, i
        while here != j
            following = next_region[here, j]
            chance *= weights[here, following] / strengths[here]
            here = following
        end
        probability[i, j] = chance
    end
    return probability
end

"""
    partial_correlation(x, y, controls) -> Float64

Correlation of `x` and `y` after taking the best linear fit of `controls`
(a vector of vectors) out of both.
"""
function partial_correlation(x::AbstractVector, y::AbstractVector, controls)
    predictors = hcat(ones(length(x)), controls...)
    remainder(v) = v .- predictors * (predictors \ v)
    return cor(remainder(x), remainder(y))
end

"""
    similarity_gain_interval(measure, baseline, target; n_resamples = 2000, rng) -> (low, high)

95% interval of how much better `measure` correlates with `target` than
`baseline` does, by drawing the regions again with replacement. Regions
are drawn, not pairs, because the pairs of one region are not independent.
"""
function similarity_gain_interval(measure::AbstractMatrix, baseline::AbstractMatrix, target::AbstractMatrix;
                                  n_resamples::Integer = 2000, rng::AbstractRNG = MersenneTwister(1))
    n = size(target, 1)
    x, b, y = (upper_triangle((matrix .+ matrix') ./ 2) for matrix in (measure, baseline, target))
    gains = map(1:n_resamples) do _
        times_drawn = counts(rand(rng, 1:n, n), 1:n)
        pair_weights = Weights(upper_triangle(Float64.(times_drawn .* times_drawn')))
        weighted_r(u) = cov(hcat(u, y), pair_weights) |> c -> c[1, 2] / sqrt(c[1, 1] * c[2, 2])
        weighted_r(x) - weighted_r(b)
    end
    return quantile(gains, 0.025), quantile(gains, 0.975)
end
