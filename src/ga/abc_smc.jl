# ABC-SMC: approximate Bayesian computation with sequential Monte Carlo
# (Toni et al. 2009, with the weights and kernel of Beaumont et al. 2009).
#
# Instead of searching for the one best parameter set, ABC-SMC keeps a
# population of parameter sets ("particles") that all fit the MEG well
# enough: their distance (the GA fitness) is at most a tolerance epsilon.
# Each generation lowers epsilon a little and refills the population by
# perturbing particles of the previous one. What is left at the end is a
# cloud of acceptable parameter sets, with weights: an approximate posterior.
# Its spread shows which parameters the burst statistics pin down and which
# they do not, and the fitness terms of its particles show which statistics
# can be fitted together.
#
# The particles live in "prior coordinates": one number in [0, 1] per
# parameter, in which the prior is uniform (see `prior_to_chromosome`). With
# the prior uniform there, the perturbation steps and the weights stay
# simple and well behaved. Each proposal is turned into a chromosome (genes,
# see genotype_coding.jl) to be scored. Nothing here knows about the model:
# the distance comes from a function given to `abc_generation`. run_abc.jl
# plugs in the simulation, HMM and fitness.

"""
One ABC-SMC population: `n` particles that were all accepted at tolerance
`epsilon`.

- `particles`: one particle per column (parameters × n), in prior
  coordinates (`prior_to_chromosome` turns one into a chromosome);
- `weights`: importance weights, summing to 1;
- `distances`: each particle's distance (fitness) when it was accepted;
- `terms`: each particle's separate fitness terms;
- `epsilon`: the tolerance they were accepted at (`Inf` for the first
  generation, drawn from the prior).
"""
struct ABCPopulation
    particles::Matrix{Float64}
    weights::Vector{Float64}
    distances::Vector{Float64}
    terms::Vector{Vector{Float64}}
    epsilon::Float64
end

"""Number of particles in a population."""
Base.length(population::ABCPopulation) = size(population.particles, 2)

"""Ways of setting the prior: uniform in the parameter values, or uniform in the genes."""
const ABC_PRIORS = ("parameters", "genes")

"""
    prior_to_chromosome(point, prior) -> Vector{Float64}

The chromosome (genes) of a particle given in prior coordinates: one number
`u` in [0, 1] per parameter, in which the prior is uniform.

- `prior = "parameters"`: each parameter is uniform between its bounds on a
  linear scale (as the GA's random phenotypes), so `u` is the linear
  position between the bounds, `value = low + u * (high - low)`. For the
  log10-coded parameters this differs from the gene.
- `prior = "genes"`: each gene is uniform, so `u` is the gene itself (the
  log10-coded parameters are then log-uniform).
"""
function prior_to_chromosome(point::AbstractVector{<:Real}, prior::AbstractString)
    prior == "genes" && return collect(Float64, point)
    prior == "parameters" || throw(ArgumentError("unknown ABC prior \"$prior\"; use one of $ABC_PRIORS"))
    return [encode_param(name, low + u * (high - low))
            for (u, name) in zip(point, fitted_params()) for (low, high) in (PARAM_BOUNDS[name],)]
end

"""
    chromosome_to_prior(chromosome, prior) -> Vector{Float64}

The prior coordinates of a chromosome: the inverse of `prior_to_chromosome`.
"""
function chromosome_to_prior(chromosome::AbstractVector{<:Real}, prior::AbstractString)
    prior == "genes" && return collect(Float64, chromosome)
    prior == "parameters" || throw(ArgumentError("unknown ABC prior \"$prior\"; use one of $ABC_PRIORS"))
    return [(decode_param(name, gene) - low) / (high - low)
            for (gene, name) in zip(chromosome, fitted_params()) for (low, high) in (PARAM_BOUNDS[name],)]
end

"""
    weighted_covariance(particles, weights) -> Matrix

The weighted covariance of the columns of `particles`.
"""
function weighted_covariance(particles::AbstractMatrix, weights::AbstractVector)
    centre = particles * weights
    deviations = particles .- centre
    return (deviations .* weights') * deviations'
end

"""
The kernel that perturbs particles to make proposals: an independent
Gaussian step on each prior coordinate, with standard deviation
`scales[k]` for coordinate `k`, truncated to [0, 1]. Working one coordinate
at a time keeps the truncation exact and cheap: in 25 dimensions a
correlated Gaussian step would almost never land inside the whole box while
some parameters are still spread over their full range.
"""
struct PerturbationKernel
    scales::Vector{Float64}
end

"""
    perturbation_kernel(population; min_scale = 1e-4) -> PerturbationKernel

The kernel for the next generation: on each coordinate, a Gaussian step
with twice the particles' weighted variance of that coordinate (the
component-wise kernel of Beaumont et al. 2009). `min_scale` keeps a
coordinate that has collapsed to one value movable.
"""
function perturbation_kernel(population::ABCPopulation; min_scale::Real = 1e-4)
    variances = diag(weighted_covariance(population.particles, population.weights))
    return PerturbationKernel(max.(sqrt.(2 .* variances), min_scale))
end

"""True if every coordinate is in [0, 1] (the prior is zero outside this box)."""
inside_unit_box(point) = all(u -> 0 <= u <= 1, point)

"""
    perturb(rng, centre, kernel) -> Vector{Float64}

`centre` plus a step from the kernel. Each coordinate's step is drawn
again until it lands in [0, 1], which is drawing from the Gaussian
truncated to [0, 1].
"""
function perturb(rng::AbstractRNG, centre::AbstractVector, kernel::PerturbationKernel)
    proposal = similar(centre, Float64)
    for k in eachindex(centre)
        u = -1.0
        while !(0 <= u <= 1)
            u = centre[k] + kernel.scales[k] * randn(rng)
        end
        proposal[k] = u
    end
    return proposal
end

"""
    propose(rng, population, kernel) -> Vector{Float64}

One proposal for the next generation: a particle of `population` picked
with probability equal to its weight, then perturbed with `kernel`.
"""
function propose(rng::AbstractRNG, population::ABCPopulation, kernel::PerturbationKernel)
    parent = sample(rng, 1:length(population), Weights(population.weights))
    return perturb(rng, population.particles[:, parent], kernel)
end

"""
    normal_cdf(x) -> Float64

The standard normal cumulative distribution function, `Φ(x) = erfc(-x/√2) / 2`,
with erfc from the Chebyshev fit in Numerical Recipes (3rd ed., section 6.2;
relative error below 1.2e-7 everywhere), so no special-functions package is
needed.
"""
function normal_cdf(x::Real)
    z = abs(x) / sqrt(2)
    t = 1 / (1 + z / 2)
    polynomial = -z^2 - 1.26551223 + t * (1.00002368 + t * (0.37409196 + t * (0.09678418 +
                 t * (-0.18628806 + t * (0.27886807 + t * (-1.13520398 + t * (1.48851587 +
                 t * (-0.82215223 + t * 0.17087277))))))))
    erfc_z = t * exp(polynomial)                  # erfc(|x| / √2)
    return x >= 0 ? 1 - erfc_z / 2 : erfc_z / 2
end

"""
    log_kernel_density(x, centre, kernel) -> Float64

The log density at `x` of the kernel centred on `centre`, truncated to the
box, leaving out the constant that is the same for every pair. For each
coordinate the truncation divides the Gaussian by the probability mass it has
inside [0, 1]: a particle near the edge of the box loses part of its steps,
so each step that does land inside is more likely than the plain Gaussian
says.
"""
function log_kernel_density(x::AbstractVector, centre::AbstractVector, kernel::PerturbationKernel)
    log_density = 0.0
    for k in eachindex(x)
        scale = kernel.scales[k]
        mass_inside = normal_cdf((1 - centre[k]) / scale) - normal_cdf(-centre[k] / scale)
        log_density += -0.5 * ((x[k] - centre[k]) / scale)^2 - log(scale) - log(mass_inside)
    end
    return log_density
end

"""
    log_sum_exp(values) -> Float64

`log(sum(exp.(values)))`, computed without overflow or underflow.
"""
function log_sum_exp(values::AbstractVector{<:Real})
    largest = maximum(values)
    isfinite(largest) || return largest
    return largest + log(sum(exp.(values .- largest)))
end

"""
    importance_weights(particles, previous, kernel) -> Vector{Float64}

The weights of newly accepted `particles` (one per column), summing to 1:

    w_i ∝ prior(θ_i) / Σ_j w_j K(θ_i | θ_j)

where `w_j` are the weights of the `previous` population and `K(· | θ_j)` is
the kernel centred on its particle `j` (`log_kernel_density`). This undoes
the fact that the proposals came from the previous population rather than
the prior. In prior coordinates the prior is the same everywhere in the box
(and every proposal is inside it), so it drops out. Computed in logs,
because in 25 dimensions the densities are far below the smallest Float64.
"""
function importance_weights(particles::AbstractMatrix, previous::ABCPopulation, kernel::PerturbationKernel)
    log_previous_weights = log.(previous.weights)
    log_weights = map(eachcol(particles)) do particle
        -log_sum_exp([log_previous_weights[j] + log_kernel_density(particle, centre, kernel)
                      for (j, centre) in enumerate(eachcol(previous.particles))])
    end
    return exp.(log_weights .- log_sum_exp(log_weights))
end

"""
    effective_sample_size(weights) -> Float64

How many equally weighted particles the population is worth: `1 / Σ w²`
for weights summing to 1. Equal to the number of particles when all weights
are equal; a value far below it means a few particles carry most weight.
"""
effective_sample_size(weights::AbstractVector{<:Real}) = 1 / sum(abs2, weights)

"""
    next_epsilon(population, quantile_level; min_epsilon = 0.0) -> Float64

The tolerance for the next generation: the `quantile_level` quantile of the
distances in `population` (0.5: the next generation must beat the median
particle of this one), but never below `min_epsilon`.
"""
next_epsilon(population::ABCPopulation, quantile_level::Real; min_epsilon::Real = 0.0) =
    max(quantile(population.distances, quantile_level), min_epsilon)

"""
    is_accepted(distance, epsilon) -> Bool

Whether a proposal with this `distance` joins the population: at most
`epsilon`, and a real score (not `PENALTY_FITNESS`: failed or stopped early).
"""
is_accepted(distance::Real, epsilon::Real) = distance < PENALTY_FITNESS && distance <= epsilon

"""
    abc_generation(score_batch, previous, epsilon; n_particles, batch_size, seed, gen, prior,
                   max_proposals = typemax(Int)) -> (population, n_proposed)

One ABC-SMC generation. Proposals are made `batch_size` at a time, in prior
coordinates: uniform in [0, 1] (the prior) when `previous === nothing` (the
first generation), otherwise by `propose` from `previous`. Each batch is
turned into chromosomes (`prior_to_chromosome`) and scored with

    score_batch(chromosomes, batch_number, epsilon) -> Vector of (distance, terms)

and its proposals with `is_accepted(distance, epsilon)` are kept, until
`n_particles` are accepted (the first `n_particles` in proposal order; the
rest of the last batch is not used). Batch `b` is always drawn from a
generator seeded with `(seed, gen, b)`, so a stopped generation that is run
again proposes the same chromosomes (`score_batch` can reuse saved scores).

Returns the new population (weighted by `importance_weights`) and the
number of proposals scored. If `max_proposals` proposals give fewer than
`n_particles` accepted ones, the generation is given up and the population
returned is `nothing`: epsilon is then too low to reach at a sensible cost.
"""
function abc_generation(score_batch::Function, previous::Union{ABCPopulation,Nothing}, epsilon::Real;
                        n_particles::Integer, batch_size::Integer, seed::Integer, gen::Integer,
                        prior::AbstractString, max_proposals::Integer = typemax(Int))
    kernel = previous === nothing ? nothing : perturbation_kernel(previous)
    accepted = Vector{Float64}[]
    distances = Float64[]
    terms = Vector{Float64}[]
    n_proposed = 0
    batch = 0
    while length(accepted) < n_particles
        n_proposed >= max_proposals && return (nothing, n_proposed)
        batch += 1
        rng = Xoshiro(hash((seed, gen, batch, "abc proposals")))
        points = [previous === nothing ? rand(rng, length(fitted_params())) : propose(rng, previous, kernel)
                  for _ in 1:batch_size]
        scores = score_batch([prior_to_chromosome(point, prior) for point in points], batch, epsilon)
        n_proposed += batch_size
        for (point, (distance, particle_terms)) in zip(points, scores)
            length(accepted) < n_particles || break
            is_accepted(distance, epsilon) || continue
            push!(accepted, point)
            push!(distances, distance)
            push!(terms, collect(Float64, particle_terms))
        end
    end
    particles = reduce(hcat, accepted)
    weights = previous === nothing ? fill(1.0 / n_particles, n_particles) :
              importance_weights(particles, previous, kernel)
    return ABCPopulation(particles, weights, distances, terms, epsilon), n_proposed
end
