# CMA-ES (covariance matrix adaptation evolution strategy), a second way of
# fitting the model next to the GA. Each generation it draws `λ` candidate
# chromosomes from a multivariate normal distribution N(mean, σ² C), ranks
# them by fitness, and moves the mean, the step size σ and the covariance C
# towards the better half. This file holds the algorithm only (it knows
# nothing about the model); src/search/run_cmaes.jl runs it on the burst fitness.
#
# The update follows Hansen, "The CMA Evolution Strategy: A Tutorial" (2016),
# with the default settings from that tutorial.
#
# Bounds: CMA-ES works on unbounded vectors, and every candidate is mapped
# into the gene box [0, 1]^n by reflecting at the edges (`reflect_into_unit`)
# before it is evaluated. Inside the box nothing changes, so the strategy
# sees the fitness landscape unchanged there, mirrored outside.

"""
    reflect_into_unit(x) -> Float64

Map any number into [0, 1] by reflecting it at 0 and 1 (like a light ray
between two mirrors): 0.3 -> 0.3, 1.2 -> 0.8, -0.1 -> 0.1, 2.3 -> 0.3.
"""
function reflect_into_unit(x::Real)
    folded = mod(x, 2.0)          # in [0, 2)
    return folded <= 1 ? folded : 2.0 - folded
end

"""
Fixed settings of CMA-ES for `n` genes and `λ` candidates per generation
(Hansen's defaults): the number of parents `μ`, their recombination
`weights` and their effective number `μ_eff`, and the learning rates of
the step size (`c_σ`, `d_σ`) and of the covariance (`c_c`, `c_1`, `c_μ`).
`chi_n` is the expected length of an n-dimensional standard normal vector.
"""
struct CMAESParameters
    n::Int
    λ::Int
    μ::Int
    weights::Vector{Float64}
    μ_eff::Float64
    c_σ::Float64
    d_σ::Float64
    c_c::Float64
    c_1::Float64
    c_μ::Float64
    chi_n::Float64
end

"""Hansen's default population size for `n` genes: 4 + ⌊3 ln n⌋ (13 for 25 genes)."""
default_cmaes_population(n::Integer) = 4 + floor(Int, 3 * log(n))

"""
    cmaes_parameters(n, λ = default_cmaes_population(n)) -> CMAESParameters

The default CMA-ES settings for `n` genes and `λ` candidates per generation.
The best `μ = λ ÷ 2` candidates are recombined, with weights falling off
logarithmically with rank.
"""
function cmaes_parameters(n::Integer, λ::Integer = default_cmaes_population(n))
    λ >= 2 || throw(ArgumentError("CMA-ES needs at least 2 candidates per generation, got $λ"))
    μ = λ ÷ 2
    raw_weights = [log((λ + 1) / 2) - log(i) for i in 1:μ]
    weights = raw_weights ./ sum(raw_weights)
    μ_eff = 1 / sum(abs2, weights)

    c_σ = (μ_eff + 2) / (n + μ_eff + 5)
    d_σ = 1 + 2 * max(0.0, sqrt((μ_eff - 1) / (n + 1)) - 1) + c_σ
    c_c = (4 + μ_eff / n) / (n + 4 + 2 * μ_eff / n)
    c_1 = 2 / ((n + 1.3)^2 + μ_eff)
    c_μ = min(1 - c_1, 2 * (μ_eff - 2 + 1 / μ_eff) / ((n + 2)^2 + μ_eff))
    chi_n = sqrt(n) * (1 - 1 / (4n) + 1 / (21n^2))
    return CMAESParameters(n, λ, μ, weights, μ_eff, c_σ, d_σ, c_c, c_1, c_μ, chi_n)
end

"""
The changing state of CMA-ES: the distribution `mean`, step size `sigma`
and covariance matrix `covariance`, the two evolution paths (`path_sigma`
for the step size, `path_c` for the covariance), and the number of
`updates` made so far.
"""
mutable struct CMAESState
    mean::Vector{Float64}
    sigma::Float64
    covariance::Matrix{Float64}
    path_sigma::Vector{Float64}
    path_c::Vector{Float64}
    updates::Int
end

"""
    initial_cmaes_state(mean, sigma) -> CMAESState

A fresh state: the search starts at `mean` with step size `sigma` in every
direction (identity covariance, zero evolution paths).
"""
function initial_cmaes_state(mean::AbstractVector{<:Real}, sigma::Real)
    sigma > 0 || throw(ArgumentError("CMA-ES initial sigma must be > 0, got $sigma"))
    n = length(mean)
    return CMAESState(Float64.(mean), Float64(sigma), Matrix{Float64}(I, n, n),
                      zeros(n), zeros(n), 0)
end

"""
    covariance_factors(state) -> (B, D)

Eigen-decomposition of the covariance, `C = B * Diagonal(D.^2) * B'`:
the columns of `B` are the principal axes and `D` their standard deviations.
"""
function covariance_factors(state::CMAESState)
    eigen_result = eigen(Symmetric(state.covariance))
    return eigen_result.vectors, sqrt.(max.(eigen_result.values, 0.0))
end

"""
    sample_candidates(state, λ, rng) -> Matrix (n × λ)

Draw `λ` candidates (one per column) from N(mean, σ² C). They are not yet
mapped into the gene box (see `reflect_into_unit`).
"""
function sample_candidates(state::CMAESState, λ::Integer, rng::AbstractRNG)
    B, D = covariance_factors(state)
    standard_normal = randn(rng, length(state.mean), λ)
    return state.mean .+ state.sigma .* (B * (D .* standard_normal))
end

"""
    parent_weights(params, n_scored) -> (weights, μ_eff)

Recombination weights for a generation in which only `n_scored` candidates
were fully scored. Normally the best `μ` are parents with `params.weights`.
When fewer than `μ` were fully scored, only those become parents (their
weights renormalised): early-stopped and failed candidates are never
averaged into the mean, because their order says little and they lie in
bad regions.
"""
function parent_weights(params::CMAESParameters, n_scored::Integer)
    n_parents = clamp(n_scored, 1, params.μ)
    n_parents == params.μ && return params.weights, params.μ_eff
    weights = params.weights[1:n_parents] ./ sum(params.weights[1:n_parents])
    return weights, 1 / sum(abs2, weights)
end

"""
    update_cmaes!(state, candidates, ranking, params; n_scored = λ, max_sigma = Inf) -> state

One CMA-ES update from the candidates of a generation. `candidates` are the
sampled columns (before reflection into the box) and `ranking` lists their
column indices from best to worst. The best `μ` (or the `n_scored` fully
scored candidates, if fewer; see `parent_weights`) move the mean; the
evolution paths and their steps adapt the covariance; the length of the step
size path adapts `sigma`, which is kept at or below `max_sigma`.
"""
function update_cmaes!(state::CMAESState, candidates::AbstractMatrix, ranking::AbstractVector{<:Integer},
                       params::CMAESParameters; n_scored::Integer = params.λ, max_sigma::Real = Inf)
    n = params.n
    size(candidates) == (n, params.λ) || throw(ArgumentError(
        "expected $(n) × $(params.λ) candidates, got $(size(candidates))"))
    weights, μ_eff = parent_weights(params, n_scored)
    old_mean, sigma = copy(state.mean), state.sigma
    # steps of the parents, in units of sigma
    best_steps = (candidates[:, ranking[1:length(weights)]] .- old_mean) ./ sigma
    mean_step = best_steps * weights

    # the new mean: weighted average of the parents
    state.mean = old_mean .+ sigma .* mean_step

    # step size path, in coordinates where the distribution is round
    B, D = covariance_factors(state)
    inverse_sqrt_covariance = B * Diagonal(1 ./ max.(D, 1e-300)) * B'
    state.path_sigma = (1 - params.c_σ) .* state.path_sigma .+
                       sqrt(params.c_σ * (2 - params.c_σ) * μ_eff) .* (inverse_sqrt_covariance * mean_step)

    # covariance path; held back (h_σ = 0) while the step size path is long,
    # so the covariance does not grow too fast just after a big move
    state.updates += 1
    path_sigma_norm = norm(state.path_sigma)
    expected_norm = sqrt(1 - (1 - params.c_σ)^(2 * state.updates)) * params.chi_n
    h_σ = path_sigma_norm / expected_norm < 1.4 + 2 / (n + 1) ? 1.0 : 0.0
    state.path_c = (1 - params.c_c) .* state.path_c .+
                   h_σ * sqrt(params.c_c * (2 - params.c_c) * μ_eff) .* mean_step

    # covariance: rank-one update (the path) plus rank-μ update (the best steps)
    rank_one = state.path_c * state.path_c'
    rank_μ = best_steps * Diagonal(weights) * best_steps'
    keep = 1 - params.c_1 - params.c_μ + (1 - h_σ) * params.c_1 * params.c_c * (2 - params.c_c)
    new_covariance = keep .* state.covariance .+ params.c_1 .* rank_one .+ params.c_μ .* rank_μ
    state.covariance = (new_covariance .+ new_covariance') ./ 2

    # step size: longer than expected path -> bigger steps, shorter -> smaller
    state.sigma *= exp((params.c_σ / params.d_σ) * (path_sigma_norm / params.chi_n - 1))
    state.sigma = min(state.sigma, max_sigma)
    return state
end

"""
    cmaes_ranking(fitnesses, partials, stopped) -> Vector{Int}

Candidate indices from best to worst. CMA-ES needs a full ranking, so
candidates that were not fully scored are still placed: first every fully
evaluated candidate by fitness, then the early-stopped ones by their partial
fitness on the first trials (all of them were worse than the cutoff), then
the failed ones (simulation blew up, no bursts) in their original order.
"""
function cmaes_ranking(fitnesses::AbstractVector, partials::AbstractVector, stopped::AbstractVector{Bool})
    function rank_key(i)
        stopped[i] && return (1, isfinite(partials[i]) ? partials[i] : Inf, i)
        fitnesses[i] < PENALTY_FITNESS && return (0, fitnesses[i], i)
        return (2, 0.0, i)    # failed
    end
    return sort(collect(eachindex(fitnesses)); by = rank_key)
end

"""
    spread_in_genes(state) -> Float64

Largest standard deviation of the search distribution along a gene,
`sigma × √max(diag C)`: how far (in gene units, out of 1) the candidates
still spread. The run stops once this is below `[cmaes] stop_spread`.
"""
spread_in_genes(state::CMAESState) = state.sigma * sqrt(maximum(diag(state.covariance)))

"""
    axis_ratio(state) -> Float64

Ratio of the longest to the shortest principal axis of the search
distribution: 1 while it is round, large once CMA-ES has learnt that some
directions matter much more than others.
"""
function axis_ratio(state::CMAESState)
    _, D = covariance_factors(state)
    return maximum(D) / max(minimum(D), 1e-300)
end

"""
    cmaes_state_to_dict(state; generation, settings_id) -> Dict

The state as plain JSON-friendly values, with the last completed
`generation` and a `settings_id` that says what the genes mean.
"""
function cmaes_state_to_dict(state::CMAESState; generation::Integer, settings_id::AbstractDict)
    return Dict{String,Any}(
        "generation"  => generation,
        "mean"        => state.mean,
        "sigma"       => state.sigma,
        "covariance"  => [state.covariance[i, :] for i in axes(state.covariance, 1)],
        "path_sigma"  => state.path_sigma,
        "path_c"      => state.path_c,
        "updates"     => state.updates,
        "settings_id" => settings_id,
    )
end

"""
    save_cmaes_state(path, state; generation, settings_id) -> path

Write the CMA-ES state after `generation` to `path` as JSON, so a stopped
run can carry on from it (see `load_cmaes_state`).
"""
function save_cmaes_state(path::AbstractString, state; generation::Integer,
                          settings_id::AbstractDict)
    mkpath(dirname(path))
    data = cmaes_state_to_dict(state; generation, settings_id)
    temporary_path = path * ".tmp"      # never leave a half-written state behind
    open(io -> JSON3.pretty(io, data), temporary_path, "w")
    mv(temporary_path, path; force = true)
    return path
end

"""
    load_cmaes_state(path) -> (state, generation, settings_id)

Read a state saved by `save_cmaes_state`.
"""
function load_cmaes_state(path::AbstractString)
    saved = JSON3.read(read(path, String))
    settings_id = Dict{String,Any}(String(key) => value for (key, value) in pairs(saved.settings_id))
    return cmaes_state_from_dict(saved), Int(saved.generation), settings_id
end

"""The state in the JSON object made by `cmaes_state_to_dict`."""
function cmaes_state_from_dict(saved)
    covariance = permutedims(reduce(hcat, [Float64.(row) for row in saved.covariance]))
    return CMAESState(Float64.(saved.mean), Float64(saved.sigma), covariance,
                      Float64.(saved.path_sigma), Float64.(saved.path_c), Int(saved.updates))
end

"""
    save_cmaes_state_files(filename, out_dir, gen_dir, state; generation, settings_id)

Save the state after `generation` twice: in the generation folder
(`gen_dir/filename`, to restart from that generation later) and in the run
folder (`out_dir/filename`, the latest state, which a rerun carries on from).
"""
function save_cmaes_state_files(filename::AbstractString, out_dir::AbstractString, gen_dir::AbstractString,
                                state; generation::Integer, settings_id::AbstractDict)
    save_cmaes_state(joinpath(gen_dir, filename), state; generation, settings_id)
    save_cmaes_state(joinpath(out_dir, filename), state; generation, settings_id)
    return nothing
end

"""
    update_or_shrink!(state, candidates, ranking, params; n_scored, max_sigma) -> Bool

The CMA-ES step at the end of a generation. With at least one fully scored
candidate, update the distribution from the `ranking` (`update_cmaes!`) and
return `true`. With none there is nothing to learn from: keep the mean,
halve the step size so the next candidates are drawn closer to it, and
return `false`.
"""
function update_or_shrink!(state::CMAESState, candidates::AbstractMatrix, ranking::AbstractVector{<:Integer},
                           params::CMAESParameters; n_scored::Integer, max_sigma::Real)
    if n_scored == 0
        state.sigma /= 2
        return false
    end
    update_cmaes!(state, candidates, ranking, params; n_scored, max_sigma)
    return true
end
