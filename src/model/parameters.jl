# Converting model parameters to and from plain vectors, and drawing random
# parameter sets within PARAM_BOUNDS.

"""
    vector_to_params(values) -> MassModelParameters

Parameters from a vector of values in `param_order()`. Values of a node with S saved before it had
`SLOW_INPUT_PARAMS`, which come last, are read with those at their defaults: 0, and `αS` for `αIS`.
Nodes saved on 29 Dec 2026 can have two more values, E's adaptation, which was removed
(`check_no_adaptation`).
"""
function vector_to_params(values::AbstractVector{<:Real})
    names = param_order()
    if POPULATIONS[] == 3 && length(values) == length(names) + 2
        check_no_adaptation(values[end - 1])
        values = values[1:end - 2]
    end
    complete = length(values) == length(names) ||
               POPULATIONS[] == 3 && 0 < length(names) - length(values) <= length(SLOW_INPUT_PARAMS)
    complete || throw(ArgumentError(
        "$(length(values)) parameter values for a node of $(POPULATIONS[]) populations, which has $(length(names)). " *
        "Is it from a run with another [genotype] populations? (--preset=old: 2)"))
    return MassModelParameters(; (name => Float64(value) for (name, value) in zip(names, values))...)
end

"""Stop if a saved node was fitted with the spike-frequency adaptation of E (`strength` κAE), which the model no longer has."""
check_no_adaptation(strength::Real) = strength == 0 ? nothing : throw(ArgumentError(
    "this node was fitted with spike-frequency adaptation of E (κAE = $strength), which was removed from the model on 29 Dec 2026. " *
    "Check out commit 6df6f37 to simulate it"))

"""
    params_to_vector(params) -> Vector{Float64}

The parameter values as a vector, in `param_order()`.
"""
params_to_vector(params::MassModelParameters) = [getfield(params, name) for name in param_order()]

"""
    random_mass_model_parameters(rng) -> MassModelParameters

Parameters drawn uniformly between their bounds (on a linear scale, also
for the log-coded parameters: drawing those log-uniformly gave far more
blow-ups and burst-free phenotypes, 60% of random phenotypes against 27%).
Parameters in `FIXED_PARAMS` get their fixed value, and those in `TIED_PARAMS` that of the one they follow.
"""
function random_mass_model_parameters(rng::AbstractRNG = Random.default_rng())
    values = Dict{Symbol,Float64}()
    for name in param_order()
        low, high = PARAM_BOUNDS[name]
        values[name] = get(FIXED_PARAMS, name, low + (high - low) * rand(rng))
    end
    foreach(((name, followed),) -> values[name] = values[followed], POPULATIONS[] == 3 ? collect(TIED_PARAMS) : [])
    return MassModelParameters(; (name => values[name] for name in param_order())...)
end
