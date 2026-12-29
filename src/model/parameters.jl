# Converting model parameters to and from plain vectors, and drawing random
# parameter sets within PARAM_BOUNDS.

"""
    vector_to_params(values) -> MassModelParameters

Parameters from a vector of values in `param_order()`. Values of a node with S saved before it had
`SLOW_INPUT_PARAMS` or `ADAPTATION_PARAMS`, which come last, are read with those at their defaults: 0,
`αS` for `αIS`, and a `τAE` that does nothing.
"""
function vector_to_params(values::AbstractVector{<:Real})
    complete = length(values) == length(param_order()) ||
               POPULATIONS[] == 3 && 0 < length(param_order()) - length(values) <= length(SLOW_INPUT_PARAMS) + length(ADAPTATION_PARAMS)
    complete || throw(ArgumentError(
        "$(length(values)) parameter values for a node of $(POPULATIONS[]) populations, which has $(length(param_order())). " *
        "Is it from a run with another [genotype] populations?"))
    return MassModelParameters(; (name => Float64(values[i])
                                  for (i, name) in enumerate(param_order()[1:length(values)]))...)
end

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
