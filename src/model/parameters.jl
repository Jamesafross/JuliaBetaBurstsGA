# Converting model parameters to and from plain vectors, and drawing random
# parameter sets within PARAM_BOUNDS.

"""
    vector_to_params(values) -> MassModelParameters

Parameters from a vector of values in `GA_PARAM_ORDER`.
"""
function vector_to_params(values::AbstractVector{<:Real})
    @assert length(values) == length(GA_PARAM_ORDER)
    return MassModelParameters(; (name => Float64(values[i])
                                  for (i, name) in enumerate(GA_PARAM_ORDER))...)
end

"""
    params_to_vector(params) -> Vector{Float64}

The parameter values as a vector, in `GA_PARAM_ORDER`.
"""
params_to_vector(params::MassModelParameters) = [getfield(params, name) for name in GA_PARAM_ORDER]

"""
    random_mass_model_parameters(rng) -> MassModelParameters

Parameters drawn uniformly between their bounds (on a linear scale, also
for the log-coded parameters: drawing those log-uniformly gave far more
blow-ups and burst-free phenotypes, 60% of random phenotypes against 27%).
Parameters in `FIXED_PARAMS` get their fixed value.
"""
function random_mass_model_parameters(rng::AbstractRNG = Random.default_rng())
    values = Dict{Symbol,Float64}()
    for name in GA_PARAM_ORDER
        low, high = PARAM_BOUNDS[name]
        values[name] = get(FIXED_PARAMS, name, low + (high - low) * rand(rng))
    end
    return MassModelParameters(; (name => values[name] for name in GA_PARAM_ORDER)...)
end
