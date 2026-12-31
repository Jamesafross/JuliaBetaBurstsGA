# Converting model parameters to and from plain vectors, and drawing random
# parameter sets within PARAM_BOUNDS.

"""
    params_from_values(pairs) -> MassModelParameters

Parameters from (name => value) pairs, which may include those of a gate or thalamic input per recording (`dG_1`, `τG_1`, `cT_1`, `cL_1`, ...).
"""
function params_from_values(pairs)
    values = Dict{Symbol,Float64}(name => value for (name, value) in pairs)
    params = MassModelParameters(; (pair for pair in values if hasfield(MassModelParameters, first(pair)))...)
    count_of(prefix) = count(name -> startswith(string(name), prefix), keys(values))
    haskey(values, :cL_1) && (params = with_loops(params, [values[Symbol("cL_", k)] for k in 1:count_of("cL_")]))
    haskey(values, :cT_1) && (params = with_strengths(params, [values[Symbol("cT_", k)] for k in 1:count_of("cT_")]))
    haskey(values, :dG_1) || return params
    n = count_of("dG_")
    return with_gates(params, [(values[Symbol("dG_", k)], values[Symbol("τG_", k)]) for k in 1:n])
end

"""
    params_from_json(saved) -> MassModelParameters

The parameters in a saved `phenotype<i>.json` by their names. S's, the gate's, the thalamic input's and the basal ganglia's are not in files from before they existed.
"""
function params_from_json(saved)
    check_no_adaptation(get(saved.params, :κAE, 0))
    params = MassModelParameters(; (name => Float64(saved.params[name]) for name in (ALL_PARAMS..., :dG, :τG, :cT, :cB, :kD, :cL, keys(DEFAULT_THALAMIC_LOOP)...)
                                    if name in GA_PARAM_ORDER || haskey(saved.params, name))...)
    loops = get(saved.params, :cLs, [])
    isempty(loops) || (params = with_loops(params, loops))
    strengths = get(saved.params, :cTs, [])
    isempty(strengths) || (params = with_strengths(params, strengths))
    gates = get(saved.params, :gates, [])
    return isempty(gates) ? params : with_gates(params, gates)
end

"""
    vector_to_params(values) -> MassModelParameters

Parameters from a vector of values in `param_order()`, or without the `input_params`, which come last: those are then
the ones a fit starts with (`with_inputs_of_fit`). Values of a node with S saved before it had
`SLOW_INPUT_PARAMS`, which come last, are read with those at their defaults: 0, and `αS` for `αIS`.
Nodes saved on 29 Dec 2026 can have two more values, E's adaptation, which was removed
(`check_no_adaptation`).
"""
function vector_to_params(values::AbstractVector{<:Real})
    isempty(input_params()) || length(values) != length(param_order()) ||
        return params_from_values(name => Float64(value) for (name, value) in zip(param_order(), values))
    names = node_param_order()
    if POPULATIONS[] == 3 && length(values) == length(names) + 2
        check_no_adaptation(values[end - 1])
        values = values[1:end - 2]
    end
    complete = length(values) == length(names) ||
               POPULATIONS[] == 3 && 0 < length(names) - length(values) <= length(SLOW_INPUT_PARAMS)
    complete || throw(ArgumentError(
        "$(length(values)) parameter values for a node of $(POPULATIONS[]) populations, which has $(length(names)). " *
        "Is it from a run with another [genotype] populations? (--preset=old: 2)"))
    return with_inputs_of_fit(params_from_values(name => Float64(value) for (name, value) in zip(names, values)))
end

"""Stop if a saved node was fitted with the spike-frequency adaptation of E (`strength` κAE), which the model no longer has."""
check_no_adaptation(strength::Real) = strength == 0 ? nothing : throw(ArgumentError(
    "this node was fitted with spike-frequency adaptation of E (κAE = $strength), which was removed from the model on 29 Dec 2026. " *
    "Check out commit 6df6f37 to simulate it"))

"""
    params_to_vector(params) -> Vector{Float64}

The parameter values as a vector, in `param_order()`.
"""
params_to_vector(params::MassModelParameters) = [param_value(params, name) for name in param_order()]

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
    return params_from_values(values)
end
