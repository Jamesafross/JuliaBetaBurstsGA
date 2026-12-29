# Genotype coding: each parameter is stored in the chromosome as a gene in
# [0, 1] between its PARAM_BOUNDS. Wide-range parameters (more than a decade
# with a positive lower bound) are coded on a log10 scale, so a step in the
# gene is the same *relative* change anywhere in the range; the others are
# coded linearly. Mutation, crossover and the parameter sweep work on the
# genes, so they use this coding. (Random phenotypes are drawn uniformly
# between the bounds; see random_mass_model_parameters.)
#
# Parameters held at a fixed value (FIXED_PARAMS, e.g. the gap junctions that
# `[genotype] gap_junctions = "inhibitory"` turns off) have no gene at all.

"""The parameters currently coded on a log10 scale (set with `set_log_scaled!`)."""
const LOG_SCALED = Set{Symbol}(DEFAULT_LOG_SCALED)

"""
    log_scale_problems(names) -> Vector{String}

Reasons why `names` cannot be log-coded (unknown parameter, or a lower bound
that is not positive). Empty when they all can.
"""
function log_scale_problems(names)
    problems = String[]
    for name in Symbol.(names)
        if !haskey(PARAM_BOUNDS, name)
            push!(problems, "unknown parameter \"$name\"")
        elseif PARAM_BOUNDS[name][1] <= 0
            push!(problems, "\"$name\" cannot be log-scaled: its lower bound " *
                            "$(PARAM_BOUNDS[name][1]) is not positive")
        end
    end
    return problems
end

"""
    set_log_scaled!(names) -> LOG_SCALED

Choose which parameters are coded on a log10 scale (all others linearly).
"""
function set_log_scaled!(names)
    problems = log_scale_problems(names)
    isempty(problems) || throw(ArgumentError(join(problems, "; ")))
    empty!(LOG_SCALED)
    union!(LOG_SCALED, Symbol.(names))
    return LOG_SCALED
end

"""True if parameter `name` is coded on a log10 scale (one of S's: if its counterpart in E or I is)."""
is_log_scaled(name::Symbol) = get(THIRD_POPULATION_LOG_SCALED, name, name) in LOG_SCALED

"""The parameters held at a fixed value, which have no gene (set with `set_gap_junctions!` and `set_slow_inputs!`)."""
const FIXED_PARAMS = Dict{Symbol,Float64}()

"""How many populations a node has: 2 (E and I) or 3 (also S). Set with `set_populations!`."""
const POPULATIONS = Ref(2)

"""The parameters of the model in use, in order: `GA_PARAM_ORDER`, then S's if there are three populations."""
param_order() = POPULATIONS[] == 3 ? ALL_PARAMS : GA_PARAM_ORDER

"""
    set_populations!(n) -> n

Give nodes 2 populations (E and I) or 3 (also S, slow inhibition): which parameters have a
gene (`param_order`) and their bounds (`PARAM_BOUNDS`). Phenotypes made before the
call keep their old chromosomes, so call it first.
"""
function set_populations!(n::Integer)
    n in (2, 3) || throw(ArgumentError("populations must be 2 or 3, not $n"))
    empty!(PARAM_BOUNDS)
    merge!(PARAM_BOUNDS, TWO_POPULATION_BOUNDS)
    n == 3 && merge!(PARAM_BOUNDS, THREE_POPULATION_BOUNDS)
    return POPULATIONS[] = n
end

"""Which gap junctions the model may have, and the ones each choice holds at 0."""
const GAP_JUNCTION_CHOICES = Dict("all" => Symbol[], "inhibitory" => [:κVEE, :κVEI])

"""
    set_gap_junctions!(choice) -> FIXED_PARAMS

Choose which gap junctions are fitted: `"all"` (E-E, E-I and I-I), or
`"inhibitory"` (only between inhibitory cells: κVEE and κVEI are 0 and have no gene).
"""
function set_gap_junctions!(choice::AbstractString)
    haskey(GAP_JUNCTION_CHOICES, choice) || throw(ArgumentError("unknown gap_junctions \"$choice\""))
    return hold_at_zero!(GAP_JUNCTION_CHOICES, choice)
end

"""Of the parameters that `choices` is about, hold those of `choice` at 0 and let the others vary."""
function hold_at_zero!(choices::AbstractDict, choice::AbstractString)
    foreach(name -> delete!(FIXED_PARAMS, name), reduce(vcat, values(choices)))
    foreach(name -> FIXED_PARAMS[name] = 0.0, choices[choice])
    return FIXED_PARAMS
end

"""What the third population S can receive, and the parameters each choice holds at 0."""
const SLOW_INPUT_CHOICES = Dict("all" => Symbol[], "excitatory" => collect(SLOW_INPUT_PARAMS))

"""
    set_slow_inputs!(choice) -> FIXED_PARAMS

What S receives: `"all"` (excitation from E, inhibition from I, and gap junctions between S cells),
the model, or `"excitatory"` (only from E: κSSI and κVSS are 0 and have no gene), which is
there to carry on runs started before 29 Dec 2026.
"""
function set_slow_inputs!(choice::AbstractString)
    haskey(SLOW_INPUT_CHOICES, choice) || throw(ArgumentError("unknown slow_inputs \"$choice\""))
    return hold_at_zero!(SLOW_INPUT_CHOICES, choice)
end

"""The parameters that have a gene, in chromosome order: `param_order()` without the fixed ones."""
fitted_params() = [name for name in param_order() if !haskey(FIXED_PARAMS, name)]

"""Gene in [0, 1] for value `value` of parameter `name`."""
function encode_param(name::Symbol, value::Real)
    low, high = PARAM_BOUNDS[name]
    if is_log_scaled(name)
        gene = (log10(value) - log10(low)) / (log10(high) - log10(low))
    else
        gene = (value - low) / (high - low)
    end
    return Float64(gene)
end

"""Value of parameter `name` for gene `gene` in [0, 1]."""
function decode_param(name::Symbol, gene::Real)
    low, high = PARAM_BOUNDS[name]
    is_log_scaled(name) && return exp10(log10(low) + gene * (log10(high) - log10(low)))
    return low + gene * (high - low)
end

"""The chromosome (one gene per parameter in `fitted_params()`) for a set of parameters."""
encode_params(params::MassModelParameters) =
    [encode_param(name, getfield(params, name)) for name in fitted_params()]

"""The parameters coded by a chromosome; the ones without a gene get their fixed value."""
function decode_params(chromosome::AbstractVector{<:Real})
    names = fitted_params()
    length(chromosome) == length(names) || throw(ArgumentError(
        "chromosome has $(length(chromosome)) genes, expected $(length(names))"))
    return MassModelParameters(; FIXED_PARAMS...,
                               (name => decode_param(name, gene) for (name, gene) in zip(names, chromosome))...)
end
