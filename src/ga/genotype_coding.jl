# Genotype coding: each parameter is stored in the chromosome as a gene in
# [0, 1] between its PARAM_BOUNDS. Wide-range parameters (more than a decade
# with a positive lower bound) are coded on a log10 scale, so a step in the
# gene is the same *relative* change anywhere in the range; the others are
# coded linearly. Mutation, crossover and the parameter sweep work on the
# genes, so they use this coding. (Random phenotypes are drawn uniformly
# between the bounds; see random_mass_model_parameters.)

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

"""True if parameter `name` is coded on a log10 scale."""
is_log_scaled(name::Symbol) = name in LOG_SCALED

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

"""The chromosome (genes in `GA_PARAM_ORDER`) for a set of parameters."""
encode_params(params::MassModelParameters) =
    [encode_param(name, getfield(params, name)) for name in GA_PARAM_ORDER]

"""The parameters coded by a chromosome."""
function decode_params(chromosome::AbstractVector{<:Real})
    length(chromosome) == length(GA_PARAM_ORDER) || throw(ArgumentError(
        "chromosome has $(length(chromosome)) genes, expected $(length(GA_PARAM_ORDER))"))
    return MassModelParameters(; (name => decode_param(name, chromosome[i])
                                  for (i, name) in enumerate(GA_PARAM_ORDER))...)
end
