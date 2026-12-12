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
    errs = String[]
    for n in Symbol.(names)
        if !haskey(PARAM_BOUNDS, n)
            push!(errs, "unknown parameter \"$n\"")
        elseif PARAM_BOUNDS[n][1] <= 0
            push!(errs, "\"$n\" cannot be log-scaled: its lower bound $(PARAM_BOUNDS[n][1]) is not positive")
        end
    end
    return errs
end

"""
    set_log_scaled!(names) -> LOG_SCALED

Choose which parameters are coded on a log10 scale (all others linearly).
"""
function set_log_scaled!(names)
    errs = log_scale_problems(names)
    isempty(errs) || throw(ArgumentError(join(errs, "; ")))
    empty!(LOG_SCALED)
    union!(LOG_SCALED, Symbol.(names))
    return LOG_SCALED
end

is_log_scaled(name::Symbol) = name in LOG_SCALED

"""Gene in [0, 1] for value `val` of parameter `name`."""
function encode_param(name::Symbol, val::Real)
    lo, hi = PARAM_BOUNDS[name]
    x = is_log_scaled(name) ? (log10(val) - log10(lo)) / (log10(hi) - log10(lo)) :
                              (val - lo) / (hi - lo)
    return Float64(x)
end

"""Value of parameter `name` for gene `x` in [0, 1]."""
function decode_param(name::Symbol, x::Real)
    lo, hi = PARAM_BOUNDS[name]
    is_log_scaled(name) && return exp10(log10(lo) + x * (log10(hi) - log10(lo)))
    return lo + x * (hi - lo)
end

encode_params(p::MassModelParameters) = [encode_param(k, getfield(p, k)) for k in GA_PARAM_ORDER]

function decode_params(x::AbstractVector{<:Real})
    length(x) == length(GA_PARAM_ORDER) ||
        throw(ArgumentError("chromosome has $(length(x)) genes, expected $(length(GA_PARAM_ORDER))"))
    return MassModelParameters(; (k => decode_param(k, x[i]) for (i, k) in enumerate(GA_PARAM_ORDER))...)
end
