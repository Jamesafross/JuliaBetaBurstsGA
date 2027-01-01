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

"""True if parameter `name` is coded on a log10 scale (one of S's: if its counterpart in E or I is; a strength per recording always is)."""
is_log_scaled(name::Symbol) = is_gate_timescale(name) || is_thalamus_param(name) && is_log_thalamus_param(name) || get(THIRD_POPULATION_LOG_SCALED, name, name) in LOG_SCALED

"""The parameters held at a fixed value, which have no gene (set with `set_gap_junctions!` and `set_slow_inputs!`)."""
const FIXED_PARAMS = Dict{Symbol,Float64}()

"""Parameters that have no gene because they always equal another one, their default (set with `set_slow_inputs!`)."""
const TIED_PARAMS = Dict{Symbol,Symbol}()

"""Whether the parameter `name` of the model in use has a gene of its own."""
has_gene(name::Symbol) = !haskey(FIXED_PARAMS, name) && !haskey(TIED_PARAMS, name)

"""How many populations a node has: 2 (E and I) or 3 (also S). Set with `set_populations!`."""
const POPULATIONS = Ref(2)

"""The parameters of the model in use, in order: `GA_PARAM_ORDER`, S's if there are three populations, then those of its slow input (`input_params`)."""
param_order() = (node_param_order()..., input_params()...)

"""The parameters of the gate (`gate_params`) and of the thalamic input (`thalamus_params`) that are fitted."""
input_params() = (gate_params()..., thalamus_params()...)

"""`params` with the gates and the thalamic input that nodes have in this fit (`with_gates_of_fit`, `with_thalamus_of_fit`)."""
with_inputs_of_fit(params) = with_thalamus_of_fit(with_gates_of_fit(params))

"""`param_order()` without the `input_params`."""
node_param_order() = POPULATIONS[] == 3 ? ALL_PARAMS : GA_PARAM_ORDER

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
    foreach(name -> delete!(FIXED_PARAMS, name), reduce(vcat, values(GAP_JUNCTION_CHOICES)))
    foreach(name -> FIXED_PARAMS[name] = 0.0, GAP_JUNCTION_CHOICES[choice])
    return FIXED_PARAMS
end

"""
    set_min_noise!(lowest) -> lowest

Give the noise into every population (σE, σI and, with three, σS) this lower bound, so that a fit can't turn it off.
Call `set_populations!` first.
"""
function set_min_noise!(lowest::Real)
    for name in (:σE, :σI, :σS)
        haskey(PARAM_BOUNDS, name) && (PARAM_BOUNDS[name] = (Float64(lowest), PARAM_BOUNDS[name][2]))
    end
    return lowest
end

"""
    set_wide_damping!(wide) -> bounds of ΔE

With `wide`, let ΔE go as high (`GATED_ΔE_MAX`) in a fit without a gate or thalamic input as in one with them, so that two such
fits differ only in that input. Call `set_noise_gate!` and `set_thalamus!` first.
"""
function set_wide_damping!(wide::Bool)
    wide && (PARAM_BOUNDS[:ΔE] = (PARAM_BOUNDS[:ΔE][1], GATED_ΔE_MAX))
    return PARAM_BOUNDS[:ΔE]
end

"""
    use_node_settings!(cfg)

Set which parameters a node has in a fit, their bounds and their coding, from `[genotype]`, `[gate]` and `[thalamus]` of `cfg`.
"""
function use_node_settings!(cfg::AbstractDict)
    genotype, gate, thalamus = cfg["genotype"], cfg["gate"], cfg["thalamus"]
    set_populations!(genotype["populations"])
    set_log_scaled!(genotype["log_scale"])
    set_gap_junctions!(genotype["gap_junctions"])
    set_slow_inputs!(genotype["slow_inputs"])
    set_min_noise!(genotype["min_noise"])
    set_noise_gate!(gate["mode"]; recordings = gate["recordings"], start_depth = gate["start_depth"], start_timescale = gate["start_timescale"])
    set_thalamus!(thalamus["mode"]; start_strength = thalamus["start_strength"], recordings = thalamus["recordings"],
                  start_strengths = thalamus["start_strengths"], start_loops = thalamus["start_loops"], max_round_trip = thalamus["max_round_trip"])
    set_wide_damping!(genotype["wide_damping"])
    return nothing
end

"""What the connections of the third population S are like, and the parameters each choice leaves without a gene."""
const SLOW_INPUT_CHOICES = Dict("all" => Symbol[], "excitatory" => collect(SLOW_INPUT_PARAMS))

"""
    set_slow_inputs!(choice) -> FIXED_PARAMS

How S is connected: `"all"`, the model, or `"excitatory"`, which is there to carry on runs started
before 29 Dec 2026. S then only receives excitation (κSSI and κVSS are 0), and its synapses onto I are
as slow as those onto E (αIS is αS), and every synaptic strength may be 0. Call `set_populations!` first.
"""
function set_slow_inputs!(choice::AbstractString)
    haskey(SLOW_INPUT_CHOICES, choice) || throw(ArgumentError("unknown slow_inputs \"$choice\""))
    empty!(TIED_PARAMS)
    if POPULATIONS[] == 3
        for name in (:κSIE, :κSEI, :κSII, :κSSE, :κSES, :κSIS)
            PARAM_BOUNDS[name] = choice == "all" ? THREE_POPULATION_BOUNDS[name] : (0.0, 20.0)
        end
    end
    choice == "excitatory" && (TIED_PARAMS[:αIS] = :αS)
    foreach(name -> delete!(FIXED_PARAMS, name), SLOW_INPUT_PARAMS)
    foreach(name -> haskey(TIED_PARAMS, name) || (FIXED_PARAMS[name] = 0.0), SLOW_INPUT_CHOICES[choice])
    return FIXED_PARAMS
end

"""The parameters that have a gene, in chromosome order: `param_order()` without the fixed ones."""
fitted_params() = [name for name in param_order() if has_gene(name)]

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
    [encode_param(name, param_value(params, name)) for name in fitted_params()]

"""The parameters coded by a chromosome; the ones without a gene get their fixed value."""
function decode_params(chromosome::AbstractVector{<:Real})
    names = fitted_params()
    length(chromosome) == length(names) || throw(ArgumentError(
        "chromosome has $(length(chromosome)) genes, expected $(length(names))"))
    return params_from_values((FIXED_PARAMS..., (name => decode_param(name, gene) for (name, gene) in zip(names, chromosome))...))
end
