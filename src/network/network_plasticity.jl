# Homeostatic plasticity: each region tunes one of its own parameters until
# its excitatory population fires at a target rate.
#
# Why: the long-range input always adds excitation, and most to the
# best-connected regions. Those are pushed away from the working point the GA
# fitted (higher rates, longer bursts) while weakly connected ones move less.
# The plasticity lets each region cancel its own extra drive.
#
# There are two rules. For region i:
#
# "excitability" (intrinsic plasticity) tunes the excitatory drive η_0E:
#
#     dη_0E_i/dt = -ε · (rE_i - ρ0)
#
#   In words: E above its target → its drive falls → E slows down; E below
#   its target → its drive rises. It stops exactly when mean(rE) = ρ0. η_0E is
#   a constant input, so this moves the working point and leaves every
#   synaptic strength, and so the E-I loop that makes the beta, as fitted.
#
# "inhibition" (Vogels, Sprekeler et al. 2011) tunes the I→E strength κSEI:
#
#     dκSEI_i/dt = ε · rI_i · (rE_i - ρ0),      κSEI_i ≥ 0
#
#   In words: E above its target → its inhibition grows → E slows down; E
#   below its target → its inhibition shrinks. The factor rI is there because
#   the change happens at the inhibitory synapses, and only while they are
#   active. It stops when the average of rI · (rE - ρ0) is 0, so at
#   mean(rE) = ρ0 - cov(rI, rE) / mean(rI): under ρ0 where beta is strong.
#   κSEI is part of the loop that makes the beta, so raising it also
#   strengthens the rhythm, and can lock the regions together.
#
#   rE_i, rI_i   the region's rates (per ms, like every rate in the model)
#   ρ0           the target excitatory rate, the same for every region
#   ε            the learning rate
#
# Neither rule knows anything about beta, bursts or functional connectivity,
# only each region's average rE: always check the bursts as well.
#
# Procedure (`apply_homeostatic_plasticity`), the same for both:
#   1. ρ0 is the mean rE of one region on its own (no coupling) with the
#      fitted parameters, unless a target is given.
#   2. Burn-in: the coupled network runs with the rule on, from the fitted
#      parameter, until the regions' values settle.
#   3. Freeze: each region's value is fixed at its average over the last
#      quarter of the burn-in. The measured simulation is then an ordinary
#      one, with a different constant in each region. Nothing is learned
#      during it, so the plasticity can't distort the bursts. It starts from
#      the state the burn-in ended in: strongly coupled networks also have a
#      near-silent state, and would fall into it if started from rest.
#
# The values belong to one network: they are learned again for every global
# coupling, conduction velocity or parameter set.
#
# References:
#   Vogels, Sprekeler, Zenke, Clopath & Gerstner 2011, Science 334:1569
#     (the inhibition rule, for spiking neurons)
#   Hellyer, Jachs, Clopath & Leech 2016, NeuroImage 124:85
#     (the inhibition rule in a whole-brain Wilson-Cowan network)
#   Abeysuriya et al. 2018, PLoS Computational Biology 14:e1006007
#     (learn, then freeze, and compare with MEG amplitude envelope correlations)

"""
The parameter each rule tunes, and its default learning rate ε. With these
the values settle within about 20 s. At ten times the excitability rate, the
learning follows the beta cycles while it is on, and the rates then miss the
target by up to 2 Hz once the values are frozen.
"""
const PLASTICITY_RULES = Dict(
    "excitability" => (parameter = :η_0E, learning_rate = 0.03),
    "inhibition"   => (parameter = :κSEI, learning_rate = 10.0),
)

"""
Settings of the homeostatic plasticity (the rules are at the top of
network_plasticity.jl).

- `enabled`: off by default, so every region keeps its fitted parameters.
- `rule`: `"excitability"` (tunes η_0E) or `"inhibition"` (tunes κSEI).
- `learning_rate`: ε. Larger settles sooner, but too large follows the beta
  cycles and misses the target. Default: the rule's own (`PLASTICITY_RULES`).
- `target_rate`: ρ0, per ms (0.03 = 30 Hz); `nothing` for the mean rE of
  one uncoupled region (`uncoupled_excitatory_rate`).
- `burn_in_ms`: how long the rule runs before the values are frozen.
"""
Base.@kwdef struct HomeostaticPlasticity
    enabled::Bool = false
    rule::String = "inhibition"
    learning_rate::Float64 = PLASTICITY_RULES[rule].learning_rate
    target_rate::Union{Nothing,Float64} = nothing
    burn_in_ms::Float64 = 60_000.0
end

"""
What the burn-in learned. Rates are per ms.

- `name`: the parameter that was tuned (`:η_0E` or `:κSEI`).
- `values`: its frozen value in each region (NaN if the burn-in blew up).
- `history`: its course during the burn-in, regions × seconds.
- `fitted`: what each region started from.
- `target_rate`: ρ0.
- `burn_in_rate_E`: each region's mean rE over the last quarter of the burn-in.
- `end_states`: the regions' states (regions × state variables) at the end of
  the burn-in, where the measured simulation starts.
"""
struct LearnedParameter
    name::Symbol
    values::Vector{Float64}
    history::Matrix{Float64}
    fitted::Vector{Float64}
    target_rate::Float64
    burn_in_rate_E::Vector{Float64}
    end_states::Matrix{Float64}
end

"""Where a simulation starts: the end of the burn-in, or `nothing` (at rest) without plasticity."""
start_states_after(learned::LearnedParameter) = learned.end_states
start_states_after(::Nothing) = nothing

"""Columns of the last quarter of a burn-in history of `n` columns (at least one)."""
last_quarter(n::Integer) = (n - max(1, n ÷ 4) + 1):n

"""
    remaining_drift(learned) -> Float64

How far the parameter was still moving when it was frozen: its change from
the third to the last quarter of the burn-in, as a fraction of its GA range,
for the region where it is largest. Near 0 when every region has settled.
"""
function remaining_drift(learned::LearnedParameter)
    history = learned.history
    last_columns = last_quarter(size(history, 2))
    earlier_columns = max.(1, last_columns .- length(last_columns))
    earlier = vec(mean(history[:, earlier_columns]; dims = 2))
    low, high = PARAM_BOUNDS[learned.name]
    return maximum(abs.(learned.values .- earlier)) / (high - low)
end

"""Largest `remaining_drift` that counts as settled."""
const SETTLED_DRIFT = 0.01

"""
    uncoupled_excitatory_rate(params, settings; duration_ms = 120_000, seed = 1) -> Float64

Mean excitatory rate (per ms) of one region with parameters `params` and no
long-range input: the working point the GA fitted, and the default target ρ0.
"""
function uncoupled_excitatory_rate(params::MassModelParameters, settings::NetworkSettings;
                                   duration_ms::Real = 120_000.0, seed::Integer = 1)
    single_region = Connectome(["single region"], zeros(1, 1), zeros(1, 1))
    mean_rate_E = zeros(1)
    simulate_network(params, single_region, NetworkSettings(settings; duration_ms); seed, mean_rate_E)
    return only(mean_rate_E)
end

"""
    apply_rule!(network, plasticity, target_rate)

One step of the chosen rule in every region, with Δt the coupling step:

- `"excitability"`: `Δη_0E_i = -Δt · ε · (rE_i - ρ0)`
- `"inhibition"`: `ΔκSEI_i = Δt · ε · rI_i · (rE_i - ρ0)`, keeping κSEI_i ≥ 0

The network holds what was learned so far, as the difference from the fitted
value (`extra_η_0E` or `extra_κSEI`).
"""
function apply_rule!(network::RunningNetwork, plasticity::HomeostaticPlasticity, target_rate::Real)
    (; extra_κSEI, extra_η_0E, states, region_params, settings) = network
    step_size = settings.coupling_step_ms * plasticity.learning_rate
    for i in eachindex(region_params)
        rE, rI = states[i, 1], states[i, 2]
        if plasticity.rule == "excitability"
            extra_η_0E[i] -= step_size * (rE - target_rate)
        else
            extra_κSEI[i] = max(extra_κSEI[i] + step_size * rI * (rE - target_rate), -region_params[i].κSEI)
        end
    end
    return network
end

"""
    learn_parameter(params, connectome, settings, plasticity, target_rate; weights, seed)
        -> LearnedParameter

The burn-in: run the coupled network with the plasticity rule on for
`plasticity.burn_in_ms` (after `settings.buffer_ms` without it, for the
transients) and return what each region learned. The rule is applied every
`coupling_step_ms`. The other arguments are those of `simulate_network`.
"""
function learn_parameter(params, connectome::Connectome, settings::NetworkSettings,
                         plasticity::HomeostaticPlasticity, target_rate::Real;
                         weights::AbstractMatrix = connectome.weights,
                         seed::Union{Nothing,Integer} = nothing)
    network = start_network(params, connectome, settings; weights, seed)
    name = PLASTICITY_RULES[plasticity.rule].parameter
    fitted = [getfield(p, name) for p in network.region_params]
    learned_so_far = name == :η_0E ? network.extra_η_0E : network.extra_κSEI
    n_regions, n_seconds = length(fitted), max(1, round(Int, plasticity.burn_in_ms / 1000))
    updates_per_second = round(Int, 1000 / settings.coupling_step_ms)
    history = fill(NaN, n_regions, n_seconds)           # averages over each second
    rate_E_history = fill(NaN, n_regions, n_seconds)

    for _ in 1:round(Int, settings.buffer_ms / settings.dt)
        step_network!(network)
    end
    for second in 1:n_seconds
        value_total, rate_E_total = zeros(n_regions), zeros(n_regions)
        for _ in 1:updates_per_second
            for _ in 1:network.steps_per_coupling_update
                step_network!(network)
            end
            apply_rule!(network, plasticity, target_rate)
            value_total .+= fitted .+ learned_so_far
            rate_E_total .+= @view network.states[:, 1]
        end
        all(isfinite, rate_E_total) || break            # blew up: the rest stays NaN
        history[:, second] = value_total ./ updates_per_second
        rate_E_history[:, second] = rate_E_total ./ updates_per_second
    end

    settled = last_quarter(n_seconds)
    over_settled(values) = vec(mean(values[:, settled]; dims = 2))
    return LearnedParameter(name, over_settled(history), history, fitted, target_rate,
                            over_settled(rate_E_history), network.states)
end

"""
    apply_homeostatic_plasticity(params, base_params, connectome, settings, plasticity; weights, seed)
        -> (params, learned)

The parameters to simulate a network with: `params` (one set, or one per
region) with each region's tuned parameter replaced by the value learned in
the burn-in, and the `LearnedParameter`. Start the simulation from
`start_states_after(learned)`. With the plasticity off, `params` unchanged
and `nothing`, so callers need no special case.

The default target ρ0 is the mean rE of an uncoupled region with
`base_params` (the fitted parameters without regional differences), so it is
the same for every region. The burn-in uses other noise than a simulation
with the same `seed`.
"""
function apply_homeostatic_plasticity(params, base_params::MassModelParameters, connectome::Connectome,
                                      settings::NetworkSettings, plasticity::HomeostaticPlasticity;
                                      weights::AbstractMatrix = connectome.weights, seed::Integer = 1)
    plasticity.enabled || return params, nothing
    target_rate = plasticity.target_rate === nothing ? uncoupled_excitatory_rate(base_params, settings) :
                                                       plasticity.target_rate
    learned = learn_parameter(params, connectome, settings, plasticity, target_rate;
                              weights, seed = hash((seed, "inhibitory plasticity burn-in")))
    region_params = params isa AbstractVector ? params : fill(params, number_of_regions(connectome))
    tuned_params = [MassModelParameters(p; (learned.name => value,)...)
                    for (p, value) in zip(region_params, learned.values)]
    return tuned_params, learned
end

"""One line on what the burn-in learned, with a warning if it had not settled."""
function describe_learned_parameter(learned::LearnedParameter)
    all(isfinite, learned.values) || return "plasticity: the burn-in blew up"
    hz(rate) = round(1000 * rate; digits = 2)
    low, high = round.(extrema(learned.values); digits = 2)
    drift = remaining_drift(learned)
    return "plasticity: $(learned.name) $low to $high (fitted $(round(mean(learned.fitted); digits = 2))), " *
           "mean rE $(hz(minimum(learned.burn_in_rate_E))) to $(hz(maximum(learned.burn_in_rate_E))) Hz " *
           "for a target of $(hz(learned.target_rate)) Hz" *
           (drift > SETTLED_DRIFT ? "; NOT SETTLED ($(learned.name) still moving by " *
                                    "$(round(100 * drift; digits = 1))% of its GA range: use a longer burn_in_ms)" : "")
end

"""
    left_working_point(mean_rate_E, learned) -> Bool

Whether a simulation with frozen values ended up far from the rates it was
tuned to: some region's mean rE more than 20% away from its rate at the end
of the burn-in. Strongly coupled networks can do this once nothing
corrects them any more, for example by falling almost silent.
"""
left_working_point(mean_rate_E::AbstractVector, learned::LearnedParameter) =
    any(abs.(mean_rate_E .- learned.burn_in_rate_E) .> 0.2 .* learned.burn_in_rate_E)

"""
    save_learned_parameter(path, learned, labels)

Write what was learned as a CSV, one row per region: its label, the fitted
and the learned value of the tuned parameter, and its mean rE at the end of
the burn-in and the target (Hz).
"""
function save_learned_parameter(path::AbstractString, learned::LearnedParameter,
                                labels::AbstractVector{<:AbstractString})
    open(path, "w") do io
        println(io, "region,fitted_$(learned.name),learned_$(learned.name),burn_in_rE_hz,target_rE_hz")
        for (i, label) in enumerate(labels)
            println(io, join((label, learned.fitted[i], learned.values[i],
                              1000 * learned.burn_in_rate_E[i], 1000 * learned.target_rate), ","))
        end
    end
    return path
end
