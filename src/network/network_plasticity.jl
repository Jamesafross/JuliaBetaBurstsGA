# Inhibitory synaptic plasticity: each region tunes its own I→E strength
# until its excitatory population fires at a target rate.
#
# Why: the long-range input always adds excitation, and most to the
# best-connected regions. Those are pushed away from the working point the GA
# fitted (higher rates, longer bursts) while weakly connected ones hardly
# move. The plasticity lets each region cancel its own extra drive.
#
# The rule (Vogels, Sprekeler et al. 2011, in its mean-field form), for
# region i:
#
#     dκSEI_i/dt = ε · rI_i · (rE_i - ρ0),      κSEI_i ≥ 0
#
#   κSEI_i   strength of the I→E synapses of region i. It sets the inhibitory
#            conductance: pEI is driven by κSEI_i · rI_i and gEI follows pEI
#   rE_i     its excitatory rate (per ms, like every rate in the model)
#   rI_i     its inhibitory rate (per ms)
#   ρ0       the target excitatory rate
#   ε        the learning rate (units of κSEI × ms)
#
# In words: E above its target → its inhibition grows → E slows down. E
# below its target → its inhibition shrinks → E speeds up. The change is
# proportional to rI because it happens at the inhibitory synapses, and only
# when they are active (it is Hebbian: presynaptic rI × postsynaptic rE,
# minus a decay ρ0 · rI). It stops when rE averages ρ0.
#
# Exactly, it stops when the average of rI · (rE - ρ0) is 0, so when
# mean(rE) = ρ0 - cov(rI, rE) / mean(rI): the beta rhythm that rE and rI share
# leaves mean(rE) a little under ρ0, and well under it if the rhythm is very
# strong.
#
# What it does not do: it knows nothing about beta, bursts or functional
# connectivity, only each region's average rE. κSEI is also part of the E-I
# loop that makes the beta, so raising it can strengthen the rhythm: always
# check the bursts as well.
#
# Procedure (`apply_inhibitory_plasticity`):
#   1. ρ0 is the mean rE of one region on its own (no coupling) with the
#      fitted parameters, unless a target is given.
#   2. Burn-in: the coupled network runs with the rule on, from the fitted
#      κSEI, until the κSEI_i settle.
#   3. Freeze: each κSEI_i is fixed at its average over the last quarter of
#      the burn-in. The measured simulation is then an ordinary one, with a
#      different constant κSEI in each region. Nothing is learned during it,
#      so the plasticity can't distort the bursts.
#
# The κSEI_i belong to one network: they are learned again for every global
# coupling, conduction velocity or parameter set.
#
# References:
#   Vogels, Sprekeler, Zenke, Clopath & Gerstner 2011, Science 334:1569
#     (the rule, for spiking neurons)
#   Hellyer, Jachs, Clopath & Leech 2016, NeuroImage 124:85
#     (the same rule in a whole-brain Wilson-Cowan network)
#   Abeysuriya et al. 2018, PLoS Computational Biology 14:e1006007
#     (learn, then freeze, and compare with MEG amplitude envelope correlations)

"""
Settings of the inhibitory plasticity
`dκSEI_i/dt = learning_rate · rI_i · (rE_i - target_rate)`
(see the top of network_plasticity.jl).

- `enabled`: off by default, so every region keeps its fitted κSEI.
- `learning_rate`: ε. Larger settles sooner but follows the noise more.
- `target_rate`: ρ0, per ms (0.03 = 30 Hz); `nothing` for the mean rE of
  one uncoupled region (`uncoupled_excitatory_rate`).
- `burn_in_ms`: how long the rule runs before κSEI is frozen.
"""
Base.@kwdef struct InhibitoryPlasticity
    enabled::Bool = false
    learning_rate::Float64 = 10.0
    target_rate::Union{Nothing,Float64} = nothing
    burn_in_ms::Float64 = 60_000.0
end

"""
What the burn-in learned. Rates are per ms.

- `κSEI`: the frozen I→E strength of each region (NaN if the burn-in blew up).
- `κSEI_history`: its course during the burn-in, regions × seconds.
- `fitted_κSEI`: what each region started from.
- `target_rate`: ρ0.
- `burn_in_rate_E`: each region's mean rE over the last quarter of the burn-in.
"""
struct LearnedInhibition
    κSEI::Vector{Float64}
    κSEI_history::Matrix{Float64}
    fitted_κSEI::Vector{Float64}
    target_rate::Float64
    burn_in_rate_E::Vector{Float64}
end

"""Columns of the last quarter of a burn-in history of `n` columns (at least one)."""
last_quarter(n::Integer) = (n - max(1, n ÷ 4) + 1):n

"""
    remaining_drift(learned) -> Float64

How far κSEI was still moving when it was frozen: the change from the third
to the last quarter of the burn-in, as a fraction of the frozen value, for
the region where it is largest. Near 0 when every region has settled.
"""
function remaining_drift(learned::LearnedInhibition)
    history = learned.κSEI_history
    last_columns = last_quarter(size(history, 2))
    earlier_columns = max.(1, last_columns .- length(last_columns))
    earlier = vec(mean(history[:, earlier_columns]; dims = 2))
    return maximum(abs.(learned.κSEI .- earlier) ./ max.(learned.κSEI, 1e-3))
end

"""Largest `remaining_drift` that counts as settled."""
const SETTLED_DRIFT = 0.1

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
    update_inhibition!(network, plasticity, target_rate)

One step of the rule, `ΔκSEI_i = Δt · ε · rI_i · (rE_i - ρ0)` with Δt the
coupling step, keeping every κSEI_i ≥ 0. `network.extra_κSEI` holds κSEI_i minus the
fitted value.
"""
function update_inhibition!(network::RunningNetwork, plasticity::InhibitoryPlasticity, target_rate::Real)
    (; extra_κSEI, states, region_params, settings) = network
    for i in eachindex(states)
        rE, rI = states[i][1], states[i][2]
        change = settings.coupling_step_ms * plasticity.learning_rate * rI * (rE - target_rate)
        extra_κSEI[i] = max(extra_κSEI[i] + change, -region_params[i].κSEI)
    end
    return network
end

"""
    learn_inhibition(params, connectome, settings, plasticity, target_rate; weights, seed)
        -> LearnedInhibition

The burn-in: run the coupled network with the plasticity rule on for
`plasticity.burn_in_ms` (after `settings.buffer_ms` without it, for the
transients) and return the I→E strengths it learned. κSEI is updated every
`coupling_step_ms`. The other arguments are those of `simulate_network`.
"""
function learn_inhibition(params, connectome::Connectome, settings::NetworkSettings,
                          plasticity::InhibitoryPlasticity, target_rate::Real;
                          weights::AbstractMatrix = connectome.weights,
                          seed::Union{Nothing,Integer} = nothing)
    network = start_network(params, connectome, settings; weights, seed)
    fitted_κSEI = [p.κSEI for p in network.region_params]
    n_regions, n_seconds = length(fitted_κSEI), max(1, round(Int, plasticity.burn_in_ms / 1000))
    updates_per_second = round(Int, 1000 / settings.coupling_step_ms)
    κSEI_history = fill(NaN, n_regions, n_seconds)      # averages over each second
    rate_E_history = fill(NaN, n_regions, n_seconds)

    for _ in 1:round(Int, settings.buffer_ms / settings.dt)
        step_network!(network)
    end
    for second in 1:n_seconds
        κSEI_total, rate_E_total = zeros(n_regions), zeros(n_regions)
        for _ in 1:updates_per_second
            for _ in 1:network.steps_per_coupling_update
                step_network!(network)
            end
            update_inhibition!(network, plasticity, target_rate)
            κSEI_total .+= fitted_κSEI .+ network.extra_κSEI
            rate_E_total .+= first.(network.states)
        end
        all(isfinite, rate_E_total) || break            # blew up: the rest stays NaN
        κSEI_history[:, second] = κSEI_total ./ updates_per_second
        rate_E_history[:, second] = rate_E_total ./ updates_per_second
    end

    settled = last_quarter(n_seconds)
    over_settled(history) = vec(mean(history[:, settled]; dims = 2))
    return LearnedInhibition(over_settled(κSEI_history), κSEI_history, fitted_κSEI, target_rate,
                             over_settled(rate_E_history))
end

"""
    apply_inhibitory_plasticity(params, base_params, connectome, settings, plasticity; weights, seed)
        -> (params, learned)

The parameters to simulate a network with: `params` (one set, or one per
region) with each region's κSEI replaced by the value learned in the burn-in,
and the `LearnedInhibition`. With the plasticity off, `params` unchanged and
`nothing`, so callers need no special case.

The default target ρ0 is the mean rE of an uncoupled region with
`base_params` (the fitted parameters without regional differences), so it is
the same for every region. The burn-in uses other noise than a simulation
with the same `seed`.
"""
function apply_inhibitory_plasticity(params, base_params::MassModelParameters, connectome::Connectome,
                                     settings::NetworkSettings, plasticity::InhibitoryPlasticity;
                                     weights::AbstractMatrix = connectome.weights, seed::Integer = 1)
    plasticity.enabled || return params, nothing
    target_rate = something(plasticity.target_rate, uncoupled_excitatory_rate(base_params, settings))
    learned = learn_inhibition(params, connectome, settings, plasticity, target_rate;
                               weights, seed = hash((seed, "inhibitory plasticity burn-in")))
    region_params = params isa AbstractVector ? params : fill(params, number_of_regions(connectome))
    return [MassModelParameters(p; κSEI) for (p, κSEI) in zip(region_params, learned.κSEI)], learned
end

"""One line on what the burn-in learned, with a warning if κSEI had not settled."""
function describe_learned_inhibition(learned::LearnedInhibition)
    all(isfinite, learned.κSEI) || return "inhibitory plasticity: the burn-in blew up"
    hz(rate) = round(1000 * rate; digits = 2)
    low, high = round.(extrema(learned.κSEI); digits = 2)
    drift = remaining_drift(learned)
    return "inhibitory plasticity: κSEI $low to $high (fitted $(round(mean(learned.fitted_κSEI); digits = 2))), " *
           "mean rE $(hz(minimum(learned.burn_in_rate_E))) to $(hz(maximum(learned.burn_in_rate_E))) Hz " *
           "for a target of $(hz(learned.target_rate)) Hz" *
           (drift > SETTLED_DRIFT ? "; NOT SETTLED (κSEI still moving by $(round(Int, 100 * drift))%: " *
                                    "use a longer burn_in_ms)" : "")
end

"""
    save_learned_inhibition(path, learned, labels)

Write the learned κSEI as a CSV, one row per region: its label, the fitted
and the learned κSEI, and its mean rE at the end of the burn-in and the
target (Hz).
"""
function save_learned_inhibition(path::AbstractString, learned::LearnedInhibition,
                                 labels::AbstractVector{<:AbstractString})
    open(path, "w") do io
        println(io, "region,fitted_κSEI,learned_κSEI,burn_in_rE_hz,target_rE_hz")
        for (i, label) in enumerate(labels)
            println(io, join((label, learned.fitted_κSEI[i], learned.κSEI[i],
                              1000 * learned.burn_in_rate_E[i], 1000 * learned.target_rate), ","))
        end
    end
    return path
end
