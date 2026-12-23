# A network of neural mass models, one per brain region, coupled through the
# structural connectome with conduction delays.
#
# Every region runs the single-region model the GA fits
# (src/model/mass_model.jl), with its own noise, and by default the same
# parameters (see regional_heterogeneity.jl for regional differences). Region i also receives a
# long-range excitatory input
#
#     long_range_input_i(t) = global_coupling * Σ_j weight_ij * rE_j(t - delay_ij)
#
# where rE_j is the excitatory firing rate of region j and delay_ij is the
# tract length divided by the conduction velocity. The input drives the
# excitatory synapses of region i exactly as its own excitatory population
# does (it is added next to κSEE * rE in the pEE equation), so the global
# coupling is on the same scale as κSEE. A fraction can also be sent to the
# inhibitory population (next to κSIE * rE in the pIE equation).
#
# The long-range input is updated every `coupling_step_ms` (0.1 ms by
# default) rather than at every integration step, and delays are rounded to
# that step: this keeps the cost of the coupling small without changing the
# dynamics at beta frequencies.

using StaticArrays

"""
Settings of a network simulation. Times are in ms.

- `global_coupling`: overall strength of the long-range input (same units as κSEE).
- `conduction_velocity`: m/s (= mm/ms); `Inf` for no delays.
- `coupling_to_excitatory`, `coupling_to_inhibitory`: how much of the
  long-range input reaches the excitatory and the inhibitory population.
- `coupling_step_ms`: how often the long-range input is updated.
- `dt`: integration step.
- `buffer_ms`: simulated time discarded at the start (transients).
- `duration_ms`: length of the output after the buffer.
- `sampling_rate`: Hz of the output.
"""
Base.@kwdef struct NetworkSettings
    global_coupling::Float64 = 1.0
    conduction_velocity::Float64 = 10.0
    coupling_to_excitatory::Float64 = 1.0
    coupling_to_inhibitory::Float64 = 0.0
    coupling_step_ms::Float64 = 0.1
    dt::Float64 = 0.01
    buffer_ms::Float64 = 2000.0
    duration_ms::Float64 = 60_000.0
    sampling_rate::Float64 = 100.0
end

"""Copy of `settings` with some fields changed, e.g. `NetworkSettings(settings; global_coupling = 2.0)`."""
NetworkSettings(settings::NetworkSettings; changes...) =
    NetworkSettings(; (name => getfield(settings, name) for name in fieldnames(NetworkSettings))..., changes...)

"""
The connections into each region, stored as lists so the coupling sum only
visits pairs that are connected. For region `i`, `sources[i]`, `weights[i]`
and `delay_steps[i]` give the regions it hears from, how strongly, and
after how many coupling steps.
"""
struct NetworkInputs
    sources::Vector{Vector{Int}}
    weights::Vector{Vector{Float64}}
    delay_steps::Vector{Vector{Int}}
    longest_delay_steps::Int
end

"""
    network_inputs(weights, delays_ms, coupling_step_ms) -> NetworkInputs

Connection lists from a weight matrix (row `i` = inputs to region `i`) and
a delay matrix (ms), with delays rounded to whole coupling steps.
"""
function network_inputs(weights::AbstractMatrix, delays_ms::AbstractMatrix, coupling_step_ms::Real)
    n_regions = size(weights, 1)
    sources = [findall(!iszero, weights[i, :]) for i in 1:n_regions]
    input_weights = [weights[i, sources[i]] for i in 1:n_regions]
    delay_steps = [round.(Int, delays_ms[i, sources[i]] ./ coupling_step_ms) for i in 1:n_regions]
    longest = maximum(maximum(d; init = 0) for d in delay_steps)
    return NetworkInputs(sources, input_weights, delay_steps, longest)
end

"""
    region_drift(u, params, long_range_input, extra_κSEI, extra_η_0E, settings) -> SVector

Time derivative of one region's state: the single-region model plus the
long-range input on its excitatory (pEE) and inhibitory (pIE) synapses.
`extra_κSEI` and `extra_η_0E` are added to the region's I→E strength κSEI and
to its excitatory drive η_0E; both are 0 except while plasticity is learning
one of them (see network_plasticity.jl).
"""
@inline function region_drift(u::SVector{14,Float64}, params, long_range_input::Float64,
                              extra_κSEI::Float64, extra_η_0E::Float64, settings::NetworkSettings)
    du = mass_model_drift(u, params)
    rI = u[2]
    extra_pEE = params.αEE * settings.coupling_to_excitatory * long_range_input
    extra_pIE = params.αIE * settings.coupling_to_inhibitory * long_range_input
    extra_pEI = params.αEI * extra_κSEI * rI
    return SVector{14,Float64}(du[1], du[2], du[3] + extra_η_0E / params.τE, du[4],
                               du[5] + extra_pEE, du[6], du[7] + extra_pIE, du[8],
                               du[9] + extra_pEI, du[10], du[11], du[12], du[13], du[14])
end

"""
    whole_steps(interval_ms, dt, name) -> Int

How many integration steps make up `interval_ms`; an error (naming the
interval) if it is not a multiple of `dt`.
"""
function whole_steps(interval_ms::Real, dt::Real, name::AbstractString)
    steps = round(Int, interval_ms / dt)
    steps >= 1 && isapprox(steps * dt, interval_ms; rtol = 1e-6) ||
        throw(ArgumentError("$name ($interval_ms ms) must be a multiple of dt ($dt ms)"))
    return steps
end

"""
A network in the middle of a simulation: made by `start_network`, moved on
one integration step at a time by `step_network!`.

- `region_params`, `inputs`, `settings`: what is simulated.
- `states`: the 14 state variables of each region.
- `rate_history`: past excitatory rates of every region, one column per
  coupling step, used as a ring buffer long enough for the longest delay.
- `long_range_input`: the current long-range input to each region.
- `extra_κSEI`, `extra_η_0E`: added to each region's κSEI and η_0E (plasticity).
- `step`: integration steps done so far.
"""
mutable struct RunningNetwork
    const region_params::Vector{MassModelParameters}
    const inputs::NetworkInputs
    const settings::NetworkSettings
    const steps_per_coupling_update::Int
    const states::Vector{SVector{14,Float64}}
    const rate_history::Matrix{Float64}
    const long_range_input::Vector{Float64}
    const extra_κSEI::Vector{Float64}
    const extra_η_0E::Vector{Float64}
    const rng::Xoshiro
    step::Int
end

"""
    start_network(params, connectome, settings; weights, seed, start_states = nothing) -> RunningNetwork

A network at time 0. By default every region is at rest with random
Ornstein-Uhlenbeck inputs, as in the single-region simulations; with
`start_states` (one state vector per region) each region starts there, as if
its rate had been constant before. Arguments as in `simulate_network`.
"""
function start_network(params, connectome::Connectome, settings::NetworkSettings;
                       weights::AbstractMatrix = connectome.weights,
                       seed::Union{Nothing,Integer} = nothing,
                       start_states::Union{Nothing,Vector{SVector{14,Float64}}} = nothing)
    rng = seed === nothing ? Xoshiro() : Xoshiro(seed)
    n_regions = number_of_regions(connectome)
    region_params = params isa AbstractVector ? params : fill(params, n_regions)
    length(region_params) == n_regions ||
        throw(ArgumentError("$(length(region_params)) parameter sets for $n_regions regions"))

    steps_per_coupling_update = whole_steps(settings.coupling_step_ms, settings.dt, "coupling_step_ms")
    delays_ms = conduction_delays_ms(connectome, settings.conduction_velocity)
    inputs = network_inputs(weights, delays_ms, settings.coupling_step_ms)

    at_rest() = SVector{14,Float64}(0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, randn(rng), randn(rng))
    states = start_states === nothing ? [at_rest() for _ in 1:n_regions] : copy(start_states)
    rate_history = repeat(first.(states), 1, inputs.longest_delay_steps + 1)
    return RunningNetwork(region_params, inputs, settings, steps_per_coupling_update, states,
                          rate_history,
                          zeros(n_regions), zeros(n_regions), zeros(n_regions), rng, 0)
end

"""
Store the excitatory rates of now in the ring buffer and compute every
region's long-range input from the delayed rates.
"""
function update_long_range_input!(network::RunningNetwork)
    (; inputs, states, rate_history, long_range_input) = network
    history_length = size(rate_history, 2)
    coupling_update = network.step ÷ network.steps_per_coupling_update + 1
    now_column = mod1(coupling_update, history_length)
    for i in eachindex(states)
        rate_history[i, now_column] = states[i][1]      # rE
    end
    for i in eachindex(states)
        total = 0.0
        for (j, weight, delay) in zip(inputs.sources[i], inputs.weights[i], inputs.delay_steps[i])
            total += weight * rate_history[j, mod1(coupling_update - delay, history_length)]
        end
        long_range_input[i] = network.settings.global_coupling * total
    end
    return network
end

"""
    step_network!(network)

One Euler-Maruyama step of every region, updating the long-range input
first when it is due (every `coupling_step_ms`).
"""
function step_network!(network::RunningNetwork)
    (; region_params, settings, states, long_range_input, extra_κSEI, extra_η_0E, rng) = network
    network.step % network.steps_per_coupling_update == 0 && update_long_range_input!(network)
    dt = settings.dt
    for i in eachindex(states)
        u, params = states[i], region_params[i]
        noise = SVector{14,Float64}(0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
                                    params.σE * sqrt(dt) * randn(rng), params.σI * sqrt(dt) * randn(rng))
        states[i] = u + dt * region_drift(u, params, long_range_input[i], extra_κSEI[i], extra_η_0E[i], settings) + noise
    end
    network.step += 1
    return network
end

"""
    simulate_network(params, connectome, settings; weights, seed, mean_rate_E = nothing,
                     start_states = nothing) -> Matrix

Simulate the network and return the output signal (`mass_model_current`) of every region
(regions × samples) at `settings.sampling_rate`, after the buffer, filtered to
`[solver] output_band` (`filter_output!`). This is the same output the GA uses
for a single region.

`params` is either one `MassModelParameters` (the same for every region)
or a vector with one per region (see `regional_parameters`), and `weights`
the scaled connection weights (default: `connectome.weights`, see
`scale_weights`). With `seed`, the noise is reproducible. Returns NaNs if
the simulation blows up.

If `mean_rate_E` is a vector (one entry per region), it is filled with each
region's excitatory rate rE (per ms) averaged over the output samples.
`start_states` are the regions' states at time 0 (default: at rest).
"""
function simulate_network(params, connectome::Connectome, settings::NetworkSettings;
                          weights::AbstractMatrix = connectome.weights,
                          seed::Union{Nothing,Integer} = nothing,
                          mean_rate_E::Union{Nothing,AbstractVector} = nothing,
                          start_states = nothing)
    network = start_network(params, connectome, settings; weights, seed, start_states)
    n_regions = number_of_regions(connectome)
    steps_per_sample = whole_steps(1000 / settings.sampling_rate, settings.dt, "the sample interval")
    n_samples = round(Int, settings.duration_ms * settings.sampling_rate / 1000)
    output = Matrix{Float64}(undef, n_regions, n_samples)
    mean_rate_E === nothing || fill!(mean_rate_E, 0.0)

    for _ in 1:round(Int, settings.buffer_ms / settings.dt)
        step_network!(network)
    end
    for sample in 1:n_samples
        for _ in 1:steps_per_sample
            step_network!(network)
        end
        for i in 1:n_regions
            state = network.states[i]
            current = mass_model_current(state, network.region_params[i])
            if !isfinite(current)
                mean_rate_E === nothing || fill!(mean_rate_E, NaN)
                return fill(NaN, n_regions, n_samples)
            end
            output[i, sample] = current
            mean_rate_E === nothing || (mean_rate_E[i] += state[1] / n_samples)
        end
    end
    return filter_output!(output, settings.sampling_rate)
end
