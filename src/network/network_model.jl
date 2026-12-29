# A network of neural mass models, one per brain region, coupled through the
# structural connectome with conduction delays.
#
# Every region runs the single-region model the GA fits
# (src/model/mass_model.jl), with its own noise, and by default the same
# parameters (see regional_heterogeneity.jl for regional differences), with
# two populations or three. Region i also receives a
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
- `buffer_ms`: simulated time discarded at the start, while the network settles. Anything the
  regions do together in that time looks like connectivity if it is left in the output.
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
    buffer_ms::Float64 = 30_000.0
    duration_ms::Float64 = 60_000.0
    sampling_rate::Float64 = 100.0
end

"""Copy of `settings` with some fields changed, e.g. `NetworkSettings(settings; global_coupling = 2.0)`."""
NetworkSettings(settings::NetworkSettings; changes...) =
    NetworkSettings(; (name => getfield(settings, name) for name in fieldnames(NetworkSettings))..., changes...)

"""
The connections of the network, as regions × regions matrices in which row
`i`, column `j` is the connection to region `i` from region `j`: its `weights`
and its `delay_steps`, the conduction delay in coupling steps (0 where there is
no connection).
"""
struct NetworkConnections
    weights::Matrix{Float64}
    delay_steps::Matrix{Int}
    longest_delay_steps::Int
end

"""
    network_connections(weights, delays_ms, coupling_step_ms) -> NetworkConnections

The connections from a weight matrix (row `i` = inputs to region `i`) and a
delay matrix (ms), with delays rounded to whole coupling steps.
"""
function network_connections(weights::AbstractMatrix, delays_ms::AbstractMatrix, coupling_step_ms::Real)
    size(weights) == size(delays_ms) ||
        throw(DimensionMismatch("weights are $(size(weights)), delays $(size(delays_ms))"))
    delay_steps = map(weights, delays_ms) do weight, delay_ms
        iszero(weight) ? 0 : round(Int, delay_ms / coupling_step_ms)
    end
    all(>=(0), delay_steps) || throw(ArgumentError("conduction delays must not be negative"))
    return NetworkConnections(weights, delay_steps, maximum(delay_steps))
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
The same with the third population S. S gets no long-range input of its own: like the rest of the
region it feels the input through its own E population.
"""
@inline function region_drift(u::SVector{27,Float64}, params, long_range_input::Float64,
                              extra_κSEI::Float64, extra_η_0E::Float64, settings::NetworkSettings)
    du = mass_model_drift(u, params)
    extra_pEE = params.αEE * settings.coupling_to_excitatory * long_range_input
    extra_pIE = params.αIE * settings.coupling_to_inhibitory * long_range_input
    extra_pEI = params.αEI * extra_κSEI * u[2]
    return du + SVector{27,Float64}(0, 0, extra_η_0E / params.τE, 0, extra_pEE, 0, extra_pIE, 0, extra_pEI, 0, 0, 0, 0, 0,
                                    0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0)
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
    parameter_columns(region_params) -> NamedTuple

The parameters of all regions as one vector per parameter (`κSEE[i]` is region
`i`'s), the layout the integration loop reads them in. S's parameters are only there if a region
has the third population.
"""
function parameter_columns(region_params::Vector{MassModelParameters})
    names = any(has_third_population, region_params) ? ALL_PARAMS : GA_PARAM_ORDER
    return NamedTuple(name => [getfield(params, name) for params in region_params] for name in names)
end

"""
Region `i`'s parameters from `parameter_columns`. Written out one by one when compiled, because
`map` over more than 32 columns makes each step many times slower.
"""
@generated function region_parameters(columns::NamedTuple{names}, i::Integer) where {names}
    values = [:(@inbounds columns[$k][i]) for k in eachindex(names)]
    return quote
        $(Expr(:meta, :inline))      # `@inline` in front of a @generated function does nothing
        NamedTuple{names}(($(values...),))
    end
end

"""
A network in the middle of a simulation: made by `start_network`, moved on
one integration step at a time by `step_network!`.

- `region_params`, `connections`, `settings`: what is simulated.
- `param_columns`: `region_params` as one vector per parameter.
- `states`: regions × state variables, 14 or, with the third population, 27 (columns in the
  order of `state_names`).
- `rate_history`: past excitatory rates, coupling steps × regions, a ring
  buffer long enough for the longest delay. Every value is stored twice, one
  buffer length apart, so that looking back from the second copy never has to
  wrap around.
- `long_range_input`: the current long-range input to each region.
- `extra_κSEI`, `extra_η_0E`: added to each region's κSEI and η_0E (plasticity).
- `noise_E`, `noise_I`, `noise_S`: the noise of the current step (`noise_S` is only drawn
  with the third population, so other networks get the same noise as before it existed).
- `step`: integration steps done so far.

The regions are kept in columns, not one state vector per region, so that the
processor can work on several regions at once.
"""
mutable struct RunningNetwork{Columns<:NamedTuple}
    const region_params::Vector{MassModelParameters}
    const param_columns::Columns
    const connections::NetworkConnections
    const settings::NetworkSettings
    const steps_per_coupling_update::Int
    const states::Matrix{Float64}
    const rate_history::Matrix{Float64}
    const long_range_input::Vector{Float64}
    const extra_κSEI::Vector{Float64}
    const extra_η_0E::Vector{Float64}
    const noise_E::Vector{Float64}
    const noise_I::Vector{Float64}
    const noise_S::Vector{Float64}
    const rng::Xoshiro
    step::Int
end

"""
    start_network(params, connectome, settings; weights, seed, start_states = nothing) -> RunningNetwork

A network at time 0. By default every region starts from its own random state
(`random_start_states`); with
`start_states` (regions × state variables) each region starts there, as if
its rate had been constant before. Arguments as in `simulate_network`.
"""
function start_network(params, connectome::Connectome, settings::NetworkSettings;
                       weights::AbstractMatrix = connectome.weights,
                       seed::Union{Nothing,Integer} = nothing,
                       start_states::Union{Nothing,Matrix{Float64}} = nothing)
    rng = seed === nothing ? Xoshiro() : Xoshiro(seed)
    n_regions = number_of_regions(connectome)
    region_params = params isa AbstractVector ? params : fill(params, n_regions)
    length(region_params) == n_regions ||
        throw(ArgumentError("$(length(region_params)) parameter sets for $n_regions regions"))

    steps_per_coupling_update = whole_steps(settings.coupling_step_ms, settings.dt, "coupling_step_ms")
    delays_ms = conduction_delays_ms(connectome, settings.conduction_velocity)
    connections = network_connections(weights, delays_ms, settings.coupling_step_ms)

    if start_states === nothing
        states = random_start_states(region_params, settings.dt, rng)
    else
        n_variables = maximum(number_of_states, region_params)
        size(start_states) == (n_regions, n_variables) ||
            throw(ArgumentError("start_states must be $n_regions regions × $n_variables state variables"))
        states = copy(start_states)
    end
    rate_history = repeat(states[:, 1]', 2 * (connections.longest_delay_steps + 1))
    return RunningNetwork(region_params, parameter_columns(region_params), connections, settings,
                          steps_per_coupling_update, states, rate_history,
                          (zeros(n_regions) for _ in 1:6)..., rng, 0)
end

"""
    random_start_states(region_params, dt, rng) -> Matrix

A different random state for every region (regions × state variables): each variable
is 0.5 to 1.5 times its mean in that region without coupling, and the noise inputs are
drawn as in the single-region simulations. If the regions all started from rest they would
ring together, which looks like connectivity until it has died away.
"""
function random_start_states(region_params::AbstractVector, dt::Real, rng::AbstractRNG)
    n_variables = maximum(number_of_states, region_params)
    settled = Dict(params => settled_state(params, dt, n_variables) for params in unique(region_params))
    states = reduce(vcat, [permutedims(settled[params]) for params in region_params])
    factors = 0.5 .+ rand(rng, size(states, 1), min(n_variables, 21))
    # the synapses from I to S start as far from their mean as those from I to I, and those
    # from S to I as those from S to E, so that nodes from before these had their own variables start as they always did;
    # the adaptation of E starts as far from its mean as E's rate
    states .*= n_variables == 27 ? hcat(factors, factors[:, 11:12], factors[:, 19:20], factors[:, [1, 1]]) : factors
    states[:, 13:14] .= randn(rng, size(states, 1), 2)
    n_variables == 27 && (states[:, 21] .= randn(rng, size(states, 1)))
    return states
end

"""
Mean state of one region without coupling, over the second half of 4 s started from rest
(always the same noise). At rest, all zeros, if the region blows up. Filled up with zeros to
`n_variables`, for a region without the third population in a network that has it.
"""
function settled_state(params, dt::Real, n_variables::Integer)
    _, states = run_mass_model_states(zeros(number_of_states(params)), dt, 4000.0, params; rng = Xoshiro(0))
    settled = vec(mean(view(states, size(states, 1) ÷ 2 + 1:size(states, 1), :); dims = 1))
    all(isfinite, settled) || return zeros(n_variables)
    return [settled; zeros(n_variables - length(settled))]
end

"""
Store the excitatory rates of now in the ring buffer and compute every
region's long-range input from the delayed rates.
"""
function update_long_range_input!(network::RunningNetwork)
    (; connections, states, rate_history, long_range_input) = network
    history_length = size(rate_history, 1) ÷ 2
    coupling_update = network.step ÷ network.steps_per_coupling_update
    now_row = coupling_update % history_length + 1
    for j in axes(states, 1)
        rate_history[now_row, j] = rate_history[now_row + history_length, j] = states[j, 1]      # rE
    end
    sum_delayed_rates!(long_range_input, rate_history, now_row + history_length, connections)
    long_range_input .*= network.settings.global_coupling
    return network
end

"""
Set `long_range_input[i]` to Σ_j weight_ij * rE_j(now - delay_ij), where `now`
is the row of the present in `rate_history` (more than the longest delay).
"""
function sum_delayed_rates!(long_range_input, rate_history, now::Integer, connections::NetworkConnections)
    (; weights, delay_steps) = connections
    fill!(long_range_input, 0.0)
    for j in axes(weights, 2)
        # in bounds: `start_network` makes the history as long as the longest delay
        @inbounds @simd ivdep for i in axes(weights, 1)
            long_range_input[i] += weights[i, j] * rate_history[now - delay_steps[i, j], j]
        end
    end
    return long_range_input
end

"""
    step_network!(network)

One Euler-Maruyama step of every region, updating the long-range input
first when it is due (every `coupling_step_ms`).
"""
function step_network!(network::RunningNetwork)
    (; param_columns, settings, noise_E, noise_I, noise_S, rng) = network
    network.step % network.steps_per_coupling_update == 0 && update_long_range_input!(network)
    for i in eachindex(noise_E, noise_I)
        noise_E[i], noise_I[i] = randn(rng), randn(rng)
    end
    if size(network.states, 2) == 27
        randn!(rng, noise_S)
        step_regions!(network.states, Val(27), param_columns, network.long_range_input, network.extra_κSEI,
                      network.extra_η_0E, noise_E, noise_I, noise_S, settings)
    else
        step_regions!(network.states, Val(14), param_columns, network.long_range_input, network.extra_κSEI,
                      network.extra_η_0E, noise_E, noise_I, noise_S, settings)
    end
    network.step += 1
    return network
end

"""
The Euler-Maruyama step itself, for all regions, compiled for each number of state variables `N`.
The regions do not depend on each other within a step, which `@simd ivdep` tells the compiler.
"""
function step_regions!(states, ::Val{N}, param_columns, long_range_input, extra_κSEI, extra_η_0E,
                       noise_E, noise_I, noise_S, settings::NetworkSettings) where {N}
    dt = settings.dt
    sqrt_dt = sqrt(dt)
    @inbounds @simd ivdep for i in axes(states, 1)
        u = SVector{N,Float64}(ntuple(variable -> @inbounds(states[i, variable]), Val(N)))
        params = region_parameters(param_columns, i)
        next = u + dt * region_drift(u, params, long_range_input[i], extra_κSEI[i], extra_η_0E[i], settings)
        Base.Cartesian.@nexprs 12 variable -> states[i, variable] = next[variable]
        states[i, 13] = next[13] + params.σE * sqrt_dt * noise_E[i]
        states[i, 14] = next[14] + params.σI * sqrt_dt * noise_I[i]
        if N == 27      # the third population
            Base.Cartesian.@nexprs 6 k -> states[i, 14 + k] = next[14 + k]
            states[i, 21] = next[21] + params.σS * sqrt_dt * noise_S[i]
            Base.Cartesian.@nexprs 6 k -> states[i, 21 + k] = next[21 + k]
        end
    end
    return states
end

"""The state of region `i`, in the order of `state_names`."""
region_state(network::RunningNetwork, i::Integer) = SVector{size(network.states, 2),Float64}(view(network.states, i, :))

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
`start_states` are the regions' states at time 0 (regions × state variables; default: random).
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
            state = region_state(network, i)
            current = mass_model_current(state, network.region_params[i])
            if !isfinite(current)
                mean_rate_E === nothing || fill!(mean_rate_E, NaN)
                return fill(NaN, n_regions, n_samples)
            end
            output[i, sample] = current
            mean_rate_E === nothing || (mean_rate_E[i] += state[1] / n_samples)
        end
    end
    filter_output!(output, settings.sampling_rate)
    starts_with_transient(output, settings.sampling_rate) &&
        println("WARNING: the network's output is much larger in its first second than at any later time, so its start-up may ",
                "not have died away. That looks like connectivity: raise [simulation] buffer_ms (now $(settings.buffer_ms))")
    return output
end

"""
    starts_with_transient(output, fs) -> Bool

Whether the first second of `output` (regions × time at `fs` Hz) is larger, averaged over
regions, than every later second by a fifth or more: the sign of a start-up that has not
died away. Always `false` for outputs under 20 s, too short to tell.
"""
function starts_with_transient(output::AbstractMatrix, fs::Real)
    second = round(Int, fs)
    n_seconds = size(output, 2) ÷ second
    n_seconds >= 20 || return false
    sizes = std(output; dims = 2)
    size_in(k) = mean(sqrt.(mean(abs2, view(output, :, (k - 1) * second + 1:k * second); dims = 2)) ./ sizes)
    return size_in(1) > 1.2 * maximum(size_in, 2:n_seconds)
end
