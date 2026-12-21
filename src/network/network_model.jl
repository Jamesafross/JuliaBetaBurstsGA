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
    region_drift(u, params, long_range_input, settings) -> SVector

Time derivative of one region's state: the single-region model plus the
long-range input on its excitatory (pEE) and inhibitory (pIE) synapses.
"""
@inline function region_drift(u::SVector{14,Float64}, params, long_range_input::Float64,
                              settings::NetworkSettings)
    du = mass_model_drift(u, params)
    extra_pEE = params.αEE * settings.coupling_to_excitatory * long_range_input
    extra_pIE = params.αIE * settings.coupling_to_inhibitory * long_range_input
    return SVector{14,Float64}(du[1], du[2], du[3], du[4],
                               du[5] + extra_pEE, du[6], du[7] + extra_pIE, du[8],
                               du[9], du[10], du[11], du[12], du[13], du[14])
end

"""
    simulate_network(params, connectome, settings; weights, seed) -> Matrix

Simulate the network and return the output signal (`mass_model_current`) of every region
(regions × samples) at `settings.sampling_rate`, after the buffer. This is
the same output the GA uses for a single region.

`params` is either one `MassModelParameters` (the same for every region)
or a vector with one per region (see `regional_parameters`), and `weights`
the scaled connection weights (default: `connectome.weights`, see
`scale_weights`). With `seed`, the noise is reproducible. Returns NaNs if
the simulation blows up.
"""
function simulate_network(params, connectome::Connectome, settings::NetworkSettings;
                          weights::AbstractMatrix = connectome.weights,
                          seed::Union{Nothing,Integer} = nothing)
    rng = seed === nothing ? Xoshiro() : Xoshiro(seed)
    n_regions = number_of_regions(connectome)
    region_params = params isa AbstractVector ? params : fill(params, n_regions)
    length(region_params) == n_regions ||
        throw(ArgumentError("$(length(region_params)) parameter sets for $n_regions regions"))
    dt = settings.dt

    steps_per_coupling_update = round(Int, settings.coupling_step_ms / dt)
    steps_per_sample = round(Int, 1000 / settings.sampling_rate / dt)
    for (name, steps, interval) in (("coupling_step_ms", steps_per_coupling_update, settings.coupling_step_ms),
                                    ("the sample interval", steps_per_sample, 1000 / settings.sampling_rate))
        steps >= 1 && isapprox(steps * dt, interval; rtol = 1e-6) ||
            throw(ArgumentError("$name ($interval ms) must be a multiple of dt ($dt ms)"))
    end
    buffer_steps = round(Int, settings.buffer_ms / dt)
    n_samples = round(Int, settings.duration_ms * settings.sampling_rate / 1000)
    total_steps = buffer_steps + n_samples * steps_per_sample

    delays_ms = conduction_delays_ms(connectome, settings.conduction_velocity)
    inputs = network_inputs(weights, delays_ms, settings.coupling_step_ms)

    # Past excitatory rates of every region, one column per coupling step,
    # used as a ring buffer long enough for the longest delay.
    history_length = inputs.longest_delay_steps + 1
    rate_history = zeros(n_regions, history_length)

    # Every region starts at rest with random Ornstein-Uhlenbeck inputs,
    # as in the single-region simulations.
    states = Vector{SVector{14,Float64}}(undef, n_regions)
    for i in 1:n_regions
        u0 = zeros(14)
        u0[13], u0[14] = randn(rng), randn(rng)
        states[i] = SVector{14,Float64}(u0)
    end

    long_range_input = zeros(n_regions)
    output = Matrix{Float64}(undef, n_regions, n_samples)
    noise_E = [p.σE * sqrt(dt) for p in region_params]
    noise_I = [p.σI * sqrt(dt) for p in region_params]
    coupling_update = 0

    for step in 1:total_steps
        if (step - 1) % steps_per_coupling_update == 0
            coupling_update += 1
            now_column = mod1(coupling_update, history_length)
            for i in 1:n_regions
                rate_history[i, now_column] = states[i][1]      # rE
            end
            for i in 1:n_regions
                total = 0.0
                for (j, weight, delay) in zip(inputs.sources[i], inputs.weights[i], inputs.delay_steps[i])
                    total += weight * rate_history[j, mod1(coupling_update - delay, history_length)]
                end
                long_range_input[i] = settings.global_coupling * total
            end
        end

        for i in 1:n_regions
            u = states[i]
            noise = SVector{14,Float64}(0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
                                        noise_E[i] * randn(rng), noise_I[i] * randn(rng))
            states[i] = u + dt * region_drift(u, region_params[i], long_range_input[i], settings) + noise
        end

        if step > buffer_steps && (step - buffer_steps) % steps_per_sample == 0
            sample = (step - buffer_steps) ÷ steps_per_sample
            for i in 1:n_regions
                current = mass_model_current(states[i], region_params[i])
                isfinite(current) || return fill(NaN, n_regions, n_samples)
                output[i, sample] = current
            end
        end
    end
    return output
end
