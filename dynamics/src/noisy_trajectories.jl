# The noisy model, recorded in full so that its path can be drawn on top of
# the deterministic picture: the 12 skeleton variables, the two noise inputs
# (so the effective drives η + x), and the output signal the HMM sees.

"""
A recorded noisy trial, sampled every `1000 / sampling_rate` ms.

- `sampling_rate`: Hz
- `times`: ms
- `states`: 12 × time, the skeleton variables
- `drive_E`, `drive_I`: effective drives η_0E + xE and η_0I + xI
- `output`: summed synaptic current (what the GA's HMM pipeline analyses)
"""
struct NoisyTrial
    sampling_rate::Float64
    times::Vector{Float64}
    states::Matrix{Float64}
    drive_E::Vector{Float64}
    drive_I::Vector{Float64}
    output::Vector{Float64}
end

"""
    simulate_noisy_trial(params; duration, sampling_rate = 500, dt = 0.01,
                         buffer = 2000, rng) -> NoisyTrial

Euler-Maruyama simulation of the full model, exactly as in
`run_mass_model` (same drift, same noise, rest as the starting state, the
first `buffer` ms dropped), but keeping every variable at `sampling_rate` Hz.
Keep the rate well above the model's fastest oscillation: values are picked
out, not averaged, so anything above half the rate would alias (a 78 Hz
rhythm sampled at 100 Hz looks like 22 Hz). The HMM pipeline filters it
down to 100 Hz properly.
"""
function simulate_noisy_trial(params; duration::Real, sampling_rate::Real = 500,
                              dt::Real = 0.01, buffer::Real = 2000,
                              rng::AbstractRNG = Random.default_rng())
    steps_per_sample = round(Int, 1000 / sampling_rate / dt)
    n_buffer = round(Int, buffer / dt)
    n_samples = round(Int, duration * sampling_rate / 1000)
    noise_E, noise_I = params.σE * sqrt(dt), params.σI * sqrt(dt)
    u = SVector{14,Float64}(zeros(12)..., randn(rng), randn(rng))
    u = euler_maruyama_steps(u, params, dt, n_buffer, noise_E, noise_I, rng)
    states = zeros(12, n_samples)
    drive_E, drive_I, output = zeros(n_samples), zeros(n_samples), zeros(n_samples)
    for k in 1:n_samples
        u = euler_maruyama_steps(u, params, dt, steps_per_sample, noise_E, noise_I, rng)
        states[:, k] .= u[1:12]
        drive_E[k] = params.η_0E + u[13]
        drive_I[k] = params.η_0I + u[14]
        output[k] = mass_model_current(u, params)
    end
    times = collect(1:n_samples) .* (1000 / sampling_rate)
    return NoisyTrial(sampling_rate, times, states, drive_E, drive_I, output)
end

"""
    euler_maruyama_steps(u, params, dt, n_steps, noise_E, noise_I, rng) -> SVector{14}

Advance the full noisy model `n_steps` Euler-Maruyama steps from `u`, the
same update as in `run_mass_model`.
"""
function euler_maruyama_steps(u::SVector{14,Float64}, params, dt, n_steps, noise_E, noise_I, rng)
    for _ in 1:n_steps
        noise = SVector{14,Float64}(0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
                                    noise_E * randn(rng), noise_I * randn(rng))
        u = u + dt * mass_model_drift(u, params) + noise
    end
    return u
end

"""
    bursts_of_trials(trials; hmm_kwargs...) -> NamedTuple

Run the GA's HMM burst pipeline (`HMMMAR.hmm_burst_detect_and_stats`) on
the output of each trial, at the trials' own sampling rate; HMMMAR filters
and downsamples it to `new_fs` (100 Hz by default), as it does for the MEG.
Its `burst_mask` (trials × time) is at that lower rate: use
`downsample_trial` to line the recorded states up with it.
"""
function bursts_of_trials(trials::Vector{NoisyTrial}; hmm_kwargs...)
    data = permutedims(reduce(hcat, [t.output for t in trials]))
    return hmm_burst_detect_and_stats(data, trials[1].sampling_rate; verbose = false, hmm_kwargs...)
end

"""
    downsample_trial(trial, new_rate) -> NoisyTrial

The trial at a lower rate, each new sample the mean of the samples in its
window (states, drives, output), so it lines up sample by sample with the
HMM's burst mask. `new_rate` must divide the trial's rate.
"""
function downsample_trial(trial::NoisyTrial, new_rate::Real)
    factor = round(Int, trial.sampling_rate / new_rate)
    factor * new_rate ≈ trial.sampling_rate || throw(ArgumentError("$new_rate Hz does not divide $(trial.sampling_rate) Hz"))
    n = length(trial.times) ÷ factor
    block(k) = ((k - 1) * factor + 1):(k * factor)
    block_mean(x) = [mean(view(x, block(k))) for k in 1:n]
    states = reduce(hcat, [vec(mean(view(trial.states, :, block(k)); dims = 2)) for k in 1:n])
    return NoisyTrial(Float64(new_rate), [trial.times[k * factor] for k in 1:n], states,
                      block_mean(trial.drive_E), block_mean(trial.drive_I), block_mean(trial.output))
end

"""
    burst_probability_map(drives_E, drives_I, burst_mask, edges_E, edges_I) -> Matrix

The fraction of samples that are in a burst, for samples whose effective
drive falls in each (edges_E, edges_I) bin; NaN for bins with fewer than
20 samples.
"""
function burst_probability_map(drives_E, drives_I, burst_mask, edges_E, edges_I)
    n_E, n_I = length(edges_E) - 1, length(edges_I) - 1
    in_burst, total = zeros(n_E, n_I), zeros(n_E, n_I)
    for k in eachindex(drives_E)
        i = searchsortedlast(edges_E, drives_E[k])
        j = searchsortedlast(edges_I, drives_I[k])
        (1 <= i <= n_E && 1 <= j <= n_I) || continue
        total[i, j] += 1
        in_burst[i, j] += burst_mask[k]
    end
    return [total[i, j] >= 20 ? in_burst[i, j] / total[i, j] : NaN for i in 1:n_E, j in 1:n_I]
end

"""
    distance_from_steady_state(states, steady_state) -> Vector{Float64}

How far the noisy path is from the steady state at each sample: the
Euclidean distance in the 12 variables, each scaled by its own spread along
the path so that no single variable dominates.
"""
function distance_from_steady_state(states::AbstractMatrix, steady_state::AbstractVector)
    spread = vec(std(states; dims = 2))
    spread[spread .== 0] .= 1
    return vec(sqrt.(sum(((states .- steady_state) ./ spread) .^ 2; dims = 1)))
end

"""
    trailing_mean(x, n) -> Vector

Mean of `x` over the current and previous `n - 1` samples (fewer at the
start): what the model has been driven by just before each moment.
"""
function trailing_mean(x::AbstractVector, n::Integer)
    return [mean(view(x, max(1, k - n + 1):k)) for k in eachindex(x)]
end
