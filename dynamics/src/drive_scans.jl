# One-drive bifurcation diagrams by brute force (all steady states and the
# attractors at many drive values), and how the burst statistics change as
# the drives are moved towards the Hopf and the noise is scaled.

"""
    one_parameter_sweep(params, drive, values) -> NamedTuple

All steady states and simulated attractors at each value of one drive
(`drive` = :E or :I; the other drive stays fitted), plus the Hopf and fold
points between grid values, located by bisection. Returns `drives`,
`steady_states`, `attractors` (one vector per value) and `bifurcations`
(each with `kind`, `drive` and `output`).
"""
function one_parameter_sweep(params, drive::Symbol, values::AbstractVector)
    at(value) = drive === :E ? with_drives(params, value, params.η_0I) :
                               with_drives(params, params.η_0E, value)
    steady = Vector{Vector{SteadyState}}(undef, length(values))
    attractors = Vector{Vector{Attractor}}(undef, length(values))
    Threads.@threads for k in eachindex(values)
        p = at(values[k])
        steady[k] = find_steady_states(p)
        attractors[k] = find_attractors(p, steady[k])
    end
    bifurcations = NamedTuple[]
    for k in 1:length(values)-1
        for b in bifurcations_between(at, values[k], values[k+1], steady[k], steady[k+1])
            push!(bifurcations, b)
        end
    end
    return (drives = collect(values), steady_states = steady, attractors, bifurcations)
end

"""
    stability_signature(steady_states) -> Vector

For each steady state (sorted by rE): its number of eigenvalues with
positive real part. A change between two drive values means a bifurcation
in between: a fold if the number of steady states changes, a Hopf if a
complex pair crosses.
"""
stability_signature(steady::Vector{SteadyState}) = [count(λ -> real(λ) > 0, ss.eigenvalues) for ss in steady]

"""
    bifurcations_between(at, low, high, steady_low, steady_high; tol = 1e-6)

Hopf and fold points between two drive values, found by bisection on the
stability signature. `at(value)` gives the parameters at a drive value.
"""
function bifurcations_between(at, low, high, steady_low, steady_high; tol = 1e-6)
    signature_low = stability_signature(steady_low)
    signature_low == stability_signature(steady_high) && return NamedTuple[]
    while high - low > tol
        middle = (low + high) / 2
        steady_middle = find_steady_states(at(middle))
        if stability_signature(steady_middle) == signature_low
            low, steady_low = middle, steady_middle
        else
            high, steady_high = middle, steady_middle
        end
    end
    p = at(high)
    if length(steady_low) != length(steady_high)
        # Fold: two steady states meet; report where the pair disappears.
        fewer, more = length(steady_low) < length(steady_high) ? (steady_low, steady_high) : (steady_high, steady_low)
        lost = [ss for ss in more if !any(s -> isapprox(s.state[1], ss.state[1]; rtol = 1e-2), fewer)]
        output = isempty(lost) ? NaN : skeleton_output(lost[1].state, p)
        return [(kind = :fold, drive = (low + high) / 2, output = output)]
    end
    # Same number of steady states: the one whose signature changed had a Hopf.
    changed = findfirst(k -> stability_signature(steady_low)[k] != stability_signature(steady_high)[k],
                        eachindex(steady_low))
    ss = steady_high[changed]
    crossing = argmin(abs.(real.(ss.eigenvalues)))
    kind = abs(imag(ss.eigenvalues[crossing])) > 1e-8 ? :hopf : :fold
    return [(kind = kind, drive = (low + high) / 2, output = skeleton_output(ss.state, p))]
end

"""
    nearest_hopf(params, grid, drives_E, drives_I) -> NamedTuple or nothing

The point of the drive grid nearest the fitted drives where the
oscillatory mode's damping changes sign (a Hopf), measured in noise
standard deviations. Returns `point` (drive_E, drive_I) and
`distance_in_sd`, or `nothing` if the grid holds no Hopf.
"""
function nearest_hopf(params, grid, drives_E, drives_I)
    spread = drive_noise_std(params)
    damping = mode_damping.(grid)
    best, best_distance = nothing, Inf
    for i in axes(grid, 1), j in axes(grid, 2), (di, dj) in ((1, 0), (0, 1))
        (i + di <= size(grid, 1) && j + dj <= size(grid, 2)) || continue
        a, b = damping[i, j], damping[i+di, j+dj]
        (isfinite(a) && isfinite(b) && sign(a) != sign(b)) || continue
        # linear interpolation to where the damping is 0
        t = a / (a - b)
        point = (drives_E[i] + t * (drives_E[i+di] - drives_E[i]),
                 drives_I[j] + t * (drives_I[j+dj] - drives_I[j]))
        distance = hypot((point[1] - params.η_0E) / spread.E, (point[2] - params.η_0I) / spread.I)
        distance < best_distance && ((best, best_distance) = (point, distance))
    end
    return best === nothing ? nothing : (point = best, distance_in_sd = best_distance)
end

"""
    towards_hopf_direction(params; step = 0.05) -> Vector

The direction in the drive plane, in noise-SD units (ΔηE / sdE, ΔηI / sdI),
in which the damping of the oscillatory mode falls fastest: straight
towards (and across) the Hopf curve. From central differences of the
damping, `step` noise SDs each way.
"""
function towards_hopf_direction(params; step::Real = 0.05)
    spread = drive_noise_std(params)
    damping(dE, dI) = fitted_steady_state(find_steady_states(with_drives(params,
        params.η_0E + dE * spread.E, params.η_0I + dI * spread.I))).mode_damping
    gradient = [damping(step, 0) - damping(-step, 0), damping(0, step) - damping(0, -step)] ./ (2step)
    return -gradient / norm(gradient)
end

"""
    burst_stats_scan(params, direction; offsets_in_sd, noise_scales, n_trials, duration, hmm_kwargs...)

Move the mean drives along `direction` (noise-SD units, e.g. from
`towards_hopf_direction`) by each of `offsets_in_sd`, and scale both noise
amplitudes by each of `noise_scales`; at every setting simulate `n_trials`
noisy trials of `duration` ms and run the HMM burst pipeline. Each row has
the noise scale, the offset, the drives, the damping of the oscillatory
mode there (1/s; negative = past the Hopf), and the mean and SD across
trials of burst duration, rate, power and fraction of time in bursts.
"""
function burst_stats_scan(params, direction; offsets_in_sd = -3:1.0:3, noise_scales = (0.5, 1.0, 2.0),
                          n_trials::Integer = 4, duration::Real = 60_000, seed::Integer = 1,
                          hmm_kwargs...)
    spread = drive_noise_std(params)
    rows = NamedTuple[]
    for noise_scale in noise_scales, offset in offsets_in_sd
        drive_E = params.η_0E + offset * direction[1] * spread.E
        drive_I = params.η_0I + offset * direction[2] * spread.I
        p = MassModelParameters(with_drives(params, drive_E, drive_I);
                                σE = noise_scale * params.σE, σI = noise_scale * params.σI)
        damping = fitted_steady_state(find_steady_states(p)).mode_damping
        trials = Vector{NoisyTrial}(undef, n_trials)
        Threads.@threads for k in 1:n_trials
            trials[k] = simulate_noisy_trial(p; duration, rng = Xoshiro(hash((seed, k))))
        end
        stats = try
            bursts_of_trials(trials; hmm_kwargs...)
        catch e
            @warn "HMM failed at offset $offset, noise × $noise_scale" exception = e
            nothing
        end
        mean_sd(x) = (finite = filter(isfinite, x); isempty(finite) ? (NaN, NaN) :
                      (mean(finite), length(finite) > 1 ? std(finite) : 0.0))
        nan_row = fill(NaN, n_trials)
        duration_ms = mean_sd(stats === nothing ? nan_row : stats.burst_dur)
        rate = mean_sd(stats === nothing ? nan_row : stats.burst_rate)
        power = mean_sd(stats === nothing ? nan_row : stats.burst_amp)
        fraction_in = mean_sd(stats === nothing ? nan_row : stats.burst_fo)
        push!(rows, (; noise_scale, offset, drive_E, drive_I, damping,
                     duration = duration_ms[1], duration_sd = duration_ms[2],
                     num_bursts = rate[1], num_bursts_sd = rate[2],
                     power = power[1], power_sd = power[2],
                     fraction = fraction_in[1], fraction_sd = fraction_in[2]))
        @info "burst scan" noise_scale offset damping duration_ms rate
    end
    return (; rows, noise_scales = collect(noise_scales))
end
