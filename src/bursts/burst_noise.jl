# Is a burst method finding more than chance? Noise with the same spectrum as a
# recording, and how well a statistic repeats over the regions
# (scripts/meg/compare_burst_methods.jl, scripts/meg/threshold_levels.jl). Also the excess
# of the burst statistics over that noise, which the fitness can use in place of, or next
# to, the raw statistics ([fitness] stats = ["duration_excess", ...]).

"""
    phase_shuffled(signals, rng) -> Matrix

Noise with the same spectrum as each row of `signals`: every frequency keeps
its amplitude and gets a random phase, so no bursts are left except by chance.
"""
function phase_shuffled(signals::AbstractMatrix, rng::AbstractRNG)
    n = size(signals, 2)
    shuffled = similar(signals, Float64)
    for row in axes(signals, 1)
        spectrum = DSP.rfft(signals[row, :])
        phases = cis.(2π .* rand(rng, length(spectrum)))
        phases[1] = 1                      # the mean stays real, and so does the highest frequency
        iseven(n) && (phases[end] = 1)
        shuffled[row, :] = DSP.irfft(spectrum .* phases, n)
    end
    return shuffled
end

"""Rank correlation of two sets of values over the regions where both are finite (NaN with fewer than 3)."""
function region_correlation(a, b)
    usable = isfinite.(a) .& isfinite.(b)
    return count(usable) < 3 ? NaN : corspearman(a[usable], b[usable])
end

"""
    excess_over_noise(stats, data, fs, burst_options, n_surrogates; threaded = true, seed_offset = 0) -> NamedTuple

How much burstier each row of `data` is than its own spectrum predicts: each
statistic in `stats` (the `burst_stats` of `data`) minus its mean over
`n_surrogates` phase-shuffled copies of that row (`phase_shuffled`), measured with the
same `burst_options`, so every copy gets its own threshold. The fields are named as in
`EXCESS_STAT_SUFFIXES`. For Gaussian noise of any spectrum the excess is 0 on average.

The rows are resampled to the burst method's rate before shuffling, which
gives the same noise as shuffling first and is faster. Row `r` always gets the same phases
for the same `seed_offset + r`, so a trial's noise does not depend on the
batch it is run in and is shared by all phenotypes. A row without a
statistic (`NaN`), or that could not be analysed, has no excess (`NaN`).
"""
function excess_over_noise(stats, data::AbstractMatrix, fs::Real, burst_options::NamedTuple, n_surrogates::Integer;
                           threaded::Bool = true, seed_offset::Integer = 0)
    new_fs = burst_sampling_rate(burst_options)
    names = keys(BURST_STAT_SUFFIXES)
    noise_means = fill(NaN, size(data, 1), length(names))
    function measure_noise(row)
        rng = Xoshiro(hash(("burst noise", seed_offset + row)))
        resampled = permutedims(resample_signal(view(data, row, :), fs, new_fs))
        noise = reduce(vcat, [phase_shuffled(resampled, rng) for _ in 1:n_surrogates])
        noise_stats = burst_stats(noise, new_fs, burst_options; threaded = false)
        for (column, name) in enumerate(names)
            found = filter(isfinite, getproperty(noise_stats, name))
            isempty(found) || (noise_means[row, column] = mean(found))
        end
    end
    usable = findall(.!stats.failed)
    if threaded && Threads.nthreads() > 1
        Threads.@threads for row in usable
            measure_noise(row)
        end
    else
        foreach(measure_noise, usable)
    end
    return NamedTuple{excess_name.(names)}(
        ntuple(column -> getproperty(stats, names[column]) .- noise_means[:, column], length(names)))
end
