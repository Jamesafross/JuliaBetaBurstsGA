# Is a burst method finding more than chance? Noise with the same spectrum as a
# recording, and how well a statistic repeats over the regions
# (scripts/compare_burst_methods.jl, scripts/threshold_levels.jl).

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
