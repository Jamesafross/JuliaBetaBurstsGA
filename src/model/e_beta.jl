# How much the E population takes part in the beta rhythm.
#
# Each population of this model rings by itself at its own mean firing rate
# (the QIF mean-field resonance: with the synapses held fixed, the r-v
# eigenvalues are -Δ/(τ²π r) ± 2πr i). A GA fit can make beta from the I
# population alone, firing at about 20 Hz, while the E rate stays flat and
# the rhythm reaches the output only through the inhibitory current onto E.
# The fitness term `[fitness] e_beta_weight` penalises that. Per trial it
# compares how beta-heavy the E rate is with how beta-heavy the output is:
#
#     e_beta ratio = beta fraction of rE's power / beta fraction of the output's power
#
# About 1 or more when E oscillates with the rhythm, close to 0 when E only
# drifts with the slow noise.
#
# The ratio alone misses a node whose E and output are equally poor in beta, such
# as one that runs at 70 Hz: the bursts are measured after the output is
# filtered to 1-48 Hz ([solver] output_band), so nothing else sees that rhythm
# either. With `[fitness] beta_share_target` above 0 the output itself must have
# its main rhythm in beta too: a trial counts with the smaller of the ratio and
# `beta_rhythm_share` / target (`beta_rhythm_score`). Both are measured before the filter.

"""
Frequency range (Hz) whose power counts as the whole spectrum in
`band_power_fraction`, cut at half the sampling rate.
"""
const E_BETA_TOTAL_BAND = (1.0, 100.0)

"""
    band_power_fraction(signal, fs, band) -> Float64

The fraction of the power of `signal` (sampled at `fs` Hz, mean removed)
that lies in `band` (Hz), out of the power in `E_BETA_TOTAL_BAND`. Welch
periodogram with 2 s windows overlapping by half. NaN if the signal has no
power in the total band.
"""
function band_power_fraction(signal::AbstractVector{<:Real}, fs::Real, band)
    window = min(length(signal), round(Int, 2 * fs))
    periodogram = welch_pgram(signal .- mean(signal), window, window ÷ 2; fs)
    frequencies, powers = freq(periodogram), power(periodogram)
    low, high = E_BETA_TOTAL_BAND[1], min(E_BETA_TOTAL_BAND[2], fs / 2)
    total = sum(powers[low .<= frequencies .<= high])
    total > 0 || return NaN
    return sum(powers[band[1] .<= frequencies .<= band[2]]) / total
end

"""
    e_beta_ratio(rate_E, output, fs, band) -> Float64

How beta-heavy the E firing rate `rate_E` is compared with the `output`
signal (both sampled at `fs` Hz): the ratio of their `band_power_fraction`s.
NaN if either has no power.
"""
e_beta_ratio(rate_E::AbstractVector{<:Real}, output::AbstractVector{<:Real}, fs::Real, band) =
    band_power_fraction(rate_E, fs, band) / band_power_fraction(output, fs, band)

"""
    beta_rhythm_share(signal, fs, band) -> Float64

The power of `signal` (sampled at `fs` Hz) in `band`, out of all its power
from the lower end of `band` up to half the sampling rate: near 1 when its main
rhythm is beta, near 0 when it is faster. Slower activity does not count. Give it
the unfiltered signal. NaN if it has no power there.
"""
function beta_rhythm_share(signal::AbstractVector{<:Real}, fs::Real, band)
    window = min(length(signal), round(Int, 2 * fs))
    periodogram = welch_pgram(signal .- mean(signal), window, window ÷ 2; fs)
    frequencies, powers = freq(periodogram), power(periodogram)
    total = sum(powers[frequencies .>= band[1]])
    total > 0 || return NaN
    return sum(powers[band[1] .<= frequencies .<= band[2]]) / total
end

"""
    beta_rhythm_score(rate_E, output, fs, band; beta_share_target = 0.0) -> Float64

What a trial counts with in the E-beta term: its `e_beta_ratio` or, if smaller,
the output's `beta_rhythm_share` divided by `beta_share_target` (0: only the ratio).
"""
function beta_rhythm_score(rate_E::AbstractVector{<:Real}, output::AbstractVector{<:Real}, fs::Real, band;
                           beta_share_target::Real = 0.0)
    ratio = e_beta_ratio(rate_E, output, fs, band)
    return beta_share_target > 0 ? min(ratio, beta_rhythm_share(output, fs, band) / beta_share_target) : ratio
end

"""
    e_beta_term(ratios) -> Float64

The E-beta fitness term before its weight: the mean over trials of
`max(0, 1 - ratio)`, with each trial's `beta_rhythm_score` as the ratio. 0 when
E is at least as beta-heavy as the output (and the output's main rhythm is beta, if
that is asked for) in every trial, 1 when there is no beta at all. Trials
with a NaN ratio count as 1.
"""
e_beta_term(ratios::AbstractVector{<:Real}) =
    isempty(ratios) ? 1.0 : mean(isfinite(ratio) ? max(0.0, 1 - ratio) : 1.0 for ratio in ratios)
