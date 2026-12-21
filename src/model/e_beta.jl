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
    e_beta_term(ratios) -> Float64

The E-beta fitness term before its weight: the mean over trials of
`max(0, 1 - ratio)`. 0 when E is at least as beta-heavy as the output in
every trial, 1 when E has no beta at all. Trials with a NaN ratio count as 1.
"""
e_beta_term(ratios::AbstractVector{<:Real}) =
    isempty(ratios) ? 1.0 : mean(isfinite(ratio) ? max(0.0, 1 - ratio) : 1.0 for ratio in ratios)
