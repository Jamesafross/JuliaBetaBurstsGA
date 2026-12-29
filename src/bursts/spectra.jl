# Power spectra of the MEG and of the model's output, measured in the same way,
# and how wide their beta peak is. Used by scripts/meg/power_spectra.jl.

"""
    power_spectra(signals, fs; window_s = 4) -> (frequencies, powers)

Welch spectrum (Hann windows of `window_s` seconds, half overlapping) of every
row of `signals`: `powers` is rows × frequencies.
"""
function power_spectra(signals::AbstractMatrix, fs::Real; window_s::Real = 4)
    window = min(size(signals, 2), round(Int, window_s * fs))
    periodograms = map(eachrow(signals)) do signal
        welch_pgram(signal .- mean(signal), window, window ÷ 2; fs, window = hanning)
    end
    return collect(freq(first(periodograms))), permutedims(reduce(hcat, power.(periodograms)))
end

"""
    spectral_peak(frequencies, powers; band = (13, 30)) -> (frequency, width)

The highest peak of a spectrum inside `band` (Hz) and its full width at half its height, both
in Hz. The height is counted from 0, not from the background. Both are NaN if the power has no
peak inside the band (it is highest at an edge); only `width` is NaN if the power stays above half the
peak down to 4 Hz or up to 45 Hz, i.e. the peak does not stand out from the background.
"""
function spectral_peak(frequencies::AbstractVector, powers::AbstractVector; band = (13, 30))
    inside = findall(f -> band[1] <= f <= band[2], frequencies)
    peak = inside[argmax(powers[inside])]
    peak in (first(inside), last(inside)) && return (frequency = NaN, width = NaN)
    half = powers[peak] / 2
    below = findlast(<(half), @view powers[1:peak])
    above = findnext(<(half), powers, peak)
    (below === nothing || above === nothing || frequencies[below] < 4 || frequencies[above] > 45) &&
        return (frequency = frequencies[peak], width = NaN)
    crossing(out, in) = frequencies[out] + (half - powers[out]) / (powers[in] - powers[out]) * (frequencies[in] - frequencies[out])
    return (frequency = frequencies[peak], width = crossing(above, above - 1) - crossing(below, below + 1))
end

"""
    effective_bandwidth(frequencies, powers; band = (13, 30)) -> Float64

Over how many Hz the power inside `band` is spread: (ΣP)² / ΣP² × the frequency step. The whole
band's width for a flat spectrum, a few Hz for a sharp peak. It needs no peak, so every MEG
region has one, and noise with a small bandwidth has long bursts.
"""
function effective_bandwidth(frequencies::AbstractVector, powers::AbstractVector; band = (13, 30))
    inside = powers[band[1] .<= frequencies .<= band[2]]
    return sum(inside)^2 / sum(abs2, inside) * (frequencies[2] - frequencies[1])
end
