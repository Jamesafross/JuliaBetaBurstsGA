"""
Burst detection by amplitude threshold: take the beta amplitude of a signal
over time (its envelope) and call the stretches where it is above a
threshold bursts.

The defaults follow Pauls et al. (2022), NeuroImage 257:119308, who applied
the method of Tinkhauser et al. (2017), Brain 140:2968-2981, to resting MEG:
Morlet wavelet amplitude, threshold at the 75th percentile of each signal,
bursts of at least 100 ms. One step differs: they averaged the wavelets over
2-3 Hz around each person's beta peak, picked by eye, while the default here
is the whole band (`peak_halfwidth = 3` gives a band around the peak).

The main function is [`detect_bursts`](@ref). The steps it is made of
([`resample_signal`](@ref), [`wavelet_envelope`](@ref) or [`band_envelope`](@ref),
[`envelope_threshold`](@ref), [`find_bursts`](@ref),
[`burst_statistics`](@ref)) can be used on their own.

The module needs only DSP.jl and Statistics.
"""
module ThresholdBursts

using DSP: Bandpass, Butterworth, digitalfilter, fft, filtfilt, freq, hilbert, ifft, nextfastfft, power,
           resample, welch_pgram
using Statistics: mean, median, quantile, std

export detect_bursts, resample_signal, wavelet_envelope, beta_peak, band_envelope, envelope_threshold, find_bursts, burst_statistics

"""
    resample_signal(signal, fs, new_fs) -> Vector{Float64}

`signal` with its mean removed, resampled from `fs` to `new_fs` Hz with an
anti-aliasing filter. The mean goes first because the filter would turn a
constant offset into a step at both ends of the recording.
"""
function resample_signal(signal::AbstractVector{<:Real}, fs::Real, new_fs::Real)
    centred = Float64.(signal) .- mean(signal)
    fs == new_fs && return centred
    return resample(centred, rationalize(new_fs / fs; tol = 1e-12))
end

"""
    wavelet_envelope(signal, fs; band = (13, 30)) -> Vector{Float64}

Amplitude of `signal` in `band` (Hz) over time: the mean of the amplitudes
from complex Morlet wavelets at every 1 Hz in the band, with `f / 2` cycles
at frequency `f` (Pauls et al. 2022).

With `f / 2` cycles every wavelet has the same width in time (SD 80 ms) and
in frequency (SD 2 Hz). A sine at `f` gives its amplitude at the wavelet for `f`
and less at the others, so the mean is below the amplitude of a rhythm that
fills only part of the band.
"""
function wavelet_envelope(signal::AbstractVector{<:Real}, fs::Real; band = (13, 30))
    0 < band[1] <= band[2] < fs / 2 || throw(ArgumentError(
        "band must be (low, high) with 0 < low <= high < fs / 2 = $(fs / 2) Hz, got $band"))
    n_samples = length(signal)
    # The wavelets are applied in the frequency domain. Zeros after the end keep the
    # start of the recording from leaking into its end (0.5 s is 6 SDs of the wavelets).
    n_padded = nextfastfft(n_samples + ceil(Int, 0.5 * fs))
    spectrum = fft([Float64.(signal); zeros(n_padded - n_samples)])
    frequencies = [(k <= n_padded ÷ 2 ? k : k - n_padded) * fs / n_padded for k in 0:(n_padded - 1)]
    centres = band[1]:1:band[2]
    envelope = zeros(n_samples)
    for centre in centres
        n_cycles = centre / 2
        width = centre / n_cycles                 # SD of the wavelet in frequency (Hz)
        # positive frequencies only, doubled, so that the modulus is the amplitude
        gain = [f > 0 ? 2 * exp(-(f - centre)^2 / (2 * width^2)) : 0.0 for f in frequencies]
        envelope .+= abs.(view(ifft(spectrum .* gain), 1:n_samples))
    end
    return envelope ./ length(centres)
end

"""
    beta_peak(signal, fs; band = (13, 30)) -> Float64

Frequency (Hz) in `band` where the power spectrum of `signal` stands out most
from its 1/f background (a straight line fitted to log power against log
frequency over 5-45 Hz). It always gives a frequency, also for a spectrum
without a clear peak, where it is arbitrary.
"""
function beta_peak(signal::AbstractVector{<:Real}, fs::Real; band = (13, 30))
    fs > 90 || throw(ArgumentError("beta_peak needs a sampling rate above 90 Hz, got $fs"))
    n_window = min(length(signal), round(Int, 2 * fs))      # 2 s: a resolution of 0.5 Hz
    spectrum = welch_pgram(Float64.(signal), n_window; fs)
    fitted = 5 .<= freq(spectrum) .<= 45
    frequencies, log_power = freq(spectrum)[fitted], log.(power(spectrum)[fitted])
    line = [ones(length(frequencies)) log.(frequencies)]
    above_line = log_power .- line * (line \ log_power)
    in_band = findall(f -> band[1] <= f <= band[2], frequencies)
    return frequencies[in_band[argmax(above_line[in_band])]]
end

"""
    band_envelope(signal, fs; band = (13, 30), filter_order = 4) -> Vector{Float64}

Amplitude envelope of `signal` in `band` (Hz): Butterworth band-pass filter
run forwards and backwards (so bursts are not shifted in time), then the
modulus of the analytic (Hilbert) signal.
"""
function band_envelope(signal::AbstractVector{<:Real}, fs::Real; band = (13, 30), filter_order::Integer = 4)
    0 < band[1] < band[2] < fs / 2 || throw(ArgumentError(
        "band must be (low, high) with 0 < low < high < fs / 2 = $(fs / 2) Hz, got $band"))
    bandpass = digitalfilter(Bandpass(band[1], band[2]), Butterworth(filter_order); fs)
    return abs.(hilbert(filtfilt(bandpass, Float64.(signal))))
end

"""
    envelope_threshold(envelope; rule = :percentile, percentile = 75, median_multiple = 1.5) -> Float64

The amplitude above which the envelope counts as a burst:

- `rule = :percentile`: the `percentile`-th percentile of the envelope. The
  same share of every recording is then above threshold (25% for the 75th),
  whatever the signal looks like, so a recording can not have few or no bursts.
- `rule = :median`: `median_multiple` × the median of the envelope. The
  share above threshold depends on how bursty the signal is, and a rhythm of
  constant amplitude has no bursts.

For Gaussian noise the 75th percentile is 1.41 × the median.
"""
function envelope_threshold(envelope::AbstractVector{<:Real}; rule::Symbol = :percentile,
                            percentile::Real = 75, median_multiple::Real = 1.5)
    if rule === :percentile
        0 < percentile < 100 || throw(ArgumentError("percentile must be between 0 and 100, got $percentile"))
        return quantile(envelope, percentile / 100)
    elseif rule === :median
        median_multiple > 0 || throw(ArgumentError("median_multiple must be above 0, got $median_multiple"))
        return median_multiple * median(envelope)
    end
    throw(ArgumentError("rule must be :percentile or :median, got $(repr(rule))"))
end

"""
    find_bursts(envelope, threshold, fs; min_duration_ms = 100, merge_gap_ms = 0) -> Vector{UnitRange{Int}}

The bursts, as ranges of samples: every stretch where `envelope` is above
`threshold`. Bursts separated by a dip of at most `merge_gap_ms` are joined
first (0: never), then bursts shorter than `min_duration_ms` are dropped.
"""
function find_bursts(envelope::AbstractVector{<:Real}, threshold::Real, fs::Real;
                     min_duration_ms::Real = 100, merge_gap_ms::Real = 0)
    bursts = UnitRange{Int}[]
    burst_start = 0     # 0: not inside a burst
    for i in eachindex(envelope)
        above = envelope[i] > threshold
        if above && burst_start == 0
            burst_start = i
        elseif !above && burst_start > 0
            push!(bursts, burst_start:(i - 1))
            burst_start = 0
        end
    end
    burst_start > 0 && push!(bursts, burst_start:lastindex(envelope))

    samples_to_ms(n) = 1000 * n / fs
    merged = UnitRange{Int}[]
    for burst in bursts
        if !isempty(merged) && samples_to_ms(first(burst) - last(merged[end]) - 1) <= merge_gap_ms
            merged[end] = first(merged[end]):last(burst)
        else
            push!(merged, burst)
        end
    end
    return filter(burst -> samples_to_ms(length(burst)) >= min_duration_ms, merged)
end

"""
    burst_statistics(bursts, envelope, fs) -> NamedTuple

Summary of the `bursts` of one recording:

- `duration`: mean burst duration (ms);
- `amplitude`: mean over bursts of the peak envelope;
- `rate`: bursts per second;
- `interval`: mean time from the end of one burst to the start of the next (ms);
- `fraction_bursting`: share of the recording spent in bursts.

Bursts cut off by the start or end of the recording count in the rate and
the fraction, but not in the duration and amplitude, which are not known for
them. A statistic with nothing to average is `NaN`; without bursts the rate
is 0.
"""
function burst_statistics(bursts::AbstractVector{<:UnitRange}, envelope::AbstractVector{<:Real}, fs::Real)
    n_samples = length(envelope)
    whole = filter(burst -> first(burst) > 1 && last(burst) < n_samples, bursts)
    gaps = [first(bursts[b + 1]) - last(bursts[b]) - 1 for b in 1:(length(bursts) - 1)]
    mean_or_nan(values) = isempty(values) ? NaN : Float64(mean(values))
    return (duration          = mean_or_nan(length.(whole)) * 1000 / fs,
            amplitude         = mean_or_nan([maximum(view(envelope, burst)) for burst in whole]),
            rate              = length(bursts) * fs / n_samples,
            interval          = mean_or_nan(gaps) * 1000 / fs,
            fraction_bursting = sum(length, bursts; init = 0) / n_samples)
end

"""Why a signal cannot be analysed (NaN/Inf values, or constant), or `""` if it is fine."""
function signal_problem(signal::AbstractVector{<:Real})
    all(isfinite, signal) || return "data contain NaN or Inf values"
    all(==(first(signal)), signal) && return "data are constant"
    return ""
end

"""
    detect_bursts(signal::AbstractVector, fs; kwargs...) -> NamedTuple

Find the bursts of one recording sampled at `fs` Hz:

1. resample to `new_fs` Hz and scale to unit standard deviation, so the
   amplitudes of recordings in different units can be compared;
2. take the amplitude in `band` over time;
3. set the threshold from this recording's own envelope;
4. join bursts separated by short gaps and drop short bursts.

Returns the statistics of [`burst_statistics`](@ref) and `bursts` (sample
ranges at `new_fs`), `envelope`, `threshold` and `fs` (= `new_fs`).

| keyword           | default       | meaning                                             |
|-------------------|---------------|-----------------------------------------------------|
| `new_fs`          | 100           | rate the analysis runs at (Hz)                      |
| `band`            | (13, 30)      | frequency band (Hz)                                 |
| `envelope`        | `:wavelet`    | `:wavelet` ([`wavelet_envelope`](@ref)) or `:hilbert` ([`band_envelope`](@ref)) |
| `peak_halfwidth`  | 0             | above 0: use only this many Hz either side of the signal's own [`beta_peak`](@ref) in `band` |
| `rule`            | `:percentile` | `:percentile` or `:median`, see [`envelope_threshold`](@ref) |
| `percentile`      | 75            | threshold with `rule = :percentile`                 |
| `median_multiple` | 1.5           | threshold with `rule = :median`                     |
| `min_duration_ms` | 100           | shorter bursts are dropped (100 ms: 2 cycles at 20 Hz) |
| `merge_gap_ms`    | 0             | bursts this close together are joined (0: never)    |
| `filter_order`    | 4             | order of the Butterworth filter of `:hilbert`       |

Throws an `ArgumentError` for a signal that is constant or holds NaN or Inf.
"""
function detect_bursts(signal::AbstractVector{<:Real}, fs::Real; new_fs::Real = 100, band = (13, 30),
                       envelope::Symbol = :wavelet, peak_halfwidth::Real = 0,
                       rule::Symbol = :percentile, percentile::Real = 75, median_multiple::Real = 1.5,
                       min_duration_ms::Real = 100, merge_gap_ms::Real = 0, filter_order::Integer = 4)
    problem = signal_problem(signal)
    isempty(problem) || throw(ArgumentError(problem))
    resampled = resample_signal(signal, fs, new_fs)
    resampled ./= std(resampled)
    if peak_halfwidth > 0
        peak = beta_peak(resampled, new_fs; band)
        band = (peak - peak_halfwidth, peak + peak_halfwidth)
    end
    amplitude = if envelope === :wavelet
        wavelet_envelope(resampled, new_fs; band)
    elseif envelope === :hilbert
        band_envelope(resampled, new_fs; band, filter_order)
    else
        throw(ArgumentError("envelope must be :wavelet or :hilbert, got $(repr(envelope))"))
    end
    threshold = envelope_threshold(amplitude; rule, percentile, median_multiple)
    bursts = find_bursts(amplitude, threshold, new_fs; min_duration_ms, merge_gap_ms)
    return (; burst_statistics(bursts, amplitude, new_fs)..., bursts, envelope = amplitude, threshold,
            fs = Float64(new_fs))
end

"""
    detect_bursts(data::AbstractMatrix, fs; threaded = true, kwargs...) -> NamedTuple

Find the bursts of every row of `data` (recordings × time) on its own, with
its own threshold. Takes the keywords of the one-signal method; `threaded`
spreads the rows over Julia's threads.

Returns vectors with one value per row (`duration`, `amplitude`, `rate`,
`interval`, `fraction_bursting`, `threshold`), `burst_mask` (recordings ×
time, `true` during a burst) and `envelope` (same size), both at the
returned `fs`, and `failed` with `failure_reason`: rows that are constant or
hold NaN or Inf get `NaN` statistics and don't stop the others.
"""
function detect_bursts(data::AbstractMatrix{<:Real}, fs::Real; threaded::Bool = true, new_fs::Real = 100, kwargs...)
    n_rows = size(data, 1)
    failure_reason = [signal_problem(view(data, row, :)) for row in 1:n_rows]
    results = Vector{Any}(nothing, n_rows)
    usable = findall(isempty, failure_reason)
    analyse(row) = (results[row] = detect_bursts(view(data, row, :), fs; new_fs, kwargs...))
    if threaded && Threads.nthreads() > 1
        Threads.@threads for row in usable
            analyse(row)
        end
    else
        foreach(analyse, usable)
    end

    n_samples = isempty(usable) ? ceil(Int, size(data, 2) * new_fs / fs - 1e-9) : length(results[usable[1]].envelope)
    burst_mask = falses(n_rows, n_samples)
    envelope = fill(NaN, n_rows, n_samples)
    for row in usable
        envelope[row, :] = results[row].envelope
        for burst in results[row].bursts
            burst_mask[row, burst] .= true
        end
    end
    per_row(name) = Float64[result === nothing ? NaN : getproperty(result, name) for result in results]
    return (duration = per_row(:duration), amplitude = per_row(:amplitude), rate = per_row(:rate),
            interval = per_row(:interval), fraction_bursting = per_row(:fraction_bursting),
            threshold = per_row(:threshold), burst_mask, envelope, fs = Float64(new_fs),
            failed = .!isempty.(failure_reason), failure_reason)
end

end
