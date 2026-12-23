"""
Burst detection by amplitude threshold: band-pass a signal, take its
amplitude envelope, and call the stretches where the envelope is above a
threshold bursts.

The main function is [`detect_bursts`](@ref). The steps it is made of
([`resample_signal`](@ref), [`band_envelope`](@ref),
[`envelope_threshold`](@ref), [`find_bursts`](@ref),
[`burst_statistics`](@ref)) can be used on their own.

The module needs only DSP.jl and Statistics.
"""
module ThresholdBursts

using DSP: Bandpass, Butterworth, digitalfilter, filtfilt, hilbert, resample
using Statistics: mean, median, quantile, std

export detect_bursts, resample_signal, band_envelope, envelope_threshold, find_bursts, burst_statistics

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
2. band-pass to `band` and take the amplitude envelope;
3. set the threshold from this recording's own envelope;
4. join bursts separated by short gaps and drop short bursts.

Returns the statistics of [`burst_statistics`](@ref) and `bursts` (sample
ranges at `new_fs`), `envelope`, `threshold` and `fs` (= `new_fs`).

| keyword           | default       | meaning                                             |
|-------------------|---------------|-----------------------------------------------------|
| `new_fs`          | 100           | rate the analysis runs at (Hz)                      |
| `band`            | (13, 30)      | frequency band (Hz)                                 |
| `rule`            | `:percentile` | `:percentile` or `:median`, see [`envelope_threshold`](@ref) |
| `percentile`      | 75            | threshold with `rule = :percentile`                 |
| `median_multiple` | 1.5           | threshold with `rule = :median`                     |
| `min_duration_ms` | 100           | shorter bursts are dropped (100 ms: 2 cycles at 20 Hz) |
| `merge_gap_ms`    | 0             | bursts this close together are joined (0: never)    |
| `filter_order`    | 4             | order of the Butterworth filter                     |

Throws an `ArgumentError` for a signal that is constant or holds NaN or Inf.
"""
function detect_bursts(signal::AbstractVector{<:Real}, fs::Real; new_fs::Real = 100, band = (13, 30),
                       rule::Symbol = :percentile, percentile::Real = 75, median_multiple::Real = 1.5,
                       min_duration_ms::Real = 100, merge_gap_ms::Real = 0, filter_order::Integer = 4)
    problem = signal_problem(signal)
    isempty(problem) || throw(ArgumentError(problem))
    resampled = resample_signal(signal, fs, new_fs)
    resampled ./= std(resampled)
    envelope = band_envelope(resampled, new_fs; band, filter_order)
    threshold = envelope_threshold(envelope; rule, percentile, median_multiple)
    bursts = find_bursts(envelope, threshold, new_fs; min_duration_ms, merge_gap_ms)
    return (; burst_statistics(bursts, envelope, new_fs)..., bursts, envelope, threshold, fs = Float64(new_fs))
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
