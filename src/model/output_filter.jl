# Band-pass filter of the model's output signal, to match how the MEG was
# prepared: its recordings (VEf_b_1_48) hold 1-48 Hz only, so slow drifts that
# the model has and the MEG has not would otherwise add to the model's standard
# deviation, which the burst detection divides by, and lower its burst amplitude.

using DSP: digitalfilter, Bandpass, Butterworth, filtfilt

"""
The band (Hz) the output signal is filtered to, as `(low, high)`, or `nothing`
for no filter. Set from `[solver] output_band` with `set_output_band!`. Every
run before 23 Dec 2026 had no filter.
"""
const OUTPUT_BAND = Ref{Union{Nothing,Tuple{Float64,Float64}}}(nothing)

"""
    set_output_band!(band) -> band

Set the band (Hz) the output signal is filtered to: `[low, high]`, or an
empty list for no filter (see `OUTPUT_BAND`).
"""
function set_output_band!(band)
    is_output_band(band) || throw(ArgumentError("output_band must be [low, high] with 0 < low < high, or [], not $band"))
    OUTPUT_BAND[] = isempty(band) ? nothing : (Float64(band[1]), Float64(band[2]))
    return band
end

"""Whether `band` is a valid `[solver] output_band`: empty, or `[low, high]` with 0 < low < high."""
is_output_band(band) = isempty(band) || (length(band) == 2 && 0 < band[1] < band[2])

"""
    filter_output!(signals, fs) -> signals

Filter every row of `signals` (trials or regions × time, sampled at `fs` Hz)
to `OUTPUT_BAND` in place: third-order Butterworth, run forwards and backwards
so that bursts are not shifted in time. Each row's mean is removed first.
Rows of a simulation that blew up (NaN or Inf) are left as they are. Nothing
happens when no band is set.
"""
function filter_output!(signals::AbstractMatrix, fs::Real)
    OUTPUT_BAND[] === nothing && return signals
    low, high = OUTPUT_BAND[]
    high < fs / 2 || throw(ArgumentError("[solver] output_band goes up to $high Hz, which needs a " *
                                         "sampling_rate above $(2 * high) Hz, not $fs"))
    band_filter = digitalfilter(Bandpass(low, high), Butterworth(3); fs)
    Threads.@threads for row in axes(signals, 1)
        signal = signals[row, :]
        all(isfinite, signal) || continue
        signals[row, :] = filtfilt(band_filter, signal .- mean(signal))
    end
    return signals
end
