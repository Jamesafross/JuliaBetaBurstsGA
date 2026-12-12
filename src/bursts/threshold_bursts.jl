# A simple alternative to the HMM burst detection, for comparison only (see
# scripts/threshold_test_data.jl): band-pass the signal to the beta band,
# take its amplitude envelope, and call everything above a quantile of the
# envelope a burst. The GA's fitness uses the HMM pipeline (hmm_bursts.jl).

"""
    beta_envelope_hilbert(x, fs_in; fs_out = 100.0, f1 = 13.0, f2 = 30.0)
        -> (envelope, fs_out)

Resample `x` from `fs_in` to `fs_out` Hz, z-score it, band-pass it between
`f1` and `f2` Hz (4th-order Butterworth, zero phase), and return the
amplitude of its analytic (Hilbert) signal.
"""
function beta_envelope_hilbert(x::AbstractVector{<:Real}, fs_in::Real;
                               fs_out::Real = 100.0, f1::Real = 13.0, f2::Real = 30.0)
    signal = fs_in == fs_out ? Float64.(x) : DSP.resample(Float64.(x), fs_out / fs_in)
    signal .-= mean(signal)
    signal ./= (std(signal) + 1e-8)
    nyquist = fs_out / 2
    bandpass = digitalfilter(Bandpass(f1 / nyquist, f2 / nyquist), Butterworth(4))
    envelope = abs.(hilbert(filtfilt(bandpass, signal)))
    return envelope, fs_out
end

"""
    burst_mask_from_envelope(envelope; q = 0.80) -> (in_burst, threshold)

True wherever the envelope is above its `q` quantile.
"""
function burst_mask_from_envelope(envelope::AbstractVector{<:Real}; q::Real = 0.80)
    threshold = quantile(Float64.(envelope), q)
    return Float64.(envelope) .> threshold, threshold
end

"""
    burst_stats(envelope, in_burst, fs; min_dur_ms = 50.0, merge_gap_ms = 30.0)
        -> (mean_duration_ms, bursts_per_second, mean_peak_amplitude)

Turn a burst mask into burst statistics. Bursts separated by gaps of at most
`merge_gap_ms` are merged, then bursts shorter than `min_dur_ms` are
dropped. Returns zeros if no bursts are left.
"""
function burst_stats(envelope::AbstractVector{<:Real}, in_burst::AbstractVector{Bool}, fs::Real;
                     min_dur_ms::Real = 50.0, merge_gap_ms::Real = 30.0)
    n_samples = length(in_burst)
    n_samples == length(envelope) || throw(ArgumentError("env and mask must be same length"))
    n_samples == 0 && return (0.0, 0.0, 0.0)

    # 1. Start and end sample of every run of `true`.
    starts = Int[]
    ends = Int[]
    inside = false
    for i in 1:n_samples
        if in_burst[i] && !inside
            push!(starts, i)
            inside = true
        elseif !in_burst[i] && inside
            push!(ends, i - 1)
            inside = false
        end
    end
    inside && push!(ends, n_samples)
    isempty(starts) && return (0.0, 0.0, 0.0)

    # 2. Merge bursts separated by short gaps.
    max_gap = round(Int, merge_gap_ms * fs / 1000)
    merged_starts = [starts[1]]
    merged_ends = [ends[1]]
    for b in 2:length(starts)
        gap = starts[b] - merged_ends[end] - 1
        if gap <= max_gap
            merged_ends[end] = ends[b]
        else
            push!(merged_starts, starts[b])
            push!(merged_ends, ends[b])
        end
    end

    # 3. Drop short bursts and measure the rest.
    min_length = round(Int, min_dur_ms * fs / 1000)
    durations_ms = Float64[]
    peaks = Float64[]
    envelope = Float64.(envelope)
    for (first_sample, last_sample) in zip(merged_starts, merged_ends)
        burst_length = last_sample - first_sample + 1
        burst_length >= min_length || continue
        push!(durations_ms, 1000 * burst_length / fs)
        push!(peaks, maximum(@view envelope[first_sample:last_sample]))
    end
    isempty(durations_ms) && return (0.0, 0.0, 0.0)

    bursts_per_second = length(durations_ms) / (n_samples / fs)
    return mean(durations_ms), bursts_per_second, mean(peaks)
end

"""
    beta_burst_stats_threshold(x, fs_in; fs_out, f1, f2, q, min_dur_ms, merge_gap_ms)
        -> (mean_duration_ms, bursts_per_second, mean_peak_amplitude, threshold)

The whole threshold pipeline for one signal: envelope, mask, statistics.
"""
function beta_burst_stats_threshold(x::AbstractVector{<:Real}, fs_in::Real;
                                    fs_out::Real = 100.0, f1::Real = 13.0, f2::Real = 30.0,
                                    q::Real = 0.80, min_dur_ms::Real = 50.0,
                                    merge_gap_ms::Real = 30.0)
    envelope, fs = beta_envelope_hilbert(x, fs_in; fs_out, f1, f2)
    in_burst, threshold = burst_mask_from_envelope(envelope; q)
    stats = burst_stats(envelope, in_burst, fs; min_dur_ms, merge_gap_ms)
    return stats..., threshold
end

"""
    threshold_stats_from_phenotype_dir(dir; fs_in, filename = "pop_current.jld2",
                                       varname = "pop_current", kwargs...)
        -> (durations, rates, peaks, thresholds)

Threshold burst statistics for every row (trial or region) of the matrix
saved as `varname` in `dir/filename`. Other keywords as in
`beta_burst_stats_threshold`.
"""
function threshold_stats_from_phenotype_dir(dir::AbstractString;
                                            filename::AbstractString = "pop_current.jld2",
                                            varname::AbstractString = "pop_current",
                                            fs_in::Real, q::Real = 0.80,
                                            fs_out::Real = 100.0, f1::Real = 13.0, f2::Real = 30.0,
                                            min_dur_ms::Real = 50.0, merge_gap_ms::Real = 30.0)
    path = joinpath(dir, filename)
    variables = JLD2.load(path)
    haskey(variables, varname) || throw(ArgumentError(
        "Key '$varname' not found in $path. Keys: $(collect(keys(variables)))"))
    signals = variables[varname]   # rows × time

    n_rows = size(signals, 1)
    durations = zeros(n_rows)
    rates = zeros(n_rows)
    peaks = zeros(n_rows)
    thresholds = zeros(n_rows)
    for row in 1:n_rows
        durations[row], rates[row], peaks[row], thresholds[row] =
            beta_burst_stats_threshold(view(signals, row, :), fs_in;
                                       fs_out, f1, f2, q, min_dur_ms, merge_gap_ms)
    end
    return durations, rates, peaks, thresholds
end

"""
    save_threshold_stats(phenotype_dir, dur, rate, peak, thr; outpath = phenotype_dir)

Save the four outputs of `threshold_stats_from_phenotype_dir` as
`threshold_{dur,rate,peak,thr}.jld2` in `outpath`.
"""
function save_threshold_stats(phenotype_dir::AbstractString, dur, rate, peak, thr;
                              outpath::AbstractString = phenotype_dir)
    mkpath(outpath)
    path_dur  = joinpath(outpath, "threshold_dur.jld2")
    path_rate = joinpath(outpath, "threshold_rate.jld2")
    path_peak = joinpath(outpath, "threshold_peak.jld2")
    path_thr  = joinpath(outpath, "threshold_thr.jld2")
    @save path_dur  dur
    @save path_rate rate
    @save path_peak peak
    @save path_thr  thr
end
