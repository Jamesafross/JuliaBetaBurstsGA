# Which method finds the beta bursts ([bursts] method in config/ga/bursts.toml):
#
# - "hmm":       a time-delay embedded HMM per recording (hmm_bursts.jl, HMMMAR.jl)
# - "threshold": the beta envelope above a threshold (the ThresholdBursts folder)
#
# Both return the same statistics, and everything that measures bursts (GA,
# CMA-ES, sweep, network, MEG reference) goes through `burst_stats`, so
# the model and the MEG are always measured in the same way.

include(joinpath(@__DIR__, "..", "..", "ThresholdBursts", "src", "ThresholdBursts.jl"))
using .ThresholdBursts: detect_bursts, resample_signal, wavelet_envelope, find_bursts

"""
    burst_options_from_config(cfg) -> NamedTuple

How bursts are found: `method` (`:hmm` or `:threshold`, from `[bursts]`) and
the settings of each method, `hmm` (`hmm_options_from_config`) and
`threshold` (`threshold_options_from_config`). `n_surrogates` is `[bursts]
n_surrogates` if `[fitness] stats` asks for an excess statistic
(`uses_excess_stats`) and 0 otherwise, so the noise is only made when needed. `shape_stats` says
whether to measure the beta spectrum's spread and the envelope's similarity too (`uses_shape_stats`).
"""
function burst_options_from_config(cfg::AbstractDict)
    section = get(cfg, "bursts", Dict{String,Any}())
    return (method = Symbol(get(section, "method", "hmm")),
            hmm = hmm_options_from_config(cfg), threshold = threshold_options_from_config(cfg),
            n_surrogates = uses_excess_stats(cfg) ? Int(get(section, "n_surrogates", DEFAULT_N_SURROGATES)) : 0,
            shape_stats = uses_shape_stats(cfg))
end

"""The HMM with HMMMAR's own settings: used when no config is given."""
const DEFAULT_BURST_OPTIONS = (method = :hmm, hmm = NamedTuple(), threshold = NamedTuple())

"""
    threshold_options_from_config(cfg) -> NamedTuple

Keyword arguments of `ThresholdBursts.detect_bursts` from the `[threshold]`
section, whose keys have the same names. Keys left out keep that function's
defaults.
"""
function threshold_options_from_config(cfg::AbstractDict)
    section = get(cfg, "threshold", Dict{String,Any}())
    options = Dict{Symbol,Any}(Symbol(key) => value for (key, value) in section)
    for key in (:envelope, :rule)
        haskey(options, key) && (options[key] = Symbol(options[key]))
    end
    haskey(options, :band) && (options[:band] = Tuple(options[:band]))
    return (; options...)
end

"""
    burst_stats(data, fs, burst_options; threaded = true, seed_offset = 0) -> NamedTuple

Burst statistics of every row of `data` (trials or regions × time, at `fs`
Hz) with the method in `burst_options` (see `burst_options_from_config`):
the fields of `hmm_burst_stats` or `threshold_burst_stats`, which are the
same. With `burst_options.n_surrogates` above 0 also the excess of each statistic
over noise with the row's own spectrum (`excess_over_noise`), and with `burst_options.shape_stats` the
`beta_shape_stats`. `seed_offset` is
added to the HMM's seed and to that of the noise (the threshold method itself has no
randomness).
"""
function burst_stats(data::AbstractMatrix, fs::Real, burst_options::NamedTuple;
                     threaded::Bool = true, seed_offset::Integer = 0)
    if get(burst_options, :shape_stats, false)
        stats = burst_stats(data, fs, merge(burst_options, (; shape_stats = false)); threaded, seed_offset)
        return merge(stats, beta_shape_stats(data, fs; threaded))
    end
    n_surrogates = get(burst_options, :n_surrogates, 0)
    if n_surrogates > 0
        raw_options = merge(burst_options, (; n_surrogates = 0))
        stats = burst_stats(data, fs, raw_options; threaded, seed_offset)
        return merge(stats, excess_over_noise(stats, data, fs, raw_options, n_surrogates; threaded, seed_offset))
    end
    if burst_options.method === :hmm
        seed = get(burst_options.hmm, :seed, 1) + seed_offset
        return hmm_burst_stats(data, fs; burst_options.hmm..., seed, threaded)
    elseif burst_options.method === :threshold
        return threshold_burst_stats(data, fs; burst_options.threshold..., threaded)
    end
    throw(ArgumentError("unknown burst method $(burst_options.method): use hmm or threshold"))
end

"""
    threshold_burst_stats(data, fs; kwargs...) -> NamedTuple

`ThresholdBursts.detect_bursts` with its results named as in
`hmm_burst_stats`. `collapsed` is always `false`: a recording without bursts
simply has a rate of 0.
"""
function threshold_burst_stats(data::AbstractMatrix, fs::Real; kwargs...)
    result = detect_bursts(data, fs; kwargs...)
    return (duration = result.duration, power = result.amplitude, num_bursts = result.rate,
            interval = result.interval, fraction_bursting = result.fraction_bursting,
            burst_mask = result.burst_mask, collapsed = falses(size(data, 1)),
            failed = result.failed, failure_reason = result.failure_reason)
end

"""Sampling rate (Hz) the chosen burst method works at, and so the rate of its `burst_mask`."""
burst_sampling_rate(burst_options::NamedTuple) =
    Float64(get(getproperty(burst_options, burst_options.method), :new_fs, 100.0))

"""
    log_burst_problems(phenotype_dir, stats)

Write to the log how many trials collapsed to one HMM state or could not be
analysed, and each distinct reason, so problems are visible without stopping
the phenotype.
"""
function log_burst_problems(phenotype_dir::AbstractString, stats)
    n = length(stats.collapsed)
    n_collapsed = count(stats.collapsed)
    n_collapsed > 0 && log_info("$(phenotype_dir): $n_collapsed of $n trials collapsed to one HMM state")
    n_failed = count(stats.failed)
    if n_failed > 0
        log_info("$(phenotype_dir): burst detection failed on $n_failed of $n trials (their statistics are NaN)")
        for reason in unique(stats.failure_reason[stats.failed])
            log_info("$(phenotype_dir):   reason: $reason")
        end
    end
    return nothing
end

"""
    save_phenotype_bursts(phenotype_dir, signals, fs, burst_options) -> NamedTuple

Burst statistics of one phenotype's simulations (trials × time), written to
`phenotype_dir`.
"""
function save_phenotype_bursts(phenotype_dir::AbstractString, signals::AbstractMatrix, fs::Real,
                               burst_options::NamedTuple)
    stats = burst_stats(signals, fs, burst_options)
    write_burst_stats(phenotype_dir, stats)
    log_burst_problems(phenotype_dir, stats)
    return stats
end

