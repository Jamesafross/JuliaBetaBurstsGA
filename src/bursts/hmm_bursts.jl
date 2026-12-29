# Beta-burst statistics with the time-delay embedded HMM from HMMMAR.jl, one
# of the two burst methods (see burst_detection.jl), and saving burst
# statistics to files.

using HMMMAR: hmm_burst_detect_and_stats

"""
Names of the per-trial statistics files written next to each phenotype, and
of the MEG reference files in `meg_data`. Keys are the statistic, values the
file suffix.
"""
const BURST_STAT_SUFFIXES = (
    duration   = "burst_duration",
    power      = "burst_power",
    num_bursts = "num_bursts",
    interval   = "burst_interval",
)

"""
The same statistics as an excess over noise (`excess_over_noise`), and the
suffixes of their files. They are only there when `burst_options.n_surrogates`
is above 0.
"""
const EXCESS_STAT_SUFFIXES = (
    duration_excess   = "burst_duration_excess",
    power_excess      = "burst_power_excess",
    num_bursts_excess = "num_bursts_excess",
    interval_excess   = "burst_interval_excess",
)

"""File suffix of a statistic: raw (`:duration`), excess (`:duration_excess`) or shape (`:beta_spread`)."""
stat_suffix(name::Symbol) = getproperty(merge(BURST_STAT_SUFFIXES, EXCESS_STAT_SUFFIXES, SHAPE_STAT_SUFFIXES), name)

"""Name of the excess of a raw statistic, e.g. `:duration` -> `:duration_excess`."""
excess_name(name::Symbol) = Symbol(name, "_excess")

"""The names of the statistics in `stats` that are saved to files: the raw ones, then any excess and shape ones."""
saved_stat_names(stats) =
    (keys(BURST_STAT_SUFFIXES)...,
     filter(name -> haskey(stats, name), (keys(EXCESS_STAT_SUFFIXES)..., keys(SHAPE_STAT_SUFFIXES)...))...)

"""
    hmm_options_from_config(cfg) -> NamedTuple

Keyword arguments for `hmm_burst_detect_and_stats` from the optional `[hmm]`
section of config/ga. Missing keys fall back to the HMMMAR defaults
(100 Hz, 4 s dummy trials, lags 11, K = 3, Gamma threshold 2/3, 13-30 Hz,
5 random initialisations, tolerance 1e-5).

`init_repeats` and `tolerance` are training settings of the HMM itself
(`initrep` and `tol` of `HMMMAR.hmmmar`), so they are passed on inside the
`hmm_options` keyword.
"""
function hmm_options_from_config(cfg::AbstractDict)
    section = get(cfg, "hmm", Dict{String,Any}())
    options = Dict{Symbol,Any}()
    # config key => keyword argument of hmm_burst_detect_and_stats
    for (config_key, keyword) in (("new_fs", :new_fs), ("trial_length", :trial_length),
                                  ("lags", :lags), ("n_states", :K),
                                  ("dirichlet_diag", :DirichletDiag),
                                  ("gamma_thresh", :gamma_thresh), ("seed", :seed))
        haskey(section, config_key) && (options[keyword] = section[config_key])
    end
    haskey(section, "band") && (options[:band] = Tuple(section["band"]))
    # config key => option of HMMMAR.hmmmar
    training = Pair{Symbol,Any}[]
    for (config_key, option) in (("init_repeats", :initrep), ("tolerance", :tol))
        haskey(section, config_key) && push!(training, option => section[config_key])
    end
    isempty(training) || (options[:hmm_options] = (; training...))
    return (; options...)
end

"""
    hmm_burst_stats(data, fs; threaded = true, kwargs...) -> NamedTuple

Run the HMM burst pipeline on `data` (rows × time, sampled at `fs` Hz) and
return per-row statistics: `duration` (mean burst duration, ms), `power`
(mean peak beta envelope), `num_bursts` (bursts per second), `interval`
(mean time between bursts, ms), `fraction_bursting` and `burst_mask` (rows ×
time at the HMM's sampling rate), plus `collapsed` (rows whose HMM ended with
a single state), `failed` (rows the HMM could not analyse) and
`failure_reason` (why, `""` for the others). Collapsed and failed rows have
NaN statistics; the other rows are unaffected. Extra keyword arguments go to
`HMMMAR.hmm_burst_detect_and_stats`.

Each row's mean is subtracted first. HMMMAR resamples the signal with a filter
that treats it as 0 before its start and after its end, so a large mean makes
a step at both ends. That inflates the standard deviation the signal is then
divided by, and with it changes the burst amplitude, and can take over a whole
HMM state. The model's output has a large mean and the MEG has not.
"""
function hmm_burst_stats(data::AbstractMatrix, fs::Real; threaded::Bool = true,
                         verbose::Bool = false, kwargs...)
    centred = data .- mean(data; dims = 2)
    result = hmm_burst_detect_and_stats(centred, fs; threaded, verbose, kwargs...)
    return (duration = result.burst_dur, power = result.burst_amp,
            num_bursts = result.burst_rate, interval = result.burst_interval,
            fraction_bursting = result.burst_fo, burst_mask = result.burst_mask,
            collapsed = result.collapsed, failed = result.failed,
            failure_reason = result.failure_reason)
end

"""
    silent_rows_as_zero_rate(stats) -> NamedTuple

Burst statistics with a rate of 0 for every row (a trial, or a region of the
network) whose HMM collapsed to one state. A signal with no separate bursts
usually collapses, which leaves all its statistics NaN, and the fitness skips
NaN values: without this, a parameter set that is silent in most trials or
regions loses nothing for it. With a rate of 0 they count against the rate
term. Their duration and amplitude stay NaN, as there are no bursts to
measure. Used for the model only, not for the MEG reference.
"""
function silent_rows_as_zero_rate(stats)
    num_bursts = copy(stats.num_bursts)
    num_bursts[stats.collapsed] .= 0.0
    return merge(stats, (; num_bursts))
end

"""
File the per-trial E-beta ratios (`e_beta_ratio`) of a phenotype are saved to,
next to its burst statistics. There is no MEG counterpart.
"""
const E_BETA_FILE = "pop_current_e_beta.txt"

"""File with a phenotype's near-Hopf penalty (`near_hopf_penalty`), before its weight."""
const NEAR_HOPF_FILE = "pop_current_near_hopf.txt"

"""File with a phenotype's firing-rate penalty (`rates_penalty`), before its weight."""
const RATES_FILE = "pop_current_rates_penalty.txt"

"""
    write_burst_stats(dir, stats; prefix = "pop_current")

Write each statistic as one space-delimited row to
`dir/<prefix>_<suffix>.txt`, the format `calculate_fitness` reads, and, if
`stats` has them, the excess (`EXCESS_STAT_SUFFIXES`) and shape statistics (`SHAPE_STAT_SUFFIXES`) in the same way
and the trials' E-beta ratios to `dir/E_BETA_FILE` and the near-Hopf penalty to
`dir/NEAR_HOPF_FILE`, and the firing-rate penalty to `dir/RATES_FILE`.
"""
function write_burst_stats(dir::AbstractString, stats; prefix::AbstractString = "pop_current")
    mkpath(dir)
    for name in saved_stat_names(stats)
        writedlm(joinpath(dir, "$(prefix)_$(stat_suffix(name)).txt"), permutedims(getproperty(stats, name)), ' ')
    end
    haskey(stats, :e_beta) && write_e_beta(dir, stats.e_beta)
    haskey(stats, :near_hopf) && write_near_hopf(dir, first(stats.near_hopf))
    haskey(stats, :rates) && write_rates_penalty(dir, first(stats.rates))
    return dir
end

"""
    write_e_beta(dir, e_beta)

Write the trials' E-beta ratios as one space-delimited row to `dir/E_BETA_FILE`
(NaN for a trial without one).
"""
write_e_beta(dir::AbstractString, e_beta) =
    writedlm(joinpath(dir, E_BETA_FILE), permutedims(collect(Float64, e_beta)), ' ')

"""Write a phenotype's near-Hopf penalty to `dir/NEAR_HOPF_FILE`."""
write_near_hopf(dir::AbstractString, penalty::Real) = writedlm(joinpath(dir, NEAR_HOPF_FILE), penalty)

"""Write a phenotype's firing-rate penalty to `dir/RATES_FILE`."""
write_rates_penalty(dir::AbstractString, penalty::Real) = writedlm(joinpath(dir, RATES_FILE), penalty)
