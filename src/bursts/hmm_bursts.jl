# Beta-burst statistics with the time-delay embedded HMM from HMMMAR.jl.
#
# The same function is used for the model simulations (one row per Monte
# Carlo trial) and for the MEG data (one row per region), so both sides of
# the fitness go through an identical pipeline.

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
(mean time between bursts, ms), plus `collapsed` (rows whose HMM ended with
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
    log_hmm_problems(phenotype_dir, stats)

Write to the log how many trials collapsed to one HMM state or failed, and
each distinct failure reason, so problems are visible without stopping the
phenotype.
"""
function log_hmm_problems(phenotype_dir::AbstractString, stats)
    n = length(stats.collapsed)
    n_collapsed = count(stats.collapsed)
    n_collapsed > 0 && log_info("$(phenotype_dir): $n_collapsed of $n trials collapsed to one HMM state")
    n_failed = count(stats.failed)
    if n_failed > 0
        log_info("$(phenotype_dir): HMM failed on $n_failed of $n trials (their statistics are NaN)")
        for reason in unique(stats.failure_reason[stats.failed])
            log_info("$(phenotype_dir):   reason: $reason")
        end
    end
    return nothing
end

"""
File the per-trial E-beta ratios (`e_beta_ratio`) of a phenotype are saved to,
next to its burst statistics. There is no MEG counterpart.
"""
const E_BETA_FILE = "pop_current_e_beta.txt"

"""
    write_burst_stats(dir, stats; prefix = "pop_current")

Write each statistic as one space-delimited row to
`dir/<prefix>_<suffix>.txt`, the format `calculate_fitness` reads, and, if
`stats` has them, the trials' E-beta ratios to `dir/E_BETA_FILE`.
"""
function write_burst_stats(dir::AbstractString, stats; prefix::AbstractString = "pop_current")
    mkpath(dir)
    for (name, suffix) in pairs(BURST_STAT_SUFFIXES)
        writedlm(joinpath(dir, "$(prefix)_$(suffix).txt"), permutedims(getproperty(stats, name)), ' ')
    end
    haskey(stats, :e_beta) && write_e_beta(dir, stats.e_beta)
    return dir
end

"""
    write_e_beta(dir, e_beta)

Write the trials' E-beta ratios as one space-delimited row to `dir/E_BETA_FILE`
(NaN for a trial without one).
"""
write_e_beta(dir::AbstractString, e_beta) =
    writedlm(joinpath(dir, E_BETA_FILE), permutedims(collect(Float64, e_beta)), ' ')

"""
    run_hmm_on_phenotype(phenotype_dir, pop_current, fs; kwargs...) -> NamedTuple

Burst statistics for one phenotype's simulations (trials × time), written to
`phenotype_dir`.
"""
function run_hmm_on_phenotype(phenotype_dir::AbstractString, pop_current::AbstractMatrix, fs::Real;
                              kwargs...)
    stats = hmm_burst_stats(pop_current, fs; kwargs...)
    write_burst_stats(phenotype_dir, stats)
    log_hmm_problems(phenotype_dir, stats)
    return stats
end

"""
    run_hmm_on_generation(gen_dir, fs; kwargs...)

Recompute burst statistics for every `Phenotype*/pop_current.jld2` saved
under `gen_dir` (when the GA was run with `save_timeseries = true`).
"""
function run_hmm_on_generation(gen_dir::AbstractString, fs::Real; kwargs...)
    for phenotype_dir in sort(readdir(gen_dir; join = true))
        isdir(phenotype_dir) && startswith(basename(phenotype_dir), "Phenotype") || continue
        path = joinpath(phenotype_dir, "pop_current.jld2")
        isfile(path) || continue
        pop_current = JLD2.load(path, "pop_current")
        try
            run_hmm_on_phenotype(phenotype_dir, pop_current, fs; kwargs...)
        catch e
            log_info("HMM failed for $phenotype_dir: $(sprint(showerror, e))")
        end
    end
    return nothing
end
