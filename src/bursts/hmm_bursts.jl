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
section of config.toml. Missing keys fall back to the HMMMAR defaults
(100 Hz, 4 s dummy trials, lags 11, K = 3, Gamma threshold 2/3, 13-30 Hz).
"""
function hmm_options_from_config(cfg::AbstractDict)
    h = get(cfg, "hmm", Dict{String,Any}())
    opts = Dict{Symbol,Any}()
    for (key, sym) in (("new_fs", :new_fs), ("trial_length", :trial_length),
                       ("lags", :lags), ("n_states", :K),
                       ("dirichlet_diag", :DirichletDiag),
                       ("gamma_thresh", :gamma_thresh), ("seed", :seed))
        haskey(h, key) && (opts[sym] = h[key])
    end
    haskey(h, "band") && (opts[:band] = Tuple(h["band"]))
    return (; opts...)
end

"""
    hmm_burst_stats(data, fs; threaded = true, kwargs...) -> NamedTuple

Run the HMM burst pipeline on `data` (rows × time, sampled at `fs` Hz) and
return per-row statistics: `duration` (mean burst duration, ms), `power`
(mean peak beta envelope), `num_bursts` (bursts per second), `interval`
(mean time between bursts, ms), plus `collapsed` (rows whose HMM ended with
a single state; their statistics are NaN). Extra keyword arguments go to
`HMMMAR.hmm_burst_detect_and_stats`.
"""
function hmm_burst_stats(data::AbstractMatrix, fs::Real; threaded::Bool = true,
                         verbose::Bool = false, kwargs...)
    res = hmm_burst_detect_and_stats(data, fs; threaded, verbose, kwargs...)
    return (duration = res.burst_dur, power = res.burst_amp,
            num_bursts = res.burst_rate, interval = res.burst_interval,
            collapsed = res.collapsed)
end

"""
    write_burst_stats(dir, stats; prefix = "pop_current")

Write each statistic as one space-delimited row to
`dir/<prefix>_<suffix>.txt`, the format `calculate_fitness` reads.
"""
function write_burst_stats(dir::AbstractString, stats; prefix::AbstractString = "pop_current")
    mkpath(dir)
    for (name, suffix) in pairs(BURST_STAT_SUFFIXES)
        writedlm(joinpath(dir, "$(prefix)_$(suffix).txt"), permutedims(getproperty(stats, name)), ' ')
    end
    return dir
end

"""
    run_hmm_on_phenotype(ph_dir, pop_current, fs; kwargs...) -> NamedTuple

Burst statistics for one phenotype's simulations (trials × time), written to
`ph_dir`.
"""
function run_hmm_on_phenotype(ph_dir::AbstractString, pop_current::AbstractMatrix, fs::Real;
                              kwargs...)
    stats = hmm_burst_stats(pop_current, fs; kwargs...)
    write_burst_stats(ph_dir, stats)
    ncol = count(stats.collapsed)
    ncol > 0 && log_info("$(ph_dir): $ncol of $(length(stats.collapsed)) trials collapsed to one HMM state")
    return stats
end

"""
    run_hmm_on_generation(gen_dir, fs; kwargs...)

Recompute burst statistics for every `Phenotype*/pop_current.jld2` saved
under `gen_dir` (when the GA was run with `save_timeseries = true`).
"""
function run_hmm_on_generation(gen_dir::AbstractString, fs::Real; kwargs...)
    for d in sort(readdir(gen_dir; join = true))
        isdir(d) && startswith(basename(d), "Phenotype") || continue
        path = joinpath(d, "pop_current.jld2")
        isfile(path) || continue
        pop_current = JLD2.load(path, "pop_current")
        try
            run_hmm_on_phenotype(d, pop_current, fs; kwargs...)
        catch e
            log_info("HMM failed for $d: $(sprint(showerror, e))")
        end
    end
    return nothing
end
