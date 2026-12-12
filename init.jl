# Loads the code and config.toml, and starts the log (ga_log.txt).
# Included by main.jl, restart.jl and the scripts.

include(joinpath(@__DIR__, "activate_project.jl"))

using LinearAlgebra, Random, Parameters, Dates, MAT, DelimitedFiles, JSON3,
      ProgressMeter, Statistics, DSP, StatsBase, JLD2

const project_root = @__DIR__
const meg_data_dir = joinpath(project_root, "meg_data")
const ga_data_dir  = joinpath(project_root, "GA_data")

const PENALTY_FITNESS = 1e9

# Trials are already run in parallel on Julia threads; BLAS threads on top
# of that only compete for the same cores (about 30% slower HMM fits).
Threads.nthreads() > 1 && BLAS.set_num_threads(1)

include(joinpath(project_root, "src", "load_code.jl"))

# config.toml, checked (see src/io/load_config.jl), with any
# --section.key=value overrides from the command line applied
const cfg = load_config(; args = ARGS)

# HMM burst pipeline settings ([hmm]) and output options ([output])
const hmm_options     = hmm_options_from_config(cfg)
const SAVE_TIMESERIES = get(get(cfg, "output", Dict()), "save_timeseries", false)
const fitness_options = fitness_options_from_config(cfg)

# which parameters are coded on a log10 scale ([genotype])
set_log_scaled!(cfg["genotype"]["log_scale"])

const ga_settings = ga_settings_from_config(cfg; project_root)
const sampling_rate = ga_settings.sampling_rate

# Scripts can set LOG_NAME before including this file (sweep.jl uses its own log)
logger_init(project_root; filename = @isdefined(LOG_NAME) ? LOG_NAME : "ga_log.txt")
