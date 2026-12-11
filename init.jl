# Loads the code and config.toml, and starts the log (ga_log.txt).
# Included by main.jl, restart.jl and the scripts.

using StochasticDiffEq, Random, Parameters, Dates, MAT, DelimitedFiles, JSON3,
      ProgressMeter, Statistics, DSP, StatsBase, JLD2

const project_root = @__DIR__
const meg_data_dir = joinpath(project_root, "meg_data")
const ga_data_dir  = joinpath(project_root, "GA_data")

const PENALTY_FITNESS = 1e9

include(joinpath(project_root, "julia_code", "load_code.jl"))

const cfg = load_config()

# HMM burst pipeline settings ([hmm]) and output options ([output])
const hmm_options     = hmm_options_from_config(cfg)
const SAVE_TIMESERIES = get(get(cfg, "output", Dict()), "save_timeseries", false)
const fitness_options = fitness_options_from_config(cfg)

const ga_settings = ga_settings_from_config(cfg; project_root)
const sampling_rate = ga_settings.sampling_rate

logger_init(project_root)
