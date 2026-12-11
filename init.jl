
using StochasticDiffEq,Random,Parameters,Dates,MAT,DelimitedFiles,JSON3, Base.Threads, ProgressMeter,Statistics,DSP,StatsBase,JLD2

const project_root = @__DIR__
const julia_code_dir = joinpath(project_root, "julia_code")

const utils_dir  = joinpath(julia_code_dir, "utils")
const ga_dir     = joinpath(julia_code_dir, "genetic_algorithm")
const nmm_dir    = joinpath(julia_code_dir, "neural_mass_model")
const thr_dir    = joinpath(julia_code_dir, "thresholding")
const hmm_dir    = joinpath(julia_code_dir, "hmm")

const meg_data_dir   = joinpath(project_root,"meg_data")
const ga_data_dir = joinpath(project_root,"GA_data")

const PENALTY_FITNESS = 1e9  

include(joinpath(utils_dir, "load_config.jl"))

cfg = load_config()

include(joinpath(julia_code_dir, "load_code.jl"))

# HMM burst pipeline settings ([hmm] in config.toml) and output options
const hmm_options = hmm_options_from_config(cfg)
const SAVE_TIMESERIES = get(get(cfg, "output", Dict()), "save_timeseries", false)



println("Config loaded:")
println(cfg)


logger_init(project_root)

#ga init: 

pop_size = cfg["ga"]["population_size"]
num_trials = cfg["ga"]["num_trials"]
num_generations = cfg["ga"]["num_generations"]
n_elites_min = cfg["ga"]["n_elites_min"]
n_elites_mean = cfg["ga"]["n_elites_mean"]
n_selected = cfg["ga"]["n_selected"]
n_children = cfg["ga"]["n_children"]
n_elite_offspring = cfg["ga"]["n_elite_offspring"]


# solver stuff:
const sampling_rate = cfg["solver"]["sampling_rate"]
saveat = 1000/sampling_rate
dt = cfg["solver"]["dt"]
buffer_period = cfg["solver"]["buffer_period"]
time_max = 80000 + buffer_period
time_span = (0.0, time_max)
time_range = collect(buffer_period+saveat:saveat:time_max)

elite_time_max = 120000+buffer_period
elite_time_span = (0.0, elite_time_max)
elite_num_trials = 200
elite_time_range = collect(buffer_period+saveat:saveat:elite_time_max)

progress_state = ProgressState(Inf,0)


elites_total = n_elites_min + n_elites_mean

@assert elites_total + n_children <= pop_size



const solver_parameters = SolverParameters(
    dt,
    time_span,
    time_range,
    num_trials,
    elite_time_span,
    elite_time_range,
    elite_num_trials)



