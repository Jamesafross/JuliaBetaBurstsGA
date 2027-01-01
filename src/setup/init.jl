# Loads the code and config/ga, and starts the log (ga_log.txt).
# Included by main.jl, restart.jl and the scripts.

include(joinpath(@__DIR__, "activate_project.jl"))

using LinearAlgebra, Random, Parameters, Dates, MAT, DelimitedFiles, JSON3,
      ProgressMeter, Statistics, DSP, StatsBase, JLD2

const project_root = normpath(joinpath(@__DIR__, "..", ".."))

# A run started by per_recording.jl stops when that process stops, even if it
# is killed (Linux: the kernel sends this process SIGKILL when its parent dies).
# SIGKILL, because a GA busy in its threads can hang on exit after SIGTERM.
# Nothing is lost: a restart carries on from the last finished generation.
if get(ENV, "GA_STOP_WITH_PARENT", "") == "1" && Sys.islinux()
    const PR_SET_PDEATHSIG = 1
    ccall(:prctl, Cint, (Cint, Culong), PR_SET_PDEATHSIG, 9)   # 9 = SIGKILL
end

const PENALTY_FITNESS = 1e9

# Trials are already run in parallel on Julia threads; BLAS threads on top
# of that only compete for the same cores (about 30% slower HMM fits).
Threads.nthreads() > 1 && BLAS.set_num_threads(1)

include(joinpath(project_root, "src", "load_code.jl"))

# config/ga, checked (see src/settings/load_config.jl), with any
# --section.key=value overrides from the command line applied
const cfg = load_config(; args = ARGS)

# a run that is carried on, or a fit that starts from an older run, keeps that run's settings
carry_on_settings!(cfg, basename(PROGRAM_FILE), project_root; args = ARGS)

# which synaptic currents make up the model's output signal ([solver]
# output_currents) and the band it is filtered to ([solver] output_band)
set_output_currents!(cfg["solver"]["output_currents"])
set_output_band!(cfg["solver"]["output_band"])

# how bursts are found ([bursts], [hmm], [threshold]) and output options ([output])
const burst_options   = burst_options_from_config(cfg)
const SAVE_TIMESERIES = get(get(cfg, "output", Dict()), "save_timeseries", false)
const fitness_options = fitness_options_from_config(cfg)

# how many populations a node has, which parameters are coded on a log10 scale, which gap
# junctions are fitted ([genotype]), and whether its noise has a slow gate ([gate])
# and a thalamic pair drives it ([thalamus])
set_populations!(cfg["genotype"]["populations"])
set_log_scaled!(cfg["genotype"]["log_scale"])
set_gap_junctions!(cfg["genotype"]["gap_junctions"])
set_slow_inputs!(cfg["genotype"]["slow_inputs"])
set_min_noise!(cfg["genotype"]["min_noise"])
set_noise_gate!(cfg["gate"]["mode"]; recordings = cfg["gate"]["recordings"], start_depth = cfg["gate"]["start_depth"],
                start_timescale = cfg["gate"]["start_timescale"])
set_thalamus!(cfg["thalamus"]["mode"]; start_strength = cfg["thalamus"]["start_strength"],
              recordings = cfg["thalamus"]["recordings"], start_strengths = cfg["thalamus"]["start_strengths"],
              start_loops = cfg["thalamus"]["start_loops"], max_round_trip = cfg["thalamus"]["max_round_trip"])

const ga_settings = ga_settings_from_config(cfg; project_root)
const sampling_rate = ga_settings.sampling_rate

# Where the GA writes its generations ([output] out_dir, default runs/GA_data; set it
# to run several GAs side by side, e.g. one per MEG recording) and where it
# reads the MEG reference (one folder per burst method, see meg_reference_dir).
const ga_data_dir  = ga_settings.ga_data_dir
const meg_data_dir = ga_settings.meg_data_dir
basename(PROGRAM_FILE) == "make_meg_reference.jl" || check_reference_settings(meg_data_dir, cfg)

# The log goes in logs/ for the usual GA_data run, and inside
# the output folder for any other, so runs side by side keep separate logs.
# Scripts can set LOG_NAME before including this file (sweep.jl uses its own log)
const log_dir = ga_data_dir == path_in_project(project_root, "GA_data") ? joinpath(project_root, LOGS_FOLDER) : ga_data_dir
logger_init(log_dir; filename = @isdefined(LOG_NAME) ? LOG_NAME : "ga_log.txt")
