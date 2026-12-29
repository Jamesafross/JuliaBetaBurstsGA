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

# config/ga, checked (see src/io/load_config.jl), with any
# --section.key=value overrides from the command line applied
const cfg = load_config(; args = ARGS)

# A run that is carried on (restart.jl, and pipeline.jl, which carries on the
# run in its folder) keeps what its fitness compares with
# (keep_fitness_target_of_run!), the [fitness] width and E-beta settings, the
# [solver] output_currents, the burst method and the gap junctions it started
# with (width_weight 0, e_beta_weight 0, "all", "hmm" and "all" for runs started before these existed; see
# keep_width_weight_of_run!, keep_e_beta_of_run!, keep_output_currents_of_run!,
# keep_bursts_of_run! and keep_gap_junctions_of_run!), and always its number of
# populations (keep_populations_of_run!) and, unless told otherwise, how S is connected (keep_slow_inputs_of_run!)
# and whether E adapts (keep_adaptation_of_run!; a new CMA-ES fit or search from an older run has adaptation).
# A sweep around a phenotype of a run (sweep.jl with sweep.center) takes all of these from that run, and so does
# CMA-ES started from a run folder (cmaes.jl with cmaes.start) and search.jl (search_settings_run), with its trials
# too (keep_trials_of_run!).
const source_run =
    basename(PROGRAM_FILE) in ("restart.jl", "pipeline.jl") ? joinpath(project_root, cfg["output"]["out_dir"]) :
    basename(PROGRAM_FILE) == "sweep.jl" && !isempty(cfg["sweep"]["center"]) ?
        run_folder_of(path_in_project(project_root, cfg["sweep"]["center"])) :
    basename(PROGRAM_FILE) == "cmaes.jl" ? started_from_run(cfg["cmaes"]["start"], project_root) :
    basename(PROGRAM_FILE) == "search.jl" ? search_settings_run(cfg, project_root) : nothing
# A stopped one of these two is carried on with the settings it has saved, also if the defaults have changed since.
const carried_on_run = basename(PROGRAM_FILE) == "search.jl" || (basename(PROGRAM_FILE) == "cmaes.jl" && source_run !== nothing) ?
    started_from_run(cfg[basename(PROGRAM_FILE) == "search.jl" ? "search" : "cmaes"]["out_dir"], project_root) : nothing
const run_with_settings = carried_on_run === nothing ? source_run : carried_on_run
if run_with_settings !== nothing
    todays_fitness = deepcopy(cfg["fitness"])
    for keep! in (keep_fitness_target_of_run!, keep_width_weight_of_run!, keep_e_beta_of_run!, keep_output_currents_of_run!,
                  keep_output_band_of_run!, keep_bursts_of_run!, keep_gap_junctions_of_run!, keep_populations_of_run!,
                  keep_slow_inputs_of_run!)
        keep!(cfg, run_with_settings; args = ARGS)
    end
    if basename(PROGRAM_FILE) in ("cmaes.jl", "search.jl")      # a new fit, simulated like that run
        keep_trials_of_run!(cfg, run_with_settings; args = ARGS, carried_on = carried_on_run !== nothing)
        carried_on_run === nothing && update_old_fitness!(cfg, run_with_settings, todays_fitness; args = ARGS)
    else
        keep_adaptation_of_run!(cfg, run_with_settings; args = ARGS)
    end
end

# These carry on by themselves when their output folder already holds a run,
# so they keep its output filter, how S is connected and whether E adapts too.
const RESUMABLE_PROGRAMS = Dict("restart.jl" => "output", "pipeline.jl" => "output", "cmaes.jl" => "cmaes",
                                "abc.jl" => "abc", "sweep.jl" => "sweep", "search.jl" => "search")    # program => section with its out_dir
if haskey(RESUMABLE_PROGRAMS, basename(PROGRAM_FILE))
    section = RESUMABLE_PROGRAMS[basename(PROGRAM_FILE)]
    keep_output_band_of_run!(cfg, joinpath(project_root, cfg[section]["out_dir"]); args = ARGS)
    keep_slow_inputs_of_run!(cfg, joinpath(project_root, cfg[section]["out_dir"]); args = ARGS)
    keep_adaptation_of_run!(cfg, joinpath(project_root, cfg[section]["out_dir"]); args = ARGS)
end

# which synaptic currents make up the model's output signal ([solver]
# output_currents) and the band it is filtered to ([solver] output_band)
set_output_currents!(cfg["solver"]["output_currents"])
set_output_band!(cfg["solver"]["output_band"])

# how bursts are found ([bursts], [hmm], [threshold]) and output options ([output])
const burst_options   = burst_options_from_config(cfg)
const SAVE_TIMESERIES = get(get(cfg, "output", Dict()), "save_timeseries", false)
const fitness_options = fitness_options_from_config(cfg)

# how many populations a node has, which parameters are coded on a log10 scale, and which gap
# junctions are fitted ([genotype])
basename(PROGRAM_FILE) == "pipeline.jl" && cfg["genotype"]["populations"] == 3 &&
    error("pipeline.jl does not run nodes with a third population yet: use main.jl with genotype.populations = 3, then network_fit.jl")
set_populations!(cfg["genotype"]["populations"])
set_log_scaled!(cfg["genotype"]["log_scale"])
set_gap_junctions!(cfg["genotype"]["gap_junctions"])
set_slow_inputs!(cfg["genotype"]["slow_inputs"])
set_adaptation!(cfg["genotype"]["adaptation"])
basename(PROGRAM_FILE) == "restart.jl" && cfg["genotype"]["populations"] == 3 && cfg["genotype"]["slow_inputs"] == "all" &&
    isfile(joinpath(run_with_settings, "config_latest.toml")) &&
    get(get(TOML.parsefile(joinpath(run_with_settings, "config_latest.toml")), "genotype", Dict()), "slow_inputs", "excitatory") == "excitatory" &&
    error("this run started before S had inhibition, gap junctions and fast synapses onto I: its nodes are outside the bounds of the model " *
          "with them. Start a new run (main.jl with another output.out_dir), or leave out genotype.slow_inputs=all to carry this one on as it was")
basename(PROGRAM_FILE) == "restart.jl" && cfg["genotype"]["populations"] == 3 && cfg["genotype"]["adaptation"] &&
    !keep_adaptation_of_run!(Dict("genotype" => Dict{String,Any}("adaptation" => true)), run_with_settings)["genotype"]["adaptation"] &&
    error("this run started before E had adaptation: its nodes have no genes for it. Start a new run (main.jl with another " *
          "output.out_dir), or leave out genotype.adaptation=true to carry this one on as it was")

const ga_settings = ga_settings_from_config(cfg; project_root)
const sampling_rate = ga_settings.sampling_rate

# Where the GA writes its generations ([output] out_dir, default GA_data; set it
# to run several GAs side by side, e.g. one per MEG recording) and where it
# reads the MEG reference (one folder per burst method, see meg_reference_dir).
const ga_data_dir  = ga_settings.ga_data_dir
const meg_data_dir = ga_settings.meg_data_dir
basename(PROGRAM_FILE) == "make_meg_reference.jl" || check_reference_settings(meg_data_dir, cfg)

# The log goes in the repository folder for the usual GA_data run, and inside
# the output folder for any other, so runs side by side keep separate logs.
# Scripts can set LOG_NAME before including this file (sweep.jl uses its own log)
const log_dir = ga_data_dir == joinpath(project_root, "GA_data") ? project_root : ga_data_dir
mkpath(log_dir)
logger_init(log_dir; filename = @isdefined(LOG_NAME) ? LOG_NAME : "ga_log.txt")
