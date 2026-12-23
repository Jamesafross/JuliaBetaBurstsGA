# Two-stage fit: run the single-node GA, then switch by itself to the
# whole-brain network fit (network_fit.jl, CMA-ES) from the GA's best
# phenotype.
#
#   julia -t auto programs/pipeline.jl [--section.key=value ...]          new run, or carry on a stopped one
#   julia -t auto programs/pipeline.jl GEN [--section.key=value ...]      take over an existing GA run at GEN
#   julia -t auto programs/pipeline.jl network [GEN]                       switch now: network fit from the best
#                                                                 elite of GA_data/generations/Gen<GEN> (default: latest)
#
# The GA hands over when the first [pipeline] condition in config/ga/pipeline.toml is
# met: a target fitness, a plateau, or a maximum number of generations
# (see src/ga/pipeline.jl). The check uses the best elite's mean fitness over
# all its scores, not one lucky score. The switch is logged (ga_log.txt),
# printed, and emailed if [email] is enabled.
#
# Taking over at GEN works like restart.jl GEN: the phenotypes saved in
# GA_data/generations/Gen<GEN-1> are re-scored as generation GEN and the GA carries on;
# the plateau count starts again from there.
#
# Carrying on: progress is saved in GA_data/pipeline_state.json after every
# generation. Rerunning pipeline.jl (no GEN) restarts the GA after the last
# finished generation, or carries on the network fit (which saves its own
# state) if the switch has already happened. Delete pipeline_state.json for a
# fresh run.
#
# The network fit runs as its own Julia process with config/network (and
# network.local.toml), plus --model.phenotype set to the GA's best phenotype
# (saved as GA_data/pipeline_start_phenotype.json) and --fit.out_dir set to
# [pipeline] network_out_dir, and the GA's burst settings. Its log is network_fit_log.txt.

include(joinpath(@__DIR__, "..", "src", "setup", "init.jl"))

const STATE_PATH = joinpath(ga_data_dir, "pipeline_state.json")
const START_PHENOTYPE_PATH = joinpath(ga_data_dir, "pipeline_start_phenotype.json")

pipeline_config = settings_from_section(cfg, "pipeline", DEFAULT_PIPELINE_SETTINGS)
pipeline_settings = merge(pipeline_config, (
    max_generations = pipeline_config.max_generations == 0 ? ga_settings.num_generations :
                      pipeline_config.max_generations,))

"""Print a message and write it to the log."""
function announce(message::AbstractString)
    println(message); flush(stdout)
    log_info(message)
end

"""
    switch_to_network!(state, gen, population, reason)

Record the hand-over in `state`: save the best elite of `population`
(generation `gen`) as the network fit's starting phenotype, save the state,
announce why, and send an email.
"""
function switch_to_network!(state, gen, population, reason)
    phenotype, index = best_elite(population; min_evaluations = pipeline_settings.min_evaluations)
    if phenotype === nothing
        # nothing scored often enough (e.g. a very short run): take the best mean
        phenotype, index = select_top_best(population)
    end
    save_phenotype_json(phenotype, START_PHENOTYPE_PATH)
    state["stage"] = "network"
    state["switch"] = Dict(
        "generation"      => gen,
        "reason"          => reason,
        "phenotype"       => relpath(joinpath(generation_dir(ga_data_dir, gen), "Phenotype$(index)"), project_root),
        "mean_fitness"    => mean_fitness(phenotype),
        "n_evaluations"   => length(phenotype.fitness_history),
        "start_phenotype" => relpath(START_PHENOTYPE_PATH, project_root),
        "time"            => string(now()),
    )
    save_pipeline_state(STATE_PATH, state)

    message = "Pipeline: switching from the GA to the network fit after generation $gen.\n" *
              "  Why: $reason\n" *
              "  Starting phenotype: Phenotype$index of Gen$gen, mean fitness " *
              "$(round(mean_fitness(phenotype); digits = 3)) over $(length(phenotype.fitness_history)) scores\n" *
              "  Network fit output: $(pipeline_settings.network_out_dir)"
    announce(message)
    send_pipeline_email(ga_settings.email, "Switched to the network fit after GA generation $gen", message)
end

"""
    ga_stage!(state, first_gen, population)

Run the GA from generation `first_gen` until `switch_reason` says to stop,
recording each generation's best elite mean fitness in `state`.
"""
function ga_stage!(state, first_gen, population)
    first_gen > pipeline_settings.max_generations &&
        error("the GA would start at generation $first_gen, after [pipeline] max_generations " *
              "($(pipeline_settings.max_generations)); raise it to carry on")
    announce("Pipeline: GA from generation $first_gen; switching at the first of " *
             "target $(pipeline_settings.target_fitness == 0 ? "off" : pipeline_settings.target_fitness), " *
             "plateau $(pipeline_settings.plateau_generations == 0 ? "off" :
                        "$(pipeline_settings.plateau_generations) generations"), " *
             "generation $(pipeline_settings.max_generations)")

    function stop_after(gen, population)
        best, _ = best_elite(population; min_evaluations = pipeline_settings.min_evaluations)
        push!(state["generations"], gen)
        push!(state["best_means"], best === nothing ? NaN : mean_fitness(best))
        save_pipeline_state(STATE_PATH, state)
        reason = switch_reason(state["best_means"], pipeline_settings; n_generations_done = gen)
        reason === nothing && return false
        switch_to_network!(state, gen, population, reason)
        return true
    end

    run_ga!(population, first_gen:pipeline_settings.max_generations, ga_settings; stop_after)
end

"""
    network_stage!(state)

Run network_fit.jl as its own Julia process from the saved starting
phenotype. If its output folder already holds a fit, network_fit.jl carries
it on.
"""
function network_stage!(state)
    threads = pipeline_settings.network_threads == 0 ? Threads.nthreads() : pipeline_settings.network_threads
    command = `$(Base.julia_cmd()) -t $threads --project=$project_root $(joinpath(project_root, "programs", "network_fit.jl"))
               --model.phenotype=$(state["switch"]["start_phenotype"])
               --fit.out_dir=$(pipeline_settings.network_out_dir)
               $(burst_override_args(cfg))`
    announce("Pipeline: running the network fit: $command")
    run(command)

    state["stage"] = "done"
    save_pipeline_state(STATE_PATH, state)
    message = "Pipeline: network fit finished; results in $(pipeline_settings.network_out_dir)"
    announce(message)
    send_pipeline_email(ga_settings.email, "Network fit finished", message)
end

"""
    latest_finished_generation(ga_data_dir) -> Int

The highest `g` with a `GA_data/generations/Gen<g>/gen_info.json`, i.e. the last
generation the GA finished and saved.
"""
function latest_finished_generation(ga_data_dir::AbstractString)
    finished = finished_generations(ga_data_dir)
    isempty(finished) && error("no finished GA generation (Gen<g>/gen_info.json) in $ga_data_dir")
    return maximum(finished)
end

# ---------------------------------------------------------------------------

mkpath(ga_data_dir)
log_info("Config saved to " * save_config_used(cfg, ga_data_dir))
args = script_args()
state = load_pipeline_state(STATE_PATH)

if !isempty(args) && args[1] == "network"
    # switch now, by hand, from a finished GA generation (the latest by default)
    gen = length(args) >= 2 ? parse(Int, args[2]) : latest_finished_generation(ga_data_dir)
    population = make_population_from_data(generation_dir(ga_data_dir, gen), ga_settings.pop_size)
    state = Dict{String,Any}("stage" => "ga", "generations" => Int[], "best_means" => Float64[])
    switch_to_network!(state, gen, population, "switched by hand (pipeline.jl network $gen)")
elseif !isempty(args)
    # take over an existing GA run at generation GEN
    first_gen = parse(Int, args[1])
    state = Dict{String,Any}("stage" => "ga", "generations" => Int[], "best_means" => Float64[])
    population = make_population_from_data(generation_dir(ga_data_dir, first_gen - 1), ga_settings.pop_size)
    replace_duplicates_with_random!(population, first_gen - 1)
    ga_stage!(state, first_gen, population)
elseif state["stage"] == "ga" && !isempty(state["generations"])
    # carry on after the last finished generation
    last_gen = last(state["generations"])
    announce("Pipeline: carrying on the GA after generation $last_gen ($STATE_PATH)")
    population = make_population_from_data(generation_dir(ga_data_dir, last_gen), ga_settings.pop_size)
    replace_duplicates_with_random!(population, last_gen)
    ga_stage!(state, last_gen + 1, population)
elseif state["stage"] == "ga"
    ga_stage!(state, 1, init_population(ga_settings.pop_size; init_gen = 0))
end

if state["stage"] == "network"
    network_stage!(state)
elseif state["stage"] == "done"
    announce("Pipeline: already finished (network fit in $(pipeline_settings.network_out_dir)). " *
             "Delete $STATE_PATH to start again.")
end
