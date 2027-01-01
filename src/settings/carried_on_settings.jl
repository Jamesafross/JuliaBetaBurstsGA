# The settings a run started with. A run that is carried on, or a new fit that starts from an
# older run, takes them from the config_latest.toml in that run's folder, so its fitness values
# stay comparable and its nodes keep the same parameters.

"""
Settings a run keeps when it is carried on, as (section, key) => the value for a run saved
before that setting existed (`nothing`: the value in today's config). `[fitness] stats` and
`weights`, `[threshold]` and `[genotype] populations` have rules of their own; see
`keep_settings_of_run!`.
"""
const KEPT_SETTINGS = [
    # what the model's bursts are compared with
    ("fitness", "reference") => "",
    ("fitness", "recording") => 0,
    ("fitness", "recordings") => 0,
    ("fitness", "match") => "distribution",
    ("fitness", "scale") => nothing,
    ("fitness", "regions") => "all",
    ("fitness", "long_burst_ms") => 230.0,
    # extra fitness terms
    ("fitness", "width_weight") => 0.0,
    ("fitness", "width_weights") => Float64[],
    ("fitness", "width_from_generation") => 0,
    ("fitness", "e_beta_weight") => 0.0,
    ("fitness", "e_beta_band") => [13.0, 30.0],
    ("fitness", "beta_share_target") => 0.0,
    ("fitness", "near_hopf_weight") => 0.0,
    ("fitness", "near_hopf_decay_rate") => 3.0,
    ("fitness", "rates_weight") => 0.0,
    ("fitness", "max_rate_E") => 10.0,
    ("fitness", "max_rate_S") => 20.0,
    ("fitness", "min_rate") => 0.0,
    ("fitness", "min_rate_E") => 0.0,
    ("fitness", "min_loop_gain") => 0.0,
    # the output signal and the bursts found in it
    ("solver", "output_currents") => "all",
    ("solver", "output_band") => Float64[],
    ("bursts", "method") => "hmm",
    ("bursts", "n_surrogates") => nothing,
    # which parameters the node has
    ("genotype", "gap_junctions") => "all",
    ("genotype", "slow_inputs") => "excitatory",
    ("genotype", "min_noise") => 0.0001,
    ("genotype", "wide_damping") => false,
    ("gate", "mode") => "off",
    ("gate", "recordings") => nothing,
    ("gate", "start_depth") => nothing,
    ("gate", "start_timescale") => nothing,
    ("thalamus", "mode") => "off",
    ("thalamus", "start_strength") => nothing,
    ("thalamus", "recordings") => nothing,
    ("thalamus", "start_strengths") => nothing,
    ("thalamus", "start_loops") => nothing,
    ("thalamus", "max_round_trip") => 90.0,
]

"""The settings that say how trials are simulated. A new fit from an older run takes them from that run."""
const TRIAL_SETTINGS = [("solver", key) => nothing for key in ("dt", "buffer_period", "sampling_rate", "trial_duration_ms")]

"""
The settings that say how large a search is. A search from scratch with `[search] settings_from` another search from
scratch takes them from that one, and a search that is carried on from itself (`keep_search_size!`).
"""
const SEARCH_SIZE_SETTINGS = [
    [("sweep", key) => nothing for key in ("n_screen", "num_trials", "trial_duration_ms")];
    [("search", key) => nothing for key in ("n_sweep", "n_starts", "min_distance", "first_generations", "extra_generations", "score_generations")];
    [("cmaes", key) => nothing for key in ("population_size", "num_generations", "sigma0", "mean_trials_factor")]]

"""Whether `args` has an override `--section.key=...`."""
is_given(args, section, key) = any(startswith("--$section.$key="), args)

"""The settings saved in a run folder, or `nothing` if it holds none (a new run)."""
function saved_settings(run_dir::AbstractString)
    path = joinpath(run_dir, "config_latest.toml")
    return isfile(path) ? TOML.parsefile(path) : nothing
end

"""
    keep_settings!(cfg, saved, settings; args = String[]) -> cfg

Set each of `settings` (as in `KEPT_SETTINGS`) in `cfg` to its value in `saved`. A
`--section.key=...` in `args` wins.
"""
function keep_settings!(cfg::AbstractDict, saved::AbstractDict, settings; args = String[])
    for ((section, key), value_before) in settings
        is_given(args, section, key) && continue
        value = setting(saved, section, key, value_before)
        value === nothing && continue
        cfg[section][key] = convert(typeof(cfg[section][key]), value)
    end
    return cfg
end

"""
    keep_settings_of_run!(cfg, run_dir; args = String[], only = nothing, new_nodes = false) -> cfg

Give `cfg` the settings that the run in `run_dir` started with: the `KEPT_SETTINGS` (or just
those named in `only`, a list of (section, key)), and

- `[fitness] stats` with their `weights`, kept or replaced together as there is one weight per statistic;
- `[threshold]`, with the Hilbert envelope for a threshold run from before there were wavelets;
- `[genotype] populations`, 2 for a run from before there was a choice. The run's nodes have no
  genes for another number, so another one in `args` is an error, unless the fit draws `new_nodes`.

Otherwise a `--section.key=...` in `args` wins. Nothing changes if `run_dir` holds no saved
settings (a new run).
"""
function keep_settings_of_run!(cfg::AbstractDict, run_dir::AbstractString; args = String[], only = nothing, new_nodes::Bool = false)
    saved = saved_settings(run_dir)
    saved === nothing && return cfg
    todays_band = cfg["solver"]["output_band"]
    keep_settings!(cfg, saved, only === nothing ? KEPT_SETTINGS : filter(kept -> first(kept) in only, KEPT_SETTINGS); args)
    band = cfg["solver"]["output_band"]
    band == todays_band ||
        println("Output filter: ", isempty(band) ? "none" : "$(band[1])-$(band[2]) Hz", ", as $run_dir started with. ",
                "Use a new out_dir, or --solver.output_band=..., to change it.")
    only === nothing || return cfg

    fitness = get(saved, "fitness", Dict{String,Any}())
    if haskey(fitness, "stats") && !is_given(args, "fitness", "stats") && !is_given(args, "fitness", "weights")
        cfg["fitness"]["stats"] = String.(fitness["stats"])
        cfg["fitness"]["weights"] = Float64.(get(fitness, "weights", ones(length(fitness["stats"]))))
    end

    threshold = get(saved, "threshold", Dict{String,Any}())
    isempty(threshold) || get!(threshold, "envelope", "hilbert")
    keep_settings!(cfg, saved, [("threshold", key) => nothing for key in keys(cfg["threshold"])]; args)

    populations = setting(saved, "genotype", "populations", 2)
    new_nodes && is_given(args, "genotype", "populations") && return cfg
    is_given(args, "genotype", "populations") && cfg["genotype"]["populations"] != populations &&
        throw(ArgumentError("the run in $run_dir has $populations populations: start a new one, with another " *
                            "output.out_dir, for $(cfg["genotype"]["populations"])"))
    cfg["genotype"]["populations"] = populations
    return cfg
end

"""
    keep_node_of_run!(cfg, run_dir; args = String[]) -> cfg

Only the settings that say which parameters a node has (`[genotype] populations`, `gap_junctions`,
`slow_inputs`, `min_noise` and `wide_damping`, `[gate]` and `[thalamus]`), from the run in `run_dir`: for a new fit that starts from one of its nodes.
A `--genotype.<key>=...` `--gate.<key>=...` or `--thalamus.<key>=...` in `args` wins.
"""
function keep_node_of_run!(cfg::AbstractDict, run_dir::AbstractString; args = String[])
    saved = saved_settings(run_dir)
    saved === nothing && return cfg
    node_settings = filter(kept -> first(first(kept)) in ("genotype", "gate", "thalamus"), KEPT_SETTINGS)
    return keep_settings!(cfg, saved, [node_settings; ("genotype", "populations") => 2]; args)
end

"""
    keep_trials_of_run!(cfg, run_dir; args = String[], carried_on = false) -> cfg

Simulate as the run in `run_dir` did: its `TRIAL_SETTINGS` and, if it was a CMA-ES run or is
`carried_on`, its `[cmaes] num_trials`. A run that is carried on also keeps its `mean_trials_factor`
(1 before that setting existed), as more trials lower a fitness a little. A `--section.key=...` in `args` wins.
"""
function keep_trials_of_run!(cfg::AbstractDict, run_dir::AbstractString; args = String[], carried_on::Bool = false)
    saved = saved_settings(run_dir)
    keep_settings!(cfg, saved, TRIAL_SETTINGS; args)
    (carried_on || isfile(joinpath(run_dir, "cmaes_state.json"))) &&
        keep_settings!(cfg, saved, [("cmaes", "num_trials") => nothing]; args)
    carried_on && keep_settings!(cfg, saved, [("cmaes", "mean_trials_factor") => 1]; args)
    return cfg
end

"""
    keep_search_size!(cfg, run_dir; args = String[]) -> cfg

With `run_dir` a search from scratch (a folder with a `Sweep` in it) or a CMA-ES run in one: search as widely and for as
long as that one did (`SEARCH_SIZE_SETTINGS`), and say so. A `--section.key=...` in `args` wins.
"""
function keep_search_size!(cfg::AbstractDict, run_dir::AbstractString; args = String[])
    folder = abspath(run_dir)
    isdir(joinpath(folder, "Sweep")) || (folder = dirname(folder))
    isdir(joinpath(folder, "Sweep")) || return cfg
    keep_settings!(cfg, saved_settings(run_dir), SEARCH_SIZE_SETTINGS; args)
    sweep, search, cmaes = cfg["sweep"], cfg["search"], cfg["cmaes"]
    println("As large a search as $(basename(folder)): sweep of $(search["n_sweep"]) nodes, $(sweep["num_trials"]) trials of ",
            "$(fmt(sweep["trial_duration_ms"] / 1000)) s; CMA-ES from $(search["n_starts"]) starts, $(cmaes["population_size"]) candidates, up to $(cmaes["num_generations"]) generations")
    return cfg
end

"""
    keep_comparable!(cfg, saved; args = String[]) -> cfg

For a search from scratch with the settings `saved` of a run with a gate or thalamic input, but without any itself: what came with that input and is
not about it stays, so that the two fits differ only in the input. That is the range of ΔE (`[genotype] wide_damping`), and scoring against
each recording or group one by one (`[fitness] recordings`). A `--section.key=...` in `args` wins.
"""
function keep_comparable!(cfg::AbstractDict, saved::AbstractDict; args = String[])
    has_input(settings) = setting(settings, "gate", "mode", "off") != "off" || setting(settings, "thalamus", "mode", "off") != "off"
    has_input(saved) && !has_input(cfg) || return cfg
    is_given(args, "genotype", "wide_damping") || (cfg["genotype"]["wide_damping"] = true)
    by_gate = setting(saved, "gate", "mode", "off") == "per_recording"
    if !is_given(args, "fitness", "recordings") && (by_gate || thalamus_per_recording(setting(saved, "thalamus", "mode", "off")))
        cfg["fitness"]["recordings"] = setting(saved, by_gate ? "gate" : "thalamus", "recordings", 3)
    end
    println("No gate or thalamic input, and the rest as in the run with one: ΔE up to $GATED_ΔE_MAX",
            cfg["fitness"]["recordings"] > 1 ? ", and scored against each of the $(cfg["fitness"]["recordings"]) recordings or groups" : "")
    return cfg
end

"""
The run folder that a phenotype file, `Gen<g>` folder or run folder is in (the first one going up
that has a `config_latest.toml`), or `nothing`.
"""
function run_folder_of(path::AbstractString)
    folder = abspath(path)
    for _ in 1:5        # run/generations/Gen<g>/Phenotype<i>/phenotype<i>.json is the deepest
        isfile(joinpath(folder, "config_latest.toml")) && return folder
        folder = dirname(folder)
    end
    return nothing
end

"""
    output_settings_of_phenotype(phenotype_path, default) -> (; output_currents, output_band)

The `[solver]` settings of the output signal that the phenotype at
`phenotype_path` (a file, a `Gen<g>` folder or a run folder) was fitted with,
from the `config_latest.toml` of its run. A run older than a setting used
`"all"` currents and no filter (`[]`). If there is no saved config above the
phenotype, they are those of `default` (a `[solver]` section).
"""
function output_settings_of_phenotype(phenotype_path::AbstractString, default::AbstractDict)
    settings_in(solver) = (output_currents = String(get(solver, "output_currents", "all")),
                           output_band = Float64.(get(solver, "output_band", Float64[])))
    run_folder = run_folder_of(phenotype_path)
    run_folder === nothing && return settings_in(default)
    return settings_in(get(TOML.parsefile(joinpath(run_folder, "config_latest.toml")), "solver", Dict{String,Any}()))
end

"""
    started_from_run(start, project_root) -> run folder or nothing

The run folder that `start` (`[cmaes] start` or `[search] start`) names (the best CMA-ES run of a search's folder), or `nothing` if it is
anything else (a phenotype file, a `Gen<g>` folder, several nodes, ...).
"""
function started_from_run(start::AbstractString, project_root::AbstractString)
    start in ("", "ga_best") && return nothing
    folder = find_run(project_root, start)
    folder = best_run_in(folder)
    return isfile(joinpath(folder, "config_latest.toml")) ? folder : nothing
end

"""
    search_settings_run(cfg, project_root) -> run folder or nothing

The run whose settings search.jl uses: `[search] settings_from`, or else `start` if that is a run folder.
"""
function search_settings_run(cfg::AbstractDict, project_root::AbstractString)
    from = cfg["search"]["settings_from"]
    isempty(from) && return started_from_run(cfg["search"]["start"], project_root)
    folder = started_from_run(from, project_root)
    folder === nothing && throw(ArgumentError("search.settings_from: $from is not a run folder (it has no config_latest.toml)"))
    return folder
end

"""
    update_old_fitness!(cfg, run_dir, today; args = String[]) -> cfg

A new fit that takes its settings from the run in `run_dir` follows that run's fitness, except
for what did not exist yet or was changed for good since. `today` is the `[fitness]` section
before that run's settings were taken. From it come

- the firing-rate settings (`rates_weight`, `max_rate_E`, `max_rate_S`, `min_rate`, `min_rate_E`, `min_loop_gain`)
  that the run has not saved;
- for a run from before `min_rate`, the weights of the statistics that `today` has too: since
  then duration and rate, which are one statistic, count half.

A run that has them all is followed. `--fitness.<key>=...` in `args` wins.
"""
function update_old_fitness!(cfg::AbstractDict, run_dir::AbstractString, today::AbstractDict; args = String[])
    saved = get(TOML.parsefile(joinpath(run_dir, "config_latest.toml")), "fitness", Dict{String,Any}())
    fitness = cfg["fitness"]
    for key in ("rates_weight", "max_rate_E", "max_rate_S", "min_rate", "min_rate_E", "min_loop_gain")
        haskey(saved, key) || (fitness[key] = today[key])
    end
    given(key) = any(arg -> startswith(arg, "--fitness.$key="), args)
    if !haskey(saved, "min_rate") && !given("weights")
        todays_weights = Dict(zip(today["stats"], today["weights"]))
        fitness["weights"] = [get(todays_weights, stat, weight) for (stat, weight) in zip(fitness["stats"], fitness["weights"])]
        println("Fitness weights: ", join(("$stat $weight" for (stat, weight) in zip(fitness["stats"], fitness["weights"])), ", "),
                " (today's, as $(basename(run_dir)) is from before they changed)")
    end
    return cfg
end

"""The statistics a fit with a gate needs, and their weights: without them its depth and timescale can hardly be told."""
const GATE_FITNESS_STATS = ["beta_spread" => 1.0, "similarity_300" => 0.5, "similarity_500" => 0.5,
                            "similarity_1000" => 0.5, "similarity_2000" => 0.5]

"""
How fast (per second) the beta rhythm of a node with a gate may die away before the near-Hopf term grows. The damped node
#10 (ΔE = 1, 10 per second) has a beta spread of 14.6 Hz, and at 15 per second (ΔE = 1.3) it has 15.0.
"""
const GATE_DECAY_RATE = 15.0

"""
    use_gate_fitness!(cfg; args = String[]) -> cfg

The fitness of a new fit with a gate ([gate] mode) or thalamic input ([thalamus] mode), except for what a `--fitness.<key>=...` in `args` says:

- the `GATE_FITNESS_STATS` are added to the statistics;
- the near-Hopf term allows a beta rhythm that dies away at up to `GATE_DECAY_RATE`, not 3 per second. Closer to a rhythm of its own
  a node has a sharp spectrum, the opposite of `beta_spread`. Without the term the best nodes have no beta rhythm at
  all: they only filter the gated noise;
- with a gate per recording or the thalamic pair, medians are compared (one node with one gate or one strength of input can't
  spread like 78 regions), and those of the
  regions with long bursts, where there is waxing and waning to fit (all regions with a `reference` of its own).
"""
function use_gate_fitness!(cfg::AbstractDict; args = String[])
    cfg["gate"]["mode"] == "off" && cfg["thalamus"]["mode"] == "off" && return cfg
    fitness = cfg["fitness"]
    given(key) = is_given(args, "fitness", key)
    if !given("stats") && !given("weights")
        for (stat, weight) in GATE_FITNESS_STATS
            stat in fitness["stats"] && continue
            push!(fitness["stats"], stat)
            push!(fitness["weights"], weight)
            isempty(fitness["width_weights"]) || push!(fitness["width_weights"], 1.0)
        end
    end
    given("near_hopf_decay_rate") || (fitness["near_hopf_decay_rate"] = max(fitness["near_hopf_decay_rate"], GATE_DECAY_RATE))
    if cfg["gate"]["mode"] == "per_recording" || cfg["thalamus"]["mode"] != "off"
        given("match") || (fitness["match"] = "typical")
        # with groups of people ([fitness] reference) all regions: many people have none with long bursts
        given("regions") || (fitness["regions"] = isempty(fitness["reference"]) ? "long" : "all")
        given("recording") || (fitness["recording"] = 0)
    end
    println("Fitness for a node with slow input: ", join(fitness["stats"], ", "), "; a beta rhythm that dies away at up to ",
            fitness["near_hopf_decay_rate"], "/s (weight ", fitness["near_hopf_weight"], "); ", fitness["match"], " values of ", fitness["regions"] == "long" ? "the regions with long bursts" : "all regions")
    return cfg
end

"""
    run_of_start_node(start, project_root) -> run folder or nothing

The run that the node(s) of `[cmaes] start` or `[search] start` are from (the first one, if there are several).
"""
function run_of_start_node(start::AbstractString, project_root::AbstractString)
    isempty(start) && return nothing
    node = start == "ga_best" ? "GA_data" : String(strip(first(split(start, ","))))
    return run_folder_of(find_run(project_root, node))
end

"""The scripts that look at the GA run in `[output] out_dir`."""
const SCRIPTS_ABOUT_A_RUN = ("generation_report.jl", "fitness_of_phenotype.jl", "population_diversity.jl", "gene_edges.jl")

"""
    run_looked_at(cfg, program, project_root, args) -> run folder or nothing

The run that a script reads nodes from: the one it is given (`fitness_floor.jl`, `person_gates.jl`, `thalamus_sweep.jl`, `beta_share.jl`, `trial_noise.jl`, `rescore_phenotypes.jl`:
that of the first file), or the one in `[output] out_dir`.
"""
function run_looked_at(cfg::AbstractDict, program::AbstractString, project_root::AbstractString, args)
    given = script_args(args)
    program in ("fitness_floor.jl", "person_gates.jl", "thalamus_sweep.jl", "beta_share.jl") && !isempty(given) && return best_run_in(find_run(project_root, first(given)))
    program == "model_ladder.jl" && return ladder_reference_run(ladder_runs(project_root, given))
    if program in ("trial_noise.jl", "rescore_phenotypes.jl") && !isempty(given)
        return run_folder_of(find_run(project_root, first(given)))
    end
    program in (SCRIPTS_ABOUT_A_RUN..., "trial_noise.jl") || return nothing
    return path_in_project(project_root, cfg["output"]["out_dir"])
end

"""
    carry_on_settings!(cfg, program, project_root; args = String[]) -> cfg

Give `cfg` the settings of the run that `program` (such as `"search.jl"`) carries on or starts from:

- `restart.jl`: the run in `[output] out_dir`;
- `sweep.jl`, `cmaes.jl` and `search.jl` with an `out_dir` that already holds a run: that run (the
  last two also simulate as it did);
- `sweep.jl` around a node (`[sweep] center`): the run the node is from;
- `cmaes.jl` and `search.jl` with a run folder as `start` (or `[search] settings_from`): that run,
  with its trials too, and with today's fitness settings where it is from before they existed
  (`update_old_fitness!`). A search from scratch with `settings_from` another one is also as large
  as that one (`keep_search_size!`), can have another number of populations, and without a gate or thalamic
  input still gets what that run's brought along (`keep_comparable!`);
- `cmaes.jl` and `search.jl` with another start: only which parameters the node has
  (`keep_node_of_run!`), from the run the node is from;
- any new `cmaes.jl` or `search.jl` fit with a gate also gets the fitness terms the gate needs (`use_gate_fitness!`);
- scripts that look at a run (`run_looked_at`): that run. `rescore_phenotypes.jl` compares nodes of
  several runs under today's fitness, so it takes only which parameters they have.

It stops if the run in `out_dir` used a feature that has been removed.
"""
function carry_on_settings!(cfg::AbstractDict, program::AbstractString, project_root::AbstractString; args = String[])
    # the program's section with its out_dir
    section = get(Dict("restart.jl" => "output", "cmaes.jl" => "cmaes", "sweep.jl" => "sweep", "search.jl" => "search"),
                  program, nothing)
    if section === nothing
        run_dir = run_looked_at(cfg, program, project_root, args)
        run_dir === nothing && return cfg
        return program == "rescore_phenotypes.jl" ? keep_node_of_run!(cfg, run_dir; args) :
                                                    keep_settings_of_run!(cfg, run_dir; args)
    end
    out_dir = path_in_project(project_root, cfg[section]["out_dir"])
    saved = saved_settings(out_dir)
    saved === nothing || drop_removed_settings!(saved)      # an error if it used one of them

    source_run = program == "restart.jl" || saved !== nothing ? out_dir :
                 program == "cmaes.jl" ? started_from_run(cfg["cmaes"]["start"], project_root) :
                 program == "search.jl" ? search_settings_run(cfg, project_root) :
                 isempty(cfg["sweep"]["center"]) ? nothing :
                 run_folder_of(find_run(project_root, cfg["sweep"]["center"]))
    is_new_fit = program in ("cmaes.jl", "search.jl")
    carries_on = saved !== nothing

    if source_run !== nothing
        todays_fitness = deepcopy(cfg["fitness"])
        # a search from scratch takes no node from that run, so it can have another number of populations
        from_scratch = program == "search.jl" && !carries_on && isempty(cfg["search"]["start"])
        inputs_before = from_scratch ? saved_settings(source_run) : nothing
        keep_settings_of_run!(cfg, source_run; args, new_nodes = from_scratch)
        from_scratch && keep_comparable!(cfg, inputs_before; args)
        is_new_fit && keep_trials_of_run!(cfg, source_run; args, carried_on = carries_on)
        is_new_fit && !carries_on && update_old_fitness!(cfg, source_run, todays_fitness; args)
        program == "search.jl" && isempty(cfg["search"]["start"]) && keep_search_size!(cfg, source_run; args)
    elseif is_new_fit
        start_run = run_of_start_node(cfg[section]["start"], project_root)
        start_run === nothing || keep_node_of_run!(cfg, start_run; args)
    end
    is_new_fit && !carries_on && use_gate_fitness!(cfg; args)

    program == "restart.jl" && saved !== nothing && cfg["genotype"]["populations"] == 3 && cfg["genotype"]["slow_inputs"] == "all" &&
        setting(saved, "genotype", "slow_inputs", "excitatory") == "excitatory" &&
        error("this run started before S had inhibition, gap junctions and fast synapses onto I: its nodes are outside the bounds " *
              "of the model with them. Start a new run (main.jl with another output.out_dir), or leave out " *
              "genotype.slow_inputs=all to carry this one on as it was")
    return cfg
end
