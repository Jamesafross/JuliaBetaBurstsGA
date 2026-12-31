# Running CMA-ES on the burst fitness: the same evaluation pipeline as the GA
# (simulation, HMM bursts, fitness, early stopping, progress rows, reports,
# violins), but the next generation comes from the CMA-ES update
# (src/search/cmaes.jl) instead of selection and breeding.
#
#   bfit cmaes [--cmaes.key=value ...]
#
# Output goes to runs/CMAES_from_ga/ (settings in [cmaes] in config/ga/cmaes.toml):
#   Gen<g>/Phenotype<i>/       one folder per phenotype, as in the GA
#                              (Phenotype1 is the distribution mean when
#                              [cmaes] evaluate_mean = true)
#   Gen<g>/summary.txt, violins.png, gen_info.json
#   Gen<g>/cmaes_state.json    the state after generation g (for restarts)
#   cmaes_state.json           the latest state (a rerun carries on from it)
#   progress.csv               one row per generation

"""
    cmaes_settings_from_config(cfg; project_root) -> NamedTuple

Everything `run_cmaes!` needs, from `[cmaes]` (see config/ga/cmaes.toml) plus the
solver, early-stopping and output settings shared with the GA.
`population_size = 0` means Hansen's default `4 + ⌊3 ln n⌋`, and
`num_trials = 0` means `[ga] num_trials`.
"""
function cmaes_settings_from_config(cfg::AbstractDict; project_root::AbstractString)
    section = cfg["cmaes"]
    n_genes = length(fitted_params())
    num_trials = section["num_trials"] > 0 ? section["num_trials"] : cfg["ga"]["num_trials"]
    solver_cfg = deepcopy(cfg)
    solver_cfg["ga"]["num_trials"] = num_trials
    out_dir = path_in_project(project_root, section["out_dir"])
    start_file = section["start"]
    if start_file == "ga_best"
        start_file = try
            best_ga_phenotype_file(path_in_project(project_root, "GA_data"))
        catch e
            e isa ArgumentError || rethrow()
            @warn "cmaes.start = \"ga_best\" but there is no finished GA generation in GA_data: " *
                  "starting from the centre of the gene box instead (consider --cmaes.sigma0=0.3)"
            ""
        end
    end
    if !isempty(start_file)
        full_start = find_generation_path(path_in_project(project_root, start_file))
        start_file = started_from_run(section["start"], project_root) !== nothing ? last(load_phenotype_parameters(full_start)) :
                     isdir(full_start) ? best_phenotype_file_in_generation(full_start) : full_start
    end
    start = isempty(start_file) ? fill(0.5, n_genes) : clamp.(chromosome_from_json(start_file, project_root), 0.0, 1.0)   # an older node can be outside today's bounds
    output = cfg["output"]
    return (
        num_generations   = section["num_generations"],
        population_size   = section["population_size"] > 0 ? section["population_size"] :
                            default_cmaes_population(n_genes),
        sigma0            = section["sigma0"],
        start             = start,
        start_file        = start_file,
        evaluate_mean     = section["evaluate_mean"],
        mean_trials_factor = section["mean_trials_factor"],
        seed              = section["seed"],
        stop_spread       = section["stop_spread"],
        stagnation_generations = section["stagnation_generations"],
        stop_after_flat   = section["stop_after_flat"],
        step_halvings     = section["step_halvings"],
        score_generations = cfg["search"]["score_generations"],
        out_dir           = out_dir,
        solver_parameters = solver_parameters_from_config(solver_cfg),
        sampling_rate     = cfg["solver"]["sampling_rate"],
        meg_data_dir      = meg_reference_dir(project_root, cfg),
        early_stop        = early_stop_from_config(cfg),
        n_top             = output["n_top"],
        plots             = output["plots"],
    )
end

"""
    chromosome_from_json(path, project_root) -> Vector{Float64}

The genes of a phenotype saved as `phenotype<i>.json` (by the GA, a sweep or
CMA-ES), rebuilt from its parameter values so the current gene coding is
used. `path` may be relative to the project folder.
"""
function chromosome_from_json(path::AbstractString, project_root::AbstractString)
    full_path = path_in_project(project_root, path)
    isfile(full_path) || throw(ArgumentError("no phenotype file $full_path"))
    saved = JSON3.read(read(full_path, String))
    return chromosome_from_saved(saved)
end

"""
    best_ga_phenotype_file(ga_data_dir) -> String

The `phenotype<i>.json` of the GA's best phenotype (lowest mean fitness) in
its last finished generation (`latest_generation`).
Used for `[cmaes] start = "ga_best"`.
"""
function best_ga_phenotype_file(ga_data_dir::AbstractString)
    generation = latest_generation(ga_data_dir)
    generation === nothing && throw(ArgumentError(
        "cmaes.start = \"ga_best\": no finished GA generation in $ga_data_dir"))
    return best_phenotype_file_in_generation(generation_dir(ga_data_dir, generation))
end

"""
    best_phenotype_file_in_generation(gen_dir) -> String

The `phenotype<i>.json` of the best phenotype (lowest mean fitness) of one
finished generation folder, e.g. `GA_data/generations/Gen70`, read from its
`gen_info.json`. Used for `[cmaes] start = "GA_data/Gen70"` (either layout).
"""
function best_phenotype_file_in_generation(gen_dir::AbstractString)
    info_file = joinpath(gen_dir, "gen_info.json")
    isfile(info_file) || throw(ArgumentError("$gen_dir has no gen_info.json: is that generation finished?"))
    index = JSON3.read(read(info_file, String)).top_min.index
    return joinpath(gen_dir, "Phenotype$index", "phenotype$index.json")
end

"""Largest step size allowed: beyond this the candidates already cover the whole gene box."""
const CMAES_MAX_SIGMA = 0.5

"""
What the genes mean (parameter order and log10 coding). Saved with the
CMA-ES state, so a run is not resumed after the coding has changed.
"""
cmaes_settings_id() = Dict{String,Any}("genes" => join(string.(fitted_params()), " "),
                                       "log_scale" => fmt_log_scaled())

"""
    start_cmaes_state(settings; restart_gen = nothing) -> (state, first_gen)

The state to run from, and the first generation to run:

- `restart_gen` given: the state saved after generation `restart_gen - 1`
  (`Gen<restart_gen-1>/cmaes_state.json`), or a fresh start for 1;
- otherwise the latest state in `out_dir/cmaes_state.json` if there is one
  (a stopped run carries on);
- otherwise a fresh start at `settings.start` with step size `settings.sigma0`.
"""
function start_cmaes_state(settings; restart_gen = nothing)
    fresh() = (initial_cmaes_state(settings.start, settings.sigma0), 1)
    if restart_gen !== nothing
        restart_gen == 1 && return fresh()
        path = joinpath(generation_dir(settings.out_dir, restart_gen - 1), "cmaes_state.json")
        isfile(path) || throw(ArgumentError("cannot restart at generation $restart_gen: no $path"))
    else
        path = joinpath(settings.out_dir, "cmaes_state.json")
        isfile(path) || return fresh()
    end
    state, generation, settings_id = load_cmaes_state(path)
    settings_id == cmaes_settings_id() || throw(ArgumentError(
        "$path was saved with another gene coding ($(settings_id)); " *
        "use a new --cmaes.out_dir or the same [genotype] settings"))
    log_info("Resuming CMA-ES from $path (generation $generation)")
    return state, generation + 1
end

"""
    cmaes_population(state, candidates, gen; evaluate_mean) -> Vector{Phenotype}

The phenotypes evaluated in generation `gen`: the distribution mean first
(when `evaluate_mean`), then one per candidate column, each reflected into
the gene box.
"""
function cmaes_population(state::CMAESState, candidates::AbstractMatrix, gen::Integer;
                          evaluate_mean::Bool)
    population = [from_chromosome_phenotype(reflect_into_unit.(column), gen)
                  for column in eachcol(candidates)]
    evaluate_mean && pushfirst!(population, from_chromosome_phenotype(reflect_into_unit.(state.mean), gen))
    return population
end

"""How many times a candidate's trials the distribution mean gets (`[cmaes] mean_trials_factor`)."""
mean_trials_factor(settings) = get(settings, :mean_trials_factor, 1)

"""One-line description of the CMA-ES state, for the report and the log."""
function fmt_cmaes_state(state::CMAESState)
    return "sigma $(fmt(state.sigma)), spread $(fmt(spread_in_genes(state))) (genes 0-1), " *
           "axis ratio $(fmt(axis_ratio(state)))"
end

"""Short description of a CMA-ES run, printed once at the start."""
function cmaes_run_header(settings, params::CMAESParameters, first_gen::Integer)
    solver = settings.solver_parameters
    start = isempty(settings.start_file) ? "centre of the gene box" : settings.start_file
    # no elites in CMA-ES: the early-stop reference is everything scored so far this generation
    early_stop = replace(fmt_early_stop(settings.early_stop, solver.num_trials), "the elites'" => "this generation's scores")
    return """
    JuliaBetaBurstsGA CMA-ES  ·  generations $first_gen-$(settings.num_generations)  ·  λ = $(params.λ) candidates, μ = $(params.μ) parents$(settings.evaluate_mean ? " (+ the mean$(mean_trials_factor(settings) > 1 ? ", on $(mean_trials_factor(settings)) times the trials" : ""))" : "")  ·  $(Threads.nthreads()) threads
    trials $(solver.num_trials) × $(fmt(trial_seconds(solver))) s at $(settings.sampling_rate) Hz  ·  seed $(settings.seed)  ·  fitness $(fmt_fitness_options())
    start $start, sigma0 $(settings.sigma0)  ·  $early_stop  ·  log10-coded: $(fmt_log_scaled())
    output $(settings.out_dir)  ·  details in cmaes_log.txt"""
end

"""
    run_cmaes!(settings; restart_gen = nothing, io = stdout) -> CMAESState

Run CMA-ES for generations `first_gen:settings.num_generations` (see
`start_cmaes_state` for where it starts). Each generation:

1. draw `λ` candidates from the search distribution (seeded from
   `(seed, gen)`, so a restarted run draws the same ones);
2. evaluate them with `evaluate_generation!`, all on the same noise
   (common random numbers), with early stopping as in the GA. The
   distribution mean is evaluated too (first, in full, on
   `mean_trials_factor` times the trials) when `evaluate_mean`: it is CMA-ES's current best guess, and its fitness is
   the least noisy view of progress;
3. rank the candidates (`cmaes_ranking`: fully scored, then early-stopped
   by partial fitness, then failed) and update the distribution;
4. write the report, violins, `progress.csv` and the state.

Warns, without stopping, when the fit has stopped improving (`stagnation_warning`).
Stops early once the distribution has shrunk below `stop_spread` in every
gene, or once the fitness has been flat for `stop_after_flat` generations
(`is_flat`). The first `step_halvings` times that it is flat, the step size is halved instead (`halve_step!`). A run that is already that flat does not go on when it is
rerun, unless with `restart_gen`. Returns the final state; its `mean` (reflected into the box) is the
answer.
"""
function run_cmaes!(settings; restart_gen = nothing, io::IO = stdout)
    check_meg_reference(settings.meg_data_dir; stats = fitness_options_stats())
    n_genes = length(fitted_params())
    params = cmaes_parameters(n_genes, settings.population_size)
    state, first_gen = start_cmaes_state(settings; restart_gen)
    println(io, cmaes_run_header(settings, params, first_gen)); flush(io)
    offset = settings.evaluate_mean ? 1 : 0     # population index of candidate 1 is 1 + offset
    restart_gen === nothing || forget_halvings_from!(settings.out_dir, restart_gen)
    if restart_gen === nothing && first_gen <= settings.num_generations && is_flat(settings, first_gen - 1)
        if !can_halve_step(settings)
            println(io, flat_message(settings, first_gen - 1))
            return state
        end
        println(io, halve_step!(state, settings, first_gen - 1))
    end
    for gen in first_gen:settings.num_generations
        log_info("Starting CMA-ES generation $gen: $(fmt_cmaes_state(state))")
        gen_dir = generation_dir(settings.out_dir, gen)
        mkpath(gen_dir)
        start_time = time()

        rng = Xoshiro(hash((settings.seed, gen, "cmaes candidates")))
        candidates = sample_candidates(state, params.λ, rng)
        population = cmaes_population(state, candidates, gen; evaluate_mean = settings.evaluate_mean)
        fitnesses, stopped, partials = evaluate_generation!(
            population, gen_dir, settings.solver_parameters, settings.meg_data_dir,
            settings.sampling_rate; seed = generation_seed(settings.seed, gen), gen,
            ngens = settings.num_generations, early_stop = settings.early_stop,
            first_trials_factor = settings.evaluate_mean ? mean_trials_factor(settings) : 1, io)
        elapsed = time() - start_time

        is_candidate = (1 + offset):length(population)
        ranking = cmaes_ranking(fitnesses[is_candidate], partials[is_candidate], stopped[is_candidate])
        mean_fitness_now = settings.evaluate_mean ? fitnesses[1] : NaN
        n_scored = count(<(PENALTY_FITNESS), fitnesses[is_candidate])
        old_mean = copy(state.mean)
        updated = update_or_shrink!(state, candidates, ranking, params; n_scored, max_sigma = CMAES_MAX_SIGMA)
        updated || log_info("CMA-ES generation $gen: no candidate fully scored; halved sigma, mean unchanged")
        n_parents = n_scored == 0 ? 0 : min(n_scored, params.μ)
        mean_step = norm(reflect_into_unit.(state.mean) .- reflect_into_unit.(old_mean))

        top_min, idx_min = select_top_best(population)
        save_generation_info(gen, gen_dir, top_min, idx_min, nothing, nothing)
        report = generation_report(gen, gen_dir, population, fitnesses, settings.meg_data_dir;
                                   n_top = settings.n_top, elapsed, stopped)
        mean_line = settings.evaluate_mean ? "Distribution mean (Phenotype1): fitness $(fmt(mean_fitness_now))\n" : ""
        report *= mean_line * "CMA-ES after generation $gen: $(fmt_cmaes_state(state)), " *
                  "$n_parents parents ($n_scored of $(params.λ) candidates fully scored), " *
                  "mean moved $(fmt(mean_step)) in genes\n"
        append_progress_csv(joinpath(settings.out_dir, "progress.csv"),
                            cmaes_progress_row(gen, state, fitnesses, stopped; mean_fitness = mean_fitness_now,
                                               best_phenotype = idx_min, n_parents, mean_step, elapsed))
        flat = gen < settings.num_generations && is_flat(settings, gen)
        stop = flat && !can_halve_step(settings)
        flat && !stop && (report *= halve_step!(state, settings, gen) * "\n")
        warning = stagnation_warning(settings.out_dir, gen, get(settings, :stagnation_generations, 0))
        isempty(warning) || (report *= "WARNING: $warning\n")
        set_progress_warning!(isempty(warning) ? "" : "NOT IMPROVING")
        print(io, report); flush(io)
        write(joinpath(gen_dir, "summary.txt"), report)
        log_info("\n" * report)
        settings.plots && save_violin_plot(gen, gen_dir, population, settings.n_top, settings)

        save_cmaes_state_files("cmaes_state.json", settings.out_dir, gen_dir, state;
                               generation = gen, settings_id = cmaes_settings_id())
        print_progress(io)

        if spread_in_genes(state) < settings.stop_spread
            println(io, "CMA-ES converged: spread $(fmt(spread_in_genes(state))) < stop_spread $(settings.stop_spread)")
            log_info("CMA-ES stopped after generation $gen: converged")
            break
        end
        if stop
            println(io, flat_message(settings, gen))
            log_info(flat_message(settings, gen))
            break
        end
    end
    println(io, "Final distribution mean: ", fmt_params(decode_params(reflect_into_unit.(state.mean))))
    return state
end

"""
    cmaes_progress_row(gen, state, fitnesses, stopped; mean_fitness, best_phenotype,
                       n_parents, mean_step, elapsed) -> NamedTuple

One row of the CMA-ES `progress.csv`: the generation's fitnesses (best and
median of the scored ones, failures and early stops counted), the
distribution mean's fitness, and the state of the search after the update.
"""
function cmaes_progress_row(gen::Integer, state::CMAESState, fitnesses::AbstractVector,
                            stopped::AbstractVector{Bool}; mean_fitness::Real, best_phenotype::Integer,
                            n_parents::Integer, mean_step::Real, elapsed::Real)
    scored = fitnesses[fitnesses .< PENALTY_FITNESS]
    return (
        generation = gen,
        mean_fitness = mean_fitness,
        best_this_gen = isempty(scored) ? NaN : minimum(scored),
        median_this_gen = isempty(scored) ? NaN : median(scored),
        best_phenotype = best_phenotype,
        n_phenotypes = length(fitnesses),
        n_failed = length(fitnesses) - length(scored) - count(stopped),
        n_early_stopped = count(stopped),
        n_parents = n_parents,
        mean_step = mean_step,
        sigma = state.sigma,
        spread = spread_in_genes(state),
        axis_ratio = axis_ratio(state),
        minutes = round(elapsed / 60; digits = 2),
    )
end

"""The least the fitness must improve from one window of generations to the next (a share) not to count as stagnation."""
const STAGNATION_IMPROVEMENT = 0.03

"""
    is_stagnating(fitness, spread, window) -> Bool

Whether a CMA-ES run has stopped improving without closing in. `fitness` (of the distribution
mean) and `spread` have one value per generation. True if the median fitness of the last `window`
generations is less than `STAGNATION_IMPROVEMENT` below that of the `window` before (medians,
because one generation is noisy), while the search still spreads at least 90% as much
as `window` generations ago. A flat fitness with a shrinking spread is a run that converges, not
one that is stuck. False before generation `2 * window`, and always for `window = 0`.
"""
function is_stagnating(fitness::AbstractVector, spread::AbstractVector, window::Integer)
    (window > 0 && length(fitness) >= 2 * window) || return false
    middle(values) = (finite = filter(isfinite, values); isempty(finite) ? Inf : median(finite))
    recent, before = middle(fitness[end-window+1:end]), middle(fitness[end-2window+1:end-window])
    improved = isfinite(recent) && recent < (1 - STAGNATION_IMPROVEMENT) * before
    return !improved && spread[end] >= 0.9 * spread[end-window]
end

"""
    generations_since_improvement(fitness, n) -> Int

How many generations ago the average of `fitness` over the last `n` generations last fell by
`STAGNATION_IMPROVEMENT` (a share) or more below its value at the improvement before. The first average
is that of the first `n` generations, so one lucky score at the start does not set the mark. Values that
are not finite (a failed distribution mean) are left out.
"""
function generations_since_improvement(fitness::AbstractVector, n::Integer)
    best, last_improved = Inf, min(n, length(fitness))
    for g in n:length(fitness)
        recent = filter(isfinite, fitness[g-n+1:g])
        average = isempty(recent) ? Inf : mean(recent)
        average < (1 - STAGNATION_IMPROVEMENT) * best && ((best, last_improved) = (average, g))
    end
    return length(fitness) - last_improved
end

"""
Whether the run in `settings.out_dir` has not improved (`generations_since_improvement`) for `[cmaes] stop_after_flat`
generations by `generation`. After its step size was halved it gets that many again.
"""
function is_flat(settings, generation::Integer)
    patience = get(settings, :stop_after_flat, 0)
    (patience > 0 && isfile(joinpath(settings.out_dir, "progress.csv"))) || return false
    generation - maximum(step_halvings_done(settings.out_dir); init = 0) >= patience || return false
    fitness, _ = mean_fitness_history(settings.out_dir, generation)
    return generations_since_improvement(fitness, settings.score_generations) >= patience
end

"""The file in a CMA-ES run's folder with the generations after which its step size was halved, one per line."""
const STEP_HALVINGS_FILE = "step_halvings.txt"

"""The generations after which the step size of the run in `run_dir` was halved (`halve_step!`)."""
function step_halvings_done(run_dir::AbstractString)
    path = joinpath(run_dir, STEP_HALVINGS_FILE)
    return isfile(path) ? parse.(Int, readlines(path)) : Int[]
end

"""Whether a flat run may still have its step size halved (`[cmaes] step_halvings`)."""
can_halve_step(settings) = length(step_halvings_done(settings.out_dir)) < get(settings, :step_halvings, 0)

"""
    halve_step!(state, settings, generation) -> String

Halve the step size of a run that is flat after `generation`, note it in `STEP_HALVINGS_FILE` and return a line for the
report. The step-size path is cleared, so that the steps before do not push the step size straight up again.
"""
function halve_step!(state::CMAESState, settings, generation::Integer)
    state.sigma /= 2
    state.path_sigma .= 0
    open(file -> println(file, generation), joinpath(settings.out_dir, STEP_HALVINGS_FILE), "a")
    return "No improvement for $(settings.stop_after_flat) generations: step size halved to $(fmt(state.sigma))"
end

"""Forget the halvings from generation `restart_gen` on, before running those generations again."""
function forget_halvings_from!(run_dir::AbstractString, restart_gen::Integer)
    done = step_halvings_done(run_dir)
    all(<(restart_gen), done) && return nothing
    write(joinpath(run_dir, STEP_HALVINGS_FILE), join(string.(filter(<(restart_gen), done)) .* "\n"))
    return nothing
end

"""What to tell the user when a run stops because it `is_flat`."""
flat_message(settings, generation::Integer) =
    "CMA-ES stopped after generation $generation: the fitness (average of $(settings.score_generations) generations) has not dropped by " *
    "$(round(Int, 100 * STAGNATION_IMPROVEMENT))% for $(settings.stop_after_flat) generations. To carry on anyway, rerun with --cmaes.stop_after_flat=0"

"""
    mean_fitness_history(run_dir, generation) -> (fitness, spread)

The distribution mean's fitness and the spread of the search after each generation up to `generation`, from
`progress.csv`. A failed distribution mean (penalty fitness) is NaN, and the generations' median fitness is used if
the mean is not evaluated.
"""
function mean_fitness_history(run_dir::AbstractString, generation::Integer)
    values, header = readdlm(joinpath(run_dir, "progress.csv"), ',', Any; header = true)
    column(name) = Float64.(values[:, findfirst(==(name), vec(header))])
    generations = column("generation")
    # a generation that was run again counts with its last row
    rows = [findlast(==(g), generations) for g in 1:generation if g in generations]
    fitness = replace(f -> f < PENALTY_FITNESS ? f : NaN, column("mean_fitness")[rows])
    all(isnan, fitness) && (fitness = column("median_this_gen")[rows])
    return fitness, column("spread")[rows]
end

"""
    stagnation_warning(run_dir, generation, window) -> String

What to tell the user if the CMA-ES run in `run_dir` `is_stagnating` at `generation`, by its
`progress.csv` ("" if it is not; `mean_fitness_history`).
"""
function stagnation_warning(run_dir::AbstractString, generation::Integer, window::Integer)
    window > 0 || return ""
    fitness, spread = mean_fitness_history(run_dir, generation)
    is_stagnating(fitness, spread, window) || return ""
    return "not improving: the fitness has not dropped by $(round(Int, 100 * STAGNATION_IMPROVEMENT))% over the last $window " *
           "generations and the search is not closing in (spread $(fmt(spread[end-window])) -> $(fmt(spread[end]))). " *
           "Start a new search from its best node with a smaller --cmaes.sigma0 or a larger --cmaes.population_size; if that " *
           "stays flat too, this may be the best the model can do."
end

"""Parameters as `name=value` pairs to 4 significant digits, on one line."""
fmt_params(params::MassModelParameters) =
    join(("$name=$(round(param_value(params, name); sigdigits = 4))" for name in param_order()), " ")
