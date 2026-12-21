# The main GA loop: evaluate a generation, record how it went, then breed
# the next one.

"""
    next_generation(population, gen, settings; mutation_rate, mutation_strength)
        -> Vector{Phenotype}

Build the population for generation `gen + 1` from the evaluated
`population` of generation `gen`:

1. `n_elites_mean` mean-elites (best mean of their last 6 fitness values,
   among phenotypes evaluated at least 6 times), then `n_elites_min` elites
   from the rest by mean fitness over all their evaluations (with
   `[ranking] n_sigmas > 0`, by `noise_adjusted_fitness`, so a phenotype
   scored once must beat well-measured ones by a noise margin; tournaments
   use the same ranking);
   both are flagged `elite` and carried over unchanged. With
   `[diversity] elite_min_distance > 0`, an elite must be at least that far
   (`gene_distance`) from every better elite, so near copies of the best
   are skipped. With `elite_fitness_ratio > 0` only phenotypes within that
   ratio of the best fitness can take such a spaced slot; slots left over
   go to the next best phenotypes, near copies included;
2. `n_children` children: `n_elite_offspring` of them bred from the
   mean-elites (when there are at least two), the rest from
   `n_selected` tournament-selected parents with the adaptive mutation;
3. random phenotypes to fill up to `pop_size`: `[diversity] n_local_random`
   of them scattered around the elites (see `local_random_phenotypes`), the
   rest uniform over the parameter bounds.

The mutation, crossover and tournament settings come from
`settings.mutation` and the diversity settings from `settings.diversity`
(`DEFAULT_MUTATION_SETTINGS` and `DEFAULT_DIVERSITY_SETTINGS` if missing).

No phenotype appears twice. Duplicates in `population` are dropped before
the elites are chosen (the copy with the longest fitness history is kept),
so their slots go to the next best; children and random phenotypes that
repeat a phenotype already in the next generation are replaced
(see `duplicates.jl`).
"""
function next_generation(population::Vector{Phenotype}, gen::Integer, settings;
                         mutation_rate::Real, mutation_strength::Real)
    mutation = get(settings, :mutation, DEFAULT_MUTATION_SETTINGS)
    diversity = get(settings, :diversity, DEFAULT_DIVERSITY_SETTINGS)

    n_duplicates = length(duplicate_indices(population))
    n_duplicates > 0 && log_info("Dropped $n_duplicates duplicate phenotypes before selection")
    population = remove_duplicates(population)

    # [ranking]: a phenotype scored once must beat well-measured ones by a noise margin
    rank, cv = ranking_function(population, get(settings, :ranking, DEFAULT_RANKING_SETTINGS))
    isfinite(cv) && log_info("Ranking by noise-adjusted mean fitness (fitness CV $(fmt(100 * cv))%, " *
                             "$(settings.ranking.n_sigmas) sigmas for one score)")

    min_distance = diversity.elite_min_distance
    max_fitness_ratio = diversity.elite_fitness_ratio
    elites_mean, remainder = select_elites_mean(population, settings.n_elites_mean;
                                                min_distance, max_fitness_ratio)
    elites_min = select_elites_best(remainder, settings.n_elites_min; min_distance, max_fitness_ratio,
                                    already_chosen = elites_mean, by = rank)
    elites = vcat(elites_mean, elites_min)
    @assert length(elites) < settings.pop_size
    log_info("Selected $(length(elites_min)) best-mean elites and $(length(elites_mean)) long-run mean-elites")
    foreach(phenotype -> phenotype.elite = true, elites)

    parents = tournament_select(population, settings.n_selected; k = mutation.tournament_size, by = rank)
    children = Phenotype[]
    if length(elites_mean) > 1
        append!(children, make_children(elites_mean, gen, settings.n_elite_offspring;
                                        crossover_probability = mutation.crossover_probability,
                                        mutation_rate = mutation.elite_offspring_rate,
                                        mutation_strength = mutation.elite_offspring_strength,
                                        min_genes_mutated = mutation.min_genes_mutated,
                                        existing = elites))
    end
    append!(children, make_children(parents, gen, settings.n_children - length(children);
                                    crossover_probability = mutation.crossover_probability,
                                    mutation_rate = Float64(mutation_rate),
                                    mutation_strength = Float64(mutation_strength),
                                    min_genes_mutated = mutation.min_genes_mutated,
                                    existing = vcat(elites, children)))

    next_population = vcat(elites, children)
    n_random = settings.pop_size - length(next_population)
    n_local = isempty(elites) ? 0 : min(diversity.n_local_random, n_random)
    append!(next_population, local_random_phenotypes(n_local, elites, next_population;
                                                     spread = diversity.local_random_spread,
                                                     birth_gen = gen))
    append!(next_population, unique_random_phenotypes(n_random - n_local, next_population; birth_gen = gen))
    log_info("Next population: $(length(elites)) elites, $(length(children)) children, " *
             "$n_random random ($n_local of them near the elites)")

    @assert length(next_population) == settings.pop_size "population needs to be of size $(settings.pop_size)"
    return next_population
end

"""
    run_ga!(population, generations, settings; progress_state) -> population

Evaluate and evolve `population` for each generation in `generations`
(e.g. `1:settings.num_generations`, or `restart_gen:settings.num_generations`),
writing `GA_data/generations/Gen<g>/` and appending to `gen_info.json`. Returns the
population built after the last generation. `settings` comes from
`ga_settings_from_config`.

Tracking: a progress line is printed (and logged) after each phenotype; at
the end of each generation a report of the top `n_top` phenotypes against
the MEG statistics is printed and saved as `Gen<g>/summary.txt`, and a row
is appended to `GA_data/progress.csv`.

Common random numbers: every phenotype in a generation is simulated with the
same noise (trial `j` of generation `g` is seeded from `(seed, g, j)`), so
differences in fitness within a generation come from the parameters, not
from the draws. Elites are re-evaluated on the next generation's draws.

Early stopping (`settings.early_stop`, from `[early_stop]`): non-elites are
first scored on a few trials and dropped (fitness `PENALTY_FITNESS`) if that
is clearly worse than the elites on the same trials; see `evaluate_generation!`.

Racing (`settings.racing`, from `[racing]`, off by default): replaces early
stopping. Every phenotype runs a short batch of trials, then more batches
while it is not clearly worse than the leaders, up to `racing.max_trials`;
elites run every trial. See `race_generation!`.

Multi-objective mode (`settings.mode == :nsga2`, from `[ga] mode`): the next
generation is chosen by Pareto front instead of summed fitness
(`next_generation_nsga2`), each generation's ranking is saved as
`Gen<g>/pareto_front.csv`, the first front and the picked fit are added to
the summary, and `progress.csv` gets `pareto_front_size`,
`picked_phenotype` and `picked_mean_fitness` columns. Everything else is
unchanged.
Email (`settings.email`, from `[email]`, off by default): every
`every_n_generations` generations and at the last one, a summary is emailed
with the fitness and violin plots attached (`send_generation_email`). An
email that fails is logged and the GA carries on.

Stopping early (`stop_after`, used by pipeline.jl): a function
`stop_after(gen, population)` called once generation `gen` is evaluated and
saved. If it returns `true` the GA stops there and returns that evaluated
population instead of breeding the next one.
"""
function run_ga!(population::Vector{Phenotype}, generations, settings;
                 progress_state::ProgressState = ProgressState(Inf, 0), io::IO = stdout,
                 stop_after = (gen, population) -> false)
    check_meg_reference(settings.meg_data_dir; stats = fitness_options_stats())
    println(io, run_header(settings, generations)); flush(io)
    n_top = get(settings, :n_top, 5)
    width_from = get(settings, :width_from_generation, 0)
    for gen in generations
        log_info("Starting generation $gen")
        start_width_terms!(population, progress_state, gen, width_from; io)
        gen_dir = generation_dir(settings.ga_data_dir, gen)
        mkpath(gen_dir)
        start_time = time()

        fitnesses, stopped = evaluate_ga_generation!(population, gen_dir, settings, gen, last(generations); io)
        elapsed = time() - start_time

        rank, _ = ranking_function(population, get(settings, :ranking, DEFAULT_RANKING_SETTINGS))
        top_min,  idx_min  = select_top_best(population; by = rank)
        top_mean, idx_mean = select_top_mean(population; min_history_len = 5)
        mutation = get(settings, :mutation, DEFAULT_MUTATION_SETTINGS)
        update_progress!(progress_state, top_min; tol = mutation.improvement_tol)
        mutation_rate, mutation_strength = mutation_for_stagnation(progress_state.stagnation, mutation)

        save_gen_summary(gen, settings.project_root, top_min, idx_min, top_mean, idx_mean,
                         progress_state.stagnation, mutation_strength, mutation_rate)
        save_generation_info(gen, gen_dir, top_min, idx_min, top_mean, idx_mean)

        evaluated = fitnesses .< PENALTY_FITNESS
        spreads = population_gene_spreads(population, evaluated)
        report = generation_report(gen, gen_dir, population, fitnesses, settings.meg_data_dir;
                                   n_top, elapsed, stopped)
        report *= gene_spread_line(spreads, mutation_rate, mutation_strength, progress_state.stagnation)
        nsga2 = get(settings, :mode, :single) === :nsga2
        pareto = nsga2 ? record_pareto_front(population, gen_dir, settings) : nothing
        nsga2 && (report *= pareto.report)
        print(io, report); flush(io)
        write(joinpath(gen_dir, "summary.txt"), report)
        log_info("\n" * report)
        get(settings, :plots, true) && save_violin_plot(gen, gen_dir, population, n_top, settings)

        progress_row = ga_progress_row(gen, fitnesses, stopped; best = top_min, best_phenotype = idx_min,
                                       stagnation = progress_state.stagnation, mutation_rate,
                                       mutation_strength, elapsed, spreads, pareto)
        append_progress_csv(joinpath(settings.ga_data_dir, "progress.csv"), progress_row)
        send_generation_email(get(settings, :email, DEFAULT_EMAIL_SETTINGS), gen, last(generations),
                              population, fitnesses, report, gen_dir, settings.ga_data_dir)
        stop_after(gen, population) && return population

        population = nsga2 ?
            next_generation_nsga2(population, gen, settings; mutation_rate, mutation_strength) :
            next_generation(population, gen, settings; mutation_rate, mutation_strength)
    end
    return population
end

"""
    start_width_terms!(population, progress_state, gen, width_from; io = stdout)

Fit without the width terms first ([fitness] width_from_generation): before
generation `width_from` the width terms are computed and saved but do not
count towards the fitness; from it on they do. At the switch every
phenotype's scores are cleared, because scores with and without the width
terms cannot be compared: the elites are scored again under the new
fitness this generation, and the best so far and stagnation count start
again. `width_from` of 0 or 1 (or less than the first generation of a
restart) means the width terms always count.
"""
function start_width_terms!(population::Vector{Phenotype}, progress_state::ProgressState, gen::Integer,
                            width_from::Integer; io::IO = stdout)
    set_width_terms_count!(gen >= width_from)
    (width_from > 1 && gen == width_from) || return nothing
    for phenotype in population
        empty!(phenotype.fitness_history)
        empty!(phenotype.objective_history)
    end
    progress_state.best_so_far = Inf
    progress_state.stagnation = 0
    message = "Generation $gen: the width terms count from now on; earlier scores cleared, " *
              "so the elites are scored again under the new fitness"
    log_info(message)
    println(io, message); flush(io)
    return nothing
end

"""
    evaluate_ga_generation!(population, gen_dir, settings, gen, last_gen; io) -> (fitnesses, stopped)

Evaluate one GA generation, all phenotypes on the same noise (seeded from
`(settings.seed, gen)`): by racing (`race_generation!`) when `[racing]` is
on, otherwise with early stopping (`evaluate_generation!`). `last_gen` is
only shown in the progress header.
"""
function evaluate_ga_generation!(population::Vector{Phenotype}, gen_dir::AbstractString, settings,
                                 gen::Integer, last_gen::Integer; io::IO = stdout)
    seed = generation_seed(settings.seed, gen)
    racing = get(settings, :racing, nothing)
    if racing !== nothing && racing.enabled
        fitnesses, stopped, _ = race_generation!(population, gen_dir, settings.solver_parameters,
                                                 settings.meg_data_dir, settings.sampling_rate;
                                                 seed, gen, ngens = last_gen, racing, io)
    else
        fitnesses, stopped, _ = evaluate_generation!(population, gen_dir, settings.solver_parameters,
                                                     settings.meg_data_dir, settings.sampling_rate;
                                                     seed, gen, ngens = last_gen,
                                                     early_stop = get(settings, :early_stop, nothing), io)
    end
    return fitnesses, stopped
end

"""
    gene_spread_line(spreads, mutation_rate, mutation_strength, stagnation) -> String

The report line on how spread out the population is (see
`population_gene_spreads`) and how hard it is being mutated.
"""
function gene_spread_line(spreads, mutation_rate::Real, mutation_strength::Real, stagnation::Integer)
    return "Gene spread (mean RMS gene distance; random phenotypes ≈ 0.41): " *
           "population $(round(spreads.population; digits = 3)), " *
           "top 10 $(round(spreads.top10; digits = 3)); " *
           "mutation rate $(round(mutation_rate; digits = 3)), " *
           "strength $(round(mutation_strength; digits = 3)), " *
           "stagnation $stagnation\n"
end

"""
    ga_progress_row(gen, fitnesses, stopped; best, best_phenotype, stagnation, mutation_rate,
                    mutation_strength, elapsed, spreads, pareto) -> NamedTuple

One row of the GA's `progress.csv`: the best phenotype's mean fitness, the
best and median score of this generation (scored phenotypes only), how
many failed or were stopped early, the mutation and stagnation state, and
the gene spread. In NSGA-II mode (`pareto` not `nothing`) the size of the
first Pareto front and the fit picked from it are added.
"""
function ga_progress_row(gen::Integer, fitnesses::AbstractVector, stopped::AbstractVector{Bool};
                         best::Phenotype, best_phenotype::Integer, stagnation::Integer, mutation_rate::Real,
                         mutation_strength::Real, elapsed::Real, spreads, pareto = nothing)
    scored = fitnesses[fitnesses .< PENALTY_FITNESS]
    row = (
        generation = gen,
        best_mean_fitness = mean_fitness(best),
        best_this_gen = isempty(scored) ? NaN : minimum(scored),
        median_this_gen = isempty(scored) ? NaN : median(scored),
        n_failed = length(fitnesses) - length(scored) - count(stopped),
        best_phenotype = best_phenotype,
        stagnation = stagnation,
        mutation_rate = mutation_rate,
        mutation_strength = mutation_strength,
        minutes = round(elapsed / 60; digits = 2),
        n_early_stopped = count(stopped),
        gene_spread_population = round(spreads.population; digits = 4),
        gene_spread_top10 = round(spreads.top10; digits = 4),
    )
    pareto === nothing && return row
    return merge(row, (pareto_front_size = pareto.front_size,
                       picked_phenotype = pareto.picked,
                       picked_mean_fitness = round(pareto.picked_sum; digits = 5)))
end

"""
    save_violin_plot(gen, gen_dir, population, n_top, settings)

Save `gen_dir/violins.png` for the `n_top` phenotypes with the best mean
fitness. A failed plot is logged and never stops the GA.
"""
function save_violin_plot(gen, gen_dir, population, n_top, settings)
    try
        top = sortperm(mean_fitness.(population))[1:min(n_top, length(population))]
        plot_generation_violins(joinpath(gen_dir, "violins.png"), gen_dir, top,
                                settings.meg_data_dir; gen,
                                fitness = mean_fitness.(population[top]))
    catch e
        log_info("Violin plot for generation $gen FAILED: $(sprint(showerror, e))")
    end
end

"""
    population_gene_spreads(population, evaluated) -> (; population, top10)

How spread out the generation is (see `gene_spread`): over every phenotype
that was evaluated (`evaluated[i]` true, i.e. not failed or early-stopped),
and over the 10 with the best mean fitness. A top-10 spread near 0 means
the best phenotypes have converged onto one point.
"""
function population_gene_spreads(population::Vector{Phenotype}, evaluated::AbstractVector{Bool})
    scored = population[evaluated]
    best_first = sort(population; by = mean_fitness)
    top10 = best_first[1:min(10, length(best_first))]
    return (population = gene_spread(scored), top10 = gene_spread(top10))
end

"""Seed shared by all phenotypes of generation `gen`."""
generation_seed(seed::Integer, gen::Integer) = hash((seed, gen))
