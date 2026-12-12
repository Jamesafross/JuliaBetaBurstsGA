# The main GA loop: evaluate a generation, record how it went, then breed
# the next one.

"""
    next_generation(population, gen, settings; mutation_rate, mutation_strength)
        -> Vector{Phenotype}

Build the population for generation `gen + 1` from the evaluated
`population` of generation `gen`:

1. `n_elites_mean` mean-elites (best mean of their last 6 fitness values,
   among phenotypes evaluated at least 6 times), then `n_elites_min` elites
   from the rest by mean fitness over all their evaluations;
   both are flagged `elite` and carried over unchanged;
2. `n_children` children: `n_elite_offspring` of them bred from the
   mean-elites (when there are at least two), the rest from
   `n_selected` tournament-selected parents with the adaptive mutation;
3. random phenotypes to fill up to `pop_size`.

No phenotype appears twice. Duplicates in `population` are dropped before
the elites are chosen (the copy with the longest fitness history is kept),
so their slots go to the next best; children and random phenotypes that
repeat a phenotype already in the next generation are replaced
(see `duplicates.jl`).
"""
function next_generation(population::Vector{Phenotype}, gen::Integer, settings;
                         mutation_rate::Real, mutation_strength::Real)
    n_duplicates = length(duplicate_indices(population))
    n_duplicates > 0 && log_info("Dropped $n_duplicates duplicate phenotypes before selection")
    population = remove_duplicates(population)

    elites_mean, remainder = select_elites_mean(population, settings.n_elites_mean)
    elites_min = select_elites_best(remainder, settings.n_elites_min)
    elites = vcat(elites_mean, elites_min)
    @assert length(elites) < settings.pop_size
    log_info("Selected $(length(elites_min)) best-mean elites and $(length(elites_mean)) long-run mean-elites")
    foreach(phenotype -> phenotype.elite = true, elites)

    parents = tournament_select(population, settings.n_selected)
    children = Phenotype[]
    if length(elites_mean) > 1
        append!(children, make_children(elites_mean, gen, settings.n_elite_offspring;
                                        existing = elites))
    end
    append!(children, make_children(parents, gen, settings.n_children - length(children);
                                    pc = 0.9,
                                    mutation_rate = Float64(mutation_rate),
                                    mutation_strength = Float64(mutation_strength),
                                    existing = vcat(elites, children)))

    next_population = vcat(elites, children)
    n_random = settings.pop_size - length(next_population)
    append!(next_population, unique_random_phenotypes(n_random, next_population; birth_gen = gen))
    log_info("Next population: $(length(elites)) elites, $(length(children)) children, $n_random random")

    @assert length(next_population) == settings.pop_size "population needs to be of size $(settings.pop_size)"
    return next_population
end

"""
    run_ga!(population, generations, settings; progress_state) -> population

Evaluate and evolve `population` for each generation in `generations`
(e.g. `1:settings.num_generations`, or `restart_gen:settings.num_generations`),
writing `GA_data/Gen<g>/` and appending to `gen_info.json`. Returns the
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
"""
function run_ga!(population::Vector{Phenotype}, generations, settings;
                 progress_state::ProgressState = ProgressState(Inf, 0), io::IO = stdout)
    println(io, run_header(settings, generations)); flush(io)
    n_top = get(settings, :n_top, 5)
    for gen in generations
        log_info("Starting generation $gen")
        gen_dir = joinpath(settings.ga_data_dir, "Gen$(gen)")
        mkpath(gen_dir)
        start_time = time()

        fitnesses, stopped = evaluate_generation!(population, gen_dir, settings.solver_parameters,
                                                  settings.meg_data_dir, settings.sampling_rate;
                                                  seed = generation_seed(settings.seed, gen), gen,
                                                  ngens = last(generations),
                                                  early_stop = get(settings, :early_stop, nothing), io)
        elapsed = time() - start_time

        top_min,  idx_min  = select_top_best(population)
        top_mean, idx_mean = select_top_mean(population; min_history_len = 5)
        update_progress!(progress_state, top_min)
        mutation_rate, mutation_strength = mutation_from_stagnation(progress_state.stagnation)

        save_gen_summary(gen, settings.project_root, top_min, idx_min, top_mean, idx_mean,
                         progress_state.stagnation, mutation_strength, mutation_rate)
        save_generation_info(gen, gen_dir, top_min, idx_min, top_mean, idx_mean)

        report = generation_report(gen, gen_dir, population, fitnesses, settings.meg_data_dir;
                                   n_top, elapsed, stopped)
        print(io, report); flush(io)
        write(joinpath(gen_dir, "summary.txt"), report)
        log_info("\n" * report)
        get(settings, :plots, true) && save_violin_plot(gen, gen_dir, population, n_top, settings)

        evaluated = fitnesses .< PENALTY_FITNESS
        append_progress_csv(joinpath(settings.ga_data_dir, "progress.csv"), (
            generation = gen,
            best_mean_fitness = mean_fitness(top_min),
            best_this_gen = any(evaluated) ? minimum(fitnesses[evaluated]) : NaN,
            median_this_gen = any(evaluated) ? median(fitnesses[evaluated]) : NaN,
            n_failed = count(!, evaluated) - count(stopped),
            best_phenotype = idx_min,
            stagnation = progress_state.stagnation,
            mutation_rate = mutation_rate,
            mutation_strength = mutation_strength,
            minutes = round(elapsed / 60; digits = 2),
            n_early_stopped = count(stopped),
        ))

        population = next_generation(population, gen, settings; mutation_rate, mutation_strength)
    end
    return population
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

"""Seed shared by all phenotypes of generation `gen`."""
generation_seed(seed::Integer, gen::Integer) = hash((seed, gen))
