"""
    next_generation(population, gen, s; mutation_rate, mutation_strength) -> Vector{Phenotype}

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
"""
function next_generation(population::Vector{Phenotype}, gen::Integer, s;
                         mutation_rate::Real, mutation_strength::Real)
    elites_mean, remainder = select_elites_mean(population, s.n_elites_mean)
    elites_min = select_elites_best(remainder, s.n_elites_min)
    elites = vcat(elites_mean, elites_min)
    @assert length(elites) < s.pop_size
    log_info("Selected $(length(elites_min)) best-mean elites and $(length(elites_mean)) long-run mean-elites")
    foreach(ph -> ph.elite = true, elites)

    parents = tournament_select(population, s.n_selected)
    children = Phenotype[]
    if length(elites_mean) > 1
        append!(children, make_children(elites_mean, gen, s.n_elite_offspring))
    end
    append!(children, make_children(parents, gen, s.n_children - length(children);
                                    pc = 0.9,
                                    mutation_rate = Float64(mutation_rate),
                                    mutation_strength = Float64(mutation_strength)))

    next_population = vcat(elites, children)
    n_rands = s.pop_size - length(next_population)
    append!(next_population, init_population(n_rands; init_gen = gen))
    log_info("Next population: $(length(elites)) elites, $(length(children)) children, $n_rands random")

    @assert length(next_population) == s.pop_size "population needs to be of size $(s.pop_size)"
    return next_population
end

"""
    run_ga!(population, generations, s; progress_state) -> population

Evaluate and evolve `population` for each generation in `generations`
(e.g. `1:s.num_generations`, or `restart_gen:s.num_generations`), writing
`GA_data/Gen<g>/` and appending to `gen_info.json`. Returns the population
built after the last generation.

Common random numbers: every phenotype in a generation is simulated with the
same noise (trial `j` of generation `g` is seeded from `(s.seed, g, j)`), so
differences in fitness within a generation come from the parameters, not
from the draws. Elites are re-evaluated on the next generation's draws.
"""
function run_ga!(population::Vector{Phenotype}, generations, s;
                 progress_state::ProgressState = ProgressState(Inf, 0))
    for gen in generations
        log_info("Starting generation $gen")
        gen_dir = joinpath(s.ga_data_dir, "Gen$(gen)")
        mkpath(gen_dir)

        evaluate_generation!(population, gen_dir, s.solver_parameters, s.meg_data_dir,
                             s.sampling_rate; seed = generation_seed(s.seed, gen))
        log_info("Finished simulations (generation $gen)")

        top_min,  idx_min  = select_top_best(population)
        top_mean, idx_mean = select_top_mean(population; min_history_len = 5)
        update_progress!(progress_state, top_min)
        mutation_rate, mutation_strength = mutation_from_stagnation(progress_state.stagnation)

        save_gen_summary(gen, s.project_root, top_min, idx_min, top_mean, idx_mean,
                         progress_state.stagnation, mutation_strength, mutation_rate)
        save_generation_info(gen, gen_dir, top_min, idx_min, top_mean, idx_mean)

        population = next_generation(population, gen, s; mutation_rate, mutation_strength)
    end
    return population
end

"""Seed shared by all phenotypes of generation `gen`."""
generation_seed(seed::Integer, gen::Integer) = hash((seed, gen))
