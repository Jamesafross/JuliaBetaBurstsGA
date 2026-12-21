# Running ABC-SMC on the burst fitness (programs/abc.jl): the algorithm in
# src/ga/abc_smc.jl, with each proposal simulated, run through the HMM burst
# pipeline and scored exactly as in the GA. The distance of a proposal is
# its GA fitness (the sum of the [fitness] terms).
#
#   julia -t auto programs/abc.jl [GEN] [--abc.key=value ...]
#
# Output goes to ABC_data/ (settings in [abc] in config/ga/abc.toml):
#   generations/Gen<g>/batch<b>/Phenotype<i>/   one folder per proposal, as in the GA
#   generations/Gen<g>/batch<b>/batch_scores.json  the batch's scores (reused if the run stops)
#   generations/Gen<g>/proposals.csv     every proposal of the generation, accepted or not
#   generations/Gen<g>/particles.csv     the accepted particles: weight, distance, terms, parameters
#   generations/Gen<g>/summary.txt       epsilon, acceptance, and each parameter's posterior range
#   generations/Gen<g>/population.json   the population (marks the generation as finished)
#   progress.csv                         one row per generation

"""
    abc_settings_from_config(cfg; project_root) -> NamedTuple

Everything `run_abc!` needs, from `[abc]` (see config/ga/abc.toml) plus the
solver, early-stopping and MEG settings shared with the GA.
`num_trials = 0` means `[ga] num_trials`.
"""
function abc_settings_from_config(cfg::AbstractDict; project_root::AbstractString)
    section = cfg["abc"]
    num_trials = section["num_trials"] > 0 ? section["num_trials"] : cfg["ga"]["num_trials"]
    solver_cfg = deepcopy(cfg)
    solver_cfg["ga"]["num_trials"] = num_trials
    return (
        n_particles         = section["n_particles"],
        batch_size          = section["batch_size"],
        num_generations     = section["num_generations"],
        epsilon_quantile    = section["epsilon_quantile"],
        min_epsilon         = section["min_epsilon"],
        min_acceptance_rate = section["min_acceptance_rate"],
        prior               = section["prior"],
        early_reject        = section["early_reject"],
        seed                = section["seed"],
        out_dir             = path_in_project(project_root, section["out_dir"]),
        solver_parameters   = solver_parameters_from_config(solver_cfg),
        sampling_rate       = cfg["solver"]["sampling_rate"],
        meg_data_dir        = joinpath(project_root, "meg_data"),
        early_stop          = early_stop_from_config(cfg),
    )
end

"""
    max_proposals_per_generation(settings) -> Int

How many proposals a generation may score before it is given up:
`n_particles / min_acceptance_rate`, rounded up to whole batches.
"""
function max_proposals_per_generation(settings)
    limit = ceil(Int, settings.n_particles / settings.min_acceptance_rate)
    return settings.batch_size * cld(limit, settings.batch_size)
end

"""
    early_reject_cutoff(settings, epsilon) -> (first_trials, cutoff)

How a proposal may be rejected early: after `first_trials` trials, if its
partial fitness is above `cutoff`. The cutoff is epsilon times the
`[early_stop]` margin (`early_stop_margin`: with `rule = "noise"`, about
1.16 for 60 trials with 20 first), so only proposals that are clearly
worse than epsilon on their first trials are dropped. `(0, Inf)` (all trials
in one go) when `[abc] early_reject` or `[early_stop] enabled` is off, or
epsilon is still infinite (the first generation).
"""
function early_reject_cutoff(settings, epsilon::Real)
    early_stop = settings.early_stop
    num_trials = settings.solver_parameters.num_trials
    usable = settings.early_reject && early_stop.enabled && 0 < early_stop.first_trials < num_trials
    (usable && isfinite(epsilon)) || return (0, Inf)
    return (early_stop.first_trials, early_stop_margin(early_stop, num_trials) * epsilon)
end

"""
One scored proposal: its batch and place in the batch, its genes, its
distance (fitness, `PENALTY_FITNESS` if it failed or was rejected early),
its fitness terms (empty if it has none) and what went wrong (`""` if
nothing).
"""
struct ABCProposal
    batch::Int
    index::Int
    chromosome::Vector{Float64}
    distance::Float64
    terms::Vector{Float64}
    error::String
end

"""Write a batch's scored proposals to `path` (JSON), so a rerun can reuse them."""
function save_batch_scores(path::AbstractString, proposals::Vector{ABCProposal})
    data = [Dict("index" => p.index, "chromosome" => p.chromosome, "distance" => p.distance,
                 "terms" => p.terms, "error" => p.error) for p in proposals]
    temporary_path = path * ".tmp"      # never leave a half-written file behind
    open(io -> JSON3.pretty(io, data), temporary_path, "w")
    mv(temporary_path, path; force = true)
    return path
end

"""
    load_batch_scores(path, batch, chromosomes) -> Vector{ABCProposal} or nothing

The scores saved for batch `batch` by an earlier, stopped run, if `path`
exists and holds exactly these `chromosomes` (the proposals are drawn from a
fixed seed, so they match unless the settings changed). `nothing` otherwise.
"""
function load_batch_scores(path::AbstractString, batch::Integer, chromosomes::AbstractVector)
    isfile(path) || return nothing
    saved = JSON3.read(read(path, String))
    length(saved) == length(chromosomes) || return nothing
    proposals = [ABCProposal(batch, Int(entry.index), Float64.(entry.chromosome), Float64(entry.distance),
                             Float64.(entry.terms), String(entry.error)) for entry in saved]
    all(isapprox(p.chromosome, c; atol = 1e-12) for (p, c) in zip(proposals, chromosomes)) || return nothing
    return proposals
end

"""
    score_abc_batch(chromosomes, batch, epsilon, gen_dir, gen, settings; n_accepted, io) -> Vector{ABCProposal}

Simulate and score one batch of proposals, each in its own folder
`gen_dir/batch<b>/Phenotype<i>` and with its own simulation noise (ABC needs
independent draws of the model, so unlike the GA the proposals do not share
noise). A proposal clearly worse than `epsilon` on its first trials is
rejected early (`early_reject_cutoff`). Prints a progress row per proposal.
If this batch was already scored by a stopped run, its saved scores are
used instead. `n_accepted` (accepted so far this generation) is only shown.
"""
function score_abc_batch(chromosomes::AbstractVector, batch::Integer, epsilon::Real, gen_dir::AbstractString,
                         gen::Integer, settings; n_accepted::Integer, io::IO = stdout)
    batch_dir = joinpath(gen_dir, "batch$batch")
    scores_file = joinpath(batch_dir, "batch_scores.json")
    saved = load_batch_scores(scores_file, batch, chromosomes)
    if saved !== nothing
        log_info("ABC generation $gen, batch $batch: reusing the scores in $scores_file")
        return saved
    end
    mkpath(batch_dir)
    solver = settings.solver_parameters
    stats = fitness_options_term_names()
    first_trials, cutoff = early_reject_cutoff(settings, epsilon)
    note = "batch $batch  ·  epsilon $(fmt_epsilon(epsilon))  ·  $n_accepted/$(settings.n_particles) accepted so far"
    println(io, progress_header(gen, length(chromosomes), solver, stats; first_trials, note)); flush(io)
    proposals = ABCProposal[]
    best = Inf
    start_time = time()
    for (i, chromosome) in enumerate(chromosomes)
        phenotype = from_chromosome_phenotype(chromosome, gen)
        phenotype_dir = joinpath(batch_dir, "Phenotype$i")
        phenotype_start = time()
        noise_seed = hash((settings.seed, gen, batch, i, "abc noise"))
        outcome = evaluate_phenotype(phenotype, phenotype_dir, solver, settings.meg_data_dir, settings.sampling_rate;
                                     seed = noise_seed, first_trials, cutoff)
        record_evaluation!(phenotype, joinpath(phenotype_dir, "phenotype$i.json"), outcome.fitness,
                           outcome.terms, length(stats))
        terms = outcome.terms === nothing ? Float64[] : collect(Float64, outcome.terms)
        push!(proposals, ABCProposal(batch, i, chromosome, outcome.fitness, terms, something(outcome.err, "")))
        best = min(best, outcome.fitness)
        print_phenotype_result(io, gen, i, length(chromosomes), phenotype, outcome.fitness, outcome.terms,
                               outcome.err, best, time() - phenotype_start, time() - start_time, stats;
                               done = i, stopped = outcome.stopped, partial = outcome.partial)
    end
    save_batch_scores(scores_file, proposals)
    return proposals
end

"""
    save_abc_population(path, population; generation, n_proposed, term_names, prior)

Save a population as JSON: its particles (in the coordinates of `prior`, see
`prior_to_chromosome`), weights, distances, fitness terms and epsilon, with
the generation and how many proposals it took. Written last in a generation, so it also marks the generation as
finished.
"""
function save_abc_population(path::AbstractString, population::ABCPopulation; generation::Integer,
                             n_proposed::Integer, term_names, prior::AbstractString)
    # JSON has no Inf: the first generation's infinite epsilon is saved as null
    epsilon = isfinite(population.epsilon) ? population.epsilon : nothing
    data = Dict("generation" => generation, "epsilon" => epsilon, "n_proposed" => n_proposed,
                "particles" => collect(eachcol(population.particles)), "weights" => population.weights,
                "distances" => population.distances, "terms" => population.terms,
                "term_names" => string.(collect(term_names)), "prior" => prior,
                "genes" => string.(collect(GA_PARAM_ORDER)), "log_scale" => fmt_log_scaled())
    temporary_path = path * ".tmp"
    open(io -> JSON3.pretty(io, data), temporary_path, "w")
    mv(temporary_path, path; force = true)
    return path
end

"""
    load_abc_population(path, prior) -> (population, generation)

Read a population saved by `save_abc_population`. Throws if it was saved
with another prior, other genes or another log10 coding.
"""
function load_abc_population(path::AbstractString, prior::AbstractString)
    saved = JSON3.read(read(path, String))
    saved.prior == prior || throw(ArgumentError(
        "$path was saved with [abc] prior = \"$(saved.prior)\", not \"$prior\"; use a new --abc.out_dir"))
    genes = join(string.(GA_PARAM_ORDER), " ")
    (join(saved.genes, " ") == genes && saved.log_scale == fmt_log_scaled()) || throw(ArgumentError(
        "$path was saved with other genes or another [genotype] log_scale; use a new --abc.out_dir"))
    particles = reduce(hcat, [Float64.(particle) for particle in saved.particles])
    population = ABCPopulation(particles, Float64.(saved.weights), Float64.(saved.distances),
                               [Float64.(t) for t in saved.terms],
                               saved.epsilon === nothing ? Inf : Float64(saved.epsilon))
    return population, Int(saved.generation)
end

"""
    start_abc_population(settings; restart_gen = nothing) -> (population or nothing, first_gen)

Where to start: with `restart_gen`, the population of generation
`restart_gen - 1` (or the prior for 1); otherwise the last finished
generation in `out_dir`, if any (a stopped run carries on), else the prior.
"""
function start_abc_population(settings; restart_gen = nothing)
    finished = filter(gen -> isfile(joinpath(generation_dir(settings.out_dir, gen), "population.json")),
                      generation_numbers(settings.out_dir))
    previous_gen = restart_gen !== nothing ? restart_gen - 1 : (isempty(finished) ? 0 : maximum(finished))
    previous_gen == 0 && return nothing, 1
    path = joinpath(generation_dir(settings.out_dir, previous_gen), "population.json")
    isfile(path) || throw(ArgumentError("cannot start at generation $(previous_gen + 1): no $path"))
    population, _ = load_abc_population(path, settings.prior)
    log_info("Resuming ABC-SMC from $path")
    return population, previous_gen + 1
end

"""The `Gen<g>` numbers in a run folder (finished or not), from either folder layout."""
function generation_numbers(run_dir::AbstractString)
    numbers = Int[]
    for folder in (run_dir, joinpath(run_dir, GENERATIONS_FOLDER))
        isdir(folder) || continue
        for name in readdir(folder)
            m = match(r"^Gen(\d+)$", name)
            m === nothing || push!(numbers, parse(Int, m.captures[1]))
        end
    end
    return sort!(unique!(numbers))
end

"""Epsilon for display: `none (prior)` in the first generation, where it is infinite."""
fmt_epsilon(epsilon::Real) = isfinite(epsilon) ? fmt(epsilon) : "none (prior)"

"""The decoded parameter values of a chromosome, in `GA_PARAM_ORDER`."""
chromosome_values(chromosome) = params_to_vector(decode_params(chromosome))

"""The parameter values of a particle given in the coordinates of `prior`."""
particle_values(point, prior::AbstractString) = chromosome_values(prior_to_chromosome(point, prior))

"""
    write_proposals_csv(path, proposals, epsilon, term_names)

Every proposal of a generation, one row each: batch, index, whether it was
accepted, its distance, fitness terms, the error (if any) and its
parameter values.
"""
function write_proposals_csv(path::AbstractString, proposals::Vector{ABCProposal}, epsilon::Real, term_names)
    open(path, "w") do io
        println(io, join(["batch", "index", "accepted", "distance", string.(term_names)...,
                          string.(GA_PARAM_ORDER)..., "error"], ","))
        for p in proposals
            terms = isempty(p.terms) ? fill(NaN, length(term_names)) : p.terms
            println(io, join([p.batch, p.index, is_accepted(p.distance, epsilon), p.distance, terms...,
                              chromosome_values(p.chromosome)..., "\"$(replace(p.error, '"' => '\''))\""], ","))
        end
    end
    return path
end

"""
    write_particles_csv(path, population, term_names, prior)

The accepted particles, one row each: weight, distance, fitness terms and
parameter values.
"""
function write_particles_csv(path::AbstractString, population::ABCPopulation, term_names, prior::AbstractString)
    open(path, "w") do io
        println(io, join(["particle", "weight", "distance", string.(term_names)..., string.(GA_PARAM_ORDER)...], ","))
        for i in 1:length(population)
            println(io, join([i, population.weights[i], population.distances[i], population.terms[i]...,
                              particle_values(population.particles[:, i], prior)...], ","))
        end
    end
    return path
end

"""
    abc_summary(population, gen, n_proposed, term_names, prior; elapsed) -> String

The report of one generation: epsilon, how many proposals were accepted,
the effective sample size, the distances and fitness terms of the
particles, and each parameter's weighted median and 5-95% range.
"""
function abc_summary(population::ABCPopulation, gen::Integer, n_proposed::Integer, term_names,
                     prior::AbstractString; elapsed::Real)
    n = length(population)
    weights = Weights(population.weights)
    lines = ["ABC-SMC generation $gen: epsilon $(fmt_epsilon(population.epsilon)), $n particles accepted from " *
             "$n_proposed proposals ($(fmt(100 * n / n_proposed))%), effective sample size " *
             "$(fmt(effective_sample_size(population.weights))), $(fmt_duration(elapsed))",
             "Distance (fitness) of the particles: best $(fmt(minimum(population.distances))), " *
             "median $(fmt(median(population.distances))), worst $(fmt(maximum(population.distances)))",
             "Fitness terms, weighted median (5% - 95%) over the particles:"]
    for (k, name) in enumerate(term_names)
        values = [terms[k] for terms in population.terms]
        low, middle, high = quantile(values, weights, [0.05, 0.5, 0.95])
        push!(lines, "  " * rpad(string(name), 18) * "$(fmt(middle))  ($(fmt(low)) - $(fmt(high)))")
    end
    push!(lines, "Parameters, weighted median (5% - 95%) over the particles:")
    values = reduce(hcat, [particle_values(particle, prior) for particle in eachcol(population.particles)])
    for (k, name) in enumerate(GA_PARAM_ORDER)
        low, middle, high = quantile(values[k, :], weights, [0.05, 0.5, 0.95])
        low_bound, high_bound = PARAM_BOUNDS[name]
        width = (high - low) / (high_bound - low_bound)
        push!(lines, "  " * rpad(string(name), 8) * rpad(fmt(middle; d = 4), 10) *
                     "($(fmt(low; d = 4)) - $(fmt(high; d = 4)))  covers $(fmt(100 * width; d = 2))% of its bounds")
    end
    return join(lines, "\n") * "\n"
end

"""
    abc_progress_row(gen, population, n_proposed; elapsed) -> NamedTuple

One row of the ABC `progress.csv`.
"""
function abc_progress_row(gen::Integer, population::ABCPopulation, n_proposed::Integer; elapsed::Real)
    return (
        generation = gen,
        epsilon = population.epsilon,
        n_particles = length(population),
        n_proposed = n_proposed,
        acceptance_rate = length(population) / n_proposed,
        effective_sample_size = effective_sample_size(population.weights),
        best_distance = minimum(population.distances),
        median_distance = median(population.distances),
        minutes = round(elapsed / 60; digits = 2),
    )
end

"""Short description of an ABC-SMC run, printed once at the start."""
function abc_run_header(settings, first_gen::Integer)
    solver = settings.solver_parameters
    first_trials, _ = early_reject_cutoff(settings, 1.0)
    reject = first_trials == 0 ? "early reject off" :
             "early reject after $first_trials trials if partial fitness > " *
             "$(fmt(early_stop_margin(settings.early_stop, solver.num_trials))) × epsilon"
    return """
    JuliaBetaBurstsGA ABC-SMC  ·  generations $first_gen-$(settings.num_generations)  ·  $(settings.n_particles) particles, batches of $(settings.batch_size)  ·  $(Threads.nthreads()) threads
    trials $(solver.num_trials) × $(fmt(trial_seconds(solver))) s at $(settings.sampling_rate) Hz  ·  seed $(settings.seed)  ·  distance = fitness $(fmt_fitness_options())
    prior uniform in the $(settings.prior)  ·  next epsilon = q$(round(Int, 100 * settings.epsilon_quantile)) of the distances  ·  $reject  ·  log10-coded: $(fmt_log_scaled())
    output $(settings.out_dir)  ·  details in abc_log.txt"""
end

"""
    run_abc!(settings; restart_gen = nothing, io = stdout) -> ABCPopulation or nothing

Run ABC-SMC for generations `first_gen:settings.num_generations` (see
`start_abc_population` for where it starts). Generation 1 draws from the
prior and keeps every proposal that the fitness can score; each later
generation lowers epsilon to the `epsilon_quantile` quantile of the last
generation's distances (not below `min_epsilon`) and keeps the proposals
within it (`abc_generation`). After each generation it writes
`particles.csv`, `proposals.csv`, `summary.txt`, `population.json` and a
`progress.csv` row.

Stops after `num_generations`, once epsilon has reached `min_epsilon`, or
when a generation would need more than `max_proposals_per_generation`
proposals (acceptance below `min_acceptance_rate`). Returns the last
finished population: the answer.
"""
function run_abc!(settings; restart_gen = nothing, io::IO = stdout)
    check_meg_reference(settings.meg_data_dir; stats = fitness_options_stats())
    term_names = fitness_options_term_names()
    population, first_gen = start_abc_population(settings; restart_gen)
    println(io, abc_run_header(settings, first_gen)); flush(io)
    max_proposals = max_proposals_per_generation(settings)
    for gen in first_gen:settings.num_generations
        if population !== nothing && population.epsilon <= settings.min_epsilon
            println(io, "ABC-SMC stopped: epsilon has reached min_epsilon $(settings.min_epsilon)")
            break
        end
        epsilon = population === nothing ? Inf :
                  next_epsilon(population, settings.epsilon_quantile; min_epsilon = settings.min_epsilon)
        log_info("Starting ABC-SMC generation $gen: epsilon $(fmt_epsilon(epsilon))")
        gen_dir = generation_dir(settings.out_dir, gen)
        mkpath(gen_dir)
        start_time = time()

        scored = ABCProposal[]
        function score_batch(chromosomes, batch, epsilon)
            n_accepted = count(p -> is_accepted(p.distance, epsilon), scored)
            proposals = score_abc_batch(chromosomes, batch, epsilon, gen_dir, gen, settings; n_accepted, io)
            append!(scored, proposals)
            return [(p.distance, p.terms) for p in proposals]
        end
        new_population, n_proposed = abc_generation(score_batch, population, epsilon;
            n_particles = settings.n_particles, batch_size = settings.batch_size, seed = settings.seed,
            gen, prior = settings.prior, max_proposals)
        write_proposals_csv(joinpath(gen_dir, "proposals.csv"), scored, epsilon, term_names)
        elapsed = time() - start_time

        if new_population === nothing
            message = "ABC-SMC stopped in generation $gen: fewer than $(settings.n_particles) of " *
                      "$n_proposed proposals within epsilon $(fmt(epsilon)) (acceptance below " *
                      "min_acceptance_rate $(settings.min_acceptance_rate)). The result is generation $(gen - 1)."
            println(io, message); log_info(message)
            break
        end
        population = new_population
        report = abc_summary(population, gen, n_proposed, term_names, settings.prior; elapsed)
        print(io, "\n", report); flush(io)
        log_info("\n" * report)
        write(joinpath(gen_dir, "summary.txt"), report)
        write_particles_csv(joinpath(gen_dir, "particles.csv"), population, term_names, settings.prior)
        append_progress_csv(joinpath(settings.out_dir, "progress.csv"),
                            abc_progress_row(gen, population, n_proposed; elapsed))
        save_abc_population(joinpath(gen_dir, "population.json"), population;
                            generation = gen, n_proposed, term_names, prior = settings.prior)
    end
    return population
end
