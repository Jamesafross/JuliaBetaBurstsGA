# Racing: spend trials only where they change the ranking.
#
# Every phenotype of a generation first runs a short batch of trials. After
# each batch, every phenotype still racing is scored on the trials run so far,
# and a non-elite that is clearly worse than the leaders is dropped. "Clearly
# worse" is a paired bootstrap test: the trials are resampled (the same picks
# for both phenotypes, which share their noise) and the phenotype is dropped
# if it beats the reference phenotype in fewer than 1 - confidence of the
# resamples. The reference is the n_leaders-th best phenotype still racing.
# Phenotypes that keep up run more batches, up to max_trials. Elites are
# never dropped and always run max_trials, so their fitness histories stay
# comparable. Used by the GA instead of [early_stop] when [racing] enabled.
# Each round's trials, of all phenotypes still racing, are run as one pool
# shared by the threads, so short batches still keep every thread busy.

"""
    racing_from_config(cfg) -> NamedTuple

Racing settings from `[racing]` (see config/ga/trials.toml). `enabled` is false when
the section is missing.
"""
function racing_from_config(cfg::AbstractDict)
    section = get(cfg, "racing", Dict{String,Any}())
    return (enabled      = get(section, "enabled", false),
            first_trials = get(section, "first_trials", 10),
            batch_trials = get(section, "batch_trials", 10),
            max_trials   = get(section, "max_trials", 60),
            n_leaders    = get(section, "n_leaders", 25),
            confidence   = Float64(get(section, "confidence", 0.95)),
            n_bootstrap  = get(section, "n_bootstrap", 500))
end

"""
    racing_batches(first_trials, batch_trials, max_trials) -> Vector{UnitRange{Int}}

The trial numbers run in each round: `1:first_trials`, then `batch_trials`
more at a time, the last batch cut at `max_trials`.
"""
function racing_batches(first_trials::Integer, batch_trials::Integer, max_trials::Integer)
    batches = [1:min(first_trials, max_trials)]
    while last(batches[end]) < max_trials
        start = last(batches[end]) + 1
        push!(batches, start:min(start + batch_trials - 1, max_trials))
    end
    return batches
end

"""
    meg_reference(meg_data_dir; stats, match, scale, weights, recording, width_weight, width_weights) -> NamedTuple

The MEG values of each fitness statistic with their divisor and weight (and
the width term weight), read once so fitnesses can be computed from burst
statistics held in memory (`fitness_of_trials`). Keyword arguments as in
`fitness_options_from_config`.
"""
function meg_reference(meg_data_dir::AbstractString; stats = (:duration, :power, :num_bursts),
                       match::Symbol = :distribution, scale::Symbol = :meg_std, weights = ntuple(_ -> 1.0, length(stats)),
                       recording::Integer = 0, width_weight::Real = 0.0,
                       width_weights = ntuple(_ -> 1.0, length(stats)), e_beta_weight::Real = 0.0,
                       e_beta_band = (13.0, 30.0), beta_share_target::Real = 0.0,
                       near_hopf_weight::Real = 0.0, near_hopf_decay_rate::Real = 3.0,
                       rates_weight::Real = 0.0, max_rate_E::Real = 10.0, max_rate_S::Real = 20.0, min_rate::Real = 0.0)
    values = [read_meg_stat(joinpath(meg_data_dir, "real_data_$(stat_suffix(name)).txt"), recording)
              for name in stats]
    divisors = [stat_scale(v, scale) for v in values]
    return (; stats = Tuple(stats), match, values, divisors, weights = collect(Float64, weights),
            width_weight = Float64(width_weight), width_weights = collect(Float64, width_weights),
            e_beta_weight = Float64(e_beta_weight), near_hopf_weight = Float64(near_hopf_weight),
            rates_weight = Float64(rates_weight))
end

"""
    fitness_of_trials(meg, burst_stats, trials) -> Float64

The summed fitness (as `calculate_fitness`) of a phenotype's burst
statistics (one value per trial, as `burst_stats` returns them) using
only the trials at positions `trials`, which may repeat (bootstrap
resamples). `Inf` if a statistic has no finite value in those trials.
"""
function fitness_of_trials(meg, burst_stats, trials::AbstractVector{<:Integer})
    total = 0.0
    for (k, name) in enumerate(meg.stats)
        model_values = filter(isfinite, getproperty(burst_stats, name)[trials])
        isempty(model_values) && return Inf
        total += meg.weights[k] * stat_distance(meg.values[k], model_values, meg.match) / meg.divisors[k]
        if meg.width_weight > 0 && WIDTH_TERMS_COUNT[]
            total += meg.weights[k] * meg.width_weight * meg.width_weights[k] * width_term(meg.values[k], model_values)
        end
    end
    meg.e_beta_weight > 0 && (total += meg.e_beta_weight * e_beta_term(burst_stats.e_beta[trials]))
    meg.near_hopf_weight > 0 && (total += meg.near_hopf_weight * mean(burst_stats.near_hopf[trials]))
    meg.rates_weight > 0 && (total += meg.rates_weight * mean(burst_stats.rates[trials]))
    return total
end

"""
    chance_better(meg, stats_a, stats_b, n_trials, n_bootstrap, rng) -> Float64

How often phenotype A has the lower (better) fitness than phenotype B when
their first `n_trials` trials are resampled with replacement, the same picks
for both (they share the noise of each trial). Ties count half. Near 0: A is
clearly worse than B.
"""
function chance_better(meg, stats_a, stats_b, n_trials::Integer, n_bootstrap::Integer, rng)
    wins = 0.0
    for _ in 1:n_bootstrap
        picks = rand(rng, 1:n_trials, n_trials)
        fitness_a = fitness_of_trials(meg, stats_a, picks)
        fitness_b = fitness_of_trials(meg, stats_b, picks)
        wins += fitness_a < fitness_b ? 1.0 : fitness_a == fitness_b ? 0.5 : 0.0
    end
    return wins / n_bootstrap
end

"""
    phenotypes_to_drop(scores, still_racing, is_elite, burst_stats, meg, n_trials, racing, rng)
        -> Vector{Int}

The non-elite phenotypes, among those `still_racing`, that are clearly worse
than the reference: the `racing.n_leaders`-th best by `scores` (fitness on
the `n_trials` trials run so far). A phenotype is clearly worse if it beats
the reference in fewer than `1 - racing.confidence` of `racing.n_bootstrap`
paired resamples of the trials (`chance_better`). Nobody is dropped while
`racing.n_leaders` or fewer are racing.
"""
function phenotypes_to_drop(scores, still_racing, is_elite, burst_stats, meg, n_trials, racing, rng)
    racers = findall(still_racing)
    length(racers) > racing.n_leaders || return Int[]
    reference = racers[sortperm(scores[racers])[racing.n_leaders]]
    dropped = Int[]
    for i in racers
        (is_elite[i] || scores[i] <= scores[reference]) && continue
        chance = chance_better(meg, burst_stats[i], burst_stats[reference], n_trials, racing.n_bootstrap, rng)
        chance < 1 - racing.confidence && push!(dropped, i)
    end
    return dropped
end

"""
    race_generation!(population, gen_dir, solver_parameters, meg_data_dir,
                     sampling_rate; seed, gen, ngens, racing, io) -> (fitnesses, stopped, partials)

Evaluate a generation by racing (see the top of this file and
`racing_from_config`), as a drop-in for `evaluate_generation!`: same outputs,
fitness histories, `phenotype<i>.json` files and progress rows. Every
phenotype runs the trials of `racing_batches` in turn until it fails, is
dropped (fitness `PENALTY_FITNESS`, `stopped[i] = true`, `partials[i]` its
fitness on the trials it ran) or reaches `racing.max_trials`, which replaces
`solver_parameters.num_trials`. Elites always run every trial. A phenotype
that runs every trial gets exactly the fitness of a single-batch evaluation
on `racing.max_trials` trials. A line per round says how many are still
racing; each phenotype's row is printed when it is done.
"""
function race_generation!(
    population::Vector{Phenotype},
    gen_dir::AbstractString,
    solver_parameters::SolverParameters,
    meg_data_dir::AbstractString,
    sampling_rate;
    seed = nothing,
    gen::Integer = 0,
    ngens = nothing,
    racing,
    io::IO = stdout,
)
    mkpath(gen_dir)
    n = length(population)
    stat_names = fitness_options_term_names()
    solver = SolverParameters(solver_parameters.dt, solver_parameters.time_span,
                              solver_parameters.time_range, racing.max_trials)
    batches = racing_batches(racing.first_trials, racing.batch_trials, racing.max_trials)
    println(io, progress_header(gen, n, solver, stat_names; ngens, note = fmt_racing(racing))); flush(io)
    meg = meg_reference(meg_data_dir; fitness_options...)
    rng = Xoshiro(hash((seed, gen, :racing)))

    is_elite = [phenotype.elite for phenotype in population]
    phenotype_dirs = [joinpath(gen_dir, "Phenotype$(i)") for i in 1:n]
    burst_stats = Vector{Any}(nothing, n)        # per-trial statistics of the trials run so far
    errors = Vector{Union{Nothing,String}}(nothing, n)
    still_racing = trues(n)
    stopped = falses(n)
    partials = fill(NaN, n)
    fitnesses = fill(PENALTY_FITNESS, n)
    seconds_spent = zeros(n)
    start_time = time()
    n_done = 0

    # save phenotype i's result and print its row, once it is done
    function finish!(i, fitness, terms)
        n_done += 1
        fitnesses[i] = fitness
        phenotype = population[i]
        record_evaluation!(phenotype, joinpath(phenotype_dirs[i], "phenotype$(i).json"), fitness, terms,
                           length(stat_names))
        best = minimum(fitnesses)
        elapsed = time() - start_time
        print_phenotype_result(io, gen, i, n, phenotype, fitness, terms, errors[i], best, seconds_spent[i],
                               elapsed, stat_names; done = n_done, stopped = stopped[i], partial = partials[i])
    end

    for (round, trials) in enumerate(batches)
        racers = findall(still_racing)
        round_start = time()
        new_stats, round_errors = run_racing_round(population[racers], solver, sampling_rate, trials; seed)
        round_seconds = time() - round_start
        for (k, i) in enumerate(racers)
            seconds_spent[i] += round_seconds / length(racers)   # its share of the round
            errors[i] = round_errors[k]
            if errors[i] === nothing
                burst_stats[i] = burst_stats[i] === nothing ? new_stats[k] : map(vcat, burst_stats[i], new_stats[k])
                write_burst_stats(phenotype_dirs[i], burst_stats[i])
            else
                log_info("$(phenotype_dirs[i]): $(errors[i])")
                still_racing[i] = false
                finish!(i, PENALTY_FITNESS, nothing)
            end
        end
        n_trials = last(trials)
        scores = [still_racing[i] ? fitness_of_trials(meg, burst_stats[i], 1:n_trials) : Inf for i in 1:n]
        if round < length(batches)
            for i in phenotypes_to_drop(scores, still_racing, is_elite, burst_stats, meg, n_trials, racing, rng)
                still_racing[i] = false
                stopped[i] = true
                partials[i] = scores[i]
                errors[i] = "dropped after $n_trials trials: $(fmt(scores[i]))"
                finish!(i, PENALTY_FITNESS, nothing)
            end
        end
        racers = findall(still_racing)
        best_score = isempty(racers) ? NaN : minimum(scores[racers])
        message = racing_round_message(round, trials, length(racers), count(stopped),
                                       n_done - count(stopped), best_score, time() - start_time)
        println(io, "   " * message); flush(io)
        log_info("[Gen $gen] $message")
    end

    # the phenotypes that ran every trial: score them from the saved files, as evaluate_phenotype does
    for i in findall(still_racing)
        log_burst_problems(phenotype_dirs[i], burst_stats[i])
        terms, errors[i] = saved_fitness_terms(meg_data_dir, phenotype_dirs[i])
        finish!(i, terms === nothing ? PENALTY_FITNESS : fitness_total(terms), terms)
    end
    log_info("Generation $gen: $(count(stopped)) of $n phenotypes dropped by racing")
    return fitnesses, stopped, partials
end

"""
    racing_round_message(round, trials, n_racing, n_dropped, n_failed, best_score, seconds)

The line printed after each round, e.g. `Round 2 (trials 11-20): 40 still
racing, 55 dropped, 5 failed, best 1.02 on 20 trials  ·  3m 10s`.
"""
racing_round_message(round, trials, n_racing, n_dropped, n_failed, best_score, seconds) =
    "Round $round (trials $(first(trials))-$(last(trials))): $n_racing still racing, " *
    "$n_dropped dropped, $n_failed failed, best $(fmt(best_score)) " *
    "on $(last(trials)) trials  ·  $(fmt_duration(seconds))"

"""
    saved_fitness_terms(meg_data_dir, phenotype_dir) -> (terms, error)

The fitness terms of a phenotype that ran every trial, computed from the
burst statistics saved in `phenotype_dir` (as `evaluate_phenotype` does).
On a failure `terms` is `nothing` and `error` says why; otherwise `error`
is `nothing`.
"""
function saved_fitness_terms(meg_data_dir::AbstractString, phenotype_dir::AbstractString)
    try
        return fitness_terms(meg_data_dir, phenotype_dir; fitness_options...), nothing
    catch e
        log_info("$(phenotype_dir): fitness FAILED: $(sprint(showerror, e))")
        no_bursts = is_no_bursts_error(e)
        message = no_bursts ? "no bursts found in any trial" :
                              "fitness failed: $(first(sprint(showerror, e), 120))"
        return nothing, message
    end
end

"""
    run_racing_round(phenotypes, solver_parameters, sampling_rate, trials; seed)
        -> (burst_stats, errors)

Simulate the trials numbered `trials` of every phenotype in
`phenotypes`. All their trials go into one pool shared by the threads, one
trial (simulation, then burst detection) per job, so every thread stays busy
even when each phenotype runs only a few trials. Trial `j` gets the same
noise and HMM seed as in a single-batch evaluation, so the results are the
same. Returns, for each phenotype, its burst statistics of these trials and
an error message (`nothing` if all went well; then the statistics are
`nothing`).
"""
function run_racing_round(phenotypes, solver, sampling_rate, trials::AbstractUnitRange; seed)
    jobs = [(k, trial) for k in eachindex(phenotypes) for trial in trials]
    results = Vector{Any}(undef, length(jobs))
    near_hopf = near_hopf_of.(phenotypes)
    rates = rates_penalty_of.(phenotypes)
    Threads.@threads :dynamic for job in eachindex(jobs)
        k, trial = jobs[job]
        results[job] = run_one_trial(phenotypes[k], solver, sampling_rate, trial; seed, near_hopf = near_hopf[k],
                                     rates = rates[k])
    end
    burst_stats = Vector{Any}(nothing, length(phenotypes))
    errors = Vector{Union{Nothing,String}}(nothing, length(phenotypes))
    for k in eachindex(phenotypes)
        mine = results[[job for job in eachindex(jobs) if jobs[job][1] == k]]   # in trial order
        n_blown_up = count(==(:blew_up), mine)
        failure = findfirst(r -> r isa String, mine)
        if n_blown_up > 0
            errors[k] = "simulation blew up ($n_blown_up/$(length(trials)) trials of $(first(trials))-$(last(trials)))"
        elseif failure !== nothing
            errors[k] = mine[failure]
        else
            burst_stats[k] = reduce((a, b) -> map(vcat, a, b), mine)
        end
    end
    return burst_stats, errors
end

"""
    run_one_trial(phenotype, solver_parameters, sampling_rate, trial; seed)

Simulate trial number `trial` of one phenotype and find its
bursts (not threaded: `run_racing_round` runs many trials at once).
Returns its burst statistics, `:blew_up` if the simulation blew up, or a
short error message if something failed.
"""
function run_one_trial(phenotype::Phenotype, solver::SolverParameters, sampling_rate, trial::Integer; seed,
                       near_hopf = near_hopf_of(phenotype), rates = rates_penalty_of(phenotype))
    stage = "simulation"
    try
        signal, e_beta = simulate_trials(phenotype, solver, trial:trial; seed)
        all(isfinite, signal) || return :blew_up
        stage = "burst detection"
        return burst_stats_of_trials(signal, sampling_rate, trial:trial; threaded = false, e_beta, near_hopf,
                                     rates)
    catch e
        e isa InterruptException && rethrow()
        return "$stage failed on trial $trial: $(first(sprint(showerror, e), 120))"
    end
end

"""One-line description of the racing settings, for the run and generation headers."""
fmt_racing(racing) =
    "racing: $(racing.first_trials) trials, then +$(racing.batch_trials) per round up to " *
    "$(racing.max_trials) while not clearly worse than number $(racing.n_leaders) in the ranking " *
    "($(round(Int, 100 * racing.confidence))% bootstrap)"
