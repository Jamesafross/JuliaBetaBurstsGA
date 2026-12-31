# Evaluating a generation: simulate each phenotype, measure its bursts,
# score it against the MEG data, and stop clearly bad phenotypes
# early (after a first batch of trials) to save time.

"""Save a phenotype's simulated signals (trials × time) as `phenotype_dir/pop_current.jld2`."""
function save_pop_current_jld2(phenotype_dir::AbstractString, pop_current)
    mkpath(phenotype_dir)
    path = joinpath(phenotype_dir, "pop_current.jld2")
    @save path pop_current
    return path
end

"""
    is_no_bursts_error(e) -> Bool

Whether the exception `e` from `fitness_terms` means that a statistic had no
finite value at all: no bursts were found in any trial. That is a result
(the phenotype scores the penalty), not a bug.
"""
is_no_bursts_error(e) = e isa ArgumentError && occursin("no finite values", e.msg)

"""
    record_evaluation!(phenotype, phenotype_file, fitness, terms, n_terms)

Add one evaluation to `phenotype`: `fitness` to its `fitness_history` and
the separate fitness `terms` to its `objective_history` (`n_terms` copies
of `PENALTY_FITNESS` when `terms` is `nothing`: failed or stopped), then
save it as `phenotype_file`. A failed save is logged and never stops the run.
"""
function record_evaluation!(phenotype::Phenotype, phenotype_file::AbstractString, fitness::Real, terms,
                            n_terms::Integer)
    push!(phenotype.fitness_history, fitness)
    push!(phenotype.objective_history, terms === nothing ? fill(PENALTY_FITNESS, n_terms) : collect(Float64, terms))
    try
        save_phenotype_json(phenotype, phenotype_file)
    catch e
        log_info("$(basename(phenotype_file)): JSON save FAILED: $(e)")
    end
    return phenotype
end

"""
    simulate_unfiltered_trials(phenotype, solver_parameters, trials; seed) -> (signals, e_beta)

The trials of `simulate_trials`, before the output filter.
"""
function simulate_unfiltered_trials(phenotype::Phenotype, solver::SolverParameters, trials::AbstractUnitRange;
                                    seed = nothing)
    e_beta = fill(NaN, length(trials))
    signals = monte_carlo_loop(phenotype, solver.dt, solver.time_range, solver.time_span, length(trials);
                               seed, first_trial = first(trials), e_beta,
                               e_beta_band = get(fitness_options, :e_beta_band, (13.0, 30.0)),
                               beta_share_target = get(fitness_options, :beta_share_target, 0.0))
    return signals, e_beta
end

"""
    simulate_trials(phenotype, solver_parameters, trials; seed) -> (signals, e_beta)

Simulate the trials numbered `trials` (a range such as `11:20`) of one
phenotype. `signals` has one row per trial, filtered to `[solver] output_band`
(`filter_output!`); `e_beta`, measured before that filter, holds each trial's
`beta_rhythm_score` (how beta-heavy the E rate is compared with the output, in
`[fitness] e_beta_band`, and the output itself, `[fitness] beta_share_target`). Trial `j` always gets the same noise, whichever
batch it is run in.
"""
function simulate_trials(phenotype::Phenotype, solver::SolverParameters, trials::AbstractUnitRange;
                         seed = nothing)
    signals, e_beta = simulate_unfiltered_trials(phenotype, solver, trials; seed)
    sampling_rate = 1000 / (solver.time_range[2] - solver.time_range[1])   # time_range in ms
    return filter_output!(signals, sampling_rate), e_beta
end

"""
    near_hopf_of(phenotype; options = fitness_options) -> Float64

The phenotype's `near_hopf_penalty` with the `[fitness]` settings of this run, 0 if
`near_hopf_weight` is 0.
"""
function near_hopf_of(phenotype::Phenotype; options = fitness_options)
    get(options, :near_hopf_weight, 0.0) > 0 || return 0.0
    return near_hopf_penalty(phenotype.params; max_decay_rate = options.near_hopf_decay_rate,
                             band = options.e_beta_band)
end

"""
    rates_penalty_of(phenotype; options = fitness_options) -> Float64

The phenotype's `rates_penalty` with the `[fitness]` settings of this run, 0 if
`rates_weight` is 0.
"""
function rates_penalty_of(phenotype::Phenotype; options = fitness_options)
    get(options, :rates_weight, 0.0) > 0 || return 0.0
    return rates_penalty(phenotype.params; options.max_rate_E, options.max_rate_S, min_rate = get(options, :min_rate, 0.0),
                         min_rate_E = get(options, :min_rate_E, 0.0), min_loop_gain = get(options, :min_loop_gain, 0.0),
                         loop_gain_to_inhibitory = get(options, :loop_gain_to_inhibitory, 0.0))
end

"""
    burst_stats_of_trials(signals, sampling_rate, trials; e_beta = nothing, near_hopf = nothing, rates = nothing) -> NamedTuple

Find the bursts (`burst_stats`) in the simulated `signals` of the trials
numbered `trials` (one row each), in parallel if `threaded`. Trial
`j` always gets the same HMM seed, whichever batch it is run in. A trial
whose HMM collapsed (no bursts) gets a rate of 0 (`silent_rows_as_zero_rate`).
The trials' `e_beta` ratios (from `simulate_trials`), if given, are kept with
the statistics as `e_beta`, and the phenotype's `near_hopf` penalty
(`near_hopf_of`) as `near_hopf` and its firing-rate penalty (`rates_penalty_of`) as `rates`,
the same value for every trial.
"""
function burst_stats_of_trials(signals::AbstractMatrix, sampling_rate, trials::AbstractUnitRange;
                               threaded::Bool = true, e_beta = nothing, near_hopf = nothing, rates = nothing)
    # HMMMAR seeds row r with seed + r: offset it so trial j keeps its seed
    stats = silent_rows_as_zero_rate(
        burst_stats(signals, sampling_rate, burst_options; threaded, seed_offset = first(trials) - 1))
    e_beta === nothing || (stats = merge(stats, (; e_beta = collect(Float64, e_beta))))
    near_hopf === nothing || (stats = merge(stats, (; near_hopf = fill(Float64(near_hopf), length(trials)))))
    return rates === nothing ? stats : merge(stats, (; rates = fill(Float64(rates), length(trials))))
end

"""
    evaluate_phenotype(phenotype, phenotype_dir, solver_parameters, meg_data_dir, sampling_rate;
                       seed, first_trials = 0, cutoff = Inf) -> NamedTuple

Simulate one phenotype's trials, find their bursts (writing
`pop_current_burst_*.txt` to `phenotype_dir`) and score them against the MEG
statistics.

With `0 < first_trials < num_trials` the trials are run in two batches.
The first `first_trials` go through simulation, burst detection and fitness; their
fitness is the `partial` fitness. If it is above `cutoff` (or the first
batch blows up) the phenotype is stopped there, without running the other
trials. Otherwise the remaining trials are run and the fitness is computed
on all of them. Trial `j` gets the same simulation noise and HMM seed
whichever batch it is in, so a phenotype that is not stopped gets exactly
the fitness of a single-batch evaluation.

Returns `(fitness, terms, err, partial, stopped)`. On a failure or an early
stop the fitness is `PENALTY_FITNESS`, `terms` is `nothing` and `err` says
what happened; `stopped` is true only for an early stop.
"""
function evaluate_phenotype(phenotype::Phenotype, phenotype_dir::AbstractString, solver::SolverParameters,
                            meg_data_dir::AbstractString, sampling_rate; seed = nothing,
                            first_trials::Integer = 0, cutoff::Real = Inf)
    mkpath(phenotype_dir)
    n_trials = solver.num_trials
    batches = 0 < first_trials < n_trials ? [1:first_trials, (first_trials + 1):n_trials] : [1:n_trials]
    stage = "simulation"   # for the error message if something fails
    partial = NaN
    near_hopf, rates = near_hopf_of(phenotype), rates_penalty_of(phenotype)
    result(fitness, terms, err; stopped = false) = (; fitness, terms, err, partial, stopped)
    try
        simulations = Matrix{Float64}[]
        stats = nothing
        for (batch, trials) in enumerate(batches)
            stage = "simulation"
            signals, e_beta = simulate_trials(phenotype, solver, trials; seed)
            if !all(isfinite, signals)
                n_blown_up = count(trial -> !all(isfinite, trial), eachrow(signals))
                return result(PENALTY_FITNESS, nothing,
                              "simulation blew up ($n_blown_up/$(length(trials)) trials" *
                              (length(batches) > 1 ? " of batch $batch)" : ")"))
            end
            push!(simulations, signals)
            stage = "burst detection"
            batch_stats = burst_stats_of_trials(signals, sampling_rate, trials; e_beta, near_hopf, rates)
            stats = stats === nothing ? batch_stats : map(vcat, stats, batch_stats)
            write_burst_stats(phenotype_dir, stats)
            if batch == 1 && length(batches) > 1
                stage = "fitness"
                partial = try
                    fitness_total(fitness_terms(meg_data_dir, phenotype_dir; fitness_options...))
                catch e
                    is_no_bursts_error(e) || rethrow()
                    Inf     # no bursts in any trial of the first batch
                end
                if !(partial <= cutoff)
                    return result(PENALTY_FITNESS, nothing,
                                  "stopped after $(length(trials)) trials: $(fmt(partial)) > cutoff $(fmt(cutoff))";
                                  stopped = true)
                end
            end
        end
        log_burst_problems(phenotype_dir, stats)
        SAVE_TIMESERIES && save_pop_current_jld2(phenotype_dir, reduce(vcat, simulations))
        stage = "fitness"
        terms = fitness_terms(meg_data_dir, phenotype_dir; fitness_options...)
        return result(fitness_total(terms), terms, nothing)
    catch e
        log_info("$(phenotype_dir): $stage FAILED: $(sprint(showerror, e))")
        log_info("stacktrace: $(sprint(Base.show_backtrace, catch_backtrace()))")
        no_bursts = stage == "fitness" && is_no_bursts_error(e)
        message = no_bursts ? "no bursts found in any trial" :
                              "$stage failed: $(first(sprint(showerror, e), 120))"
        return result(PENALTY_FITNESS, nothing, message)
    end
end

"""
    early_stop_from_config(cfg) -> NamedTuple

Early-stopping settings from `[early_stop]` (see config/ga/trials.toml).
"""
function early_stop_from_config(cfg::AbstractDict)
    section = get(cfg, "early_stop", Dict{String,Any}())
    return (enabled       = get(section, "enabled", true),
            first_trials  = get(section, "first_trials", 8),
            rule          = Symbol(get(section, "rule", "margin")),
            margin        = Float64(get(section, "margin", 1.5)),
            noise_cv      = Float64(get(section, "noise_cv", 0.03)),
            measure_noise = get(section, "measure_noise", true),
            n_sigmas      = Float64(get(section, "n_sigmas", 3.0)),
            quantile      = Float64(get(section, "reference_quantile", 0.75)),
            min_reference = get(section, "min_reference", 5))
end

"""
    measured_fitness_cv(population; min_scores = 3) -> (cv, n_phenotypes)

How noisy a fitness score is, measured from the phenotypes in `population`
that have been scored at least `min_scores` times (in practice the elites,
which are re-scored on new noise every generation): the median, over those
phenotypes, of the coefficient of variation (std / mean) of their scores.
Failed and early-stopped scores are left out. `(NaN, 0)` if no phenotype
has enough scores.
"""
function measured_fitness_cv(population::AbstractVector{Phenotype}; min_scores::Integer = 3)
    cvs = Float64[]
    for phenotype in population
        scores = filter(score -> isfinite(score) && score < PENALTY_FITNESS, phenotype.fitness_history)
        length(scores) >= min_scores && push!(cvs, std(scores) / mean(scores))
    end
    isempty(cvs) && return (NaN, 0)
    return (median(cvs), length(cvs))
end

"""
    early_stop_margin(settings, num_trials; measured_cv = NaN) -> Float64

How far above the elites' partial fitness a phenotype may be before it is
stopped (`early_stop_cutoff` multiplies the reference by this).

- `settings.rule == :margin`: the fixed `settings.margin`.
- `settings.rule == :noise`: `1 + n_sigmas × cv × sqrt(num_trials / first_trials)`,
  where `cv` is the fitness noise of a full score (`measured_cv` when
  `settings.measure_noise` and it is known, else `settings.noise_cv`). A
  score on fewer trials is noisier, by about the square root of the trial
  ratio, so a phenotype is stopped only when its partial fitness is
  `n_sigmas` standard deviations of noise worse than the reference.
"""
function early_stop_margin(settings, num_trials::Integer; measured_cv::Real = NaN)
    get(settings, :rule, :margin) === :noise || return settings.margin
    cv = settings.measure_noise && isfinite(measured_cv) ? measured_cv : settings.noise_cv
    return 1 + settings.n_sigmas * cv * sqrt(num_trials / settings.first_trials)
end

"""
    early_stop_cutoff(elite_partials, other_partials, settings; margin = settings.margin) -> Float64

Partial-fitness cutoff for a non-elite phenotype: `margin` (see
`early_stop_margin`) times the `settings.quantile` quantile of the partial
fitnesses (on the same first trials) of this generation's elites, or, while
fewer than `settings.min_reference` elites have been scored (the first
generation, or few elites), of every phenotype scored so far this
generation. `Inf` (no early stop) until there are `settings.min_reference`
of them.
"""
function early_stop_cutoff(elite_partials::AbstractVector, other_partials::AbstractVector, settings;
                           margin::Real = settings.margin)
    reference = length(elite_partials) >= settings.min_reference ? elite_partials :
                vcat(elite_partials, other_partials)
    length(reference) >= settings.min_reference || return Inf
    return margin * quantile(reference, settings.quantile)
end

"""The same solver settings with another number of trials."""
with_num_trials(solver::SolverParameters, num_trials::Integer) =
    SolverParameters(solver.dt, solver.time_span, solver.time_range, num_trials)

"""
    evaluate_generation!(population, gen_dir, solver_parameters, meg_data_dir,
                         sampling_rate; seed, gen, early_stop, first_trials_factor = 1) -> (fitnesses, stopped, partials)

Evaluate every phenotype in turn (simulation, burst statistics,
fitness), append the fitness to its `fitness_history` and the separate
fitness terms to its `objective_history` (all `PENALTY_FITNESS` on a
failure or early stop), save `phenotype<i>.json`, and
print an aligned row for each to `io` (`progress_row`; the log gets the
longer `progress_line`). Failed phenotypes get `PENALTY_FITNESS`.

With `early_stop` (see `early_stop_from_config`) enabled, elites are
evaluated first and in full; every phenotype's partial fitness on the first
`early_stop.first_trials` trials is kept, and a non-elite whose partial
fitness is above `early_stop_cutoff` (with the margin of
`early_stop_margin`, the noise measured once at the start of the
generation) is stopped there (fitness
`PENALTY_FITNESS`, `stopped[i] = true`). `partials[i]` is that partial
fitness (`NaN` when the trials were run in one batch, or the first batch
failed); CMA-ES uses it to rank early-stopped candidates.

The first phenotype gets `first_trials_factor` times the trials (CMA-ES's distribution mean, for a
less noisy fitness); its first ones are the same as the others'.
"""
function evaluate_generation!(
    population::Vector{Phenotype},
    gen_dir::AbstractString,
    solver_parameters::SolverParameters,
    meg_data_dir::AbstractString,
    sampling_rate;
    seed = nothing,
    gen::Integer = 0,
    ngens = nothing,
    early_stop = nothing,
    first_trials_factor::Integer = 1,
    io::IO = stdout,
)
    mkpath(gen_dir)
    n = length(population)
    stats = fitness_options_term_names()
    staged = early_stop !== nothing && early_stop.enabled &&
             0 < early_stop.first_trials < solver_parameters.num_trials
    println(io, progress_header(gen, n, solver_parameters, stats; ngens,
                                first_trials = staged ? early_stop.first_trials : 0)); flush(io)
    fitnesses = fill(PENALTY_FITNESS, n)
    stopped = falses(n)
    partials = fill(NaN, n)
    elite_partials, other_partials = Float64[], Float64[]   # partial fitnesses so far
    margin = Inf    # how far above the elites a phenotype may be (set below when staged)
    if staged
        # the noise is measured only once enough phenotypes have been re-scored
        cv, n_measured = measured_fitness_cv(population)
        measured_cv = n_measured >= early_stop.min_reference ? cv : NaN
        margin = early_stop_margin(early_stop, solver_parameters.num_trials; measured_cv)
        log_info("Generation $gen: " * fmt_early_stop_margin(early_stop, measured_cv, n_measured, margin))
    end
    # elites first, so their partial fitnesses set the cutoff for the rest
    order = vcat(findall(phenotype -> phenotype.elite, population), findall(phenotype -> !phenotype.elite, population))
    start_time = time()
    for (n_done, i) in enumerate(order)
        phenotype = population[i]
        phenotype_dir = joinpath(gen_dir, "Phenotype$(i)")
        phenotype_start = time()
        cutoff = staged && !phenotype.elite ? early_stop_cutoff(elite_partials, other_partials, early_stop; margin) : Inf
        factor = i == 1 ? first_trials_factor : 1
        solver = factor == 1 ? solver_parameters : with_num_trials(solver_parameters, factor * solver_parameters.num_trials)
        outcome = evaluate_phenotype(phenotype, phenotype_dir, solver, meg_data_dir, sampling_rate;
                                     seed, first_trials = staged ? early_stop.first_trials : 0, cutoff)
        fitnesses[i] = outcome.fitness
        stopped[i] = outcome.stopped
        partials[i] = outcome.partial
        isfinite(outcome.partial) && push!(phenotype.elite ? elite_partials : other_partials, outcome.partial)
        record_evaluation!(phenotype, joinpath(phenotype_dir, "phenotype$(i).json"), outcome.fitness,
                           outcome.terms, length(stats))
        best = minimum(fitnesses)
        time_taken, elapsed = time() - phenotype_start, time() - start_time
        print_phenotype_result(io, gen, i, n, phenotype, outcome.fitness, outcome.terms, outcome.err, best,
                               time_taken, elapsed, stats; done = n_done, stopped = outcome.stopped,
                               partial = outcome.partial)
        progress_step!(factor)
    end
    staged && log_info("Generation $gen: $(count(stopped)) of $n phenotypes stopped early")
    return fitnesses, stopped, partials
end

"""
    fmt_early_stop_margin(settings, measured_cv, n_measured, margin) -> String

One line for the log: the cutoff margin of this generation and, for the
noise rule, the noise it came from.
"""
function fmt_early_stop_margin(settings, measured_cv, n_measured, margin)
    get(settings, :rule, :margin) === :noise || return "early-stop margin $(fmt(margin)) (fixed)"
    source = settings.measure_noise && isfinite(measured_cv) ?
             "fitness CV $(fmt(100 * measured_cv))% measured from $n_measured re-scored phenotypes" :
             "fitness CV $(fmt(100 * settings.noise_cv))% from config"
    return "early-stop margin $(fmt(margin)) ($source, $(settings.n_sigmas) sigmas)"
end
