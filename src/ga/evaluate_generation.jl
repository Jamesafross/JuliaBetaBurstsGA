function save_pop_current_jld2(ph_dir::AbstractString, pop_current)
    mkpath(ph_dir)
    path = joinpath(ph_dir, "pop_current.jld2")
    @save path pop_current
    return path
end

"""
    evaluate_phenotype(ph, ph_dir, solver_parameters, meg_data_dir, sampling_rate;
                       seed, first_trials = 0, cutoff = Inf) -> NamedTuple

Simulate one phenotype's trials, run the HMM burst pipeline on them (writing
`pop_current_burst_*.txt` to `ph_dir`) and score them against the MEG
statistics.

With `0 < first_trials < num_trials` the trials are run in two batches.
The first `first_trials` go through simulation, HMM and fitness; their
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
function evaluate_phenotype(ph::Phenotype, ph_dir::AbstractString, sp::SolverParameters,
                            meg_data_dir::AbstractString, sampling_rate; seed = nothing,
                            first_trials::Integer = 0, cutoff::Real = Inf)
    mkpath(ph_dir)
    n = sp.num_trials
    batches = 0 < first_trials < n ? [1:first_trials, first_trials+1:n] : [1:n]
    hmm_seed = get(hmm_options, :seed, 1)
    stage = "simulation"
    partial = NaN
    result(fitness, terms, err; stopped = false) = (; fitness, terms, err, partial, stopped)
    try
        sims = Matrix{Float64}[]
        stats = nothing
        for (b, trials) in enumerate(batches)
            stage = "simulation"
            X = monte_carlo_loop(ph, sp.dt, sp.time_range, sp.time_span, length(trials);
                                 seed, first_trial = first(trials))
            if !all(isfinite, X)
                nbad = count(r -> !all(isfinite, r), eachrow(X))
                return result(PENALTY_FITNESS, nothing,
                              "simulation blew up ($nbad/$(length(trials)) trials" *
                              (length(batches) > 1 ? " of batch $b)" : ")"))
            end
            push!(sims, X)
            stage = "HMM"
            # HMMMAR seeds row r with seed + r: offset it so trial j keeps its seed
            st = hmm_burst_stats(X, sampling_rate; hmm_options..., seed = hmm_seed + first(trials) - 1)
            stats = stats === nothing ? st : map(vcat, stats, st)
            write_burst_stats(ph_dir, stats)
            if b == 1 && length(batches) > 1
                stage = "fitness"
                partial = try
                    sum(fitness_terms(meg_data_dir, ph_dir; fitness_options...))
                catch e
                    e isa ArgumentError && occursin("no finite values", e.msg) || rethrow()
                    Inf     # no bursts in any trial of the first batch
                end
                if !(partial <= cutoff)
                    return result(PENALTY_FITNESS, nothing,
                                  "stopped after $(length(trials)) trials: $(fmt(partial)) > cutoff $(fmt(cutoff))";
                                  stopped = true)
                end
            end
        end
        ncol = count(stats.collapsed)
        ncol > 0 && log_info("$(ph_dir): $ncol of $n trials collapsed to one HMM state")
        SAVE_TIMESERIES && save_pop_current_jld2(ph_dir, reduce(vcat, sims))
        stage = "fitness"
        terms = fitness_terms(meg_data_dir, ph_dir; fitness_options...)
        return result(sum(terms), terms, nothing)
    catch e
        log_info("$(ph_dir): $stage FAILED: $(sprint(showerror, e))")
        log_info("stacktrace: $(sprint(Base.show_backtrace, catch_backtrace()))")
        msg = stage == "fitness" && e isa ArgumentError && occursin("no finite values", e.msg) ?
              "no bursts found in any trial" : "$stage failed: $(first(sprint(showerror, e), 120))"
        return result(PENALTY_FITNESS, nothing, msg)
    end
end

"""
    early_stop_from_config(cfg) -> NamedTuple

Early-stopping settings from `[early_stop]` (see config.toml).
"""
function early_stop_from_config(cfg::AbstractDict)
    e = get(cfg, "early_stop", Dict{String,Any}())
    return (enabled       = get(e, "enabled", true),
            first_trials  = get(e, "first_trials", 8),
            margin        = Float64(get(e, "margin", 1.5)),
            quantile      = Float64(get(e, "reference_quantile", 0.75)),
            min_reference = get(e, "min_reference", 5))
end

"""
    early_stop_cutoff(elite_partials, other_partials, settings) -> Float64

Partial-fitness cutoff for a non-elite phenotype: `settings.margin` times the
`settings.quantile` quantile of the partial fitnesses (on the same first trials)
of this generation's elites, or, while fewer than `settings.min_reference` elites
have been scored (the first generation, or few elites), of every phenotype
scored so far this generation. `Inf` (no early stop) until there are
`settings.min_reference` of them.
"""
function early_stop_cutoff(elite_partials::AbstractVector, other_partials::AbstractVector, settings)
    reference = length(elite_partials) >= settings.min_reference ? elite_partials :
                vcat(elite_partials, other_partials)
    length(reference) >= settings.min_reference || return Inf
    return settings.margin * quantile(reference, settings.quantile)
end

"""
    evaluate_generation!(population, gen_dir, solver_parameters, meg_data_dir,
                         sampling_rate; seed, gen, early_stop) -> (fitnesses, stopped)

Evaluate every phenotype in turn (simulation, HMM burst statistics,
fitness), append the fitness to its history, save `phenotype<i>.json`, and
print an aligned row for each to `io` (`progress_row`; the log gets the
longer `progress_line`). Failed phenotypes get `PENALTY_FITNESS`.

With `early_stop` (see `early_stop_from_config`) enabled, elites are
evaluated first and in full; every phenotype's partial fitness on the first
`early_stop.first_trials` trials is kept, and a non-elite whose partial
fitness is above `early_stop_cutoff` is stopped there (fitness
`PENALTY_FITNESS`, `stopped[i] = true`).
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
    io::IO = stdout,
)
    mkpath(gen_dir)
    n = length(population)
    stats = fitness_options_stats()
    staged = early_stop !== nothing && early_stop.enabled &&
             0 < early_stop.first_trials < solver_parameters.num_trials
    println(io, progress_header(gen, n, solver_parameters, stats; ngens,
                                first_trials = staged ? early_stop.first_trials : 0)); flush(io)
    fitnesses = fill(PENALTY_FITNESS, n)
    stopped = falses(n)
    elite_partials, other_partials = Float64[], Float64[]   # partial fitnesses so far
    # elites first, so their partial fitnesses set the cutoff for the rest
    order = vcat(findall(ph -> ph.elite, population), findall(ph -> !ph.elite, population))
    t0 = time()
    for (k, i) in enumerate(order)
        ph = population[i]
        ph_dir = joinpath(gen_dir, "Phenotype$(i)")
        t1 = time()
        cutoff = staged && !ph.elite ? early_stop_cutoff(elite_partials, other_partials, early_stop) : Inf
        r = evaluate_phenotype(ph, ph_dir, solver_parameters, meg_data_dir, sampling_rate;
                               seed, first_trials = staged ? early_stop.first_trials : 0, cutoff)
        fitnesses[i] = r.fitness
        stopped[i] = r.stopped
        isfinite(r.partial) && push!(ph.elite ? elite_partials : other_partials, r.partial)
        push!(ph.fitness_history, r.fitness)
        try
            save_phenotype_json(ph, joinpath(ph_dir, "phenotype$(i).json"))
        catch e
            log_info("Phenotype$(i): JSON save FAILED: $(e)")
        end
        best = minimum(fitnesses)
        dt, el = time() - t1, time() - t0
        println(io, progress_row(i, n, ph, r.fitness, r.terms, r.err, best, dt, el, stats;
                                 done = k, stopped = r.stopped)); flush(io)
        log_info(progress_line(gen, i, n, ph, r.fitness, r.terms, r.err, best, dt, el;
                               done = k, stopped = r.stopped, partial = r.partial))
    end
    staged && log_info("Generation $gen: $(count(stopped)) of $n phenotypes stopped early")
    return fitnesses, stopped
end
