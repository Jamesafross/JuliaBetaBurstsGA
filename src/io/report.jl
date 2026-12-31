# Generation tracking: a progress line per phenotype while a generation runs,
# and a report comparing the best phenotypes with the MEG data when it ends.

"""A number for display, to `d` significant digits ("penalty", "NaN" or "-" where they apply)."""
fmt(x::Real; d = 3) = x >= PENALTY_FITNESS ? "penalty" : isfinite(x) ? string(round(x; sigdigits = d)) : "NaN"
fmt(::Nothing; d = 3) = "-"

"""A time in seconds as e.g. "45 s", "12.5 min" or "3.2 h"."""
function fmt_duration(seconds::Real)
    seconds < 90 && return "$(round(Int, seconds)) s"
    seconds < 5400 && return "$(round(seconds / 60; digits = 1)) min"
    return "$(round(seconds / 3600; digits = 1)) h"
end

"""Simulated length of one trial, in seconds."""
trial_seconds(solver::SolverParameters) =
    round(length(solver.time_range) * (solver.time_range[2] - solver.time_range[1]) / 1000; digits = 1)

"""
    progress_line(gen, i, n, phenotype, fitness, terms, err, best, seconds, elapsed;
                  done = i, stopped = false, partial = NaN) -> String

One line per evaluated phenotype, e.g.

    [Gen 3] 37/140 Phenotype37  fitness 2.31 = dur 0.92 + pow 0.81 + rate 0.58  (elite, mean 2.10 over 4)  best 1.84  21 s  ETA 36 min

`done` is how many phenotypes have been evaluated (for the ETA); `stopped`
marks an early stop, and `partial` is the fitness on the first batch of
trials (shown when known).
"""
function progress_line(gen, i, n, phenotype, fitness, terms, err, best, seconds, elapsed;
                       done = i, stopped = false, partial = NaN)
    line = "[Gen $gen] $i/$n Phenotype$i  "
    if err === nothing
        line *= "fitness $(fmt(fitness))"
        if terms !== nothing
            line *= " = " * join(("$(short_stat(name)) $(fmt(value))" for (name, value) in pairs(terms)), " + ")
        end
        isfinite(partial) && (line *= "  (partial $(fmt(partial)))")
    else
        line *= stopped ? "EARLY STOP ($err)" : "FAILED ($err)"
    end
    n_evals = length(phenotype.fitness_history)
    if n_evals > 1
        line *= "  ($(phenotype.elite ? "elite, " : "")mean $(fmt(mean_fitness(phenotype))) over $n_evals)"
    end
    eta = elapsed / done * (n - done)
    line *= "  best $(fmt(best))  $(fmt_duration(seconds))  ETA $(fmt_duration(eta))"
    return line
end

"""Width of each fitness-term column in the progress rows."""
const ROW_STATS_W = 7

"""Column header printed at the start of each generation."""
function progress_header(gen, n, solver::SolverParameters, stats; ngens = nothing, first_trials = 0)
    gen_label = ngens === nothing ? "$gen" : "$gen/$ngens"
    title = "Generation $gen_label  ·  $n phenotypes × $(solver.num_trials) trials × $(fmt(trial_seconds(solver))) s"
    first_trials > 0 && (title *= "  ·  early stop after $first_trials trials")
    columns = lpad("#", 5) * lpad("fitness", 10) * join(lpad.(short_stat.(stats), ROW_STATS_W)) *
              "   " * rpad("mean (n)", 12) * lpad("best", 8) * lpad("time", 8) * lpad("ETA", 9)
    return "\n" * title * "\n" * columns
end

"""
One aligned row per evaluated phenotype for the terminal: fitness and its
terms, the mean over all evaluations for survivors (`*` marks elites), the
best fitness so far this generation, time taken and ETA. Failed phenotypes
show `failed`, early-stopped ones `stopped`, with the reason. `done` is how
many phenotypes have been evaluated (for the ETA).
"""
function progress_row(i, n, phenotype, fitness, terms, err, best, seconds, elapsed, stats;
                      done = i, stopped = false)
    eta = fmt_duration(elapsed / done * (n - done))
    if err !== nothing
        width = length(stats) * ROW_STATS_W + 3 + 12   # the term and mean columns
        message = length(err) > width - 2 ? first(err, width - 3) * "…" : err
        return lpad(i, 5) * lpad(stopped ? "stopped" : "failed", 10) * "   " * rpad(message, width - 3) *
               lpad(fmt(best), 8) * lpad(fmt_duration(seconds), 8) * lpad(eta, 9)
    end
    term_columns = terms === nothing ? fill("-", length(stats)) :
                   [fmt(get(terms, name, NaN)) for name in stats]
    n_evals = length(phenotype.fitness_history)
    mean_column = n_evals > 1 ? "$(fmt(mean_fitness(phenotype))) ($n_evals)$(phenotype.elite ? "*" : "")" : ""
    return lpad(i, 5) * lpad(fmt(fitness), 10) * join(lpad.(term_columns, ROW_STATS_W)) * "   " *
           rpad(mean_column, 12) * lpad(fmt(best), 8) * lpad(fmt_duration(seconds), 8) * lpad(eta, 9)
end

"""
    print_phenotype_result(io, gen, i, n, phenotype, fitness, terms, err, best, seconds, elapsed, stats;
                           done, stopped, partial = NaN)

Report a phenotype once it is evaluated: its aligned row on `io`
(`progress_row`) and its longer line in the log (`progress_line`).
"""
function print_phenotype_result(io::IO, gen, i, n, phenotype, fitness, terms, err, best, seconds, elapsed, stats;
                                done, stopped, partial = NaN)
    println(io, progress_row(i, n, phenotype, fitness, terms, err, best, seconds, elapsed, stats; done, stopped))
    flush(io)
    log_info(progress_line(gen, i, n, phenotype, fitness, terms, err, best, seconds, elapsed;
                           done, stopped, partial))
    return nothing
end

"""Short description of a run, printed once at the start."""
function run_header(settings, generations)
    sp = settings.solver_parameters
    return """
    JuliaBetaBurstsGA  ·  generations $(first(generations))-$(last(generations))  ·  population $(settings.pop_size)  ·  $(Threads.nthreads()) threads
    trials $(sp.num_trials) × $(fmt(trial_seconds(sp))) s at $(settings.sampling_rate) Hz  ·  seed $(settings.seed)  ·  fitness $(fmt_fitness_options())
    $(fmt_early_stop(get(settings, :early_stop, nothing), sp.num_trials))  ·  log10-coded: $(fmt_log_scaled())  ·  populations: $(fmt_populations())  ·  gap junctions: $(fmt_gap_junctions())
    output $(settings.ga_data_dir)  ·  details in $(something(LOGFILE[], "ga_log.txt"))"""
end

"""One-line description of the early-stopping settings `early_stop`."""
function fmt_early_stop(early_stop, num_trials)
    (early_stop === nothing || !early_stop.enabled || !(0 < early_stop.first_trials < num_trials)) && return "early stop off"
    limit = get(early_stop, :rule, :margin) === :noise ?
            "(1 + $(early_stop.n_sigmas) × fitness noise × √($num_trials/$(early_stop.first_trials)))" : "$(early_stop.margin)"
    return "early stop after $(early_stop.first_trials) trials if partial fitness > $limit × " *
           "q$(round(Int, 100 * early_stop.quantile)) of the elites'"
end

"""The log10-coded parameters, in chromosome order."""
fmt_log_scaled() = isempty(LOG_SCALED) ? "none" :
    join(filter(is_log_scaled, collect(param_order())), ", ")

"""The populations of a node, for the run header."""
fmt_populations() = POPULATIONS[] == 3 ? "E, I and S (slow inhibition)" * (haskey(FIXED_PARAMS, :κSSI) ? ", S as before 29 Dec 2026" : "") : "E and I"

"""The gap junctions that are fitted, for the run header."""
fmt_gap_junctions() = join([label for (name, label) in (:κVEE => "E-E", :κVEI => "E-I", :κVII => "I-I", :κVSS => "S-S")
                            if name in fitted_params()], ", ")

"""The fitness statistics and how they are scaled, for the run header."""
function fmt_fitness_options()
    recording = get(fitness_options, :recording, 0)
    recordings = get(fitness_options, :recordings, 1)
    against = recordings > 1 ? "each of $recordings MEG recordings with a gate of its own" :
              recording == 0 ? "all MEG recordings" : "MEG recording $recording only"
    get(fitness_options, :regions, :all) === :long && (against *= " (regions with bursts over $(fmt(fitness_options.long_burst_ms)) ms)")
    width_weight = get(fitness_options, :width_weight, 0.0)
    width_weights = get(fitness_options, :width_weights, ())
    factors = all(==(1), width_weights) ? "" : " (per stat: $(join(fmt.(width_weights), ", ")))"
    width = width_weight > 0 ? " + width terms (IQR) × $width_weight$factors" : ""
    e_beta_weight = get(fitness_options, :e_beta_weight, 0.0)
    e_beta = e_beta_weight > 0 ? " + E-beta term × $e_beta_weight" *
             (get(fitness_options, :beta_share_target, 0.0) > 0 ? " (with a beta share of $(fitness_options.beta_share_target))" : "") : ""
    near_hopf_weight = get(fitness_options, :near_hopf_weight, 0.0)
    near_hopf = near_hopf_weight > 0 ? " + near-Hopf term × $near_hopf_weight" : ""
    rates_weight = get(fitness_options, :rates_weight, 0.0)
    rates = rates_weight > 0 ? " + firing-rate term × $rates_weight" : ""
    typical = get(fitness_options, :match, :distribution) === :typical ? " (medians only)" : ""
    return "$(join(fitness_options_stats(), ", "))$typical scaled by $(get(fitness_options, :scale, :meg_std))$width$e_beta$near_hopf$rates, against $against"
end

"""
Short column label for a fitness term, e.g. `:duration` -> "dur", its
width term `:duration_width` -> "dur_w" and the excess `:duration_excess` -> "durx" ("ratx"
for the rate, so that "ratx_w" still fits its column).
"""
function short_stat(name::Symbol)
    labels = (duration = "dur", power = "pow", num_bursts = "rate", interval = "int", e_beta = "Ebeta", near_hopf = "Hopf",
              rates = "fire", beta_spread = "spread", similarity_300 = "sim.3", similarity_500 = "sim.5",
              similarity_1000 = "sim1", similarity_2000 = "sim2")
    text = string(name)
    endswith(text, "_width") && return short_stat(Symbol(chopsuffix(text, "_width"))) * "_w"
    endswith(text, "_excess") && return first(short_stat(Symbol(chopsuffix(text, "_excess"))), 3) * "x"
    return get(labels, name, text)
end

"""
    burst_summary(dir, prefix; recording = 0, stats = keys(BURST_STAT_SUFFIXES)) -> NamedTuple

Median of each burst statistic in `stats`, from `dir/<prefix>_<suffix>.txt` over its finite
values (trials for the model, regions for the MEG data), plus the fraction
that were finite. `recording = k` uses only row k (MEG recording k).
"""
function burst_summary(dir::AbstractString, prefix::AbstractString; recording::Integer = 0,
                       stats = keys(BURST_STAT_SUFFIXES))
    # (median, fraction finite) for each statistic
    summaries = map(stats) do name
        path = joinpath(dir, "$(prefix)_$(stat_suffix(name)).txt")
        isfile(path) || return (NaN, NaN)
        table = Float64.(readdlm(path))
        # MEG files have one row per recording: keep only the fitted one
        all_values = recording == 0 ? vec(table) : table[recording, :]
        finite_values = filter(isfinite, all_values)
        median_value = isempty(finite_values) ? NaN : median(finite_values)
        (median_value, length(finite_values) / max(length(all_values), 1))
    end
    medians = NamedTuple{stats}(first.(summaries))
    finite_fractions = filter(!isnan, collect(last.(summaries)))
    return (; medians..., finite = isempty(finite_fractions) ? NaN : minimum(finite_fractions))
end

"""
    generation_report(gen, gen_dir, population, fitnesses, meg_data_dir;
                      n_top, elapsed, stopped) -> String

Summary of a finished generation: how many phenotypes failed or were
stopped early (`stopped`), the fitness distribution, the `n_top`
phenotypes with the best mean fitness (with their fitness terms), and their
median burst statistics next to the MEG medians.
"""
function generation_report(gen::Integer, gen_dir::AbstractString, population::Vector{Phenotype},
                           fitnesses::Vector{Float64}, meg_data_dir::AbstractString;
                           n_top::Integer = 5, elapsed::Real = NaN,
                           stopped::AbstractVector{Bool} = falses(length(population)))
    io = IOBuffer()
    n = length(population)
    evaluated = fitnesses .< PENALTY_FITNESS
    n_stopped = count(stopped)
    println(io, "="^78)
    println(io, "Generation $gen finished", isfinite(elapsed) ? " in $(fmt_duration(elapsed))" : "",
            ": $n phenotypes, $(count(!, evaluated) - n_stopped) failed, $n_stopped stopped early")
    if any(evaluated)
        scores = fitnesses[evaluated]
        println(io, "Fitness this generation: best $(fmt(minimum(scores))), median $(fmt(median(scores))), ",
                "worst $(fmt(maximum(scores)))")
    end
    order = sortperm(mean_fitness.(population))
    top = order[1:min(n_top, n)]

    println(io, "\nTop $(length(top)) by mean fitness over all evaluations (lower is better):")
    stats = fitness_options_term_names()
    header = rpad("rank", 5) * rpad("pheno", 7) * rpad("elite", 6) * rpad("evals", 6) *
             rpad("this gen", 10) * rpad("mean", 9) * join(rpad.(short_stat.(stats), 8))
    println(io, header)
    for (rank, i) in enumerate(top)
        ph = population[i]
        terms = try
            fitness_terms(meg_data_dir, joinpath(gen_dir, "Phenotype$i"); fitness_options...)
        catch
            nothing
        end
        term_columns = terms === nothing ? fill("-", length(stats)) : [fmt(terms[name]) for name in stats]
        println(io, rpad(rank, 5), rpad(i, 7), rpad(ph.elite ? "yes" : "", 6),
                rpad(length(ph.fitness_history), 6), rpad(fmt(fitnesses[i]), 10),
                rpad(fmt(mean_fitness(ph)), 9), join(rpad.(term_columns, 8)))
    end

    println(io, "\nBurst statistics, median over trials (MEG: over regions):")
    println(io, rpad("", 8), rpad("dur (ms)", 10), rpad("power", 9), rpad("rate (/s)", 11),
            rpad("int (ms)", 10), "finite")
    row(label, summary) = println(io, rpad(label, 8), rpad(fmt(summary.duration), 10),
                                  rpad(fmt(summary.power), 9), rpad(fmt(summary.num_bursts), 11),
                                  rpad(fmt(summary.interval), 10),
                                  isnan(summary.finite) ? "-" : "$(round(Int, 100 * summary.finite))%")
    recording = get(fitness_options, :recording, 0)
    row(recording == 0 ? "MEG" : "MEG r$recording", burst_summary(meg_data_dir, "real_data"; recording))
    for i in top
        row("#$i", burst_summary(joinpath(gen_dir, "Phenotype$i"), "pop_current"))
    end

    if any(name -> haskey(EXCESS_STAT_SUFFIXES, name), fitness_options_stats())
        names = keys(EXCESS_STAT_SUFFIXES)
        println(io, "\nExcess over noise with the same spectrum, median over trials (MEG: over regions):")
        excess_row(label, summary) = println(io, rpad(label, 8), join(rpad.(fmt.(getindex.(Ref(summary), names)), 10)))
        println(io, rpad("", 8), join(rpad.(short_stat.(names), 10)))
        excess_row(recording == 0 ? "MEG" : "MEG r$recording",
                   burst_summary(meg_data_dir, "real_data"; recording, stats = names))
        for i in top
            excess_row("#$i", burst_summary(joinpath(gen_dir, "Phenotype$i"), "pop_current"; stats = names))
        end
    end

    best_params = population[top[1]].params
    print(io, shape_report(joinpath(gen_dir, "Phenotype$(top[1])"), meg_data_dir, best_params))
    println(io, "\nParameters of the best phenotype (#$(top[1])):")
    for names in Iterators.partition(param_order(), 7)
        println(io, "  ", join((rpad("$name=$(round(param_value(best_params, name); sigdigits = 4))", 14)
                                for name in names)))
    end
    for rates in resting_rates(best_params)
        println(io, "Its firing rates without noise (Hz): ",
                join(("$name $(fmt(rate))" for (name, rate) in zip(("E", "I", "S"), rates)), ", "))
    end
    to_inhibitory = get(fitness_options, :loop_gain_to_inhibitory, 0.0)
    asked = get(fitness_options, :min_loop_gain, 0.0)
    println(io, "How strongly E answers input from other regions (best slow loop gain, 0 = not at all, near 1 = the coupling matters): ",
            fmt(best_loop_gain(best_params; to_inhibitory)), asked > 0 ? " (asked for $(fmt(asked)))" : "")
    println(io, "="^78)
    return String(take!(io))
end

"""
    shape_report(phenotype_dir, meg_data_dir, params; options = fitness_options) -> String

A phenotype next to the MEG on everything the fitness compares, as model / MEG medians, one row per recording it
is fitted to. Empty unless the fitness uses shape statistics (`SHAPE_STAT_SUFFIXES`) or a gate or thalamic input per recording.
"""
function shape_report(phenotype_dir::AbstractString, meg_data_dir::AbstractString, params; options = fitness_options)
    stats = get(options, :stats, ())
    recordings = get(options, :recordings, 1)
    recordings > 1 || any(name -> haskey(SHAPE_STAT_SUFFIXES, name), stats) || return ""
    io = IOBuffer()
    println(io, "\nThe best phenotype against the MEG, medians (model / MEG):")
    println(io, rpad("", 8), join(rpad.(short_stat.(stats), 19)), params.cT == 0 ? "gate" : params.dG == 0 ? "thalamic input" : "gate, thalamic input")
    try
        meg = meg_reference(meg_data_dir; options...)
        for r in 1:recordings
            cells = map(enumerate(stats)) do (k, name)
                model = read_model_stat(joinpath(phenotype_dir, "pop_current_$(stat_suffix(name)).txt"), r, recordings)
                "$(fmt(median(model); d = 2)) / $(fmt(median(meg.values[k, r]); d = 2))"
            end
            println(io, rpad(recordings > 1 ? "rec $r" : "", 8), join(rpad.(cells, 19)),
                    fmt_slow_input(params_of_trial(params, r)))
        end
    catch e
        e isa ArgumentError || rethrow()
        println(io, "  not available: $(e.msg)")
    end
    return String(take!(io))
end

"""The burst statistics the fitness uses (from the global `fitness_options`)."""
fitness_options_stats() = Tuple(get(fitness_options, :stats, (:duration, :power, :num_bursts)))

"""
The names of the separate fitness terms (from the global `fitness_options`):
the statistics, then their width terms if `[fitness] width_weight > 0`, then
the E-beta term if `[fitness] e_beta_weight > 0`, the near-Hopf term if
`near_hopf_weight > 0` and the firing-rate term if `rates_weight > 0`.
"""
fitness_options_term_names() =
    fitness_term_names(fitness_options_stats(), get(fitness_options, :width_weight, 0.0),
                       get(fitness_options, :e_beta_weight, 0.0), get(fitness_options, :near_hopf_weight, 0.0),
                       get(fitness_options, :rates_weight, 0.0))

"""
    append_progress_csv(path, row::NamedTuple)

Append one row per generation to a CSV (header written on first use).
"""
function append_progress_csv(path::AbstractString, row::NamedTuple)
    header = join(keys(row), ",")
    new_file = !isfile(path)
    if !new_file
        # a run restarted with more columns than before: update the header
        # (older rows just miss the new columns)
        lines = readlines(path)
        if !isempty(lines) && lines[1] != header
            lines[1] = header
            write(path, join(lines, "\n") * "\n")
        end
    end
    open(path, "a") do io
        new_file && println(io, header)
        println(io, join((x isa Real ? string(x) : "\"$x\"" for x in values(row)), ","))
    end
    return path
end
