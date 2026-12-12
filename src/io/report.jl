# Generation tracking: a progress line per phenotype while a generation runs,
# and a report comparing the best phenotypes with the MEG data when it ends.

fmt(x::Real; d = 3) = x >= PENALTY_FITNESS ? "penalty" : isfinite(x) ? string(round(x; sigdigits = d)) : "NaN"
fmt(::Nothing; d = 3) = "-"

function fmt_duration(s::Real)
    s < 90 && return "$(round(Int, s)) s"
    s < 5400 && return "$(round(s / 60; digits = 1)) min"
    return "$(round(s / 3600; digits = 1)) h"
end

"""
    progress_line(gen, i, n, ph, fitness, terms, err, best, dt, elapsed;
                  done = i, stopped = false, partial = NaN) -> String

One line per evaluated phenotype, e.g.

    [Gen 3] 37/140 Phenotype37  fitness 2.31 = dur 0.92 + pow 0.81 + rate 0.58  (elite, mean 2.10 over 4)  best 1.84  21 s  ETA 36 min

`done` is how many phenotypes have been evaluated (for the ETA); `stopped`
marks an early stop, and `partial` is the fitness on the first batch of
trials (shown when known).
"""
function progress_line(gen, i, n, ph, fitness, terms, err, best, dt, elapsed;
                       done = i, stopped = false, partial = NaN)
    s = "[Gen $gen] $i/$n Phenotype$i  "
    if err === nothing
        s *= "fitness $(fmt(fitness))"
        terms === nothing || (s *= " = " * join(("$(short_stat(k)) $(fmt(v))" for (k, v) in pairs(terms)), " + "))
        isfinite(partial) && (s *= "  (partial $(fmt(partial)))")
    else
        s *= stopped ? "EARLY STOP ($err)" : "FAILED ($err)"
    end
    if length(ph.fitness_history) > 1
        s *= "  ($(ph.elite ? "elite, " : "")mean $(fmt(mean_fitness(ph))) over $(length(ph.fitness_history)))"
    end
    eta = elapsed / done * (n - done)
    s *= "  best $(fmt(best))  $(fmt_duration(dt))  ETA $(fmt_duration(eta))"
    return s
end

const ROW_STATS_W = 7

"""Column header printed at the start of each generation."""
function progress_header(gen, n, sp::SolverParameters, stats; ngens = nothing, first_trials = 0)
    g = ngens === nothing ? "$gen" : "$gen/$ngens"
    dur = round(length(sp.time_range) * (sp.time_range[2] - sp.time_range[1]) / 1000; digits = 1)
    head = "Generation $g  ·  $n phenotypes × $(sp.num_trials) trials × $(fmt(dur)) s"
    first_trials > 0 && (head *= "  ·  early stop after $first_trials trials")
    cols = lpad("#", 5) * lpad("fitness", 10) * join(lpad.(short_stat.(stats), ROW_STATS_W)) *
           "   " * rpad("mean (n)", 12) * lpad("best", 8) * lpad("time", 8) * lpad("ETA", 9)
    return "\n" * head * "\n" * cols
end

"""
One aligned row per evaluated phenotype for the terminal: fitness and its
terms, the mean over all evaluations for survivors (`*` marks elites), the
best fitness so far this generation, time taken and ETA. Failed phenotypes
show `failed`, early-stopped ones `stopped`, with the reason. `done` is how
many phenotypes have been evaluated (for the ETA).
"""
function progress_row(i, n, ph, fitness, terms, err, best, dt, elapsed, stats;
                      done = i, stopped = false)
    eta = fmt_duration(elapsed / done * (n - done))
    if err !== nothing
        w = length(stats) * ROW_STATS_W + 3 + 12
        msg = length(err) > w - 2 ? first(err, w - 3) * "…" : err
        return lpad(i, 5) * lpad(stopped ? "stopped" : "failed", 10) * "   " * rpad(msg, w - 3) *
               lpad(fmt(best), 8) * lpad(fmt_duration(dt), 8) * lpad(eta, 9)
    end
    t = terms === nothing ? fill("-", length(stats)) : [fmt(get(terms, k, NaN)) for k in stats]
    m = length(ph.fitness_history) > 1 ?
        "$(fmt(mean_fitness(ph))) ($(length(ph.fitness_history)))$(ph.elite ? "*" : "")" : ""
    return lpad(i, 5) * lpad(fmt(fitness), 10) * join(lpad.(t, ROW_STATS_W)) * "   " *
           rpad(m, 12) * lpad(fmt(best), 8) * lpad(fmt_duration(dt), 8) * lpad(eta, 9)
end

"""Short description of a run, printed once at the start."""
function run_header(s, generations)
    sp = s.solver_parameters
    dur = round(length(sp.time_range) * (sp.time_range[2] - sp.time_range[1]) / 1000; digits = 1)
    return """
    JuliaBetaBurstsGA  ·  generations $(first(generations))-$(last(generations))  ·  population $(s.pop_size)  ·  $(Threads.nthreads()) threads
    trials $(sp.num_trials) × $(fmt(dur)) s at $(s.sampling_rate) Hz  ·  seed $(s.seed)  ·  fitness $(fmt_fitness_options())
    $(fmt_early_stop(get(s, :early_stop, nothing), sp.num_trials))  ·  log10-coded: $(fmt_log_scaled())
    output $(s.ga_data_dir)  ·  details in ga_log.txt"""
end

function fmt_early_stop(es, num_trials)
    (es === nothing || !es.enabled || !(0 < es.first_trials < num_trials)) && return "early stop off"
    return "early stop after $(es.first_trials) trials if partial fitness > $(es.margin) × " *
           "q$(round(Int, 100 * es.quantile)) of the elites'"
end

fmt_log_scaled() = isempty(LOG_SCALED) ? "none" :
    join(filter(in(LOG_SCALED), collect(GA_PARAM_ORDER)), ", ")

fmt_fitness_options() = "$(join(fitness_options_stats(), ", ")) scaled by $(get(fitness_options, :scale, :meg_std))"

short_stat(k::Symbol) = get((duration = "dur", power = "pow", num_bursts = "rate", interval = "int"), k, string(k))

"""
    burst_summary(dir, prefix) -> NamedTuple

Median of each burst statistic in `dir/<prefix>_<suffix>.txt` over its finite
values (trials for the model, regions for the MEG data), plus the fraction
that were finite.
"""
function burst_summary(dir::AbstractString, prefix::AbstractString)
    vals = map(values(BURST_STAT_SUFFIXES)) do suffix
        path = joinpath(dir, "$(prefix)_$(suffix).txt")
        isfile(path) || return (NaN, NaN)
        v = vec(Float64.(readdlm(path)))
        f = filter(isfinite, v)
        (isempty(f) ? NaN : median(f), length(f) / max(length(v), 1))
    end
    med = NamedTuple{keys(BURST_STAT_SUFFIXES)}(first.(vals))
    fr = filter(!isnan, collect(last.(vals)))
    return (; med..., finite = isempty(fr) ? NaN : minimum(fr))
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
    ok = fitnesses .< PENALTY_FITNESS
    nstop = count(stopped)
    println(io, "="^78)
    println(io, "Generation $gen finished", isfinite(elapsed) ? " in $(fmt_duration(elapsed))" : "",
            ": $n phenotypes, $(count(!, ok) - nstop) failed, $nstop stopped early")
    if any(ok)
        f = fitnesses[ok]
        println(io, "Fitness this generation: best $(fmt(minimum(f))), median $(fmt(median(f))), ",
                "worst $(fmt(maximum(f)))")
    end
    order = sortperm(mean_fitness.(population))
    top = order[1:min(n_top, n)]

    println(io, "\nTop $(length(top)) by mean fitness over all evaluations (lower is better):")
    stats = fitness_options_stats()
    hdr = rpad("rank", 5) * rpad("pheno", 7) * rpad("elite", 6) * rpad("evals", 6) *
          rpad("this gen", 10) * rpad("mean", 9) * join(rpad.(short_stat.(stats), 8))
    println(io, hdr)
    for (r, i) in enumerate(top)
        ph = population[i]
        ph_dir = joinpath(gen_dir, "Phenotype$i")
        terms = try
            fitness_terms(meg_data_dir, ph_dir; fitness_options...)
        catch
            nothing
        end
        tcols = terms === nothing ? fill("-", length(stats)) : [fmt(terms[k]) for k in stats]
        println(io, rpad(r, 5), rpad(i, 7), rpad(ph.elite ? "yes" : "", 6),
                rpad(length(ph.fitness_history), 6), rpad(fmt(fitnesses[i]), 10),
                rpad(fmt(mean_fitness(ph)), 9), join(rpad.(tcols, 8)))
    end

    println(io, "\nBurst statistics, median over trials (MEG: over regions):")
    println(io, rpad("", 8), rpad("dur (ms)", 10), rpad("power", 9), rpad("rate (/s)", 11),
            rpad("int (ms)", 10), "finite")
    row(label, s) = println(io, rpad(label, 8), rpad(fmt(s.duration), 10), rpad(fmt(s.power), 9),
                            rpad(fmt(s.num_bursts), 11), rpad(fmt(s.interval), 10),
                            isnan(s.finite) ? "-" : "$(round(Int, 100 * s.finite))%")
    row("MEG", burst_summary(meg_data_dir, "real_data"))
    for i in top
        row("#$i", burst_summary(joinpath(gen_dir, "Phenotype$i"), "pop_current"))
    end

    println(io, "\nParameters of the best phenotype (#$(top[1])):")
    p = population[top[1]].params
    for chunk in Iterators.partition(GA_PARAM_ORDER, 7)
        println(io, "  ", join((rpad("$k=$(round(getfield(p, k); sigdigits = 4))", 14) for k in chunk)))
    end
    println(io, "="^78)
    return String(take!(io))
end

fitness_options_stats() = Tuple(get(fitness_options, :stats, (:duration, :power, :num_bursts)))

"""
    append_progress_csv(path, row::NamedTuple)

Append one row per generation to a CSV (header written on first use).
"""
function append_progress_csv(path::AbstractString, row::NamedTuple)
    header = join(keys(row), ",")
    newfile = !isfile(path)
    if !newfile
        # a run restarted with more columns than before: update the header
        # (older rows just miss the new columns)
        lines = readlines(path)
        if !isempty(lines) && lines[1] != header
            lines[1] = header
            write(path, join(lines, "\n") * "\n")
        end
    end
    open(path, "a") do io
        newfile && println(io, header)
        println(io, join((x isa Real ? string(x) : "\"$x\"" for x in values(row)), ","))
    end
    return path
end
