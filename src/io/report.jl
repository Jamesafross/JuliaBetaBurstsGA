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
    progress_line(gen, i, n, ph, fitness, terms, err, best, dt, elapsed) -> String

One line per evaluated phenotype, e.g.

    [Gen 3] 37/140 Phenotype37  fitness 2.31 = dur 0.92 + pow 0.81 + rate 0.58  (elite, mean 2.10 over 4)  best 1.84  21 s  ETA 36 min
"""
function progress_line(gen, i, n, ph, fitness, terms, err, best, dt, elapsed)
    s = "[Gen $gen] $i/$n Phenotype$i  "
    if err === nothing
        s *= "fitness $(fmt(fitness))"
        terms === nothing || (s *= " = " * join(("$(short_stat(k)) $(fmt(v))" for (k, v) in pairs(terms)), " + "))
    else
        s *= "FAILED ($err)"
    end
    if length(ph.fitness_history) > 1
        s *= "  ($(ph.elite ? "elite, " : "")mean $(fmt(mean_fitness(ph))) over $(length(ph.fitness_history)))"
    end
    eta = elapsed / i * (n - i)
    s *= "  best $(fmt(best))  $(fmt_duration(dt))  ETA $(fmt_duration(eta))"
    return s
end

const ROW_STATS_W = 7

"""Column header printed at the start of each generation."""
function progress_header(gen, n, sp::SolverParameters, stats; ngens = nothing)
    g = ngens === nothing ? "$gen" : "$gen/$ngens"
    dur = round(length(sp.time_range) * (sp.time_range[2] - sp.time_range[1]) / 1000; digits = 1)
    head = "Generation $g  ·  $n phenotypes × $(sp.num_trials) trials × $(fmt(dur)) s"
    cols = lpad("#", 5) * lpad("fitness", 10) * join(lpad.(short_stat.(stats), ROW_STATS_W)) *
           "   " * rpad("mean (n)", 12) * lpad("best", 8) * lpad("time", 8) * lpad("ETA", 9)
    return "\n" * head * "\n" * cols
end

"""
One aligned row per evaluated phenotype for the terminal: fitness and its
terms, the mean over all evaluations for survivors (`*` marks elites), the
best fitness so far this generation, time taken and ETA.
"""
function progress_row(i, n, ph, fitness, terms, err, best, dt, elapsed, stats)
    eta = fmt_duration(elapsed / i * (n - i))
    if err !== nothing
        w = length(stats) * ROW_STATS_W + 3 + 12
        msg = length(err) > w - 2 ? first(err, w - 3) * "…" : err
        return lpad(i, 5) * lpad("failed", 10) * "   " * rpad(msg, w - 3) *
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
    output $(s.ga_data_dir)  ·  details in ga_log.txt"""
end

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
    generation_report(gen, gen_dir, population, fitnesses, meg_data_dir; n_top, elapsed) -> String

Summary of a finished generation: fitness distribution, the `n_top`
phenotypes with the best mean fitness (with their fitness terms), and their
median burst statistics next to the MEG medians.
"""
function generation_report(gen::Integer, gen_dir::AbstractString, population::Vector{Phenotype},
                           fitnesses::Vector{Float64}, meg_data_dir::AbstractString;
                           n_top::Integer = 5, elapsed::Real = NaN)
    io = IOBuffer()
    n = length(population)
    ok = fitnesses .< PENALTY_FITNESS
    println(io, "="^78)
    println(io, "Generation $gen finished", isfinite(elapsed) ? " in $(fmt_duration(elapsed))" : "",
            ": $n phenotypes, $(count(!, ok)) failed")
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
    newfile = !isfile(path)
    open(path, "a") do io
        newfile && println(io, join(keys(row), ","))
        println(io, join((x isa Real ? string(x) : "\"$x\"" for x in values(row)), ","))
    end
    return path
end
