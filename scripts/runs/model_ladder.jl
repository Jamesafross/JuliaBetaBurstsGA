# What does every mechanism add? From two populations to all of them, each with a node fitted for it, on the same people.
#
#   bfit model_ladder [RUNG=RUN ...]
#
# The rungs, the run each is read from, and what it is compared with:
#   two         Ladder_2pop         E and I only
#   three       Ladder_3pop         with slow inhibition S                                  against two
#   gate        Ladder_gate         with a slow gate on the noise                           against three
#   one_way     Ladder_one_way      with thalamic input                                     against three
#   loop        Search_loop         with cortex acting back on the thalamus                 against one_way
#   short_loop  Search_loop_short   the same with a round trip of at most 20 ms             against one_way
#   all         Ladder_all          the short loop and the gate (optional)                  against short_loop
# Runs that are not there yet are left out, and the command that fits each is printed. Until then Search_fresh stands in for the gate
# and Search_thalamus for one_way, with a note of what was different in their fitness. Another run: bfit model_ladder gate=Search_x.
#
# Each person of bfit subject_bursts gets settings of their own: a factor on ΔE in every rung, and the strength of the
# input in those with one (both in "all"). The more settings, the better a fit by luck alone. So they are chosen on one half of
# the recording and scored on the other half, with other random numbers in the model, and then the other way round.
#
#   misfit     sum of the weighted burst terms on the half that was not used, mean over people (lower is better)
#   chosen on  the same on the half and random numbers that the settings were chosen with. The gap to misfit is luck
#   genes      parameters that were fitted for the node, all groups together
#   own        settings each person has of their own, and how many combinations there were to choose from
#   change     misfit minus that of the rung it is compared with, paired by person, with the middle 95% over people drawn again.
#              With 0 in that range the rung adds nothing that can be seen here
#
# What this does not hold out: the nodes were fitted to the same people, whole recordings. So it is fair between rungs, but not a
# test on new people, and it does not charge a node for its number of genes. Each rung is also one search, which can end in a poorer
# node by chance. The 95% range is over people only and does not have that in it. A rung that does worse than the one it adds to is a sign
# of it: fit that one again with another --cmaes.seed and --sweep.seed before reading anything into it.
#
# Needs the halves that bfit subject_bursts saves since 1 Jan 2027: run that once more. Simulations are kept in
# RUN's folder/model_ladder/simulated.csv, so a stopped comparison carries on, and only new fits are simulated next time.
# Saves runs/model_ladder/: ladder.csv, terms.csv and people.csv.

const LOG_NAME = "model_ladder_log.txt"
include(joinpath(@__DIR__, "..", "..", "src", "setup", "init.jl"))

const N_TRIALS = 32
const runs = ladder_runs(project_root, script_args())
const STATS = fitness_options.stats
const WEIGHTS = collect(fitness_options.weights)

function print_missing()
    missing_runs = filter(run -> run.folder === nothing || run.stands_in, runs)
    isempty(missing_runs) && return
    println("\nStill to fit, in this order:")
    for (; rung) in missing_runs
        println("  ", rung.title, rung.optional ? " (optional)" : "", "\n    ", ladder_command(rung))
    end
end
found = filter(run -> run.folder !== nothing, runs)
if isempty(found)
    println("None of the fits is there yet.")
    print_missing()
    exit()
end

# --- the people: the median region of each half of the recording ---
const source = subjects_dir(project_root)
all(half -> isfile(joinpath(source, half, "real_data_files.txt")), ("half1", "half2")) ||
    (println("There are no statistics of the halves of the recordings in $source: run bfit subject_bursts DATA_DIR once more."); print_missing(); exit(1))
check_meg_reference(source; stats = STATS)
check_reference_settings(source, cfg)
"""The regions' values of every statistic (people × regions each) in a folder."""
tables_in(folder) = [Float64.(readdlm(joinpath(folder, "real_data_$(stat_suffix(name)).txt"))) for name in STATS]
middle(values) = (kept = filter(isfinite, values); isempty(kept) ? NaN : median(kept))
const names = first.(splitext.(filter(!isempty, strip.(readlines(joinpath(source, "real_data_files.txt"))))))
whole, halves = tables_in(source), tables_in.(joinpath.(source, ("half1", "half2")))
people = [(; name, scale = [stat_scale(filter(isfinite, table[k, :]), fitness_options.scale) for table in whole],
             halves = [[middle(table[k, :]) for table in tables] for tables in halves]) for (k, name) in enumerate(names)]
usable = [all(isfinite, person.scale) && all(>(0), person.scale) && all(half -> all(isfinite, half), person.halves) for person in people]
all(usable) || println("Left out, as a statistic is missing in half of their recording: ", join(names[.!usable], ", "))
people = people[usable]

# --- simulating ---
const buffer, trial_ms = cfg["solver"]["buffer_period"], cfg["solver"]["trial_duration_ms"]
"""The median statistics of `node`, NaN if its activity ran away in any trial. The same `seed` gives every node the same random numbers."""
function simulated_stats(node, seed)
    signals = monte_carlo_loop((; params = node), cfg["solver"]["dt"], buffer:(1000 / sampling_rate):(buffer + trial_ms), (0.0, buffer + trial_ms), N_TRIALS; seed)
    all(isfinite, signals) || return fill(NaN, length(STATS))
    stats = burst_stats(filter_output!(signals, sampling_rate), sampling_rate, burst_options)
    return [middle(getproperty(stats, name)) for name in STATS]
end

const HEADER = ["trials"; "trial_ms"; "seed"; "damping"; "depth"; "strength"; "driven"; string.(STATS)...]
key_of(seed, point) = Tuple(round.(Float64.((N_TRIALS, trial_ms, seed, values(point)...)); digits = 6))
"""The simulations saved in `file`, none if it is older than the node or has other statistics."""
function saved_simulations(file, phenotype_file)
    saved = Dict{NTuple{7,Float64},Vector{Float64}}()
    isfile(file) && mtime(file) > mtime(phenotype_file) || return saved
    lines = split.(readlines(file), ",")
    first(lines) == HEADER || return saved
    for line in lines[2:end]
        length(line) == length(HEADER) || continue        # the last one of a run that was stopped
        row = parse.(Float64, line)
        saved[Tuple(row[1:7])] = row[8:end]
    end
    return saved
end

"""The settings a run was fitted with, its trials included, for what this script compares between fits."""
settings_of(folder) = keep_trials_of_run!(keep_settings_of_run!(deepcopy(cfg), folder), folder)

"""The node of a rung at all its points, scored on everyone."""
function score_rung((; rung, folder, stands_in))
    settings = settings_of(folder)
    use_node_settings!(settings)               # says how the node's file is read
    genes = length(fitted_params())
    params, phenotype_file = load_phenotype_parameters(folder)
    points = ladder_points(rung.input)
    file = joinpath(mkpath(joinpath(folder, "model_ladder")), "simulated.csv")
    saved = saved_simulations(file, phenotype_file)
    println("\n$(rung.title): $(relpath(phenotype_file, project_root))"); flush(stdout)
    open(file, "w") do io
        row(key, stats) = (println(io, join([key...; stats], ",")); flush(io))
        println(io, join(HEADER, ","))
        foreach(key -> row(key, saved[key]), keys(saved))
        function stats_at(point, seed)
            get!(saved, key_of(seed, point)) do
                stats = simulated_stats(ladder_node(params, rung.input, point), seed)
                row(key_of(seed, point), stats)
                stats
            end
        end
        to_do = count(point -> !haskey(saved, key_of(1, point)), points)
        started, done = time(), 0
        grid = fill(NaN, length(STATS), length(points))
        for (g, point) in enumerate(points)
            is_new = !haskey(saved, key_of(1, point))
            grid[:, g] = stats_at(point, 1)
            is_new || continue
            done += 1
            done in (2, to_do) || done % 20 == 0 || continue
            println("  $done of $to_do, about $(ceil(Int, (time() - started) / done * (to_do - done) / 60)) min left for this rung"); flush(stdout)
        end
        scores = held_out_misfits(grid, g -> stats_at(points[g], 2), people, WEIGHTS)
        ran_away = count(column -> !all(isfinite, column), eachcol(grid))
        ran_away > 0 && println("  activity ran away at $ran_away of $(length(points)) points: left out")
        return (; rung, stands_in, folder, genes, generations = latest_generation(folder), settings, points, scores...)
    end
end

const reference = settings_of(ladder_reference_run(runs))
println("$(length(people)) people of $(basename(source)), $N_TRIALS trials of $(round(Int, trial_ms / 1000)) s at every point")
rungs = score_rung.(found)

# --- the table ---
average(values) = fmt(mean(values); d = 2)
difference_text(d) = "$(d.mean > 0 ? "+" : "")$(fmt(d.mean; d = 2)) ($(fmt(d.low; d = 2)) to $(fmt(d.high; d = 2)))"
"""The rung that `result` is compared with: the one it adds to, or if that is not there the next one down."""
function compared_with(result)
    key = result.rung.adds_to
    while key !== :none
        k = findfirst(other -> other.rung.key === key, rungs)
        k === nothing || return rungs[k]
        key = LADDER[findfirst(rung -> rung.key === key, LADDER)].adds_to
    end
    return nothing
end
marked(result) = result.rung.title * (result.stands_in ? " *" : "")
println("\n", rpad("", 26), lpad("misfit", 8), lpad("chosen on", 11), lpad("genes", 7), lpad("own", 9), "   ", rpad("change (95%)", 24), rpad("against", 24), "better for")
for result in rungs
    below = compared_with(result)
    print(rpad(marked(result), 26), lpad(average(result.misfit), 8), lpad(average(result.in_sample), 11), lpad(result.genes, 7),
          lpad("$(ladder_settings(result.rung.input)) ($(length(result.points)))", 9), "   ")
    below === nothing && (println("-"); continue)
    d = paired_difference(result.misfit, below.misfit)
    println(rpad(difference_text(d), 24), rpad(marked(below), 24), "$(d.n_better) of $(length(people))")
end
between_halves = halves_misfit(people, WEIGHTS)
println(rpad("the person's other half", 26), lpad(average(between_halves), 8), "   (a model that is right about everyone would get about ", average(between_halves ./ sqrt(2)), ")")

best = argmin([mean(result.misfit) for result in rungs])
if length(rungs) > 1
    println("\nAgainst the lowest, $(marked(rungs[best])):")
    for (k, result) in enumerate(rungs)
        k == best || println("  ", rpad(marked(result), 26), difference_text(paired_difference(result.misfit, rungs[best].misfit)))
    end
end

println("\nBy term (mean over people, on the half that was not used):")
println(rpad("", 9), join(lpad(result.rung.key, 12) for result in rungs))
for (k, name) in enumerate(STATS)
    println(rpad(short_stat(name), 9), join(lpad(average(result.terms[k, :]), 12) for result in rungs))
end

# --- what was not the same in the fits ---
differences = [(result, ladder_setting_differences(result.settings, reference)) for result in rungs]
any(result -> result.stands_in, rungs) && println("\n* an earlier fit that stands in until its own is there")
for (result, texts) in differences
    isempty(texts) || println("Fitted differently, so not quite comparable: $(result.rung.title) has ", join(texts, ", "))
end
println("Generations of CMA-ES: ", join(("$(result.rung.key) $(result.generations)" for result in rungs), ", "),
        any(result -> result.rung.key === :short_loop, rungs) ? ". The short loop started from the long one's node, so it has had more search than the others" : "")
print_missing()

# --- files ---
out_dir = mkpath(path_in_project(project_root, "model_ladder"))
open(joinpath(out_dir, "ladder.csv"), "w") do io
    println(io, "rung,run,stands_in,generations,genes,own_settings,points,misfit,misfit_chosen_on,against,change,change_low,change_high,better_for,people")
    for result in rungs
        below = compared_with(result)
        d = below === nothing ? (mean = NaN, low = NaN, high = NaN, n_better = "") : paired_difference(result.misfit, below.misfit)
        println(io, join([result.rung.key, relpath(result.folder, project_root), result.stands_in, result.generations, result.genes, ladder_settings(result.rung.input), length(result.points),
                          mean(result.misfit), mean(result.in_sample), below === nothing ? "" : below.rung.key, d.mean, d.low, d.high, d.n_better, length(people)], ","))
    end
end
open(joinpath(out_dir, "terms.csv"), "w") do io
    println(io, join(["term"; [string(result.rung.key) for result in rungs]], ","))
    foreach(k -> println(io, join([string(STATS[k]); [mean(result.terms[k, :]) for result in rungs]], ",")), eachindex(STATS))
end
open(joinpath(out_dir, "people.csv"), "w") do io
    println(io, "name,rung,misfit,half,damping,depth,strength,driven")
    for result in rungs, (k, person) in enumerate(people), half in 1:2
        println(io, join([person.name; result.rung.key; result.misfit[k]; half; values(result.points[result.chosen[k][half]])...], ","))
    end
end
println("\nSaved ladder.csv, terms.csv and people.csv in $out_dir")
