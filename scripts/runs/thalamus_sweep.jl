# Does thalamic input explain people as well as the slow gate does?
#
#   bfit thalamus_sweep RUN [GATE_RUN] [SUBJECTS]
#
# RUN is a fit with thalamic input ([thalamus] mode), or one with a gate (Search_groups, ...), whose node is then taken without its
# gate. The node is driven by the thalamic pair (docs/src/thalamus.md). It is simulated with every strength of that input (cT) and several dampings
# (a factor on ΔE: with a larger ΔE its beta rhythm dies away faster) on a grid. Then each person of bfit subject_bursts (SUBJECTS: the name of a folder in
# meg_data/subjects, needed only if there are several) gets the grid point nearest to their median region, with the run's
# own burst terms, as bfit person_gates does with gates. The recordings of meg_data/threshold are matched too.
#
# GATE_RUN is the fit with a gate to compare with (left out: RUN itself), for which bfit person_gates has been run.
#
# Misfits (sum of the weighted burst terms, lower is better), comparable with those of bfit person_gates:
#   no input    the node without gate or thalamic input
#   damping     with the best damping, no thalamic input
#   strength    with the best strength, damping as fitted
#   both        with the best strength and the best damping
#   gate        GATE_RUN's node with the best gate, from the grid in its person_gates/grid.csv
#   chance      of a perfect node, only because a person has few regions
# With a loop back to the thalamus ([thalamus] mode = "loop") "strength" is that of the loop, from 0 (one-way), while the strength of the
# thalamic input and the rest stay as fitted. The loop's round trip is as fitted in all of these. Shorter ones (ROUND_TRIPS) are tried
# with strengths up to 8 and the same dampings, and get a table of their own: what they cost with this node, without fitting it again.
#
# A best match is partly luck, the more so the more grid points there are. So each person's best node, and best gate, is simulated once more
# with other random numbers, and the misfits with those are printed too. Compare the loop with the gate on them. A node whose activity
# runs away in any trial of that repeat is not used for anyone: these people get their next best.
# "both" and "gate" each have two numbers per person, "strength" has one. A node that was fitted with a gate
# gives the gate a head start. How large the noise is does not matter much: signals are scaled to SD 1 before bursts are looked for.
#
# If the fitted round trip is longer than FAST_ROUND_TRIP, the last thing printed is the command for a new fit that keeps it shorter,
# which starts from the best strengths for groups of people, one ΔE and one rL found here.
#
# Saves RUN's folder/thalamus_sweep/: people.csv, grid.csv (the median statistics of every grid point) and thalamus_sweep.png.
# Grid points that are in a grid.csv newer than the node are not simulated again, unless their activity ran away. Delete it after changing N_TRIALS or the simulation.

const LOG_NAME = "thalamus_sweep_log.txt"
include(joinpath(@__DIR__, "..", "..", "src", "setup", "init.jl"))
using CairoMakie

const STRENGTHS = [0.0, 0.02, 0.05, 0.08, 0.12, 0.18, 0.25, 0.4, 0.6, 0.9, 1.5]
const LOOPS = [0.0:0.2:2.4; 3.0:0.5:6.0; 7.0; 8.0]      # as far as a fit may go
const DAMPINGS = [0.25, 0.4, 0.55, 0.7, 0.85, 1.0, 1.15, 1.3, 1.5, 1.75, 2.1, 2.5]
const ROUND_TRIPS = [10.0, 14.0, 20.0, 28.0]      # ms, next to the fitted one
const SHORTER_LOOPS = [1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 8.0]      # with those: a shorter round trip needs a stronger loop
const FAST_ROUND_TRIP = 20.0      # ms, the longest for a new fit: what the faster corticothalamic cells allow
const START_ROUND_TRIP = 14.0     # ms, where that fit starts
const START_RATIOS = [1.0, 2.0]   # rL to try there next to the fitted one
const START_DAMPINGS = [0.55, 0.85, 1.15, 1.5]
const N_TRIALS = 32
const N_DRAWS = 200

args = script_args()
isempty(args) && error("name a fit, e.g. bfit thalamus_sweep Search_thalamus Search_fresh")
run_dir = best_run_in(find_run(project_root, args[1]))
params, phenotype_file = load_phenotype_parameters(run_dir)
gate_dir = best_run_in(find_run(project_root, get(args, 2, args[1])))
length(args) < 2 || isdir(gate_dir) || error("there is no run $(args[2]) to compare with")
const HAS_LOOP = THALAMUS_MODE[] == "loop"
source = subjects_dir(project_root, get(args, 3, ""))
out_dir = mkpath(joinpath(run_dir, "thalamus_sweep"))
const STATS = fitness_options.stats
const WEIGHTS = collect(fitness_options.weights)

# --- the people: a table of statistics × regions each ---
"""Name, mean burst duration and statistics × regions of every recording in a reference folder."""
function people_in(folder)
    read_table(name) = Float64.(readdlm(joinpath(folder, "real_data_$(stat_suffix(name)).txt")))
    tables, durations = read_table.(STATS), read_table(:duration)
    names = first.(splitext.(filter(!isempty, strip.(readlines(joinpath(folder, "real_data_files.txt"))))))
    return [(; name, duration = mean(filter(isfinite, durations[k, :])), regions = reduce(vcat, [table[k, :]' for table in tables]))
            for (k, name) in enumerate(names)]
end
check_meg_reference(source; stats = STATS)
check_reference_settings(source, cfg)
people = people_in(source)
usual = meg_reference_dir(project_root, cfg["bursts"]["method"])
own = all(name -> isfile(joinpath(usual, "real_data_$(stat_suffix(name)).txt")), STATS) ? people_in(usual) : empty(people)
n_people = length(people)
everyone = [people; own]

middle(values) = (kept = filter(isfinite, values); isempty(kept) ? NaN : median(kept))
medians(regions) = [middle(row) for row in eachrow(regions)]

# --- what the gates gave ---
"""The gates (depth, timescale) that bfit person_gates simulated for the run in `run_dir`, and their statistics × gates, or `nothing`."""
function gate_grid_of(run_dir)
    path = joinpath(run_dir, "person_gates", "grid.csv")
    isfile(path) || return nothing
    table, header = readdlm(path, ','; header = true)
    columns = [findfirst(==(string(name)), vec(header)) for name in STATS]
    any(isnothing, columns) && error("$path does not have all of the statistics $(join(STATS, ", ")): was that run fitted to others?")
    return (gates = [Tuple(Float64.(row[1:2])) for row in eachrow(table)], stats = permutedims(Float64.(table[:, columns])))
end
gate_grid = gate_grid_of(gate_dir)
gate_grid === nothing && println("No bfit person_gates of $gate_dir yet: the gate column stays empty.")

# --- the node at every grid point ---
# `input`: whether there is thalamic input at all. With a loop, strength 0 still has it, so the node without it comes as extra points
grid_points = [(; strength, damping, input = HAS_LOOP || strength > 0, round_trip = params.dL, ratio = params.rL) for damping in DAMPINGS for strength in (HAS_LOOP ? LOOPS : STRENGTHS)]
HAS_LOOP && append!(grid_points, [(; strength = 0.0, damping, input = false, round_trip = params.dL, ratio = params.rL) for damping in DAMPINGS])
const N_MAIN = length(grid_points)               # those with the fitted round trip come first: the tables per person use only them
# at strength 0 the round trip does nothing
const SHORTER = HAS_LOOP ? filter(<(params.dL - 2), ROUND_TRIPS) : Float64[]
append!(grid_points, [(; strength, damping, input = true, round_trip, ratio = params.rL) for round_trip in SHORTER for damping in DAMPINGS for strength in SHORTER_LOOPS])
const N_ROUND_TRIPS = length(grid_points)        # those after these are only for the start of a new fit
const NEW_FIT = HAS_LOOP && params.dL > FAST_ROUND_TRIP
NEW_FIT && append!(grid_points, [(; strength, damping, input = true, round_trip = START_ROUND_TRIP, ratio) for ratio in START_RATIOS for damping in START_DAMPINGS for strength in SHORTER_LOOPS])
"""The node at a grid point, without a gate."""
function node_at((; strength, damping, input, round_trip, ratio))
    node = MassModelParameters(params; dG = 0.0, gates = (), cTs = (), cLs = (), ΔE = damping * params.ΔE)
    input || return MassModelParameters(node; cT = 0.0)
    return HAS_LOOP ? MassModelParameters(node; cL = strength, dL = round_trip, rL = ratio) : MassModelParameters(node; cT = strength)
end
buffer, trial_ms = cfg["solver"]["buffer_period"], cfg["solver"]["trial_duration_ms"]
println("Node $phenotype_file $(length(HAS_LOOP ? LOOPS : STRENGTHS)) $(HAS_LOOP ? "loop " : "")strengths × $(length(DAMPINGS)) dampings (ΔE $(join(round.(DAMPINGS .* params.ΔE; digits = 2), ", "))) × ",
        "$N_TRIALS trials of $(round(Int, trial_ms / 1000)) s", isempty(SHORTER) ? "" : ", and again with round trips of $(join(round.(Int, SHORTER), ", ")) ms"); flush(stdout)
"""
The median statistics of `node` and in how many trials its activity ran away. They are NaN if it did in any.
The same `seed` gives every node the same random numbers.
"""
function simulated_stats(node; seed)
    signals = monte_carlo_loop((; params = node), cfg["solver"]["dt"], buffer:(1000 / sampling_rate):(buffer + trial_ms),
                               (0.0, buffer + trial_ms), N_TRIALS; seed)
    ran_away = count(trial -> !all(isfinite, trial), eachrow(signals))
    ran_away > 0 && return fill(NaN, length(STATS)), ran_away
    stats = burst_stats(filter_output!(signals, sampling_rate), sampling_rate, burst_options)
    return [middle(getproperty(stats, name)) for name in STATS], 0
end

const GRID_FILE = joinpath(out_dir, "grid.csv")
const GRID_HEADER = ["strength"; "damping"; "input"; "round_trip_ms"; "ratio"; string.(STATS)...]
"""A grid point as a key that survives being written and read."""
key_of(point) = Tuple(round.(Float64.(values(point)); digits = 6))
"""The statistics in `GRID_FILE` by grid point (`key_of`), none if it is older than the node or has other columns."""
function saved_stats()
    saved = Dict{NTuple{5,Float64},Vector{Float64}}()
    isfile(GRID_FILE) && mtime(GRID_FILE) > mtime(phenotype_file) || return saved
    table, header = readdlm(GRID_FILE, ','; header = true)
    header = String.(vec(header))
    # files from before rL was varied do not have it
    issetequal([header; "ratio"], GRID_HEADER) || return saved
    column(name) = findfirst(==(name), header)
    number(value) = value isa Number ? Float64(value) : Float64(parse(Bool, value))
    for row in eachrow(table)
        point = (number(row[column("strength")]), number(row[column("damping")]), number(row[column("input")]), number(row[column("round_trip_ms")]),
                 column("ratio") === nothing ? params.rL : number(row[column("ratio")]))
        stats = [number(row[column(string(name))]) for name in STATS]
        all(isnan, stats) || (saved[key_of(point)] = stats)        # one that ran away is tried again
    end
    return saved
end
save_grid(grid) = open(GRID_FILE, "w") do io
    println(io, join(GRID_HEADER, ","))
    foreach(g -> println(io, join([grid_points[g]...; grid[:, g]], ",")), eachindex(grid_points))
end

grid = fill(NaN, length(STATS), length(grid_points))
saved = saved_stats()
to_do = filter(g -> !haskey(saved, key_of(grid_points[g])), eachindex(grid_points))
foreach(g -> grid[:, g] = saved[key_of(grid_points[g])], setdiff(eachindex(grid_points), to_do))
isempty(saved) || println("$(length(grid_points) - length(to_do)) of the $(length(grid_points)) grid points were simulated before ($GRID_FILE)")
started = time()
for (k, g) in enumerate(to_do)
    point = grid_points[g]
    grid[:, g], ran_away = simulated_stats(node_at(point); seed = 1)
    ran_away > 0 && println("  activity ran away in $ran_away of $N_TRIALS trials at strength $(point.strength), ΔE × $(point.damping), round trip $(round(Int, point.round_trip)) ms, rL $(fmt(point.ratio)): left out")
    if k == 1 || k % 10 == 0
        println("  $k of $(length(to_do)), about $(ceil(Int, (time() - started) / k * (length(to_do) - k) / 60)) min left"); flush(stdout)
    end
end
save_grid(grid)

# --- the best grid point of each person ---
"""The weighted terms (statistics × points) of the median regions `target` at every point of `grid`."""
terms_at(grid, target, scale) = WEIGHTS .* abs.(grid .- target) ./ scale
"""Their sums, `Inf` where a statistic is missing."""
misfits(terms) = (sums = vec(sum(terms; dims = 1)); ifelse.(isfinite.(sums), sums, Inf))
as_fitted = findall(point -> point.damping == 1, grid_points[1:N_MAIN])
no_input = findall(point -> !point.input, grid_points[1:N_MAIN])
plain = only(intersect(as_fitted, no_input))
best_of(misfit, points) = points[argmin(misfit[points])]

"""What every person gets from the grid as it is now."""
matches() = (rng = Xoshiro(1); [match_of(person, rng) for person in everyone])
function match_of(person, rng)
    target = medians(person.regions)
    scale = [stat_scale(filter(isfinite, row), fitness_options.scale) for row in eachrow(person.regions)]
    all_terms = terms_at(grid, target, scale)
    misfit = misfits(all_terms)
    best = argmin(misfit[1:N_MAIN])
    draws = [medians(person.regions[:, rand(rng, axes(person.regions, 2), size(person.regions, 2))]) for _ in 1:N_DRAWS]
    terms = all_terms[:, best]
    drawn = [grid_points[argmin(misfits(terms_at(grid[:, 1:N_MAIN], draw, scale)))] for draw in draws]
    range80(values) = Tuple(quantile(values, (0.1, 0.9)))
    gate_terms, best_gate = fill(NaN, length(STATS)), 0
    if gate_grid !== nothing
        all_gate_terms = terms_at(gate_grid.stats, target, scale)
        best_gate = argmin(misfits(all_gate_terms))
        gate_terms = all_gate_terms[:, best_gate]
    end
    (; person.name, person.duration, grid_points[best].strength, grid_points[best].damping,
       strength_alone = grid_points[best_of(misfit, as_fitted)].strength,
       no_input = misfit[plain], own_damping = misfit[best_of(misfit, no_input)], own_strength = misfit[best_of(misfit, as_fitted)],
       both = misfit[best], gate = sum(gate_terms),
       chance = mean(sum(WEIGHTS .* abs.(draw .- target) ./ scale) for draw in draws), worst = STATS[argmax(terms)], terms, gate_terms,
       above = grid[:, best] .> target, target, scale, best, best_gate,
       strength_range = range80(getproperty.(drawn, :strength)), damping_range = range80(getproperty.(drawn, :damping)),
       # the best with every shorter round trip, where no loop or no input at all is allowed too
       shorter = [minimum(misfit[g] for (g, point) in enumerate(grid_points[1:N_ROUND_TRIPS]) if point.round_trip == round_trip || (g <= N_MAIN && point.strength == 0)) for round_trip in SHORTER],
       without_loop = minimum(misfit[g] for g in 1:N_MAIN if grid_points[g].strength == 0))
end

# --- the best ones once more, with other random numbers ---
"""
The matches of every person after a repeat of their nodes with other random numbers, and their misfits in it. `choice_of(result)` is the
column of `stats` a person has and `node_of(column)` its node. Where activity ran away in the repeat, `stats` gets NaN and the people
choose again, until everyone has a node that did not.
"""
function repeat_matches!(stats, what, choice_of, node_of, name_of)
    again = Dict{Int,Vector{Float64}}()
    while true
        results = matches()
        new = setdiff(unique(choice_of.(results)), keys(again))
        isempty(new) && return results, [only(misfits(terms_at(reshape(again[choice_of(result)], :, 1), result.target, result.scale))) for result in results]
        println("Simulating $(length(new)) chosen $what again with other random numbers"); flush(stdout)
        for choice in new
            again[choice], ran_away = simulated_stats(node_of(choice); seed = 2)
            ran_away == 0 && continue
            stats[:, choice] .= NaN
            println("  activity ran away in $ran_away of $N_TRIALS trials at $(name_of(choice)), the best of $(count(result -> choice_of(result) == choice, results[1:n_people])) people: they get their next best")
        end
    end
end
gate_again = fill(NaN, length(everyone))
if gate_grid !== nothing
    gate_node, _ = load_phenotype_parameters(gate_dir)
    # that run's node with one gate for everything it has, as in bfit person_gates
    _, gate_again = repeat_matches!(gate_grid.stats, "gates", result -> result.best_gate,
                                    g -> MassModelParameters(gate_node; dG = gate_grid.gates[g][1], τG = gate_grid.gates[g][2], gates = ()), g -> "gate $(gate_grid.gates[g])")
end
results, both_again = repeat_matches!(grid, "nodes", result -> result.best, g -> node_at(grid_points[g]),
                                      g -> "strength $(grid_points[g].strength), ΔE × $(grid_points[g].damping)")

const MISFITS = (:no_input, :own_damping, :own_strength, :both, :gate, :chance)
const MISFIT_TITLES = ("no input", "damping", "strength", "both", "gate", "chance")
println("\n", rpad("", 18), lpad("bursts", 8), lpad("strength", 10), lpad("(80%)", 10), lpad("ΔE ×", 7), lpad("(80%)", 11), "  |", join(lpad.(MISFIT_TITLES, 10)), "  worst term")
for (k, result) in enumerate(results)
    k == n_people + 1 && println("not in the fit's groups (they may be among the people above):")
    println(rpad(first(result.name, 17), 18), lpad(round(Int, result.duration), 8), lpad(result.strength, 10), lpad(join(round.(result.strength_range; digits = 1), "-"), 10),
            lpad(result.damping, 7), lpad(join(round.(result.damping_range; digits = 2), "-"), 11), "  |",
            join(lpad(fmt(result[name]; d = 2), 10) for name in MISFITS), "  ", short_stat(result.worst))
end
mine = results[1:n_people]
average(values) = fmt(mean(values); d = 2)
println("\nMean misfit of the $n_people people: ", join(("$title $(average(getproperty.(mine, name)))" for (title, name) in zip(MISFIT_TITLES, MISFITS)), ", "))
gate_grid === nothing || println("Better with thalamic input than with a gate: $(count(result -> result.both < result.gate, mine)) (both), ",
                              "$(count(result -> result.own_strength < result.gate, mine)) (strength alone) of $n_people")
rng = Xoshiro(2)
"""Mean difference `a - b` over the people, with the middle 95% of it over people drawn again."""
function difference_text(a, b)
    differences = a .- b
    drawn = [mean(rand(rng, differences, length(differences))) for _ in 1:2000]
    return "$(fmt(mean(differences); d = 2)) ($(join(fmt.(quantile(drawn, (0.025, 0.975)); d = 2), " to ")))"
end
println("With other random numbers: both $(average(both_again[1:n_people]))", gate_grid === nothing ? "" :
        ", gate $(average(gate_again[1:n_people])). Both - gate: $(difference_text(both_again[1:n_people], gate_again[1:n_people])); if that range has 0 in it, they are as good as each other")
if HAS_LOOP
    println("\nThe round trip (mean misfit with the best strength and damping, this node not fitted again):")
    println("  ", rpad("no loop", 12), average(getproperty.(mine, :without_loop)))
    foreach(k -> println("  ", rpad("$(round(Int, SHORTER[k])) ms", 12), average([result.shorter[k] for result in mine])), eachindex(SHORTER))
    println("  ", rpad("$(round(params.dL; digits = 1)) ms", 12), average(getproperty.(mine, :both)), "  as fitted")
    println("\nPeople per loop strength: ", join(("$strength: $(count(result -> result.strength == strength, mine))" for strength in LOOPS if any(result -> result.strength == strength, mine)), ", "))
end
println("\nWhat is left, by term (mean over the people):")
println(rpad("", 9), lpad("both", 8), lpad("node higher", 13), lpad("gate", 8))
for (k, name) in enumerate(STATS)
    println(rpad(short_stat(name), 9), lpad(average([result.terms[k] for result in mine]), 8), lpad("$(round(Int, 100 * mean(result.above[k] for result in mine)))%", 13),
            lpad(average([result.gate_terms[k] for result in mine]), 8))
end
println("\n$(HAS_LOOP ? "Loop strength" : "Strength") over the people: ", join(round.(quantile(getproperty.(mine, :strength), (0.1, 0.5, 0.9)); digits = 2), " / "), " (10%, median, 90%), as fitted ",
        params.cT == 0 ? "none" : HAS_LOOP ? fmt_slow_input(params) : join(fmt.(isempty(params.cTs) ? (params.cT,) : params.cTs), ", "))
println("Rank correlation of strength with burst duration: $(fmt(region_correlation(getproperty.(mine, :strength), getproperty.(mine, :duration)); d = 2))")
at_edge = count(result -> result.strength == maximum(point.strength for point in grid_points[1:N_MAIN]) || result.damping in extrema(DAMPINGS), mine)
at_edge > 0 && println("$at_edge of them are at the edge of the grid (strength $(maximum(point.strength for point in grid_points[1:N_MAIN])), or ΔE × $(join(extrema(DAMPINGS), " or "))): theirs may lie beyond it")

# --- files ---
open(joinpath(out_dir, "people.csv"), "w") do io
    println(io, "name,in_groups,duration_ms,strength,damping,strength_alone,misfit_no_input,misfit_damping,misfit_strength,misfit_both,misfit_gate,misfit_chance,strength_10,strength_90,damping_10,damping_90,misfit_both_again,misfit_gate_again,",
            join(("misfit_round_trip_$(round(Int, round_trip))," for round_trip in SHORTER)), "worst_term,",
            join(("term_$name" for name in STATS), ","))
    for (k, r) in enumerate(results)
        println(io, join([r.name; k <= n_people; r.duration; r.strength; r.damping; r.strength_alone; [r[name] for name in MISFITS]; r.strength_range...; r.damping_range...; both_again[k]; gate_again[k]; r.shorter; r.worst; r.terms], ","))
    end
end
# --- figure: every statistic against the strength, one line per damping, with the middle 80% of people ---
n_columns = 4
figure = Figure(size = (1400, 60 + 290 * cld(length(STATS), n_columns)), fontsize = 14)
colors = cgrad(:viridis, [0.0, 0.85])
for (k, name) in enumerate(STATS)
    axis = Axis(figure[fldmod1(k, n_columns)...]; title = short_stat(name), titlealign = :left, titlefont = :regular, xlabel = HAS_LOOP ? "strength of the loop" : "strength of the thalamic input",
                topspinevisible = false, rightspinevisible = false, xgridcolor = (:black, 0.06), ygridcolor = (:black, 0.06))
    per_person = filter(isfinite, [middle(person.regions[k, :]) for person in people])
    hspan!(axis, quantile(per_person, (0.1, 0.9))...; color = (:black, 0.1), label = "middle 80% of people")
    hlines!(axis, median(per_person); color = (:black, 0.5), linestyle = :dash, label = "median person")
    for (s, damping) in enumerate(DAMPINGS)
        points = findall(point -> point.damping == damping && (point.input || !HAS_LOOP), grid_points[1:N_MAIN])
        lines!(axis, getproperty.(grid_points[points], :strength), grid[k, points]; color = colors[(s - 1) / (length(DAMPINGS) - 1)], linewidth = 2, label = "ΔE × $damping")
    end
    k == 1 && Legend(figure[cld(length(STATS), n_columns) + 1, 1:n_columns], axis; orientation = :horizontal, framevisible = false)
end
save(joinpath(out_dir, "thalamus_sweep.png"), figure; px_per_unit = 2)
println("\nSaved people.csv, grid.csv and thalamus_sweep.png in $out_dir")

# --- one strength per group, as in the fit, and the start of a new fit with a short round trip ---
if HAS_LOOP
    n_groups = max(1, length(params.cLs))
    by_duration = sortperm(getproperty.(mine, :duration))
    groups = [by_duration[(k - 1) * n_people ÷ n_groups + 1:k * n_people ÷ n_groups] for k in 1:n_groups]
    person_misfits = [misfits(terms_at(grid, result.target, result.scale)) for result in mine]
    """The best of `points` (grid points, or gates with their `person_misfits`) for each group, and the mean misfit of all people with those."""
    function group_strengths(points, person_misfits = person_misfits)
        means = [[mean(person_misfits[k][g] for k in group) for g in points] for group in groups]
        return points[argmin.(means)], sum(minimum.(means) .* length.(groups)) / n_people
    end
    """The best ΔE and rL for all people, with a strength per group, at a round trip: grid points of the groups and mean misfit."""
    function best_start(round_trip)
        settings = unique((point.damping, point.ratio) for point in grid_points if point.input && point.strength > 0 && point.round_trip == round_trip)
        starts = [group_strengths(findall(point -> point.input && point.strength > 0 && point.round_trip == round_trip && (point.damping, point.ratio) == setting, grid_points)) for setting in settings]
        return starts[argmin(last.(starts))]
    end
    """`best_start` among the nodes that do not run away with other random numbers either."""
    function steady_start(round_trip)
        steady = Set{Int}()
        while true
            points, misfit = best_start(round_trip)
            isfinite(misfit) || return points, misfit
            new = setdiff(unique(points), steady)
            isempty(new) && return points, misfit
            for g in new
                last(simulated_stats(node_at(grid_points[g]); seed = 2)) == 0 ? push!(steady, g) : foreach(misfit -> misfit[g] = Inf, person_misfits)
            end
        end
    end
    fitted_points, misfit_as_fitted = best_start(params.dL)
    println("\nWith one ΔE for everyone and a strength for each of $n_groups groups by duration, the mean misfit is $(fmt(misfit_as_fitted; d = 2)) at $(round(params.dL; digits = 1)) ms ",
            "(ΔE × $(grid_points[fitted_points[1]].damping), strengths $(join((grid_points[g].strength for g in fitted_points), ", ")))")
    if gate_grid !== nothing
        gate_misfits = [misfits(terms_at(gate_grid.stats, result.target, result.scale)) for result in mine]
        println("With one gate for each group it is $(fmt(last(group_strengths(eachindex(gate_grid.gates), gate_misfits)); d = 2))")
    end
end
if NEW_FIT
    points, misfit = steady_start(START_ROUND_TRIP)
    chosen = grid_points[points]
    if isfinite(misfit)
        ΔE = clamp(chosen[1].damping * params.ΔE, PARAM_BOUNDS[:ΔE]...)
        names = isempty(params.cLs) ? ["cL"] : ["cL_$k" for k in 1:n_groups]
        change = join(["dL=$START_ROUND_TRIP"; "rL=$(round(chosen[1].ratio; digits = 2))"; "ΔE=$(round(ΔE; sigdigits = 3))"; ["$name=$(point.strength)" for (name, point) in zip(names, chosen)]], ", ")
        println("With the loop it is $(fmt(misfit; d = 2)) at $(round(Int, START_ROUND_TRIP)) ms with rL $(fmt(chosen[1].ratio)), ΔE × $(chosen[1].damping) and strengths $(join(getproperty.(chosen, :strength), ", ")). To fit the node again from there:\n")
        println("bfit bg search --search.start=$(args[1]) --search.change=\"$change\" --thalamus.max_round_trip=$(round(Int, FAST_ROUND_TRIP)) --cmaes.num_generations=30 --search.out_dir=$(basename(rstrip(args[1], '/')))_short")
    else
        println("No strength at $(round(Int, START_ROUND_TRIP)) ms keeps from running away.")
    end
end
