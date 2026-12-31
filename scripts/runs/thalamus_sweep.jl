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
# thalamic input and the rest stay as fitted.
# "both" and "gate" each have two numbers per person, "strength" has one. A node that was fitted with a gate
# gives the gate a head start. How large the noise is does not matter much: signals are scaled to SD 1 before bursts are looked for.
#
# Saves RUN's folder/thalamus_sweep/: people.csv, grid.csv (the median statistics of every grid point) and thalamus_sweep.png.

const LOG_NAME = "thalamus_sweep_log.txt"
include(joinpath(@__DIR__, "..", "..", "src", "setup", "init.jl"))
using CairoMakie

const STRENGTHS = [0.0, 0.02, 0.05, 0.08, 0.12, 0.18, 0.25, 0.4, 0.6, 0.9, 1.5]
const LOOPS = [0.0, 0.7, 1.4, 2.1, 2.8, 3.5, 4.2, 5.0, 6.0, 8.0]
const DAMPINGS = [0.7, 0.85, 1.0, 1.15, 1.3]
const N_TRIALS = 32
const N_DRAWS = 200

args = script_args()
isempty(args) && error("name a fit, e.g. bfit thalamus_sweep Search_thalamus Search_fresh")
run_dir = best_run_in(path_in_project(project_root, args[1]))
params, phenotype_file = load_phenotype_parameters(run_dir)
gate_dir = best_run_in(path_in_project(project_root, get(args, 2, args[1])))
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
"""The statistics × gates that bfit person_gates simulated for the run in `run_dir`, or `nothing`."""
function gate_grid_of(run_dir)
    path = joinpath(run_dir, "person_gates", "grid.csv")
    isfile(path) || return nothing
    table, header = readdlm(path, ','; header = true)
    columns = [findfirst(==(string(name)), vec(header)) for name in STATS]
    any(isnothing, columns) && error("$path does not have all of the statistics $(join(STATS, ", ")): was that run fitted to others?")
    return permutedims(Float64.(table[:, columns]))
end
gate_grid = gate_grid_of(gate_dir)
gate_grid === nothing && println("No bfit person_gates of $gate_dir yet: the gate column stays empty.")

# --- the node at every grid point ---
# `input`: whether there is thalamic input at all. With a loop, strength 0 still has it, so the node without it comes as extra points
grid_points = [(; strength, damping, input = HAS_LOOP || strength > 0) for damping in DAMPINGS for strength in (HAS_LOOP ? LOOPS : STRENGTHS)]
HAS_LOOP && append!(grid_points, [(; strength = 0.0, damping, input = false) for damping in DAMPINGS])
"""The node at a grid point, without a gate."""
function node_at((; strength, damping, input))
    node = MassModelParameters(params; dG = 0.0, gates = (), cTs = (), cLs = (), ΔE = damping * params.ΔE)
    input || return MassModelParameters(node; cT = 0.0)
    return HAS_LOOP ? MassModelParameters(node; cL = strength) : MassModelParameters(node; cT = strength)
end
buffer, trial_ms = cfg["solver"]["buffer_period"], cfg["solver"]["trial_duration_ms"]
println("Node $phenotype_file $(length(HAS_LOOP ? LOOPS : STRENGTHS)) $(HAS_LOOP ? "loop " : "")strengths × $(length(DAMPINGS)) dampings (ΔE $(join(round.(DAMPINGS .* params.ΔE; digits = 2), ", "))) × ",
        "$N_TRIALS trials of $(round(Int, trial_ms / 1000)) s"); flush(stdout)
grid = fill(NaN, length(STATS), length(grid_points))
started = time()
for (g, point) in enumerate(grid_points)
    node = node_at(point)
    # the same random numbers everywhere, so that grid points differ only by their two values
    signals = monte_carlo_loop((; params = node), cfg["solver"]["dt"], buffer:(1000 / sampling_rate):(buffer + trial_ms),
                               (0.0, buffer + trial_ms), N_TRIALS; seed = 1)
    if all(isfinite, signals)
        stats = burst_stats(filter_output!(signals, sampling_rate), sampling_rate, burst_options)
        grid[:, g] = [middle(getproperty(stats, name)) for name in STATS]
    else
        println("  the simulation blew up at strength $(point.strength), ΔE × $(point.damping): left out")
    end
    if g == 1 || g % 10 == 0
        println("  $g of $(length(grid_points)), about $(ceil(Int, (time() - started) / g * (length(grid_points) - g) / 60)) min left"); flush(stdout)
    end
end

# --- the best grid point of each person ---
"""The weighted terms (statistics × points) of the median regions `target` at every point of `grid`."""
terms_at(grid, target, scale) = WEIGHTS .* abs.(grid .- target) ./ scale
"""Their sums, `Inf` where a statistic is missing."""
misfits(terms) = (sums = vec(sum(terms; dims = 1)); ifelse.(isfinite.(sums), sums, Inf))
as_fitted = findall(point -> point.damping == 1, grid_points)
no_input = findall(point -> !point.input, grid_points)
plain = only(intersect(as_fitted, no_input))
best_of(misfit, points) = points[argmin(misfit[points])]

rng = Xoshiro(1)
results = map(everyone) do person
    target = medians(person.regions)
    scale = [stat_scale(filter(isfinite, row), fitness_options.scale) for row in eachrow(person.regions)]
    all_terms = terms_at(grid, target, scale)
    misfit = misfits(all_terms)
    best = argmin(misfit)
    draws = [medians(person.regions[:, rand(rng, axes(person.regions, 2), size(person.regions, 2))]) for _ in 1:N_DRAWS]
    terms = all_terms[:, best]
    gate_terms = fill(NaN, length(STATS))
    if gate_grid !== nothing
        with_gates = terms_at(gate_grid, target, scale)
        gate_terms = with_gates[:, argmin(misfits(with_gates))]
    end
    (; person.name, person.duration, grid_points[best].strength, grid_points[best].damping,
       strength_alone = grid_points[best_of(misfit, as_fitted)].strength,
       no_input = misfit[plain], own_damping = misfit[best_of(misfit, no_input)], own_strength = misfit[best_of(misfit, as_fitted)],
       both = misfit[best], gate = sum(gate_terms),
       chance = mean(sum(WEIGHTS .* abs.(draw .- target) ./ scale) for draw in draws), worst = STATS[argmax(terms)], terms, gate_terms,
       above = grid[:, best] .> target)
end

const MISFITS = (:no_input, :own_damping, :own_strength, :both, :gate, :chance)
const MISFIT_TITLES = ("no input", "damping", "strength", "both", "gate", "chance")
println("\n", rpad("", 18), lpad("bursts", 8), lpad("strength", 10), lpad("ΔE ×", 9), "  |", join(lpad.(MISFIT_TITLES, 10)), "  worst term")
for (k, result) in enumerate(results)
    k == n_people + 1 && println("not in the fit's groups (they may be among the people above):")
    println(rpad(first(result.name, 17), 18), lpad(round(Int, result.duration), 8), lpad(result.strength, 10), lpad(result.damping, 9), "  |",
            join(lpad(fmt(result[name]; d = 2), 10) for name in MISFITS), "  ", short_stat(result.worst))
end
mine = results[1:n_people]
average(values) = fmt(mean(values); d = 2)
println("\nMean misfit of the $n_people people: ", join(("$title $(average(getproperty.(mine, name)))" for (title, name) in zip(MISFIT_TITLES, MISFITS)), ", "))
gate_grid === nothing || println("Better with thalamic input than with a gate: $(count(result -> result.both < result.gate, mine)) (both), ",
                              "$(count(result -> result.own_strength < result.gate, mine)) (strength alone) of $n_people")
println("\nWhat is left, by term (mean over the people):")
println(rpad("", 9), lpad("both", 8), lpad("node higher", 13), lpad("gate", 8))
for (k, name) in enumerate(STATS)
    println(rpad(short_stat(name), 9), lpad(average([result.terms[k] for result in mine]), 8), lpad("$(round(Int, 100 * mean(result.above[k] for result in mine)))%", 13),
            lpad(average([result.gate_terms[k] for result in mine]), 8))
end
println("\n$(HAS_LOOP ? "Loop strength" : "Strength") over the people: ", join(round.(quantile(getproperty.(mine, :strength), (0.1, 0.5, 0.9)); digits = 2), " / "), " (10%, median, 90%), as fitted ",
        params.cT == 0 ? "none" : HAS_LOOP ? fmt_slow_input(params) : join(fmt.(isempty(params.cTs) ? (params.cT,) : params.cTs), ", "))
println("Rank correlation of strength with burst duration: $(fmt(region_correlation(getproperty.(mine, :strength), getproperty.(mine, :duration)); d = 2))")
at_edge = count(result -> result.strength == maximum(point.strength for point in grid_points) || result.damping in extrema(DAMPINGS), mine)
at_edge > 0 && println("$at_edge of them are at the edge of the grid (strength $(maximum(point.strength for point in grid_points)), or ΔE × $(join(extrema(DAMPINGS), " or "))): theirs may lie beyond it")

# --- files ---
open(joinpath(out_dir, "people.csv"), "w") do io
    println(io, "name,in_groups,duration_ms,strength,damping,strength_alone,misfit_no_input,misfit_damping,misfit_strength,misfit_both,misfit_gate,misfit_chance,worst_term,",
            join(("term_$name" for name in STATS), ","))
    for (k, r) in enumerate(results)
        println(io, join([r.name; k <= n_people; r.duration; r.strength; r.damping; r.strength_alone; [r[name] for name in MISFITS]; r.worst; r.terms], ","))
    end
end
open(joinpath(out_dir, "grid.csv"), "w") do io
    println(io, join(["strength"; "damping"; "input"; string.(STATS)...], ","))
    foreach(g -> println(io, join([grid_points[g]...; grid[:, g]], ",")), eachindex(grid_points))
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
        points = findall(point -> point.damping == damping && (point.input || !HAS_LOOP), grid_points)
        lines!(axis, getproperty.(grid_points[points], :strength), grid[k, points]; color = colors[(s - 1) / (length(DAMPINGS) - 1)], linewidth = 2, label = "ΔE × $damping")
    end
    k == 1 && Legend(figure[cld(length(STATS), n_columns) + 1, 1:n_columns], axis; orientation = :horizontal, framevisible = false)
end
save(joinpath(out_dir, "thalamus_sweep.png"), figure; px_per_unit = 2)
println("\nSaved people.csv, grid.csv and thalamus_sweep.png in $out_dir")
