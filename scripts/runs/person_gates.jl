# Can one node be everyone, if only its gate differs from person to person?
#
#   bfit person_gates RUN [SUBJECTS]
#
# RUN is a fit with a gate (Search_groups, ...). Its node is kept as it is, and simulated once with every gate on a grid of
# depths and timescales. Then each person of bfit subject_bursts (SUBJECTS: the name of a folder in meg_data/subjects, needed only if there
# are several) gets the gate whose statistics are nearest to their median region's, with the run's own burst terms. The
# recordings of the usual MEG reference (meg_data/threshold), which a fit to groups has not seen, are matched too.
#
# For each person: depth and timescale (ms), each with the middle 80% of what it would be with other regions (drawn again
# from the person's own), and the misfit (sum of the weighted burst terms, lower is better):
#   no gate     at depth 0
#   one gate    with the gate that is best for all people together
#   own gate    with their own
#   chance      misfit of a perfect node, only because a person has few regions. Neighbouring regions are
#               alike, so the real one is larger. An own-gate misfit far above it: a gate is not enough for this person
#
# Saves RUN's folder/person_gates/: people.csv, grid.csv (the median statistics of every gate) and person_gates.png.

const LOG_NAME = "person_gates_log.txt"
include(joinpath(@__DIR__, "..", "..", "src", "setup", "init.jl"))
using CairoMakie

const DEPTHS = 0.05:0.05:0.5
const TIMESCALES = [200.0, 400.0, 800.0, 1500.0, 3000.0]
const N_TRIALS = 32
const N_DRAWS = 200

args = script_args()
isempty(args) && error("name a fit with a gate, e.g. bfit person_gates Search_groups")
run_dir = best_run_in(path_in_project(project_root, args[1]))
params, phenotype_file = load_phenotype_parameters(run_dir)
source = subjects_dir(project_root, get(args, 2, ""))
out_dir = mkpath(joinpath(run_dir, "person_gates"))
const STATS = fitness_options.stats
const WEIGHTS = collect(fitness_options.weights)

# --- the people: a table of statistics × regions each ---
"""Name and statistics × regions of every recording in a reference folder."""
function people_in(folder)
    tables = [Float64.(readdlm(joinpath(folder, "real_data_$(stat_suffix(name)).txt"))) for name in STATS]
    names = first.(splitext.(filter(!isempty, strip.(readlines(joinpath(folder, "real_data_files.txt"))))))
    durations = Float64.(readdlm(joinpath(folder, "real_data_$(stat_suffix(:duration)).txt")))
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
scales = [[stat_scale(filter(isfinite, row), fitness_options.scale) for row in eachrow(person.regions)] for person in everyone]

# --- the node with every gate ---
gates = [(0.0, 500.0); [(depth, timescale) for depth in DEPTHS for timescale in TIMESCALES]]
buffer, trial_ms = cfg["solver"]["buffer_period"], cfg["solver"]["trial_duration_ms"]
println("Node $phenotype_file, $(length(gates)) gates × $N_TRIALS trials of $(round(Int, trial_ms / 1000)) s"); flush(stdout)
grid = fill(NaN, length(STATS), length(gates))
started = time()
for (g, (depth, timescale)) in enumerate(gates)
    node = MassModelParameters(params; dG = depth, τG = timescale, gates = ())
    # the same noise for every gate, so that they differ only by the gate
    signals = monte_carlo_loop((; params = node), cfg["solver"]["dt"], buffer:(1000 / sampling_rate):(buffer + trial_ms),
                               (0.0, buffer + trial_ms), N_TRIALS; seed = 1)
    all(isfinite, signals) || error("the simulation blew up at gate depth $depth, $timescale ms")
    stats = burst_stats(filter_output!(signals, sampling_rate), sampling_rate, burst_options)
    grid[:, g] = [middle(getproperty(stats, name)) for name in STATS]
    if g == 1 || g % 10 == 0
        left = (time() - started) / g * (length(gates) - g)
        println("  $g of $(length(gates)), about $(ceil(Int, left / 60)) min left"); flush(stdout)
    end
end

# --- the best gate of each person ---
"""The misfit of the median regions `target` to every gate."""
misfits(target, scale) = vec(sum(WEIGHTS .* abs.(grid .- target) ./ scale; dims = 1))
rng = Xoshiro(1)
own_misfits = [misfits(medians(person.regions), scale) for (person, scale) in zip(everyone, scales)]
shared = argmin(sum(own_misfits[1:n_people]))
results = map(everyone, scales, own_misfits) do person, scale, misfit
    target = medians(person.regions)
    best = argmin(misfit)
    draws = [medians(person.regions[:, rand(rng, axes(person.regions, 2), size(person.regions, 2))]) for _ in 1:N_DRAWS]
    drawn_gates = [gates[argmin(misfits(draw, scale))] for draw in draws]
    range80(values) = Tuple(quantile(values, (0.1, 0.9)))
    (; person.name, duration = person.duration, depth = gates[best][1], timescale = gates[best][2],
       depth_range = range80(first.(drawn_gates)), timescale_range = range80(last.(drawn_gates)),
       no_gate = misfit[1], one_gate = misfit[shared], own_gate = misfit[best],
       chance = mean(sum(WEIGHTS .* abs.(draw .- target) ./ scale) for draw in draws),
       worst = STATS[argmax(WEIGHTS .* abs.(grid[:, best] .- target) ./ scale)])
end

timescale_text(result) = result.depth == 0 ? "-" : "$(round(Int, result.timescale))"
range_text(low_high; digits) = join(digits == 0 ? round.(Int, low_high) : round.(low_high; digits), "-")
println("\n", rpad("", 18), lpad("bursts", 8), lpad("depth", 7), lpad("(80%)", 12), lpad("timescale", 11), lpad("(80%)", 12),
        lpad("no gate", 9), lpad("one gate", 10), lpad("own gate", 10), lpad("chance", 8), "  worst term")
for (k, result) in enumerate(results)
    k == n_people + 1 && println("not in the fit's groups (they may be among the people above):")
    println(rpad(first(result.name, 17), 18), lpad(round(Int, result.duration), 8), lpad(result.depth, 7), lpad(range_text(result.depth_range; digits = 2), 12),
            lpad(timescale_text(result), 11), lpad(range_text(result.timescale_range; digits = 0), 12),
            join(lpad(fmt(value; d = 2), width) for (value, width) in zip((result.no_gate, result.one_gate, result.own_gate, result.chance), (9, 10, 10, 8))),
            "  ", short_stat(result.worst))
end
mine = results[1:n_people]
average(field) = fmt(mean(getproperty(result, field) for result in mine); d = 2)
println("\nMean misfit of the $n_people people: no gate $(average(:no_gate)), one gate for all (depth $(gates[shared][1]), ",
        "$(round(Int, gates[shared][2])) ms) $(average(:one_gate)), own gate $(average(:own_gate)), chance $(average(:chance))")
println("Depth over the people: ", join(round.(quantile(getproperty.(mine, :depth), (0.1, 0.5, 0.9)); digits = 2), " / "), " (10%, median, 90%); ",
        "rank correlation with burst duration $(fmt(region_correlation(getproperty.(mine, :depth), getproperty.(mine, :duration)); d = 2))")
at_edge = count(result -> result.depth == last(DEPTHS), mine)
at_edge > 0 && println("$at_edge of them are at the largest depth of the grid, $(last(DEPTHS)): theirs may be larger")

# --- files ---
open(joinpath(out_dir, "people.csv"), "w") do io
    println(io, "name,in_groups,duration_ms,depth,depth_10,depth_90,timescale_ms,timescale_10,timescale_90,misfit_no_gate,misfit_one_gate,misfit_own_gate,misfit_chance,worst_term")
    for (k, r) in enumerate(results)
        println(io, join([r.name; k <= n_people; r.duration; r.depth; r.depth_range...; r.timescale; r.timescale_range...;
                          r.no_gate; r.one_gate; r.own_gate; r.chance; r.worst], ","))
    end
end
open(joinpath(out_dir, "grid.csv"), "w") do io
    println(io, join(["depth"; "timescale_ms"; string.(STATS)...], ","))
    foreach(g -> println(io, join([gates[g]...; grid[:, g]], ",")), eachindex(gates))
end

figure = Figure(size = (1400, 480), fontsize = 14)
panels = [("Gate depth", "mean burst duration (ms)", "gate depth", :duration, :depth, identity),
          ("Gate timescale (people with a gate)", "mean burst duration (ms)", "gate timescale (ms)", :duration, :timescale, log10),
          ("What is left with their own gate", "misfit by chance", "misfit with own gate", :chance, :own_gate, identity)]
for (column, (title, xlabel, ylabel, x, y, yscale)) in enumerate(panels)
    axis = Axis(figure[1, column]; title, titlealign = :left, titlefont = :regular, xlabel, ylabel, yscale, topspinevisible = false,
                rightspinevisible = false, xgridcolor = (:black, 0.06), ygridcolor = (:black, 0.06), xautolimitmargin = (0.08, 0.08), yautolimitmargin = (0.1, 0.12))
    y === :timescale && (axis.yticks = TIMESCALES)
    y === :own_gate && ablines!(axis, 0, 1; color = (:black, 0.3), linewidth = 1)
    for (chosen, color, marker, size, label) in ((mine, ("#2a78d6", 0.75), :circle, 10, "people of $(basename(source))"),
                                                 (results[(n_people + 1):end], "#eb6834", :diamond, 14, "recordings in meg_data/$(basename(usual))"))
        shown = y === :timescale ? filter(result -> result.depth > 0, chosen) : chosen
        isempty(shown) && continue
        points = [Point2f(getproperty(result, x), getproperty(result, y)) for result in shown]
        scatter!(axis, points; color, marker, markersize = size, strokecolor = :white, strokewidth = 1, label)
        marker === :diamond && text!(axis, points; text = [first(result.name, 4) for result in shown], offset = (0, 9), align = (:center, :bottom),
                                     fontsize = 12, color = "#52514e")
    end
    column == 1 && Legend(figure[2, 1:3], axis; orientation = :horizontal, framevisible = false)
end
save(joinpath(out_dir, "person_gates.png"), figure; px_per_unit = 2)
println("\nSaved people.csv, grid.csv and person_gates.png in $out_dir")
