# How low can a run's fitness go? Compares what it has reached with what noise alone costs.
#
#   bfit fitness_floor RUN [DATA_DIR]
#
# RUN is a fit that is finished or running (Search_gate, CMAES_x, GA_data, ...); its own fitness settings are used, so
# also its regions and recordings. DATA_DIR has the raw MEG (default meg_data/raw_data). Nothing is simulated.
# All rows are terms of the fitness, with their weights, lower is better:
#
#   the fit now     its node (CMA-ES: the distribution mean), mean over the last 5 generations. The terms without a
#                   MEG counterpart (firing rates, ...) are listed below the table
#   perfect node    a node whose typical trial is exactly the MEG's, with the spread between trials that the
#                   fit's node has: what is left is only the luck of a finite number of trials. ± is the SD
#                   of the total from one score to the next
#   MEG halves      the second half of each recording in the model's place, against its first half (and the other way
#                   round), in the same regions. A half is noisier than the whole recording that the
#                   fit is compared with, so the target itself is only known to about half of this
#   other person    one recording in the model's place, against another
#
# A term of the fit well above both "perfect node" and "MEG halves" is a real misfit, not noise.

const LOG_NAME = "fitness_floor_log.txt"
include(joinpath(@__DIR__, "..", "..", "src", "setup", "init.jl"))

const N_GENERATIONS = 5
const N_DRAWS = 2000

args = script_args()
isempty(args) && error("name a run, e.g. bfit fitness_floor Search_gate")
isempty(cfg["fitness"]["reference"]) || error("this run was fitted to meg_data/$(cfg["fitness"]["reference"]), not to single recordings; for groups of people use bfit person_gates")
run_dir = best_run_in(path_in_project(project_root, args[1]))
raw_dir = abspath(get(args, 2, joinpath(project_root, "meg_data", "raw_data")))
finished = finished_generations(run_dir)
isempty(finished) && error("no finished generation in $run_dir")

meg = meg_reference(meg_data_dir; fitness_options...)
n_parts = size(meg.values, 2)                    # recordings that are scored one by one (1 if they are pooled)
trials_of(values, part) = filter(isfinite, values[part:n_parts:end])

"""The weighted terms of the burst statistics, `values_of(k, part)` being the model's values of statistic `k`, averaged over the parts."""
burst_terms(values_of) =
    [mean(meg.weights[k] * stat_distance(meg.values[k, part], values_of(k, part), meg.match) / meg.divisors[k, part] for part in 1:n_parts)
     for k in eachindex(meg.stats)]

# the fit now
folders = [dirname(node_of_generation(run_dir, generation)) for generation in last(finished, N_GENERATIONS)]
fit_terms = [fitness_terms(meg_data_dir, folder; fitness_options...) for folder in folders]
n_stats = length(meg.stats)
now_terms = [mean(terms[k] for terms in fit_terms) for k in 1:n_stats]

# a perfect node: the fit's trials, moved so that their median is the MEG's
saved(folder, name) = vec(Float64.(readdlm(joinpath(folder, "pop_current_$(stat_suffix(name)).txt"))))
trial_values = [[saved(folder, name) for name in meg.stats] for folder in folders]
n_trials = minimum(length(first(values)) for values in trial_values)
"""The trials of one part (rows) and their distances from the node's median (columns: statistics), over the last generations."""
function trial_deviations(part)
    rows = map(trial_values) do values
        table = reduce(hcat, [column[part:n_parts:end] for column in values])
        table = table[vec(all(isfinite, table; dims = 2)), :]
        table .- median(table; dims = 1)
    end
    return reduce(vcat, rows)
end
const DEVIATIONS = [trial_deviations(part) for part in 1:n_parts]
function perfect_node(n_per_part, rng = Xoshiro(1))
    draws = map(1:N_DRAWS) do _
        chosen = [rand(rng, axes(table, 1), n_per_part) for table in DEVIATIONS]      # whole trials: their statistics go together
        burst_terms((k, part) -> median(meg.values[k, part]) .+ DEVIATIONS[part][chosen[part], k])
    end
    return mean(draws), std(sum.(draws))
end

# the MEG against itself
files = meg_files(raw_dir)
durations = readdlm(joinpath(meg_data_dir, "real_data_$(stat_suffix(:duration)).txt"))
length(files) == size(durations, 1) || error("$raw_dir has $(length(files)) recordings, but the MEG reference $(size(durations, 1))")
regions_of(row) = fitness_options.regions === :long ? findall(>(fitness_options.long_burst_ms), durations[row, :]) : collect(axes(durations, 2))
rows_of(part) = n_parts > 1 ? [part] : fitness_options.recording == 0 ? collect(eachindex(files)) : [fitness_options.recording]
varname = isempty(cfg["meg"]["variable"]) ? nothing : cfg["meg"]["variable"]
"""Burst statistics of the two halves of a recording, in the regions the fit is compared with."""
function halves(row)
    data = load_meg_matrix(files[row]; varname)[regions_of(row), :]
    middle = size(data, 2) ÷ 2
    return [burst_stats(data[:, samples], cfg["meg"]["sampling_rate"], burst_options) for samples in (1:middle, (middle + 1):(2middle))]
end
println("Measuring the halves of $(length(files)) recordings ..."); flush(stdout)
used_rows = sort(unique(reduce(vcat, rows_of.(1:n_parts))))
half_stats = Dict(row => halves(row) for row in used_rows)
half_values(name, part, half) = filter(isfinite, reduce(vcat, [getproperty(half_stats[row][half], name) for row in rows_of(part)]))
half_terms = [mean(meg.weights[k] * stat_distance(half_values(name, part, a), half_values(name, part, 3 - a), meg.match) / meg.divisors[k, part]
                   for part in 1:n_parts, a in 1:2) for (k, name) in enumerate(meg.stats)]
whole(name) = readdlm(joinpath(meg_data_dir, "real_data_$(stat_suffix(name)).txt"))
person_terms = [begin
    table = whole(name)
    values(row) = filter(isfinite, Float64.(table[row, regions_of(row)]))
    part_of(row) = n_parts > 1 ? row : 1
    mean([meg.weights[k] * stat_distance(values(a), values(b), meg.match) / meg.divisors[k, part_of(a)]
          for a in used_rows for b in eachindex(files) if a != b])
end for (k, name) in enumerate(meg.stats)]

short_name(name) = replace(string(name), "duration" => "dur", "num_bursts" => "rate", "power" => "amp", "beta_spread" => "spread",
                           "similarity_" => "sim ", "_excess" => " exc")
print_row(label, terms; plus = "") = println(rpad(label, 30), lpad(fmt(sum(terms); d = 2), 6), rpad(plus, 7), join(lpad(fmt(term; d = 2), 10) for term in terms))
println("\n$(relpath(run_dir, project_root)), generations $(join(extrema(last(finished, N_GENERATIONS)), "-")), $n_trials trials",
        n_parts > 1 ? " ($(n_trials ÷ n_parts) per recording)" : "", "\n")
println(rpad("", 30), lpad("total", 6), " "^7, join(lpad(short_name(name), 10) for name in meg.stats))
print_row("the fit now", now_terms; plus = " ±" * fmt(std(sum(collect(terms)[1:n_stats]) for terms in fit_terms); d = 2))
for factor in (1, 3, 9)
    terms, spread = perfect_node(max(1, factor * n_trials ÷ n_parts))
    print_row("perfect node, $(factor * n_trials) trials", terms; plus = " ±" * fmt(spread; d = 2))
end
print_row("MEG halves", half_terms)
length(files) > 1 && print_row("other person", person_terms)
others = keys(first(fit_terms))[(n_stats + 1):end]
isempty(others) || println("\nThe fit's other terms, which the MEG has not: ",
                           join(["$name $(fmt(mean(terms[name] for terms in fit_terms); d = 2))" for name in others], ", "))
