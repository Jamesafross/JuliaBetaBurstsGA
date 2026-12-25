# FC of the network at one coupling and velocity, with slightly different regions.
#
#   ./run scripts/node_differences.jl [--section.key=value ...]
#
# Normally every region has the same fitted parameters. Here one of them
# ([node_differences] parameter) is a little different in each region:
#
#   value in region i = fitted value + spread × GA range × z_i,   z_i ~ N(0, 1)
#
# This is run for every size in [node_differences] spread, each with
# num_patterns random patterns z. The coupling and velocity are those of
# [coupling]; the run length, trials and bursts those of [sweep].
#
# How to read it: each pattern is run on its own noise, also at spread 0,
# where all regions are the same. So the rows at spread 0 show how much the FC
# changes by chance, and a real effect of the differences has to be larger
# than that. If only one pattern does well, it is that pattern and not the
# differences as such.
#
# Writes Network_data/node_differences_<timestamp>/:
#   results.csv                one row per spread and pattern
#   spread<s>_pattern<p>.jld2  connectivity matrices and each region's parameter value
#   fc_matrices.png            beta AEC: one column per spread, one row per pattern
#   fc_matrices_own_scale.png  the same, each matrix on its own colour scale
#   <measure>.png              a map of each measure
#   network.toml               the settings used
#   start_phenotype.txt        the phenotype file the run started from (start_phenotype.json is a copy of it)

include(joinpath(@__DIR__, "..", "src", "setup", "init_network.jl"))

config = network_config
sweep, differences = config["sweep"], config["node_differences"]
is_heterogeneous(heterogeneity_settings_from_config(config)) &&
    error("this script sets the regional differences itself: use [node_differences], and leave [heterogeneity] off")
base_params, phenotype_file = load_phenotype_parameters(project_path(config["model"]["phenotype"]))
connectome, weights = load_network_connectome(config)
meg_fc = load_meg_connectivity(project_path(config["analysis"]["meg_fc"]), config["analysis"];
                               burst_method = burst_options.method)
fc_measure = Symbol(config["analysis"]["fc_measure"])
options = analysis_options(config; bursts = sweep["bursts"])
plasticity = plasticity_from_config(config)
settings = network_settings_from_config(config; duration_ms = sweep["duration_ms"])

parameter = Symbol(differences["parameter"])
spreads, patterns = differences["spread"], 1:differences["num_patterns"]
num_trials, first_seed = sweep["num_trials"], config["simulation"]["seed"]
grid = [(spread, pattern) for spread in spreads for pattern in patterns]

output_dir = joinpath(network_data_dir, "node_differences_" * Dates.format(now(), "yyyymmdd-HHMMSS"))
mkpath(output_dir)
open(io -> TOML.print(io, config; sorted = true), joinpath(output_dir, "network.toml"), "w")
save_start_phenotype(output_dir, phenotype_file)
println("Regions with different $parameter (fitted value $(round(getfield(base_params, parameter); sigdigits = 4))) at ",
        "global coupling $(config["coupling"]["global_coupling"]), $(config["coupling"]["conduction_velocity"]) m/s")
println("  spread $(join(spreads, ", ")) of its GA range × $(length(patterns)) patterns, ",
        "$num_trials × $(sweep["duration_ms"] / 1000) s each, parameters from $phenotype_file")
plasticity.enabled && plasticity.rule == "excitability" && parameter == :η_0E &&
    println("  WARNING: the excitability rule tunes η_0E itself, so it will undo these differences")

"""Each region's parameters for one size and pattern of the differences."""
function parameters_with_differences(spread, pattern)
    heterogeneity = HeterogeneitySettings(spread_parameters = [parameter], spread = [spread], seed = pattern)
    return regional_parameters(base_params, number_of_regions(connectome), heterogeneity)
end

"""Simulate and analyse one run with noise `seed`; `nothing` if it blew up."""
function run_trial(params, learned, seed)
    output = simulate_network(params, connectome, settings; weights, seed, start_states = start_states_after(learned))
    all(isfinite, output) || return nothing
    return analyse_recording(output, settings.sampling_rate; options...)
end

"""
Row of results for one size and pattern: the measures of the FC averaged over
trials, and the burst measures averaged over trials. Saves the matrices.
"""
function summarise_point(spread, pattern, params, trials)
    row = Dict{String,Any}("spread" => spread, "pattern" => pattern, "blew_up" => any(isnothing, trials))
    row["blew_up"] && return row
    fc = average_connectivity([trial.fc for trial in trials])
    JLD2.jldsave(joinpath(output_dir, "spread$(spread)_pattern$(pattern).jld2");
                 fc = Dict(string(name) => matrix for (name, matrix) in pairs(fc)), spread, pattern,
                 parameter = string(parameter), regional_values = [getfield(p, parameter) for p in params])
    for measure in Symbol.(keys(FC_MEASURE_NAMES))
        row["mean_$measure"] = mean(upper_triangle(fc[measure]))
    end
    merge!(row, compare_with_meg(fc, meg_fc, weights))
    if first(trials).burst_stats !== nothing
        trial_mean(measure) = finite_mean([measure(trial.burst_stats) for trial in trials])
        row["mean_burst_duration_ms"] = trial_mean(stats -> finite_mean(stats.duration))
        row["mean_burst_rate_per_s"] = trial_mean(stats -> finite_mean(stats.num_bursts))
        row["mean_burst_amplitude"] = trial_mean(stats -> finite_mean(stats.power))
        row["silent_regions"] = trial_mean(stats -> count_silent_regions(stats.num_bursts))
    end
    return row
end

# with plasticity on, each network first learns its regional values (off: nothing happens here)
point_params, point_learned = Vector{Any}(undef, length(grid)), Vector{Any}(undef, length(grid))
Threads.@threads :dynamic for k in eachindex(grid)
    point_params[k], point_learned[k] = apply_homeostatic_plasticity(
        parameters_with_differences(grid[k]...), base_params, connectome, settings, plasticity;
        weights, seed = first_seed)
end

runs = [(k, trial) for trial in 1:num_trials for k in eachindex(grid)]
trial_results = Matrix{Any}(undef, num_trials, length(grid))
progress = Progress(length(runs); desc = "Networks ")
Threads.@threads :dynamic for (k, trial) in runs
    pattern = grid[k][2]
    seed = first_seed + (pattern - 1) * num_trials + trial - 1      # other noise for each pattern, the same for each spread
    trial_results[trial, k] = run_trial(point_params[k], point_learned[k], seed)
    next!(progress)
end
rows = [summarise_point(grid[k]..., point_params[k], trial_results[:, k]) for k in eachindex(grid)]

columns = ["spread", "pattern", "blew_up"]
measure_names = sort(unique(name for row in rows for name in keys(row) if !(name in columns)))
open(joinpath(output_dir, "results.csv"), "w") do io
    println(io, join([columns; measure_names], ","))
    for row in rows
        println(io, join((get(row, name, NaN) for name in [columns; measure_names]), ","))
    end
end

# figures: spreads along x, patterns along y
for name in filter(!startswith("meg_vs_"), measure_names)
    values = [Float64(get(rows[findfirst(==((spread, pattern)), grid)], name, NaN)) for spread in spreads, pattern in patterns]
    plot_sweep(joinpath(output_dir, "$name.png"), spreads, patterns, values;
               label = name, xlabel = "spread of $parameter (fraction of its GA range)", ylabel = "pattern")
end
matrices = Dict(point => JLD2.load(joinpath(output_dir, "spread$(point[1])_pattern$(point[2]).jld2"), "fc")[string(fc_measure)]
                for (point, row) in zip(grid, rows) if !row["blew_up"])
meg = meg_matrix(meg_fc, fc_measure)
meg !== nothing && size(meg) != size(weights) && (meg = nothing)
if !isempty(matrices)
    for (file, shared_scale) in (("fc_matrices.png", true), ("fc_matrices_own_scale.png", false))
        plot_sweep_matrices(joinpath(output_dir, file), spreads, patterns, matrices, weights; meg, shared_scale,
                            label = FC_MEASURE_NAMES[string(fc_measure)],
                            point_name = (spread, pattern) -> "spread $spread, pattern $pattern")
    end
end

# the mean and range over patterns, to compare the sizes with the chance changes at spread 0
for name in filter(in(("model_vs_structure_$fc_measure", "model_vs_meg_$fc_measure")), measure_names)
    println("$name: mean over patterns (lowest to highest)")
    for spread in spreads
        values = filter(isfinite, [get(row, name, NaN) for row in rows if row["spread"] == spread])
        isempty(values) && continue
        average, low, high = round.((mean(values), minimum(values), maximum(values)); digits = 2)
        println("  spread $spread: $average ($low to $high)")
    end
end
println("Saved to $output_dir")
