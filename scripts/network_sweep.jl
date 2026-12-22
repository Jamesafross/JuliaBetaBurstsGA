# Sweep the global coupling and the conduction velocity of the network.
#
#   julia -t auto scripts/network_sweep.jl [--section.key=value ...]
#
# For every combination of [sweep] global_coupling × conduction_velocity in
# config/network, simulates the network for [sweep] duration_ms (other settings
# as in config/network), computes its functional connectivity and records:
# mean AEC, how well the model AEC matches the MEG AEC and the structure,
# and, with [sweep] bursts = true, burst statistics, burst coincidence, how
# many regions are silent (burst rate under 0.2 per s, or none) and how the
# burst rate follows each region's total input weight (a strong correlation
# means the coupling is shifting regions by how well connected they are).
# With [sweep] num_trials > 1 each point is run that many times on different
# noise and the FC matrices are averaged (as the MEG's are over recordings)
# before they are compared, which averages out noise; the burst measures are
# averaged too, and aec_between_trials says how alike the trials' AECs are.
# The runs go in parallel on the Julia threads.
#
# Writes Network_data/sweep_<timestamp>/:
#   sweep_results.csv          one row per grid point
#   point_G<g>_v<v>.jld2       connectivity matrices of each point (and each trial's AEC)
#   <measure>.png              a map of each measure over the grid
#   fc_matrices.png            the beta AEC matrix of every point, on one colour scale
#   fc_matrices_own_scale.png  the same, each matrix on its own colour scale
#   network.toml               the settings used

include(joinpath(@__DIR__, "..", "src", "setup", "init_network.jl"))

config = network_config
sweep = config["sweep"]
base_params, phenotype_file = load_phenotype_parameters(project_path(config["model"]["phenotype"]))
connectome, weights = load_network_connectome(config)
params = regional_parameters(base_params, number_of_regions(connectome), heterogeneity_settings_from_config(config))
meg_fc = load_meg_connectivity(project_path(config["analysis"]["meg_fc"]))
options = analysis_options(config; bursts = sweep["bursts"])

couplings, velocities = sweep["global_coupling"], sweep["conduction_velocity"]
grid = [(g, v) for g in couplings for v in velocities]

sweep_dir = joinpath(network_data_dir, "sweep_" * Dates.format(now(), "yyyymmdd-HHMMSS"))
mkpath(sweep_dir)
open(io -> TOML.print(io, config; sorted = true), joinpath(sweep_dir, "network.toml"), "w")
println("Sweep of $(length(grid)) points ($(length(couplings)) couplings × $(length(velocities)) velocities), ",
        "$(sweep["num_trials"]) × $(sweep["duration_ms"] / 1000) s each, parameters from $phenotype_file")

"""Mean of the finite values of `values` (`NaN` if there are none)."""
function finite_mean(values)
    finite_values = filter(isfinite, values)
    return isempty(finite_values) ? NaN : mean(finite_values)
end

"""Total input weight of each region (row sums of the scaled weights)."""
const input_weight = vec(sum(weights; dims = 2))

"""Regions with a burst rate under 0.2 per second, or no rate at all (HMM collapsed or failed)."""
count_silent_regions(rates) = count(rate -> !isfinite(rate) || rate < 0.2, rates)

"""Correlation of the burst rate with the regions' total input weight (regions with a rate only)."""
function rate_vs_input_weight(rates)
    has_rate = isfinite.(rates)
    count(has_rate) > 2 || return NaN
    return cor(rates[has_rate], input_weight[has_rate])
end

"""
Simulate and analyse one trial of a grid point: the network with noise seed
[simulation] seed + trial - 1. Returns `nothing` if it blew up.
"""
function run_trial(global_coupling, conduction_velocity, trial)
    settings = network_settings_from_config(config; duration_ms = sweep["duration_ms"],
                                            global_coupling, conduction_velocity)
    output = simulate_network(params, connectome, settings; weights, seed = config["simulation"]["seed"] + trial - 1)
    all(isfinite, output) || return nothing
    return analyse_recording(output, settings.sampling_rate; options...)
end

"""
Row of results of a grid point from its trials: the measures of the FC
averaged over trials (as the MEG's is over recordings), and each burst
measure averaged over trials. Saves the averaged matrices.
"""
function summarise_grid_point(global_coupling, conduction_velocity, trials)
    row = Dict{String,Any}("global_coupling" => global_coupling, "conduction_velocity" => conduction_velocity,
                           "blew_up" => any(isnothing, trials))
    row["blew_up"] && return row
    trial_fcs = [trial.fc for trial in trials]
    fc = average_connectivity(trial_fcs)
    JLD2.jldsave(joinpath(sweep_dir, "point_G$(global_coupling)_v$(conduction_velocity).jld2");
                 fc = Dict(string(k) => v for (k, v) in pairs(fc)), global_coupling, conduction_velocity,
                 trial_aecs = [trial_fc.aec for trial_fc in trial_fcs])
    row["mean_aec"] = mean(upper_triangle(fc.aec))
    merge!(row, compare_with_meg(fc, meg_fc, weights))
    length(trials) > 1 && (row["aec_between_trials"] = similarity_between_trials([f.aec for f in trial_fcs]))
    if first(trials).burst_stats !== nothing
        trial_mean(measure) = finite_mean([measure(trial.burst_stats) for trial in trials])
        row["mean_burst_duration_ms"] = trial_mean(stats -> finite_mean(stats.duration))
        row["mean_burst_rate_per_s"] = trial_mean(stats -> finite_mean(stats.num_bursts))
        row["mean_burst_amplitude"] = trial_mean(stats -> finite_mean(stats.power))
        row["silent_regions"] = trial_mean(stats -> count_silent_regions(stats.num_bursts))
        row["rate_vs_input_weight"] = trial_mean(stats -> rate_vs_input_weight(stats.num_bursts))
        row["mean_burst_coincidence_ratio"] = finite_mean(upper_triangle(fc.burst_coincidence_ratio))
    end
    return row
end

num_trials = sweep["num_trials"]
runs = [(k, trial) for trial in 1:num_trials for k in eachindex(grid)]
trial_results = Matrix{Any}(undef, num_trials, length(grid))
progress = Progress(length(runs); desc = "Sweep ")
# one network run per thread (the threaded steps inside a run share the same threads)
Threads.@threads :dynamic for (k, trial) in runs
    trial_results[trial, k] = run_trial(grid[k]..., trial)
    next!(progress)
end
rows = [summarise_grid_point(grid[k]..., trial_results[:, k]) for k in eachindex(grid)]

columns = ["global_coupling", "conduction_velocity", "blew_up"]
measure_names = sort(unique(name for row in rows for name in keys(row) if !(name in columns)))
open(joinpath(sweep_dir, "sweep_results.csv"), "w") do io
    println(io, join([columns; measure_names], ","))
    for row in rows
        println(io, join((get(row, name, NaN) for name in [columns; measure_names]), ","))
    end
end

# a map of every measure that changes over the grid (the MEG-vs-structure
# similarity does not)
for name in filter(!startswith("meg_vs_"), measure_names)
    values = [get(rows[findfirst(r -> r["global_coupling"] == g && r["conduction_velocity"] == v, rows)], name, NaN)
              for g in couplings, v in velocities]
    plot_sweep(joinpath(sweep_dir, "$name.png"), couplings, velocities, Float64.(values); label = name)
end

plot_sweep_fc(sweep_dir, weights; meg = meg_fc === nothing ? nothing : meg_fc[:aec])

if any(startswith("model_vs_meg_aec"), measure_names)
    scored = filter(r -> isfinite(get(r, "model_vs_meg_aec", NaN)), rows)
    if !isempty(scored)
        best = scored[argmax([r["model_vs_meg_aec"] for r in scored])]
        println("Best match to the MEG AEC: global coupling $(best["global_coupling"]), ",
                "velocity $(best["conduction_velocity"]) m/s (r = $(round(best["model_vs_meg_aec"]; digits = 3)))")
    end
end
println("Saved to $sweep_dir")
