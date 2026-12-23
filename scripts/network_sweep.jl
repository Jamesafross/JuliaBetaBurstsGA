# Sweep the global coupling and the conduction velocity of the network.
#
#   julia -t auto scripts/network_sweep.jl [--section.key=value ...]
#
# The couplings and velocities can be ranges, first...last:how many, or lists (in quotes):
#   --sweep.conduction_velocity=7.5...9:3 "--sweep.global_coupling=[1.0,1.5,3.0]"   # 7.5, 8.25, 9 m/s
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
# mean_rE_hz and rE_spread_hz are the mean and the standard deviation over
# regions of the excitatory rate: the spread shows how far the coupling pulls
# regions apart.
# With --inhibitory_plasticity.enabled=true every point first learns each
# region's excitatory drive η_0E (inhibitory_plasticity.rule=excitability) or
# I→E strength κSEI (rule=inhibition) in a burn-in, once for all its trials,
# and then runs with it frozen (see src/network/network_plasticity.jl). For
# the tuned parameter, the columns min_, mean_ and max_ (over regions) and
# _drift (over 0.01: not settled, use a longer burn-in) describe the result.
# The runs go in parallel on the Julia threads.
#
# Writes Network_data/sweep_<timestamp>/:
#   sweep_results.csv          one row per grid point
#   point_G<g>_v<v>.jld2       connectivity matrices of each point (and each trial's AEC,
#                              and with plasticity the learned values and their course)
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
meg_fc = load_meg_connectivity(project_path(config["analysis"]["meg_fc"]), config["analysis"];
                               burst_method = burst_options.method)
options = analysis_options(config; bursts = sweep["bursts"])
plasticity = plasticity_from_config(config)

couplings, velocities = sweep["global_coupling"], sweep["conduction_velocity"]
grid = [(g, v) for g in couplings for v in velocities]

sweep_dir = joinpath(network_data_dir, "sweep_" * Dates.format(now(), "yyyymmdd-HHMMSS"))
mkpath(sweep_dir)
open(io -> TOML.print(io, config; sorted = true), joinpath(sweep_dir, "network.toml"), "w")
println("Sweep of $(length(grid)) points ($(length(couplings)) couplings × $(length(velocities)) velocities), ",
        "$(sweep["num_trials"]) × $(sweep["duration_ms"] / 1000) s each, parameters from $phenotype_file")
println("  global coupling $(join(couplings, ", "))  ·  conduction velocity $(join(velocities, ", ")) m/s")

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

"""The simulation settings of a grid point."""
point_settings(global_coupling, conduction_velocity) =
    network_settings_from_config(config; duration_ms = sweep["duration_ms"], global_coupling, conduction_velocity)

"""
Simulate and analyse one trial of a grid point: the network with parameters
`point_params`, starting where the burn-in of `learned` ended (at rest
without plasticity), and noise seed [simulation] seed + trial - 1. Returns
`nothing` if it blew up.
"""
function run_trial(point_params, learned, global_coupling, conduction_velocity, trial)
    settings = point_settings(global_coupling, conduction_velocity)
    mean_rate_E = zeros(number_of_regions(connectome))
    output = simulate_network(point_params, connectome, settings; weights, mean_rate_E,
                              start_states = start_states_after(learned),
                              seed = config["simulation"]["seed"] + trial - 1)
    all(isfinite, output) || return nothing
    return (; analyse_recording(output, settings.sampling_rate; options...)..., mean_rate_E)
end

"""
Row of results of a grid point from its trials: the measures of the FC
averaged over trials (as the MEG's is over recordings), and each burst
measure averaged over trials. Saves the averaged matrices. `learned` is what
the plasticity learned (`nothing` when off).
"""
function summarise_grid_point(global_coupling, conduction_velocity, trials, learned)
    row = Dict{String,Any}("global_coupling" => global_coupling, "conduction_velocity" => conduction_velocity,
                           "blew_up" => any(isnothing, trials))
    row["blew_up"] && return row
    trial_fcs = [trial.fc for trial in trials]
    fc = average_connectivity(trial_fcs)
    JLD2.jldsave(joinpath(sweep_dir, "point_G$(global_coupling)_v$(conduction_velocity).jld2");
                 fc = Dict(string(k) => v for (k, v) in pairs(fc)), global_coupling, conduction_velocity,
                 trial_aecs = [trial_fc.aec for trial_fc in trial_fcs],
                 (learned === nothing ? (;) : (; learned_parameter = string(learned.name), learned_values = learned.values,
                                               learned_history = learned.history,
                                               target_rate_E = learned.target_rate))...)
    region_rates_hz = 1000 .* mean([trial.mean_rate_E for trial in trials])
    row["mean_rE_hz"], row["rE_spread_hz"] = mean(region_rates_hz), std(region_rates_hz)
    if learned !== nothing
        name = learned.name
        row["min_$name"], row["max_$name"] = extrema(learned.values)
        row["mean_$name"] = mean(learned.values)
        row["$(name)_drift"] = remaining_drift(learned)
        any(trial -> left_working_point(trial.mean_rate_E, learned), trials) &&
            println("  G $global_coupling, $conduction_velocity m/s: WARNING, with the learned values frozen the rates ",
                    "did not stay at the target (mean rE $(round(row["mean_rE_hz"]; digits = 1)) Hz)")
    end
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

# with plasticity, first learn each point's regional values (without it, this
# returns the same parameters for every point at once)
if plasticity.enabled
    if plasticity.target_rate === nothing       # the same uncoupled rate for every point
        target_rate = uncoupled_excitatory_rate(base_params, point_settings(0.0, Inf))
        plasticity = HomeostaticPlasticity(; plasticity.enabled, plasticity.rule, plasticity.learning_rate,
                                          plasticity.burn_in_ms, target_rate)
    end
    println("Plasticity: learning $(PLASTICITY_RULES[plasticity.rule].parameter) for each point ($(plasticity.burn_in_ms / 1000) s burn-in, ",
            "target rE $(round(1000 * plasticity.target_rate; digits = 2)) Hz)")
end
point_params, point_learned = Vector{Any}(undef, length(grid)), Vector{Any}(undef, length(grid))
Threads.@threads :dynamic for k in eachindex(grid)
    point_params[k], point_learned[k] = apply_homeostatic_plasticity(
        params, base_params, connectome, point_settings(grid[k]...), plasticity;
        weights, seed = config["simulation"]["seed"])
end
for (k, (g, v)) in enumerate(grid)
    point_learned[k] === nothing || println("  G $g, $v m/s: ", describe_learned_parameter(point_learned[k]))
end

num_trials = sweep["num_trials"]
runs = [(k, trial) for trial in 1:num_trials for k in eachindex(grid)]
trial_results = Matrix{Any}(undef, num_trials, length(grid))
progress = Progress(length(runs); desc = "Sweep ")
# one network run per thread (the threaded steps inside a run share the same threads)
Threads.@threads :dynamic for (k, trial) in runs
    trial_results[trial, k] = run_trial(point_params[k], point_learned[k], grid[k]..., trial)
    next!(progress)
end
rows = [summarise_grid_point(grid[k]..., trial_results[:, k], point_learned[k]) for k in eachindex(grid)]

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
        println(describe_meg_ceiling(load_meg_recording_aecs(project_path(config["analysis"]["meg_fc"]))))
    end
end
println("Saved to $sweep_dir")
