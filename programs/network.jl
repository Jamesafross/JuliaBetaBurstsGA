# Run the GA-fitted model as a 78-region network and analyse its functional
# connectivity.
#
#   julia -t auto programs/network.jl [--section.key=value ...]
#
# Settings are in config/network, e.g.
#   julia -t auto programs/network.jl --model.phenotype=GA_data/generations/Gen40 --coupling.global_coupling=2
#
# Writes Network_data/run_<timestamp>/:
#   simulation.jld2            regions × time output, labels, parameters
#   connectivity.jld2          AEC and burst-coincidence matrices (and the MEG ones if available)
#   burst_stats.csv            per-region burst duration, amplitude, rate, interval, fraction bursting
#   learned_parameter.csv      each region's learned η_0E or κSEI (with --inhibitory_plasticity.enabled=true)
#   summary.txt                settings and how well the model FC matches the MEG and the structure
#   connectivity.png           structure, model and MEG connectivity side by side
#   network.toml               the settings used

include(joinpath(@__DIR__, "..", "src", "setup", "init_network.jl"))

config = network_config
base_params, phenotype_file = load_phenotype_parameters(project_path(config["model"]["phenotype"]))
connectome, weights = load_network_connectome(config)
n_regions = number_of_regions(connectome)
heterogeneity = heterogeneity_settings_from_config(config)
params = regional_parameters(base_params, n_regions, heterogeneity)
settings = network_settings_from_config(config)

run_dir = joinpath(network_data_dir, "run_" * Dates.format(now(), "yyyymmdd-HHMMSS"))
mkpath(run_dir)
open(io -> TOML.print(io, config; sorted = true), joinpath(run_dir, "network.toml"), "w")

println("Network of $n_regions regions, parameters from $phenotype_file")
println("  global coupling $(settings.global_coupling), conduction velocity $(settings.conduction_velocity) m/s, " *
        "$(settings.duration_ms / 1000) s simulated")
if is_heterogeneous(heterogeneity)
    println("  regional heterogeneity: random spread of $(heterogeneity.spread_parameters) = $(heterogeneity.spread), ",
            "map scaling of $(heterogeneity.map_parameters) = $(heterogeneity.map_scaling)",
            isempty(heterogeneity.region_file) ? "" : ", each region's own values from $(heterogeneity.region_file)")
end

seed = config["simulation"]["seed"]
params, learned_parameter = apply_homeostatic_plasticity(params, base_params, connectome, settings,
                                                         plasticity_from_config(config); weights, seed)
if learned_parameter !== nothing
    println("  ", describe_learned_parameter(learned_parameter))
    save_learned_parameter(joinpath(run_dir, "learned_parameter.csv"), learned_parameter, connectome.labels)
end

mean_rate_E = zeros(n_regions)
simulation_time = @elapsed output = simulate_network(params, connectome, settings; weights, seed, mean_rate_E,
                                                     start_states = start_states_after(learned_parameter))
println("  simulated in $(round(simulation_time / 60; digits = 1)) min")
JLD2.jldsave(joinpath(run_dir, "simulation.jld2"); output, labels = connectome.labels,
             sampling_rate = settings.sampling_rate, params, phenotype_file)
all(isfinite, output) || error("the simulation blew up (non-finite values); try a weaker global coupling")
learned_parameter !== nothing && left_working_point(mean_rate_E, learned_parameter) &&
    println("  WARNING: with the learned values frozen, the rates did not stay at the target (see mean rE below)")

analysis_time = @elapsed result = analyse_recording(output, settings.sampling_rate; analysis_options(config)...)
println("  analysed in $(round(analysis_time / 60; digits = 1)) min")

meg_fc = load_meg_connectivity(project_path(config["analysis"]["meg_fc"]), config["analysis"];
                               burst_method = burst_options.method)
comparison = compare_with_meg(result.fc, meg_fc, weights)
JLD2.jldsave(joinpath(run_dir, "connectivity.jld2");
             model_fc = Dict(string(k) => v for (k, v) in pairs(result.fc)),
             meg_fc = meg_fc === nothing ? nothing : Dict(string(k) => v for (k, v) in meg_fc),
             structural_weights = weights, labels = connectome.labels, comparison)

if result.burst_stats !== nothing
    stats = result.burst_stats
    open(joinpath(run_dir, "burst_stats.csv"), "w") do io
        println(io, "region,duration_ms,amplitude,rate_per_s,interval_ms,fraction_bursting")
        for (i, label) in enumerate(connectome.labels)
            println(io, join((label, stats.duration[i], stats.power[i], stats.num_bursts[i],
                              stats.interval[i], stats.fraction_bursting[i]), ","))
        end
    end
end

summary = IOBuffer()
println(summary, "Network run $(basename(run_dir))")
println(summary, "parameters: $phenotype_file")
println(summary, "global coupling $(settings.global_coupling), conduction velocity $(settings.conduction_velocity) m/s, ",
        "region order $(config["connectome"]["region_order"])")
learned_parameter === nothing || println(summary, describe_learned_parameter(learned_parameter))
println(summary, "mean rE over regions: ", join(round.(1000 .* extrema(mean_rate_E); digits = 2), " to "), " Hz")
for measure in (:coherence, :imaginary_coherence, :aec)
    println(summary, "mean $(FC_MEASURE_NAMES[string(measure)]) (off-diagonal): ",
            round(mean(upper_triangle(result.fc[measure])); digits = 4))
end
if result.burst_stats !== nothing
    s = result.burst_stats
    finite_median(v) = round(median(filter(isfinite, v)); digits = 3)
    println(summary, "median over regions: burst duration $(finite_median(s.duration)) ms, rate $(finite_median(s.num_bursts))/s, ",
            "amplitude $(finite_median(s.power)), fraction of time bursting $(finite_median(s.fraction_bursting))")
    println(summary, "mean burst coincidence ratio (1 = chance): ",
            round(mean(filter(isfinite, upper_triangle(result.fc.burst_coincidence_ratio))); digits = 3))
end
println(summary, "\nSimilarity of connectivity patterns (correlation of upper triangles):")
for name in sort(collect(keys(comparison)))
    println(summary, "  ", rpad(name, 46), round(comparison[name]; digits = 3))
end
meg_fc === nothing && println(summary, "\n(no MEG connectivity found at $(config["analysis"]["meg_fc"]); " *
                                       "run scripts/meg_functional_connectivity.jl to compare with MEG)")
summary_text = String(take!(summary))
write(joinpath(run_dir, "summary.txt"), summary_text)
println(summary_text)

fc_measure = Symbol(config["analysis"]["fc_measure"])
fc_label = FC_MEASURE_NAMES[string(fc_measure)]
panels = ["Structure (scaled weights)" => weights, "Model $fc_label" => result.fc[fc_measure]]
meg = meg_matrix(meg_fc, fc_measure)
meg === nothing || push!(panels, "MEG $fc_label" => meg)
haskey(result.fc, :burst_coincidence_ratio) &&
    push!(panels, "Model burst coincidence" => result.fc.burst_coincidence_ratio)
meg_fc !== nothing && haskey(meg_fc, :burst_coincidence_ratio) &&
    push!(panels, "MEG burst coincidence" => meg_fc[:burst_coincidence_ratio])
plot_connectivity(joinpath(run_dir, "connectivity.png"), panels;
                  title = "G = $(settings.global_coupling), v = $(settings.conduction_velocity) m/s")
println("Saved to $run_dir")
