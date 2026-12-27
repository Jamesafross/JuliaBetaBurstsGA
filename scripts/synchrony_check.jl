# Does the network lock into one rhythm, more than the MEG does?
#
#   ./run scripts/synchrony_check.jl [MEG_DIR] [--section.key=value ...]
#
#   ./run scripts/synchrony_check.jl data --model.phenotype=config/nodes/igaps_fc.json \
#       --sweep.global_coupling=[0.0,1.0,1.6] --sweep.duration_ms=240000 --sweep.num_trials=3
#
# Runs the network at every [sweep] global_coupling (velocity from [coupling]) and
# measures how much its regions move together (src/network/synchrony.jl). The same is
# done to each recording in MEG_DIR (default meg_data/raw_data; without files there,
# only the model is measured). Columns of the table:
#
#   R mean, R SD    Kuramoto order parameter of the beta phases: synchrony and metastability
#   phase mode      share of the phase locking in one fixed pattern of phase differences
#   PLV             mean phase locking value over pairs
#   AEC mode        share of the amplitude correlations in one mode
#   AEC             mean amplitude correlation over pairs
#   freq SD         how much the regions' beta frequencies differ (Hz)
#   r SC, pattern SC   how well the AEC follows the structure, with and without region strengths
#
# There are up to three rows for each:
#
#   raw        the signals as they are
#   corrected  after a symmetric leakage correction (Colclough et al. 2015). Compare the MEG with the
#              model on THESE rows: the correction removes zero-lag alignment, and so most of R.
#              If the MEG's raw and corrected rows are the same, its files were already corrected
#   chance     the raw signals with every region shifted in time, so nothing links them.
#              Not a fair chance level once the network is locked: so regular a rhythm stays in step anyway
#
# Writes Network_data/synchrony_<timestamp>/: results.csv (one row per run or recording),
# synchrony.png, network.toml and start_phenotype.txt.

include(joinpath(@__DIR__, "..", "src", "setup", "init_network.jl"))

const MEASURES = [:synchrony => "R mean", :metastability => "R SD", :phase_mode_share => "phase mode",
                  :mean_plv => "PLV", :aec_mode_share => "AEC mode", :mean_aec => "AEC",
                  :frequency_spread => "freq SD", :structure_r => "r SC", :structure_pattern_r => "pattern SC"]
const VERSIONS = ("raw", "corrected", "chance")

config = network_config
sweep = config["sweep"]
is_heterogeneous(heterogeneity_settings_from_config(config)) &&
    println("The regions differ, as set in [heterogeneity]")
base_params, phenotype_file = load_phenotype_parameters(project_path(config["model"]["phenotype"]))
connectome, weights = load_network_connectome(config)
params = regional_parameters(base_params, number_of_regions(connectome), heterogeneity_settings_from_config(config))
settings = network_settings_from_config(config; duration_ms = sweep["duration_ms"])
couplings, trials = sweep["global_coupling"], 1:sweep["num_trials"]
analysis_fs = burst_sampling_rate(burst_options)
aec_options = (band = Tuple(config["analysis"]["band"]), orthogonalisation = config["analysis"]["orthogonalisation"],
               window_s = config["analysis"]["envelope_window_s"])

meg_settings = burst_config["meg"]
meg_dir = abspath(get(script_args(), 1, joinpath(project_root, "meg_data", "raw_data")))
meg_paths = isdir(meg_dir) ? meg_files(meg_dir) : String[]
isempty(meg_paths) && println("No MEG files in $meg_dir: only the model is measured")

"""The measures of `signals`, and how its AEC compares with the structure."""
function measure(signals)
    found = synchrony_measures(signals, analysis_fs; aec_options...)
    size(found.aec) == size(weights) || return (; found..., structure_r = NaN, structure_pattern_r = NaN)
    return (; found..., structure_r = connectivity_similarity(found.aec, weights),
            structure_pattern_r = connectivity_similarity(without_region_strengths(found.aec),
                                                          without_region_strengths(weights)))
end

"""The three versions of one recording or simulation (regions × time at `fs` Hz), as in the header."""
function measure_versions(data, fs; seed)
    signals = resample_rows(data, fs, analysis_fs)
    corrected = permutedims(symmetric_orthogonalise(permutedims(signals)))
    return Dict("raw" => measure(signals), "corrected" => measure(corrected),
                "chance" => measure(shift_regions_in_time(signals; seed)))
end

"""One network run (`nothing` if it blew up)."""
function run_model(coupling, trial)
    seed = config["simulation"]["seed"] + trial - 1
    output = simulate_network(params, connectome, NetworkSettings(settings; global_coupling = coupling); weights, seed)
    all(isfinite, output) || return nothing
    return measure_versions(output, settings.sampling_rate; seed)
end

println("Network at G $(join(couplings, ", ")), $(settings.conduction_velocity) m/s, ",
        "$(length(trials)) × $(settings.duration_ms / 1000) s each, parameters from $phenotype_file")
runs = [(coupling, trial) for trial in trials for coupling in couplings]
run_results = Vector{Any}(undef, length(runs))
progress = Progress(length(runs); desc = "Networks ")
Threads.@threads :dynamic for k in eachindex(runs)
    run_results[k] = run_model(runs[k]...)
    next!(progress)
end

# what is compared: a name, and the measures of each of its runs or recordings
groups = Pair{String,Vector{Any}}[]
if !isempty(meg_paths)
    variable = isempty(meg_settings["variable"]) ? nothing : meg_settings["variable"]
    recordings = map(enumerate(meg_paths)) do (k, path)
        println("  $(basename(path))")
        measure_versions(load_meg_matrix(path; varname = variable), meg_settings["sampling_rate"]; seed = k)
    end
    push!(groups, "MEG" => recordings)
end
for coupling in couplings
    finished = [result for ((g, _), result) in zip(runs, run_results) if g == coupling && result !== nothing]
    isempty(finished) ? println("G $coupling blew up") : push!(groups, "G $coupling" => finished)
end
isempty(groups) && error("nothing to compare: every run blew up")

output_dir = joinpath(network_data_dir, "synchrony_" * Dates.format(now(), "yyyymmdd-HHMMSS"))
mkpath(output_dir)
open(io -> TOML.print(io, config; sorted = true), joinpath(output_dir, "network.toml"), "w")
save_start_phenotype(output_dir, phenotype_file)
open(joinpath(output_dir, "results.csv"), "w") do io
    println(io, "what,run,signals,", join(first.(MEASURES), ','))
    for (name, results) in groups, (k, result) in enumerate(results), version in VERSIONS
        println(io, join([name; k; version; [result[version][key] for (key, _) in MEASURES]], ','))
    end
end

println("\nMean over runs or recordings")
println(rpad("", 20), join(lpad.(last.(MEASURES), 11)))
for version in VERSIONS, (name, results) in groups
    values = [mean(result[version][key] for result in results) for (key, _) in MEASURES]
    println(rpad("$name, $version", 20), join(lpad.(round.(values; digits = 3), 11)))
end

plot_synchrony(joinpath(output_dir, "synchrony.png"), groups, ("raw", "corrected"))
println("\nSaved to $output_dir")
