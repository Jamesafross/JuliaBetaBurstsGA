# Functional connectivity of the MEG data, for comparison with the network.
#
#   julia -t auto scripts/meg_functional_connectivity.jl DATA_DIR [--section.key=value ...]
#
# Reads every .mat/.jld2 file in DATA_DIR (regions × time, as for
# make_meg_reference.jl; sampling rate and variable name from [meg] in
# config/ga), computes the same measures as network.jl (beta coherence, beta AEC with the
# orthogonalisation in config/network, and burst coincidence), averages
# them over the files and saves meg_data/meg_functional_connectivity.jld2
# (or the path in config/network's analysis.meg_fc).
#
# The regions must be in the same order as the network's connectome
# (config/network connectome.region_order).

include(joinpath(@__DIR__, "..", "src", "setup", "init_network.jl"))

data_dir = abspath(get(script_args(), 1, joinpath(project_root, "meg_data", "raw_data")))
meg_settings = load_config()["meg"]
meg_fs = meg_settings["sampling_rate"]
variable = isempty(meg_settings["variable"]) ? nothing : meg_settings["variable"]

files = meg_files(data_dir)
isempty(files) && error("no .jld2 or .mat files in $data_dir")
println("MEG functional connectivity from $(length(files)) files in $data_dir:")

results = map(files) do file
    data = load_meg_matrix(file; varname = variable)
    println("  $(basename(file)): $(size(data, 1)) regions × $(round(size(data, 2) / meg_fs; digits = 1)) s")
    analyse_recording(data, meg_fs; analysis_options(network_config)...)
end

fc = average_connectivity([result.fc for result in results])
output_path = project_path(network_config["analysis"]["meg_fc"])
mkpath(dirname(output_path))
JLD2.jldsave(output_path; fc = Dict(string(k) => v for (k, v) in pairs(fc)),
             per_file_fc = [Dict(string(k) => v for (k, v) in pairs(r.fc)) for r in results],
             files = basename.(files), analysis = network_config["analysis"],
             region_order = network_config["connectome"]["region_order"],
             burst_method = String(burst_options.method))

for measure in (:coherence, :imaginary_coherence, :aec)
    label = FC_MEASURE_NAMES[string(measure)]
    println("Mean $label (off-diagonal): ", round(mean(upper_triangle(fc[measure])); digits = 4))
    println("  ", describe_meg_ceiling([result.fc[measure] for result in results]; label))
end
if haskey(fc, :burst_coincidence_ratio)
    println("Mean burst coincidence ratio (1 = chance): ",
            round(mean(filter(isfinite, upper_triangle(fc.burst_coincidence_ratio))); digits = 3))
end
# Which region order fits the MEG? Structure and AEC are correlated when the
# regions are matched up, and close to uncorrelated when they are not.
connectome_dir = project_path(network_config["connectome"]["dir"])
if isfile(joinpath(connectome_dir, "weights.csv")) && size(fc.aec, 1) == 78
    println("Structure vs MEG AEC (correlation of upper triangles) for each region order:")
    for order in ("nottingham", "aal")
        connectome = load_connectome(connectome_dir; region_order = order)
        weights = scale_weights(connectome.weights)
        println("  ", rpad(order, 12), round(connectivity_similarity(weights, fc.aec); digits = 3))
    end
    println("  (the order with the clearly higher value is probably the MEG's; set it in config/network)")
end
println("Saved to $output_path")
