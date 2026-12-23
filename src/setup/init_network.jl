# Loads the code, config/ga (for the burst settings) and config/network
# (for the network and connectivity settings). Included by network.jl and
# the network scripts.
#
# Command-line overrides (--section.key=value) apply to config/network, except
# those of the burst settings (--bursts.*, --hmm.*, --threshold.*).

include(joinpath(@__DIR__, "activate_project.jl"))

using LinearAlgebra, Random, Parameters, Dates, MAT, DelimitedFiles, JSON3,
      ProgressMeter, Statistics, DSP, StatsBase, JLD2, TOML

const project_root = normpath(joinpath(@__DIR__, "..", ".."))
const network_data_dir = joinpath(project_root, "Network_data")

# Network simulations are run one at a time on one thread, while the burst
# detection and the envelope correlations use Julia threads; BLAS threads on top
# only compete for the same cores.
Threads.nthreads() > 1 && BLAS.set_num_threads(1)

include(joinpath(project_root, "src", "load_code.jl"))

# the GA's config/ga supplies the burst settings, so bursts are detected
# exactly as in the GA
const burst_args = filter(arg -> any(section -> startswith(arg, "--$section."), BURST_SECTIONS), ARGS)
const burst_config = load_config(; args = burst_args)
const burst_options = burst_options_from_config(burst_config)

# the MEG reference made with the same burst method
const meg_data_dir = meg_reference_dir(project_root, burst_config)
check_reference_settings(meg_data_dir, burst_config)

const network_config = load_network_config(; args = filter(arg -> !(arg in burst_args), ARGS))

"""A path from config/network, relative to the project folder unless absolute."""
project_path(path::AbstractString) = path_in_project(project_root, path)

# The output signal is made of the synaptic currents the starting phenotype was
# fitted with. They can differ from config/ga's: a restarted GA run keeps the
# ones it started with.
let configured = burst_config["solver"]["output_currents"],
    phenotype_path = find_generation_path(project_path(network_config["model"]["phenotype"]))
    fitted_with = output_currents_of_phenotype(phenotype_path, configured)
    set_output_currents!(fitted_with)
    fitted_with == configured || println("Output signal: \"$fitted_with\" currents, as the phenotype in ",
                                         "$phenotype_path was fitted with (config/ga has \"$configured\")")
end

"""
    load_network_connectome(config) -> (connectome, scaled_weights)

The connectome in the configured region order, and its weights scaled as
configured (see `scale_weights`).
"""
function load_network_connectome(config::AbstractDict)
    c = config["connectome"]
    connectome = load_connectome(project_path(c["dir"]); region_order = c["region_order"])
    weights = scale_weights(connectome.weights; transform = c["weight_transform"],
                            normalisation = c["weight_normalisation"])
    return connectome, weights
end

"""Keyword arguments of `analyse_recording` from the [analysis] section."""
function analysis_options(config::AbstractDict; bursts = config["analysis"]["bursts"])
    a = config["analysis"]
    return (band = Tuple(a["band"]), orthogonalisation = a["orthogonalisation"],
            envelope_window_s = a["envelope_window_s"], bursts, burst_options)
end

# Scripts can set LOG_NAME before including this file (network_fit.jl uses its own log)
logger_init(project_root; filename = @isdefined(LOG_NAME) ? LOG_NAME : "network_log.txt")
