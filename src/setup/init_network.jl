# Loads the code, config/ga (for the burst settings) and config/network
# (for the network and connectivity settings). Included by network.jl and
# the network scripts.
#
# Command-line overrides (--section.key=value) apply to config/network, except
# those of the burst settings (--bursts.*, --hmm.*, --threshold.*) and
# --solver.output_band=[low,high], the filter of the output signal, and --preset=NAME.

include(joinpath(@__DIR__, "activate_project.jl"))

using LinearAlgebra, Random, Parameters, Dates, MAT, DelimitedFiles, JSON3,
      ProgressMeter, Statistics, DSP, StatsBase, JLD2, TOML

const project_root = normpath(joinpath(@__DIR__, "..", ".."))

# fitness of a failed evaluation; the best node of a run (below, `load_phenotype_parameters`) is picked with it
const PENALTY_FITNESS = 1e9

# Network simulations are run one at a time on one thread, while the burst
# detection and the envelope correlations use Julia threads; BLAS threads on top
# only compete for the same cores.
Threads.nthreads() > 1 && BLAS.set_num_threads(1)

include(joinpath(project_root, "src", "load_code.jl"))

const network_data_dir = path_in_project(project_root, "Network_data")

# the GA's config/ga supplies the burst settings, so bursts are detected
# exactly as in the GA
const output_band_args = filter(startswith("--solver.output_band="), ARGS)
const burst_args = [filter(arg -> startswith(arg, "--preset=") || any(section -> startswith(arg, "--$section."), BURST_SECTIONS), ARGS);
                    output_band_args]
const burst_config = load_config(; args = burst_args)

const network_config = load_network_config(; args = filter(arg -> !(arg in burst_args), ARGS))

"""A path from config/network or the command line to read (see `find_run`)."""
project_path(path::AbstractString) = find_run(project_root, path)

# a network fit that is carried on finds bursts as it did
basename(PROGRAM_FILE) == "network_fit.jl" &&
    keep_settings_of_run!(burst_config, path_in_project(project_root, network_config["fit"]["out_dir"]); args = ARGS, only = [("bursts", "method")])
const burst_options = burst_options_from_config(burst_config)

# A network's regions should differ like the MEG's, so their pooled burst statistics are compared with
# the whole MEG distribution, even if the GA was asked for the typical region only
burst_config["fitness"]["match"] = "distribution"

# the MEG reference made with the same burst method
const meg_data_dir = meg_reference_dir(project_root, burst_config)
check_reference_settings(meg_data_dir, burst_config)

# The output signal is made of the synaptic currents, and filtered to the band,
# that the starting phenotype was fitted with. They can differ from config/ga's:
# a run that is carried on keeps the ones it started with, and so does a network
# fit. --solver.output_band=[1,48] filters it anyway, for a phenotype from
# before the filter existed. They are put in `burst_config`, which network_fit.jl saves with its fit.
let solver = burst_config["solver"],
    phenotype_path = find_generation_path(project_path(network_config["model"]["phenotype"]))
    fitted_with = output_settings_of_phenotype(phenotype_path, solver)
    if !isempty(output_band_args)
        println("Output filter: $(solver["output_band"]) Hz as given (the phenotype was fitted with $(fitted_with.output_band))")
        fitted_with = merge(fitted_with, (; output_band = solver["output_band"]))
    end
    if (fitted_with.output_currents, fitted_with.output_band) != (solver["output_currents"], solver["output_band"])
        describe(currents, band) = "\"$currents\" currents, " * (isempty(band) ? "no filter" : "$(band[1])-$(band[2]) Hz")
        println("Output signal: $(describe(fitted_with...)), as the phenotype in $phenotype_path was fitted with ",
                "(config/ga has $(describe(solver["output_currents"], solver["output_band"])))")
    end
    solver["output_currents"], solver["output_band"] = fitted_with
    basename(PROGRAM_FILE) == "network_fit.jl" &&
        keep_settings_of_run!(burst_config, path_in_project(project_root, network_config["fit"]["out_dir"]); args = ARGS,
                              only = [("solver", "output_band")])
    set_output_currents!(solver["output_currents"])
    set_output_band!(solver["output_band"])

    # regions have a third population if the starting phenotype has one
    # (scripts about the MEG or the connectome run without a readable phenotype; the others stop when they load it)
    start_params = try
        first(load_phenotype_parameters(phenotype_path))
    catch
        nothing
    end
    if start_params !== nothing
        set_populations!(has_third_population(start_params) ? 3 : 2)
        # noted in the config that is saved with a fit or sweep
        node = burst_config["genotype"]
        node["populations"] = POPULATIONS[]
        node["gap_junctions"] = start_params.κVEE == 0 && start_params.κVEI == 0 ? "inhibitory" : "all"
        check_parameter_names(network_config, param_order())
    end
end

"""
    scale_network_weights(connectome, config; homotopic_boost, weight_exponent) -> Matrix

The connectome's weights scaled as configured (see `scale_weights`), with the
configured homotopic boost and weight exponent or the ones given.
"""
function scale_network_weights(connectome::Connectome, config::AbstractDict;
                               homotopic_boost::Real = config["connectome"]["homotopic_boost"],
                               weight_exponent::Real = config["connectome"]["weight_exponent"])
    c = config["connectome"]
    return scale_weights(connectome.weights; transform = c["weight_transform"], exponent = weight_exponent,
                         normalisation = c["weight_normalisation"],
                         homotopic_pairs = homotopic_pairs(connectome.labels), homotopic_boost)
end

"""
    load_network_connectome(config; homotopic_boost, weight_exponent) -> (connectome, scaled_weights)

The connectome in the configured region order, and its weights scaled as
configured (see `scale_network_weights`), with the configured homotopic boost and
weight exponent or the ones given.
"""
function load_network_connectome(config::AbstractDict; homotopic_boost::Real = config["connectome"]["homotopic_boost"],
                                 weight_exponent::Real = config["connectome"]["weight_exponent"])
    c = config["connectome"]
    connectome = load_connectome(project_path(c["dir"]); region_order = c["region_order"])
    pairs = homotopic_pairs(connectome.labels)
    if homotopic_boost > 0
        isempty(pairs) && error("homotopic_boost needs region names ending in _L and _R, and $(c["dir"]) has no such pairs")
        2 * length(pairs) == number_of_regions(connectome) || println("Homotopic boost: only $(2 * length(pairs)) of ",
            "$(number_of_regions(connectome)) regions have a partner of the same name in the other hemisphere")
        any(((i, j),) -> connectome.tract_lengths_mm[i, j] == 0, pairs) &&
            println("Homotopic boost: WARNING, some boosted connections have no tract length, so no conduction delay")
    end
    return connectome, scale_network_weights(connectome, config; homotopic_boost, weight_exponent)
end

"""Keyword arguments of `analyse_recording` from the [analysis] section."""
function analysis_options(config::AbstractDict; bursts = config["analysis"]["bursts"])
    a = config["analysis"]
    return (band = Tuple(a["band"]), orthogonalisation = a["orthogonalisation"],
            envelope_window_s = a["envelope_window_s"], bursts, burst_options)
end

# Scripts can set LOG_NAME before including this file (network_fit.jl uses its own log)
logger_init(joinpath(project_root, LOGS_FOLDER); filename = @isdefined(LOG_NAME) ? LOG_NAME : "network_log.txt")
