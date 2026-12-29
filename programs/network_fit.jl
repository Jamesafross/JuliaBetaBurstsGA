# Fit the 78-region network to the MEG burst statistics with CMA-ES.
#
#   julia -t auto programs/network_fit.jl [--section.key=value ...]
#
# e.g. starting from the GA's generation 70:
#   julia -t auto programs/network_fit.jl --model.phenotype=GA_data/generations/Gen70
#
# Settings are in [fit] in config/network/fit.toml (what is fitted, ranges, generations,
# population); the connectome, simulation length and starting coupling come
# from the other sections, the HMM and fitness settings from config/ga.
# The random pattern of the regional spread uses [heterogeneity] seed (and a
# regional map there is applied too); [heterogeneity] spread is not used,
# because the fit sets it.
#
# With --fit.fc_weight=W (> 0) the fitness is the burst fitness plus
# W × (1 - r), r = correlation of the candidate's beta AEC with the MEG's, so
# bursts and functional connectivity are fitted together. That r is mostly about
# which regions have strong FC with everything; --fit.fc_pattern_weight=P adds
# P × (1 - pattern r), the match that is left without those region strengths.
# --fit.fc_ssim_weight=S adds S × (1 - SSIM), which unlike r also falls when the
# FC is too strong or too weak overall.
#
# With --fit.beta_weight=B (> 0) a network whose rhythm leaves beta for faster
# frequencies is penalised (see [fit] beta_target). Nothing else asks for this:
# the burst detection and the FC only look at what there is between 13 and 30 Hz.
#
# With --fit.fixed_coupling=true the global coupling and velocity stay at
# --fit.start_global_coupling and --coupling.conduction_velocity, e.g. the best
# point of a sweep, and only the other parameters are fitted.
#
# With --connectome.weight_transform=power --fit.fit_weight_exponent=true the connection
# weights are streamlines^γ and γ is fitted too, one value for the network, starting from
# --connectome.weight_exponent. To run the result, give the fitted value there.
#
# With --fit.regional_parameters='["αII","ΔE"]' (and a fixed coupling) every region gets its own
# values of these parameters, fitted to the burst statistics of its own MEG
# region (src/network/regional_fit.jl). To run or carry on from the result:
# --heterogeneity.region_file=<out_dir>/generations/Gen<g>/Phenotype1/regional_parameters.csv
# With --fit.fit_to_inhibitory=true the strength of the long-range input onto I is fitted too, one
# value for the network. To run the result, also give that value (in the log and network1.json)
# as --coupling.to_inhibitory.
#
# Each candidate is one network run (or [fit] num_trials runs): the burst
# statistics of its 78 regions are pooled and scored like the trials of one
# GA phenotype. Rerunning the same command carries on from the last finished
# generation (Network_fit/fit_state.json); use a new --fit.out_dir for a
# fresh run.
#
# Writes Network_fit/:
#   Gen<g>/Phenotype<i>/       burst statistics per region (pop_current_burst_*.txt),
#                              phenotype<i>.json (the shared model parameters) and
#                              network<i>.json (every fitted value, aec_vs_meg),
#                              beta_aec.csv + functional_connectivity.jld2 (its beta
#                              AEC, with [fit] save_fc);
#                              Phenotype1 is the CMA-ES mean
#   Gen<g>/summary.txt         best and mean fitness, the new mean
#   Gen<g>/violins.png         burst statistics of the best 5 candidates vs the MEG
#   progress.csv               one row per generation
#   fit_state.json             CMA-ES state, for carrying on
#   network.toml               the settings used
#   start_phenotype.txt        the phenotype file the run started from (start_phenotype.json is a copy of it)
#   config_latest.toml         the burst and fitness settings used (config/ga)
#
# Violins of a generation, as for the GA:
#   python scripts/plot_violins.py 5 --ga-data Network_fit

const LOG_NAME = "network_fit_log.txt"
include(joinpath(@__DIR__, "..", "src", "setup", "init_network.jl"))

const PENALTY_FITNESS = 1e9
const ga_config = burst_config      # config/ga, with any --bursts.* or --threshold.* options
# the network has no per-trial E-beta ratios (src/model/e_beta.jl), so no E-beta term, and no near-Hopf term,
# which is about a node alone
const fitness_options = merge(fitness_options_from_config(ga_config), (; e_beta_weight = 0.0, near_hopf_weight = 0.0, rates_weight = 0.0))
set_log_scaled!(ga_config["genotype"]["log_scale"])   # local parameters coded as in the GA

config = network_config
fit_settings = network_fit_settings_from_config(config; project_root)
start_params, phenotype_file = load_phenotype_parameters(project_path(config["model"]["phenotype"]))
connectome, weights = load_network_connectome(config)
genes = fit_genes(fit_settings)

setup = (
    settings         = fit_settings,
    genes            = genes,
    start_params     = start_params,
    connectome       = connectome,
    weights          = weights,
    weights_at       = exponent -> scale_network_weights(connectome, config; weight_exponent = exponent),
    network_settings = network_settings_from_config(config),
    meg_data_dir     = meg_data_dir,
    fc               = fit_settings.save_fc ?
                       fc_settings_from_config(config, number_of_regions(connectome);
                                               meg_fc_path = project_path(config["analysis"]["meg_fc"])) : nothing,
)

if max(fit_settings.fc_weight, fit_settings.fc_pattern_weight, fit_settings.fc_ssim_weight) > 0 && setup.fc.meg_aec === nothing
    error("[fit] fc_weight, fc_pattern_weight or fc_ssim_weight > 0 needs the MEG beta AEC for the same regions as the connectome " *
          "(run scripts/meg_functional_connectivity.jl, see [analysis] meg_fc)")
end

mkpath(fit_settings.out_dir)
open(io -> TOML.print(io, config; sorted = true), joinpath(fit_settings.out_dir, "network.toml"), "w")
save_start_phenotype(fit_settings.out_dir, phenotype_file)
save_config_used(ga_config, fit_settings.out_dir)   # the burst and fitness settings

println("Network fit: $(number_of_regions(connectome)) regions, starting from $phenotype_file")
if is_regional(fit_settings)
    targeted = region_target_options(fit_settings, fitness_options)
    println("  fitting $(join((g.name for g in genes), ", ")) region by region ($(length(genes)) per region), each region ",
            "to the $(join(("$name (weight $weight)" for (name, weight) in zip(targeted.stats, targeted.weights)), ", ")) of its own MEG region; ",
            "local_parameters and spread_parameters are not used")
    println("  long-range E-to-I strength ", fits_to_inhibitory(fit_settings) ? "fitted too, one value for the network, starting from " :
            "held at ", config["coupling"]["to_inhibitory"])
    fit_settings.start_sigma > 0.01 && fit_settings.start_global_coupling > 0 && println("  WARNING: start_sigma $(fit_settings.start_sigma) makes the regions of every candidate so ",
            "different that the FC may be lost; 0.007 worked in tests")
    fit_settings.difference_weight > 0.01 && fit_settings.start_global_coupling == 0 && println("  WARNING: without coupling there ",
            "is no FC to protect, and difference_weight $(fit_settings.difference_weight) can outweigh the bursts: try 0.002")
else
    println("  fitting $(length(genes)) genes: ", join((g.name for g in genes), ", "))
end
config["connectome"]["weight_transform"] == "power" &&
    println("  connection weights streamlines^γ, γ ", fits_weight_exponent(fit_settings) ?
            "fitted between $(join(fit_settings.weight_exponent_range, " and ")), starting from " : "held at ",
            config["connectome"]["weight_exponent"])
fit_settings.fixed_coupling &&
    println("  global coupling fixed at $(fit_settings.start_global_coupling), velocity at $(fit_settings.start_conduction_velocity) m/s")
println("  $(fit_settings.num_trials) × $(setup.network_settings.duration_ms / 1000) s network run(s) per candidate, ",
        "region order $(config["connectome"]["region_order"]), fitness $(fmt_fitness_options())",
        fit_settings.fc_weight > 0 ? " + $(fit_settings.fc_weight) × (1 - r of the beta AEC with the MEG's)" : "",
        fit_settings.fc_pattern_weight > 0 ? " + $(fit_settings.fc_pattern_weight) × (1 - r of its pattern without region strengths)" : "",
        fit_settings.fc_ssim_weight > 0 ? " + $(fit_settings.fc_ssim_weight) × (1 - SSIM of the beta AEC with the MEG's)" : "",
        fit_settings.beta_weight > 0 ? " + $(fit_settings.beta_weight) × ($(fit_settings.beta_target) - beta share of the 13-48 Hz power, if lower)" : "")
if setup.fc !== nothing
    println("  saving each candidate's beta AEC; ", setup.fc.meg_aec === nothing ?
            "no MEG AEC to compare with (run scripts/meg_functional_connectivity.jl)" :
            "correlation with the MEG AEC in the log (region order $(config["connectome"]["region_order"]), unconfirmed)")
end
println("  output in $(fit_settings.out_dir), details in $LOG_NAME")

final_state = run_network_fit!(setup)
best_guess = decode_candidate(reflect_into_unit.(distribution_mean(final_state)), genes, start_params, fit_settings)
println("Final CMA-ES mean: ", fmt_candidate(best_guess))
