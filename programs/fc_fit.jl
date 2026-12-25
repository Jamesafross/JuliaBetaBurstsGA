# Fit the network's beta functional connectivity to the structural
# connectome, the MEG FC or an fMRI FC (MICA-MICs) with CMA-ES.
#
#   julia -t auto programs/fc_fit.jl [--section.key=value ...]
#
# e.g. starting from the best phenotype of the GA's generation 70, or from
# the burst fit's latest mean:
#   julia -t auto programs/fc_fit.jl --model.phenotype=GA_data/generations/Gen70
#   julia -t auto programs/fc_fit.jl --model.phenotype=Network_fit/generations/Gen30/Phenotype1/phenotype1.json
#
# On the MICA-MICs connectome (Schaefer 100), fitting its resting-state fMRI FC
# (make the connectome first with scripts/download_mica_mics.jl):
#   julia -t auto programs/fc_fit.jl --connectome.dir=data/connectome_mica_mics_schaefer100 \
#       --connectome.region_order=as_saved --fc_fit.target=fmri --fc_fit.out_dir=FC_fit_mica_mics
#
# A separate optimisation from network_fit.jl (which fits the burst
# statistics): each candidate's score is 1 - similarity of its beta AEC to
# the target, so no HMM is run. Settings in [fc_fit] in config/network/fc_fit.toml:
#
#   target    "structure" (the connectome weights, as scaled in [connectome]),
#             "meg" (the MEG beta AEC, [analysis] meg_fc; AAL 78 only) or
#             "fmri" (fc.csv in the connectome folder, e.g. MICA-MICs)
#   measure   "pearson" / "spearman": correlation of the upper triangles;
#             "eigenmodes": fraction of the FC's energy along the structural
#             eigenmodes (eigenmode_basis "laplacian" or "adjacency",
#             n_eigenmodes of them), i.e. how well FC = f(SC) holds
#
# Every candidate is also compared with the structure by all three measures
# and with the MEG AEC and fMRI FC (where there are), for the record.
#
# By default only the global coupling and conduction velocity are fitted
# (the local parameters of [model] phenotype are kept); [fc_fit]
# local_parameters / spread_parameters add more. The AEC settings come from
# [analysis], the simulation from [simulation] except its length
# ([fc_fit] duration_ms). Rerunning the same command carries on from the last
# finished generation; use a new --fc_fit.out_dir for a fresh run.
#
# Writes FC_fit/:
#   Gen<g>/Phenotype<i>/   beta_aec.csv, phenotype<i>.json (shared model
#                          parameters), network<i>.json (fitness, fitted
#                          values, every similarity); Phenotype1 = CMA-ES mean
#   Gen<g>/summary.txt     best and mean fitness, the new mean
#   progress.csv           one row per generation
#   fit_state.json         CMA-ES state, for carrying on
#   structure.csv, meg_beta_aec.csv, fmri_fc.csv, region_labels.txt, fc_target.txt
#                          for scripts/plot_fc.py
#   network.toml           the settings used
#   start_phenotype.txt    the phenotype file the run started from (start_phenotype.json is a copy of it)
#
# Plot the best candidate of a generation against its target:
#   python scripts/plot_fc.py 5 --fit-dir FC_fit

const LOG_NAME = "fc_fit_log.txt"
include(joinpath(@__DIR__, "..", "src", "setup", "init_network.jl"))

const PENALTY_FITNESS = 1e9
const ga_config = load_config()
set_log_scaled!(ga_config["genotype"]["log_scale"])   # local parameters coded as in the GA

config = network_config
fit_settings = fc_fit_settings_from_config(config; project_root)
start_params, phenotype_file = load_phenotype_parameters(project_path(config["model"]["phenotype"]))
connectome, weights = load_network_connectome(config)
fc_settings = fc_settings_from_config(config, number_of_regions(connectome);
                                      meg_fc_path = project_path(config["analysis"]["meg_fc"]))

setup = (
    settings         = fit_settings,
    genes            = fit_genes(fit_settings),
    start_params     = start_params,
    connectome       = connectome,
    weights          = weights,
    network_settings = network_settings_from_config(config; duration_ms = fit_settings.duration_ms),
    fc               = fc_settings,
    targets          = fc_targets(fit_settings, weights, fc_settings.meg_aec,
                                  load_connectome_fc(project_path(config["connectome"]["dir"]))),
)

mkpath(fit_settings.out_dir)
open(io -> TOML.print(io, config; sorted = true), joinpath(fit_settings.out_dir, "network.toml"), "w")
save_start_phenotype(fit_settings.out_dir, phenotype_file)

println("FC fit: $(number_of_regions(connectome)) regions, starting from $phenotype_file")
println("  objective: 1 - $(fit_settings.measure) similarity of the beta AEC to the $(fit_settings.target)",
        fit_settings.measure == "eigenmodes" ?
        " ($(fit_settings.eigenmode_basis) modes, $(fit_settings.n_eigenmodes == 0 ? "all" : fit_settings.n_eigenmodes))" : "")
println("  fitting $(length(setup.genes)) genes: ", join((g.name for g in setup.genes), ", "))
println("  $(fit_settings.num_trials) × $(setup.network_settings.duration_ms / 1000) s network run(s) per candidate, ",
        "region order $(config["connectome"]["region_order"])",
        fc_settings.meg_aec === nothing ? "; no MEG AEC to compare with" : "",
        setup.targets.fmri_fc === nothing ? "" : "; fMRI FC from the connectome folder")
println("  output in $(fit_settings.out_dir), details in $LOG_NAME")

final_state = run_fc_fit!(setup)
best_guess = decode_candidate(reflect_into_unit.(final_state.mean), setup.genes, start_params, fit_settings)
println("Final CMA-ES mean: ", fmt_candidate(best_guess))
