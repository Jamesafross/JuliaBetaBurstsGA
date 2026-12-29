# Find a node that fits the MEG without a GA: screen random nodes from the equations, simulate the
# best ones briefly, then run CMA-ES from the best few. Or give it a node, and it goes straight
# to CMA-ES. Settings: [search] of config/ga (with [sweep] and [cmaes]); output in Search_data/.
#
#   ./run programs/search.jl --search.settings_from=RUN          everything, with the settings of an earlier run
#   ./run programs/search.jl --search.start=RUN_OR_PHENOTYPE     only CMA-ES, from that node
#
# Long: put it in the background with ./run --bg search programs/search.jl ... (then ./run --progress search
# for how far it is, ./run --log search for its output).
#
# Rerun the same command to carry on a stopped search. The best run is a CMA-ES run folder, so
# it can be used for a sweep around it (--sweep.center=...) or as the start of another search.

const LOG_NAME = "search_log.txt"
include(joinpath(@__DIR__, "..", "src", "setup", "init.jl"))

const search_settings = merge((; (Symbol(key) => value for (key, value) in cfg["search"])...),
                              (; out_dir = path_in_project(project_root, cfg["search"]["out_dir"])))
cfg["sweep"]["design"] = "screened"
cfg["sweep"]["n_samples"] = search_settings.n_sweep
cfg["cmaes"]["start"] = ""        # search.start says where CMA-ES starts
const cmaes_settings = cmaes_settings_from_config(cfg; project_root)
const sweep_settings = merge(sweep_settings_from_config(cfg; project_root), (; out_dir = joinpath(search_settings.out_dir, "Sweep")))
check_meg_reference(meg_data_dir; stats = fitness_options_stats())
save_config(folder) = log_info("Config saved to " * save_config_used(cfg, folder))
save_config(search_settings.out_dir)
run_search!(search_settings, sweep_settings, cmaes_settings; project_root, save_config)
