# Fit the model with CMA-ES instead of the GA (settings in [cmaes] of
# config/ga; output in CMAES_data/). Uses the same trials, fitness, early
# stopping and reports as the GA.
#
#   julia -t auto programs/cmaes.jl [--section.key=value ...]
#
# Rerunning the same command carries on from the last finished generation
# (CMAES_data/cmaes_state.json). To go back to an earlier generation, give
# it: cmaes.jl GEN reruns from the state saved after generation GEN - 1.
#
# e.g. cmaes.jl --cmaes.population_size=24 --cmaes.start=GA_data/generations/Gen50/Phenotype3/phenotype3.json

const LOG_NAME = "cmaes_log.txt"
include(joinpath(@__DIR__, "..", "src", "setup", "init.jl"))

args = script_args()
restart_gen = isempty(args) ? nothing : parse(Int, args[1])
cmaes_settings = cmaes_settings_from_config(cfg; project_root)
mkpath(cmaes_settings.out_dir)
log_info("Config saved to " * save_config_used(cfg, cmaes_settings.out_dir))
final_state = run_cmaes!(cmaes_settings; restart_gen)
