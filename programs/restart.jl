# Restart the GA from a saved generation: re-evaluates the phenotypes saved in
# GA_data/generations/Gen<RESTART_GEN - 1> as generation RESTART_GEN and carries on.
#
#   julia -t auto programs/restart.jl RESTART_GEN

include(joinpath(@__DIR__, "..", "src", "setup", "init.jl"))

args = script_args()
isempty(args) && error("usage: julia -t auto programs/restart.jl RESTART_GEN [--section.key=value ...]")
restart_gen = parse(Int, args[1])
log_info("Config saved to " * save_config_used(cfg, ga_data_dir))

population = make_population_from_data(generation_dir(ga_data_dir, restart_gen - 1),
                                       ga_settings.pop_size)
# Generations saved before duplicates were prevented can hold the same
# phenotype twice: swap the extra copies for random phenotypes.
n_replaced = replace_duplicates_with_random!(population, restart_gen - 1)
n_replaced > 0 && log_info("Replaced $n_replaced duplicate phenotypes with random ones")
# Early-stopped phenotypes of the saved generation are scored again now, so
# their penalty from that generation is not kept in their mean fitness.
n_cleared = forget_penalty_scores!(population)
n_cleared > 0 && log_info("Cleared the penalty score of $n_cleared early-stopped or failed phenotypes")
final_population = run_ga!(population, restart_gen:ga_settings.num_generations, ga_settings)
