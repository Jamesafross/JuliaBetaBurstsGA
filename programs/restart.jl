# Restart the GA from a saved generation: re-evaluates the phenotypes saved in
# GA_data/generations/Gen<RESTART_GEN - 1> as generation RESTART_GEN and carries on.
#
#   julia -t auto programs/restart.jl RESTART_GEN

include(joinpath(@__DIR__, "..", "src", "setup", "init.jl"))

args = script_args()
isempty(args) && error("usage: julia -t auto programs/restart.jl RESTART_GEN [--section.key=value ...]")
restart_gen = parse(Int, args[1])
log_info("Config saved to " * save_config_used(cfg, ga_data_dir))

population = population_to_carry_on(ga_data_dir, restart_gen - 1, ga_settings.pop_size)
final_population = run_ga!(population, restart_gen:ga_settings.num_generations, ga_settings)
