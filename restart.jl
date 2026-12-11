# Restart the GA from a saved generation: re-evaluates the phenotypes saved in
# GA_data/Gen<RESTART_GEN - 1> as generation RESTART_GEN and carries on.
#
#   julia --project=. -t auto restart.jl RESTART_GEN

include("init.jl")

args = script_args()
isempty(args) && error("usage: julia --project=. -t auto restart.jl RESTART_GEN [--section.key=value ...]")
restart_gen = parse(Int, args[1])
log_info("Config saved to " * save_config_used(cfg, ga_data_dir))

population = make_population_from_data(joinpath(ga_data_dir, "Gen$(restart_gen - 1)"),
                                       ga_settings.pop_size)
final_population = run_ga!(population, restart_gen:ga_settings.num_generations, ga_settings)
