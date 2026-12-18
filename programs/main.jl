# Run the GA from a random initial population.
#
#   julia -t auto programs/main.jl [--section.key=value ...]
#
# e.g. main.jl --ga.population_size=200 --ga.num_trials=20

include(joinpath(@__DIR__, "..", "src", "setup", "init.jl"))

log_info("Config saved to " * save_config_used(cfg, ga_data_dir))
population = init_population(ga_settings.pop_size; init_gen = 0)
final_population = run_ga!(population, 1:ga_settings.num_generations, ga_settings)
