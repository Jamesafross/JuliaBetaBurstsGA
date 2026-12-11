# Run the GA from a random initial population.
#
#   julia --project=. -t auto main.jl

include("init.jl")

log_info("Config: $cfg")
population = init_population(ga_settings.pop_size; init_gen = 0)
final_population = run_ga!(population, 1:ga_settings.num_generations, ga_settings)
