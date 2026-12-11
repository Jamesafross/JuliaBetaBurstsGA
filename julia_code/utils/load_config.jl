using TOML

"""Read config.toml from the project root (or `path`)."""
function load_config(path::AbstractString = normpath(joinpath(@__DIR__, "..", "..", "config.toml")))
    return TOML.parsefile(path)
end

"""
    solver_parameters_from_config(cfg) -> SolverParameters

Simulation settings from `[solver]`. Times are in ms. Trial lengths default
to the previous hard-coded values (80 s, elites 120 s) and the elite trial
count to 200.
"""
function solver_parameters_from_config(cfg::AbstractDict)
    s  = cfg["solver"]
    fs = s["sampling_rate"]
    saveat = 1000 / fs
    buffer = s["buffer_period"]
    trial_ms       = get(s, "trial_duration_ms", 80_000)
    elite_trial_ms = get(s, "elite_trial_duration_ms", 120_000)
    tmax, elite_tmax = trial_ms + buffer, elite_trial_ms + buffer
    return SolverParameters(
        s["dt"],
        (0.0, tmax), collect(buffer+saveat:saveat:tmax), cfg["ga"]["num_trials"],
        (0.0, elite_tmax), collect(buffer+saveat:saveat:elite_tmax),
        get(cfg["ga"], "elite_num_trials", 200))
end

"""
    ga_settings_from_config(cfg; project_root) -> NamedTuple

Everything `run_ga!` needs: GA sizes from `[ga]`, the solver parameters,
the model sampling rate, and the data folders.
"""
function ga_settings_from_config(cfg::AbstractDict; project_root::AbstractString)
    g = cfg["ga"]
    s = (
        pop_size          = g["population_size"],
        num_generations   = g["num_generations"],
        n_elites_min      = g["n_elites_min"],
        n_elites_mean     = g["n_elites_mean"],
        n_selected        = g["n_selected"],
        n_children        = g["n_children"],
        n_elite_offspring = g["n_elite_offspring"],
        solver_parameters = solver_parameters_from_config(cfg),
        sampling_rate     = cfg["solver"]["sampling_rate"],
        project_root      = project_root,
        ga_data_dir       = joinpath(project_root, "GA_data"),
        meg_data_dir      = joinpath(project_root, "meg_data"),
    )
    @assert s.n_elites_min + s.n_elites_mean + s.n_children <= s.pop_size "elites + children must fit in the population"
    return s
end
