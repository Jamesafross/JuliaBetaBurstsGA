# Reading the settings: the files in config/ga, config.local.toml and command-line
# overrides, and turning the result into what the GA uses.

using TOML

"""
    range_values(text) -> Vector{Float64} or nothing

The numbers a range such as `7.5...9:3` stands for: from 7.5 to 9 in 3 evenly
spaced values, both ends included (7.5, 8.25, 9). `7.5:9:3` and `(7.5,9,3)`
mean the same, but the brackets need quotes in the shell. The last number is
how many values, not a step as in Julia's own `start:step:stop`. `nothing` if
`text` is not written like a range; a `ConfigError` if it is but makes no sense.
"""
function range_values(text::AbstractString)
    in_brackets = match(r"^\s*\((.*)\)\s*$", text)
    if in_brackets !== nothing
        parts = strip.(split(in_brackets.captures[1], ","))
    elseif occursin(r"^[-+.0-9eE:]*[0-9](\.\.\.|:)[-+.0-9eE:]*$", text)   # numbers with ... or : between them
        parts = split(replace(text, "..." => ":"), ":")
    else
        return nothing
    end
    problem = ConfigError(["cannot read the range $text; use first...last:how many, e.g. 7.5...9:3 for 7.5, 8.25, 9"])
    length(parts) == 3 || throw(problem)
    first_value, last_value = tryparse(Float64, parts[1]), tryparse(Float64, parts[2])
    n_values = tryparse(Int, parts[3])
    any(isnothing, (first_value, last_value, n_values)) && throw(problem)
    isfinite(first_value) && isfinite(last_value) && first_value != last_value && n_values >= 2 || throw(problem)
    # rounded so that 1.1 to 1.3 gives 1.2, not 1.2000000000000002
    return round.(collect(range(first_value, last_value; length = n_values)); sigdigits = 10)
end

"""
    apply_overrides!(raw, args) -> remaining args

Apply command-line overrides of the form `--section.key=value` (the value is
read as a TOML value, so `--ga.population_size=200`, `--output.plots=false`,
`--fitness.scale=none` or `--hmm.band=[15,25]` all work). A list of numbers can
also be given as a range, `--sweep.conduction_velocity=7.5...9:3` (see
`range_values`). Other arguments are returned unchanged.
"""
function apply_overrides!(raw::AbstractDict, args)
    other_args = String[]
    for arg in args
        override = match(r"^--([A-Za-z_][A-Za-z0-9_]*)\.([A-Za-z_][A-Za-z0-9_]*)=(.*)$", arg)
        if override === nothing
            startswith(arg, "--preset=") && continue        # read by apply_preset!
            startswith(arg, "--") && throw(ConfigError(["cannot read option $arg; use --section.key=value"]))
            push!(other_args, arg)
            continue
        end
        section, key, text = override.captures
        value = range_values(text)
        if value === nothing
            value = try
                TOML.parse("v = $text")["v"]
            catch
                String(text)   # not valid TOML: take it as a plain string
            end
        end
        get!(raw, section, Dict{String,Any}())[key] = value
    end
    return other_args
end

"""Folder of the GA settings: one small TOML file per topic (see config/README.md)."""
const GA_CONFIG_DIR = normpath(joinpath(@__DIR__, "..", "..", "config", "ga"))

"""Folder of the network settings (network.jl, network_fit.jl, fc_fit.jl, the network scripts)."""
const NETWORK_CONFIG_DIR = normpath(joinpath(@__DIR__, "..", "..", "config", "network"))

"""
    read_config_files(path) -> Dict

The raw settings at `path`: a folder of TOML files (such as config/ga), read
in name order and merged into one Dict, or a single TOML file (such as a
run's saved `config_latest.toml`). A section may appear in only one file of
a folder, so no setting is silently set twice.
"""
function read_config_files(path::AbstractString)
    isdir(path) || return TOML.parsefile(path)
    raw = Dict{String,Any}()
    section_file = Dict{String,String}()
    for file in sort(filter(name -> endswith(name, ".toml"), readdir(path)))
        for (section, value) in TOML.parsefile(joinpath(path, file))
            haskey(section_file, section) && throw(ConfigError(
                ["[$section] is in both $(section_file[section]) and $file in $path: keep it in one file"]))
            section_file[section] = file
            raw[section] = value
        end
    end
    isempty(raw) && throw(ConfigError(["no settings (.toml files) in $path"]))
    return raw
end

"""
    local_config_path(path) -> String

The per-machine override file for a config: `config.local.toml` in the
project folder for config/ga, `network.local.toml` for config/network, and
for a single file `name.toml` the file `name.local.toml` next to it. It is
gitignored, so edits there (email addresses, run sizes) never block a
`git pull`.
"""
function local_config_path(path::AbstractString)
    if !endswith(path, ".toml")     # a folder of settings, such as config/ga
        folder = basename(normpath(path))
        project_folder = dirname(dirname(normpath(path)))
        return joinpath(project_folder, (folder == "ga" ? "config" : folder) * ".local.toml")
    end
    return joinpath(dirname(path), replace(basename(path), r"\.toml$" => "") * ".local.toml")
end

"""
    merge_local_config!(raw, path) -> raw

If the local override file of `path` exists (see `local_config_path`), set
each `[section] key` it holds in `raw`, replacing the tracked value. Keys it
leaves out keep their values from the tracked file.
"""
function merge_local_config!(raw::AbstractDict, path::AbstractString)
    local_path = local_config_path(path)
    isfile(local_path) || return raw
    for (section, value) in TOML.parsefile(local_path)
        if value isa AbstractDict && get(raw, section, nothing) isa AbstractDict
            merge!(raw[section], value)
        else
            raw[section] = value
        end
    end
    return raw
end

"""Folder of the presets: named sets of GA settings, one small TOML file each."""
const PRESET_DIR = normpath(joinpath(@__DIR__, "..", "..", "config", "presets"))

"""
    apply_preset!(raw, args) -> raw

With `--preset=NAME` in `args`, set the keys that `config/presets/NAME.toml` holds. They
replace those of config/ga and `config.local.toml`; a `--section.key=value` replaces them.
"""
function apply_preset!(raw::AbstractDict, args)
    for arg in filter(startswith("--preset="), args)
        name = chopprefix(arg, "--preset=")
        names = [first(splitext(file)) for file in readdir(PRESET_DIR) if endswith(file, ".toml")]
        name in names || throw(ConfigError(["there is no preset \"$name\"; choose from: $(join(names, ", "))"]))
        for (section, settings) in TOML.parsefile(joinpath(PRESET_DIR, "$name.toml"))
            merge!(get!(raw, section, Dict{String,Any}()), settings)
        end
    end
    return raw
end

"""
    load_config(path = GA_CONFIG_DIR; args = String[], use_local = true) -> Dict

Read the GA settings (the files in config/ga, or one TOML file such as a
run's `config_latest.toml`; see `read_config_files`), then
`config.local.toml` if it exists (its keys win; see `merge_local_config!`),
apply a `--preset=NAME` (`apply_preset!`) and then the `--section.key=value`
overrides from `args`, and check the result (see `check_config`). The result has every key, with defaults filled in.
`use_local = false` reads the tracked settings only.
"""
function load_config(path::AbstractString = GA_CONFIG_DIR; args = String[], use_local::Bool = true)
    raw = read_config_files(path)
    use_local && merge_local_config!(raw, path)
    apply_preset!(raw, args)
    apply_overrides!(raw, args)
    return check_config(raw)
end

"""Write the resolved config to `GA_data/config_<timestamp>.toml` and `config_latest.toml`."""
function save_config_used(cfg::AbstractDict, dir::AbstractString)
    mkpath(dir)
    stamp = Dates.format(now(), "yyyymmdd-HHMMSS")
    path = joinpath(dir, "config_$(stamp).toml")
    for out_path in (path, joinpath(dir, "config_latest.toml"))
        open(out_path, "w") do io
            println(io, "# Config used for the run started $(now()) (defaults filled in)")
            TOML.print(io, cfg; sorted = true)
        end
    end
    return path
end

"""Command-line arguments that are not `--section.key=value` overrides."""
script_args(args = ARGS) = filter(a -> !startswith(a, "--"), args)

"""
    solver_parameters_from_config(cfg) -> SolverParameters

Simulation settings from `[solver]`, the same for every phenotype (elites
included, so their scores are comparable). Times are in ms.
"""
function solver_parameters_from_config(cfg::AbstractDict)
    solver = cfg["solver"]
    sample_interval = 1000 / solver["sampling_rate"]
    buffer = solver["buffer_period"]          # simulated but discarded, to let transients die out
    end_time = get(solver, "trial_duration_ms", 80_000) + buffer
    output_times = collect((buffer + sample_interval):sample_interval:end_time)
    return SolverParameters(solver["dt"], (0.0, end_time), output_times, cfg["ga"]["num_trials"])
end

"""
    settings_from_section(cfg, section, defaults) -> NamedTuple

The settings of one config section as a NamedTuple with the names of
`defaults` (such as `DEFAULT_MUTATION_SETTINGS`). Each value is taken from
`cfg[section]` and converted to the type of its default; keys the config
leaves out keep their default.
"""
function settings_from_section(cfg::AbstractDict, section::AbstractString, defaults::NamedTuple)
    given = get(cfg, section, Dict{String,Any}())
    return NamedTuple{keys(defaults)}(
        Tuple(convert(typeof(default), get(given, String(name), default)) for (name, default) in pairs(defaults)))
end

"""
    ga_settings_from_config(cfg; project_root) -> NamedTuple

Everything `run_ga!` needs: GA sizes from `[ga]`, the solver
parameters, the model sampling rate, the data folders (output: `[output] out_dir`,
relative to `project_root`), and the `[early_stop]`,
`[mutation]`, `[diversity]`, `[ranking]` and `[email]` settings.
"""
function ga_settings_from_config(cfg::AbstractDict; project_root::AbstractString)
    ga = cfg["ga"]
    output = get(cfg, "output", Dict{String,Any}())
    settings = (
        pop_size          = ga["population_size"],
        num_generations   = ga["num_generations"],
        n_elites_min      = ga["n_elites_min"],
        n_elites_mean     = ga["n_elites_mean"],
        n_selected        = ga["n_selected"],
        n_children        = ga["n_children"],
        n_elite_offspring = ga["n_elite_offspring"],
        seed              = get(ga, "seed", 1),
        n_top             = get(output, "n_top", 5),
        plots             = get(output, "plots", true),
        solver_parameters = solver_parameters_from_config(cfg),
        sampling_rate     = cfg["solver"]["sampling_rate"],
        project_root      = project_root,
        ga_data_dir       = path_in_project(project_root, get(output, "out_dir", "GA_data")),
        meg_data_dir      = meg_reference_dir(project_root, cfg),
        early_stop        = early_stop_from_config(cfg),
        mutation          = settings_from_section(cfg, "mutation", DEFAULT_MUTATION_SETTINGS),
        diversity         = settings_from_section(cfg, "diversity", DEFAULT_DIVERSITY_SETTINGS),
        ranking           = settings_from_section(cfg, "ranking", DEFAULT_RANKING_SETTINGS),
        width_from_generation = get(get(cfg, "fitness", Dict{String,Any}()), "width_from_generation", 0),
        email             = settings_from_section(cfg, "email", DEFAULT_EMAIL_SETTINGS),
    )
    @assert settings.n_elites_min + settings.n_elites_mean + settings.n_children <= settings.pop_size "elites + children must fit in the population"
    return settings
end
