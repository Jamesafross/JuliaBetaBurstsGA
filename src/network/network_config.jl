# config/network: the settings of the network simulations and the functional
# connectivity analysis. It is checked the same way as the GA settings in config/ga (see
# src/io/load_config.jl): unknown keys, wrong types and out-of-range values
# stop the run with a list of every problem, and any key can be overridden
# on the command line with --section.key=value.

const ORTHOGONALISATION_METHODS = ("pairwise", "symmetric", "none")

# [fit] regional_stats: the statistics that need no noise copies (the `_excess` ones are only measured when
# [fitness] stats asks for them)
const REGIONAL_STAT_NAMES = filter(!endswith("_excess"), FITNESS_STAT_NAMES)

# [fc_fit] choices (see src/network/structure_fc_fit.jl and structure_function.jl)
const FC_TARGETS = ("structure", "meg", "fmri")
const SIMILARITY_MEASURES = ("pearson", "spearman", "eigenmodes")
const EIGENMODE_BASES = ("laplacian", "adjacency")

# [analysis] fc_measure: the matrices of `functional_connectivity` that figures and summaries can show
const FC_MEASURE_NAMES = Dict("coherence" => "beta coherence", "imaginary_coherence" => "beta imaginary coherence",
                              "aec" => "beta AEC")

const NETWORK_CONFIG_SCHEMA = Dict{String,Vector{ConfigKey}}(
    "model" => [
        # a phenotype<i>.json file, or a GA_data/generations/Gen<g> folder (its best
        # phenotype by mean fitness is used)
        ConfigKey("phenotype", String, REQUIRED),
    ],
    "connectome" => [
        ConfigKey("dir", String, "data/connectome"),
        ConfigKey("region_order", String, "nottingham"; check = in(("nottingham", "aal", "as_saved")),
                  rule = "\"nottingham\", \"aal\" or \"as_saved\" (any parcellation, in its saved order)"),
        ConfigKey("weight_transform", String, "log"; check = in(("log", "none", "power")),
                  rule = "\"log\", \"none\" or \"power\""),
        ConfigKey("weight_exponent", Float64, 1.0; check = x -> 0 <= x < Inf, rule = "≥ 0"),
        ConfigKey("weight_normalisation", String, "mean_input";
                  check = in(("mean_input", "region_input", "max", "none")),
                  rule = "\"mean_input\", \"region_input\", \"max\" or \"none\""),
        ConfigKey("homotopic_boost", Float64, 0.0; check = x -> 0 <= x < Inf, rule = "≥ 0 (0 = off)"),
    ],
    "coupling" => [
        ConfigKey("global_coupling", Float64, 1.0; check = >=(0), rule = "≥ 0"),
        ConfigKey("conduction_velocity", Float64, 10.0; check = >(0), rule = "> 0 (m/s; inf for no delays)"),
        ConfigKey("to_excitatory", Float64, 1.0; check = >=(0), rule = "≥ 0"),
        ConfigKey("to_inhibitory", Float64, 0.0; check = >=(0), rule = "≥ 0"),
        ConfigKey("coupling_step_ms", Float64, 0.1; check = >(0), rule = "> 0"),
    ],
    "inhibitory_plasticity" => [
        # each region tunes its η_0E or κSEI to a target excitatory rate (see network_plasticity.jl)
        ConfigKey("enabled", Bool, false),
        ConfigKey("rule", String, "inhibition"; check = in(("excitability", "inhibition")),
                  rule = "\"excitability\" (tunes η_0E) or \"inhibition\" (tunes κSEI)"),
        ConfigKey("learning_rate", Float64, 0.0; check = >=(0), rule = "≥ 0 (0 = the rule's default)"),
        ConfigKey("target_rate_hz", Float64, 0.0; check = >=(0), rule = "≥ 0 (0 = the uncoupled region's own rate)"),
        ConfigKey("burn_in_ms", Float64, 60_000.0; check = >=(4000), rule = "≥ 4000"),
    ],
    "simulation" => [
        ConfigKey("dt", Float64, 0.01; check = >(0), rule = "> 0"),
        ConfigKey("buffer_ms", Float64, 30_000.0; check = >=(0), rule = "≥ 0"),
        ConfigKey("duration_ms", Float64, 240_000.0; check = >(0), rule = "> 0"),
        ConfigKey("sampling_rate", Float64, 500.0; check = >(0), rule = "> 0"),
        ConfigKey("seed", Int, 1),
    ],
    "analysis" => [
        ConfigKey("band", Vector{Float64}, [13.0, 30.0];
                  check = b -> length(b) == 2 && 0 < b[1] < b[2], rule = "[low, high] with 0 < low < high"),
        ConfigKey("fc_measure", String, "aec"; check = in(keys(FC_MEASURE_NAMES)),
                  rule = "\"aec\", \"coherence\" or \"imaginary_coherence\""),
        ConfigKey("orthogonalisation", String, "pairwise"; check = in(ORTHOGONALISATION_METHODS),
                  rule = join(repr.(ORTHOGONALISATION_METHODS), ", ")),
        ConfigKey("envelope_window_s", Float64, 1.0; check = >=(0), rule = "≥ 0"),
        ConfigKey("bursts", Bool, true),
        ConfigKey("meg_fc", String, "meg_data/meg_functional_connectivity.jld2"),
    ],
    "heterogeneity" => [
        # random spread: parameter names, and each one's standard deviation as
        # a fraction of its GA range
        ConfigKey("spread_parameters", Vector{String}, String[]; check = v -> all(in(string.(ALL_PARAMS)), v),
                  rule = "model parameter names ($(join(ALL_PARAMS, ", ")))"),
        ConfigKey("spread", Vector{Float64}, Float64[]; check = v -> all(>=(0), v), rule = "all ≥ 0"),
        # regional map: file with one value per region, parameter names, and
        # each one's scaling (p = p0 * (1 + scaling * map), map rescaled to [0, 1])
        ConfigKey("map_file", String, ""),
        ConfigKey("map_parameters", Vector{String}, String[]; check = v -> all(in(string.(ALL_PARAMS)), v),
                  rule = "model parameter names ($(join(ALL_PARAMS, ", ")))"),
        ConfigKey("map_scaling", Vector{Float64}, Float64[]),
        # regional_parameters.csv of a fit region by region: each region's own values
        ConfigKey("region_file", String, ""),
        ConfigKey("seed", Int, 1),
    ],
    "fit" => [
        # network_fit.jl: CMA-ES fit of the network to the MEG burst statistics
        ConfigKey("out_dir", String, "Network_fit"),
        ConfigKey("local_parameters", Vector{String}, ["η_0E", "η_0I", "σE", "σI"];
                  check = v -> all(in(string.(ALL_PARAMS)), v) && allunique(v),
                  rule = "distinct model parameter names ($(join(ALL_PARAMS, ", ")))"),
        ConfigKey("regional_parameters", Vector{String}, String[];
                  check = v -> all(in(string.(ALL_PARAMS)), v) && allunique(v),
                  rule = "distinct model parameter names ($(join(ALL_PARAMS, ", ")))"),
        ConfigKey("regional_stats", Vector{String}, String[];
                  check = v -> allunique(v) && all(in(REGIONAL_STAT_NAMES), v),
                  rule = "distinct, from $(join(REGIONAL_STAT_NAMES, ", ")) (empty = those of [fitness] stats)"),
        ConfigKey("regional_weights", Vector{Float64}, Float64[]; check = v -> all(>=(0), v),
                  rule = "all ≥ 0, one per regional_stats (empty = all 1)"),
        ConfigKey("difference_weight", Float64, 0.1; check = >=(0), rule = "≥ 0"),
        ConfigKey("fit_to_inhibitory", Bool, false),
        ConfigKey("spread_parameters", Vector{String}, ["η_0E", "η_0I"];
                  check = v -> all(in(string.(ALL_PARAMS)), v) && allunique(v),
                  rule = "distinct model parameter names ($(join(ALL_PARAMS, ", ")))"),
        ConfigKey("global_coupling_range", Vector{Float64}, [0.0, 4.0];
                  check = r -> length(r) == 2 && 0 <= r[1] < r[2], rule = "[low, high] with 0 ≤ low < high"),
        ConfigKey("start_global_coupling", Float64, 0.0; check = >=(0), rule = "≥ 0"),
        ConfigKey("fixed_coupling", Bool, false),
        ConfigKey("fit_weight_exponent", Bool, false),
        ConfigKey("weight_exponent_range", Vector{Float64}, [0.0, 1.0];
                  check = r -> length(r) == 2 && 0 <= r[1] < r[2] < Inf, rule = "[low, high] with 0 ≤ low < high < inf"),
        ConfigKey("conduction_velocity_range", Vector{Float64}, [2.0, 20.0];
                  check = r -> length(r) == 2 && 0 < r[1] < r[2] < Inf, rule = "[low, high] with 0 < low < high < inf"),
        ConfigKey("max_spread", Float64, 0.2; check = >(0), rule = "> 0"),
        ConfigKey("start_spread", Float64, 0.03; check = >=(0), rule = "≥ 0"),
        ConfigKey("num_generations", Int, 30; check = >=(1), rule = "≥ 1"),
        ConfigKey("population_size", Int, 0; check = x -> x == 0 || x >= 2, rule = "0 (default) or ≥ 2"),
        ConfigKey("start_sigma", Float64, 0.03; check = >(0), rule = "> 0"),
        ConfigKey("num_trials", Int, 1; check = >=(1), rule = "≥ 1"),
        ConfigKey("evaluate_mean", Bool, true),
        ConfigKey("save_fc", Bool, true),
        ConfigKey("fc_weight", Float64, 0.0; check = >=(0), rule = "≥ 0"),
        ConfigKey("fc_pattern_weight", Float64, 0.0; check = >=(0), rule = "≥ 0"),
        ConfigKey("fc_ssim_weight", Float64, 0.0; check = >=(0), rule = "≥ 0"),
        ConfigKey("beta_weight", Float64, 0.0; check = >=(0), rule = "≥ 0"),
        ConfigKey("beta_target", Float64, 0.67; check = x -> 0 < x <= 1, rule = "in (0, 1]"),
        ConfigKey("seed", Int, 1),
    ],
    "fc_fit" => [
        # fc_fit.jl: CMA-ES fit of the network's beta FC to the structure, the MEG FC or the fMRI FC
        ConfigKey("out_dir", String, "FC_fit"),
        ConfigKey("target", String, "structure"; check = in(FC_TARGETS),
                  rule = join(repr.(FC_TARGETS), ", ")),
        ConfigKey("measure", String, "pearson"; check = in(SIMILARITY_MEASURES),
                  rule = join(repr.(SIMILARITY_MEASURES), ", ")),
        ConfigKey("eigenmode_basis", String, "laplacian"; check = in(EIGENMODE_BASES),
                  rule = join(repr.(EIGENMODE_BASES), " or ")),
        ConfigKey("n_eigenmodes", Int, 0; check = >=(0), rule = "≥ 0 (0 = all)"),
        ConfigKey("duration_ms", Float64, 120_000.0; check = >(0), rule = "> 0"),
        ConfigKey("local_parameters", Vector{String}, String[];
                  check = v -> all(in(string.(ALL_PARAMS)), v) && allunique(v),
                  rule = "distinct model parameter names ($(join(ALL_PARAMS, ", ")))"),
        ConfigKey("spread_parameters", Vector{String}, String[];
                  check = v -> all(in(string.(ALL_PARAMS)), v) && allunique(v),
                  rule = "distinct model parameter names ($(join(ALL_PARAMS, ", ")))"),
        ConfigKey("global_coupling_range", Vector{Float64}, [0.0, 4.0];
                  check = r -> length(r) == 2 && 0 <= r[1] < r[2], rule = "[low, high] with 0 ≤ low < high"),
        ConfigKey("conduction_velocity_range", Vector{Float64}, [2.0, 20.0];
                  check = r -> length(r) == 2 && 0 < r[1] < r[2] < Inf, rule = "[low, high] with 0 < low < high < inf"),
        ConfigKey("max_spread", Float64, 0.2; check = >(0), rule = "> 0"),
        ConfigKey("start_spread", Float64, 0.03; check = >=(0), rule = "≥ 0"),
        ConfigKey("num_generations", Int, 20; check = >=(1), rule = "≥ 1"),
        ConfigKey("population_size", Int, 0; check = x -> x == 0 || x >= 2, rule = "0 (default) or ≥ 2"),
        ConfigKey("start_sigma", Float64, 0.2; check = >(0), rule = "> 0"),
        ConfigKey("num_trials", Int, 1; check = >=(1), rule = "≥ 1"),
        ConfigKey("evaluate_mean", Bool, true),
        ConfigKey("plots", Bool, true),
        ConfigKey("bold_tr_s", Float64, 0.6; check = >=(0), rule = "≥ 0 (0 = beta AEC as for the MEG)"),
        ConfigKey("seed", Int, 1),
    ],
    "sweep" => [
        ConfigKey("global_coupling", Vector{Float64}, [0.0, 0.5, 1.0, 2.0, 4.0, 8.0];
                  check = v -> !isempty(v) && all(>=(0), v), rule = "non-empty, all ≥ 0"),
        ConfigKey("conduction_velocity", Vector{Float64}, [2.0, 4.0, 6.0, 10.0, 20.0];
                  check = v -> !isempty(v) && all(>(0), v), rule = "non-empty, all > 0"),
        ConfigKey("homotopic_boost", Vector{Float64}, Float64[];
                  check = v -> all(x -> 0 <= x < Inf, v) && allunique(v),
                  rule = "all ≥ 0, no repeats (empty = [connectome] homotopic_boost only)"),
        ConfigKey("duration_ms", Float64, 60_000.0; check = >(0), rule = "> 0"),
        ConfigKey("num_trials", Int, 1; check = >=(1), rule = "≥ 1"),
        ConfigKey("bursts", Bool, false),
    ],
    "node_differences" => [
        ConfigKey("parameter", String, "η_0E"; check = in(string.(ALL_PARAMS)),
                  rule = "a model parameter name ($(join(ALL_PARAMS, ", ")))"),
        ConfigKey("spread", Vector{Float64}, [0.0, 0.01, 0.02, 0.03];
                  check = v -> !isempty(v) && all(>=(0), v) && allunique(v), rule = "non-empty, all ≥ 0, no repeats"),
        ConfigKey("num_patterns", Int, 3; check = >=(1), rule = "≥ 1"),
    ],
)

"""
    check_network_config(raw) -> Dict

Check the parsed network settings against `NETWORK_CONFIG_SCHEMA`, fill in
defaults, and throw a `ConfigError` listing every problem.
"""
function check_network_config(raw::AbstractDict)
    problems = String[]
    for section in keys(raw)
        haskey(NETWORK_CONFIG_SCHEMA, section) || push!(problems,
            "unknown section [$section] (known: $(join(sort(collect(keys(NETWORK_CONFIG_SCHEMA))), ", ")))")
    end
    checked = Dict{String,Any}()
    for (section, schema) in NETWORK_CONFIG_SCHEMA
        given = get(raw, section, Dict{String,Any}())
        known_names = [key.name for key in schema]
        for name in keys(given)
            name in known_names || push!(problems, "unknown key $section.$name (known: $(join(known_names, ", ")))")
        end
        values = Dict{String,Any}()
        for key in schema
            if !haskey(given, key.name)
                key.default === REQUIRED ? push!(problems, "missing required key $section.$(key.name)") :
                                           (values[key.name] = deepcopy(key.default))
                continue
            end
            value = _convert(key.type, given[key.name])
            if value === nothing
                push!(problems, "$section.$(key.name) = $(repr(given[key.name])) should be $(key.type)")
            elseif !key.check(value)
                push!(problems, "$section.$(key.name) = $(repr(value)) must be $(key.rule)")
            else
                values[key.name] = value
            end
        end
        checked[section] = values
    end
    if isempty(problems)
        h = checked["heterogeneity"]
        length(h["spread"]) == length(h["spread_parameters"]) ||
            push!(problems, "heterogeneity: give one spread value per entry of spread_parameters")
        length(h["map_scaling"]) == length(h["map_parameters"]) ||
            push!(problems, "heterogeneity: give one map_scaling value per entry of map_parameters")
        isempty(h["map_parameters"]) || !isempty(h["map_file"]) ||
            push!(problems, "heterogeneity: map_parameters are set but map_file is empty")
        connectome = checked["connectome"]
        connectome["weight_transform"] == "power" || connectome["weight_exponent"] == 1 ||
            push!(problems, "connectome: weight_exponent is only used with weight_transform = \"power\", so set that too")
        f = checked["fit"]
        f["start_spread"] <= f["max_spread"] || push!(problems, "fit: start_spread must be ≤ max_spread")
        for weight in ("fc_weight", "fc_pattern_weight", "fc_ssim_weight")
            f[weight] == 0 || f["save_fc"] || push!(problems, "fit: $weight > 0 needs save_fc = true")
        end
        if f["fixed_coupling"]
            # without coupling the regions are separate nodes, which only makes sense if they differ
            f["start_global_coupling"] > 0 || !isempty(f["regional_parameters"]) ||
                push!(problems, "fit: fixed_coupling = true holds the coupling at start_global_coupling, so set that above 0")
            isempty(f["local_parameters"]) && isempty(f["spread_parameters"]) && isempty(f["regional_parameters"]) &&
                !f["fit_weight_exponent"] &&
                push!(problems, "fit: fixed_coupling = true with no local_parameters or spread_parameters leaves nothing to fit")
        end
        if f["fit_weight_exponent"]
            connectome["weight_transform"] == "power" ||
                push!(problems, "fit: fit_weight_exponent needs [connectome] weight_transform = \"power\"")
            connectome["weight_normalisation"] in ("mean_input", "region_input") ||
                push!(problems, "fit: fit_weight_exponent needs [connectome] weight_normalisation = \"mean_input\" or " *
                                "\"region_input\"; otherwise the exponent also changes the total input, which is what G does")
            f["weight_exponent_range"][1] <= connectome["weight_exponent"] <= f["weight_exponent_range"][2] ||
                push!(problems, "fit: the search starts at [connectome] weight_exponent, so set that inside weight_exponent_range")
            isempty(f["regional_parameters"]) ||
                push!(problems, "fit: fit_weight_exponent cannot be combined with regional_parameters")
        end
        isempty(f["regional_parameters"]) || f["fixed_coupling"] ||
            push!(problems, "fit: regional_parameters are fitted at one coupling and velocity, so set fixed_coupling = true")
        isempty(f["regional_parameters"]) || !checked["inhibitory_plasticity"]["enabled"] ||
            push!(problems, "fit: regional_parameters cannot be combined with inhibitory_plasticity, which tunes the regions itself")
        isempty(f["regional_stats"]) || !isempty(f["regional_parameters"]) ||
            push!(problems, "fit: regional_stats only counts in a fit region by region, so set regional_parameters too")
        length(f["regional_weights"]) in (0, length(f["regional_stats"])) ||
            push!(problems, "fit: give one of regional_weights per statistic in regional_stats")
        if f["fit_to_inhibitory"]
            isempty(f["regional_parameters"]) &&
                push!(problems, "fit: fit_to_inhibitory only works in a fit region by region, so set regional_parameters too")
            checked["coupling"]["to_inhibitory"] <= 1 ||
                push!(problems, "fit: fit_to_inhibitory searches between 0 and 1, so start at a [coupling] to_inhibitory of at most 1")
        end
        c = checked["fc_fit"]
        c["start_spread"] <= c["max_spread"] || push!(problems, "fc_fit: start_spread must be ≤ max_spread")
        c["measure"] != "eigenmodes" || c["target"] == "structure" ||
            push!(problems, "fc_fit: measure = \"eigenmodes\" compares with the structural eigenmodes, so needs target = \"structure\"")
    end
    isempty(problems) || throw(ConfigError(problems))
    return checked
end

"""
    load_network_config(path = NETWORK_CONFIG_DIR; args = String[], use_local = true) -> Dict

Read the network settings (the files in config/network, or one TOML file
such as the `network.toml` a run saved; see `read_config_files`), then
`network.local.toml` if it exists (its keys win; see `merge_local_config!`),
apply `--section.key=value` overrides from `args` and check the result.
"""
function load_network_config(path::AbstractString = NETWORK_CONFIG_DIR; args = String[], use_local::Bool = true)
    raw = read_config_files(path)
    use_local && merge_local_config!(raw, path)
    apply_overrides!(raw, args)
    return check_network_config(raw)
end

"""The `NetworkSettings` described by a checked network config."""
function network_settings_from_config(config::AbstractDict; duration_ms = config["simulation"]["duration_ms"],
                                      global_coupling = config["coupling"]["global_coupling"],
                                      conduction_velocity = config["coupling"]["conduction_velocity"])
    coupling, simulation = config["coupling"], config["simulation"]
    return NetworkSettings(;
        global_coupling, conduction_velocity, duration_ms,
        coupling_to_excitatory = coupling["to_excitatory"],
        coupling_to_inhibitory = coupling["to_inhibitory"],
        coupling_step_ms = coupling["coupling_step_ms"],
        dt = simulation["dt"],
        buffer_ms = simulation["buffer_ms"],
        sampling_rate = simulation["sampling_rate"])
end

"""The `HomeostaticPlasticity` described by a checked network config (target rate from Hz to per ms)."""
function plasticity_from_config(config::AbstractDict)
    p = config["inhibitory_plasticity"]
    return HomeostaticPlasticity(;
        enabled = p["enabled"], rule = p["rule"], burn_in_ms = p["burn_in_ms"],
        learning_rate = p["learning_rate"] == 0 ? PLASTICITY_RULES[p["rule"]].learning_rate : p["learning_rate"],
        target_rate = p["target_rate_hz"] == 0 ? nothing : p["target_rate_hz"] / 1000)
end

"""
    check_parameter_names(config, names)

Stop if a list of model parameters in the config (`spread_parameters`, `regional_parameters`, ...)
has one that is not in `names`, such as one of the third population's when the regions have two.
"""
function check_parameter_names(config::AbstractDict, names)
    for (section, settings) in config, (key, value) in settings
        key == "parameter" || endswith(key, "_parameters") || continue
        for name in vcat(value)
            Symbol(name) in names || error("[$section] $key has $name, but the starting phenotype has no third population")
        end
    end
end

"""
    load_phenotype_parameters(path) -> (params, description)

Model parameters from a `phenotype<i>.json` file, or, for a `Gen<g>` folder,
from its phenotype with the best (lowest) mean fitness. A run folder (e.g.
`GA_data_pooled`) means its latest finished generation.
"""
function load_phenotype_parameters(path::AbstractString)
    path = find_generation_path(path)   # GA_data/Gen70 also finds GA_data/generations/Gen70
    ispath(path) || error("no phenotype at $path (a phenotype<i>.json file, a Gen<g> folder or a run folder such as GA_data_pooled)")
    if isdir(path) && !occursin(r"^Gen\d+$", basename(normpath(path)))
        # a run folder: its latest finished generation
        latest = latest_generation(path)
        latest === nothing && error("no finished generation in $path")
        path = generation_dir(path, latest)
    end
    if isdir(path)
        json_files = String[]
        for folder in readdir(path; join = true)
            isdir(folder) && startswith(basename(folder), "Phenotype") || continue
            number = basename(folder)[length("Phenotype") + 1:end]
            file = joinpath(folder, "phenotype$(number).json")
            isfile(file) && push!(json_files, file)
        end
        isempty(json_files) && error("no Phenotype*/phenotype*.json files in $path")
        function mean_fitness(file)
            history = Float64.(JSON3.read(read(file, String)).fitness_history)
            return isempty(history) ? Inf : mean(history)
        end
        path = json_files[argmin(mean_fitness.(json_files))]
    end
    phenotype = JSON3.read(read(path, String))
    # S's parameters are not in files from before it existed
    params = MassModelParameters(; (name => Float64(phenotype.params[name])
                                    for name in ALL_PARAMS
                                    if name in GA_PARAM_ORDER || haskey(phenotype.params, name))...)
    return params, path
end

"""
    save_start_phenotype(out_dir, phenotype_file)

Record in `out_dir` which phenotype a run used: `start_phenotype.txt` holds
the full path of its file, `start_phenotype.json` is a copy of it (`network.toml`
only has what was asked for, which can be a whole run folder). A fit that is
carried on keeps the phenotype it began with, so in a folder with a
`fit_state.json` nothing is written.
"""
function save_start_phenotype(out_dir::AbstractString, phenotype_file::AbstractString)
    isfile(joinpath(out_dir, "fit_state.json")) && return nothing
    write(joinpath(out_dir, "start_phenotype.txt"), abspath(phenotype_file) * "\n")
    cp(phenotype_file, joinpath(out_dir, "start_phenotype.json"); force = true)
    return nothing
end

"""The `HeterogeneitySettings` described by a checked network config."""
function heterogeneity_settings_from_config(config::AbstractDict)
    h = config["heterogeneity"]
    return HeterogeneitySettings(;
        spread_parameters = Symbol.(h["spread_parameters"]), spread = h["spread"],
        map_file = h["map_file"], map_parameters = Symbol.(h["map_parameters"]),
        map_scaling = h["map_scaling"], seed = h["seed"],
        region_file = h["region_file"])
end
