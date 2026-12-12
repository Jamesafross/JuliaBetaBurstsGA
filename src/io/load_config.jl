using TOML

# ---------------------------------------------------------------------------
# config.toml schema: every section and key the code knows, with its type,
# its default (or REQUIRED) and a range check. Unknown sections or keys
# (typos), missing required keys, wrong types and out-of-range values all
# fail when the config is loaded, before any simulation starts.
# ---------------------------------------------------------------------------

const REQUIRED = :required

struct ConfigKey
    name::String
    type::Type
    default::Any
    check::Function
    rule::String
end
ConfigKey(name, type, default; check = _ -> true, rule = "") = ConfigKey(name, type, default, check, rule)

const FITNESS_STAT_NAMES = ("duration", "power", "num_bursts", "interval")

const CONFIG_SCHEMA = Dict{String,Vector{ConfigKey}}(
    # stage each phenotype's trials and drop clearly bad ones early (evaluate_generation.jl)
    "early_stop" => [
        ConfigKey("enabled", Bool, true),
        ConfigKey("first_trials", Int, 8; check = >=(1), rule = "≥ 1"),
        ConfigKey("margin", Float64, 1.5; check = >=(1), rule = "≥ 1"),
        ConfigKey("reference_quantile", Float64, 0.75; check = x -> 0 <= x <= 1, rule = "between 0 and 1"),
        ConfigKey("min_reference", Int, 5; check = >=(1), rule = "≥ 1"),
    ],
    # how parameters are coded as genes in [0, 1] (genotype_coding.jl)
    "genotype" => [
        ConfigKey("log_scale", Vector{String}, String.(collect(DEFAULT_LOG_SCALED));
                  check = allunique, rule = "no repeats"),
    ],
    "ga" => [
        ConfigKey("num_generations", Int, REQUIRED; check = >=(1), rule = "≥ 1"),
        ConfigKey("population_size", Int, REQUIRED; check = >=(2), rule = "≥ 2"),
        ConfigKey("num_trials", Int, REQUIRED; check = >=(1), rule = "≥ 1"),
        ConfigKey("seed", Int, 1),
        ConfigKey("n_elites_min", Int, REQUIRED; check = >=(1), rule = "≥ 1"),
        ConfigKey("n_elites_mean", Int, REQUIRED; check = >=(0), rule = "≥ 0"),
        ConfigKey("n_selected", Int, REQUIRED; check = >=(2), rule = "≥ 2"),
        ConfigKey("n_children", Int, REQUIRED; check = >=(0), rule = "≥ 0"),
        ConfigKey("n_elite_offspring", Int, REQUIRED; check = >=(0), rule = "≥ 0"),
        # not used by the code (mutation adapts, crossover is 0.9); kept for old configs
        ConfigKey("mutation_rate", Float64, 0.05),
        ConfigKey("crossover_rate", Float64, 0.8),
    ],
    "solver" => [
        ConfigKey("dt", Float64, REQUIRED; check = >(0), rule = "> 0"),
        ConfigKey("buffer_period", Float64, REQUIRED; check = >=(0), rule = "≥ 0"),
        ConfigKey("sampling_rate", Float64, REQUIRED; check = >(0), rule = "> 0"),
        ConfigKey("trial_duration_ms", Float64, 80_000.0; check = >(0), rule = "> 0"),
    ],
    "hmm" => [
        ConfigKey("new_fs", Float64, 100.0; check = >(0), rule = "> 0"),
        ConfigKey("trial_length", Float64, 4.0; check = >(0), rule = "> 0"),
        ConfigKey("lags", Int, 11; check = >=(1), rule = "≥ 1"),
        ConfigKey("n_states", Int, 3; check = >=(2), rule = "≥ 2"),
        ConfigKey("dirichlet_diag", Float64, 10.0; check = >(0), rule = "> 0"),
        ConfigKey("gamma_thresh", Float64, 2 / 3; check = x -> 0 < x < 1, rule = "between 0 and 1"),
        ConfigKey("band", Vector{Float64}, [13.0, 30.0];
                  check = b -> length(b) == 2 && 0 < b[1] < b[2], rule = "[low, high] with 0 < low < high"),
        ConfigKey("seed", Int, 1),
    ],
    "meg" => [
        ConfigKey("sampling_rate", Float64, 600.0; check = >(0), rule = "> 0"),
        ConfigKey("variable", String, ""),
    ],
    "fitness" => [
        ConfigKey("stats", Vector{String}, ["duration", "power", "num_bursts"];
                  check = v -> !isempty(v) && allunique(v) && all(in(FITNESS_STAT_NAMES), v),
                  rule = "non-empty, from $(join(FITNESS_STAT_NAMES, ", "))"),
        ConfigKey("scale", String, "meg_std"; check = in(("meg_std", "meg_mean", "none")),
                  rule = "\"meg_std\", \"meg_mean\" or \"none\""),
        ConfigKey("weights", Vector{Float64}, Float64[]; check = v -> all(>=(0), v), rule = "all ≥ 0"),
    ],
    "output" => [
        ConfigKey("save_timeseries", Bool, false),
        ConfigKey("n_top", Int, 5; check = >=(1), rule = "≥ 1"),
        ConfigKey("plots", Bool, true),
    ],
    # parameter sweep (sweep.jl): no selection, for parameter/statistic associations
    "sweep" => [
        ConfigKey("n_samples", Int, 2000; check = >=(2), rule = "≥ 2"),
        ConfigKey("num_trials", Int, 10; check = >=(0), rule = "≥ 0 (0: ga.num_trials)"),
        ConfigKey("trial_duration_ms", Float64, 60_000.0; check = >=(0), rule = "≥ 0 (0: solver.trial_duration_ms)"),
        ConfigKey("design", String, "lhs"; check = in(("lhs", "random")), rule = "\"lhs\" or \"random\""),
        ConfigKey("seed", Int, 1),
        ConfigKey("common_noise", Bool, true),
        ConfigKey("concurrent", Int, 0; check = >=(0), rule = "≥ 0 (0: automatic)"),
        ConfigKey("out_dir", String, "Sweep_data"; check = !isempty, rule = "non-empty"),
        ConfigKey("center", String, ""),
        ConfigKey("width", Float64, 1.0; check = x -> 0 < x <= 1, rule = "in (0, 1]"),
        ConfigKey("vary", Vector{String}, String[]),
    ],
)

struct ConfigError <: Exception
    msgs::Vector{String}
end
Base.showerror(io::IO, e::ConfigError) =
    print(io, "invalid config:\n", join(("  - " * m for m in e.msgs), "\n"))

_convert(::Type{Float64}, x::Real) = Float64(x)
_convert(::Type{Int}, x::Integer) = Int(x)
_convert(::Type{Int}, x::AbstractFloat) = isinteger(x) ? Int(x) : nothing
_convert(::Type{Bool}, x::Bool) = x
_convert(::Type{String}, x::AbstractString) = String(x)
_convert(::Type{Vector{Float64}}, x::AbstractVector) = all(v -> v isa Real, x) ? Float64.(x) : nothing
_convert(::Type{Vector{String}}, x::AbstractVector) = all(v -> v isa AbstractString, x) ? String.(x) : nothing
_convert(::Type, x) = nothing

"""
    check_config(raw::AbstractDict) -> Dict{String,Any}

Check a parsed config against `CONFIG_SCHEMA`: reject unknown sections and
keys, require the required keys, convert types, fill in defaults and check
ranges and cross-key rules. Throws a `ConfigError` listing every problem.
"""
function check_config(raw::AbstractDict)
    errs = String[]
    out = Dict{String,Any}()
    for sec in keys(raw)
        haskey(CONFIG_SCHEMA, sec) ||
            push!(errs, "unknown section [$sec] (known: $(join(sort(collect(keys(CONFIG_SCHEMA))), ", ")))")
    end
    for (sec, schema) in CONFIG_SCHEMA
        given = get(raw, sec, Dict{String,Any}())
        given isa AbstractDict || (push!(errs, "[$sec] must be a table"); continue)
        names = [k.name for k in schema]
        for k in keys(given)
            k in names || push!(errs, "unknown key $sec.$k (known: $(join(names, ", ")))")
        end
        d = Dict{String,Any}()
        for k in schema
            if !haskey(given, k.name)
                k.default === REQUIRED ? push!(errs, "missing required key $sec.$(k.name)") :
                                         (d[k.name] = deepcopy(k.default))
                continue
            end
            v = _convert(k.type, given[k.name])
            if v === nothing
                push!(errs, "$sec.$(k.name) = $(repr(given[k.name])) should be $(k.type)")
            elseif !k.check(v)
                push!(errs, "$sec.$(k.name) = $(repr(v)) must be $(k.rule)")
            else
                d[k.name] = v
            end
        end
        out[sec] = d
    end
    isempty(errs) && append!(errs, cross_checks(out))
    isempty(errs) || throw(ConfigError(errs))
    return out
end

function cross_checks(c)
    errs = String[]
    for m in log_scale_problems(c["genotype"]["log_scale"])
        push!(errs, "genotype.log_scale: $m")
    end
    es = c["early_stop"]
    !es["enabled"] || es["first_trials"] < c["ga"]["num_trials"] || push!(errs,
        "early_stop.first_trials ($(es["first_trials"])) must be below ga.num_trials ($(c["ga"]["num_trials"])), or set early_stop.enabled = false")
    g, s, h, f = c["ga"], c["solver"], c["hmm"], c["fitness"]
    nel = g["n_elites_min"] + g["n_elites_mean"]
    nel + g["n_children"] <= g["population_size"] || push!(errs,
        "ga: n_elites_min + n_elites_mean + n_children = $(nel + g["n_children"]) exceeds population_size = $(g["population_size"])")
    g["n_elite_offspring"] <= g["n_children"] ||
        push!(errs, "ga: n_elite_offspring ($(g["n_elite_offspring"])) exceeds n_children ($(g["n_children"]))")
    g["n_selected"] <= g["population_size"] ||
        push!(errs, "ga: n_selected ($(g["n_selected"])) exceeds population_size")
    saveat = 1000 / s["sampling_rate"]
    on_grid(x) = abs(x / s["dt"] - round(x / s["dt"])) < 1e-6
    on_grid(saveat) && on_grid(s["buffer_period"]) || push!(errs,
        "solver: the sample interval ($(saveat) ms) and buffer_period must be multiples of dt ($(s["dt"]) ms)")
    s["sampling_rate"] >= h["new_fs"] || push!(errs,
        "solver.sampling_rate ($(s["sampling_rate"]) Hz) is below hmm.new_fs ($(h["new_fs"]) Hz)")
    h["band"][2] < h["new_fs"] / 2 ||
        push!(errs, "hmm.band upper edge must be below new_fs / 2 = $(h["new_fs"] / 2) Hz")
    s["trial_duration_ms"] / 1000 >= 2 * h["trial_length"] || push!(errs,
        "solver.trial_duration_ms is shorter than two HMM dummy trials (hmm.trial_length = $(h["trial_length"]) s)")
    sw = c["sweep"]
    sdur = sw["trial_duration_ms"] > 0 ? sw["trial_duration_ms"] : s["trial_duration_ms"]
    sdur / 1000 >= 2 * h["trial_length"] || push!(errs,
        "sweep.trial_duration_ms is shorter than two HMM dummy trials (hmm.trial_length = $(h["trial_length"]) s)")
    for v in sw["vary"]
        v in string.(GA_PARAM_ORDER) || push!(errs, "sweep.vary: unknown parameter \"$v\"")
    end
    w = f["weights"]
    isempty(w) && (f["weights"] = ones(length(f["stats"])))
    length(f["weights"]) == length(f["stats"]) ||
        push!(errs, "fitness.weights has $(length(w)) entries for $(length(f["stats"])) stats")
    return errs
end

"""
    apply_overrides!(raw, args) -> remaining args

Apply command-line overrides of the form `--section.key=value` (the value is
read as a TOML value, so `--ga.population_size=200`, `--output.plots=false`,
`--fitness.scale=none` or `--hmm.band=[15,25]` all work). Other arguments are
returned unchanged.
"""
function apply_overrides!(raw::AbstractDict, args)
    rest = String[]
    for a in args
        m = match(r"^--([A-Za-z_]+)\.([A-Za-z_]+)=(.*)$", a)
        if m === nothing
            startswith(a, "--") && throw(ConfigError(["cannot read option $a; use --section.key=value"]))
            push!(rest, a)
            continue
        end
        sec, key, val = m.captures
        v = try
            TOML.parse("v = $val")["v"]
        catch
            String(val)
        end
        get!(raw, sec, Dict{String,Any}())[key] = v
    end
    return rest
end

"""
    load_config(path = <project>/config.toml; args = String[]) -> Dict

Read config.toml, apply `--section.key=value` overrides from `args`, and
check it (see `check_config`). The result has every key, with defaults
filled in.
"""
function load_config(path::AbstractString = normpath(joinpath(@__DIR__, "..", "..", "config.toml"));
                     args = String[])
    raw = TOML.parsefile(path)
    apply_overrides!(raw, args)
    return check_config(raw)
end

"""Write the resolved config to `GA_data/config_<timestamp>.toml` and `config_latest.toml`."""
function save_config_used(cfg::AbstractDict, dir::AbstractString)
    mkpath(dir)
    stamp = Dates.format(now(), "yyyymmdd-HHMMSS")
    path = joinpath(dir, "config_$(stamp).toml")
    for p in (path, joinpath(dir, "config_latest.toml"))
        open(p, "w") do io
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
    s  = cfg["solver"]
    fs = s["sampling_rate"]
    saveat = 1000 / fs
    buffer = s["buffer_period"]
    tmax = get(s, "trial_duration_ms", 80_000) + buffer
    return SolverParameters(
        s["dt"], (0.0, tmax), collect(buffer+saveat:saveat:tmax), cfg["ga"]["num_trials"])
end

"""
    ga_settings_from_config(cfg; project_root) -> NamedTuple

Everything `run_ga!` needs: GA sizes from `[ga]`, the solver parameters,
the model sampling rate, and the data folders.
"""
function ga_settings_from_config(cfg::AbstractDict; project_root::AbstractString)
    g = cfg["ga"]
    out = get(cfg, "output", Dict{String,Any}())
    s = (
        pop_size          = g["population_size"],
        num_generations   = g["num_generations"],
        n_elites_min      = g["n_elites_min"],
        n_elites_mean     = g["n_elites_mean"],
        n_selected        = g["n_selected"],
        n_children        = g["n_children"],
        n_elite_offspring = g["n_elite_offspring"],
        seed              = get(g, "seed", 1),
        n_top             = get(out, "n_top", 5),
        plots             = get(out, "plots", true),
        solver_parameters = solver_parameters_from_config(cfg),
        sampling_rate     = cfg["solver"]["sampling_rate"],
        project_root      = project_root,
        ga_data_dir       = joinpath(project_root, "GA_data"),
        meg_data_dir      = joinpath(project_root, "meg_data"),
        early_stop        = early_stop_from_config(cfg),
    )
    @assert s.n_elites_min + s.n_elites_mean + s.n_children <= s.pop_size "elites + children must fit in the population"
    return s
end
