# Reading the GA settings (config/ga): the schema of every setting, checking a config against
# it, command-line overrides, and turning the config into the settings the
# GA uses.

using TOML

# ---------------------------------------------------------------------------
# Settings schema: every section and key the code knows, with its type,
# its default (or REQUIRED) and a range check. Unknown sections or keys
# (typos), missing required keys, wrong types and out-of-range values all
# fail when the config is loaded, before any simulation starts.
# ---------------------------------------------------------------------------

"""Marks a config key that has no default and must be given."""
const REQUIRED = :required

"""
One key of the config schema: its `name`, the `type` its value is converted
to, its `default` (or `REQUIRED`), a `check` on the value, and the `rule`
shown when the check fails.
"""
struct ConfigKey
    name::String
    type::Type
    default::Any
    check::Function
    rule::String
end
ConfigKey(name, type, default; check = _ -> true, rule = "") = ConfigKey(name, type, default, check, rule)

"""Burst statistics the fitness can compare."""
const FITNESS_STAT_NAMES = ("duration", "power", "num_bursts", "interval",
                            "duration_excess", "power_excess", "num_bursts_excess", "interval_excess")

"""How many noise copies of each signal the excess statistics are measured against by default."""
const DEFAULT_N_SURROGATES = 5

"""Whether the fitness of `cfg` uses a statistic's excess over noise (a name ending in `_excess`)."""
uses_excess_stats(cfg::AbstractDict) =
    any(endswith("_excess"), get(get(cfg, "fitness", Dict{String,Any}()), "stats", String[]))

"""Every section of the GA settings (config/ga) and the keys it may contain."""
const CONFIG_SCHEMA = Dict{String,Vector{ConfigKey}}(
    # stage each phenotype's trials and drop clearly bad ones early (evaluate_generation.jl)
    "early_stop" => [
        ConfigKey("enabled", Bool, true),
        ConfigKey("first_trials", Int, 8; check = >=(1), rule = "≥ 1"),
        ConfigKey("rule", String, "margin"; check = in(("margin", "noise")), rule = "\"margin\" or \"noise\""),
        ConfigKey("margin", Float64, 1.5; check = >=(1), rule = "≥ 1"),
        ConfigKey("noise_cv", Float64, 0.03; check = >=(0), rule = "≥ 0"),
        ConfigKey("measure_noise", Bool, true),
        ConfigKey("n_sigmas", Float64, 3.0; check = >(0), rule = "> 0"),
        ConfigKey("reference_quantile", Float64, 0.75; check = x -> 0 <= x <= 1, rule = "between 0 and 1"),
        ConfigKey("min_reference", Int, 5; check = >=(1), rule = "≥ 1"),
    ],
    # race the phenotypes: more trials for close contenders, clearly worse ones dropped (racing.jl)
    "racing" => [
        ConfigKey("enabled", Bool, false),
        ConfigKey("first_trials", Int, 10; check = >=(2), rule = "≥ 2"),
        ConfigKey("batch_trials", Int, 10; check = >=(1), rule = "≥ 1"),
        ConfigKey("max_trials", Int, 60; check = >=(2), rule = "≥ 2"),
        ConfigKey("n_leaders", Int, 25; check = >=(1), rule = "≥ 1"),
        ConfigKey("confidence", Float64, 0.95; check = x -> 0.5 <= x < 1, rule = "at least 0.5 and below 1"),
        ConfigKey("n_bootstrap", Int, 500; check = >=(10), rule = "≥ 10"),
    ],
    # how parameters are coded as genes in [0, 1] (genotype_coding.jl)
    "genotype" => [
        ConfigKey("log_scale", Vector{String}, String.(collect(DEFAULT_LOG_SCALED));
                  check = allunique, rule = "no repeats"),
        # which gap junctions are fitted: "all", or "inhibitory" (κVEE and κVEI held at 0, no gene)
        ConfigKey("gap_junctions", String, "all"; check = in(("all", "inhibitory")),
                  rule = "\"all\" or \"inhibitory\""),
        # 2: E and I; 3: also S, slow inhibition (set_populations!)
        ConfigKey("populations", Int, 2; check = in((2, 3)), rule = "2 or 3"),
        # how S is connected: "all", or "excitatory" for runs started before 29 Dec 2026 (set_slow_inputs!)
        ConfigKey("slow_inputs", String, "all"; check = in(("all", "excitatory")), rule = "\"all\" or \"excitatory\""),
        # spike-frequency adaptation of E in a node with S; false for runs started before 29 Dec 2026 (set_adaptation!)
        ConfigKey("adaptation", Bool, true),
    ],
    "ga" => [
        ConfigKey("num_generations", Int, REQUIRED; check = >=(1), rule = "≥ 1"),
        ConfigKey("population_size", Int, REQUIRED; check = >=(2), rule = "≥ 2"),
        ConfigKey("num_trials", Int, REQUIRED; check = >=(1), rule = "≥ 1"),
        ConfigKey("seed", Int, 1),
        # "single": rank by summed fitness; "nsga2": rank by Pareto front of the terms (nsga2.jl)
        ConfigKey("mode", String, "single"; check = in(("single", "nsga2")), rule = "\"single\" or \"nsga2\""),
        ConfigKey("n_elites_min", Int, REQUIRED; check = >=(1), rule = "≥ 1"),
        ConfigKey("n_elites_mean", Int, REQUIRED; check = >=(0), rule = "≥ 0"),
        ConfigKey("n_selected", Int, REQUIRED; check = >=(2), rule = "≥ 2"),
        ConfigKey("n_children", Int, REQUIRED; check = >=(0), rule = "≥ 0"),
        ConfigKey("n_elite_offspring", Int, REQUIRED; check = >=(0), rule = "≥ 0"),
    ],
    # mutation, crossover and selection pressure (adaptive_mutation.jl, genetic_operators.jl);
    # the defaults are DEFAULT_MUTATION_SETTINGS, the GA's settings before they were configurable
    "mutation" => [
        ConfigKey("rate", Float64, DEFAULT_MUTATION_SETTINGS.rate; check = x -> 0 <= x <= 1, rule = "between 0 and 1"),
        ConfigKey("strength", Float64, DEFAULT_MUTATION_SETTINGS.strength; check = >=(0), rule = "≥ 0"),
        ConfigKey("rate_max", Float64, DEFAULT_MUTATION_SETTINGS.rate_max; check = x -> 0 <= x <= 1, rule = "between 0 and 1"),
        ConfigKey("strength_max", Float64, DEFAULT_MUTATION_SETTINGS.strength_max; check = >=(0), rule = "≥ 0"),
        ConfigKey("stagnation_soft", Int, DEFAULT_MUTATION_SETTINGS.stagnation_soft; check = >=(0), rule = "≥ 0"),
        ConfigKey("stagnation_hard", Int, DEFAULT_MUTATION_SETTINGS.stagnation_hard; check = >=(1), rule = "≥ 1"),
        ConfigKey("improvement_tol", Float64, DEFAULT_MUTATION_SETTINGS.improvement_tol; check = >=(0), rule = "≥ 0"),
        ConfigKey("min_genes_mutated", Int, DEFAULT_MUTATION_SETTINGS.min_genes_mutated;
                  check = x -> 0 <= x <= length(GA_PARAM_ORDER) + length(THIRD_POPULATION_PARAMS), rule = "between 0 and the number of genes"),
        ConfigKey("crossover_probability", Float64, DEFAULT_MUTATION_SETTINGS.crossover_probability;
                  check = x -> 0 <= x <= 1, rule = "between 0 and 1"),
        ConfigKey("tournament_size", Int, DEFAULT_MUTATION_SETTINGS.tournament_size; check = >=(1), rule = "≥ 1"),
        ConfigKey("elite_offspring_rate", Float64, DEFAULT_MUTATION_SETTINGS.elite_offspring_rate;
                  check = x -> 0 <= x <= 1, rule = "between 0 and 1"),
        ConfigKey("elite_offspring_strength", Float64, DEFAULT_MUTATION_SETTINGS.elite_offspring_strength;
                  check = >=(0), rule = "≥ 0"),
    ],
    # multi-objective selection, used when [ga] mode = "nsga2" (nsga2.jl)
    "nsga2" => [
        ConfigKey("dominance_tolerance", Float64, 0.0; check = >=(0), rule = "≥ 0"),
        ConfigKey("pick", String, "lowest_sum"; check = in(("lowest_sum", "knee")),
                  rule = "\"lowest_sum\" or \"knee\""),
    ],
    # keeping the population spread out (diversity.jl); the defaults change nothing
    "diversity" => [
        ConfigKey("elite_min_distance", Float64, DEFAULT_DIVERSITY_SETTINGS.elite_min_distance;
                  check = >=(0), rule = "≥ 0"),
        ConfigKey("elite_fitness_ratio", Float64, DEFAULT_DIVERSITY_SETTINGS.elite_fitness_ratio;
                  check = x -> x == 0 || x >= 1, rule = "0 (no limit) or ≥ 1"),
        ConfigKey("n_local_random", Int, DEFAULT_DIVERSITY_SETTINGS.n_local_random; check = >=(0), rule = "≥ 0"),
        ConfigKey("local_random_spread", Float64, DEFAULT_DIVERSITY_SETTINGS.local_random_spread;
                  check = >(0), rule = "> 0"),
    ],
    # noise-aware ranking of phenotypes for elites, parents and the best (selection.jl); the defaults change nothing
    "ranking" => [
        ConfigKey("n_sigmas", Float64, DEFAULT_RANKING_SETTINGS.n_sigmas; check = >=(0), rule = "≥ 0"),
        ConfigKey("noise_cv", Float64, DEFAULT_RANKING_SETTINGS.noise_cv; check = >=(0), rule = "≥ 0"),
    ],
    "solver" => [
        ConfigKey("dt", Float64, REQUIRED; check = >(0), rule = "> 0"),
        ConfigKey("buffer_period", Float64, REQUIRED; check = >=(0), rule = "≥ 0"),
        ConfigKey("sampling_rate", Float64, REQUIRED; check = >(0), rule = "> 0"),
        ConfigKey("trial_duration_ms", Float64, 80_000.0; check = >(0), rule = "> 0"),
        # which synaptic currents make up the output signal (OUTPUT_CURRENTS in src/model/mass_model.jl)
        ConfigKey("output_currents", String, "all"; check = in(("all", "excitatory")),
                  rule = "\"all\" or \"excitatory\""),
        # the band the output signal is filtered to (OUTPUT_BAND in src/model/output_filter.jl)
        ConfigKey("output_band", Vector{Float64}, Float64[]; check = band -> is_output_band(band),
                  rule = "[low, high] with 0 < low < high, or [] for no filter"),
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
        ConfigKey("init_repeats", Int, 5; check = >=(1), rule = "≥ 1"),
        ConfigKey("tolerance", Float64, 1e-5; check = x -> 0 < x < 1, rule = "between 0 and 1"),
    ],
    # which method finds the bursts (src/bursts/burst_detection.jl)
    "bursts" => [
        ConfigKey("method", String, "hmm"; check = in(("hmm", "threshold")), rule = "\"hmm\" or \"threshold\""),
        # noise copies per signal for the excess statistics (src/bursts/burst_noise.jl)
        ConfigKey("n_surrogates", Int, DEFAULT_N_SURROGATES; check = >=(1), rule = "≥ 1"),
    ],
    # settings of the threshold method: the keywords of ThresholdBursts.detect_bursts
    "threshold" => [
        ConfigKey("new_fs", Float64, 100.0; check = >(0), rule = "> 0"),
        ConfigKey("band", Vector{Float64}, [13.0, 30.0];
                  check = b -> length(b) == 2 && 0 < b[1] < b[2], rule = "[low, high] with 0 < low < high"),
        ConfigKey("envelope", String, "wavelet"; check = in(("wavelet", "hilbert")),
                  rule = "\"wavelet\" or \"hilbert\""),
        ConfigKey("peak_halfwidth", Float64, 0.0; check = >=(0), rule = "≥ 0"),
        ConfigKey("rule", String, "percentile"; check = in(("percentile", "median")),
                  rule = "\"percentile\" or \"median\""),
        ConfigKey("percentile", Float64, 75.0; check = x -> 0 < x < 100, rule = "between 0 and 100"),
        ConfigKey("median_multiple", Float64, 1.5; check = >(0), rule = "> 0"),
        ConfigKey("min_duration_ms", Float64, 100.0; check = >=(0), rule = "≥ 0"),
        ConfigKey("merge_gap_ms", Float64, 0.0; check = >=(0), rule = "≥ 0"),
    ],
    "meg" => [
        ConfigKey("sampling_rate", Float64, 600.0; check = >(0), rule = "> 0"),
        ConfigKey("variable", String, ""),
    ],
    "fitness" => [
        ConfigKey("stats", Vector{String}, ["duration", "power", "num_bursts"];
                  check = v -> !isempty(v) && allunique(v) && all(in(FITNESS_STAT_NAMES), v),
                  rule = "non-empty, from $(join(FITNESS_STAT_NAMES, ", "))"),
        ConfigKey("match", String, "distribution"; check = in(("distribution", "typical")),
                  rule = "\"distribution\" or \"typical\""),
        ConfigKey("scale", String, "meg_std"; check = in(("meg_std", "meg_mean", "none")),
                  rule = "\"meg_std\", \"meg_mean\" or \"none\""),
        ConfigKey("weights", Vector{Float64}, Float64[]; check = v -> all(>=(0), v), rule = "all ≥ 0"),
        ConfigKey("recording", Int, 0; check = >=(0), rule = "≥ 0 (0 = all recordings pooled)"),
        ConfigKey("width_weight", Float64, 1.0; check = >=(0), rule = "≥ 0 (0 = no width terms)"),
        ConfigKey("width_weights", Vector{Float64}, Float64[]; check = v -> all(>=(0), v),
                  rule = "all ≥ 0 (empty = all 1)"),
        ConfigKey("width_from_generation", Int, 0; check = >=(0),
                  rule = "≥ 0 (0 or 1 = width terms count from the start)"),
        ConfigKey("e_beta_weight", Float64, 0.0; check = >=(0), rule = "≥ 0 (0 = no E-beta term)"),
        ConfigKey("e_beta_band", Vector{Float64}, [13.0, 30.0];
                  check = v -> length(v) == 2 && 0 < v[1] < v[2], rule = "[low, high] Hz, 0 < low < high"),
        ConfigKey("beta_share_target", Float64, 0.0; check = x -> 0 <= x <= 1, rule = "in [0, 1] (0 = not asked for)"),
        ConfigKey("near_hopf_weight", Float64, 0.0; check = >=(0), rule = "≥ 0 (0 = no near-Hopf term)"),
        ConfigKey("near_hopf_decay_rate", Float64, 3.0; check = >(0), rule = "> 0, per second"),
        ConfigKey("rates_weight", Float64, 0.0; check = >=(0), rule = "≥ 0 (0 = no firing-rate term)"),
        ConfigKey("max_rate_E", Float64, 10.0; check = >(0), rule = "> 0, Hz"),
        ConfigKey("max_rate_S", Float64, 20.0; check = >(0), rule = "> 0, Hz"),
        ConfigKey("min_rate", Float64, 0.0; check = >=(0), rule = "≥ 0, Hz (0 = no floor)"),
    ],
    "output" => [
        ConfigKey("save_timeseries", Bool, false),
        ConfigKey("n_top", Int, 5; check = >=(1), rule = "≥ 1"),
        ConfigKey("plots", Bool, true),
        ConfigKey("out_dir", String, "GA_data"; check = !isempty, rule = "not empty"),
    ],
    # summary emails during a GA run (email_summary.jl); the SMTP login comes from environment variables
    "email" => [
        ConfigKey("enabled", Bool, DEFAULT_EMAIL_SETTINGS.enabled),
        ConfigKey("every_n_generations", Int, DEFAULT_EMAIL_SETTINGS.every_n_generations; check = >=(1), rule = "≥ 1"),
        ConfigKey("smtp_url", String, DEFAULT_EMAIL_SETTINGS.smtp_url;
                  check = url -> startswith(url, "smtp://") || startswith(url, "smtps://"),
                  rule = "starts with smtp:// or smtps://"),
        ConfigKey("from", String, DEFAULT_EMAIL_SETTINGS.from),
        ConfigKey("to", String, DEFAULT_EMAIL_SETTINGS.to),
        ConfigKey("username_env", String, DEFAULT_EMAIL_SETTINGS.username_env),
        ConfigKey("password_env", String, DEFAULT_EMAIL_SETTINGS.password_env),
        ConfigKey("to_env", String, DEFAULT_EMAIL_SETTINGS.to_env),
        ConfigKey("attach_plots", Bool, DEFAULT_EMAIL_SETTINGS.attach_plots),
        ConfigKey("subject_prefix", String, DEFAULT_EMAIL_SETTINGS.subject_prefix),
    ],
    # CMA-ES, the second optimiser (cmaes.jl; src/ga/cmaes.jl, src/ga/run_cmaes.jl)
    "cmaes" => [
        ConfigKey("num_generations", Int, 300; check = >=(1), rule = "≥ 1"),
        ConfigKey("population_size", Int, 0; check = x -> x == 0 || x >= 4, rule = "0 (default 4 + 3 ln n) or ≥ 4"),
        ConfigKey("sigma0", Float64, 0.1; check = x -> 0 < x <= 1, rule = "in (0, 1]"),
        ConfigKey("start", String, "ga_best"),
        ConfigKey("evaluate_mean", Bool, true),
        ConfigKey("num_trials", Int, 0; check = >=(0), rule = "≥ 0 (0: ga.num_trials)"),
        ConfigKey("seed", Int, 1),
        ConfigKey("stop_spread", Float64, 1e-3; check = >=(0), rule = "≥ 0"),
        ConfigKey("stagnation_generations", Int, 10; check = >=(0), rule = "≥ 0 (0: no warning)"),
        ConfigKey("out_dir", String, "CMAES_from_ga"; check = !isempty, rule = "non-empty"),
    ],
    # ABC-SMC, a cloud of acceptable parameter sets (abc.jl; src/ga/abc_smc.jl, src/ga/run_abc.jl)
    "abc" => [
        ConfigKey("n_particles", Int, 100; check = >=(2), rule = "≥ 2"),
        ConfigKey("batch_size", Int, 20; check = >=(1), rule = "≥ 1"),
        ConfigKey("num_generations", Int, 15; check = >=(1), rule = "≥ 1"),
        ConfigKey("epsilon_quantile", Float64, 0.5; check = x -> 0 < x < 1, rule = "between 0 and 1"),
        ConfigKey("min_epsilon", Float64, 0.0; check = >=(0), rule = "≥ 0"),
        ConfigKey("min_acceptance_rate", Float64, 0.05; check = x -> 0 < x <= 1, rule = "in (0, 1]"),
        ConfigKey("prior", String, "parameters"; check = in(("parameters", "genes")), rule = "\"parameters\" or \"genes\""),
        ConfigKey("early_reject", Bool, true),
        ConfigKey("num_trials", Int, 0; check = >=(0), rule = "≥ 0 (0: ga.num_trials)"),
        ConfigKey("seed", Int, 1),
        ConfigKey("out_dir", String, "ABC_data"; check = !isempty, rule = "non-empty"),
    ],
    # GA then network fit (pipeline.jl; src/ga/pipeline.jl): when the GA hands over
    "pipeline" => [
        ConfigKey("target_fitness", Float64, DEFAULT_PIPELINE_SETTINGS.target_fitness; check = >=(0), rule = "≥ 0 (0: off)"),
        ConfigKey("max_generations", Int, DEFAULT_PIPELINE_SETTINGS.max_generations;
                  check = >=(0), rule = "≥ 0 (0: ga.num_generations)"),
        ConfigKey("plateau_generations", Int, DEFAULT_PIPELINE_SETTINGS.plateau_generations;
                  check = >=(0), rule = "≥ 0 (0: off)"),
        ConfigKey("plateau_tolerance", Float64, DEFAULT_PIPELINE_SETTINGS.plateau_tolerance;
                  check = x -> 0 <= x < 1, rule = "at least 0 and below 1"),
        ConfigKey("min_evaluations", Int, DEFAULT_PIPELINE_SETTINGS.min_evaluations; check = >=(1), rule = "≥ 1"),
        ConfigKey("network_out_dir", String, DEFAULT_PIPELINE_SETTINGS.network_out_dir; check = !isempty, rule = "non-empty"),
        ConfigKey("network_threads", Int, DEFAULT_PIPELINE_SETTINGS.network_threads; check = >=(0), rule = "≥ 0 (0: as the GA)"),
    ],
    # parameter sweep (sweep.jl): no selection, for parameter/statistic associations
    "sweep" => [
        ConfigKey("n_samples", Int, 2000; check = >=(2), rule = "≥ 2"),
        ConfigKey("num_trials", Int, 10; check = >=(0), rule = "≥ 0 (0: ga.num_trials)"),
        ConfigKey("trial_duration_ms", Float64, 60_000.0; check = >=(0), rule = "≥ 0 (0: solver.trial_duration_ms)"),
        ConfigKey("design", String, "lhs"; check = in(("lhs", "random", "screened")),
                  rule = "\"lhs\", \"random\" or \"screened\""),
        ConfigKey("n_screen", Int, 100_000; check = >=(2), rule = "≥ 2"),
        ConfigKey("seed", Int, 1),
        ConfigKey("common_noise", Bool, true),
        ConfigKey("concurrent", Int, 0; check = >=(0), rule = "≥ 0 (0: automatic)"),
        ConfigKey("out_dir", String, "Sweep_data"; check = !isempty, rule = "non-empty"),
        ConfigKey("center", String, ""),
        ConfigKey("width", Float64, 1.0; check = x -> 0 < x <= 1, rule = "in (0, 1]"),
        ConfigKey("vary", Vector{String}, String[]),
    ],
    "search" => [
        ConfigKey("start", String, ""),
        ConfigKey("settings_from", String, ""),
        ConfigKey("n_sweep", Int, 300; check = >=(2), rule = "≥ 2"),
        ConfigKey("n_starts", Int, 4; check = >=(1), rule = "≥ 1"),
        ConfigKey("min_distance", Float64, 0.2; check = >=(0), rule = "≥ 0"),
        ConfigKey("first_generations", Int, 20; check = >=(0), rule = "≥ 0 (0: all to the end)"),
        ConfigKey("out_dir", String, "Search_data"; check = !isempty, rule = "non-empty"),
    ],
)

"""The sections that say how bursts are found."""
const BURST_SECTIONS = ("bursts", "threshold", "hmm")

"""A config that failed its checks, with one message per problem."""
struct ConfigError <: Exception
    msgs::Vector{String}
end
Base.showerror(io::IO, e::ConfigError) =
    print(io, "invalid config:\n", join(("  - " * m for m in e.msgs), "\n"))

"""
    _convert(T, x)

Convert a value read from TOML to the schema's type `T`, or return
`nothing` if it can't be (e.g. 2.5 for an `Int`).
"""
function _convert end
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
    problems = String[]
    checked = Dict{String,Any}()
    for section in keys(raw)
        haskey(CONFIG_SCHEMA, section) || push!(problems,
            "unknown section [$section] (known: $(join(sort(collect(keys(CONFIG_SCHEMA))), ", ")))")
    end
    for (section, schema) in CONFIG_SCHEMA
        given = get(raw, section, Dict{String,Any}())
        given isa AbstractDict || (push!(problems, "[$section] must be a table"); continue)
        known_names = [key.name for key in schema]
        for name in keys(given)
            name in known_names ||
                push!(problems, "unknown key $section.$name (known: $(join(known_names, ", ")))")
        end
        values = Dict{String,Any}()
        for key in schema
            if !haskey(given, key.name)
                if key.default === REQUIRED
                    push!(problems, "missing required key $section.$(key.name)")
                else
                    values[key.name] = deepcopy(key.default)
                end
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
    isempty(problems) && append!(problems, cross_checks(checked))
    isempty(problems) || throw(ConfigError(problems))
    return checked
end

"""
    cross_checks(cfg) -> Vector{String}

Rules that involve more than one key (e.g. elites + children must fit in
the population, the sample interval must be a multiple of dt). Returns one
message per broken rule. Also fills in the default fitness weights.
"""
function cross_checks(cfg)
    problems = String[]
    for message in log_scale_problems(cfg["genotype"]["log_scale"])
        push!(problems, "genotype.log_scale: $message")
    end
    ga, solver, hmm, fitness = cfg["ga"], cfg["solver"], cfg["hmm"], cfg["fitness"]

    early_stop = cfg["early_stop"]
    !early_stop["enabled"] || early_stop["first_trials"] < ga["num_trials"] || push!(problems,
        "early_stop.first_trials ($(early_stop["first_trials"])) must be below ga.num_trials " *
        "($(ga["num_trials"])), or set early_stop.enabled = false")

    racing = cfg["racing"]
    racing["first_trials"] <= racing["max_trials"] || push!(problems,
        "racing.first_trials ($(racing["first_trials"])) must not exceed racing.max_trials ($(racing["max_trials"]))")

    n_elites = ga["n_elites_min"] + ga["n_elites_mean"]
    n_elites + ga["n_children"] <= ga["population_size"] || push!(problems,
        "ga: n_elites_min + n_elites_mean + n_children = $(n_elites + ga["n_children"]) " *
        "exceeds population_size = $(ga["population_size"])")
    ga["n_elite_offspring"] <= ga["n_children"] || push!(problems,
        "ga: n_elite_offspring ($(ga["n_elite_offspring"])) exceeds n_children ($(ga["n_children"]))")
    ga["n_selected"] <= ga["population_size"] ||
        push!(problems, "ga: n_selected ($(ga["n_selected"])) exceeds population_size")
    mutation = cfg["mutation"]
    mutation["stagnation_hard"] > mutation["stagnation_soft"] || push!(problems,
        "mutation: stagnation_hard ($(mutation["stagnation_hard"])) must be above " *
        "stagnation_soft ($(mutation["stagnation_soft"]))")
    n_random = ga["population_size"] - n_elites - ga["n_children"]
    cfg["diversity"]["n_local_random"] <= n_random || push!(problems,
        "diversity: n_local_random ($(cfg["diversity"]["n_local_random"])) exceeds the " *
        "$n_random random phenotypes per generation (population_size - elites - children)")

    sample_interval = 1000 / solver["sampling_rate"]   # ms
    on_grid(t) = abs(t / solver["dt"] - round(t / solver["dt"])) < 1e-6
    on_grid(sample_interval) && on_grid(solver["buffer_period"]) || push!(problems,
        "solver: the sample interval ($(sample_interval) ms) and buffer_period must be " *
        "multiples of dt ($(solver["dt"]) ms)")
    solver["sampling_rate"] >= hmm["new_fs"] || push!(problems,
        "solver.sampling_rate ($(solver["sampling_rate"]) Hz) is below hmm.new_fs ($(hmm["new_fs"]) Hz)")
    hmm["band"][2] < hmm["new_fs"] / 2 ||
        push!(problems, "hmm.band upper edge must be below new_fs / 2 = $(hmm["new_fs"] / 2) Hz")
    threshold = cfg["threshold"]
    solver["sampling_rate"] >= threshold["new_fs"] || push!(problems,
        "solver.sampling_rate ($(solver["sampling_rate"]) Hz) is below threshold.new_fs ($(threshold["new_fs"]) Hz)")
    threshold["band"][2] + threshold["peak_halfwidth"] < threshold["new_fs"] / 2 || push!(problems,
        "threshold.band upper edge (plus peak_halfwidth) must be below new_fs / 2 = $(threshold["new_fs"] / 2) Hz")
    solver["trial_duration_ms"] / 1000 >= 2 * hmm["trial_length"] || push!(problems,
        "solver.trial_duration_ms is shorter than two HMM dummy trials " *
        "(hmm.trial_length = $(hmm["trial_length"]) s)")

    sweep = cfg["sweep"]
    sweep_duration = sweep["trial_duration_ms"] > 0 ? sweep["trial_duration_ms"] : solver["trial_duration_ms"]
    sweep_duration / 1000 >= 2 * hmm["trial_length"] || push!(problems,
        "sweep.trial_duration_ms is shorter than two HMM dummy trials " *
        "(hmm.trial_length = $(hmm["trial_length"]) s)")
    for name in sweep["vary"]
        name in string.(ALL_PARAMS) || push!(problems, "sweep.vary: unknown parameter \"$name\"")
        # around a phenotype of a run, these two settings come from that run (init.jl): sweep_settings_from_config checks then
        isempty(sweep["center"]) || continue
        Symbol(name) in THIRD_POPULATION_PARAMS && cfg["genotype"]["populations"] == 2 && push!(problems,
            "sweep.vary: \"$name\" belongs to the third population, which genotype.populations = 2 leaves out")
        Symbol(name) in GAP_JUNCTION_CHOICES[cfg["genotype"]["gap_junctions"]] && push!(problems,
            "sweep.vary: \"$name\" is held at 0 by genotype.gap_junctions = \"$(cfg["genotype"]["gap_junctions"])\"")
        Symbol(name) in SLOW_INPUT_CHOICES[cfg["genotype"]["slow_inputs"]] && push!(problems,
            "sweep.vary: \"$name\" is not free with genotype.slow_inputs = \"$(cfg["genotype"]["slow_inputs"])\"")
        Symbol(name) in ADAPTATION_PARAMS && !cfg["genotype"]["adaptation"] && push!(problems,
            "sweep.vary: \"$name\" is not free with genotype.adaptation = false")
    end

    uses_excess_stats(cfg) && cfg["bursts"]["method"] != "threshold" && push!(problems,
        "fitness.stats with \"_excess\" needs bursts.method = \"threshold\" (with the HMM every noise copy would need its own fit)")
    weights = fitness["weights"]
    isempty(weights) && (fitness["weights"] = ones(length(fitness["stats"])))
    length(fitness["weights"]) == length(fitness["stats"]) || push!(problems,
        "fitness.weights has $(length(weights)) entries for $(length(fitness["stats"])) stats")
    width_weights = fitness["width_weights"]
    isempty(width_weights) || length(width_weights) == length(fitness["stats"]) || push!(problems,
        "fitness.width_weights has $(length(width_weights)) entries for $(length(fitness["stats"])) stats")
    return problems
end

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

"""
    load_config(path = GA_CONFIG_DIR; args = String[], use_local = true) -> Dict

Read the GA settings (the files in config/ga, or one TOML file such as a
run's `config_latest.toml`; see `read_config_files`), then
`config.local.toml` if it exists (its keys win; see `merge_local_config!`),
apply `--section.key=value` overrides from `args`, and check the result (see
`check_config`). The result has every key, with defaults filled in.
`use_local = false` reads the tracked settings only.
"""
function load_config(path::AbstractString = GA_CONFIG_DIR; args = String[], use_local::Bool = true)
    raw = read_config_files(path)
    use_local && merge_local_config!(raw, path)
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

"""
    keep_width_weight_of_run!(cfg, run_dir; args = String[]) -> cfg

When a run is carried on (restart.jl, pipeline.jl), keep the `[fitness]`
width settings it started with, so its fitness values stay comparable from
one generation to the next: `width_weight`, `width_weights` and
`width_from_generation` as saved in `run_dir/config_latest.toml`, or no width
terms (width_weight 0) for a run saved before width terms existed. A
`--fitness.<key>=...` in `args` still wins for that key. Nothing changes if
`run_dir` holds no saved config (a new run).
"""
function keep_width_weight_of_run!(cfg::AbstractDict, run_dir::AbstractString; args = String[])
    saved_path = joinpath(run_dir, "config_latest.toml")
    isfile(saved_path) || return cfg
    saved_fitness = get(TOML.parsefile(saved_path), "fitness", Dict{String,Any}())
    defaults = Dict{String,Any}("width_weight" => 0.0, "width_weights" => Float64[], "width_from_generation" => 0)
    for (key, default) in defaults
        any(arg -> startswith(arg, "--fitness.$key="), args) && continue
        value = get(saved_fitness, key, default)
        cfg["fitness"][key] = default isa Vector ? Float64.(value) : convert(typeof(default), value)
    end
    return cfg
end

"""
    keep_e_beta_of_run!(cfg, run_dir; args = String[]) -> cfg

When a run is carried on (restart.jl, pipeline.jl), keep the `[fitness]`
E-beta, near-Hopf and firing-rate settings it started with, so its fitness values stay comparable:
`e_beta_weight`, `e_beta_band`, `beta_share_target`, `near_hopf_weight`, `near_hopf_decay_rate`,
`rates_weight`, `max_rate_E`, `max_rate_S` and `min_rate` as saved in `run_dir/config_latest.toml`,
or none of it (0) for a run saved before the setting existed. A
`--fitness.<key>=...` in `args` still wins for that key. Nothing changes if
`run_dir` holds no saved config (a new run).
"""
function keep_e_beta_of_run!(cfg::AbstractDict, run_dir::AbstractString; args = String[])
    saved_path = joinpath(run_dir, "config_latest.toml")
    isfile(saved_path) || return cfg
    saved_fitness = get(TOML.parsefile(saved_path), "fitness", Dict{String,Any}())
    for (key, default) in ("e_beta_weight" => 0.0, "e_beta_band" => [13.0, 30.0], "beta_share_target" => 0.0,
                           "near_hopf_weight" => 0.0, "near_hopf_decay_rate" => 3.0,
                           "rates_weight" => 0.0, "max_rate_E" => 10.0, "max_rate_S" => 20.0, "min_rate" => 0.0)
        any(arg -> startswith(arg, "--fitness.$key="), args) && continue
        value = get(saved_fitness, key, default)
        cfg["fitness"][key] = default isa Vector ? Float64.(value) : Float64(value)
    end
    return cfg
end

"""
    keep_fitness_target_of_run!(cfg, run_dir; args = String[]) -> cfg

When a run is carried on (restart.jl, pipeline.jl), keep what its fitness
compares with the MEG: `[fitness]` `recording`, `match`, `stats`, `scale` and `weights`
as saved in `run_dir/config_latest.toml`. Otherwise a run on one recording
that is restarted without `--fitness.recording=k` would go on with all
recordings pooled, averaging scores against two different targets. A run
saved before `recording` existed used all of them (0), and one from before `match`
compared the distributions. A
`--fitness.<key>=...` in `args` still wins for that key. Nothing changes if
`run_dir` holds no saved config (a new run).
"""
function keep_fitness_target_of_run!(cfg::AbstractDict, run_dir::AbstractString; args = String[])
    saved_path = joinpath(run_dir, "config_latest.toml")
    isfile(saved_path) || return cfg
    saved_fitness = get(TOML.parsefile(saved_path), "fitness", Dict{String,Any}())
    given(key) = any(arg -> startswith(arg, "--fitness.$key="), args)
    given("recording") || (cfg["fitness"]["recording"] = Int(get(saved_fitness, "recording", 0)))
    given("match") || (cfg["fitness"]["match"] = get(saved_fitness, "match", "distribution"))
    given("scale") || (cfg["fitness"]["scale"] = get(saved_fitness, "scale", cfg["fitness"]["scale"]))
    # there is one weight per statistic, so the two are kept or replaced together
    if !given("stats") && !given("weights") && haskey(saved_fitness, "stats")
        stats = String.(saved_fitness["stats"])
        cfg["fitness"]["stats"] = stats
        cfg["fitness"]["weights"] = Float64.(get(saved_fitness, "weights", ones(length(stats))))
    end
    return cfg
end

"""
The run folder that a phenotype file, `Gen<g>` folder or run folder is in (the first one going up
that has a `config_latest.toml`), or `nothing`.
"""
function run_folder_of(path::AbstractString)
    folder = abspath(path)
    for _ in 1:5        # run/generations/Gen<g>/Phenotype<i>/phenotype<i>.json is the deepest
        isfile(joinpath(folder, "config_latest.toml")) && return folder
        folder = dirname(folder)
    end
    return nothing
end

"""
    output_settings_of_phenotype(phenotype_path, default) -> (; output_currents, output_band)

The `[solver]` settings of the output signal that the phenotype at
`phenotype_path` (a file, a `Gen<g>` folder or a run folder) was fitted with,
from the `config_latest.toml` of its run. A run older than a setting used
`"all"` currents and no filter (`[]`). If there is no saved config above the
phenotype, they are those of `default` (a `[solver]` section).
"""
function output_settings_of_phenotype(phenotype_path::AbstractString, default::AbstractDict)
    settings_in(solver) = (output_currents = String(get(solver, "output_currents", "all")),
                           output_band = Float64.(get(solver, "output_band", Float64[])))
    run_folder = run_folder_of(phenotype_path)
    run_folder === nothing && return settings_in(default)
    return settings_in(get(TOML.parsefile(joinpath(run_folder, "config_latest.toml")), "solver", Dict{String,Any}()))
end

"""
    keep_output_currents_of_run!(cfg, run_dir; args = String[]) -> cfg

When a run is carried on (restart.jl, pipeline.jl), keep the `[solver]
output_currents` it started with, so its fitness values stay comparable:
the value in `run_dir/config_latest.toml`, or `"all"` for a run saved
before the setting existed. `--solver.output_currents=...` in `args` still
wins. Nothing changes if `run_dir` holds no saved config (a new run).
"""
function keep_output_currents_of_run!(cfg::AbstractDict, run_dir::AbstractString; args = String[])
    saved_path = joinpath(run_dir, "config_latest.toml")
    isfile(saved_path) || return cfg
    any(arg -> startswith(arg, "--solver.output_currents="), args) && return cfg
    saved_solver = get(TOML.parsefile(saved_path), "solver", Dict{String,Any}())
    cfg["solver"]["output_currents"] = get(saved_solver, "output_currents", "all")
    return cfg
end

"""
    keep_output_band_of_run!(cfg, run_dir; args = String[]) -> cfg

When a run is carried on, keep the `[solver] output_band` it started with, so
its fitness values stay comparable: the value in `run_dir/config_latest.toml`,
or no filter (`[]`) for a run saved before the setting existed.
`--solver.output_band=...` in `args` still wins. Nothing changes if `run_dir`
holds no saved config (a new run).
"""
function keep_output_band_of_run!(cfg::AbstractDict, run_dir::AbstractString; args = String[])
    saved_path = joinpath(run_dir, "config_latest.toml")
    isfile(saved_path) || return cfg
    any(arg -> startswith(arg, "--solver.output_band="), args) && return cfg
    saved_solver = get(TOML.parsefile(saved_path), "solver", Dict{String,Any}())
    kept = Float64.(get(saved_solver, "output_band", Float64[]))
    kept == cfg["solver"]["output_band"] ||
        println("Output filter: ", isempty(kept) ? "none" : "$(kept[1])-$(kept[2]) Hz", ", as $run_dir started with. ",
                "Use a new out_dir, or --solver.output_band=..., to change it.")
    cfg["solver"]["output_band"] = kept
    return cfg
end

"""
    keep_bursts_of_run!(cfg, run_dir; args = String[]) -> cfg

When a run is carried on (restart.jl, pipeline.jl), keep the burst method
and the `[threshold]` settings it started with, so its fitness values stay
comparable: those in `run_dir/config_latest.toml`, or the HMM for a run
saved before there was a choice (and the Hilbert envelope for a threshold
run saved before there were wavelets), and its `[bursts] n_surrogates`. A `--bursts.<key>=...` or
`--threshold.<key>=...` in `args` still wins. Nothing changes if `run_dir`
holds no saved config (a new run).
"""
function keep_bursts_of_run!(cfg::AbstractDict, run_dir::AbstractString; args = String[])
    saved_path = joinpath(run_dir, "config_latest.toml")
    isfile(saved_path) || return cfg
    saved = TOML.parsefile(saved_path)
    given(section, key) = any(arg -> startswith(arg, "--$section.$key="), args)
    given("bursts", "method") ||
        (cfg["bursts"]["method"] = get(get(saved, "bursts", Dict{String,Any}()), "method", "hmm"))
    given("bursts", "n_surrogates") || (cfg["bursts"]["n_surrogates"] =
        get(get(saved, "bursts", Dict{String,Any}()), "n_surrogates", cfg["bursts"]["n_surrogates"]))
    saved_threshold = get(saved, "threshold", Dict{String,Any}())
    isempty(saved_threshold) || get!(saved_threshold, "envelope", "hilbert")
    for (key, value) in saved_threshold
        given("threshold", key) || (cfg["threshold"][key] = value)
    end
    return cfg
end

"""
    keep_gap_junctions_of_run!(cfg, run_dir; args = String[]) -> cfg

When a run is carried on, keep the `[genotype] gap_junctions` it started
with: the one in `run_dir/config_latest.toml`, or `"all"` for a run saved
before there was a choice. A `--genotype.gap_junctions=...` in `args` still
wins. Nothing changes if `run_dir` holds no saved config (a new run).
"""
function keep_gap_junctions_of_run!(cfg::AbstractDict, run_dir::AbstractString; args = String[])
    saved_path = joinpath(run_dir, "config_latest.toml")
    isfile(saved_path) || return cfg
    any(arg -> startswith(arg, "--genotype.gap_junctions="), args) && return cfg
    saved_genotype = get(TOML.parsefile(saved_path), "genotype", Dict{String,Any}())
    cfg["genotype"]["gap_junctions"] = get(saved_genotype, "gap_junctions", "all")
    return cfg
end

"""
    keep_populations_of_run!(cfg, run_dir; args = String[]) -> cfg

When a run is carried on, keep the `[genotype] populations` it started with: the
one in `run_dir/config_latest.toml`, or 2 for a run saved before there was a
choice. Its phenotypes have no genes for another number, so a different
`--genotype.populations=...` in `args` is an error. Nothing changes if `run_dir` holds no
saved config (a new run).
"""
function keep_populations_of_run!(cfg::AbstractDict, run_dir::AbstractString; args = String[])
    saved_path = joinpath(run_dir, "config_latest.toml")
    isfile(saved_path) || return cfg
    populations = Int(get(get(TOML.parsefile(saved_path), "genotype", Dict{String,Any}()), "populations", 2))
    any(arg -> startswith(arg, "--genotype.populations="), args) && cfg["genotype"]["populations"] != populations &&
        throw(ArgumentError("the run in $run_dir has $populations populations: start a new one, with another " *
                            "output.out_dir, for $(cfg["genotype"]["populations"])"))
    cfg["genotype"]["populations"] = populations
    return cfg
end

"""
    keep_slow_inputs_of_run!(cfg, run_dir; args = String[]) -> cfg

When a run is carried on, keep the `[genotype] slow_inputs` it started with: the one in
`run_dir/config_latest.toml`, or `"excitatory"` for a run saved before S got inhibition, gap
junctions and fast synapses onto I. `--genotype.slow_inputs=all` in `args` still wins, for a sweep of the new
parameters around the node of an older run. Nothing changes if `run_dir` holds no saved config (a new run).
"""
function keep_slow_inputs_of_run!(cfg::AbstractDict, run_dir::AbstractString; args = String[])
    saved_path = joinpath(run_dir, "config_latest.toml")
    isfile(saved_path) || return cfg
    any(arg -> startswith(arg, "--genotype.slow_inputs="), args) && return cfg
    saved_genotype = get(TOML.parsefile(saved_path), "genotype", Dict{String,Any}())
    cfg["genotype"]["slow_inputs"] = get(saved_genotype, "slow_inputs", "excitatory")
    return cfg
end

"""
    keep_adaptation_of_run!(cfg, run_dir; args = String[]) -> cfg

When a run is carried on, keep whether E adapts (`[genotype] adaptation`): as in
`run_dir/config_latest.toml`, or `false` for a run saved before there was adaptation.
`--genotype.adaptation=true` in `args` still wins, for a sweep of it around the node of an older run. A new
fit that only takes its settings from an older run does not call this: it gets today's model.
Nothing changes if `run_dir` holds no saved config (a new run).
"""
function keep_adaptation_of_run!(cfg::AbstractDict, run_dir::AbstractString; args = String[])
    saved_path = joinpath(run_dir, "config_latest.toml")
    isfile(saved_path) || return cfg
    any(arg -> startswith(arg, "--genotype.adaptation="), args) && return cfg
    saved_genotype = get(TOML.parsefile(saved_path), "genotype", Dict{String,Any}())
    cfg["genotype"]["adaptation"] = get(saved_genotype, "adaptation", false)
    return cfg
end

"""
    keep_trials_of_run!(cfg, run_dir; args = String[], carried_on = false) -> cfg

Simulate as the run in `run_dir` did: its `[solver]` `dt`, `buffer_period`, `sampling_rate`
and `trial_duration_ms`, and, if it was a CMA-ES run or is `carried_on`, its `[cmaes] num_trials`. A
`--<section>.<key>=...` in `args` still wins.
"""
function keep_trials_of_run!(cfg::AbstractDict, run_dir::AbstractString; args = String[], carried_on::Bool = false)
    saved = TOML.parsefile(joinpath(run_dir, "config_latest.toml"))
    kept = [("solver", key) for key in ("dt", "buffer_period", "sampling_rate", "trial_duration_ms")]
    (carried_on || isfile(joinpath(run_dir, "cmaes_state.json"))) && push!(kept, ("cmaes", "num_trials"))
    for (section, key) in kept
        any(arg -> startswith(arg, "--$section.$key="), args) && continue
        value = get(get(saved, section, Dict{String,Any}()), key, cfg[section][key])
        cfg[section][key] = convert(typeof(cfg[section][key]), value)
    end
    return cfg
end

"""
    started_from_run(start, project_root) -> run folder or nothing

The run folder that `start` (`[cmaes] start` or `[search] start`) names, or `nothing` if it is
anything else (a phenotype file, a `Gen<g>` folder, several nodes, ...).
"""
function started_from_run(start::AbstractString, project_root::AbstractString)
    start in ("", "ga_best") && return nothing
    folder = path_in_project(project_root, start)
    return isfile(joinpath(folder, "config_latest.toml")) ? folder : nothing
end

"""
    search_settings_run(cfg, project_root) -> run folder or nothing

The run whose settings search.jl uses: `[search] settings_from`, or else `start` if that is a run folder.
"""
function search_settings_run(cfg::AbstractDict, project_root::AbstractString)
    from = cfg["search"]["settings_from"]
    isempty(from) && return started_from_run(cfg["search"]["start"], project_root)
    folder = started_from_run(from, project_root)
    folder === nothing && throw(ArgumentError("search.settings_from: $from is not a run folder (it has no config_latest.toml)"))
    return folder
end

"""
    update_old_fitness!(cfg, run_dir, today; args = String[]) -> cfg

A new fit that takes its settings from the run in `run_dir` follows that run's fitness, except
for what did not exist yet or was changed for good since. `today` is the `[fitness]` section
before that run's settings were taken. From it come

- the firing-rate settings (`rates_weight`, `max_rate_E`, `max_rate_S`, `min_rate`) that the run has not saved;
- for a run from before `min_rate`, the weights of the statistics that `today` has too: since
  then duration and rate, which are one statistic, count half.

A run that has them all is followed. `--fitness.<key>=...` in `args` wins.
"""
function update_old_fitness!(cfg::AbstractDict, run_dir::AbstractString, today::AbstractDict; args = String[])
    saved = get(TOML.parsefile(joinpath(run_dir, "config_latest.toml")), "fitness", Dict{String,Any}())
    fitness = cfg["fitness"]
    for key in ("rates_weight", "max_rate_E", "max_rate_S", "min_rate")
        haskey(saved, key) || (fitness[key] = today[key])
    end
    given(key) = any(arg -> startswith(arg, "--fitness.$key="), args)
    if !haskey(saved, "min_rate") && !given("weights")
        todays_weights = Dict(zip(today["stats"], today["weights"]))
        fitness["weights"] = [get(todays_weights, stat, weight) for (stat, weight) in zip(fitness["stats"], fitness["weights"])]
        println("Fitness weights: ", join(("$stat $weight" for (stat, weight) in zip(fitness["stats"], fitness["weights"])), ", "),
                " (today's, as $(basename(run_dir)) is from before they changed)")
    end
    return cfg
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

Everything `run_ga!` needs: GA sizes and `mode` from `[ga]`, the solver
parameters, the model sampling rate, the data folders (output: `[output] out_dir`,
relative to `project_root`), and the `[early_stop]`,
`[racing]`, `[mutation]`, `[diversity]`, `[ranking]`, `[nsga2]` and `[email]` settings.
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
        ga_data_dir       = joinpath(project_root, get(output, "out_dir", "GA_data")),
        meg_data_dir      = meg_reference_dir(project_root, cfg),
        early_stop        = early_stop_from_config(cfg),
        racing            = racing_from_config(cfg),
        mutation          = settings_from_section(cfg, "mutation", DEFAULT_MUTATION_SETTINGS),
        diversity         = settings_from_section(cfg, "diversity", DEFAULT_DIVERSITY_SETTINGS),
        ranking           = settings_from_section(cfg, "ranking", DEFAULT_RANKING_SETTINGS),
        width_from_generation = get(get(cfg, "fitness", Dict{String,Any}()), "width_from_generation", 0),
        mode              = Symbol(get(ga, "mode", "single")),
        nsga2             = nsga2_settings_from_config(cfg),
        email             = settings_from_section(cfg, "email", DEFAULT_EMAIL_SETTINGS),
    )
    @assert settings.n_elites_min + settings.n_elites_mean + settings.n_children <= settings.pop_size "elites + children must fit in the population"
    return settings
end
