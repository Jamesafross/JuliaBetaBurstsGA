# Every GA setting (config/ga) with its type, default and allowed values, and checking a
# config against them. src/network/network_config.jl does the same for config/network.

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

"""The statistics of beta's spectrum and envelope, rather than of its bursts (`beta_shape_stats`)."""
const SHAPE_STAT_NAMES = ("beta_spread", "similarity_300", "similarity_500", "similarity_1000", "similarity_2000")

"""Burst statistics the fitness can compare."""
const FITNESS_STAT_NAMES = ("duration", "power", "num_bursts", "interval",
                            "duration_excess", "power_excess", "num_bursts_excess", "interval_excess", SHAPE_STAT_NAMES...)

"""How many noise copies of each signal the excess statistics are measured against by default."""
const DEFAULT_N_SURROGATES = 5

"""Whether the fitness of `cfg` uses a statistic's excess over noise (a name ending in `_excess`)."""
uses_excess_stats(cfg::AbstractDict) =
    any(endswith("_excess"), get(get(cfg, "fitness", Dict{String,Any}()), "stats", String[]))

"""Whether the fitness of `cfg` uses one of the `SHAPE_STAT_NAMES`."""
uses_shape_stats(cfg::AbstractDict) =
    any(in(SHAPE_STAT_NAMES), get(get(cfg, "fitness", Dict{String,Any}()), "stats", String[]))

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
        # the lower bound of the noise into each population (set_min_noise!)
        ConfigKey("min_noise", Float64, 0.0001; check = x -> 0.0001 <= x < 0.1, rule = "at least 0.0001 and below 0.1"),
        # whether ΔE may go as high without a gate or thalamic input as with one (set_wide_damping!)
        ConfigKey("wide_damping", Bool, false),
    ],
    # the slow gate on the noise and how a fit treats it (noise_gate.jl)
    "gate" => [
        ConfigKey("mode", String, "off"; check = in(("off", "shared", "per_recording")),
                  rule = "\"off\", \"shared\" or \"per_recording\""),
        ConfigKey("recordings", Int, 3; check = >=(2), rule = "≥ 2"),
        ConfigKey("start_depth", Vector{Float64}, [0.2];
                  check = v -> !isempty(v) && all(d -> GATE_DEPTH_BOUNDS[1] <= d <= GATE_DEPTH_BOUNDS[2], v),
                  rule = "one or more values from $(GATE_DEPTH_BOUNDS[1]) to $(GATE_DEPTH_BOUNDS[2])"),
        ConfigKey("start_timescale", Vector{Float64}, [500.0];
                  check = v -> !isempty(v) && all(t -> GATE_TIMESCALE_BOUNDS[1] <= t <= GATE_TIMESCALE_BOUNDS[2], v),
                  rule = "one or more values from $(GATE_TIMESCALE_BOUNDS[1]) to $(GATE_TIMESCALE_BOUNDS[2]) ms"),
    ],
    # input from a thalamic pair (thalamic_pair.jl)
    "thalamus" => [
        ConfigKey("mode", String, "off"; check = in(("off", "pair", "per_recording", "loop")),
                  rule = "\"off\", \"pair\", \"per_recording\" or \"loop\""),
        ConfigKey("recordings", Int, 3; check = >=(2), rule = "≥ 2"),
        ConfigKey("start_strengths", Vector{Float64}, [0.1];
                  check = v -> !isempty(v) && all(s -> RECORDING_STRENGTH_BOUNDS[1] <= s <= RECORDING_STRENGTH_BOUNDS[2], v),
                  rule = "one or more values from $(RECORDING_STRENGTH_BOUNDS[1]) to $(RECORDING_STRENGTH_BOUNDS[2])"),
        ConfigKey("start_loops", Vector{Float64}, [1.5];
                  check = v -> !isempty(v) && all(s -> THALAMIC_LOOP_BOUNDS.cL[1] <= s <= THALAMIC_LOOP_BOUNDS.cL[2], v),
                  rule = "one or more values from $(THALAMIC_LOOP_BOUNDS.cL[1]) to $(THALAMIC_LOOP_BOUNDS.cL[2])"),
        ConfigKey("max_round_trip", Float64, 90.0; check = x -> THALAMIC_LOOP_BOUNDS.dL[1] < x <= THALAMIC_LOOP_BOUNDS.dL[2],
                  rule = "above $(THALAMIC_LOOP_BOUNDS.dL[1]), at most $(THALAMIC_LOOP_BOUNDS.dL[2]) ms"),
        ConfigKey("start_strength", Float64, 0.4; check = x -> 0 < x <= THALAMIC_STRENGTH_BOUNDS[2],
                  rule = "above 0, at most $(THALAMIC_STRENGTH_BOUNDS[2])"),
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
        ConfigKey("reference", String, ""),      # another folder in meg_data to fit to, e.g. "groups"
        ConfigKey("recording", Int, 0; check = >=(0), rule = "≥ 0 (0 = all recordings pooled)"),
        # recordings or groups a node without an input of its own for each is scored against one by one
        ConfigKey("recordings", Int, 0; check = >=(0), rule = "≥ 0 (0 = pooled, or as many as the gate or thalamic input has)"),
        # which MEG regions the model is compared with: every one, or those with long bursts
        ConfigKey("regions", String, "all"; check = in(("all", "long")), rule = "\"all\" or \"long\""),
        ConfigKey("long_burst_ms", Float64, 230.0; check = >(0), rule = "> 0"),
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
        ConfigKey("min_rate_E", Float64, 0.0; check = >=(0), rule = "≥ 0, Hz (0 = no floor of its own)"),
        ConfigKey("min_loop_gain", Float64, 0.0; check = x -> 0 <= x < 1, rule = "in [0, 1) (0 = not asked for)"),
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
    # CMA-ES, the second optimiser (cmaes.jl; src/search/cmaes.jl, src/search/run_cmaes.jl)
    "cmaes" => [
        ConfigKey("num_generations", Int, 300; check = >=(1), rule = "≥ 1"),
        ConfigKey("population_size", Int, 0; check = x -> x == 0 || x >= 4, rule = "0 (default 4 + 3 ln n) or ≥ 4"),
        ConfigKey("sigma0", Float64, 0.1; check = x -> 0 < x <= 1, rule = "in (0, 1]"),
        ConfigKey("start", String, "ga_best"),
        ConfigKey("evaluate_mean", Bool, true),
        ConfigKey("num_trials", Int, 0; check = >=(0), rule = "≥ 0 (0: ga.num_trials)"),
        ConfigKey("mean_trials_factor", Int, 4; check = >=(1), rule = "≥ 1"),
        ConfigKey("seed", Int, 1),
        ConfigKey("stop_spread", Float64, 1e-3; check = >=(0), rule = "≥ 0"),
        ConfigKey("stagnation_generations", Int, 10; check = >=(0), rule = "≥ 0 (0: no warning)"),
        ConfigKey("stop_after_flat", Int, 10; check = >=(0), rule = "≥ 0 (0: never)"),
        ConfigKey("step_halvings", Int, 1; check = >=(0), rule = "≥ 0 (0: stop at once)"),
        ConfigKey("out_dir", String, "CMAES_from_ga"; check = !isempty, rule = "non-empty"),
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
        ConfigKey("change", String, ""),
        ConfigKey("n_sweep", Int, 300; check = >=(2), rule = "≥ 2"),
        ConfigKey("n_starts", Int, 4; check = >=(1), rule = "≥ 1"),
        ConfigKey("min_distance", Float64, 0.2; check = >=(0), rule = "≥ 0"),
        ConfigKey("first_generations", Int, 20; check = >=(0), rule = "≥ 0 (0: all to the end)"),
        ConfigKey("extra_generations", Int, 3; check = >=(0), rule = "≥ 0"),
        ConfigKey("score_generations", Int, 5; check = >=(1), rule = "≥ 1"),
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
_convert(::Type{Vector{Float64}}, x::AbstractVector) = all(v -> v isa Real, x) ? Vector{Float64}(x) : nothing
_convert(::Type{Vector{String}}, x::AbstractVector) = all(v -> v isa AbstractString, x) ? Vector{String}(x) : nothing
_convert(::Type, x) = nothing

"""
    check_against_schema(raw, schema) -> (checked, problems)

Check parsed settings against a schema (section => its `ConfigKey`s): unknown sections and
keys, missing required keys, wrong types and values out of range each give one message in
`problems`. `checked` has every key, converted to its type, with defaults filled in.
"""
function check_against_schema(raw::AbstractDict, schema::AbstractDict)
    problems = String[]
    checked = Dict{String,Any}()
    for section in keys(raw)
        haskey(schema, section) ||
            push!(problems, "unknown section [$section] (known: $(join(sort(collect(keys(schema))), ", ")))")
    end
    for (section, section_keys) in schema
        given = get(raw, section, Dict{String,Any}())
        given isa AbstractDict || (push!(problems, "[$section] must be a table"); continue)
        known_names = [key.name for key in section_keys]
        for name in keys(given)
            name in known_names ||
                push!(problems, "unknown key $section.$name (known: $(join(known_names, ", ")))")
        end
        values = Dict{String,Any}()
        for key in section_keys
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
    return checked, problems
end

"""
    check_config(raw::AbstractDict) -> Dict{String,Any}

Check the parsed GA settings against `CONFIG_SCHEMA` (see `check_against_schema`) and the rules
between keys (`cross_checks`). Throws a `ConfigError` listing every problem.
"""
function check_config(raw::AbstractDict)
    checked, problems = check_against_schema(drop_removed_settings!(raw), CONFIG_SCHEMA)
    isempty(problems) && append!(problems, cross_checks(checked))
    isempty(problems) || throw(ConfigError(problems))
    return checked
end

"""One setting of a parsed config, or `default` if the config does not have it."""
setting(raw::AbstractDict, section, key, default) = get(get(raw, section, Dict{String,Any}()), key, default)

"""Where to find the code that was removed in the clean-up of 29 December 2026."""
const LAST_COMMIT_BEFORE_CLEANUP = "6df6f37"

"""
Settings of features that were removed on 29 December 2026: the `feature`, its `section`, its
`key` (`nothing`: the whole section) and whether a config has it switched on (`is_on`).
"""
const REMOVED_SETTINGS = (
    (feature = "racing", section = "racing", key = nothing,
     is_on = raw -> setting(raw, "racing", "enabled", false) == true),
    (feature = "multi-objective selection (NSGA-II)", section = "ga", key = "mode",
     is_on = raw -> setting(raw, "ga", "mode", "single") != "single"),
    (feature = "multi-objective selection (NSGA-II)", section = "nsga2", key = nothing, is_on = _ -> false),
    # a node of two populations never had adaptation, whatever its config says
    (feature = "spike-frequency adaptation of E", section = "genotype", key = "adaptation",
     is_on = raw -> setting(raw, "genotype", "adaptation", false) == true && setting(raw, "genotype", "populations", 2) == 3),
    (feature = "ABC-SMC", section = "abc", key = nothing, is_on = _ -> false),
    (feature = "the GA-to-network pipeline", section = "pipeline", key = nothing, is_on = _ -> false),
    (feature = "homeostatic plasticity", section = "inhibitory_plasticity", key = nothing,
     is_on = raw -> setting(raw, "inhibitory_plasticity", "enabled", false) == true),
)

"""
    drop_removed_settings!(raw) -> raw

Take the `REMOVED_SETTINGS` out of a parsed config, so the settings of an older run or a
`config.local.toml` from before they were removed still load. A `ConfigError` if one of those
features is switched on.
"""
function drop_removed_settings!(raw::AbstractDict)
    problems = ["$(join(filter(!isnothing, (r.section, r.key)), ".")): $(r.feature) was removed on 29 Dec 2026; " *
                "commit $LAST_COMMIT_BEFORE_CLEANUP is the last with it" for r in REMOVED_SETTINGS if r.is_on(raw)]
    isempty(problems) || throw(ConfigError(problems))
    for removed in REMOVED_SETTINGS
        if removed.key === nothing
            delete!(raw, removed.section)
        elseif get(raw, removed.section, nothing) isa AbstractDict
            delete!(raw[removed.section], removed.key)
        end
    end
    return raw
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
        name in string.(ALL_PARAMS) || is_gate_param(Symbol(name)) || is_thalamus_param(Symbol(name)) || name in ("cB", "kD") || push!(problems, "sweep.vary: unknown parameter \"$name\"")
        # around a phenotype of a run, these settings come from that run (init.jl): sweep_settings_from_config checks then
        isempty(sweep["center"]) || continue
        Symbol(name) in THIRD_POPULATION_PARAMS && cfg["genotype"]["populations"] == 2 && push!(problems,
            "sweep.vary: \"$name\" belongs to the third population, which genotype.populations = 2 leaves out")
        Symbol(name) in GAP_JUNCTION_CHOICES[cfg["genotype"]["gap_junctions"]] && push!(problems,
            "sweep.vary: \"$name\" is held at 0 by genotype.gap_junctions = \"$(cfg["genotype"]["gap_junctions"])\"")
        Symbol(name) in SLOW_INPUT_CHOICES[cfg["genotype"]["slow_inputs"]] && push!(problems,
            "sweep.vary: \"$name\" is not free with genotype.slow_inputs = \"$(cfg["genotype"]["slow_inputs"])\"")
    end

    gate, thalamus = cfg["gate"], cfg["thalamus"]
    for (section, single) in ("gate" => "shared", "thalamus" => "pair")
        mode = cfg[section]["mode"]
        mode == "per_recording" || section == "thalamus" && mode == "loop" || continue
        n = cfg[section]["recordings"]
        fitness["recording"] == 0 || push!(problems,
            "$section.mode = \"$mode\" fits all recordings at once: leave fitness.recording at 0, or use $section.mode = \"$single\"")
        for (name, trials) in ("ga.num_trials" => ga["num_trials"], "cmaes.num_trials" => cfg["cmaes"]["num_trials"],
                               "sweep.num_trials" => sweep["num_trials"],
                               "early_stop.first_trials" => early_stop["enabled"] ? early_stop["first_trials"] : 0)
            0 < trials < n && push!(problems, "$name ($trials) must be at least $section.recordings ($n): each recording needs trials of its own")
        end
        for key in (section == "gate" ? ("start_depth", "start_timescale") : mode == "loop" ? ("start_loops",) : ("start_strengths",))
            values = cfg[section][key]
            length(values) in (1, n) || push!(problems, "$section.$key has $(length(values)) values for $n recordings")
        end
    end
    n_scored = fitness["recordings"]
    if n_scored > 1
        fitness["recording"] == 0 || push!(problems, "fitness.recordings = $n_scored scores all recordings, one by one: leave fitness.recording at 0")
        for (name, trials) in ("ga.num_trials" => ga["num_trials"], "cmaes.num_trials" => cfg["cmaes"]["num_trials"], "sweep.num_trials" => sweep["num_trials"],
                               "early_stop.first_trials" => early_stop["enabled"] ? early_stop["first_trials"] : 0)
            0 < trials < n_scored && push!(problems, "$name ($trials) must be at least fitness.recordings ($n_scored): each recording needs trials of its own")
        end
    end
    thalamus["mode"] == "loop" && length(thalamus["start_strengths"]) > 1 && push!(problems,
        "thalamus.start_strengths has $(length(thalamus["start_strengths"])) values, but thalamus.mode = \"loop\" has one strength for all recordings: only the loop differs (start_loops)")
    gate["mode"] == "per_recording" && thalamus["mode"] in ("per_recording", "loop") && gate["recordings"] != thalamus["recordings"] && push!(problems,
        "gate.recordings ($(gate["recordings"])) and thalamus.recordings ($(thalamus["recordings"])) must be the same")
    search = cfg["search"]
    if !isempty(search["change"])
        isempty(search["start"]) && push!(problems, "search.change changes the starting node: it needs search.start")
        try
            parse_changes(search["change"])
        catch e
            push!(problems, "search.change: $(sprint(showerror, e))")
        end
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

