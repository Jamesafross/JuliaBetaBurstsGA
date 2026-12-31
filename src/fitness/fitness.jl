# The fitness of a phenotype: how far its burst statistics are from the MEG
# ones. For each statistic, the Wasserstein-1 distance between the model's
# values (one per simulated trial) and the MEG values (one per region),
# divided by a scale so the statistics are comparable, then summed. Lower is
# better. Optionally ([fitness] width_weight > 0) each statistic also gets a
# width term: how much the spread (interquartile range) of the model's values
# differs from the MEG spread, relative to the MEG spread. A GA run can fit
# without the width terms first ([fitness] width_from_generation): they are
# still computed and saved, but count towards the total only from then on
# (`WIDTH_TERMS_COUNT`, `fitness_total`). With [fitness] match = "typical" the
# distance is instead between the two medians, and there are no width terms: one
# parameter set is asked to be the typical region, not to spread like 78
# different ones (`stat_distance`). Optionally ([fitness] e_beta_weight
# > 0) an E-beta term asks the E population to take part in the beta rhythm
# (src/model/e_beta.jl), and ([fitness] near_hopf_weight > 0) a near-Hopf term for a
# node close to the onset of a beta oscillation (src/model/near_hopf.jl), and ([fitness]
# rates_weight > 0) one for plausible firing rates (src/model/firing_rates.jl).
#
# Each statistic can be the raw one ("duration") or its excess over noise with
# the signal's own spectrum ("duration_excess", src/bursts/burst_noise.jl), for
# the MEG and the model alike. An excess gives no credit for burst statistics that
# follow from the spectrum alone.

"""
    read_burst_stat(path) -> Vector{Float64}

Read a burst statistics file (any shape) as a vector, dropping NaN/Inf
values (trials or regions with no bursts, or whose HMM collapsed to one
state). Throws if nothing finite is left.
"""
function read_burst_stat(path::AbstractString)
    v = filter(isfinite, vec(Float64.(readdlm(path))))
    isempty(v) && throw(ArgumentError("no finite values in $path"))
    return v
end

"""
    read_meg_stat(path, recording; regions = :all, long_burst_ms = 230) -> Vector{Float64}

The MEG values of one burst statistic: every region of every recording
(`recording = 0`), or only the regions of recording number `recording`
(row `recording` of the file: one row per recording, in the order of
meg_data/real_data_files.txt). With `regions = :long`, only those whose bursts last longer than
`long_burst_ms` on average in that recording. NaN/Inf values are dropped.
"""
function read_meg_stat(path::AbstractString, recording::Integer; regions::Symbol = :all, long_burst_ms::Real = 230.0)
    recording == 0 && regions === :all && return read_burst_stat(path)
    rows = readdlm(path)
    0 <= recording <= size(rows, 1) || throw(ArgumentError(
        "recording $recording is asked for ([fitness] recording or [gate] recordings), but $path has $(size(rows, 1)) recordings (rows)"))
    chosen = trues(size(rows))
    recording == 0 || (chosen[setdiff(axes(rows, 1), recording), :] .= false)
    if regions === :long
        durations = readdlm(joinpath(dirname(path), "real_data_$(stat_suffix(:duration)).txt"))
        chosen .&= durations .> long_burst_ms
    end
    values = filter(isfinite, Float64.(rows[chosen]))
    which = (regions === :long ? "regions with bursts over $long_burst_ms ms, " : "") * "recording $recording"
    isempty(values) && throw(ArgumentError("no MEG values for $which in $path"))
    return values
end

"""
    read_model_stat(path, recording, recordings) -> Vector{Float64}

The model's values of one burst statistic (one per trial), as `read_burst_stat`. With more than one of `recordings`,
only the trials that stand for recording number `recording` (`recording_of_trial`).
"""
function read_model_stat(path::AbstractString, recording::Integer, recordings::Integer)
    recordings > 1 || return read_burst_stat(path)
    values = filter(isfinite, vec(Float64.(readdlm(path)))[recording:recordings:end])
    isempty(values) && throw(ArgumentError("no finite values in $path for recording $recording"))
    return values
end

const FITNESS_SCALES = (:meg_std, :meg_mean, :none)

"""
    stat_distance(meg_values, model_values, match) -> Float64

How far the model's values of a burst statistic are from the MEG's
([fitness] match). `:distribution`: the Wasserstein-1 distance between the two
distributions, so the model's values must also spread like the MEG's.
`:typical`: the distance between the two medians, for one parameter set
that stands for the typical region.
"""
function stat_distance(meg_values::AbstractVector{<:Real}, model_values::AbstractVector{<:Real}, match::Symbol)
    match === :distribution && return EMD(meg_values, model_values)
    match === :typical      && return abs(median(meg_values) - median(model_values))
    throw(ArgumentError("unknown fitness match :$match; use :distribution or :typical"))
end

"""
    fitness_options_from_config(cfg) -> NamedTuple

Fitness settings from the optional `[fitness]` section in config/ga/fitness.toml:

- `stats`: which burst statistics to compare (names from
  `BURST_STAT_SUFFIXES`: duration, power, num_bursts, interval, or from
  `EXCESS_STAT_SUFFIXES`: the same with `_excess`, over noise with the same spectrum).
  Default: duration, power, num_bursts.
- `match`: `"distribution"` (default) compares the whole distributions,
  `"typical"` only their medians (`stat_distance`). `"typical"` also turns the
  width terms off, whatever `width_weight` says.
- `scale`: how each Wasserstein distance is made unit-free before summing.
  `"meg_std"` (default) divides by the standard deviation of that statistic
  across the MEG regions, `"meg_mean"` by its MEG mean, `"none"` keeps the
  raw distances (the old behaviour).
- `weights`: one weight per statistic (default all 1).
- `recording`: 0 (default) compares with every MEG recording pooled; k
  compares with recording k only (row k of meg_data/real_data_*.txt, named
  in real_data_files.txt), to fit one person at a time.
- `regions`: `"all"` (default) compares with every region, `"long"` only with those whose bursts last longer than
  `long_burst_ms`. The scale is still that of all regions.
- `recordings`: how many recordings one node is fitted to at once, each with a gate or thalamic input of its own
  (`[gate]` or `[thalamus] mode = "per_recording"`, or `"loop"`), otherwise 1. Every trial is compared with its own recording
  (`recording_of_trial`), and each term is the mean over the recordings.
- `width_weight`: the weight of an extra width term per
  statistic, `|IQR(model) - IQR(MEG)| / IQR(MEG)` (`width_term`), times the
  statistic's weight. The width terms show up as their own fitness terms,
  named `<stat>_width` (`fitness_term_names`). 0 turns them off (the old
  fitness). config/ga sets 1; without a `[fitness]` section it is 0.
- `width_weights`: one extra factor per statistic for its width term (empty:
  all 1), e.g. `[1, 0, 1]` keeps the duration and rate width terms and drops
  the amplitude one.
- `e_beta_weight`: the weight of the E-beta term (`e_beta_term` of the
  trials' `e_beta_ratio`s), named `e_beta`. 0 (the default without a
  `[fitness]` section) turns it off; the ratios are still saved.
- `e_beta_band`: the beta band (Hz) of the E-beta ratio, default 13-30.
- `beta_share_target`: the `beta_rhythm_share` the unfiltered output should have, also part of
  the E-beta term (`beta_rhythm_score`). 0 (the default without a `[fitness]`
  section): not asked for.
- `near_hopf_weight`: the weight of the near-Hopf term (`near_hopf_penalty`, with
  `e_beta_band` as its band), named `near_hopf`. 0 (the default without a
  `[fitness]` section) turns it off.
- `near_hopf_decay_rate`: the decay rate (per second) up to which that term is 0.
- `rates_weight`: the weight of the firing-rate term (`rates_penalty`), named `rates`. 0 (the
  default without a `[fitness]` section) turns it off.
- `max_rate_E`, `max_rate_S`: the rates (Hz) of E and S above which that term grows.
- `min_rate`: the rate (Hz) below which it grows for any population; 0 (the default) for no floor.
- `min_rate_E`: the same for E alone, if higher.
- `min_loop_gain`: the `best_loop_gain` below which that term grows, by up to 1; 0 (the default) turns it off.
- `loop_gain_to_inhibitory`: how much of the input from other regions goes onto I in that measure, as a share of that onto E.

`[fitness] width_from_generation` is not in here: the GA reads it
(`ga_settings_from_config`) and switches the width terms on with
`set_width_terms_count!`.
"""
function fitness_options_from_config(cfg::AbstractDict)
    section = get(cfg, "fitness", Dict{String,Any}())
    stats = Tuple(Symbol.(get(section, "stats", ["duration", "power", "num_bursts"])))
    match = Symbol(get(section, "match", "distribution"))
    scale = Symbol(get(section, "scale", "meg_std"))
    weights = Tuple(Float64.(get(section, "weights", ones(length(stats)))))
    recording = Int(get(section, "recording", 0))
    regions = Symbol(get(section, "regions", "all"))
    long_burst_ms = Float64(get(section, "long_burst_ms", 230.0))
    recordings = 1
    for name in ("gate", "thalamus")
        input = get(cfg, name, Dict{String,Any}())
        (get(input, "mode", "off") == "per_recording" || name == "thalamus" && thalamus_per_recording(get(input, "mode", "off"))) && (recordings = Int(input["recordings"]))
    end
    width_weight = match === :typical ? 0.0 : Float64(get(section, "width_weight", 0.0))
    width_weights = Tuple(Float64.(get(section, "width_weights", Float64[])))
    isempty(width_weights) && (width_weights = ntuple(_ -> 1.0, length(stats)))
    e_beta_weight = Float64(get(section, "e_beta_weight", 0.0))
    e_beta_band = Tuple(Float64.(get(section, "e_beta_band", [13.0, 30.0])))
    beta_share_target = Float64(get(section, "beta_share_target", 0.0))
    near_hopf_weight = Float64(get(section, "near_hopf_weight", 0.0))
    near_hopf_decay_rate = Float64(get(section, "near_hopf_decay_rate", 3.0))
    rates_weight = Float64(get(section, "rates_weight", 0.0))
    max_rate_E = Float64(get(section, "max_rate_E", 10.0))
    max_rate_S = Float64(get(section, "max_rate_S", 20.0))
    min_rate = Float64(get(section, "min_rate", 0.0))
    min_rate_E = Float64(get(section, "min_rate_E", 0.0))
    min_loop_gain = Float64(get(section, "min_loop_gain", 0.0))
    loop_gain_to_inhibitory = Float64(get(section, "loop_gain_to_inhibitory", 0.0))
    return (; stats, match, scale, weights, recording, regions, long_burst_ms, recordings, width_weight, width_weights, e_beta_weight, e_beta_band,
            beta_share_target, near_hopf_weight, near_hopf_decay_rate, rates_weight, max_rate_E, max_rate_S, min_rate,
            min_rate_E, min_loop_gain, loop_gain_to_inhibitory)
end

"""
Whether the width terms count towards the total fitness (`fitness_total`).
Always true, except in a GA run before `[fitness] width_from_generation`
(see `set_width_terms_count!`). The terms themselves are computed and saved
either way.
"""
const WIDTH_TERMS_COUNT = Ref(true)

"""Make the width terms count towards the total fitness (`true`) or not (`false`)."""
set_width_terms_count!(count::Bool) = (WIDTH_TERMS_COUNT[] = count)

"""
    fitness_total(terms) -> Float64

The fitness from its separate `terms` (as `fitness_terms` returns them): their
sum, leaving out the width terms (`<stat>_width`) while
`WIDTH_TERMS_COUNT[]` is false.
"""
function fitness_total(terms::NamedTuple)
    WIDTH_TERMS_COUNT[] && return sum(terms)
    return sum(value for (name, value) in pairs(terms) if !endswith(string(name), "_width"); init = 0.0)
end

"""
    fitness_term_names(stats, width_weight, e_beta_weight = 0, near_hopf_weight = 0, rates_weight = 0) -> Tuple of Symbols

The names of the separate fitness terms, in order: one per statistic in
`stats`, then, if `width_weight > 0`, one width term per statistic named
`<stat>_width` (e.g. `:duration_width`), then, if `e_beta_weight > 0`, the
E-beta term `:e_beta`, then, if `near_hopf_weight > 0`, the near-Hopf term `:near_hopf`,
then, if `rates_weight > 0`, the firing-rate term `:rates`.
"""
function fitness_term_names(stats, width_weight::Real, e_beta_weight::Real = 0.0, near_hopf_weight::Real = 0.0,
                            rates_weight::Real = 0.0)
    names = width_weight > 0 ? (Tuple(stats)..., (width_term_name(name) for name in stats)...) : Tuple(stats)
    e_beta_weight > 0 && (names = (names..., :e_beta))
    near_hopf_weight > 0 && (names = (names..., :near_hopf))
    return rates_weight > 0 ? (names..., :rates) : names
end

"""The name of the width term of statistic `name`, e.g. `:duration` -> `:duration_width`."""
width_term_name(name::Symbol) = Symbol(name, "_width")

"""
    interquartile_range(values) -> Float64

The spread of `values`: the 75th minus the 25th percentile (linear
interpolation between data points, as numpy's default).
"""
interquartile_range(values::AbstractVector{<:Real}) =
    quantile(values, 0.75) - quantile(values, 0.25)

"""
    width_term(meg_values, model_values) -> Float64

How much the spread of the model's values differs from the MEG spread:
`|IQR(model) - IQR(MEG)| / IQR(MEG)`. 0 when the spreads match, 1 when the
model has no spread at all (or twice the MEG spread). Throws if the MEG
values have no spread.
"""
function width_term(meg_values::AbstractVector{<:Real}, model_values::AbstractVector{<:Real})
    meg_spread = interquartile_range(meg_values)
    meg_spread > 0 || throw(ArgumentError("cannot use a width term: the MEG values have no spread (IQR 0)"))
    return abs(interquartile_range(model_values) - meg_spread) / meg_spread
end

"""
    stat_scale(real, scale) -> Float64

The divisor that makes the distance for one statistic unit-free.
"""
function stat_scale(meg_values::AbstractVector, scale::Symbol)
    scale === :none     && return 1.0
    scale === :meg_std  && return std(meg_values)
    scale === :meg_mean && return abs(mean(meg_values))
    throw(ArgumentError("unknown fitness scale :$scale; use one of $FITNESS_SCALES"))
end

"""
    check_meg_reference(meg_data_dir; stats = (:duration, :power, :num_bursts))

Stop with a clear error if the MEG reference file
`meg_data_dir/real_data_<suffix>.txt` of any statistic in `stats` is missing. The GA and CMA-ES call this
before the first generation, so a missing file is found at once instead of
failing every phenotype's fitness. `meg_data/` is not in git: the files come
from `scripts/meg/make_meg_reference.jl`, or are copied from another machine.
"""
function check_meg_reference(meg_data_dir::AbstractString; stats = (:duration, :power, :num_bursts))
    names = ["real_data_$(stat_suffix(name)).txt" for name in stats]
    missing_files = filter(name -> !isfile(joinpath(meg_data_dir, name)), names)
    isempty(missing_files) && return nothing
    throw(ArgumentError("""MEG reference data missing in $meg_data_dir: $(join(missing_files, ", ")).
        meg_data/ is not tracked by git. Make the files with
            bfit make_meg_reference [folder of MEG recordings, default meg_data/raw_data]
        (add --bursts.method=hmm if this run was started with the HMM),
        or copy them from another machine."""))
end

"""
    fitness_terms(meg_data_dir, model_data_dir; stats, match, scale, weights, recording, regions, long_burst_ms,
                  recordings, width_weight, width_weights, e_beta_weight, e_beta_band, beta_share_target,
                  near_hopf_weight, near_hopf_decay_rate, rates_weight, max_rate_E, max_rate_S, min_rate) -> NamedTuple

The weighted, scaled distance between the MEG and model values of each
statistic in `stats` (`stat_distance`: Wasserstein-1 between the distributions,
or between the medians with `match = :typical`; MEG: all recordings, or only
`recording`; see `read_meg_stat`). If `width_weight > 0`, also a width term
per statistic (`width_term` × `width_weight` × the statistic's weight ×
its `width_weights` factor), named `<stat>_width`. If `e_beta_weight > 0`,
also the E-beta term, `e_beta_weight` × `e_beta_term` of the ratios saved in
`model_data_dir/E_BETA_FILE`, named `e_beta` (`e_beta_band` and `beta_share_target`
are used when the ratios are computed, not here). The names are
`fitness_term_names(stats, width_weight, e_beta_weight, near_hopf_weight, rates_weight)`. If
`near_hopf_weight > 0`, the next term is `near_hopf_weight` × the penalty saved in
`model_data_dir/NEAR_HOPF_FILE`, named `near_hopf`, and if `rates_weight > 0` the last one is
`rates_weight` × the penalty in `model_data_dir/RATES_FILE`, named `rates` (its limits are used
when the penalty is computed, not here). With more than one of `recordings` the terms of the statistics
are the means of `terms_by_recording`.
"""
function fitness_terms(meg_data_dir::AbstractString, model_data_dir::AbstractString;
                       stats = (:duration, :power, :num_bursts), match::Symbol = :distribution,
                       scale::Symbol = :meg_std,
                       weights = ntuple(_ -> 1.0, length(stats)), recording::Integer = 0,
                       regions::Symbol = :all, long_burst_ms::Real = 230.0, recordings::Integer = 1,
                       width_weight::Real = 0.0, width_weights = ntuple(_ -> 1.0, length(stats)),
                       e_beta_weight::Real = 0.0, e_beta_band = (13.0, 30.0), beta_share_target::Real = 0.0,
                       near_hopf_weight::Real = 0.0, near_hopf_decay_rate::Real = 3.0,
                       rates_weight::Real = 0.0, max_rate_E::Real = 10.0, max_rate_S::Real = 20.0, min_rate::Real = 0.0,
                       min_rate_E::Real = 0.0, min_loop_gain::Real = 0.0, loop_gain_to_inhibitory::Real = 0.0)
    length(weights) == length(stats) || throw(ArgumentError(
        "fitness weights ($(length(weights))) and stats ($(length(stats))) differ in length"))
    length(width_weights) == length(stats) || throw(ArgumentError(
        "fitness width_weights ($(length(width_weights))) and stats ($(length(stats))) differ in length"))
    stat_terms = mean(terms_by_recording(meg_data_dir, model_data_dir; stats, match, scale, weights, recording, regions,
                                         long_burst_ms, recordings, width_weight, width_weights))
    e_beta_terms = Float64[]
    if e_beta_weight > 0
        ratios = vec(Float64.(readdlm(joinpath(model_data_dir, E_BETA_FILE))))
        push!(e_beta_terms, e_beta_weight * e_beta_term(ratios))
    end
    near_hopf_terms = near_hopf_weight > 0 ?
        [near_hopf_weight * mean(readdlm(joinpath(model_data_dir, NEAR_HOPF_FILE)))] : Float64[]
    rates_terms = rates_weight > 0 ?
        [rates_weight * mean(readdlm(joinpath(model_data_dir, RATES_FILE)))] : Float64[]
    names = fitness_term_names(stats, width_weight, e_beta_weight, near_hopf_weight, rates_weight)
    return NamedTuple{names}(Tuple(vcat(stat_terms, e_beta_terms, near_hopf_terms, rates_terms)))
end

"""
    terms_by_recording(meg_data_dir, model_data_dir; stats, ...) -> Vector of Vectors

The terms of the burst statistics (then their width terms) for each recording the node is fitted to at once, or a single
set of terms if `recordings` is 1. Keyword arguments as `fitness_terms`, which averages them.
"""
function terms_by_recording(meg_data_dir::AbstractString, model_data_dir::AbstractString; stats, match, scale, weights, recording,
                            regions, long_burst_ms, recordings, width_weight, width_weights, other...)
    return map(1:recordings) do k
        meg_recording = recordings > 1 ? k : recording
        distance_terms, width_terms = Float64[], Float64[]
        for (name, weight, width_factor) in zip(stats, weights, width_weights)
            suffix = stat_suffix(name)
            meg_file = joinpath(meg_data_dir, "real_data_$(suffix).txt")
            meg_values = read_meg_stat(meg_file, meg_recording; regions, long_burst_ms)
            model_values = read_model_stat(joinpath(model_data_dir, "pop_current_$(suffix).txt"), k, recordings)
            divisor = stat_scale(read_meg_stat(meg_file, meg_recording), scale)
            (isfinite(divisor) && divisor > 0) || throw(ArgumentError("cannot scale $name by :$scale (MEG value $divisor)"))
            push!(distance_terms, weight * stat_distance(meg_values, model_values, match) / divisor)
            width_weight > 0 && push!(width_terms, weight * width_weight * width_factor * width_term(meg_values, model_values))
        end
        vcat(distance_terms, width_terms)
    end
end

"""
    calculate_fitness(meg_data_dir, model_data_dir; kwargs...) -> Float64

The total of `fitness_terms` (`fitness_total`; lower is better). Keyword
arguments as in `fitness_options_from_config`.
"""
calculate_fitness(meg_data_dir::AbstractString, model_data_dir::AbstractString; kwargs...) =
    fitness_total(fitness_terms(meg_data_dir, model_data_dir; kwargs...))


"""Earth mover's distance: the Wasserstein-1 distance between two samples."""
EMD(meg_values::AbstractVector{<:Real}, model_values::AbstractVector{<:Real}) =
    wasserstein1d(meg_values, model_values; p = 1)

"""
    meg_reference(meg_data_dir; stats, match, scale, weights, recording, width_weight, width_weights) -> NamedTuple

The MEG values of each fitness statistic with their divisor and weight (and
the width term weight), read once so fitnesses can be computed from burst
statistics held in memory (`fitness_of_trials`). Keyword arguments as in
`fitness_options_from_config`.
"""
function meg_reference(meg_data_dir::AbstractString; stats = (:duration, :power, :num_bursts),
                       match::Symbol = :distribution, scale::Symbol = :meg_std, weights = ntuple(_ -> 1.0, length(stats)),
                       recording::Integer = 0, regions::Symbol = :all, long_burst_ms::Real = 230.0, recordings::Integer = 1,
                       width_weight::Real = 0.0, width_weights = ntuple(_ -> 1.0, length(stats)), e_beta_weight::Real = 0.0,
                       e_beta_band = (13.0, 30.0), beta_share_target::Real = 0.0,
                       near_hopf_weight::Real = 0.0, near_hopf_decay_rate::Real = 3.0,
                       rates_weight::Real = 0.0, max_rate_E::Real = 10.0, max_rate_S::Real = 20.0, min_rate::Real = 0.0,
                       min_rate_E::Real = 0.0, min_loop_gain::Real = 0.0, loop_gain_to_inhibitory::Real = 0.0)
    # one set of values and one divisor per statistic and recording
    chosen = recordings > 1 ? (1:recordings) : (recording:recording)
    meg_file(name) = joinpath(meg_data_dir, "real_data_$(stat_suffix(name)).txt")
    values = [read_meg_stat(meg_file(name), k; regions, long_burst_ms) for name in stats, k in chosen]
    divisors = [stat_scale(read_meg_stat(meg_file(name), k), scale) for name in stats, k in chosen]
    return (; stats = Tuple(stats), match, values, divisors, weights = collect(Float64, weights),
            width_weight = Float64(width_weight), width_weights = collect(Float64, width_weights),
            e_beta_weight = Float64(e_beta_weight), near_hopf_weight = Float64(near_hopf_weight),
            rates_weight = Float64(rates_weight))
end

"""
    fitness_of_trials(meg, burst_stats, trials) -> Float64

The summed fitness (as `calculate_fitness`) of a phenotype's burst
statistics (one value per trial, as `burst_stats` returns them) using
only the trials at positions `trials`, which may repeat (position 1 is trial 1). `Inf` if a statistic has no finite value in those trials.
"""
function fitness_of_trials(meg, burst_stats, trials::AbstractVector{<:Integer})
    total = 0.0
    recordings = size(meg.values, 2)
    for r in 1:recordings, (k, name) in enumerate(meg.stats)
        of_recording = filter(trial -> recording_of_trial(trial, recordings) == r, trials)
        model_values = filter(isfinite, getproperty(burst_stats, name)[of_recording])
        isempty(model_values) && return Inf
        total += meg.weights[k] * stat_distance(meg.values[k, r], model_values, meg.match) / meg.divisors[k, r] / recordings
        if meg.width_weight > 0 && WIDTH_TERMS_COUNT[]
            total += meg.weights[k] * meg.width_weight * meg.width_weights[k] * width_term(meg.values[k, r], model_values) / recordings
        end
    end
    meg.e_beta_weight > 0 && (total += meg.e_beta_weight * e_beta_term(burst_stats.e_beta[trials]))
    meg.near_hopf_weight > 0 && (total += meg.near_hopf_weight * mean(burst_stats.near_hopf[trials]))
    meg.rates_weight > 0 && (total += meg.rates_weight * mean(burst_stats.rates[trials]))
    return total
end

"""
    shape_targets(meg_data_dir; options = fitness_options, amplitude = false) -> Vector of (spread, scale)

The MEG's median beta spread and its scale (as in the fitness) for each recording a node is fitted to, or one for all
together. With `amplitude`, and burst amplitude (`power`) in the fitness, also `amplitude` and `amplitude_scale`.
Empty if the fitness has no `beta_spread`.
"""
function shape_targets(meg_data_dir::AbstractString; options = fitness_options, amplitude::Bool = false)
    :beta_spread in get(options, :stats, ()) || return NamedTuple{(:spread, :scale),NTuple{2,Float64}}[]
    stats = amplitude && :power in options.stats ? (:beta_spread, :power) : (:beta_spread,)
    ones_each = map(_ -> 1.0, stats)
    meg = meg_reference(meg_data_dir; options..., stats, weights = ones_each, width_weights = ones_each)
    return map(axes(meg.values, 2)) do r
        spread = (spread = median(meg.values[1, r]), scale = meg.divisors[1, r])
        length(stats) == 1 ? spread : merge(spread, (amplitude = median(meg.values[2, r]), amplitude_scale = meg.divisors[2, r]))
    end
end

"""
    shape_penalty(params, targets; options = fitness_options) -> Float64

What the beta-spread term, the beta-share part of the E-beta term and, if the `targets` have it, the burst-amplitude term
would be for this node, worked out without simulating (`beta_spread_and_share`): how the search's screen finds nodes as damped as the MEG's broad spectrum
asks for. With several resting points the worst one counts; a node without one gets the values of a node with no beta. 0 without `targets`.
"""
function shape_penalty(params, targets; options = fitness_options)
    isempty(targets) && return 0.0
    spread_weight = options.weights[findfirst(==(:beta_spread), options.stats)]
    share_target = get(options, :beta_share_target, 0.0)
    share_weight = share_target > 0 ? get(options, :e_beta_weight, 0.0) : 0.0
    amplitude_weight = haskey(first(targets), :amplitude) ? options.weights[findfirst(==(:power), options.stats)] : 0.0
    penalty((; spread, share, amplitude)) =
        spread_weight * mean(abs(spread - target.spread) / target.scale for target in targets) +
        (share_weight > 0 ? share_weight * max(0.0, 1 - share / share_target) : 0.0) +
        (amplitude_weight > 0 ? amplitude_weight * mean(abs(amplitude - target.amplitude) / target.amplitude_scale for target in targets) : 0.0)
    return maximum(penalty, beta_spread_and_share(params); init = -Inf) |>
           worst -> isfinite(worst) ? worst : penalty((spread = 0.0, share = 0.0, amplitude = 0.0))
end
