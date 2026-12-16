# The fitness of a phenotype: how far its burst statistics are from the MEG
# ones. For each statistic, the Wasserstein-1 distance between the model's
# values (one per simulated trial) and the MEG values (one per region),
# divided by a scale so the statistics are comparable, then summed. Lower is
# better.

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
    read_meg_stat(path, recording) -> Vector{Float64}

The MEG values of one burst statistic: every region of every recording
(`recording = 0`), or only the regions of recording number `recording`
(row `recording` of the file: one row per recording, in the order of
meg_data/real_data_files.txt). NaN/Inf values are dropped.
"""
function read_meg_stat(path::AbstractString, recording::Integer)
    recording == 0 && return read_burst_stat(path)
    rows = readdlm(path)
    1 <= recording <= size(rows, 1) || throw(ArgumentError(
        "[fitness] recording = $recording, but $path has $(size(rows, 1)) recordings (rows)"))
    values = filter(isfinite, Float64.(rows[recording, :]))
    isempty(values) && throw(ArgumentError("no finite values for recording $recording in $path"))
    return values
end

const FITNESS_SCALES = (:meg_std, :meg_mean, :none)

"""
    fitness_options_from_config(cfg) -> NamedTuple

Fitness settings from the optional `[fitness]` section of config.toml:

- `stats`: which burst statistics to compare (names from
  `BURST_STAT_SUFFIXES`: duration, power, num_bursts, interval).
  Default: duration, power, num_bursts.
- `scale`: how each Wasserstein distance is made unit-free before summing.
  `"meg_std"` (default) divides by the standard deviation of that statistic
  across the MEG regions, `"meg_mean"` by its MEG mean, `"none"` keeps the
  raw distances (the old behaviour).
- `weights`: one weight per statistic (default all 1).
- `recording`: 0 (default) compares with every MEG recording pooled; k
  compares with recording k only (row k of meg_data/real_data_*.txt, named
  in real_data_files.txt), to fit one person at a time.
"""
function fitness_options_from_config(cfg::AbstractDict)
    section = get(cfg, "fitness", Dict{String,Any}())
    stats = Tuple(Symbol.(get(section, "stats", ["duration", "power", "num_bursts"])))
    scale = Symbol(get(section, "scale", "meg_std"))
    weights = Tuple(Float64.(get(section, "weights", ones(length(stats)))))
    recording = Int(get(section, "recording", 0))
    return (; stats, scale, weights, recording)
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
from `scripts/make_meg_reference.jl`, or are copied from another machine.
"""
function check_meg_reference(meg_data_dir::AbstractString; stats = (:duration, :power, :num_bursts))
    names = ["real_data_$(getproperty(BURST_STAT_SUFFIXES, name)).txt" for name in stats]
    missing_files = filter(name -> !isfile(joinpath(meg_data_dir, name)), names)
    isempty(missing_files) && return nothing
    throw(ArgumentError("""MEG reference data missing in $meg_data_dir: $(join(missing_files, ", ")).
        meg_data/ is not tracked by git. Make the files with
            ./run scripts/make_meg_reference.jl [folder of MEG recordings, default meg_data/raw_data]
        or copy them from another machine."""))
end

"""
    fitness_terms(meg_data_dir, model_data_dir; stats, scale, weights, recording) -> NamedTuple

The weighted, scaled Wasserstein-1 distance between the MEG and model
distributions of each statistic in `stats` (MEG: all recordings, or only
`recording`; see `read_meg_stat`).
"""
function fitness_terms(meg_data_dir::AbstractString, model_data_dir::AbstractString;
                       stats = (:duration, :power, :num_bursts), scale::Symbol = :meg_std,
                       weights = ntuple(_ -> 1.0, length(stats)), recording::Integer = 0)
    length(weights) == length(stats) || throw(ArgumentError(
        "fitness weights ($(length(weights))) and stats ($(length(stats))) differ in length"))
    terms = map(stats, Tuple(weights)) do name, weight
        suffix = getproperty(BURST_STAT_SUFFIXES, name)
        meg_values   = read_meg_stat(joinpath(meg_data_dir, "real_data_$(suffix).txt"), recording)
        model_values = read_burst_stat(joinpath(model_data_dir, "pop_current_$(suffix).txt"))
        divisor = stat_scale(meg_values, scale)
        (isfinite(divisor) && divisor > 0) || throw(ArgumentError(
            "cannot scale $name by :$scale (MEG value $divisor)"))
        weight * EMD(meg_values, model_values) / divisor
    end
    return NamedTuple{Tuple(stats)}(terms)
end

"""
    calculate_fitness(meg_data_dir, model_data_dir; kwargs...) -> Float64

Sum of `fitness_terms` (lower is better). Keyword arguments as in
`fitness_options_from_config`.
"""
calculate_fitness(meg_data_dir::AbstractString, model_data_dir::AbstractString; kwargs...) =
    sum(fitness_terms(meg_data_dir, model_data_dir; kwargs...))


"""Earth mover's distance: the Wasserstein-1 distance between two samples."""
EMD(meg_values::AbstractVector{<:Real}, model_values::AbstractVector{<:Real}) =
    wasserstein1d(meg_values, model_values; p = 1)
