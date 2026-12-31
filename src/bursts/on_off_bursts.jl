# Beta in two states of the same recording site, ON and OFF dopaminergic medication, for the basal ganglia
# loop (src/model/basal_ganglia.jl). Used by scripts/runs/basal_ganglia_fit.jl, on patients and model alike.
#
# As in Tinkhauser et al. (2017), Brain 140:2968, both states are held against one threshold, the mean of
# their own 75th percentiles. So stronger beta in one state counts as longer and more frequent bursts there.
# ThresholdBursts.detect_bursts can't do that: it scales every signal to SD 1 and gives it a threshold of its own.

"""The statistics of `on_off_stats`, in order: three of ON, then the same of OFF."""
const ON_OFF_STATS = (:duration_on, :rate_on, :spread_on, :duration_off, :rate_off, :spread_off)

"""How often the beta envelope is read (Hz)."""
const ON_OFF_ENVELOPE_FS = 100

"""
    beta_of_state(signals, fs; band = (13, 30)) -> (; envelope, threshold, spread)

What `on_off_stats` needs of one state of one site: the beta envelope of all its pieces (`signals`, a list of vectors at
`fs` Hz, in a unit that is the same in both states), its 75th percentile, and over how many Hz its beta power is spread (`effective_bandwidth`).
"""
function beta_of_state(signals::AbstractVector{<:AbstractVector}, fs::Real; band = (13, 30))
    envelopes = [Float32.(wavelet_envelope(resample_signal(row, fs, ON_OFF_ENVELOPE_FS), ON_OFF_ENVELOPE_FS; band)) for row in signals]
    spectra = [power_spectra(permutedims(piece), fs) for piece in signals]
    powers = sum(length(piece) .* vec(powers) for (piece, (_, powers)) in zip(signals, spectra))
    spread = effective_bandwidth(first(first(spectra)), powers; band)
    return (; envelope = envelopes, threshold = quantile(reduce(vcat, envelopes), 0.75), spread)
end

"""
    on_off_stats(on, off) -> Vector{Float64}

The `ON_OFF_STATS` of a site from its two states (`beta_of_state`): mean burst duration (ms) and bursts per second, with the same threshold for
both, and the spread of beta (Hz). NaN for a state without bursts.
"""
function on_off_stats(on, off)
    threshold = (on.threshold + off.threshold) / 2
    return reduce(vcat, map((on, off)) do state
        lengths = [length(burst) for envelope in state.envelope for burst in find_bursts(envelope, threshold, ON_OFF_ENVELOPE_FS)]
        seconds = sum(length, state.envelope) / ON_OFF_ENVELOPE_FS
        isempty(lengths) ? [NaN, NaN, state.spread] : [mean(lengths) * 1000 / ON_OFF_ENVELOPE_FS, length(lengths) / seconds, state.spread]
    end)
end

"""
    on_off_misfit(stats, target) -> Float64

How far the statistics of a model are from a patient's: the root mean square of the log ratios, so 0.1 is about 10% off
on average. `Inf` if one of the model's is missing; a target that is NaN is left out.
"""
function on_off_misfit(stats::AbstractVector, target::AbstractVector)
    known = isfinite.(target)
    any(known) || return Inf
    all(value -> isfinite(value) && value > 0, view(stats, known)) || return Inf
    return sqrt(mean(abs2, log.(stats[known] ./ target[known])))
end
