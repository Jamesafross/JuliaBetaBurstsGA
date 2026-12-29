# Turning a network simulation (or an MEG recording) into the numbers we
# compare: per-region burst statistics, and functional
# connectivity (beta envelope correlation and burst coincidence).

import HMMMAR

"""
    analyse_recording(data, fs; band, orthogonalisation, envelope_window_s,
                      bursts = true, burst_options = DEFAULT_BURST_OPTIONS) -> NamedTuple

Burst statistics and functional connectivity of one recording, `data`
(regions × time at `fs` Hz), simulated or MEG. Returns:

- `fc`: the matrices of `functional_connectivity` (`aec`, `coherence`,
  `imaginary_coherence`, and with bursts
  `burst_coincidence_ratio` and `burst_overlap`);
- `burst_stats`: per-region `duration` (ms), `power`, `num_bursts` (per s),
  `interval` (ms) and `fraction_bursting`, or `nothing` without bursts.

Bursts are found as in the GA (`burst_options`: see
`burst_options_from_config`). The envelope correlation is computed on the
data resampled to the rate of the burst detection (100 Hz by default), so the model and MEG go through identical steps.
"""
function analyse_recording(data::AbstractMatrix, fs::Real; band = (13, 30),
                           orthogonalisation::AbstractString = "pairwise",
                           envelope_window_s::Real = 1.0, bursts::Bool = true,
                           burst_options::NamedTuple = DEFAULT_BURST_OPTIONS)
    analysis_fs = burst_sampling_rate(burst_options)
    resampled = resample_rows(data, fs, analysis_fs)

    burst_mask, region_stats = nothing, nothing
    if bursts
        found = burst_stats(resampled, analysis_fs, burst_options)
        burst_mask = found.burst_mask
        names = (saved_stat_names(found)..., :fraction_bursting, :collapsed)
        region_stats = NamedTuple{names}(found)
    end
    fc = functional_connectivity(resampled, analysis_fs; band, orthogonalisation,
                                 window_s = envelope_window_s, burst_mask)
    return (; fc, burst_stats = region_stats)
end

"""
    resample_rows(data, fs, new_fs) -> Matrix

Each row of `data` resampled from `fs` to `new_fs` Hz (with anti-alias
filtering), using the same routine as the HMM pipeline, after subtracting
its mean.

The mean has to go first: the resampling filter treats the signal as 0
before its start and after its end. The model's output (unlike the MEG) has
a large mean, so it would begin and end with a step, which rings through the
beta band in every region at the same moment. That looks like correlated
envelopes, strongest between the regions with the largest mean (the
best-connected ones), so like connectivity that follows the structure.
"""
function resample_rows(data::AbstractMatrix, fs::Real, new_fs::Real)
    centred = data .- mean(data; dims = 2)
    fs == new_fs && return centred
    resampled, _ = HMMMAR.downsampledata(permutedims(centred), [size(data, 2)], new_fs, fs)
    return permutedims(resampled)
end

"""
    compare_with_meg(model_fc, meg_fc, structural_weights) -> NamedTuple

How well the model's connectivity matches the MEG connectivity (correlation
of the upper triangles, for every measure both have), plus how well the
structural connectome alone predicts each (a baseline the model should beat).

`model_vs_meg_<measure>` is also split in two: `strength_vs_meg_<measure>`
compares only the regions' overall strengths (`region_strengths`), and
`pattern_vs_meg_<measure>` what is left without them
(`without_region_strengths`), which pairs are connected more than expected.
`ssim_vs_meg_<measure>` is their `structural_similarity`, which also counts
how strong the connectivity is overall.
"""
function compare_with_meg(model_fc::NamedTuple, meg_fc, structural_weights::AbstractMatrix)
    comparison = Dict{String,Float64}()
    for name in keys(model_fc)
        comparison["model_vs_structure_$(name)"] = connectivity_similarity(model_fc[name], structural_weights)
        if meg_fc !== nothing && haskey(meg_fc, name)
            comparison["model_vs_meg_$(name)"] = connectivity_similarity(model_fc[name], meg_fc[name])
            comparison["ssim_vs_meg_$(name)"] = structural_similarity(model_fc[name], meg_fc[name])
            comparison["strength_vs_meg_$(name)"] = cor(region_strengths(model_fc[name]), region_strengths(meg_fc[name]))
            comparison["pattern_vs_meg_$(name)"] =
                connectivity_similarity(without_region_strengths(model_fc[name]), without_region_strengths(meg_fc[name]))
            comparison["meg_vs_structure_$(name)"] = connectivity_similarity(meg_fc[name], structural_weights)
        end
    end
    return comparison
end

"""
    load_meg_connectivity(path, analysis; burst_method = :hmm) -> Dict or nothing

The MEG functional connectivity saved by
scripts/meg/meg_functional_connectivity.jl, as a Dict of matrices with the
same names as the model's (`aec`, `burst_coincidence_ratio`, ...), or
`nothing` if the file does not exist. `analysis` is the [analysis] section
the model's connectivity is computed with: an error is thrown if the MEG's
was computed with another band, orthogonalisation or envelope window,
because the two could not be compared. The burst measures are left out if
the MEG's bursts were found with another method than `burst_method`.
"""
function load_meg_connectivity(path::AbstractString, analysis::AbstractDict; burst_method::Symbol = :hmm)
    isfile(path) || return nothing
    saved = JLD2.load(path)
    for setting in ("band", "orthogonalisation", "envelope_window_s")
        meg_value = saved["analysis"][setting]
        meg_value == analysis[setting] || throw(ArgumentError(
            "the MEG connectivity in $path was computed with $setting = $meg_value, the model's uses " *
            "$(analysis[setting]): rerun scripts/meg/meg_functional_connectivity.jl with the same setting " *
            "(or leave the MEG out with --analysis.meg_fc=none)"))
    end
    fc = Dict(Symbol(name) => matrix for (name, matrix) in saved["fc"])
    if get(saved, "burst_method", "hmm") != String(burst_method)
        log_info("MEG bursts in $path were not found with the $burst_method method: burst coincidence not compared")
        filter!(measure -> !startswith(String(first(measure)), "burst_"), fc)
    end
    return fc
end

"""
    meg_matrix(meg_fc, measure) -> Matrix or nothing

The MEG's matrix of one measure (`:coherence`, `:aec`, ...). `nothing` without MEG connectivity, or, with a message, if
its file was made before the measure existed.
"""
function meg_matrix(meg_fc, measure::Symbol)
    meg_fc === nothing && return nothing
    haskey(meg_fc, measure) && return meg_fc[measure]
    println("The saved MEG connectivity has no $measure, so the model's is NOT compared with it: ",
            "rerun scripts/meg/meg_functional_connectivity.jl to add it")
    return nothing
end

"""
    load_meg_recording_fcs(path, measure = :aec) -> Vector{Matrix{Float64}}

One connectivity measure of each MEG recording, from the file saved by
scripts/meg/meg_functional_connectivity.jl.
"""
load_meg_recording_fcs(path::AbstractString, measure::Symbol = :aec) =
    [Matrix{Float64}(recording[string(measure)]) for recording in JLD2.load(path)["per_file_fc"]]

"""
    meg_similarity_ceiling(recording_fcs) -> (; between_recordings, ceiling)

Roughly the highest correlation with the averaged MEG connectivity that a model can be
expected to reach, given how much the recordings differ from each other:

- `between_recordings`: mean correlation between the matrices of two recordings, r;
- `ceiling`: √(n r / (1 + (n - 1) r)), the expected correlation of the mean of
  the n recordings with the pattern they share (Spearman-Brown).

Both are NaN for a single recording; the ceiling is 0 if the recordings have
nothing in common. It is only a guide, and an optimistic one: source leakage
that is the same in every recording makes them agree more.
"""
function meg_similarity_ceiling(recording_fcs::AbstractVector{<:AbstractMatrix})
    n = length(recording_fcs)
    between_recordings = similarity_between_trials(recording_fcs)
    shared = max(between_recordings, 0.0)
    return (; between_recordings, ceiling = sqrt(n * shared / (1 + (n - 1) * shared)))
end

"""One line on `meg_similarity_ceiling`, for the scripts to print."""
function describe_meg_ceiling(recording_fcs::AbstractVector{<:AbstractMatrix}; label::AbstractString = "beta AEC")
    length(recording_fcs) < 2 && return "One MEG recording: no estimate of how high the model-vs-MEG r can go"
    result = meg_similarity_ceiling(recording_fcs)
    return "The $(length(recording_fcs)) MEG recordings' $label matrices correlate at r = " *
           "$(round(result.between_recordings; digits = 2)) with each other, so even a perfect model would reach " *
           "at most about r = $(round(result.ceiling; digits = 2)) with their mean"
end

"""
    average_connectivity(trial_fcs) -> NamedTuple

Element-wise mean over trials (or MEG recordings) of each connectivity matrix
(`trial_fcs`: one `functional_connectivity` result per trial). Entries that are not finite in a
trial are left out of the mean; NaN if they are in every trial.
"""
function average_connectivity(trial_fcs::AbstractVector{<:NamedTuple})
    names = keys(first(trial_fcs))
    averages = map(names) do name
        matrices = [fc[name] for fc in trial_fcs]
        map(CartesianIndices(first(matrices))) do index
            values = filter(isfinite, [matrix[index] for matrix in matrices])
            isempty(values) ? NaN : mean(values)
        end
    end
    return NamedTuple{names}(averages)
end

"""
    similarity_between_trials(matrices) -> Float64

Mean correlation (upper triangles) between the matrices of every pair of
trials: near 0 when they are noise, near 1 when one trial already shows the
pattern. NaN for a single trial.
"""
function similarity_between_trials(matrices::AbstractVector{<:AbstractMatrix})
    pairs = [(i, j) for j in eachindex(matrices) for i in 1:j-1]
    isempty(pairs) && return NaN
    return mean(connectivity_similarity(matrices[i], matrices[j]) for (i, j) in pairs)
end

"""Mean of the finite values of `values` (`NaN` if there are none)."""
function finite_mean(values)
    finite_values = filter(isfinite, values)
    return isempty(finite_values) ? NaN : mean(finite_values)
end

"""Regions with a burst rate under 0.2 per second, or no rate at all (HMM collapsed or failed)."""
count_silent_regions(rates) = count(rate -> !isfinite(rate) || rate < 0.2, rates)
