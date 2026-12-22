# Turning a network simulation (or an MEG recording) into the numbers we
# compare: per-region burst statistics from the HMM, and functional
# connectivity (beta envelope correlation and burst coincidence).

import HMMMAR
using HMMMAR: hmm_burst_detect_and_stats

"""
    analyse_recording(data, fs; band, orthogonalisation, envelope_window_s,
                      bursts = true, hmm_options = NamedTuple()) -> NamedTuple

Burst statistics and functional connectivity of one recording, `data`
(regions × time at `fs` Hz), simulated or MEG. Returns:

- `fc`: the matrices of `functional_connectivity` (`aec`, and with bursts
  `burst_coincidence_ratio` and `burst_overlap`);
- `burst_stats`: per-region `duration` (ms), `power`, `num_bursts` (per s),
  `interval` (ms) and `fraction_bursting`, or `nothing` without bursts.

Bursts come from the same HMM pipeline the GA uses (`hmm_options` are the
`[hmm]` settings in config/ga/bursts.toml). The envelope correlation is computed on
the data resampled to the HMM rate (`hmm_options.new_fs`, 100 Hz by
default), so the model and MEG go through identical steps.
"""
function analyse_recording(data::AbstractMatrix, fs::Real; band = (13, 30),
                           orthogonalisation::AbstractString = "pairwise",
                           envelope_window_s::Real = 1.0, bursts::Bool = true,
                           hmm_options::NamedTuple = NamedTuple())
    analysis_fs = Float64(get(hmm_options, :new_fs, 100.0))
    resampled = resample_rows(data, fs, analysis_fs)

    burst_mask, burst_stats = nothing, nothing
    if bursts
        result = hmm_burst_detect_and_stats(resampled, analysis_fs; verbose = false, hmm_options...)
        burst_mask = result.burst_mask
        burst_stats = (duration = result.burst_dur, power = result.burst_amp,
                       num_bursts = result.burst_rate, interval = result.burst_interval,
                       fraction_bursting = result.burst_fo)
    end
    fc = functional_connectivity(resampled, analysis_fs; band, orthogonalisation,
                                 window_s = envelope_window_s, burst_mask)
    return (; fc, burst_stats)
end

"""
    resample_rows(data, fs, new_fs) -> Matrix

Each row of `data` resampled from `fs` to `new_fs` Hz (with anti-alias
filtering), using the same routine as the HMM pipeline.
"""
function resample_rows(data::AbstractMatrix, fs::Real, new_fs::Real)
    fs == new_fs && return Matrix{Float64}(data)
    resampled, _ = HMMMAR.downsampledata(Matrix{Float64}(permutedims(data)), [size(data, 2)], new_fs, fs)
    return permutedims(resampled)
end

"""
    average_connectivity(results) -> NamedTuple

Element-wise mean of the `fc` matrices of several `analyse_recording`
results (e.g. several MEG recordings or simulated trials), ignoring NaNs.
"""
function average_connectivity(results)
    names = keys(first(results).fc)
    function nanmean_matrix(name)
        stacked = cat((getproperty(r.fc, name) for r in results)...; dims = 3)
        return dropdims(mapslices(v -> (ok = filter(isfinite, v); isempty(ok) ? NaN : mean(ok)),
                                  stacked; dims = 3); dims = 3)
    end
    return NamedTuple{names}(Tuple(nanmean_matrix(name) for name in names))
end

"""
    compare_with_meg(model_fc, meg_fc, structural_weights) -> NamedTuple

How well the model's connectivity matches the MEG connectivity (correlation
of the upper triangles, for every measure both have), plus how well the
structural connectome alone predicts each (a baseline the model should beat).
"""
function compare_with_meg(model_fc::NamedTuple, meg_fc, structural_weights::AbstractMatrix)
    comparison = Dict{String,Float64}()
    for name in keys(model_fc)
        comparison["model_vs_structure_$(name)"] = connectivity_similarity(model_fc[name], structural_weights)
        if meg_fc !== nothing && haskey(meg_fc, name)
            comparison["model_vs_meg_$(name)"] = connectivity_similarity(model_fc[name], meg_fc[name])
            comparison["meg_vs_structure_$(name)"] = connectivity_similarity(meg_fc[name], structural_weights)
        end
    end
    return comparison
end

"""
    load_meg_connectivity(path) -> Dict or nothing

The MEG functional connectivity saved by
scripts/meg_functional_connectivity.jl, as a Dict of matrices with the
same names as the model's (`aec`, `burst_coincidence_ratio`, ...), or
`nothing` if the file does not exist.
"""
function load_meg_connectivity(path::AbstractString)
    isfile(path) || return nothing
    saved = JLD2.load(path)
    return Dict(Symbol(name) => matrix for (name, matrix) in saved["fc"])
end

"""
    average_connectivity(trial_fcs) -> NamedTuple

Element-wise mean over trials of each connectivity matrix (`trial_fcs`: one
`functional_connectivity` result per trial). Entries that are not finite in a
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
