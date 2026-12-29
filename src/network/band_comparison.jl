# Is the MEG's beta FC specific to beta? The amplitude envelope correlation
# (AEC) in several frequency bands, and how alike the bands are. Used by
# scripts/meg/fc_by_band.jl.

const FC_BANDS = ["theta" => (4, 8), "alpha" => (8, 13), "low beta" => (13, 20), "high beta" => (20, 30),
                  "beta" => (13, 30), "broadband" => (4, 48)]

"""
    band_aecs(data, fs; bands = FC_BANDS, new_fs, orthogonalisation, window_s) -> Vector{Matrix}

The AEC of one recording (regions × time at `fs` Hz) in every band, computed as
`analyse_recording` does for beta: resampled to `new_fs` Hz, then
`envelope_correlation`.
"""
function band_aecs(data::AbstractMatrix, fs::Real; bands = FC_BANDS, new_fs::Real = 100,
                   orthogonalisation::AbstractString = "pairwise", window_s::Real = 1.0)
    resampled = resample_rows(data, fs, new_fs)
    return [envelope_correlation(resampled, new_fs; band, orthogonalisation, window_s) for (_, band) in bands]
end

"""
    similarity_between_bands(recordings_a, recordings_b) -> (; same_recording, other_recording, corrected)

How alike the FC of two bands is, from one matrix per recording for each:

- `same_recording`: mean correlation of the two bands within a recording. Both
  bands share that recording's chance fluctuations and artefacts, which raises it;
- `other_recording`: mean correlation of one band in one recording with the
  other band in another recording, so only what repeats counts;
- `corrected`: `other_recording` divided by the square root of the two bands'
  own agreement between recordings (Spearman's correction for noise).
  About 1 if the bands have the same FC and differ only by noise. NaN if either
  band does not repeat (agreement of 0 or below).
"""
function similarity_between_bands(recordings_a::AbstractVector{<:AbstractMatrix},
                                  recordings_b::AbstractVector{<:AbstractMatrix})
    recordings = eachindex(recordings_a, recordings_b)
    same_recording = mean(connectivity_similarity(recordings_a[i], recordings_b[i]) for i in recordings)
    pairs = [(i, j) for i in recordings for j in recordings if i != j]
    isempty(pairs) && return (; same_recording, other_recording = NaN, corrected = NaN)
    other_recording = mean(connectivity_similarity(recordings_a[i], recordings_b[j]) for (i, j) in pairs)
    repeats_a, repeats_b = similarity_between_trials(recordings_a), similarity_between_trials(recordings_b)
    corrected = min(repeats_a, repeats_b) > 0 ? other_recording / sqrt(repeats_a * repeats_b) : NaN
    return (; same_recording, other_recording, corrected)
end
