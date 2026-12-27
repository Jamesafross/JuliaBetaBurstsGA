# Functional connectivity measures, applied in the same way to the network
# simulations and to the MEG data.
#
# - Beta amplitude envelope correlation (AEC): band-pass each region to the
#   beta band, take the Hilbert amplitude envelope, average it in windows and
#   correlate the envelopes between regions. MEG source signals leak into
#   each other (zero-lag correlations that are not real connectivity), so MEG
#   AEC is computed after orthogonalising the signals; the same is done to
#   the model so the two are compared like for like.
# - Beta coherence: how constant the phase difference (and amplitude ratio) of
#   two regions' beta signals is, the measure of Finger et al. (2016). It keeps
#   zero-lag coupling, and with it source leakage; the imaginary coherence
#   leaves both out.
# - BOLD-like FC, to compare with resting-state fMRI FC: the beta envelope
#   (no orthogonalisation: the model has no source leakage), averaged per
#   fMRI volume (TR), convolved with the canonical haemodynamic response,
#   then correlated between regions, as fMRI timeseries are.
# - Burst coincidence: how often two regions are in a beta burst (HMM
#   state or threshold, see src/bursts) at the same time, compared with chance.
# - Comparisons between two connectivity matrices (model vs MEG, or
#   structure vs function).

using DSP: digitalfilter, Bandpass, Butterworth, filtfilt, hilbert, conv

"""
    bandpass(data, fs; band = (13, 30), order = 4) -> Matrix

Zero-phase Butterworth band-pass filter of each row of `data` (regions × time).
"""
function bandpass(data::AbstractMatrix, fs::Real; band = (13, 30), order::Integer = 4)
    beta_filter = digitalfilter(Bandpass(band[1], band[2]), Butterworth(order); fs)
    filtered = similar(data, Float64)
    for region in axes(data, 1)
        filtered[region, :] = filtfilt(beta_filter, Vector{Float64}(data[region, :]))
    end
    return filtered
end

"""Hilbert amplitude envelope of a band-limited signal."""
amplitude_envelope(signal::AbstractVector) = abs.(hilbert(signal))

"""
    window_average(envelope, samples_per_window) -> Vector

Mean of `envelope` in consecutive non-overlapping windows (the last partial
window is dropped). With `samples_per_window <= 1` the envelope is returned
unchanged.
"""
function window_average(envelope::AbstractVector, samples_per_window::Integer)
    samples_per_window <= 1 && return collect(envelope)
    n_windows = length(envelope) ÷ samples_per_window
    return [mean(view(envelope, (w - 1) * samples_per_window + 1:w * samples_per_window)) for w in 1:n_windows]
end

"""
    canonical_hrf(dt; length_s = 32) -> Vector

The canonical (SPM) haemodynamic response sampled every `dt` seconds: a
gamma peaking at ~5 s minus a 1/6 undershoot gamma peaking at ~15 s,
scaled to sum to 1.
"""
function canonical_hrf(dt::Real; length_s::Real = 32.0)
    t = 0:dt:length_s
    response = @. t^5 * exp(-t) / 120 - t^15 * exp(-t) / (6 * 1.307674368e12)   # Γ(6) = 120, Γ(16) = 15!
    return response ./ sum(response)
end

"""
    bold_correlation(data, fs; band = (13, 30), tr_s = 0.6) -> Matrix

BOLD-like FC of a simulation (regions × time, sampled at `fs`): each region's
beta amplitude envelope averaged per volume of `tr_s` seconds, convolved
with `canonical_hrf`, the first 32 s (the response's length) dropped, and
the resulting timeseries correlated between regions (diagonal 0).
"""
function bold_correlation(data::AbstractMatrix, fs::Real; band = (13, 30), tr_s::Real = 0.6)
    beta = bandpass(data, fs; band)
    samples_per_volume = round(Int, tr_s * fs)
    hrf = canonical_hrf(samples_per_volume / fs)
    bold = map(axes(beta, 1)) do region
        envelope = window_average(amplitude_envelope(beta[region, :]), samples_per_volume)
        length(envelope) > length(hrf) || throw(ArgumentError("simulation too short for the haemodynamic response"))
        conv(envelope, hrf)[length(hrf):length(envelope)]
    end
    correlations = cor(reduce(hcat, bold))
    correlations[diagind(correlations)] .= 0
    return correlations
end

"""
    orthogonalise(target, reference) -> Vector

Remove from `target` the part that is a zero-lag copy of `reference`
(linear regression), which is what source leakage looks like.
"""
orthogonalise(target::AbstractVector, reference::AbstractVector) =
    target .- reference .* (dot(reference, target) / dot(reference, reference))

"""
    orthogonalised_envelope(target, reference, samples_per_window) -> Vector

The windowed envelope of `target` after `orthogonalise` to `reference`, from
the analytic signals (`hilbert`) of the two. The Hilbert transform is linear,
so the analytic signal of target - slope * reference is the same combination
of their analytic signals: this gives the same as
`window_average(amplitude_envelope(orthogonalise(...)), samples_per_window)`
without a new Hilbert transform for every pair of regions.
"""
function orthogonalised_envelope(target::AbstractVector{<:Complex}, reference::AbstractVector{<:Complex},
                                 samples_per_window::Integer)
    slope = dot_of_real_parts(reference, target) / dot_of_real_parts(reference, reference)
    samples_per_window = max(samples_per_window, 1)
    n_windows = length(target) ÷ samples_per_window
    length(reference) == length(target) || throw(DimensionMismatch("signals of different lengths"))
    envelope = Vector{Float64}(undef, n_windows)
    for window in 1:n_windows
        total = 0.0
        # in bounds: whole windows within both signals
        @inbounds @simd for t in (window - 1) * samples_per_window + 1:window * samples_per_window
            total += sqrt(abs2(target[t] - slope * reference[t]))
        end
        envelope[window] = total / samples_per_window
    end
    return envelope
end

"""Dot product of the real parts of two analytic signals, i.e. of the signals themselves."""
function dot_of_real_parts(a::AbstractVector{<:Complex}, b::AbstractVector{<:Complex})
    total = 0.0
    @simd for t in eachindex(a, b)
        total += real(a[t]) * real(b[t])
    end
    return total
end

"""
    symmetric_orthogonalise(signals; max_iterations = 100, tolerance = 1e-8) -> Matrix

Orthogonalise all regions at once (Colclough et al. 2015, NeuroImage 117):
find the set of mutually orthogonal signals that is closest to the original
ones, keeping each signal's scale. `signals` is time × regions.
"""
function symmetric_orthogonalise(signals::AbstractMatrix; max_iterations::Integer = 100,
                                 tolerance::Real = 1e-8)
    scales = ones(size(signals, 2))
    orthonormal = similar(signals, Float64)
    previous_error = Inf
    for _ in 1:max_iterations
        decomposition = svd(signals .* scales')
        orthonormal = decomposition.U * decomposition.Vt
        scales = vec(sum(signals .* orthonormal; dims = 1))
        misfit = sum(abs2, signals .- orthonormal .* scales')
        abs(previous_error - misfit) <= tolerance * misfit && break
        previous_error = misfit
    end
    return orthonormal .* scales'
end

"""
    envelope_correlation(data, fs; band = (13, 30), orthogonalisation = "pairwise",
                         window_s = 1.0) -> Matrix

Beta amplitude envelope correlation between every pair of regions of
`data` (regions × time, sampled at `fs` Hz). Returns a symmetric
regions × regions matrix with a zero diagonal.

`orthogonalisation`:
- `"pairwise"`: for each pair, orthogonalise one region's band-limited signal
  to the other's before taking its envelope, in both directions, and average
  the two correlations (Hipp et al. 2012; Brookes et al. 2012);
- `"symmetric"`: orthogonalise all regions at once (`symmetric_orthogonalise`);
- `"none"`: plain envelope correlation.

`window_s`: envelopes are averaged in windows of this length (s) before
being correlated; 0 keeps every sample.
"""
function envelope_correlation(data::AbstractMatrix, fs::Real; band = (13, 30),
                              orthogonalisation::AbstractString = "pairwise", window_s::Real = 1.0)
    n_regions = size(data, 1)
    beta = bandpass(data, fs; band)
    samples_per_window = round(Int, window_s * fs)
    envelope(signal) = window_average(amplitude_envelope(signal), samples_per_window)
    correlations = zeros(n_regions, n_regions)

    if orthogonalisation == "none" || orthogonalisation == "symmetric"
        signals = orthogonalisation == "symmetric" ? permutedims(symmetric_orthogonalise(permutedims(beta))) : beta
        envelopes = reduce(hcat, [envelope(signals[r, :]) for r in 1:n_regions])
        correlations .= cor(envelopes)
    elseif orthogonalisation == "pairwise"
        analytic_signals = [hilbert(beta[r, :]) for r in 1:n_regions]
        own_envelopes = [window_average(abs.(signal), samples_per_window) for signal in analytic_signals]
        # correlation of region `a`'s envelope with that of region `b`
        # orthogonalised to `a`, filled in for every ordered pair
        Threads.@threads for a in 1:n_regions
            for b in 1:n_regions
                a == b && continue
                b_without_a = orthogonalised_envelope(analytic_signals[b], analytic_signals[a], samples_per_window)
                correlations[a, b] = cor(own_envelopes[a], b_without_a)
            end
        end
        correlations .= (correlations .+ correlations') ./ 2
    else
        throw(ArgumentError("orthogonalisation must be \"pairwise\", \"symmetric\" or \"none\""))
    end
    correlations[diagind(correlations)] .= 0
    return correlations
end

"""
    beta_coherence(data, fs; band = (13, 30)) -> (; coherence, imaginary_coherence)

Phase coupling between every pair of regions of `data` (regions × time,
sampled at `fs` Hz), as in Finger et al. (2016, PLoS Comput Biol
12:e1005025): band-pass, take the analytic signals `A` (Hilbert transform),
average the cross-spectrum `A_m conj(A_n)` over time and divide it by the
square root of the two auto-spectra. Returns two symmetric matrices from 0
to 1, with a zero diagonal:

- `coherence`: the absolute value. High for any constant phase difference,
  zero lag included, so source leakage raises it in MEG;
- `imaginary_coherence`: the absolute imaginary part, which a zero-lag copy
  does not contribute to (Nolte et al. 2004).
"""
function beta_coherence(data::AbstractMatrix, fs::Real; band = (13, 30))
    beta = bandpass(data, fs; band)
    analytic = reduce(hcat, [hilbert(beta[region, :]) for region in axes(beta, 1)])      # time × regions
    cross_spectrum = analytic' * analytic
    power = real.(diag(cross_spectrum))
    coherency = cross_spectrum ./ sqrt.(power .* power')
    coherence, imaginary_coherence = abs.(coherency), abs.(imag.(coherency))
    for matrix in (coherence, imaginary_coherence)
        matrix[diagind(matrix)] .= 0
    end
    return (; coherence, imaginary_coherence)
end

"""
    burst_coincidence(burst_mask) -> NamedTuple

How often pairs of regions burst together, from a regions × time Bool
matrix that is `true` while a region is in its burst state. Returns
regions × regions matrices (zero diagonal):

- `coincidence_ratio`: time both regions burst, divided by the time expected
  if they burst independently (P(both) / (P(a) P(b))); 1 means chance level,
  above 1 means bursts co-occur more often than chance;
- `overlap`: time both burst divided by time either bursts (Jaccard index).
"""
function burst_coincidence(burst_mask::AbstractMatrix{Bool})
    n_regions = size(burst_mask, 1)
    in_burst = Float64.(burst_mask)
    fraction_bursting = vec(mean(in_burst; dims = 2))
    fraction_both = (in_burst * in_burst') ./ size(burst_mask, 2)
    fraction_either = fraction_bursting .+ fraction_bursting' .- fraction_both
    coincidence_ratio = fraction_both ./ (fraction_bursting .* fraction_bursting')
    overlap = fraction_both ./ fraction_either
    for matrix in (coincidence_ratio, overlap)
        matrix[.!isfinite.(matrix)] .= NaN
        matrix[diagind(matrix)] .= 0
    end
    return (; coincidence_ratio, overlap)
end

"""Values above the diagonal of a square matrix, as a vector."""
upper_triangle(matrix::AbstractMatrix) = [matrix[i, j] for j in axes(matrix, 2) for i in axes(matrix, 1) if i < j]

"""
    connectivity_similarity(a, b) -> Float64

Pearson correlation between the upper triangles of two connectivity matrices
(pairs that are not finite in either are left out). This is the usual
measure of how well a model's FC pattern matches the data, or how well
structure predicts function. A matrix that is not symmetric (structural
weights with `normalisation = "region_input"`) counts by the average of its two
directions.
"""
function connectivity_similarity(a::AbstractMatrix, b::AbstractMatrix)
    x, y = upper_triangle((a .+ a') ./ 2), upper_triangle((b .+ b') ./ 2)
    usable = isfinite.(x) .& isfinite.(y)
    count(usable) < 3 && return NaN
    return cor(x[usable], y[usable])
end

"""
    structural_similarity(a, b) -> Float64

Structural similarity index (SSIM) between the upper triangles of two
connectivity matrices, over the same pairs as `connectivity_similarity`: 1 only
if they are equal. The correlation ignores how strong the FC is
overall; this also falls when the means or the spreads differ, e.g. when the
model's AEC is twice the MEG's.

One value for the whole matrix, not the average over small windows used for photos:
windows would depend on the order of the regions. The two constants that
keep it defined for flat matrices are the usual ones for values up to 1.

A matrix with only the right region strengths still scores high, as it does
in the correlation: `without_region_strengths` is what shows the finer pattern.
"""
function structural_similarity(a::AbstractMatrix, b::AbstractMatrix)
    x, y = upper_triangle((a .+ a') ./ 2), upper_triangle((b .+ b') ./ 2)
    usable = isfinite.(x) .& isfinite.(y)
    count(usable) < 3 && return NaN
    x, y = x[usable], y[usable]
    c1, c2 = 0.01^2, 0.03^2
    same_mean = (2 * mean(x) * mean(y) + c1) / (mean(x)^2 + mean(y)^2 + c1)
    same_shape_and_spread = (2 * cov(x, y) + c2) / (var(x) + var(y) + c2)
    return same_mean * same_shape_and_spread
end

"""
    region_strengths(matrix; max_steps = 1000) -> Vector

Each region's overall connection strength: the values for which
`strength[i] * strength[j]` is closest (least squares) to the connection
between every pair of regions i ≠ j. Found by solving for each region given the
others, half a step at a time, until the strengths stop changing.
Assumes no missing connections.
"""
function region_strengths(matrix::AbstractMatrix; max_steps::Integer = 1000)
    n = size(matrix, 1)
    connections = (matrix .+ matrix') ./ 2
    connections[diagind(connections)] .= 0
    mean_connection = sum(connections) / (n * (n - 1))
    isfinite(mean_connection) || return fill(NaN, n)
    strengths = fill(sqrt(max(abs(mean_connection), 1e-6)), n)
    for _ in 1:max_steps
        others_squared = max.(sum(abs2, strengths) .- strengths .^ 2, 1e-12)
        updated = strengths ./ 2 .+ (connections * strengths) ./ (2 .* others_squared)
        change = maximum(abs, updated .- strengths)
        strengths = updated
        change < 1e-12 && break
    end
    return sum(strengths) < 0 ? -strengths : strengths
end

"""
    without_region_strengths(matrix) -> Matrix

The connections minus what the two regions' overall strengths predict
(`strength[i] * strength[j]`): which pairs are connected more or less than
expected. Some regions have strong FC with everything and others weak FC with
everything, and that alone can give two matrices a high
`connectivity_similarity`; comparing these remainders shows how much of the
finer pattern agrees.

The strengths are multiplied, not added: with a sum, two weak regions are
expected to have less FC than they can (below 0), so the weak regions look like
a block of their own. Until 26 Dec 2026 they were added, and a fit
could raise its pattern r that way.
"""
function without_region_strengths(matrix::AbstractMatrix)
    strengths = region_strengths(matrix)
    return (matrix .+ matrix') ./ 2 .- strengths .* strengths'
end

"""
    functional_connectivity(data, fs; band, orthogonalisation, window_s,
                            burst_mask = nothing) -> NamedTuple

All the connectivity measures for one recording or simulation: `aec`
(orthogonalised beta envelope correlation), `coherence` and
`imaginary_coherence` (see `beta_coherence`), and, if a burst mask from the
HMM is given, `burst_coincidence_ratio` and `burst_overlap`.
"""
function functional_connectivity(data::AbstractMatrix, fs::Real; band = (13, 30),
                                 orthogonalisation::AbstractString = "pairwise",
                                 window_s::Real = 1.0, burst_mask = nothing)
    aec = envelope_correlation(data, fs; band, orthogonalisation, window_s)
    phase_coupling = beta_coherence(data, fs; band)
    burst_mask === nothing && return (; aec, phase_coupling...)
    bursts = burst_coincidence(burst_mask)
    return (; aec, phase_coupling..., burst_coincidence_ratio = bursts.coincidence_ratio, burst_overlap = bursts.overlap)
end
