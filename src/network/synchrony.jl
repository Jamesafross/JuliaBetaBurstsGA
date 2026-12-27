# Does the network lock into one rhythm? Measures of how much all regions move
# together, applied in the same way to a simulation and to an MEG recording.
#
# - Kuramoto order parameter R(t): at each moment, how well the regions' beta
#   phases line up (0 = spread evenly, 1 = all the same). Its mean is the
#   synchrony, its standard deviation over time the metastability (Shanahan
#   2010, Chaos 20:013108; Deco et al. 2017, Sci Rep 7:3095).
# - One phase pattern: conduction delays can hold the regions at fixed but
#   different phases, a locked network that R(t) misses. The largest eigenvalue
#   of the complex phase locking matrix counts that too.
# - Phase locking value (PLV) of every pair: how constant their phase difference is.
# - One amplitude mode: the share of the envelope correlations (AEC) that the first
#   eigenvector explains.
#
# R(t) depends on zero-lag alignment, which is also what a leakage correction
# removes. MEG that has been corrected therefore has R near chance whatever the
# brain does, so compare it with a simulation that has had the same correction
# (`symmetric_orthogonalise`). None of the measures is 0 by chance:
# `shift_regions_in_time` gives the values to expect without any coupling.

using DSP: welch_pgram, freq, power, hanning

"""
    beta_phases(data, fs; band = (13, 30)) -> Matrix{ComplexF64}

The phase of each region's band-passed signal at each moment, as a complex
number of size 1 (time × regions). `data` is regions × time.
"""
function beta_phases(data::AbstractMatrix, fs::Real; band = (13, 30))
    beta = bandpass(data, fs; band)
    analytic = reduce(hcat, [hilbert(beta[region, :]) for region in axes(beta, 1)])
    return analytic ./ abs.(analytic)
end

"""Kuramoto order parameter R(t) of the `beta_phases`: one value from 0 to 1 per sample."""
order_parameter(phases::AbstractMatrix{<:Complex}) = vec(abs.(mean(phases; dims = 2)))

"""
    phase_locking(phases) -> Matrix{ComplexF64}

Mean of exp(i × phase difference) over time for every pair of regions. The
absolute value is the PLV, the angle the usual phase difference.
"""
phase_locking(phases::AbstractMatrix{<:Complex}) = phases' * phases ./ size(phases, 1)

"""
    first_mode_share(matrix) -> Float64

Largest eigenvalue of a correlation-like matrix as a share of their sum, with ones on the
diagonal: 1 if all regions follow one mode, 1 / (number of regions) if they have nothing in common.
"""
function first_mode_share(matrix::AbstractMatrix)
    with_ones = copy(matrix)
    with_ones[diagind(with_ones)] .= 1
    return maximum(eigvals(Hermitian(with_ones))) / size(matrix, 1)
end

"""
    beta_frequencies(data, fs; band = (13, 30)) -> Vector

Each region's mean frequency within the band, weighted by power. (Not the peak:
a spectrum that falls with frequency, like the MEG's, often has its maximum at the
edge of the band.)
"""
function beta_frequencies(data::AbstractMatrix, fs::Real; band = (13, 30))
    segment = round(Int, 2 * fs)        # 0.5 Hz resolution
    return map(eachrow(data)) do signal
        spectrum = welch_pgram(collect(signal), segment, segment ÷ 2; fs, window = hanning)
        in_band = band[1] .<= freq(spectrum) .<= band[2]
        sum(freq(spectrum)[in_band] .* power(spectrum)[in_band]) / sum(power(spectrum)[in_band])
    end
end

"""
    shift_regions_in_time(data; seed = 1) -> Matrix

`data` (regions × time) with every region moved by its own random time, the end wrapped round
to the start. Each region keeps its rhythm and bursts, but nothing links the regions any more.
"""
function shift_regions_in_time(data::AbstractMatrix; seed::Integer = 1)
    rng = Xoshiro(seed)
    return reduce(vcat, [circshift(row, rand(rng, 0:length(row)-1))' for row in eachrow(data)])
end

"""
    synchrony_measures(data, fs; band, orthogonalisation, window_s) -> NamedTuple

How much the regions of `data` (regions × time at `fs` Hz) move together:

- `synchrony`, `metastability`: mean and standard deviation over time of R(t);
- `phase_mode_share`: share of the phase locking in one fixed pattern of phase differences;
- `mean_plv`: mean PLV over pairs;
- `aec_mode_share`: share of the AEC in its first eigenvector;
- `mean_aec`: mean AEC over pairs;
- `frequency_spread`: standard deviation over regions of `beta_frequencies` (Hz);
- `order_parameter`, `plv`, `aec`: what they were computed from, R(t) and the two matrices.

The AEC settings are those of `envelope_correlation`.
"""
function synchrony_measures(data::AbstractMatrix, fs::Real; band = (13, 30),
                            orthogonalisation::AbstractString = "pairwise", window_s::Real = 1.0)
    phases = beta_phases(data, fs; band)
    locking = phase_locking(phases)
    aec = envelope_correlation(data, fs; band, orthogonalisation, window_s)
    alignment = order_parameter(phases)
    plv = abs.(locking)
    return (; synchrony = mean(alignment), metastability = std(alignment),
            phase_mode_share = first_mode_share(locking), mean_plv = mean(upper_triangle(plv)),
            aec_mode_share = first_mode_share(aec), mean_aec = mean(upper_triangle(aec)),
            frequency_spread = std(beta_frequencies(data, fs; band)),
            order_parameter = alignment, plv, aec)
end
