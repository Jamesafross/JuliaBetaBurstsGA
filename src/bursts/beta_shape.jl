# Two things about beta that burst statistics do not say: how broad its spectrum is, and how
# long its strength is remembered. The fitness can use them like burst statistics
# ([fitness] stats = ["beta_spread", "similarity_300", ...]), for the MEG and the model alike.
#
# - beta_spread: over how many Hz the 13-30 Hz power is spread (`effective_bandwidth`): 17.25 if it is
#   flat, a few Hz for a sharp rhythm. Noise with a sharp peak has long bursts, so a node can
#   get the MEG's burst durations for the wrong reason if this is not asked for.
# - similarity_300, _500, _1000, _2000: autocorrelation of the beta envelope that many ms apart. About 0 if
#   each burst is independent of the last, above 0 if beta waxes and wanes slowly. Burst statistics hardly
#   depend on how slowly, so without this the gate's timescale (noise_gate.jl) cannot be fitted.
#
# Both are too low in short recordings (the spectrum is noisier, and the mean is taken out of a shorter
# stretch), so everything is measured in pieces of about `SHAPE_PIECE_S` and averaged.

"""How far apart (ms) the beta envelope is compared with itself."""
const SIMILARITY_GAPS_MS = (300, 500, 1000, 2000)

"""The names of the shape statistics and the suffixes of their files."""
const SHAPE_STAT_SUFFIXES = (beta_spread = "beta_spread", similarity_300 = "envelope_similarity_300",
                             similarity_500 = "envelope_similarity_500", similarity_1000 = "envelope_similarity_1000",
                             similarity_2000 = "envelope_similarity_2000")

"""The length (s) of the pieces a recording is cut into. A recording shorter than two pieces is measured whole."""
const SHAPE_PIECE_S = 60

"""How many times per second the envelope is read: more says little, as it is a 17 Hz wide signal's."""
const ENVELOPE_RATE = 10

"""
    beta_shape_stats(data, fs; band = (13, 30), threaded = true) -> NamedTuple

The shape statistics (`SHAPE_STAT_SUFFIXES`) of every row of `data` (trials or regions × time, at `fs` Hz).
NaN for a row that is not finite or is constant.
"""
function beta_shape_stats(data::AbstractMatrix, fs::Real; band = (13, 30), threaded::Bool = true)
    values = fill(NaN, size(data, 1), length(SHAPE_STAT_SUFFIXES))
    beta_filter = digitalfilter(Bandpass(band...), Butterworth(3); fs)
    measure(row) = (values[row, :] .= beta_shape(collect(Float64, view(data, row, :)), fs, beta_filter, band))
    usable = [row for row in axes(data, 1) if all(isfinite, view(data, row, :)) && !allequal(view(data, row, :))]
    if threaded && Threads.nthreads() > 1
        Threads.@threads for row in usable
            measure(row)
        end
    else
        foreach(measure, usable)
    end
    return NamedTuple{keys(SHAPE_STAT_SUFFIXES)}(Tuple(values[:, column] for column in axes(values, 2)))
end

"""The shape statistics of one signal, in the order of `SHAPE_STAT_SUFFIXES`."""
function beta_shape(signal::Vector{Float64}, fs::Real, beta_filter, band)
    n_pieces = max(1, floor(Int, length(signal) / (SHAPE_PIECE_S * fs)))
    pieces(values) = (n = length(values) ÷ n_pieces; [values[(k - 1) * n + 1:k * n] for k in 1:n_pieces])
    spread = mean(pieces(signal)) do piece
        frequencies, powers = power_spectra(permutedims(piece), fs)
        effective_bandwidth(frequencies, vec(powers); band)
    end
    envelope = abs.(hilbert(filtfilt(beta_filter, signal)))
    # half a second at each end is left out: the filter is not settled there
    sampled = envelope[round.(Int, (0.5 * fs):(fs / ENVELOPE_RATE):(length(envelope) - 0.5 * fs))]
    gaps = [gap * ENVELOPE_RATE ÷ 1000 for gap in SIMILARITY_GAPS_MS]
    similarity = mean(piece -> length(piece) > last(gaps) ? autocor(piece, gaps) : fill(NaN, length(gaps)), pieces(sampled))
    return [spread; similarity]
end
