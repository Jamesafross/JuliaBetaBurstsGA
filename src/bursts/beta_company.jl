# When beta is strong, is the rest of the spectrum strong too? What scripts/meg/beta_company.jl explains and measures
# in the MEG, and scripts/network/slow_loop.jl in the network.

"""Phase-shuffled copies per signal."""
const N_SHUFFLED = 5

"""What `beta_company` measures in each set of bands."""
const COMPANY = ("within beta", "with low", "with high", "shift (Hz)")

"""The bands (Hz) of each set: beta, its lower and upper part, and those below and above it."""
const BAND_SETS = (
    (name = "beta 13-30 Hz", column = "", beta = (13, 30), lower = (13, 20), upper = (22, 30), low = (3, 9), high = (33, 45)),
    (name = "away from alpha: beta 17-30 Hz, low 3-6 Hz", column = "_no_alpha",
     beta = (17, 30), lower = (17, 22), upper = (25, 30), low = (3, 6), high = (33, 45)))

"""How many values `beta_company` gives."""
const N_VALUES = length(COMPANY) * length(BAND_SETS)

"""The values of one signal (`COMPANY` for each of `BAND_SETS`), before taking off those of its shuffled copies."""
function beta_company(signal::AbstractVector, fs::Real)
    n = round(Int, fs)                       # 1 s, so bin k + 1 is k Hz
    taper = DSP.hanning(n)
    starts = 1:(n ÷ 2):(length(signal) - n + 1)
    powers = reduce(hcat, [abs2.(DSP.rfft(taper .* (piece .- mean(piece))))
                           for piece in (view(signal, s:(s + n - 1)) for s in starts)])
    return reduce(vcat, [company_of_bands(powers, bands) for bands in BAND_SETS])
end

"""The four values of one set of bands, from the power in every window (frequencies from 0 Hz in steps of 1 Hz × windows)."""
function company_of_bands(powers::AbstractMatrix, bands)
    in_band((from, to)) = view(powers, (from + 1):(to + 1), :)
    log_power(band) = log.(vec(sum(in_band(band); dims = 1)))
    in_beta = in_band(bands.beta)
    frequency = vec(sum((bands.beta[1]:bands.beta[2]) .* in_beta; dims = 1) ./ sum(in_beta; dims = 1))
    beta = log_power(bands.beta)
    order = sortperm(beta)
    quarter = length(order) ÷ 4
    return [cor(log_power(bands.lower), log_power(bands.upper)), cor(beta, log_power(bands.low)), cor(beta, log_power(bands.high)),
            mean(frequency[order[(end - quarter + 1):end]]) - mean(frequency[order[1:quarter]])]
end

"""The values of every row of `data` (regions × time) above those of phase-shuffled copies: values × regions."""
function beta_company_above_noise(data::AbstractMatrix, fs::Real)
    values = fill(NaN, N_VALUES, size(data, 1))
    Threads.@threads for row in axes(data, 1)
        signal = collect(Float64, view(data, row, :))
        (all(isfinite, signal) && !allequal(signal)) || continue
        shuffled = phase_shuffled(repeat(permutedims(signal), N_SHUFFLED), Xoshiro(hash(("company", row))))
        values[:, row] = beta_company(signal, fs) .- mean(beta_company(copy, fs) for copy in eachrow(shuffled))
    end
    return values
end
