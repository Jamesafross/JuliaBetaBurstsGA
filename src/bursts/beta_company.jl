# When beta is strong, is the rest of the spectrum strong too? What scripts/meg/beta_company.jl explains and measures
# in the MEG, and scripts/network/slow_loop.jl in the network.

"""Phase-shuffled copies per signal."""
const N_SHUFFLED = 5

"""What `beta_company` measures."""
const COMPANY = ("within beta", "with low", "with high", "shift (Hz)")

"""The four values of one signal, before taking off those of its shuffled copies."""
function beta_company(signal::AbstractVector, fs::Real)
    n = round(Int, fs)                       # 1 s, so bin k + 1 is k Hz
    taper = DSP.hanning(n)
    starts = 1:(n ÷ 2):(length(signal) - n + 1)
    powers = reduce(hcat, [abs2.(DSP.rfft(taper .* (piece .- mean(piece))))
                           for piece in (view(signal, s:(s + n - 1)) for s in starts)])
    log_power(low, high) = log.(vec(sum(view(powers, (low + 1):(high + 1), :); dims = 1)))
    in_beta = view(powers, 14:31, :)
    frequency = vec(sum((13:30) .* in_beta; dims = 1) ./ sum(in_beta; dims = 1))
    beta = log_power(13, 30)
    order = sortperm(beta)
    quarter = length(order) ÷ 4
    return [cor(log_power(13, 20), log_power(22, 30)), cor(beta, log_power(3, 9)), cor(beta, log_power(33, 45)),
            mean(frequency[order[(end - quarter + 1):end]]) - mean(frequency[order[1:quarter]])]
end

"""The four values of every row of `data` (regions × time) above those of phase-shuffled copies: 4 × regions."""
function beta_company_above_noise(data::AbstractMatrix, fs::Real)
    values = fill(NaN, length(COMPANY), size(data, 1))
    Threads.@threads for row in axes(data, 1)
        signal = collect(Float64, view(data, row, :))
        (all(isfinite, signal) && !allequal(signal)) || continue
        shuffled = phase_shuffled(repeat(permutedims(signal), N_SHUFFLED), Xoshiro(hash(("company", row))))
        values[:, row] = beta_company(signal, fs) .- mean(beta_company(copy, fs) for copy in eachrow(shuffled))
    end
    return values
end
