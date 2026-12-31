# When beta is strong, is the rest of the spectrum strong too, and does beta's frequency move?
#
#   bfit beta_company DATA_DIR [SAMPLING_RATE]
#
# e.g. bfit beta_company ~/data/Vidaurre_NatComms2018_resting_state
#
# The slow gate (src/model/noise_gate.jl) multiplies all of a node's noise, so beta should wax and wane
# together with the frequencies around it. If a neuromodulator changes the strength of the node's input
# synapses instead, the input's mean moves too, which also shifts beta's frequency. Something that acts on
# the beta rhythm alone does neither. Burst statistics cannot tell these apart; this can.
#
# DATA_DIR holds one .mat/.jld2 file per subject, at SAMPLING_RATE Hz (default 250), as for bfit subject_bursts.
# Every region's signal is cut into 1 s windows, half overlapping, and over the windows:
#   within beta   correlation of log power at 13-20 Hz with that at 22-30 Hz: does beta move as one?
#   with low      ... of log power at 13-30 Hz with that at 3-9 Hz
#   with high     ... of log power at 13-30 Hz with that at 33-45 Hz
#   shift         beta's mean frequency in the strongest quarter of the windows minus the weakest quarter (Hz)
# all minus the same in 5 phase-shuffled copies of the signal, so noise with the same spectrum gives 0 on average.
#
# All of it is measured twice. An alpha rhythm that waxes and wanes spreads into the 9 and 13 Hz bins, and at
# 11 Hz gives a "with low" of about 0.1 and a "shift" of about -0.2 Hz by itself, with a steady beta. So the
# second set stays away from alpha: beta is 17-30 Hz (its halves 17-22 and 25-30 Hz) and low is 3-6 Hz. Made-up
# signals in which only alpha changes give 0 there. Trust that set for "with low" and "shift".
#
# Each subject gets the mean over their regions. Muscle activity raises 33-45 Hz (and some beta), so
# "with high" alone does not prove a shared input; "with low" is not affected by it.
# Saves meg_data/subjects/<name of DATA_DIR>/beta_company.csv. Needs a minute or two and no simulation.

include(joinpath(@__DIR__, "..", "..", "src", "setup", "init.jl"))

args = script_args()
isempty(args) && error("which folder? e.g. bfit beta_company ~/data/Vidaurre_NatComms2018_resting_state")
data_dir = rstrip(abspath(expanduser(args[1])), '/')
isdir(data_dir) || error("there is no folder $data_dir")
const COMPANY_FS = parse(Float64, get(args, 2, "250"))
const N_SHUFFLED = 5
const COMPANY = ("within beta", "with low", "with high", "shift (Hz)")

"""The bands (Hz) of each set: beta, its lower and upper part, and those below and above it."""
const BAND_SETS = (
    (name = "beta 13-30 Hz", column = "", beta = (13, 30), lower = (13, 20), upper = (22, 30), low = (3, 9), high = (33, 45)),
    (name = "away from alpha: beta 17-30 Hz, low 3-6 Hz", column = "_no_alpha",
     beta = (17, 30), lower = (17, 22), upper = (25, 30), low = (3, 6), high = (33, 45)))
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

files = meg_files(data_dir)
isempty(files) && error("no .mat or .jld2 files in $data_dir")
files = files[in_number_order(basename.(files))]
names = first.(splitext.(basename.(files)))
rows = map(files, names) do file, name
    data = filter_output!(load_meg_matrix(file; varname = "X"), COMPANY_FS)
    values = beta_company_above_noise(data, COMPANY_FS)
    usable = [all(isfinite, column) for column in eachcol(values)]
    any(usable) || error("$name: no usable regions")
    row = vec(mean(values[:, usable]; dims = 2))
    println("  $(rpad(name, 12)) within beta $(round(row[1]; digits = 3)), away from alpha $(round(row[1 + length(COMPANY)]; digits = 3))")
    flush(stdout)
    row
end
table = reduce(hcat, rows)

out_dir = mkpath(joinpath(project_root, "meg_data", "subjects", basename(data_dir)))
open(joinpath(out_dir, "beta_company.csv"), "w") do io
    println(io, join(["subject"; [title * bands.column for bands in BAND_SETS for title in ("within_beta", "with_low", "with_high", "shift_hz")]], ","))
    foreach((name, row) -> println(io, join([name; row], ",")), names, rows)
end

# duration above noise of the same people, if bfit subject_bursts has been run on this folder
excess = Dict{String,Float64}()
bursts_file = joinpath(out_dir, "subjects.csv")
if isfile(bursts_file)
    lines = split.(readlines(bursts_file), ',')
    column = findfirst(==("duration_excess_ms"), lines[1])
    column === nothing || foreach(line -> line[2] == "whole" && (excess[line[1]] = parse(Float64, line[column])), lines[2:end])
end
have = [haskey(excess, name) for name in names]

println("\nOver the $(length(files)) subjects (mean over the regions, minus noise with the same spectrum):")
for (set, bands) in enumerate(BAND_SETS), (k, title) in enumerate(COMPANY)
    k == 1 && println("\n", bands.name, "\n", rpad("", 14), join(lpad.(["10%", "median", "90%", "above 0"], 9)),
                      count(have) > 2 ? "   rank r with burst duration above noise" : "")
    values = table[(set - 1) * length(COMPANY) + k, :]
    cells = [string.(round.(quantile(values, (0.1, 0.5, 0.9)); digits = 3))...; "$(count(>(0), values))/$(length(values))"]
    r = count(have) > 2 ? string(round(corspearman(values[have], [excess[name] for name in names[have]]); digits = 2)) : ""
    println(rpad(title, 14), join(lpad.(cells, 9)), "   ", r)
end
println("\nSaved beta_company.csv in $out_dir")
