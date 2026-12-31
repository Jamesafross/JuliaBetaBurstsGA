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
