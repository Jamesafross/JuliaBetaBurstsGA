# The model's power spectrum over the MEG's: is the model's beta peak as wide as a real one?
#
#   ./run scripts/power_spectra.jl PHENOTYPE [DATA_DIR] [--section.key=value ...]
#
# e.g. ./run scripts/power_spectra.jl CMAES_three_slow/generations/Gen40/Phenotype10/phenotype10.json
#
# PHENOTYPE is a phenotype file, a Gen<g> folder or a run folder (its best phenotype); DATA_DIR
# holds the .mat/.jld2 recordings (default meg_data/raw_data). Simulates 8 trials of 240 s
# (under a minute). The model's output is filtered as in the fit ([solver] output_band).
#
# Regions with bursts longer than LONG_BURSTS_MS are shown on their own if
# meg_data/threshold/ has the burst durations of the same recordings
# (scripts/make_meg_reference.jl --bursts.method=threshold).
#
# For the model, the regions and the long-burst regions it prints (median, and the middle half):
#   peak       frequency of the highest peak in 13-30 Hz
#   width      full width at half the peak's height, for peaks that stand out that far
#   bandwidth  over how many Hz the 13-30 Hz power is spread (17 = flat); needs no peak
# and saves meg_data/power_spectra/<phenotype>.png and .csv. Every spectrum is divided by its
# power in 1-48 Hz, so the shapes are compared, not the sizes.

include(joinpath(@__DIR__, "..", "src", "setup", "init.jl"))
using CairoMakie

const N_TRIALS = 8
const TRIAL_MS = 240_000
const LONG_BURSTS_MS = 230

"""Each spectrum (row) divided by its power in 1-48 Hz."""
function relative_power(frequencies, powers)
    inside = 1 .<= frequencies .<= 48
    return powers ./ (sum(powers[:, inside]; dims = 2) .* (frequencies[2] - frequencies[1]))
end

"""files × regions burst durations if they were made from exactly `files`, otherwise `nothing`."""
function burst_durations(files, n_regions)
    folder = meg_reference_dir(project_root, "threshold")
    paths = joinpath.(folder, ("real_data_burst_duration.txt", "real_data_files.txt"))
    all(isfile, paths) || return nothing
    stem(path) = first(splitext(basename(strip(path))))
    durations = readdlm(paths[1])
    same = stem.(filter(!isempty, strip.(readlines(paths[2])))) == stem.(files) && size(durations) == (length(files), n_regions)
    return same ? durations : nothing
end

"""Median and middle half of the finite `values`, and how many there are."""
function spread_text(values)
    finite = filter(isfinite, values)
    isempty(finite) && return "none"
    low, middle, high = round.(quantile(finite, (0.25, 0.5, 0.75)); digits = 1)
    return "$middle ($low-$high), $(length(finite)) of $(length(values))"
end

args = script_args()
isempty(args) && error("which phenotype? e.g. ./run scripts/power_spectra.jl CMAES_three_slow/generations/Gen40/Phenotype10/phenotype10.json")
params, phenotype_file = load_phenotype_parameters(path_in_project(project_root, args[1]))
raw_dir = abspath(get(args, 2, joinpath(project_root, "meg_data", "raw_data")))
files = meg_files(raw_dir)
isempty(files) && error("no .mat or .jld2 files in $raw_dir")

# --- the MEG ---
varname = isempty(cfg["meg"]["variable"]) ? nothing : cfg["meg"]["variable"]
recordings = map(files) do file
    println("Reading $(basename(file))"); flush(stdout)
    power_spectra(load_meg_matrix(file; varname), cfg["meg"]["sampling_rate"])
end
frequencies = first(first(recordings))
all(recording -> recording[1] ≈ frequencies, recordings) || error("the recordings are too short for 4 s windows")
meg = relative_power(frequencies, reduce(vcat, last.(recordings)))       # (regions of recording 1, then 2, ...) × frequencies
n_regions = size(last(first(recordings)), 1)
durations = burst_durations(files, n_regions)
is_long = durations === nothing ? falses(size(meg, 1)) : vec(permutedims(durations)) .> LONG_BURSTS_MS
durations === nothing && println("No threshold burst durations of these recordings in meg_data/threshold: long-burst regions not shown")

# --- the model ---
println("Simulating $N_TRIALS × $(TRIAL_MS ÷ 1000) s of $phenotype_file"); flush(stdout)
buffer = cfg["solver"]["buffer_period"]
signals = monte_carlo_loop((; params), cfg["solver"]["dt"], buffer:(1000 / sampling_rate):(buffer + TRIAL_MS),
                           (0.0, buffer + TRIAL_MS), N_TRIALS; seed = 1)
all(isfinite, signals) || error("the simulation blew up")
filter_output!(signals, sampling_rate)
model_frequencies, model_trials = power_spectra(signals, sampling_rate)
model = relative_power(model_frequencies, mean(model_trials; dims = 1))

# --- widths ---
groups = Pair{String,Any}["model" => (model_frequencies, model), "MEG, all regions" => (frequencies, meg)]
any(is_long) && push!(groups, "MEG, bursts > $LONG_BURSTS_MS ms" => (frequencies, meg[is_long, :]))
println("\n", rpad("", 22), rpad("peak (Hz)", 30), rpad("width at half height (Hz)", 30), "bandwidth in 13-30 Hz (Hz)")
for (name, (f, spectra)) in groups
    peaks = [spectral_peak(f, row) for row in eachrow(spectra)]
    spreads = [effective_bandwidth(f, row) for row in eachrow(spectra)]
    println(rpad(name, 22), rpad(spread_text([peak.frequency for peak in peaks]), 30),
            rpad(spread_text([peak.width for peak in peaks]), 30), spread_text(spreads))
end

# --- figure and table ---
out_dir = mkpath(joinpath(project_root, "meg_data", "power_spectra"))
stem = joinpath(out_dir, first(splitext(basename(phenotype_file))))
quantiles(spectra, q) = [quantile(column, q) for column in eachcol(spectra)]
curves = [("model", :black, model_frequencies, vec(model)), ("MEG, median region", "#257de0", frequencies, quantiles(meg, 0.5))]
any(is_long) && push!(curves, ("MEG, median region with bursts > $LONG_BURSTS_MS ms", "#f47230", frequencies, quantiles(meg[is_long, :], 0.5)))

figure = Figure(size = (1200, 560), fontsize = 15)
panels = [("1-48 Hz, log-log", (1, 48), log10, [1, 2, 5, 10, 20, 40]), ("around beta, linear", (8, 36), identity, 10:5:35)]
for (column, (title, limits, scale, ticks)) in enumerate(panels)
    axis = Axis(figure[2, column]; title, titlealign = :left, xlabel = "frequency (Hz)", xscale = scale, yscale = scale,
                xticks = collect(ticks), ylabel = "share of the 1-48 Hz power per Hz", topspinevisible = false, rightspinevisible = false)
    vspan!(axis, 13, 30; color = (:gray, 0.12))
    shown = limits[1] .<= frequencies .<= limits[2]
    band!(axis, frequencies[shown], quantiles(meg, 0.1)[shown], quantiles(meg, 0.9)[shown]; color = ("#257de0", 0.18),
          label = "MEG, 80% of the regions")
    for (label, color, f, values) in curves
        inside = limits[1] .<= f .<= limits[2]
        lines!(axis, f[inside], values[inside]; color, label, linewidth = 2)
    end
    xlims!(axis, limits...)
    column == 1 && Legend(figure[1, 1:2], axis; orientation = :horizontal, framevisible = false)
end
save("$stem.png", figure; px_per_unit = 2)

on_model_grid(f, values) = [abs(f[k] - x) < 1e-6 ? values[k] : NaN for x in model_frequencies for k in (argmin(abs.(f .- x)),)]
shown = model_frequencies .<= 48
open("$stem.csv", "w") do io
    println(io, join(["frequency_hz"; [replace(first(curve), ", " => " ", "," => " ") for curve in curves]], ","))
    writedlm(io, hcat(model_frequencies, (on_model_grid(f, values) for (_, _, f, values) in curves)...)[shown, :], ',')
end
println("\nSaved $stem.png and .csv")
