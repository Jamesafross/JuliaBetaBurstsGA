# How does the height of the burst threshold change what is found in the MEG?
#
#   ./run scripts/threshold_levels.jl [DATA_DIR] [--section.key=value ...]
#
# Finds the bursts of every recording in DATA_DIR (default meg_data/raw_data)
# with the threshold method at several percentiles, and does the same on noise
# with the same spectrum as each region (its phases shuffled). The other
# [threshold] settings come from config/ga/bursts.toml, e.g. add
# --threshold.min_duration_ms=50. For each percentile and statistic:
#   - MEG, noise:   medians over the regions of all recordings.
#   - separation:   the median of (MEG - noise) over regions, in units of how much the
#                   statistic differs between two noises with the same spectrum. Below
#                   about 1, one region can't be told from noise. Its size is what counts:
#                   the rate can be lower than in noise.
#   - halves r:     rank correlation over regions between the halves of a recording.
#   - recordings r: the same between recordings.
#   - bursts:       median number of bursts in a region's recording.

const LOG_NAME = "threshold_levels_log.txt"
const PERCENTILES = [75, 80, 85, 90, 95]
include(joinpath(@__DIR__, "..", "src", "setup", "init.jl"))

data_dir = abspath(get(script_args(), 1, joinpath(project_root, "meg_data", "raw_data")))
files = meg_files(data_dir)
isempty(files) && error("no .jld2 or .mat files in $data_dir")
variable = isempty(cfg["meg"]["variable"]) ? nothing : cfg["meg"]["variable"]
fs = cfg["meg"]["sampling_rate"]
signals = [load_meg_matrix(file; varname = variable) for file in files]
middle(signal) = size(signal, 2) ÷ 2
first_halves = [signal[:, 1:middle(signal)] for signal in signals]
second_halves = [signal[:, (middle(signal) + 1):end] for signal in signals]
rng = Xoshiro(1)
noise = [phase_shuffled(signal, rng) for signal in signals]
other_noise = [phase_shuffled(signal, rng) for signal in signals]
same_regions = length(signals) > 1 && allequal(size.(signals, 1))
seconds = reduce(vcat, [fill(size(signal, 2) / fs, size(signal, 1)) for signal in signals])   # of each region

println("$(length(seconds)) regions from $(length(files)) recordings in $data_dir")
println("bursts of at least $(cfg["threshold"]["min_duration_ms"]) ms, envelope = $(cfg["threshold"]["envelope"])\n")
println(rpad("percentile", 12), rpad("statistic", 12), rpad("MEG", 9), rpad("noise", 9), rpad("separation", 12),
        rpad("halves r", 10), rpad("recordings r", 14), "bursts")
for percentile in PERCENTILES
    options = merge(burst_options, (; method = :threshold,
                                    threshold = merge(burst_options.threshold, (; percentile = Float64(percentile)))))
    find(signals) = [burst_stats(signal, fs, options) for signal in signals]
    in_meg, in_noise, in_other_noise = find(signals), find(noise), find(other_noise)
    in_first, in_second = find(first_halves), find(second_halves)
    for (statistic, title) in (:duration => "duration", :num_bursts => "rate", :power => "amplitude")
        of(stats) = getproperty.(stats, statistic)
        meg_values, noise_values, other_values = (reduce(vcat, of(stats)) for stats in (in_meg, in_noise, in_other_noise))
        usable = isfinite.(meg_values) .& isfinite.(noise_values) .& isfinite.(other_values)
        chance_spread = std(noise_values[usable] .- other_values[usable]) / sqrt(2)
        separation = median(meg_values[usable] .- noise_values[usable]) / chance_spread
        halves = finite_mean(region_correlation.(of(in_first), of(in_second)))
        between = same_regions ? finite_mean([region_correlation(of(in_meg)[i], of(in_meg)[j])
                                              for i in eachindex(in_meg) for j in (i + 1):length(in_meg)]) : NaN
        n_bursts = median(reduce(vcat, getproperty.(in_meg, :num_bursts)) .* seconds)
        println(rpad(percentile, 12), rpad(title, 12), rpad(fmt(median(meg_values[usable])), 9),
                rpad(fmt(median(noise_values[usable])), 9), rpad(fmt(separation), 12), rpad(fmt(halves), 10),
                rpad(fmt(between), 14), title == "duration" ? round(Int, n_bursts) : "")
    end
    flush(stdout)
end
