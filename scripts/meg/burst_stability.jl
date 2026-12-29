# Do a recording's long beta bursts come and go, or are they there throughout?
#
#   bfit burst_stability [PARTS] [DATA_DIR]
#
# Cuts every .mat/.jld2 recording in DATA_DIR (default meg_data/raw_data) into PARTS
# equal parts (default 3) and measures each part as if it were a recording of its own, with the
# threshold method and its default settings. For the whole recording and each part:
#
#   long       regions with bursts longer than 230 ms on average
#   duration   mean burst duration, median over the regions (ms)
#   excess     the same above noise with the part's own spectrum (ms)
#   same map   rank correlation of the part's durations over the regions with the mean of the other parts'
#   beta time  % of the part with the beta envelope above the WHOLE recording's 75th percentile, in the
#              regions that are long over the whole recording: 25 in every part if beta is steady
#   0.3 s, 1 s similarity (autocorrelation) of those regions' beta envelope at that gap. If the 1 s value
#              stays inside each part, beta waxes and wanes within the part; if it vanishes, the whole
#              recording's value came from slow drift between parts
#   alpha/theta 8-13 Hz over 4-8 Hz power in the occipital regions: falls with drowsiness (eyes closed)
#
# The recordings are compared with each other: a change in one is only worth reading into if it is
# larger than the changes in the others.

include(joinpath(@__DIR__, "..", "..", "src", "setup", "init.jl"))

const FS = cfg["meg"]["sampling_rate"]
const LONG_MS = cfg["fitness"]["long_burst_ms"]
const OPTIONS = (method = :threshold, hmm = (;), threshold = (;), n_surrogates = 5)     # the defaults are config/ga's
const STEP = round(Int, FS / 10)                    # samples between envelope readings
const BETA = digitalfilter(Bandpass(13, 30), Butterworth(3); fs = FS)

args = script_args()
n_parts = parse(Int, get(args, 1, "3"))
files = meg_files(abspath(get(args, 2, joinpath(project_root, "meg_data", "raw_data"))))
isempty(files) && error("no recordings found")

region_names = repeat(AAL78_REGIONS_NOTTINGHAM_ORDER, 2)
occipital = findall(name -> occursin(r"Calcarine|Cuneus$|Lingual|Occipital", name) && name != "Precuneus", region_names)

"""Autocorrelation of a beta envelope (10 per second) at 0.3 and 1 s."""
similarity(envelope) = autocor(envelope, [3, 10])

"""Occipital alpha over theta power, median over the regions."""
function alpha_over_theta(data)
    f, powers = power_spectra(data[occipital, :], FS)
    share(low, high) = vec(sum(powers[:, low .<= f .< high]; dims = 2))
    return median(share(8, 13) ./ share(4, 8))
end

row(cells...) = println(join(lpad.(cells, (9, 6, 10, 8, 10, 11, 8, 8, 13))))
show_value(x; digits = 0) = digits == 0 ? string(round(Int, x)) : string(round(x; digits))

for file in files
    data = load_meg_matrix(file)
    n_samples = size(data, 2)
    whole = burst_stats(data, FS, OPTIONS)
    is_long = whole.duration .> LONG_MS
    envelopes = reduce(hcat, [abs.(hilbert(filtfilt(BETA, region)))[1:STEP:end] for region in eachrow(data)])      # time × regions
    above = envelopes .> reduce(hcat, [quantile(column, 0.75) for column in eachcol(envelopes)])
    length_of_part = n_samples ÷ n_parts
    parts = [((k - 1) * length_of_part + 1):(k * length_of_part) for k in 1:n_parts]
    part_stats = [burst_stats(data[:, part], FS, OPTIONS) for part in parts]
    durations = reduce(hcat, [stats.duration for stats in part_stats])

    println("\n", basename(file), ": ", round(Int, n_samples / FS), " s, ", n_parts, " parts of ", round(Int, length_of_part / FS), " s")
    row("", "long", "duration", "excess", "same map", "beta time", "0.3 s", "1 s", "alpha/theta")
    function print_part(name, samples, stats, same_map)
        slow = cld(first(samples), STEP):fld(last(samples), STEP)
        gaps = any(is_long) ? reduce(hcat, [similarity(envelopes[slow, region]) for region in findall(is_long)]) : fill(NaN, 2, 1)
        row(name, count(stats.duration .> LONG_MS), show_value(median(filter(isfinite, stats.duration))),
            show_value(median(filter(isfinite, stats.duration_excess)); digits = 1), same_map,
            any(is_long) ? show_value(100 * mean(above[slow, is_long]); digits = 1) : "-",
            show_value(median(gaps[1, :]); digits = 3), show_value(median(gaps[2, :]); digits = 3),
            show_value(alpha_over_theta(data[:, samples]); digits = 2))
    end
    print_part("whole", 1:n_samples, whole, "-")
    for k in 1:n_parts
        others = n_parts > 1 ? vec(mean(durations[:, setdiff(1:n_parts, k)]; dims = 2)) : whole.duration
        print_part("part $k", parts[k], part_stats[k], show_value(corspearman(durations[:, k], others); digits = 2))
    end
    flush(stdout)
end
