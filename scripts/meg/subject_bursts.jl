# Do beta bursts, and how slowly beta waxes and wanes, differ between people?
#
#   bfit subject_bursts DATA_DIR [SAMPLING_RATE]
#
# e.g. bfit subject_bursts ~/data/Vidaurre_NatComms2018_resting_state
#
# DATA_DIR holds one .mat/.jld2 file per subject (time × regions or regions × time), at SAMPLING_RATE Hz
# (default 250, that of the 55 subjects of Vidaurre et al. 2018). Every region of every subject is
# measured with the settings of config/ga, as the recordings in meg_data/raw_data are. The subjects'
# signals are first filtered to [solver] output_band (1-48 Hz), as those recordings already are: burst
# amplitude is relative to the SD of the whole signal, so it depends on this. If there are recordings in
# meg_data/raw_data, they are measured too and shown next to the subjects.
#
# Each subject gets one value per statistic, the mean over the regions:
#   long       % of regions with bursts longer than [fitness] long_burst_ms (230) on average
#   duration, rate, amplitude    of the bursts (ms, per s, SDs of the signal)
#   ... above noise              the same minus noise with the region's own spectrum
#   spread     over how many Hz the 13-30 Hz power is spread (17 = flat)
#   sim 0.3 s  similarity (autocorrelation) of the beta envelope that far apart, also at 0.5, 1 and 2 s
#
# People always differ by chance alone, so each half of every recording is measured too. "lasting" is the
# SD between people that both halves share, and "halves r" how well the order of the people repeats.
# That says a difference lasts for the recording, not that it is a trait: drowsiness can last as long.
#
# Saves in meg_data/subjects/<name of DATA_DIR>/ (meg_data/threshold is not touched):
#   subjects.csv        one row per subject, for the whole recording and each half
#   real_data_*.txt     subjects × regions, as make_meg_reference writes them (rows in real_data_files.txt)
#   half1/, half2/      the same for each half of the recordings (bfit model_ladder needs them)
#   halves.png          first against second half, one dot per subject

include(joinpath(@__DIR__, "..", "..", "src", "setup", "init.jl"))
using CairoMakie

args = script_args()
isempty(args) && error("which folder? e.g. bfit subject_bursts ~/data/Vidaurre_NatComms2018_resting_state")
data_dir = rstrip(abspath(expanduser(args[1])), '/')
isdir(data_dir) || error("there is no folder $data_dir")
const SUBJECT_FS = parse(Float64, get(args, 2, "250"))
const LONG_MS = cfg["fitness"]["long_burst_ms"]
burst_options.method === :threshold || error("this script needs the threshold method ([bursts] method)")
const OPTIONS = merge(burst_options, (; shape_stats = true, n_surrogates = cfg["bursts"]["n_surrogates"]))

"""The mean of a statistic over the regions that have it."""
region_mean(name) = stats -> (values = filter(isfinite, getproperty(stats, name)); isempty(values) ? NaN : mean(values))

"""The statistics in the table: name in the CSV, title, digits, and its value for one recording's `burst_stats`."""
const STATISTICS = [
    ("long_percent", "long (% of regions)", 0, stats -> 100 * mean(filter(isfinite, stats.duration) .> LONG_MS)),
    ("duration_ms", "duration (ms)", 1, region_mean(:duration)),
    ("duration_excess_ms", "duration above noise (ms)", 1, region_mean(:duration_excess)),
    ("rate_per_s", "rate (/s)", 3, region_mean(:num_bursts)),
    ("rate_excess_per_s", "rate above noise (/s)", 3, region_mean(:num_bursts_excess)),
    ("amplitude", "amplitude", 3, region_mean(:power)),
    ("amplitude_excess", "amplitude above noise", 4, region_mean(:power_excess)),
    ("spread_hz", "spread (Hz)", 1, region_mean(:beta_spread)),
    ("similarity_300ms", "sim 0.3 s", 3, region_mean(:similarity_300)),
    ("similarity_500ms", "sim 0.5 s", 3, region_mean(:similarity_500)),
    ("similarity_1000ms", "sim 1 s", 3, region_mean(:similarity_1000)),
    ("similarity_2000ms", "sim 2 s", 3, region_mean(:similarity_2000)),
]
summary_of(stats) = [value(stats) for (_, _, _, value) in STATISTICS]

"""Statistics of one recording, whole and in halves: of the regions (whole, and a vector of both halves) and the rows of the table (statistics × whole, half 1, half 2)."""
function measure(data, fs)
    middle = size(data, 2) ÷ 2
    whole = burst_stats(data, fs, OPTIONS)
    halves = [burst_stats(data[:, samples], fs, OPTIONS) for samples in (1:middle, (middle + 1):(2 * middle))]
    return whole, halves, reduce(hcat, summary_of.([whole, halves...]))
end

"""What a file's TX says: the lengths of the stretches of recording that were joined, in samples (`nothing` without TX)."""
function stretch_lengths(file)
    endswith(lowercase(file), ".mat") || return nothing
    return MAT.matopen(file) do mat
        haskey(mat, "TX") ? round.(Int, vec(collect(read(mat, "TX")))) : nothing
    end
end

files = meg_files(data_dir)
isempty(files) && error("no .mat or .jld2 files in $data_dir")
files = files[in_number_order(basename.(files))]
stem(file) = first(splitext(basename(file)))
out_dir = mkpath(joinpath(project_root, "meg_data", "subjects", basename(data_dir)))
println("$(length(files)) subjects in $data_dir at $SUBJECT_FS Hz")

regions = []                     # burst_stats of each subject
halves = []                      # and of both halves of their recording
summaries = Matrix{Float64}[]    # statistics × (whole, half 1, half 2) of each subject
seconds = Float64[]
notes = String[]
for file in files
    data = load_meg_matrix(file; varname = "X")
    push!(seconds, size(data, 2) / SUBJECT_FS)
    stretches = stretch_lengths(file)
    if stretches !== nothing && stretches != [size(data, 2)]
        push!(notes, "$(basename(file)): TX has $(length(stretches)) value(s) adding up to $(sum(stretches)), the signals have $(size(data, 2)) samples")
    end
    stats, both_halves, summary = measure(filter_output!(data, SUBJECT_FS), SUBJECT_FS)
    any(stats.failed) && push!(notes, "$(basename(file)): $(count(stats.failed)) regions could not be measured ($(first(stats.failure_reason[stats.failed])))")
    push!(regions, stats)
    push!(halves, both_halves)
    push!(summaries, summary)
    println("  $(rpad(stem(file), 12)) $(size(data, 1)) regions, $(round(Int, last(seconds))) s, ",
            "duration $(fmt(summary[2, 1])) ms, sim 1 s $(round(summary[11, 1]; digits = 3))")
    flush(stdout)
end
same_regions = allequal(length(stats.duration) for stats in regions)

# the recordings the model is fitted to
own_dir = joinpath(project_root, "meg_data", "raw_data")
own_files = isdir(own_dir) && abspath(own_dir) != data_dir ? meg_files(own_dir) : String[]
own = map(own_files) do file
    println("  $(stem(file)) (meg_data/raw_data)"); flush(stdout)
    varname = isempty(cfg["meg"]["variable"]) ? nothing : cfg["meg"]["variable"]
    last(measure(load_meg_matrix(file; varname), cfg["meg"]["sampling_rate"]))
end
own_labels = [(number = match(r"\d{3,}", stem(file)); number === nothing ? first(stem(file), 10) : number.match) for file in own_files]

# --- files ---
open(joinpath(out_dir, "subjects.csv"), "w") do io
    println(io, join(["subject"; "part"; "seconds"; first.(STATISTICS)], ","))
    for (file, summary, length_s) in zip(files, summaries, seconds), (column, part) in enumerate(("whole", "half1", "half2"))
        println(io, join([stem(file); part; column == 1 ? length_s : length_s / 2; summary[:, column]], ","))
    end
end
if same_regions
    for (folder, measured) in (out_dir => regions, joinpath(out_dir, "half1") => first.(halves), joinpath(out_dir, "half2") => last.(halves))
        mkpath(folder)
        for name in saved_stat_names(first(measured))
            writedlm(joinpath(folder, "real_data_$(stat_suffix(name)).txt"), reduce(hcat, [getproperty(stats, name) for stats in measured])', ' ')
        end
        writedlm(joinpath(folder, "real_data_files.txt"), basename.(files))
        save_reference_settings(folder, cfg)
    end
end

# --- table ---
over_subjects(statistic, part) = [summary[statistic, part] for summary in summaries]
show_value(x, digits) = isfinite(x) ? (digits == 0 ? string(round(Int, x)) : string(round(x; digits))) : "-"
println("\nOver the $(length(files)) subjects, one value each (mean over the regions), recordings of ",
        "$(round(Int, minimum(seconds)))-$(round(Int, maximum(seconds))) s:")
println(rpad("", 27), join(lpad.(["10%", "median", "90%", "SD", "lasting", "halves r"], 9)), "   ", join(lpad.(own_labels, 10)))
for (k, (_, title, digits, _)) in enumerate(STATISTICS)
    values = filter(isfinite, over_subjects(k, 1))
    isempty(values) && continue
    difference = subject_differences(over_subjects(k, 2), over_subjects(k, 3))
    cells = [show_value.(quantile(values, (0.1, 0.5, 0.9)), digits)...; show_value(difference.spread, digits + 1);
             show_value(difference.lasting, digits + 1); show_value(difference.repeat_r, 2)]
    println(rpad(title, 27), join(lpad.(cells, 9)), "   ", join(lpad(show_value(summary[k, 1], digits), 10) for summary in own))
end
isempty(own) || println("(right: the recordings in meg_data/raw_data, measured in the same way but with other regions)")
if !isempty(notes)
    println("\nTo look at:")
    foreach(note -> println("  ", note), notes)
end

# --- figure: one half against the other ---
const PANELS = ("duration_ms", "duration_excess_ms", "amplitude_excess", "spread_hz",
                "similarity_300ms", "similarity_500ms", "similarity_1000ms", "similarity_2000ms")
figure = Figure(size = (1400, 760), fontsize = 14)
Label(figure[0, 1:4], "Each statistic in the first and second half of a recording: people differ if the dots follow the line";
      fontsize = 17, halign = :left)
for (place, name) in enumerate(PANELS)
    k = findfirst(statistic -> first(statistic) == name, STATISTICS)
    row, column = fldmod1(place, 4)
    r = subject_differences(over_subjects(k, 2), over_subjects(k, 3)).repeat_r
    axis = Axis(figure[row, column]; title = "$(STATISTICS[k][2]), r $(show_value(r, 2))", titlealign = :left, titlefont = :regular,
                xlabel = "first half", ylabel = "second half", topspinevisible = false, rightspinevisible = false,
                xgridcolor = (:black, 0.06), ygridcolor = (:black, 0.06),
                xautolimitmargin = (0.1, 0.1), yautolimitmargin = (0.1, 0.12))
    ablines!(axis, 0, 1; color = (:black, 0.3), linewidth = 1)
    scatter!(axis, over_subjects(k, 2), over_subjects(k, 3); color = "#2a78d6", markersize = 10, strokecolor = :white,
             strokewidth = 1, label = "subjects of $(basename(data_dir))")
    if !isempty(own)
        points = [Point2f(summary[k, 2], summary[k, 3]) for summary in own]
        scatter!(axis, points; color = "#eb6834", marker = :diamond, markersize = 14, strokecolor = :white, strokewidth = 1,
                 label = "meg_data/raw_data")
        text!(axis, points; text = String.(own_labels), offset = (0, 9), align = (:center, :bottom), fontsize = 12, color = "#52514e")
    end
    place == 1 && !isempty(own) && Legend(figure[3, 1:4], axis; orientation = :horizontal, framevisible = false)
end
save(joinpath(out_dir, "halves.png"), figure; px_per_unit = 2)
println("\nSaved subjects.csv, halves.png", same_regions ? " and real_data_*.txt" : "", " in $out_dir")
