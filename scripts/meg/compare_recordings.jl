# Do new recordings look like the ones the fits use? Spectra and beta bursts of two folders side by side.
#
#   bfit compare_recordings [NEW_DIR] [OLD_DIR]
#
# NEW_DIR (default meg_data/hcp) and OLD_DIR (default meg_data/raw_data) hold .mat/.jld2 recordings in
# the same format. For every recording it prints the median over the regions of the burst statistics (with
# the [bursts] settings, as in the fits), then of each folder the middle half, and two checks that the
# regions are where they should be, as z-scores against shuffled regions (above ~3: clearly not chance):
#
#   alpha back    the share of 8-13 Hz power is highest at the back of the head
#   beta motor    the share of 13-30 Hz power is highest near the sensorimotor cortex
#
# "map r" is the rank correlation of a recording's map of burst durations with the mean map of the old
# recordings (the other ones, for an old recording). It also saves meg_data/compare_recordings.png (spectra) and .csv.
# A few seconds per recording. Nothing else in meg_data is changed.

include(joinpath(@__DIR__, "..", "..", "src", "setup", "init.jl"))
using CairoMakie

const COLUMNS = (:duration => "duration ms", :num_bursts => "rate /s", :power => "amplitude", :duration_excess => "excess ms",
                 :beta_spread => "spread Hz", :similarity_1000 => "simil. 1 s")

middle(values) = (values = filter(isfinite, vec(values)); isempty(values) ? NaN : median(values))

args = script_args()
folders = ["new" => abspath(get(args, 1, joinpath(project_root, "meg_data", "hcp"))),
           "old" => abspath(get(args, 2, joinpath(project_root, "meg_data", "raw_data")))]
varname = isempty(cfg["meg"]["variable"]) ? nothing : cfg["meg"]["variable"]
meg_fs = cfg["meg"]["sampling_rate"]
options = merge(burst_options, (; shape_stats = true, n_surrogates = cfg["bursts"]["n_surrogates"]))
labels = aal78_labels("nottingham")

recordings = NamedTuple[]
for (group, folder) in folders
    files = isdir(folder) ? meg_files(folder) : String[]
    isempty(files) && error("no .mat or .jld2 files in $folder")
    for file in files
        println("Reading $(basename(file))"); flush(stdout)
        data = load_meg_matrix(file; varname)
        size(data, 1) == length(labels) || error("$(basename(file)) has $(size(data, 1)) regions, not $(length(labels))")
        frequencies, powers = power_spectra(data, meg_fs)
        inside = 1 .<= frequencies .<= 48
        alpha, beta = band_share(data, meg_fs, (8, 13)), band_share(data, meg_fs, (13, 30))
        push!(recordings, (; group, name = first(splitext(basename(file))), seconds = size(data, 2) / meg_fs,
                           stats = burst_stats(data, meg_fs, options), frequencies,
                           spectra = powers ./ (sum(powers[:, inside]; dims = 2) .* (frequencies[2] - frequencies[1])),
                           alpha = z_against_shuffles(order -> posterior_score(alpha, order), labels),
                           beta = z_against_shuffles(order -> sensorimotor_score(beta, order), labels)))
    end
end

function map_agreement(recording)
    others = [r.stats.duration for r in recordings if r.group == "old" && r !== recording]
    isempty(others) && return NaN
    reference, own = mean(others), recording.stats.duration
    both = isfinite.(reference) .& isfinite.(own)
    return corspearman(own[both], reference[both])
end

table = [(; r.group, r.name, r.seconds, values = [middle(getproperty(r.stats, key)) for (key, _) in COLUMNS],
          r.alpha, r.beta, map_r = map_agreement(r)) for r in recordings]
titles = ["seconds"; collect(last.(COLUMNS)); "alpha back"; "beta motor"; "map r"]
cells(row) = [row.seconds; row.values; row.alpha; row.beta; row.map_r]
text(value) = isnan(value) ? "-" : string(round(value; sigdigits = 3))
println("\n", rpad("", 26), join(lpad.(titles, 12)))
foreach(row -> println(rpad(first("$(row.group) $(row.name)", 25), 26), join(lpad.(text.(cells(row)), 12))), table)

println("\nMiddle half over all regions and recordings:")
for (group, _) in folders
    ranges = map(COLUMNS) do (key, _)
        values = filter(isfinite, reduce(vcat, [getproperty(r.stats, key) for r in recordings if r.group == group]))
        isempty(values) ? "-" : join(text.(quantile(values, (0.25, 0.75))), " to ")
    end
    println(rpad(group, 6), join(("$title $range" for ((_, title), range) in zip(COLUMNS, ranges)), "   "))
end

out = joinpath(project_root, "meg_data", "compare_recordings")
open("$out.csv", "w") do io
    println(io, join(["folder"; "recording"; titles], ","))
    foreach(row -> println(io, join([row.group; row.name; cells(row)], ",")), table)
end

figure = Figure(size = (1000, 560), fontsize = 15)
axis = Axis(figure[2, 1]; xscale = log10, yscale = log10, xticks = [1, 2, 5, 10, 20, 40], xlabel = "frequency (Hz)",
            ylabel = "share of the 1-48 Hz power per Hz", topspinevisible = false, rightspinevisible = false)
vspan!(axis, 13, 30; color = (:gray, 0.12))
for ((group, _), color, title) in zip(folders, ("#f47230", "#257de0"), ("new recordings", "old recordings"))
    for (k, r) in enumerate(filter(r -> r.group == group, recordings))
        shown = 1 .<= r.frequencies .<= 47
        lines!(axis, r.frequencies[shown], [median(column) for column in eachcol(r.spectra[:, shown])];
               color, linewidth = 1.8, label = k == 1 ? "$title, median region" : nothing)
    end
end
Legend(figure[1, 1], axis; orientation = :horizontal, framevisible = false)
save("$out.png", figure; px_per_unit = 2)
println("\nSaved $out.png and .csv")
