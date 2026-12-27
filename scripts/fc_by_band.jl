# Is the MEG's beta FC specific to beta, or is it the same in every band?
#
#   ./run scripts/fc_by_band.jl [DATA_DIR] [--section.key=value ...]
#
# Reads every .mat/.jld2 recording in DATA_DIR (default meg_data/raw_data) and
# computes the amplitude envelope correlation (AEC) in theta, alpha, low beta,
# high beta, beta and broadband (4-48 Hz), with the steps and [analysis] settings
# used for beta everywhere else. No simulation. It prints:
#
#   each band       mean AEC, how well the recordings agree, and r with log SC
#                   and with closeness (exp(-distance / 40 mm))
#   between bands   r of the bands' matrices: averaged over recordings, within a
#                   recording, and between different recordings corrected for noise
#
# everything for the whole matrices ("all") and without the regions' overall
# strengths ("pattern"). In the corrected tables 1 means the same FC apart
# from noise; clearly below 1 means the band has FC of its own.
#
# Low beta and high beta are parts of beta, and broadband contains every band, so
# those pairs are alike by construction. Compare beta with alpha and theta first.
#
# Saves meg_data/fc_by_band/: summary.txt, fc_by_band.jld2 and fc_by_band.png.

include(joinpath(@__DIR__, "..", "src", "setup", "activate_project.jl"))
using LinearAlgebra, Random, Parameters, Dates, MAT, DelimitedFiles, JSON3,
      ProgressMeter, Statistics, DSP, StatsBase, JLD2, TOML
include(joinpath(@__DIR__, "..", "src", "load_code.jl"))

const DISTANCE_SCALE_MM = 40        # FC falls off roughly as exp(-distance / scale)

const project_root = normpath(joinpath(@__DIR__, ".."))
in_project(path) = path_in_project(project_root, path)
logger_init(project_root; filename = "network_log.txt")
paths = filter(!startswith("--"), ARGS)
data_dir = isempty(paths) ? in_project("meg_data/raw_data") : abspath(only(paths))
out_dir = in_project("meg_data/fc_by_band")

config = load_network_config(; args = filter(startswith("--"), ARGS))
analysis = config["analysis"]
meg = load_config()["meg"]
variable = isempty(meg["variable"]) ? nothing : meg["variable"]
connectome = load_connectome(in_project(config["connectome"]["dir"]); region_order = config["connectome"]["region_order"])
files = isdir(data_dir) ? meg_files(data_dir) : String[]
isempty(files) && error("no .mat or .jld2 files in $data_dir")

recordings = map(files) do file
    data = load_meg_matrix(file; varname = variable)
    size(data, 1) == number_of_regions(connectome) ||
        error("$(basename(file)) has $(size(data, 1)) regions, the connectome $(number_of_regions(connectome))")
    println("$(basename(file)): $(size(data, 1)) regions × $(round(size(data, 2) / meg["sampling_rate"]; digits = 1)) s")
    band_aecs(data, meg["sampling_rate"]; orthogonalisation = analysis["orthogonalisation"],
              window_s = analysis["envelope_window_s"])
end

band_names = first.(FC_BANDS)
all_fcs = [[recording[band] for recording in recordings] for band in eachindex(FC_BANDS)]    # [band][recording]
mean_fcs = mean.(all_fcs)
views = ["all" => identity, "pattern" => without_region_strengths]
log_sc = log1p.(zero_diagonal(connectome.weights))
near = zero_diagonal(exp.(-region_distances_mm(connectome.labels) ./ DISTANCE_SCALE_MM))

two_digits(value) = lpad(isfinite(value) ? string(round(value; digits = 2)) : "-", 11)

"""Print a bands × bands table of `value(a, b)`."""
function print_table(io, title, value)
    println(io, "\n", title)
    println(io, " "^10, join(lpad.(band_names, 11)))
    for a in eachindex(band_names)
        println(io, rpad(band_names[a], 10), join(two_digits(value(a, b)) for b in eachindex(band_names)))
    end
end

function print_summary(io)
    println(io, "AEC by band, $(length(files)) recordings, $(analysis["orthogonalisation"]) orthogonalisation, ",
            "$(analysis["envelope_window_s"]) s windows")
    println(io, "\nEach band (recordings: mean r between two recordings; SC and closeness: r of the recordings' average)")
    println(io, " "^10, lpad("mean AEC", 11), join(lpad("$what", 24) for what in ("recordings", "log SC", "closeness")))
    println(io, " "^21, repeat(lpad("all", 13) * lpad("pattern", 11), 3))
    for band in eachindex(band_names)
        agreement = [similarity_between_trials(view.(all_fcs[band])) for (_, view) in views]
        with_sc, with_near = ([connectivity_similarity(view(mean_fcs[band]), view(other)) for (_, view) in views]
                              for other in (log_sc, near))
        println(io, rpad(band_names[band], 10), two_digits(mean(upper_triangle(mean_fcs[band]))),
                join("  " * join(two_digits.(values)) for values in (agreement, with_sc, with_near)))
    end
    for (view_name, view) in views
        fcs = [view.(band) for band in all_fcs]
        averages = view.(mean_fcs)
        similarity = [similarity_between_bands(a, b) for a in fcs, b in fcs]
        print_table(io, "Between bands, $view_name: r of the recordings' averages",
                    (a, b) -> connectivity_similarity(averages[a], averages[b]))
        print_table(io, "Between bands, $view_name: r within a recording", (a, b) -> similarity[a, b].same_recording)
        length(files) > 1 &&
            print_table(io, "Between bands, $view_name: r between different recordings, corrected for noise (1 = same FC)",
                        (a, b) -> similarity[a, b].corrected)
    end
end

mkpath(out_dir)
print_summary(stdout)
open(print_summary, joinpath(out_dir, "summary.txt"), "w")
jldsave(joinpath(out_dir, "fc_by_band.jld2"); bands = Dict(FC_BANDS), files = basename.(files), analysis,
        region_order = config["connectome"]["region_order"],
        aec = Dict(zip(band_names, mean_fcs)), per_file_aec = Dict(zip(band_names, all_fcs)))
plot_connectivity(joinpath(out_dir, "fc_by_band.png"), ["$name AEC" => fc for (name, fc) in zip(band_names, mean_fcs)];
                  title = "MEG AEC by band, average of $(length(files)) recordings", colormap = :inferno)
println("\nSaved to $out_dir")
