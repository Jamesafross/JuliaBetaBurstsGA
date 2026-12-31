# Which order are the 78 AAL regions of the MEG recordings in?
#
#   bfit check_meg_region_order [DATA_DIR]
#
# Reads every .mat/.jld2 file in DATA_DIR (default meg_data/raw_data; regions ×
# time, sampling rate and variable name from [meg] in config/ga). For each
# plausible region order it scores six things that hold in any brain, as
# z-scores against random orders (above ~4 = clearly not chance):
#
#   signal      |r| between regions falls with the distance between them
#   envelope    so does the plain beta envelope correlation
#   AEC         so does the leakage-corrected beta AEC
#   homotopic   beta AEC is higher between the two copies of a region than
#               between other left-right pairs
#   alpha       the share of 8-13 Hz power is highest at the back of the head
#   beta        the share of 13-30 Hz power is highest near the sensorimotor cortex
#
# The right order should be highest on most of them. AEC and homotopic need the
# file scripts/meg/meg_functional_connectivity.jl makes. Left and right cannot be
# told apart: the brain is nearly mirror-symmetric.
#
# The matrices and spectra shares behind the scores are saved in
# meg_data/meg_region_order_check.json.

const SINGLE_THREAD_OK = true
include(joinpath(@__DIR__, "..", "..", "src", "setup", "activate_project.jl"))
using LinearAlgebra, Random, Parameters, Dates, MAT, DelimitedFiles, JSON3,
      ProgressMeter, Statistics, DSP, StatsBase, JLD2, TOML, Printf
const project_root = normpath(joinpath(@__DIR__, "..", ".."))
include(joinpath(project_root, "src", "load_code.jl"))
logger_init(joinpath(project_root, LOGS_FOLDER); filename = "network_log.txt")

data_dir = abspath(get(script_args(), 1, joinpath(project_root, "meg_data", "raw_data")))
meg_settings = load_config()["meg"]
meg_fs = meg_settings["sampling_rate"]
meg_variable = isempty(meg_settings["variable"]) ? nothing : meg_settings["variable"]
analysis = load_network_config(; args = filter(startswith("--"), ARGS))["analysis"]
files = isdir(data_dir) ? meg_files(data_dir) : String[]
isempty(files) && error("no .jld2 or .mat files in $data_dir")

recordings = map(files) do file
    data = load_meg_matrix(file; varname = meg_variable)
    size(data, 1) == 78 || error("$(basename(file)) has $(size(data, 1)) regions, not 78")
    (file = basename(file), signal = signal_similarity(data),
     envelope = envelope_correlation(data, meg_fs; band = Tuple(analysis["band"]), orthogonalisation = "none"),
     alpha = band_share(data, meg_fs, (8, 13)), beta = band_share(data, meg_fs, (13, 30)))
end
average(field) = mean(getfield.(recordings, field))
signal, envelope, alpha, beta = average(:signal), average(:envelope), average(:alpha), average(:beta)

fc_path = path_in_project(project_root, analysis["meg_fc"])
aec = isfile(fc_path) ? JLD2.load(fc_path, "fc")["aec"] : nothing

scores = ["signal" => labels -> closeness_score(signal, labels),
          "envelope" => labels -> closeness_score(envelope, labels),
          "alpha" => labels -> posterior_score(alpha, labels),
          "beta" => labels -> sensorimotor_score(beta, labels)]
if aec !== nothing
    homotopic_excess(labels) = (contrast = homotopic_contrast(aec, labels); contrast.homotopic - contrast.other)
    append!(scores, ["AEC" => labels -> closeness_score(aec, labels), "homotopic" => homotopic_excess])
end

println("Region order check on $(length(files)) recordings in $data_dir")
@printf("mean |r| between signals %.3f, mean envelope correlation %.3f\n", mean(upper_triangle(signal)),
        mean(upper_triangle(envelope)))
aec === nothing && println("(no $(analysis["meg_fc"]): run scripts/meg/meg_functional_connectivity.jl for the AEC scores)")

println("\nz-scores against random orders (higher = fits better):")
println(rpad("order", 34), join(lpad(name, 11) for (name, _) in scores))
for (order_name, labels) in candidate_region_orders()
    println(rpad(order_name, 34), join(@sprintf("%11.1f", z_against_shuffles(score, labels)) for (_, score) in scores))
end

if aec !== nothing
    println("\nRow offsets with the highest mean AEC (39 = a left block, then the same regions on the right):")
    println("  ", join([@sprintf("%d: %.3f", offset, value) for (offset, value) in strongest_row_offsets(aec)], "   "))
end
highest_rows(values) = join(sortperm(values; rev = true)[1:10], " ")
println("Rows with the highest alpha share: ", highest_rows(alpha))
println("Rows with the highest beta share:  ", highest_rows(beta))

rows(matrix) = [round.(row; digits = 4) for row in eachrow(matrix)]
output_path = joinpath(project_root, "meg_data", "meg_region_order_check.json")
mkpath(dirname(output_path))
JSON3.write(output_path, (aec = aec === nothing ? nothing : rows(aec),
                          recordings = [(; r.file, signal = rows(r.signal), envelope = rows(r.envelope),
                                         r.alpha, r.beta) for r in recordings]))
println("\nSaved $output_path")
