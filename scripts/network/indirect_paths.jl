# Do paths through other regions predict the MEG's beta AEC better than the
# direct structural connections do? Uses only the connectome, no simulation.
#
#   bfit indirect_paths [meg_aec.csv] [--section.key=value ...]
#
# Reads the connectome ([connectome] dir, in its region_order) and the MEG
# connectivity saved by scripts/meg/meg_functional_connectivity.jl ([analysis]
# meg_fc), or a regions × regions CSV file in the same order. For each measure of
# src/network/indirect_paths.jl, from log(1 + streamlines) and from the
# streamline counts, it prints:
#
#   all             correlation with the MEG's beta AEC
#   pattern         the same without the regions' overall strengths
#   gain            pattern minus that of log SC, with a 95% interval
#   beyond SC       partial correlation of the patterns, given log SC's
#   and distance    the same, given log SC's and distance's
#
# Regions close together have more FC and more streamlines, and source leakage adds
# to that, so a measure only says something new if the last column is clearly
# above 0. Nothing is written.

include(joinpath(@__DIR__, "..", "..", "src", "setup", "activate_project.jl"))
using LinearAlgebra, Random, Parameters, Dates, MAT, DelimitedFiles, JSON3,
      ProgressMeter, Statistics, DSP, StatsBase, JLD2, TOML
include(joinpath(@__DIR__, "..", "..", "src", "load_code.jl"))

const DISTANCE_SCALE_MM = 40        # FC and streamlines fall off as exp(-distance / scale)

config = load_network_config(; args = filter(startswith("--"), ARGS))
in_project(path) = path_in_project(normpath(joinpath(@__DIR__, "..", "..")), path)
csv_files = filter(!startswith("--"), ARGS)

connectome = load_connectome(in_project(config["connectome"]["dir"]); region_order = config["connectome"]["region_order"])
meg_path = isempty(csv_files) ? in_project(config["analysis"]["meg_fc"]) : only(csv_files)
isfile(meg_path) || error("$meg_path not found: run scripts/meg/meg_functional_connectivity.jl first")
meg_aec = isempty(csv_files) ? load_meg_connectivity(meg_path, config["analysis"])[:aec] :
          readdlm(meg_path, ',', Float64)
size(meg_aec) == size(connectome.weights) ||
    error("the MEG has $(size(meg_aec, 1)) regions, the connectome $(number_of_regions(connectome))")

raw_sc = zero_diagonal(connectome.weights)
log_sc = log1p.(raw_sc)
near = zero_diagonal(exp.(-region_distances_mm(connectome.labels) ./ DISTANCE_SCALE_MM))

indirect = ["two-step paths only" => two_step_paths, "communicability" => communicability,
            "shortest-path probability" => shortest_path_probability, "shortest-path efficiency" => path_efficiency]
measures = ["log SC (direct)" => log_sc, "streamline counts (direct)" => raw_sc, "distance" => near]
for (weights_name, weights) in ("log SC" => log_sc, "counts" => raw_sc), (name, measure) in indirect
    push!(measures, "$name, $weights_name" => measure(weights))
end

meg_pattern, sc_pattern, near_pattern = without_region_strengths.((meg_aec, log_sc, near))
two_digits(value) = lpad(isfinite(value) ? string(round(value; digits = 2)) : "-", 6)

println("Beta AEC: $meg_path")
println(rpad("measure", 36), "   all  pattern   gain (95% interval)    beyond SC  and distance")
for (name, matrix) in measures
    pattern = without_region_strengths(matrix)
    pattern_r = connectivity_similarity(pattern, meg_pattern)
    gain = pattern_r - connectivity_similarity(sc_pattern, meg_pattern)
    low, high = similarity_gain_interval(pattern, sc_pattern, meg_pattern)
    x, y, sc, distance = upper_triangle.((pattern, meg_pattern, sc_pattern, near_pattern))
    beyond_sc = matrix === log_sc ? NaN : partial_correlation(x, y, [sc])
    beyond_both = matrix === log_sc || matrix === near ? NaN : partial_correlation(x, y, [sc, distance])
    println(rpad(name, 36), two_digits(connectivity_similarity(matrix, meg_aec)), "  ", two_digits(pattern_r), "  ",
            two_digits(gain), " (", two_digits(low), " to", two_digits(high), ")    ", two_digits(beyond_sc),
            "      ", two_digits(beyond_both))
end
