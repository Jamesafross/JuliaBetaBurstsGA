# Which order are the 78 AAL regions of the MEG recordings in?
#
#   julia scripts/check_meg_region_order.jl [DATA_DIR]
#
# Reads every .mat/.jld2 file in DATA_DIR (default meg_data/raw_data; regions ×
# time, variable name from [meg] in config/ga). For each plausible region order
# it prints:
#
#   closeness   minus the rank correlation of signal similarity (|r| between
#               regions) with the distance between them in the brain. Clearly
#               highest for the right order, about 0 for wrong ones.
#   row error   how far each row's best-fitting position is from the position
#               its name gives (median over regions, mm). Small for the right order.
#   homotopic   mean beta AEC between the left and right copy of a region,
#               against all other left-right pairs, if
#               scripts/meg_functional_connectivity.jl has been run.
#
# These cannot tell left from right: a recording with the hemispheres swapped
# scores the same, because the brain is nearly mirror-symmetric.

const SINGLE_THREAD_OK = true
include(joinpath(@__DIR__, "..", "src", "setup", "activate_project.jl"))
using LinearAlgebra, Random, Parameters, Dates, MAT, DelimitedFiles, JSON3,
      ProgressMeter, Statistics, DSP, StatsBase, JLD2, TOML, Printf
const project_root = normpath(joinpath(@__DIR__, ".."))
include(joinpath(project_root, "src", "load_code.jl"))
logger_init(project_root; filename = "network_log.txt")

const N_SHUFFLES = 1000

data_dir = abspath(get(script_args(), 1, joinpath(project_root, "meg_data", "raw_data")))
meg_variable = load_config()["meg"]["variable"]
files = isdir(data_dir) ? meg_files(data_dir) : String[]
isempty(files) && error("no .jld2 or .mat files in $data_dir")

similarities = map(files) do file
    data = load_meg_matrix(file; varname = isempty(meg_variable) ? nothing : meg_variable)
    size(data, 1) == 78 || error("$(basename(file)) has $(size(data, 1)) regions, not 78")
    signal_similarity(data)
end
similarity = mean(similarities)
orders = candidate_region_orders()

println("Region order check on $(length(files)) recordings in $data_dir")
@printf("mean |r| between regions: %.3f\n\n", mean(upper_triangle(similarity)))

fc_path = path_in_project(project_root, load_network_config(; args = filter(startswith("--"), ARGS))["analysis"]["meg_fc"])
beta_aec = isfile(fc_path) ? JLD2.load(fc_path, "fc")["aec"] : nothing

@printf("%-34s %9s   %-20s %9s   %s\n", "order", "closeness", "(each recording)", "row error", "homotopic / other AEC")
for (name, labels) in orders
    each = join([@sprintf("%.2f", closeness_score(s, labels)) for s in similarities], " ")
    contrast = beta_aec === nothing ? "-" :
               @sprintf("%.3f / %.3f", homotopic_contrast(beta_aec, labels)...)
    @printf("%-34s %9.3f   %-20s %6.0f mm   %s\n", name, closeness_score(similarity, labels), each,
            median(row_position_errors_mm(similarity, labels)), contrast)
end
beta_aec === nothing &&
    println("(no beta AEC: run scripts/meg_functional_connectivity.jl first to fill the last column)")

shuffled_scores = [closeness_score(similarity, shuffle(Xoshiro(k), last(orders[1]))) for k in 1:N_SHUFFLES]
@printf("\nrandom orders: closeness at most %.3f in %d shuffles\n", maximum(shuffled_scores), N_SHUFFLES)

best_name, best_labels = argmax(order -> closeness_score(similarity, last(order)), orders)
if closeness_score(similarity, best_labels) <= maximum(shuffled_scores)
    println("No order fits better than chance: the recordings are in some other order, or hold too little leakage to tell.")
else
    println("Best fit: $best_name")
end
configured = load_network_config(; args = filter(startswith("--"), ARGS))["connectome"]["region_order"]
println("config/network's connectome.region_order is \"$configured\".")
