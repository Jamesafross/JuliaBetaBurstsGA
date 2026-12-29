# Download the structural connectome used by the network model and save its
# 78 cortical AAL regions to data/connectome/.
#
#   bfit download_connectome
#
# Source: the group-average AAL90 connectome from 32 Human Connectome Project
# subjects (streamline counts and mean fibre tract lengths in mm) shared with
# Cabral et al. (2022), "Metastable oscillatory modes emerge from
# synchronization in the brain spacetime connectome", Communications Physics,
# in the Hopf Delay Toolbox: https://github.com/fcast7/Hopf_Delay_Toolbox.
# The files are fetched from a fixed commit, so the result is always the same.
# See data/connectome/README.md.

include(joinpath(@__DIR__, "..", "..", "src", "setup", "activate_project.jl"))

using MAT, DelimitedFiles, LinearAlgebra, Statistics
include(joinpath(@__DIR__, "..", "..", "src", "network", "connectome.jl"))

const SOURCE_COMMIT = "df15b24e04b79ea578b24c74a3fe405e4c9ab591"
const SOURCE_URL = "https://raw.githubusercontent.com/fcast7/Hopf_Delay_Toolbox/$SOURCE_COMMIT/" *
                   "Data/Structural%20Connectivity/SC_90aal_32HCP.mat"
const OUTPUT_DIR = joinpath(@__DIR__, "..", "..", "data", "connectome")

mat_file = joinpath(mktempdir(), "SC_90aal_32HCP.mat")
println("Downloading $SOURCE_URL")
download(SOURCE_URL, mat_file)

contents = matread(mat_file)
streamline_counts = Float64.(contents["mat"])      # 90 × 90, AAL order
tract_lengths_mm  = Float64.(contents["mat_D"])    # 90 × 90, mm
size(streamline_counts) == (90, 90) || error("unexpected matrix size $(size(streamline_counts))")
streamline_counts[diagind(streamline_counts)] .= 0

aal90 = Connectome(aal90_labels(), streamline_counts, tract_lengths_mm)
aal78 = reorder_connectome(aal90, aal78_labels("aal"))
save_connectome(OUTPUT_DIR, aal78)

connected = aal78.weights .> 0
println("Saved $(number_of_regions(aal78)) regions to $(normpath(OUTPUT_DIR)) (standard AAL order;")
println("config/network's connectome.region_order picks the order the model uses).")
println("  connections: $(round(100 * mean(connected[.!I(78)]); digits = 1))% of pairs")
println("  tract length: median $(round(median(aal78.tract_lengths_mm[connected]); digits = 1)) mm, " *
        "max $(round(maximum(aal78.tract_lengths_mm); digits = 1)) mm")
