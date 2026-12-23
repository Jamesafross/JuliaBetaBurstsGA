# Convert the MEG .mat files in meg_data/raw_data to .jld2 (faster to load).
#
#   julia scripts/convert_meg_to_jld2.jl

include(joinpath(@__DIR__, "..", "src", "setup", "init.jl"))

raw_dir = joinpath(project_root, "meg_data", "raw_data")
matdir_to_jld2(raw_dir; outdir = raw_dir)
