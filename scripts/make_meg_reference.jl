# Recompute the MEG reference burst statistics (meg_data/real_data_*.txt)
# with the HMMMAR.jl pipeline the GA uses for the model.
#
#   julia --project=. -t auto scripts/make_meg_reference.jl
#
# Reads every .jld2/.mat file in meg_data/raw_data (regions × time). The
# sampling rate and variable name come from the [meg] section of config.toml.

include(joinpath(@__DIR__, "..", "init.jl"))

meg_cfg = get(cfg, "meg", Dict{String,Any}())
meg_fs  = meg_cfg["sampling_rate"]
varname = get(meg_cfg, "variable", nothing)
raw_dir = joinpath(meg_data_dir, "raw_data")

files = meg_files(raw_dir)
isempty(files) && error("no .jld2 or .mat files in $raw_dir")

meg_reference_stats(files, meg_fs; varname, outdir = meg_data_dir, hmm_options...)
log_info("Wrote real_data_*.txt to $meg_data_dir")
