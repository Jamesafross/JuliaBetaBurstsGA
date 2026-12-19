# Recompute the MEG reference burst statistics (meg_data/real_data_*.txt)
# with the HMMMAR.jl pipeline the GA uses for the model.
#
#   julia -t auto scripts/make_meg_reference.jl [DATA_DIR]
#
# Reads every .jld2/.mat file in DATA_DIR (default meg_data/raw_data), each a
# regions × time matrix (either orientation), and writes
# meg_data/real_data_*.txt with one row per file. The sampling rate and the
# variable name come from the [meg] section in config/ga/bursts.toml; if a file has no
# variable of that name, its largest numeric matrix is used.

include(joinpath(@__DIR__, "..", "src", "setup", "init.jl"))

meg_fs  = cfg["meg"]["sampling_rate"]
varname = isempty(cfg["meg"]["variable"]) ? nothing : cfg["meg"]["variable"]
raw_dir = abspath(get(script_args(), 1, joinpath(meg_data_dir, "raw_data")))

files = meg_files(raw_dir)
isempty(files) && error("no .jld2 or .mat files in $raw_dir")
println("MEG reference from $(length(files)) files in $raw_dir at $meg_fs Hz:")
foreach(f -> println("  ", basename(f)), files)

meg_reference_stats(files, meg_fs; varname, outdir = meg_data_dir, hmm_options...)
println("Wrote real_data_*.txt to $meg_data_dir")
