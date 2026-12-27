# Recompute the MEG reference burst statistics (real_data_*.txt) with the
# burst method the GA uses for the model ([bursts] method in
# config/ga/bursts.toml), or with the one given:
#
#   julia -t auto scripts/make_meg_reference.jl [DATA_DIR] [--bursts.method=threshold]
#
# Reads every .jld2/.mat file in DATA_DIR (default meg_data/raw_data), each a
# regions × time matrix (either orientation), and writes
# real_data_*.txt with one row per file, to meg_data/ for the HMM and to
# meg_data/threshold/ for the threshold method, so both can exist side by side. The sampling rate and the
# variable name come from the [meg] section in config/ga/bursts.toml; if a file has no
# variable of that name, its largest numeric matrix is used.
#
# With the threshold method it also saves how far each region is above noise with its own
# spectrum (real_data_*_excess.txt, [bursts] n_surrogates copies per region), for a
# fitness on the excess ([fitness] stats = ["duration_excess", ...]), and prints it.

include(joinpath(@__DIR__, "..", "src", "setup", "init.jl"))

meg_fs  = cfg["meg"]["sampling_rate"]
varname = isempty(cfg["meg"]["variable"]) ? nothing : cfg["meg"]["variable"]
raw_dir = abspath(get(script_args(), 1, joinpath(project_root, "meg_data", "raw_data")))

files = meg_files(raw_dir)
isempty(files) && error("no .jld2 or .mat files in $raw_dir")
println("MEG reference from $(length(files)) files in $raw_dir at $meg_fs Hz, burst method $(burst_options.method):")
foreach(f -> println("  ", basename(f)), files)

# the excess is cheap with the threshold method, so it is always there to switch to
options = burst_options.method === :threshold ?
          merge(burst_options, (; n_surrogates = cfg["bursts"]["n_surrogates"])) : burst_options
reference = meg_reference_stats(files, meg_fs, options; varname, outdir = meg_data_dir)
save_reference_settings(meg_data_dir, cfg)
println("Wrote real_data_*.txt to $meg_data_dir")

if haskey(reference, :duration_excess)
    println("\nExcess over noise with the same spectrum, over all regions and recordings:")
    println(rpad("", 12), rpad("MEG median", 12), rpad("excess median", 15), rpad("excess SD", 11), "regions above noise")
    for (name, title) in (:duration => "duration", :num_bursts => "rate", :power => "amplitude")
        excess = filter(isfinite, vec(reference[excess_name(name)]))
        isempty(excess) && continue
        println(rpad(title, 12), rpad(fmt(median(filter(isfinite, vec(reference[name])))), 12),
                rpad(fmt(median(excess)), 15), rpad(fmt(std(excess)), 11), "$(round(Int, 100 * mean(excess .> 0)))%")
    end
end
