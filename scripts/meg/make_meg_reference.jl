# Recompute the MEG reference burst statistics (real_data_*.txt) with the
# burst method the GA uses for the model ([bursts] method in
# config/ga/bursts.toml), or with the one given:
#
#   bfit make_meg_reference [DATA_DIR] [--bursts.method=hmm]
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
# fitness on the excess ([fitness] stats = ["duration_excess", ...]), and prints it. With either method it
# saves how broad beta is and how slowly it waxes and wanes (beta_spread and similarity_*, src/bursts/beta_shape.jl).

include(joinpath(@__DIR__, "..", "..", "src", "setup", "init.jl"))

meg_fs  = cfg["meg"]["sampling_rate"]
varname = isempty(cfg["meg"]["variable"]) ? nothing : cfg["meg"]["variable"]
raw_dir = abspath(get(script_args(), 1, joinpath(project_root, "meg_data", "raw_data")))

reference_dir = meg_reference_dir(project_root, cfg["bursts"]["method"])       # never [fitness] reference

files = meg_files(raw_dir)
isempty(files) && error("no .jld2 or .mat files in $raw_dir")
println("MEG reference from $(length(files)) files in $raw_dir at $meg_fs Hz, burst method $(burst_options.method):")
foreach(f -> println("  ", basename(f)), files)

# the excess is cheap with the threshold method, so it is always there to switch to
options = merge(burst_options, (; shape_stats = true))
options.method === :threshold && (options = merge(options, (; n_surrogates = cfg["bursts"]["n_surrogates"])))
reference = meg_reference_stats(files, meg_fs, options; varname, outdir = reference_dir)
save_reference_settings(reference_dir, cfg)
println("Wrote real_data_*.txt to $reference_dir")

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

println("\nBeta spread (Hz) and similarity of the beta envelope with itself later, median over the regions with bursts longer than ",
        "$(round(Int, cfg["fitness"]["long_burst_ms"])) ms / all regions:")
println(rpad("", 24), rpad("spread", 18), join(rpad("$(gap / 1000) s", 18) for gap in SIMILARITY_GAPS_MS))
for (k, file) in enumerate(files)
    long = reference.duration[k, :] .> cfg["fitness"]["long_burst_ms"]
    middle(values) = (values = filter(isfinite, values); isempty(values) ? NaN : median(values))
    cells = [(values = reference[name][k, :]; "$(fmt(middle(values[long]); d = 2)) / $(fmt(middle(values); d = 2))") for name in keys(SHAPE_STAT_SUFFIXES)]
    println(rpad(first(basename(file), 22), 24), join(rpad.(cells, 18)))
end
