# Measure the bursts of the same recordings with the HMM and with the
# threshold method, and print how the statistics differ.
#
#   julia -t auto scripts/compare_burst_methods.jl [PATH] [--section.key=value ...]
#
# PATH is a MEG file or a folder of them (default meg_data/raw_data), or a
# phenotype JSON file, which is simulated ([ga] num_trials trials). E.g.
#   scripts/compare_burst_methods.jl meg_data/raw_data --threshold.percentile=90
#   scripts/compare_burst_methods.jl GA_data/generations/Gen40/Phenotype3/phenotype3.json --ga.num_trials=20
#
# For each statistic: the median over regions (or trials) with each method, the
# spread (IQR), and the rank correlation between the methods: 1 means both put
# the regions in the same order. The amplitudes come from different envelopes
# (the HMM pipeline averages wavelets over the band), so compare their order,
# not their size. Every value is saved in burst_method_comparison.csv.

const LOG_NAME = "compare_burst_methods_log.txt"
include(joinpath(@__DIR__, "..", "src", "setup", "init.jl"))

"""
    signals_to_compare(path) -> (names, signals, fs)

The matrices (regions or trials × time) to find bursts in, their names and
sampling rate: MEG files, or the simulated trials of a phenotype JSON file.
"""
function signals_to_compare(path::AbstractString)
    if endswith(path, ".json")
        phenotype = from_chromosome_phenotype(chromosome_from_json(path, project_root), 0)
        solver = ga_settings.solver_parameters
        signals, _ = simulate_trials(phenotype, solver, 1:solver.num_trials; seed = cfg["ga"]["seed"])
        return [basename(path)], [signals], sampling_rate
    end
    files = isdir(path) ? meg_files(path) : [path]
    isempty(files) && error("no .jld2 or .mat files in $path")
    variable = isempty(cfg["meg"]["variable"]) ? nothing : cfg["meg"]["variable"]
    return basename.(files), [load_meg_matrix(file; varname = variable) for file in files], cfg["meg"]["sampling_rate"]
end

path = abspath(get(script_args(), 1, joinpath(project_root, "meg_data", "raw_data")))
names, signals, fs = signals_to_compare(path)
measure(method) = [burst_stats(signal, fs, merge(burst_options, (; method))) for signal in signals]
measure_time = Dict{Symbol,Float64}()
results = Dict{Symbol,Any}()
for method in (:hmm, :threshold)
    println("Finding bursts with the $method method ..."); flush(stdout)
    measure_time[method] = @elapsed results[method] = measure(method)
end

println("\n$(sum(size.(signals, 1))) recordings from $path")
println("threshold settings: ", join(("$key = $value" for (key, value) in pairs(burst_options.threshold)), ", "), "\n")
println(rpad("statistic", 20), rpad("HMM median [IQR]", 28), rpad("threshold median [IQR]", 28), "rank correlation")
describe(values) = "$(fmt(median(values))) [$(fmt(quantile(values, 0.25))), $(fmt(quantile(values, 0.75)))]"
for name in (:duration, :num_bursts, :power, :interval, :fraction_bursting)
    hmm, threshold = (reduce(vcat, getproperty.(results[method], name)) for method in (:hmm, :threshold))
    usable = isfinite.(hmm) .& isfinite.(threshold)
    count(usable) < 3 && (println(rpad(name, 20), "fewer than 3 recordings with bursts"); continue)
    println(rpad(name, 20), rpad(describe(hmm[usable]), 28), rpad(describe(threshold[usable]), 28),
            fmt(corspearman(hmm[usable], threshold[usable])))
end
n_silent(method) = sum(count(!isfinite, stats.duration) for stats in results[method])
println("recordings without bursts: HMM $(n_silent(:hmm)), threshold $(n_silent(:threshold))")
println("time: HMM $(fmt(measure_time[:hmm])) s, threshold $(fmt(measure_time[:threshold])) s (first call, with compilation)")

csv_path = joinpath(project_root, "burst_method_comparison.csv")
open(csv_path, "w") do io
    println(io, "file,row,method,duration_ms,rate_per_s,amplitude,interval_ms,fraction_bursting")
    for method in (:hmm, :threshold), (name, stats) in zip(names, results[method]), row in eachindex(stats.duration)
        println(io, join((name, row, method, stats.duration[row], stats.num_bursts[row], stats.power[row],
                          stats.interval[row], stats.fraction_bursting[row]), ","))
    end
end
println("Saved $csv_path")
