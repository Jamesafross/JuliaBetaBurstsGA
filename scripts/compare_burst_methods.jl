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
#
# MEG recordings also get a test of each method on its own, including the
# threshold method with the "median" rule (at 2 × the median, the setting that did best in docs/src/threshold.md):
#   - halves:     rank correlation over regions between the first and the second
#                 half of a recording. High = it measures something stable about a region.
#   - recordings: the same between recordings (the same regions in other people).
#   - noise:      the statistic on noise with the same spectrum (the recording with its phases
#                 shuffled), and the share of regions where the recording is above its noise.
#                 A method that only picks up chance peaks gives the same value and a share near 50%.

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

# ---- MEG only: is each method repeatable, and does it find more than noise would give? ----

"""
    phase_shuffled(signals, rng) -> Matrix

Noise with the same spectrum as each row of `signals`: every frequency keeps
its amplitude and gets a random phase, so no bursts are left except by chance.
"""
function phase_shuffled(signals::AbstractMatrix, rng::AbstractRNG)
    n = size(signals, 2)
    shuffled = similar(signals, Float64)
    for row in axes(signals, 1)
        spectrum = DSP.rfft(signals[row, :])
        phases = cis.(2π .* rand(rng, length(spectrum)))
        phases[1] = 1                      # the mean stays real, and so does the highest frequency
        iseven(n) && (phases[end] = 1)
        shuffled[row, :] = DSP.irfft(spectrum .* phases, n)
    end
    return shuffled
end

"""Rank correlation of two sets of values over the regions where both are finite (NaN with fewer than 3)."""
function region_correlation(a, b)
    usable = isfinite.(a) .& isfinite.(b)
    return count(usable) < 3 ? NaN : corspearman(a[usable], b[usable])
end

"""Mean of the finite values, NaN without any."""
finite_mean(values) = (finite = filter(isfinite, values); isempty(finite) ? NaN : mean(finite))

"""
    share_of_bursts_shared(a, b) -> (share, chance)

Of the time method `a` calls a burst, the share that `b` calls a burst too,
and the share expected if the two were unrelated.
"""
function share_of_bursts_shared(a::AbstractMatrix, b::AbstractMatrix)
    n = min(size(a, 2), size(b, 2))
    a, b = a[:, 1:n], b[:, 1:n]
    return sum(a .& b) / sum(a), mean(b)
end

if !endswith(path, ".json")
    with_median_rule = merge(burst_options.threshold, (rule = :median, median_multiple = 2.0))
    tested = ["HMM" => merge(burst_options, (; method = :hmm)),
              "threshold" => merge(burst_options, (; method = :threshold)),
              "2 x median" => merge(burst_options, (; method = :threshold, threshold = with_median_rule))]
    middle(signal) = size(signal, 2) ÷ 2
    rng = Xoshiro(1)
    noise = [phase_shuffled(signal, rng) for signal in signals]
    same_regions = length(signals) > 1 && allequal(size.(signals, 1))

    println("\nTesting each method on its own (halves of each recording, and noise with the same spectrum) ...")
    flush(stdout)
    println("\n", rpad("method", 12), rpad("statistic", 12), rpad("recording", 11), rpad("noise", 9),
            rpad("above noise", 13), rpad("halves r", 10), "recordings r")
    whole_results = Dict{String,Any}()
    for (label, options) in tested
        find(signals) = [burst_stats(signal, fs, options) for signal in signals]
        whole = label == "HMM" ? results[:hmm] : label == "threshold" ? results[:threshold] : find(signals)
        whole_results[label] = whole
        first_half = find([signal[:, 1:middle(signal)] for signal in signals])
        second_half = find([signal[:, (middle(signal) + 1):end] for signal in signals])
        in_noise = find(noise)
        for (statistic, title) in (:duration => "duration", :num_bursts => "rate", :power => "amplitude")
            of(stats) = getproperty.(stats, statistic)
            real_values, noise_values = reduce(vcat, of(whole)), reduce(vcat, of(in_noise))
            usable = isfinite.(real_values) .& isfinite.(noise_values)
            typical(values) = any(usable) ? fmt(median(values[usable])) : "none"
            above = any(usable) ? "$(round(Int, 100 * mean(real_values[usable] .> noise_values[usable])))%" : "-"
            halves = finite_mean(region_correlation.(of(first_half), of(second_half)))
            between = same_regions ? finite_mean([region_correlation(of(whole)[i], of(whole)[j])
                                                  for i in eachindex(whole) for j in (i + 1):length(whole)]) : NaN
            println(rpad(label, 12), rpad(title, 12), rpad(typical(real_values), 11), rpad(typical(noise_values), 9),
                    rpad(above, 13), rpad(fmt(halves), 10), fmt(between))
        end
        flush(stdout)
    end

    println("\nSame moments? Share of the HMM's burst time that the other method also calls a burst:")
    for label in ("threshold", "2 x median")
        shares = [share_of_bursts_shared(hmm.burst_mask, other.burst_mask)
                  for (hmm, other) in zip(whole_results["HMM"], whole_results[label])]
        println("  ", rpad(label, 12), "$(round(Int, 100 * mean(first.(shares))))% ",
                "($(round(Int, 100 * mean(last.(shares))))% expected by chance)")
    end
end
