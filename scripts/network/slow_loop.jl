# Does the coupling between regions make beta wax and wane slowly by itself, without the gate?
#
#   bfit slow_loop --model.phenotype=Search_fresh [--section.key=value ...]
#
# Takes the node, removes its gate, and
# 1. works out from the equations, in seconds, how much of a slow rise in the rates comes back through the coupling (the slow
#    loop gain, src/network/slow_loop.jl) at couplings from 0 to MAX_COUPLING. Near 0: the coupling can't make anything slow.
#    0.9 or more: the network has slow fluctuations of its own;
# 2. simulates the network at couplings 0, half of the one with the highest gain, that one, and 5% above it, with
#    [sweep] duration_ms and num_trials (regions pooled over trials). For other couplings: --sweep.global_coupling=[0,2,4]
#    (left at its default, the couplings above are used).
#
# The table has the medians over regions, and the MEG's from meg_data/threshold in the last row:
#   duration, excess    burst duration, and how much longer than in noise with the same spectrum (ms)
#   amplitude, excess   the same for burst amplitude
#   sim .3 / .5 / 1 s   how like itself the beta envelope is that much later
#   spread              over how many Hz beta's power is spread. If it falls, longer bursts come from a sharper rhythm, not from waxing
#   within beta         do 13-20 and 22-30 Hz rise together, above noise (bfit beta_company; 55 people: 0.05 to 0.18, median 0.11)
#   AEC                 mean beta connectivity after the MEG's leakage correction (symmetric)
#   E rate              Hz
# The network does the gate's work if the excess, similarity and within beta rise from the row at coupling 0 to the MEG's.
#
# The long-range input goes to E only, unless --coupling.to_inhibitory=0.5 (or another share) sends it to I as well.
# Every region gets the same total input here ([connectome] weight_normalisation = "region_input").
# Writes Network_data/slow_loop_<timestamp>/: loop_gain.csv, results.csv, network.toml and start_phenotype.txt.

include(joinpath(@__DIR__, "..", "..", "src", "setup", "init_network.jl"))

const PENALTY_FITNESS = 1e9      # used by the number formatting in src/
const MAX_COUPLING = 12.0
const COLUMNS = ["duration", "excess", "amplitude", "excess", "sim .3 s", "sim .5 s", "sim 1 s", "spread", "within beta", "AEC", "E rate"]
const DIGITS = [0, 0, 3, 3, 3, 3, 3, 1, 2, 3, 1]
const BURST_STATS = (:duration, :duration_excess, :power, :power_excess, :similarity_300, :similarity_500, :similarity_1000, :beta_spread)

config = network_config
config["connectome"]["weight_normalisation"] = "region_input"
sweep = config["sweep"]
saved_params, phenotype_file = load_phenotype_parameters(project_path(config["model"]["phenotype"]))
params = without_gate(saved_params)
params.cT == 0 || error("this node has thalamic input (cT), which the network does not have")
connectome, weights = load_network_connectome(config)
settings = network_settings_from_config(config; duration_ms = sweep["duration_ms"])
shares = (to_excitatory = settings.coupling_to_excitatory, to_inhibitory = settings.coupling_to_inhibitory)
out_dir = mkpath(joinpath(network_data_dir, "slow_loop_" * Dates.format(now(), "yyyymmdd-HHMMSS")))
save_start_phenotype(out_dir, phenotype_file)
open(io -> TOML.print(io, config; sorted = true), joinpath(out_dir, "network.toml"), "w")
println("Node $phenotype_file", saved_params.dG == 0 ? "" : " (its gate, $(fmt_gates(saved_params)), removed)")

# --- 1. the loop gain ---
couplings = 0.0:0.1:MAX_COUPLING
points = [(; coupling, point...) for coupling in couplings for point in slow_loop(params, coupling; shares...)]
open(joinpath(out_dir, "loop_gain.csv"), "w") do io
    println(io, "global_coupling,loop_gain,fade_ms,rate_E_hz")
    foreach(point -> println(io, join(point, ",")), points)
end
println("\nThe long-range input goes to E at $(shares.to_excitatory) and to I at $(shares.to_inhibitory) ([coupling] to_excitatory, to_inhibitory)")
println("\nWithout simulating (all resting points):\n", lpad("G", 6), lpad("loop gain", 11), lpad("fades in ms", 13), lpad("E rate", 8))
strongest = strongest_slow_loop(params, couplings; shares...)
for point in points
    (isinteger(point.coupling) || point.coupling == strongest) || continue
    println(lpad(point.coupling, 6), lpad(round(point.loop_gain; digits = 2), 11),
            lpad(isfinite(point.fade_ms) ? round(Int, point.fade_ms) : "never", 13), lpad(round(point.rate_E; digits = 1), 8),
            point.coupling == strongest ? "   <- highest" : "")
end

# --- 2. the network ---
chosen = any(startswith("--sweep.global_coupling="), ARGS) ? Float64.(sweep["global_coupling"]) :
         unique([0.0, strongest / 2, strongest, 1.05 * strongest])
runs = [(coupling, trial) for trial in 1:sweep["num_trials"] for coupling in chosen]
println("\nSimulating $(length(runs)) networks of $(round(Int, sweep["duration_ms"] / 1000)) s"); flush(stdout)

"""Statistics × regions of one run (AEC and E rate the same for every region), or `nothing` if it blew up."""
function measured(coupling, seed)
    rates = zeros(number_of_regions(connectome))
    output = simulate_network(params, connectome, NetworkSettings(settings; global_coupling = coupling);
                              weights, seed, mean_rate_E = rates)
    all(isfinite, output) || return nothing
    fs = settings.sampling_rate
    stats = burst_stats(output, fs, burst_options; threaded = false)
    all_stats = merge(NamedTuple{(:duration, :power)}(stats),
                      excess_over_noise(stats, output, fs, burst_options, burst_config["bursts"]["n_surrogates"]; threaded = false),
                      beta_shape_stats(output, fs; threaded = false))
    corrected = permutedims(symmetric_orthogonalise(permutedims(resample_rows(output, fs, 100))))
    aec = mean(upper_triangle(envelope_correlation(corrected, 100; band = Tuple(config["analysis"]["band"]),
                                                   window_s = config["analysis"]["envelope_window_s"])))
    company = beta_company_above_noise(resample_rows(output, fs, 100), 100)
    regions = reduce(vcat, [permutedims(collect(Float64, getproperty(all_stats, name))) for name in BURST_STATS])
    return [regions; company[1:1, :]; fill(aec, 1, size(regions, 2)); 1000 .* permutedims(rates)]
end

results = Vector{Any}(nothing, length(runs))
Threads.@threads :dynamic for k in eachindex(runs)
    results[k] = measured(runs[k][1], config["simulation"]["seed"] + runs[k][2] - 1)
end

middle(values) = (kept = filter(isfinite, values); isempty(kept) ? NaN : median(kept))
rows = Pair{String,Vector{Float64}}[]
for coupling in chosen
    trials = [results[k] for k in eachindex(runs) if runs[k][1] == coupling]
    any(isnothing, trials) && (println("G $coupling blew up"); continue)
    push!(rows, "G $(round(coupling; digits = 2))" => [middle(row) for row in eachrow(reduce(hcat, trials))])
end
meg_file(name) = joinpath(meg_data_dir, "real_data_$(stat_suffix(name)).txt")
push!(rows, "MEG" => [[isfile(meg_file(name)) ? middle(vec(Float64.(readdlm(meg_file(name))))) : NaN for name in BURST_STATS]; NaN; NaN; NaN])

cell(value, digits) = isnan(value) ? "-" : string(digits == 0 ? round(Int, value) : round(value; digits))
println("\n", rpad("", 9), join(lpad.(COLUMNS, 12)))
foreach(((name, values),) -> println(rpad(name, 9), join(lpad.(cell.(values, DIGITS), 12))), rows)
open(joinpath(out_dir, "results.csv"), "w") do io
    println(io, join(["row"; string.(BURST_STATS)...; "within_beta"; "aec"; "rate_E_hz"], ","))
    foreach(((name, values),) -> println(io, join([name; values], ",")), rows)
end
println("\nSaved to $out_dir")
