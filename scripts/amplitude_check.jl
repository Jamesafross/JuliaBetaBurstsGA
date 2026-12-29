# Why is the network's burst amplitude lower than the MEG's?
#
#   ./run scripts/amplitude_check.jl FIT_DIR [GEN [PHENOTYPE]] [quick]
#
# e.g. ./run scripts/amplitude_check.jl Network_fit_pattern 12 1
# (default: the last generation and its Phenotype1, the CMA-ES mean).
#
# A burst's amplitude is the peak of the beta envelope after the signal is
# scaled to a standard deviation of 1. So it says how large beta is next to
# everything else in the signal: anything outside the beta band lowers it.
# This takes one candidate of a network fit, with the fit's own connectome,
# coupling and velocity, and does two things.
#
# 1. Runs it for as long as the fit did, as a single uncoupled region
#    (78 of them, each with its own noise) and as the network, does the same with
#    the GA's best node (GA_data_pooled, if it is here), and measures the bursts with and without the 1-48 Hz filter that the MEG recordings
#    have ([solver] output_band). Next to these it prints where the variance
#    of the signal lies (below 1 Hz, delta, theta, alpha, beta, gamma), for the
#    MEG too if its recordings are in meg_data/raw_data or data.
#    With the recordings, it then scores the same filtered signals against the MEG with
#    both burst methods, the HMM and the threshold ([threshold] settings), to see
#    whether the method changes how well the model matches.
# 2. Moves every model parameter, G and the velocity up and down a little,
#    one at a time, and measures the filtered network again: which of them
#    raise the amplitude, and what they do to the other burst statistics and
#    the FC. The word quick skips this slow part.
#
# Writes FIT_DIR/amplitude_check/: summary.txt (what is printed),
# spectra.png and, without quick, parameter_effects.csv.

include(joinpath(@__DIR__, "..", "src", "setup", "init_network.jl"))
using CairoMakie
using DSP: welch_pgram, hanning

const MEG_BAND = [1.0, 48.0]       # Hz, how the recordings were filtered
const GENE_STEP = 0.03             # size of a parameter's move, as a fraction of its GA range
const COUPLING_STEP = 0.1          # G and the velocity move by this fraction of their value
const FREQUENCY_BANDS = ["<1" => (0, 1), "1-4" => (1, 4), "4-8" => (4, 8), "8-13" => (8, 13),
                         "13-30" => (13, 30), "30-48" => (30, 48)]

quick = "quick" in script_args()
args = filter(!=("quick"), script_args())
isempty(args) && error("give the folder of a network fit, e.g. ./run scripts/amplitude_check.jl Network_fit_pattern")
fit_dir = project_path(args[1])
gen = length(args) > 1 ? parse(Int, args[2]) : maximum(generation_numbers(fit_dir))
number = length(args) > 2 ? parse(Int, args[3]) : 1
candidate_dir = joinpath(generation_dir(fit_dir, gen), "Phenotype$number")

config = load_network_config(joinpath(fit_dir, "network.toml"); use_local = false)
params, phenotype_file = load_phenotype_parameters(joinpath(candidate_dir, "phenotype$number.json"))
set_populations!(has_third_population(params) ? 3 : 2)       # this fit's, not those of config/network's phenotype
fitted = JSON3.read(read(joinpath(candidate_dir, "network$number.json"), String)).values
isempty(config["fit"]["spread_parameters"]) || error("this fit has regional spread, which this check does not include")
connectome, weights = load_network_connectome(config; weight_exponent = get(fitted, :weight_exponent,
                                                                            config["connectome"]["weight_exponent"]))
n_regions = number_of_regions(connectome)
settings = network_settings_from_config(config; global_coupling = fitted.global_coupling,
                                        conduction_velocity = fitted.conduction_velocity)
fc_settings = fc_settings_from_config(config, n_regions; meg_fc_path = project_path(config["analysis"]["meg_fc"]))
fit_solver = output_settings_of_phenotype(phenotype_file, burst_config["solver"])
set_output_currents!(fit_solver.output_currents)
seed = config["simulation"]["seed"]

out_dir = mkpath(joinpath(fit_dir, "amplitude_check"))
summary_lines = String[]
"""Print a line and keep it for summary.txt."""
function report(line = "")
    println(line); flush(stdout)
    push!(summary_lines, line)
end

"""One unfiltered run of the network (regions × samples); `nothing` if it blew up."""
function run_network(params, settings)
    set_output_band!([])
    output = simulate_network(params, connectome, settings; weights, seed)
    return all(isfinite, output) ? output : nothing
end

"""A copy of `output` filtered like the MEG."""
function filtered_like_meg(output)
    set_output_band!(MEG_BAND)
    return filter_output!(copy(output), settings.sampling_rate)
end

"""Mean power spectrum over the rows of `data`, each with a variance of 1: (frequencies, power per Hz)."""
function mean_spectrum(data::AbstractMatrix, fs::Real)
    window = round(Int, 4 * fs)
    spectra = map(axes(data, 1)) do row
        signal = data[row, :] .- mean(data[row, :])
        welch_pgram(signal ./ std(signal), window, window ÷ 2; fs, window = hanning)
    end
    return first(spectra).freq, mean(spectrum.power for spectrum in spectra)
end

"""Percent of the variance (up to 48 Hz) in each of the `FREQUENCY_BANDS`."""
function variance_shares((frequencies, power))
    total = sum(power[frequencies .<= 48])
    return [100 * sum(power[low .<= frequencies .< high]) / total for (_, (low, high)) in FREQUENCY_BANDS]
end

"""Median over regions of the burst statistics (regions without bursts left out)."""
burst_medians(stats) = (; (name => median(filter(isfinite, getfield(stats, name)))
                           for name in (:power, :duration, :num_bursts))...)

one_digit(value) = lpad(round(value; digits = 1), 7)
two_digits(value) = lpad(round(value; digits = 2), 9)
table_row(label, bursts, shares) =
    rpad(label, 34) * two_digits(bursts.power) * lpad(round(Int, bursts.duration), 9) * two_digits(bursts.num_bursts) *
    "  " * join(one_digit.(shares))

# --- 1. where the amplitude is lost -------------------------------------------
report("Burst amplitude of $(relpath(candidate_dir, project_root)): G $(settings.global_coupling), " *
       "$(settings.conduction_velocity) m/s, $(settings.duration_ms / 1000) s")
report("The fit measured its bursts on the signal " *
       (isempty(fit_solver.output_band) ? "WITHOUT a filter; the MEG is filtered to 1-48 Hz" :
        "filtered to $(fit_solver.output_band[1])-$(fit_solver.output_band[2]) Hz"))
report()
report(rpad("medians over regions", 34) * lpad("amplitude", 9) * lpad("ms", 9) * lpad("per s", 9) *
       "   % of variance: " * join((first(band) for band in FREQUENCY_BANDS), ", ") * " Hz")

meg_values(suffix) = vec(read_burst_stat(joinpath(meg_data_dir, "real_data_$suffix.txt")))
meg_bursts = (; (name => median(filter(isfinite, meg_values(getproperty(BURST_STAT_SUFFIXES, name))))
                 for name in (:power, :duration, :num_bursts))...)
raw_dirs = filter(dir -> isdir(dir) && !isempty(meg_files(dir)), joinpath.(project_root, [joinpath("meg_data", "raw_data"), "data"]))
spectra = Pair{String,Any}[]
filtered_outputs = Pair{String,Any}[]     # label => the network's filtered output, for the comparison of the burst methods
if isempty(raw_dirs)
    report(table_row("MEG (no recordings for a spectrum)", meg_bursts, Float64[]))
else
    meg_settings = burst_config["meg"]
    variable = isempty(meg_settings["variable"]) ? nothing : meg_settings["variable"]
    meg_signals = [load_meg_matrix(file; varname = variable) for file in meg_files(first(raw_dirs))]
    recordings = [mean_spectrum(signal, meg_settings["sampling_rate"]) for signal in meg_signals]
    push!(spectra, "MEG" => (first(first(recordings)), mean(last.(recordings))))
    report(table_row("MEG", meg_bursts, variance_shares(last(last(spectra)))))
end
nodes = Pair{String,MassModelParameters}["fitted node" => params]
ga_dir = joinpath(project_root, "GA_data_pooled")
if isdir(ga_dir) && latest_generation(ga_dir) !== nothing
    ga_params, ga_file = load_phenotype_parameters(ga_dir)
    report("GA node: $(relpath(ga_file, project_root))")
    pushfirst!(nodes, "GA node" => ga_params)
end
for (node, node_params) in nodes, (place, coupling) in ("alone" => 0.0, "in the network" => settings.global_coupling)
    label = "$node $place"
    output = run_network(node_params, NetworkSettings(settings; global_coupling = coupling))
    output === nothing && (report("$label: the simulation blew up"); continue)
    filtered = filtered_like_meg(output)
    push!(filtered_outputs, label => filtered)
    for (filter_label, signal) in ("no filter" => output, "1-48 Hz" => filtered)
        push!(spectra, "$label, $filter_label" => mean_spectrum(signal, settings.sampling_rate))
        report(table_row(first(last(spectra)), burst_medians(burst_stats(signal, settings.sampling_rate, burst_options)),
                         variance_shares(last(last(spectra)))))
    end
end

figure = Figure(size = (900, 550))
axis = Axis(figure[1, 1]; xlabel = "frequency (Hz)", ylabel = "power per Hz (total variance 1)", yscale = log10, xscale = log10,
            title = "Power spectrum, mean over regions", xticks = [0.25, 0.5, 1, 2, 4, 8, 13, 20, 30, 48])
vspan!(axis, 13, 30; color = (:grey, 0.15))
colours = Dict(label => Makie.wong_colors()[k] for (k, label) in enumerate(unique(first.(split.(first.(spectra), ", ")))))
for (label, (frequencies, power)) in spectra
    shown = 0.25 .<= frequencies .<= 60
    lines!(axis, frequencies[shown], power[shown]; label, color = label == "MEG" ? :black : colours[first(split(label, ", "))],
           linestyle = endswith(label, "no filter") ? :dash : :solid, linewidth = 2)
end
axislegend(axis; position = :lb)
save(joinpath(out_dir, "spectra.png"), figure)

# --- does the burst method change the match with the MEG? ------------------------
"""Burst statistics of several recordings pooled: (power, duration, num_bursts), the finite values of each."""
function pooled_bursts(signals, fs, method::Symbol)
    stats = [burst_stats(signal, fs, merge(burst_options, (; method))) for signal in signals]
    return (; (name => filter(isfinite, reduce(vcat, getproperty.(stats, name))) for name in (:power, :duration, :num_bursts))...)
end

if !isempty(raw_dirs)
    report()
    report("HMM or threshold? Medians over regions (model / MEG), and the distance from the MEG's distribution as the GA scores it")
    report("(Wasserstein distance / SD of the MEG, lower is better; without the width terms), 1-48 Hz filter:")
    for method in (:hmm, :threshold)
        meg = pooled_bursts(meg_signals, meg_settings["sampling_rate"], method)
        report()
        report(rpad(method === :hmm ? "HMM" : "threshold", 34) * lpad("amplitude", 9) * lpad("ms", 9) * lpad("per s", 9) *
               "   amplitude/MEG   distance: amplitude, ms, per s")
        values_row(label, bursts) = rpad(label, 34) * two_digits(median(bursts.power)) *
                                    lpad(round(Int, median(bursts.duration)), 9) * two_digits(median(bursts.num_bursts))
        report(values_row("MEG", meg))
        for (label, signal) in filtered_outputs
            model = pooled_bursts([signal], settings.sampling_rate, method)
            any(isempty, model) && (report("$label: no bursts"); continue)
            distances = [wasserstein1d(meg[name], model[name]) / std(meg[name]) for name in (:power, :duration, :num_bursts)]
            report(values_row(label, model) * lpad("$(round(Int, 100 * median(model.power) / median(meg.power)))%", 13) *
                   "      " * join(two_digits.(distances)))
        end
    end
end
if quick
    write(joinpath(out_dir, "summary.txt"), join(summary_lines, "\n") * "\n")
    println("\nSaved summary.txt and spectra.png in $(relpath(out_dir, project_root))")
    exit()
end

# --- 2. what raises it -----------------------------------------------------------
"""`params` with one parameter moved by `step` of its GA range (stopping at the ends)."""
function moved_params(name::Symbol, step::Real)
    chromosome = encode_params(params)
    k = findfirst(==(name), param_order())
    chromosome[k] = clamp(chromosome[k] + step, 0, 1)
    return decode_params(chromosome)
end

moves = Any[(name = "none", from = NaN, to = NaN, params, settings)]
for name in param_order(), step in (-GENE_STEP, GENE_STEP)
    moved = moved_params(name, step)
    push!(moves, (name = String(name), from = getfield(params, name), to = getfield(moved, name), params = moved, settings))
end
for name in (:global_coupling, :conduction_velocity), step in (-COUPLING_STEP, COUPLING_STEP)
    value = getfield(settings, name)
    push!(moves, (name = String(name), from = value, to = value * (1 + step), params,
                  settings = NetworkSettings(settings; (name => value * (1 + step),)...)))
end
filter!(move -> move.name == "none" || move.from != move.to, moves)     # already at the end of its range

println("\nMoving each parameter: $(length(moves)) networks on $(Threads.nthreads()) threads ...")
outputs = Vector{Any}(nothing, length(moves))
progress = Progress(length(moves); desc = "Simulating ")
set_output_band!([])
Threads.@threads :dynamic for k in eachindex(moves)
    output = simulate_network(moves[k].params, connectome, moves[k].settings; weights, seed)
    outputs[k] = all(isfinite, output) ? output : nothing
    next!(progress)
end
progress = Progress(length(moves); desc = "Bursts and FC ")
effects = map(eachindex(moves)) do k
    move = moves[k]
    result = (; move.name, move.from, move.to)
    if outputs[k] === nothing
        next!(progress)
        return merge(result, (amplitude = NaN, duration_ms = NaN, rate_per_s = NaN, beta_share = NaN, aec_vs_meg = NaN, pattern_vs_meg = NaN))
    end
    signal = filtered_like_meg(outputs[k])
    outputs[k] = nothing         # free the memory
    bursts = burst_medians(burst_stats(signal, settings.sampling_rate, burst_options))
    fc_match = match_with_meg(candidate_beta_aec(signal, n_regions, settings.sampling_rate, fc_settings), fc_settings.meg_aec)
    beta_share = variance_shares(mean_spectrum(signal, settings.sampling_rate))[5]
    next!(progress)
    return merge(result, (amplitude = bursts.power, duration_ms = bursts.duration, rate_per_s = bursts.num_bursts, beta_share), fc_match)
end
open(joinpath(out_dir, "parameter_effects.csv"), "w") do io
    println(io, join(keys(first(effects)), ","))
    foreach(effect -> println(io, join(values(effect), ",")), effects)
end

base = first(effects)
report()
report("One parameter moved at a time ($(round(Int, 100 * GENE_STEP))% of its GA range; G and velocity $(round(Int, 100 * COUPLING_STEP))%), " *
       "1-48 Hz filter, highest amplitude first:")
report(rpad("parameter", 34) * lpad("amplitude", 9) * lpad("ms", 9) * lpad("per s", 9) * lpad("beta %", 9) * lpad("r", 9) * lpad("pattern", 9))
three_digits(value) = string(round(value; sigdigits = 3))
effect_row(label, e) = rpad(label, 34) * two_digits(e.amplitude) * (isfinite(e.duration_ms) ? lpad(round(Int, e.duration_ms), 9) : lpad("-", 9)) *
                       two_digits(e.rate_per_s) * lpad(round(e.beta_share; digits = 1), 9) * two_digits(e.aec_vs_meg) * two_digits(e.pattern_vs_meg)
report(effect_row("(no change)", base))
for effect in sort(effects[2:end]; by = e -> isfinite(e.amplitude) ? -e.amplitude : Inf)
    report(effect_row("$(effect.name) $(three_digits(effect.from)) -> $(three_digits(effect.to))", effect))
end
write(joinpath(out_dir, "summary.txt"), join(summary_lines, "\n") * "\n")
println("\nSaved summary.txt, spectra.png and parameter_effects.csv in $(relpath(out_dir, project_root))")
