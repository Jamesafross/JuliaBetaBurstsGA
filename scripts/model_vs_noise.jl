# Is a fitted phenotype burstier than noise with its own spectrum, and as much as the MEG is?
#
#   ./run scripts/model_vs_noise.jl WHERE [N_TRIALS] [--section.key=value ...]
#
# WHERE is a run folder (the best phenotype, by mean fitness, of its latest finished generation), a
# Gen<g> folder (its best phenotype) or a phenotype<i>.json file. E.g.
#   ./run scripts/model_vs_noise.jl GA_data_threshold_igaps_pooled
#
# Simulates N_TRIALS trials (default [ga] num_trials) of the phenotype on new noise, and finds the
# bursts of every trial, of every region of the MEG recordings in meg_data/raw_data, and of phase-shuffled
# copies of each ([bursts] n_surrogates): noise with exactly the same spectrum. Always
# uses the threshold method, with the settings of the phenotype's run. Prints, for the MEG and the model,
# the medians of
#   - signal, noise:  the statistic, and its value in the signal's own noise;
#   - excess:         signal minus noise, one difference per region or trial;
# and
#   - above noise:    the share of regions or trials with a positive excess (50% = no different);
#   - IQR signal, IQR noise, IQR excess:  the spread over regions or trials. If the noise
#                     of the MEG regions spreads as much as the MEG, the regions differ in their spectra
#                     rather than in how bursty they are beyond their spectrum.
# Nothing is saved, and the MEG reference files are not changed.

const LOG_NAME = "model_vs_noise_log.txt"
include(joinpath(@__DIR__, "..", "src", "setup", "init.jl"))

"""The nearest folder above `path` with a `config_latest.toml`, i.e. the run a phenotype file is from (`""`: none)."""
function run_folder_of(path::AbstractString)
    folder = dirname(abspath(path))
    while folder != dirname(folder)
        isfile(joinpath(folder, "config_latest.toml")) && return folder
        folder = dirname(folder)
    end
    return ""
end

"""Print one table row per statistic for `stats`, the `burst_stats` (with excess) of the regions or trials called `label`."""
function print_against_noise(label, stats)
    for (name, title) in (:duration => "duration (ms)", :num_bursts => "rate (/s)", :power => "amplitude",
                          :interval => "interval (ms)")
        signal, excess = getproperty(stats, name), getproperty(stats, excess_name(name))
        usable = isfinite.(signal) .& isfinite.(excess)
        count(usable) < 3 && (println(rpad(label, 7), rpad(title, 15), "too few with bursts"); continue)
        signal, excess = signal[usable], excess[usable]
        noise = signal .- excess
        println(rpad(label, 7), rpad(title, 15), join(rpad.(fmt.(median.((signal, noise, excess))), 10)),
                rpad("$(round(Int, 100 * mean(excess .> 0)))%", 13),
                join(rpad.(fmt.(interquartile_range.((signal, noise, excess))), 12)))
    end
end

isempty(script_args()) && error("which phenotype? Give a run folder, a Gen<g> folder or a phenotype<i>.json file")
params, phenotype_file = load_phenotype_parameters(path_in_project(project_root, script_args()[1]))
run_folder = run_folder_of(phenotype_file)
isempty(run_folder) || keep_bursts_of_run!(cfg, run_folder; args = ARGS)
output = output_settings_of_phenotype(phenotype_file, cfg["solver"])
set_output_currents!(output.output_currents)
set_output_band!(output.output_band)
# a run with only I-I gap junctions has no genes for the other two, which are 0
set_gap_junctions!(params.κVEE == 0 && params.κVEI == 0 ? "inhibitory" : "all")
options = (method = :threshold, hmm = NamedTuple(), threshold = threshold_options_from_config(cfg),
           n_surrogates = cfg["bursts"]["n_surrogates"])

n_trials = parse(Int, get(script_args(), 2, string(cfg["ga"]["num_trials"])))
phenotype = from_chromosome_phenotype(encode_params(params), 0)
println("Phenotype $phenotype_file\n$n_trials trials × $(fmt(trial_seconds(ga_settings.solver_parameters))) s, ",
        "$(options.n_surrogates) noise copies each")
flush(stdout)
signals, _ = simulate_trials(phenotype, ga_settings.solver_parameters, 1:n_trials; seed = hash("model vs noise"))
all(isfinite, signals) || error("the simulation of this phenotype blew up")
model = burst_stats(signals, sampling_rate, options)

raw_dir = joinpath(project_root, "meg_data", "raw_data")
files = isdir(raw_dir) ? meg_files(raw_dir) : String[]
variable = isempty(cfg["meg"]["variable"]) ? nothing : cfg["meg"]["variable"]
recordings = [burst_stats(load_meg_matrix(file; varname = variable), cfg["meg"]["sampling_rate"], options) for file in files]

println("\n", rpad("", 22), join(rpad.(("signal", "noise", "excess"), 10)), rpad("above noise", 13),
        join(rpad.(("IQR signal", "IQR noise", "IQR excess"), 12)))
if isempty(recordings)
    println("(no MEG recordings in $raw_dir, so only the model)")
else
    names = saved_stat_names(first(recordings))
    print_against_noise("MEG", NamedTuple{names}(map(name -> reduce(vcat, getproperty.(recordings, name)), names)))
    println()
end
print_against_noise("model", model)
