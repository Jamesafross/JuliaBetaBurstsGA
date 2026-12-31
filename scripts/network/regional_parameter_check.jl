# Which parameters could differ between regions? Run before a network fit region
# by region ([fit] regional_parameters).
#
#   bfit regional_parameter_check [STEP] [--section.key=value ...]
#
# A good parameter changes a region's bursts and leaves the FC alone. Some do the
# opposite: a small random difference in the drive η_0E gives every region another
# beta frequency, the regions no longer keep in time, and the FC is gone.
#
# For each parameter in turn, every region gets a slightly different random value
# (standard deviation STEP, default 0.01, of the parameter's gene, which runs 0-1),
# at the coupling of [coupling]. The runs are [sweep] duration_ms long, num_trials of them,
# each with other noise and other random values. They are compared with the same runs with
# equal regions. In the table:
#
#   FC r            match of the beta AEC with the MEG's (first row: equal regions)
#   duration, rate, amplitude   how much one STEP more of the parameter changes them,
#                   in standard deviations of the MEG's regions
#
# Good candidates are the parameters near the top (the FC stays) whose burst numbers are not
# near 0. Two that change the statistics in the same proportions do the same job.
#
# Writes runs/Network_data/regional_parameter_check_<timestamp>/results.csv and the settings used.

include(joinpath(@__DIR__, "..", "..", "src", "setup", "init_network.jl"))

config = network_config
gene_step = parse(Float64, get(script_args(), 1, "0.01"))
base_params, phenotype_file = load_phenotype_parameters(project_path(config["model"]["phenotype"]))
connectome, weights = load_network_connectome(config)
n_regions = number_of_regions(connectome)
settings = network_settings_from_config(config; duration_ms = config["sweep"]["duration_ms"])
fc_settings = fc_settings_from_config(config, n_regions; meg_fc_path = project_path(config["analysis"]["meg_fc"]))
fc_settings.meg_aec === nothing && error("this needs the MEG beta AEC: run scripts/meg/meg_functional_connectivity.jl first")
set_log_scaled!(burst_config["genotype"]["log_scale"])     # steps in the genes the fit uses
targets = region_targets(meg_data_dir, n_regions)          # for the MEG's standard deviations
trials = 1:config["sweep"]["num_trials"]

# :none = equal regions; a parameter at 0 (a gap junction that is off) stays off
parameters = [:none; [name for name in param_order() if getfield(base_params, name) != 0]]

"""The random regional differences of one trial: mean 0, standard deviation 1."""
regional_pattern(trial) = zscore(randn(Xoshiro(trial), n_regions))

"""Every region's parameters, with `parameter` differing by `gene_step` × the trial's pattern."""
function parameters_with_differences(parameter, trial)
    parameter === :none && return fill(base_params, n_regions)
    genes = encode_param(parameter, getfield(base_params, parameter)) .+ gene_step .* regional_pattern(trial)
    return [MassModelParameters(base_params; (parameter => decode_param(parameter, clamp(gene, 0, 1)),)...) for gene in genes]
end

"""One network run: its FC match with the MEG and burst statistics of each region (`nothing` if it blew up)."""
function run_trial(parameter, trial)
    output = simulate_network(parameters_with_differences(parameter, trial), connectome, settings; weights,
                              seed = config["simulation"]["seed"] + trial - 1)
    all(isfinite, output) || return nothing
    stats = silent_rows_as_zero_rate(burst_stats(output, settings.sampling_rate, burst_options; threaded = false))
    aec = candidate_beta_aec(output, n_regions, settings.sampling_rate, fc_settings)
    return (r = connectivity_similarity(aec, fc_settings.meg_aec), bursts = region_burst_values(stats, targets, n_regions))
end

println("Regional differences of $gene_step (in genes) at G $(settings.global_coupling), $(settings.conduction_velocity) m/s, ",
        "$(length(trials)) × $(settings.duration_ms / 1000) s, parameters from $phenotype_file")
runs = [(parameter, trial) for trial in trials for parameter in parameters]
results = Dict{Any,Any}()
results_lock = ReentrantLock()
progress = Progress(length(runs); desc = "Networks ")
Threads.@threads :dynamic for run in runs
    result = run_trial(run...)
    lock(() -> results[run] = result, results_lock)
    next!(progress)
end

"""FC match and burst changes per step of `parameter` (in MEG standard deviations), the mean over trials."""
function summarise_parameter(parameter)
    used = [trial for trial in trials if results[(parameter, trial)] !== nothing && results[(:none, trial)] !== nothing]
    isempty(used) && return (; parameter, r = NaN, changes = fill(NaN, length(targets.stats)))
    changes = map(used) do trial
        difference = results[(parameter, trial)].bursts .- results[(:none, trial)].bursts
        vec(cov(regional_pattern(trial), difference)) ./ targets.scales
    end
    return (; parameter, r = mean(results[(parameter, trial)].r for trial in used), changes = mean(changes))
end

rows = summarise_parameter.(parameters)
sort!(rows; by = row -> (row.parameter !== :none, isnan(row.r) ? Inf : -row.r))
output_dir = joinpath(network_data_dir, "regional_parameter_check_" * Dates.format(now(), "yyyymmdd-HHMMSS"))
mkpath(output_dir)
open(io -> TOML.print(io, config; sorted = true), joinpath(output_dir, "network.toml"), "w")
save_start_phenotype(output_dir, phenotype_file)
open(joinpath(output_dir, "results.csv"), "w") do io
    println(io, "parameter,fc_r_vs_meg,", join(targets.stats, ','))
    foreach(row -> println(io, join([row.parameter; row.r; row.changes], ',')), rows)
end

println("\n", rpad("parameter", 12), rpad("FC r", 8), join(rpad.(("duration", "amplitude", "rate"), 11)))
for row in rows
    println(rpad(row.parameter === :none ? "(equal)" : row.parameter, 12), rpad(round(row.r; digits = 2), 8),
            join(rpad.(round.(row.changes; digits = 2), 11)))
end
println("\nSaved to $output_dir")
