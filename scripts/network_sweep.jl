# Sweep the global coupling, the conduction velocity and the homotopic boost of the network.
#
#   julia -t auto scripts/network_sweep.jl [--section.key=value ...]
#
# The couplings and velocities can be ranges, first...last:how many, or lists (in quotes):
#   --sweep.conduction_velocity=7.5...9:3 "--sweep.global_coupling=[1.0,1.5,3.0]"   # 7.5, 8.25, 9 m/s
#
# For every combination of [sweep] global_coupling × conduction_velocity in
# config/network, simulates the network for [sweep] duration_ms (other settings
# as in config/network), computes its functional connectivity and records:
# mean FC, how well the model FC matches the MEG FC (the average over recordings,
# and each recording on its own) and the structure (for the beta
# coherence, imaginary coherence and AEC),
# and, with [sweep] bursts = true, burst statistics, burst coincidence, how
# many regions are silent (burst rate under 0.2 per s, or none) and how the
# burst rate follows each region's total input weight (a strong correlation
# means the coupling is shifting regions by how well connected they are).
# With several values in [sweep] homotopic_boost (e.g. "--sweep.homotopic_boost=[0,0.1,0.2]")
# the grid is repeated for each boost of the left-right mirror connections (see
# `boost_homotopic!` in src/network/connectome.jl). "Structure" is always the boosted one, so
# meg_vs_structure_* also tells how much the boost alone brings the structure closer to the MEG.
# With [sweep] num_trials > 1 each point is run that many times on different
# noise and the FC matrices are averaged (as the MEG's are over recordings)
# before they are compared, which averages out noise; the burst measures are
# averaged too, and <measure>_between_trials says how alike the trials' FCs are.
# mean_rE_hz and rE_spread_hz are the mean and the standard deviation over
# regions of the excitatory rate: the spread shows how far the coupling pulls
# regions apart.
# With --inhibitory_plasticity.enabled=true every point first learns each
# region's excitatory drive η_0E (inhibitory_plasticity.rule=excitability) or
# I→E strength κSEI (rule=inhibition) in a burn-in, once for all its trials,
# and then runs with it frozen (see src/network/network_plasticity.jl). For
# the tuned parameter, the columns min_, mean_ and max_ (over regions) and
# _drift (over 0.01: not settled, use a longer burn-in) describe the result.
# With bursts on, each point is also scored against the MEG burst
# distributions with the GA's fitness (config/ga [fitness]), its regions of
# all trials pooled and silent regions counted as a rate of 0, exactly as the
# network fit scores a candidate: the burst_fitness column and map, one
# column per fitness term, and violins of the best points.
# The runs go in parallel on the Julia threads.
#
# Writes Network_data/sweep_<timestamp>/:
#   summary.txt                the best points: vs the average MEG FC, vs each MEG recording, burst fits
#   sweep_results.csv          one row per grid point, every measure
#   network.toml               the settings used
#   start_phenotype.txt        the phenotype file the run started from (start_phenotype.json is a copy of it)
#   maps/                      the results over the grid, a few per figure:
#     meg_match.png              r with the average MEG FC, with each recording and the mean of those
#     meg_match_parts.png        the average's r split into region strengths and the pattern without them
#     fc.png                     mean FC, r with the structure, r between trials
#     burst_fitness.png          the fitness against the MEG bursts and each of its terms
#     bursts.png                 burst rate, duration, amplitude, coincidence, silent regions
#     rates.png                  excitatory rate, and what the plasticity learned
#   fc/fc_matrices.png         the FC matrix ([analysis] fc_measure) of every point, on one colour scale
#   fc/fc_matrices_own_scale.png   the same, each matrix on its own colour scale
#   data/point_G<g>_v<v>.jld2  connectivity matrices of each point (and each trial's FC,
#                              and with plasticity the learned values and their course)
# The maps show [analysis] fc_measure; the other FC measures are in sweep_results.csv.
# (with several homotopic boosts, the figures and point files of each have _h<boost> in their names)
# and with bursts on, bursts/, which the plot scripts read like a GA run:
#   violins_best.png           burst statistics of the best points vs the MEG
#   generations/Gen1/Phenotype<k>/   each point's pooled burst statistics (k = the
#                              point column of sweep_results.csv), so e.g.
#                              python3 scripts/plot_violins.py 1 --ga-data <sweep folder>/bursts --top 8
#   config_latest.toml         the burst and fitness settings used (config/ga; without bursts
#                              it is in the sweep folder itself)
# scripts/redraw_sweep.jl draws it all again, and puts older sweeps in this layout.

include(joinpath(@__DIR__, "..", "src", "setup", "init_network.jl"))

config = network_config
sweep = config["sweep"]
# the GA's fitness; the network has no per-trial E-beta ratios, so no E-beta term (as network_fit.jl)
const fitness_options = merge(fitness_options_from_config(burst_config), (; e_beta_weight = 0.0))
const PENALTY_FITNESS = 1e9   # fitness of a point without bursts, as in the GA (the plots skip these)
base_params, phenotype_file = load_phenotype_parameters(project_path(config["model"]["phenotype"]))
couplings, velocities = sweep["global_coupling"], sweep["conduction_velocity"]
boosts = isempty(sweep["homotopic_boost"]) ? [config["connectome"]["homotopic_boost"]] : sweep["homotopic_boost"]
connectome, _ = load_network_connectome(config)
# the scaled weights at each boost
const weights_at = Dict(boost => last(load_network_connectome(config; homotopic_boost = boost)) for boost in boosts)
"""What the file names of one boost end in (nothing extra when there is only one)."""
boost_suffix(boost) = length(boosts) > 1 ? "_h$boost" : ""
const fc_measures = (:aec, :coherence, :imaginary_coherence)
const shown_measure = Symbol(config["analysis"]["fc_measure"])
params = regional_parameters(base_params, number_of_regions(connectome), heterogeneity_settings_from_config(config))
meg_fc = load_meg_connectivity(project_path(config["analysis"]["meg_fc"]), config["analysis"];
                               burst_method = burst_options.method)
meg_recordings = meg_fc === nothing ? (; names = String[], fcs = Dict{Symbol,Matrix{Float64}}[]) :
                 load_meg_recordings(project_path(config["analysis"]["meg_fc"]), keys(meg_fc))
options = analysis_options(config; bursts = sweep["bursts"])
plasticity = plasticity_from_config(config)

grid = [(g, v, boost) for boost in boosts for g in couplings for v in velocities]

sweep_dir = joinpath(network_data_dir, "sweep_" * Dates.format(now(), "yyyymmdd-HHMMSS"))
mkpath(sweep_dir)
open(io -> TOML.print(io, config; sorted = true), joinpath(sweep_dir, "network.toml"), "w")
save_start_phenotype(sweep_dir, phenotype_file)
open(io -> TOML.print(io, burst_config; sorted = true), sweep["bursts"] ?
     sweep_path(sweep_dir, :bursts, "config_latest.toml") : joinpath(sweep_dir, "config_latest.toml"), "w")
points_dir = generation_dir(joinpath(sweep_dir, SWEEP_FOLDERS.bursts), 1)
println("Sweep of $(length(grid)) points ($(length(couplings)) couplings × $(length(velocities)) velocities × ",
        "$(length(boosts)) homotopic boosts), ",
        "$(sweep["num_trials"]) × $(sweep["duration_ms"] / 1000) s each, parameters from $phenotype_file")
println("  global coupling $(join(couplings, ", "))  ·  conduction velocity $(join(velocities, ", ")) m/s",
        "  ·  homotopic boost $(join(boosts, ", "))")
meg_shown = meg_matrix(meg_fc, shown_measure)

"""Correlation of the burst rate with the regions' total input weight, the row sums of `weights` (regions with a rate only).
NaN when every region has the same total input ([connectome] weight_normalisation = "region_input")."""
function rate_vs_input_weight(rates, weights)
    input_weight = vec(sum(weights; dims = 2))
    has_rate = isfinite.(rates)
    maximum(input_weight) - minimum(input_weight) < 1e-9 && return NaN
    count(has_rate) > 2 || return NaN
    return cor(rates[has_rate], input_weight[has_rate])
end

"""The simulation settings of a grid point."""
point_settings(global_coupling, conduction_velocity) =
    network_settings_from_config(config; duration_ms = sweep["duration_ms"], global_coupling, conduction_velocity)

"""
Simulate and analyse one trial of a grid point: the network with parameters
`point_params`, starting where the burn-in of `learned` ended (at rest
without plasticity), and noise seed [simulation] seed + trial - 1. Returns
`nothing` if it blew up.
"""
function run_trial(point_params, learned, global_coupling, conduction_velocity, boost, trial)
    settings = point_settings(global_coupling, conduction_velocity)
    mean_rate_E = zeros(number_of_regions(connectome))
    output = simulate_network(point_params, connectome, settings; weights = weights_at[boost], mean_rate_E,
                              start_states = start_states_after(learned),
                              seed = config["simulation"]["seed"] + trial - 1)
    all(isfinite, output) || return nothing
    return (; analyse_recording(output, settings.sampling_rate; options...)..., mean_rate_E)
end

"""
    score_point_bursts!(row, k, trials)

Pool the burst statistics of all the regions of all the `trials` of grid
point `k` (silent regions as a rate of 0, as the network fit does), save
them as `points_dir/Phenotype<k>/` and add their fitness against the MEG,
and each fitness term, to `row`. The fitness is NaN if no region burst.
"""
function score_point_bursts!(row, k, trials)
    pooled(name) = reduce(vcat, [getproperty(trial.burst_stats, name) for trial in trials])
    stats = silent_rows_as_zero_rate((duration = pooled(:duration), power = pooled(:power),
                                      num_bursts = pooled(:num_bursts), interval = pooled(:interval),
                                      collapsed = pooled(:collapsed)))
    point_dir = joinpath(points_dir, "Phenotype$k")
    write_burst_stats(point_dir, stats)
    fitness = NaN
    try
        terms = fitness_terms(meg_data_dir, point_dir; fitness_options...)
        fitness = sum(terms)
        for (name, term) in zip(fitness_options_term_names(), terms)
            row["fitness_$name"] = term
        end
    catch e
        is_no_bursts_error(e) || rethrow()
    end
    row["burst_fitness"] = fitness
    # read by scripts/plot_violins.py like a GA phenotype
    open(joinpath(point_dir, "phenotype$k.json"), "w") do io
        JSON3.write(io, Dict("current_fitness" => isfinite(fitness) ? fitness : PENALTY_FITNESS,
                             "fitness_history" => [isfinite(fitness) ? fitness : PENALTY_FITNESS],
                             "global_coupling" => row["global_coupling"],
                             "conduction_velocity" => row["conduction_velocity"],
                             "homotopic_boost" => row["homotopic_boost"]))
    end
    return row
end

"""
Row of results of a grid point from its trials: the measures of the FC
averaged over trials (as the MEG's is over recordings), and each burst
measure averaged over trials. Saves the averaged matrices. `learned` is what
the plasticity learned (`nothing` when off).
"""
function summarise_grid_point(k, global_coupling, conduction_velocity, boost, trials, learned)
    weights = weights_at[boost]
    row = Dict{String,Any}("point" => k, "global_coupling" => global_coupling,
                           "conduction_velocity" => conduction_velocity, "homotopic_boost" => boost,
                           "blew_up" => any(isnothing, trials))
    row["blew_up"] && return row
    trial_fcs = [trial.fc for trial in trials]
    fc = average_connectivity(trial_fcs)
    JLD2.jldsave(sweep_path(sweep_dir, :data, "point_G$(global_coupling)_v$(conduction_velocity)$(boost_suffix(boost)).jld2");
                 fc = Dict(string(k) => v for (k, v) in pairs(fc)), global_coupling, conduction_velocity,
                 homotopic_boost = boost,
                 trial_aecs = [trial_fc.aec for trial_fc in trial_fcs],
                 trial_coherences = [trial_fc.coherence for trial_fc in trial_fcs],
                 (learned === nothing ? (;) : (; learned_parameter = string(learned.name), learned_values = learned.values,
                                               learned_history = learned.history,
                                               target_rate_E = learned.target_rate))...)
    region_rates_hz = 1000 .* mean([trial.mean_rate_E for trial in trials])
    row["mean_rE_hz"], row["rE_spread_hz"] = mean(region_rates_hz), std(region_rates_hz)
    if learned !== nothing
        name = learned.name
        row["min_$name"], row["max_$name"] = extrema(learned.values)
        row["mean_$name"] = mean(learned.values)
        row["$(name)_drift"] = remaining_drift(learned)
        any(trial -> left_working_point(trial.mean_rate_E, learned), trials) &&
            println("  G $global_coupling, $conduction_velocity m/s: WARNING, with the learned values frozen the rates ",
                    "did not stay at the target (mean rE $(round(row["mean_rE_hz"]; digits = 1)) Hz)")
    end
    merge!(row, compare_with_meg(fc, meg_fc, weights), compare_with_recordings(fc, meg_recordings.fcs))
    for measure in fc_measures
        row["mean_$measure"] = mean(upper_triangle(fc[measure]))
        length(trials) > 1 &&
            (row["$(measure)_between_trials"] = similarity_between_trials([f[measure] for f in trial_fcs]))
    end
    if first(trials).burst_stats !== nothing
        trial_mean(measure) = finite_mean([measure(trial.burst_stats) for trial in trials])
        row["mean_burst_duration_ms"] = trial_mean(stats -> finite_mean(stats.duration))
        row["mean_burst_rate_per_s"] = trial_mean(stats -> finite_mean(stats.num_bursts))
        row["mean_burst_amplitude"] = trial_mean(stats -> finite_mean(stats.power))
        row["silent_regions"] = trial_mean(stats -> count_silent_regions(stats.num_bursts))
        row["rate_vs_input_weight"] = trial_mean(stats -> rate_vs_input_weight(stats.num_bursts, weights))
        row["mean_burst_coincidence_ratio"] = finite_mean(upper_triangle(fc.burst_coincidence_ratio))
        score_point_bursts!(row, k, trials)
    end
    return row
end

# with plasticity, first learn each point's regional values (without it, this
# returns the same parameters for every point at once)
if plasticity.enabled
    if plasticity.target_rate === nothing       # the same uncoupled rate for every point
        target_rate = uncoupled_excitatory_rate(base_params, point_settings(0.0, Inf))
        plasticity = HomeostaticPlasticity(; plasticity.enabled, plasticity.rule, plasticity.learning_rate,
                                          plasticity.burn_in_ms, target_rate)
    end
    println("Plasticity: learning $(PLASTICITY_RULES[plasticity.rule].parameter) for each point ($(plasticity.burn_in_ms / 1000) s burn-in, ",
            "target rE $(round(1000 * plasticity.target_rate; digits = 2)) Hz)")
end
point_params, point_learned = Vector{Any}(undef, length(grid)), Vector{Any}(undef, length(grid))
Threads.@threads :dynamic for k in eachindex(grid)
    point_params[k], point_learned[k] = apply_homeostatic_plasticity(
        params, base_params, connectome, point_settings(grid[k][1:2]...), plasticity;
        weights = weights_at[grid[k][3]], seed = config["simulation"]["seed"])
end
for (k, (g, v, boost)) in enumerate(grid)
    point_learned[k] === nothing || println("  G $g, $v m/s, homotopic boost $boost: ", describe_learned_parameter(point_learned[k]))
end

num_trials = sweep["num_trials"]
runs = [(k, trial) for trial in 1:num_trials for k in eachindex(grid)]
trial_results = Matrix{Any}(undef, num_trials, length(grid))
progress = Progress(length(runs); desc = "Sweep ")
# one network run per thread (the threaded steps inside a run share the same threads)
Threads.@threads :dynamic for (k, trial) in runs
    trial_results[trial, k] = run_trial(point_params[k], point_learned[k], grid[k]..., trial)
    next!(progress)
end
rows = [summarise_grid_point(k, grid[k]..., trial_results[:, k], point_learned[k]) for k in eachindex(grid)]

write_sweep_results(joinpath(sweep_dir, "sweep_results.csv"), rows)
draw_sweep_maps(sweep_dir, rows; couplings, velocities, boosts, measure = shown_measure,
                recording_names = meg_recordings.names)
for boost in boosts
    plot_sweep_fc(sweep_dir, weights_at[boost]; meg = meg_shown, measure = shown_measure, homotopic_boost = boost,
                  suffix = boost_suffix(boost))
end

summary = sweep_meg_summary(rows, unique([shown_measure; fc_measures...]), meg_recordings; several_boosts = length(boosts) > 1)
pushfirst!(summary, "Parameters from $phenotype_file, weight normalisation $(config["connectome"]["weight_normalisation"])")
if any(r -> isfinite(get(r, "burst_fitness", NaN)), rows)
    scored = filter(r -> isfinite(get(r, "burst_fitness", NaN)), rows)
    sort!(scored; by = r -> r["burst_fitness"])
    best = scored[1:min(6, length(scored))]
    push!(summary, "Best fits to the MEG burst statistics:")
    for r in best
        push!(summary, "  point $(r["point"]): $(describe_sweep_point(r; several_boosts = length(boosts) > 1)), " *
                       "fitness $(round(r["burst_fitness"]; digits = 3)), " *
                       "silent regions $(round(get(r, "silent_regions", NaN); digits = 1))")
    end
    try
        plot_generation_violins(sweep_path(sweep_dir, :bursts, "violins_best.png"), points_dir,
                                [r["point"] for r in best], meg_data_dir;
                                fitness = [r["burst_fitness"] for r in best],
                                names = ["G $(r["global_coupling"])\nv $(r["conduction_velocity"])" *
                                         (length(boosts) > 1 ? "\nh $(r["homotopic_boost"])" : "") for r in best],
                                figure_title = "Sweep: best points (all regions pooled) vs the MEG")
    catch e
        println("Violin plot FAILED: $(sprint(showerror, e))")
    end
elseif sweep["bursts"]
    push!(summary, "No grid point had bursts that could be scored against the MEG.")
end
foreach(println, summary)
write(joinpath(sweep_dir, "summary.txt"), join(summary, "\n") * "\n")
println("Saved to $sweep_dir")
