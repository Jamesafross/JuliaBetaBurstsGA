# Score and draw a finished network sweep again, without running it again.
#
#   bfit redraw_sweep [SWEEP_DIR ... | all] [--analysis.fc_measure=aec]
#
# SWEEP_DIR is a Network_data/sweep_<timestamp> folder (default: the latest;
# "all": every one). scripts/network/network_sweep.jl does all this itself at the end;
# this is for older sweeps, for a new MEG connectivity file, or to see
# another FC measure in the figures.
#
# From the saved matrices (data/point_*.jld2) it computes each point's match
# with the MEG again, for the average and for each recording, and adds them to
# sweep_results.csv. Then it draws maps/ and fc/ and writes the best
# matches to meg_match.txt (the sweep's own summary.txt stays as it is).
# Without the matrices only the maps of what is in sweep_results.csv are drawn.
#
# A sweep from before the subfolders is put in the layout described in
# scripts/network/network_sweep.jl. Its maps with one measure each are deleted once
# the new ones are drawn; their values are in sweep_results.csv.

include(joinpath(@__DIR__, "..", "..", "src", "setup", "init_network.jl"))

"""Tidy, score and draw the sweep in `sweep_dir`."""
function redraw_sweep(sweep_dir::AbstractString)
    println("$sweep_dir:")
    results_path = joinpath(sweep_dir, "sweep_results.csv")
    if !all(isfile, (results_path, joinpath(sweep_dir, "network.toml")))
        println("  skipped: no sweep_results.csv or network.toml (still running, or stopped early)")
        return
    end
    # the connectome and MEG FC the sweep used
    config = load_network_config(joinpath(sweep_dir, "network.toml"); use_local = false,
                                 args = filter(startswith("--analysis.fc_measure="), ARGS))
    measure = Symbol(config["analysis"]["fc_measure"])
    couplings, velocities = config["sweep"]["global_coupling"], config["sweep"]["conduction_velocity"]
    boosts = config["sweep"]["homotopic_boost"]
    isempty(boosts) && (boosts = [config["connectome"]["homotopic_boost"]])
    several_boosts = length(boosts) > 1
    weights_at = Dict(boost => last(load_network_connectome(config; homotopic_boost = boost)) for boost in boosts)

    move_to_sweep_folders(sweep_dir)
    settings_file = joinpath(sweep_dir, SWEEP_FOLDERS.bursts, "config_latest.toml")
    burst_settings = isfile(settings_file) ? get(TOML.parsefile(settings_file), "bursts", Dict()) : Dict()
    meg_path = project_path(config["analysis"]["meg_fc"])
    meg_fc = load_meg_connectivity(meg_path, config["analysis"]; burst_method = Symbol(get(burst_settings, "method", "hmm")))
    meg_fc === nothing && println("  no MEG connectivity at $meg_path: not scored against the MEG")
    recordings = meg_fc === nothing ? (; names = String[], fcs = Dict{Symbol,Matrix{Float64}}[]) :
                 load_meg_recordings(meg_path, keys(meg_fc))

    rows = read_sweep_results(results_path)
    point_files = sweep_point_files(sweep_dir)
    if isempty(point_files)
        println("  no point_*.jld2 matrices here: not scored against each recording, FC matrices not drawn ",
                "(for a sweep on the cloud VM, `cloud/gcp.sh pull` copies them; then run this again)")
    else
        for file in point_files
            point = JLD2.load(file)
            boost = get(point, "homotopic_boost", first(boosts))
            k = findfirst(row -> row["global_coupling"] == point["global_coupling"] &&
                                 row["conduction_velocity"] == point["conduction_velocity"] &&
                                 get(row, "homotopic_boost", boost) == boost, rows)
            k === nothing && continue
            fc = NamedTuple(Symbol(name) => matrix for (name, matrix) in point["fc"])
            merge!(rows[k], compare_with_meg(fc, meg_fc, weights_at[boost]), compare_with_recordings(fc, recordings.fcs))
        end
        write_sweep_results(results_path, rows)
        for boost in boosts
            # (points from before the homotopic boost do not have it saved)
            plot_sweep_fc(sweep_dir, weights_at[boost]; meg = meg_fc === nothing ? nothing : meg_matrix(meg_fc, measure),
                          measure, homotopic_boost = several_boosts ? boost : nothing,
                          suffix = several_boosts ? "_h$boost" : "")
        end
    end
    draw_sweep_maps(sweep_dir, rows; couplings, velocities, boosts, measure, recording_names = recordings.names)
    lines = sweep_meg_summary(rows, unique([measure; :aec; :coherence; :imaginary_coherence]), recordings; several_boosts)
    foreach(line -> println("  ", line), lines)
    isempty(lines) || write(joinpath(sweep_dir, "meg_match.txt"), join(lines, "\n") * "\n")
    removed = remove_old_sweep_maps(sweep_dir, unique(name for row in rows for name in keys(row)))
    removed > 0 && println("  replaced $removed single-measure maps by the figures in maps/")
    isempty(point_files) || touch(joinpath(sweep_dir, TIDIED_MARKER))
    return
end

given = filter(arg -> !startswith(arg, "--"), ARGS)
sweep_dirs = if isempty(given) || given == ["all"]
    names = isdir(network_data_dir) ? filter(startswith("sweep_"), readdir(network_data_dir)) : String[]
    isempty(names) && error("no sweep_* folder in $network_data_dir: run scripts/network/network_sweep.jl first")
    joinpath.(network_data_dir, isempty(given) ? names[end:end] : names)      # the names sort by time
else
    project_path.(given)
end
foreach(redraw_sweep, sweep_dirs)
