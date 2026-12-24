# Draw the FC matrices of a finished network sweep, without running it again.
#
#   ./run scripts/plot_sweep_fc.jl [SWEEP_DIR] [--analysis.fc_measure=aec]
#
# SWEEP_DIR is a Network_data/sweep_<timestamp> folder (default: the latest).
# scripts/network_sweep.jl draws the same figures itself at the end; this is
# for older sweeps.
#
# Writes to SWEEP_DIR:
#   fc_matrices.png             the FC at every coupling (columns) and velocity
#                               (rows), all on one colour scale, next to the
#                               structure and the MEG's (if there is one)
#   fc_matrices_own_scale.png   the same, each matrix on its own colour scale
# with _h<boost> in the names if the sweep had several homotopic boosts. The FC
# is [analysis] fc_measure; sweeps from before the coherence was added only have the AEC.

include(joinpath(@__DIR__, "..", "src", "setup", "init_network.jl"))

given = filter(arg -> !startswith(arg, "--"), ARGS)
sweep_dir = if isempty(given)
    sweeps = isdir(network_data_dir) ? filter(startswith("sweep_"), readdir(network_data_dir)) : String[]
    isempty(sweeps) && error("no sweep_* folder in $network_data_dir: run scripts/network_sweep.jl first")
    joinpath(network_data_dir, last(sweeps))      # the names sort by time
else
    project_path(only(given))
end
isfile(joinpath(sweep_dir, "network.toml")) || error("$sweep_dir is not a sweep folder (no network.toml)")

# the connectome and MEG FC the sweep used
config = load_network_config(joinpath(sweep_dir, "network.toml"); use_local = false,
                             args = filter(startswith("--analysis.fc_measure="), ARGS))
measure = Symbol(config["analysis"]["fc_measure"])
meg_fc = load_meg_connectivity(project_path(config["analysis"]["meg_fc"]), config["analysis"])
meg = meg_matrix(meg_fc, measure)
boosts = config["sweep"]["homotopic_boost"]
figures = if length(boosts) > 1
    reduce(vcat, [plot_sweep_fc(sweep_dir, last(load_network_connectome(config; homotopic_boost)); meg, measure,
                                homotopic_boost, suffix = "_h$homotopic_boost") for homotopic_boost in boosts])
else
    homotopic_boost = isempty(boosts) ? config["connectome"]["homotopic_boost"] : only(boosts)
    plot_sweep_fc(sweep_dir, last(load_network_connectome(config; homotopic_boost)); meg, measure)
end
isempty(figures) ? println("No FC matrices in $sweep_dir (did every point blow up?)") : foreach(path -> println("Saved $path"), figures)
