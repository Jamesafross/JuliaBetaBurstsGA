# Draw the FC matrices of a finished network sweep, without running it again.
#
#   ./run scripts/plot_sweep_fc.jl [SWEEP_DIR]
#
# SWEEP_DIR is a Network_data/sweep_<timestamp> folder (default: the latest).
# scripts/network_sweep.jl draws the same figures itself at the end; this is
# for older sweeps.
#
# Writes to SWEEP_DIR:
#   fc_matrices.png             beta AEC at every coupling (columns) and velocity
#                               (rows), all on one colour scale, next to the
#                               structure and the MEG AEC (if there is one)
#   fc_matrices_own_scale.png   the same, each matrix on its own colour scale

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
config = load_network_config(joinpath(sweep_dir, "network.toml"); use_local = false)
_, weights = load_network_connectome(config)
meg_fc = load_meg_connectivity(project_path(config["analysis"]["meg_fc"]), config["analysis"])
figures = plot_sweep_fc(sweep_dir, weights; meg = meg_fc === nothing ? nothing : meg_fc[:aec])
isempty(figures) ? println("No FC matrices in $sweep_dir (did every point blow up?)") : foreach(path -> println("Saved $path"), figures)
