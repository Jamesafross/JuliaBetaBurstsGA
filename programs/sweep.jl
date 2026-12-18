# Parameter sweep: evaluate many phenotypes sampled across the parameter
# bounds (Latin hypercube by default) with no selection, to see how each
# parameter affects the burst statistics. Settings are in [sweep] of
# config/ga; output goes to Sweep_data/ in the same layout as a GA
# generation. Rerun the same command to resume a stopped sweep.
#
#   julia -t auto programs/sweep.jl [--sweep.key=value ...]
#
# e.g. sweep.jl --sweep.n_samples=500 --sweep.num_trials=5
# Then:  python scripts/param_associations.py Sweep_data

const LOG_NAME = "sweep_log.txt"
include(joinpath(@__DIR__, "..", "src", "setup", "init.jl"))

sweep_settings = sweep_settings_from_config(cfg; project_root)
mkpath(sweep_settings.out_dir)
log_info("Config saved to " * save_config_used(cfg, sweep_settings.out_dir))
run_sweep!(sweep_settings)
