# Fit the model with ABC-SMC (approximate Bayesian computation with
# sequential Monte Carlo): a cloud of parameter sets that all fit the MEG
# burst statistics acceptably, instead of the GA's single best one. Settings
# in [abc] of config/ga (abc.toml); output in ABC_data/. Uses the same
# trials, HMM, fitness and early stopping as the GA. See docs/src/abc.md.
#
#   julia -t auto programs/abc.jl [GEN] [--section.key=value ...]
#
# Rerunning the same command carries on: from the last finished generation,
# and inside an unfinished one from its last finished batch. To go back to
# an earlier generation, give it: abc.jl GEN reruns generation GEN from the
# population of generation GEN - 1.
#
# e.g. abc.jl --abc.n_particles=200 --abc.out_dir=ABC_rec1 --fitness.recording=1

const LOG_NAME = "abc_log.txt"
include(joinpath(@__DIR__, "..", "src", "setup", "init.jl"))

args = script_args()
restart_gen = isempty(args) ? nothing : parse(Int, args[1])
abc_settings = abc_settings_from_config(cfg; project_root)
mkpath(abc_settings.out_dir)
log_info("Config saved to " * save_config_used(cfg, abc_settings.out_dir))
final_population = run_abc!(abc_settings; restart_gen)
