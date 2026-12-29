# Scripts

Run them from the repository root. Each one's settings come from
`config/ga` (or `config/network` for the network scripts), and they accept
the same `--section.key=value` overrides. Examples you can copy are in
[Command examples](@ref).

## Entry points

| command | what it does |
|---|---|
| `julia -t auto programs/main.jl` | run the GA from a random population |
| `julia -t auto programs/restart.jl GEN` | restart from `GA_data/generations/Gen<GEN-1>` |
| `julia -t auto programs/cmaes.jl [GEN]` | fit with CMA-ES instead of the GA (resumable); see [CMA-ES: a second optimiser](@ref) |
| `julia -t auto programs/search.jl` | find a node without a GA: screen, sweep, then CMA-ES; or only CMA-ES from a given node (resumable); see [From nothing to a node: `search.jl`](@ref) |
| `julia -t auto programs/abc.jl [GEN]` | ABC-SMC: a weighted cloud of parameter sets that all fit acceptably (resumable); see [ABC-SMC: a cloud of parameter sets that fit](@ref) |
| `julia -t auto programs/sweep.jl` | parameter sweep with no selection (resumable) |
| `julia -t auto programs/network.jl` | one run of the 78-region network |

## MEG data

| command | what it does |
|---|---|
| `scripts/compare_burst_methods.jl [PATH]` | bursts of the same MEG files (or of a phenotype JSON) with the HMM and with the threshold method, side by side; see [Threshold burst method](@ref) |
| `scripts/threshold_levels.jl [DATA_DIR]` | the threshold method on the MEG and on noise with the same spectrum, at the 75th to 95th percentile: separation from noise, repeatability and number of bursts |
| `scripts/make_meg_reference.jl [DATA_DIR]` | recompute the MEG burst statistics (`meg_data/real_data_*.txt`) with the same burst method as the model (`--bursts.method=threshold`: into `meg_data/threshold/`). Reads every `.mat`/`.jld2` file in `DATA_DIR` (default `meg_data/raw_data`). Sampling rate and variable name come from `[meg]` in `config/ga/bursts.toml`. |
| `scripts/convert_meg_to_jld2.jl` | convert the MEG `.mat` files in `meg_data/raw_data` to `.jld2`, which loads faster |
| `scripts/meg_functional_connectivity.jl DATA_DIR` | MEG functional connectivity (beta AEC and burst coincidence), averaged over files, for comparison with the network |
| `python scripts/duration_vs_rate.py [MEG_DIR]` | whether burst duration and rate say the same thing in the MEG: their correlation, how fixed duration × rate is, and whether what is left repeats between recordings (numpy) |
| `scripts/power_spectra.jl PHENOTYPE [DATA_DIR]` | the power spectrum of a phenotype over the MEG regions' (all, and those with long bursts), and how wide their beta peaks are |
| `python scripts/burst_regions.py [MEG_DIR]` | which regions have long bursts in each recording, whether they are neighbours and the same on both sides, with a brain map (numpy, matplotlib) |
| `scripts/check_meg_region_order.jl [DATA_DIR]` | which order the recordings' 78 AAL regions are in: similarity against distance, homotopic AEC and the alpha and beta maps, scored for each plausible order |

## Looking at a run

| command | what it does |
|---|---|
| `scripts/generation_report.jl GEN [N_TOP]` | print a generation's report again and redraw its violin plot |
| `scripts/fitness_of_phenotype.jl GEN PHENOTYPE` | print the fitness of one evaluated phenotype |
| `scripts/plot_local_node.jl [WHERE] [SECONDS] [SEED]` | time series of one local node for a fitted phenotype: output signal, its beta band, rE, rI, vE/vI, conductances gEE/gEI/gIE/gII, noise inputs. WHERE = run folder (best of its latest generation; default `GA_data_pooled`), `Gen<g>` folder or `phenotype<i>.json`. Saves a PNG and a CSV of every variable next to the phenotype |
| `scripts/population_diversity.jl GEN [N_TOP]` | how spread out a saved generation and its best phenotypes are (gene distances), to choose `[diversity] elite_min_distance` |
| `scripts/gene_edges.jl GEN [N_TOP]` | where the best phenotypes sit within each parameter's bounds (values, genes, spread), flagging parameters pressed against a bound: candidates for a wider range |
| `scripts/send_test_email.jl` | send one test email with the `[email]` settings, to check the SMTP login before a long run |
| `scripts/rescore_phenotypes.jl FILE.json ...` | score saved phenotypes again on the same fresh trials, to compare runs fairly |
| `python scripts/compare_optimisers.py` | GA vs CMA-ES progress against computing time (numpy, matplotlib) |
| `python scripts/score_meg_recordings.py [RUN]` | each MEG recording scored against the other recordings as if it were a model, next to the run's best phenotype: how good a fitness a real person gets (numpy, matplotlib) |
| `python scripts/plot_violins.py GEN` | violin plots by hand (numpy, matplotlib); see `--help` |
| `python scripts/plot_abc.py [RUN] [GEN]` | ABC-SMC plots: posterior per parameter, one fitness term against another, epsilon and acceptance (numpy, matplotlib); see `--help` |
| `python scripts/plot_fitness.py [RUN ...] [UP_TO_GEN]` | fitness by generation: best, ranks 2-5, best so far, population band, per-term panels (numpy, matplotlib); see `--help` |
| `python scripts/plot_pareto_front.py [RUN] [GEN]` | Pareto front of an `[ga] mode = "nsga2"` run, one panel per pair of fitness terms; `--gens 5,20,40` overlays generations (numpy, matplotlib) |
| `python scripts/param_associations.py Sweep_data` | how each parameter affects the burst statistics (numpy, pandas, scipy, matplotlib, scikit-learn) |
| `python3 scripts/param_interactions.py SWEEP` | which parameters and pairs of them drive the bursts, and what two of them can reach (numpy, pandas, matplotlib, scikit-learn) |

## Dynamics of a fitted phenotype

| command | what it does |
|---|---|
| `julia --project=dynamics -t auto dynamics/analyse_drive_plane.jl FILE.json` | steady states, eigenvalues, Hopf/fold curves and attractors over the (η_0E, η_0I) drive plane, with the noise and HMM bursts on top; see [Drive plane: bifurcations and noise](@ref) |
| `julia --project=dynamics dynamics/test_dynamics.jl` | tests for that analysis |

## Network

| command | what it does |
|---|---|
| `scripts/download_connectome.jl` | download the structural connectome once, into `data/connectome/` |
| `scripts/network_sweep.jl` | sweep global coupling × conduction velocity (× homotopic boost) |
| `scripts/node_differences.jl` | FC at one coupling and velocity with slightly different regions |
| `scripts/regional_parameter_check.jl` | which parameters can differ between regions without losing the FC |
| `scripts/synchrony_check.jl [MEG_DIR]` | does the network lock into one rhythm? Phase and amplitude synchrony of the model at each coupling, and of the MEG |
| `scripts/redraw_sweep.jl [SWEEP_DIR \| all]` | score a finished sweep against each MEG recording and draw it again, and put older sweeps in the current folder layout (default: the latest) |

## Other

| command | what it does |
|---|---|

All Julia scripts are run as `julia -t auto scripts/<name>.jl` (or `julia scripts/<name>.jl` with `JULIA_NUM_THREADS=auto` set).
