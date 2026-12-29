# Scripts

`ga NAME` runs any of these, `ga help NAME` prints how to use it, and `ga list` shows
them all with a line on each. Their settings come from `config/ga` (or `config/network` for the
network scripts), and they accept the same `--section.key=value` overrides. Examples you
can copy are in [Command examples](@ref).

## Programs

| command | what it does |
|---|---|
| `ga main` | run the GA from a random population |
| `ga main GEN` | carry on the GA from its generation GEN (`latest`: the last finished one) |
| `ga per_recording` | one GA per MEG recording, side by side |
| `ga cmaes` | fit with CMA-ES instead of the GA (resumable); see [CMA-ES: a second optimiser](@ref) |
| `ga search` | find a node without a GA: screen, sweep, then CMA-ES; or only CMA-ES from a given node (resumable); see [From nothing to a node: `search.jl`](@ref) |
| `ga sweep` | parameter sweep with no selection (resumable) |
| `ga network_single [GEN]` | one run of the 78-region network |
| `ga network_fit [GEN]` | fit the network to the MEG burst statistics; see [78-region network](@ref) |
| `ga fc_fit [GEN]` | fit the network's functional connectivity |

## MEG data (`scripts/meg/`)

| command | what it does |
|---|---|
| `ga compare_burst_methods [PATH]` | bursts of the same MEG files (or of a phenotype JSON) with the HMM and with the threshold method, side by side; see [Threshold burst method](@ref) |
| `ga threshold_levels [DATA_DIR]` | the threshold method on the MEG and on noise with the same spectrum, at the 75th to 95th percentile: separation from noise, repeatability and number of bursts |
| `ga make_meg_reference [DATA_DIR]` | recompute the MEG burst statistics (`meg_data/real_data_*.txt`) with the same burst method as the model (`--bursts.method=threshold`: into `meg_data/threshold/`). Reads every `.mat`/`.jld2` file in `DATA_DIR` (default `meg_data/raw_data`). Sampling rate and variable name come from `[meg]` in `config/ga/bursts.toml`. |
| `ga convert_meg_to_jld2` | convert the MEG `.mat` files in `meg_data/raw_data` to `.jld2`, which loads faster |
| `ga meg_functional_connectivity DATA_DIR` | MEG functional connectivity (beta AEC and burst coincidence), averaged over files, for comparison with the network |
| `ga duration_vs_rate [MEG_DIR]` | whether burst duration and rate say the same thing in the MEG: their correlation, how fixed duration × rate is, and whether what is left repeats between recordings (numpy) |
| `ga power_spectra PHENOTYPE [DATA_DIR]` | the power spectrum of a phenotype over the MEG regions' (all, and those with long bursts), and how wide their beta peaks are |
| `ga burst_regions [MEG_DIR]` | which regions have long bursts in each recording, whether they are neighbours and the same on both sides, with a brain map (numpy, matplotlib) |
| `ga check_meg_region_order [DATA_DIR]` | which order the recordings' 78 AAL regions are in: similarity against distance, homotopic AEC and the alpha and beta maps, scored for each plausible order |

## Looking at a run (`scripts/runs/`)

| command | what it does |
|---|---|
| `ga generation_report GEN [N_TOP]` | print a generation's report again and redraw its violin plot |
| `ga fitness_of_phenotype GEN PHENOTYPE` | print the fitness of one evaluated phenotype |
| `ga plot_local_node [WHERE] [SECONDS] [SEED]` | time series of one local node for a fitted phenotype: output signal, its beta band, rE, rI, vE/vI, conductances gEE/gEI/gIE/gII, noise inputs. WHERE = run folder (best of its latest generation; default `GA_data_pooled`), `Gen<g>` folder or `phenotype<i>.json`. Saves a PNG and a CSV of every variable next to the phenotype |
| `ga population_diversity GEN [N_TOP]` | how spread out a saved generation and its best phenotypes are (gene distances), to choose `[diversity] elite_min_distance` |
| `ga gene_edges GEN [N_TOP]` | where the best phenotypes sit within each parameter's bounds (values, genes, spread), flagging parameters pressed against a bound: candidates for a wider range |
| `ga send_test_email` | send one test email with the `[email]` settings, to check the SMTP login before a long run |
| `ga rescore_phenotypes FILE.json ...` | score saved phenotypes again on the same fresh trials, to compare runs fairly |
| `ga compare_optimisers` | GA vs CMA-ES progress against computing time (numpy, matplotlib) |
| `ga score_meg_recordings [RUN]` | each MEG recording scored against the other recordings as if it were a model, next to the run's best phenotype: how good a fitness a real person gets (numpy, matplotlib) |
| `ga plot_violins GEN` | violin plots by hand (numpy, matplotlib); see `--help` |
| `ga plot_fitness [RUN ...] [UP_TO_GEN]` | fitness by generation: best, ranks 2-5, best so far, population band, per-term panels (numpy, matplotlib); see `--help` |
| `ga param_associations Sweep_data` | how each parameter affects the burst statistics (numpy, pandas, scipy, matplotlib, scikit-learn) |
| `ga param_interactions SWEEP` | which parameters and pairs of them drive the bursts, and what two of them can reach (numpy, pandas, matplotlib, scikit-learn) |

## Dynamics of a fitted phenotype

| command | what it does |
|---|---|
| `julia --project=dynamics -t auto dynamics/analyse_drive_plane.jl FILE.json` | steady states, eigenvalues, Hopf/fold curves and attractors over the (η_0E, η_0I) drive plane, with the noise and HMM bursts on top; see [Drive plane: bifurcations and noise](@ref) |
| `julia --project=dynamics dynamics/test_dynamics.jl` | tests for that analysis |

## Network (`scripts/network/`)

| command | what it does |
|---|---|
| `ga download_connectome` | download the structural connectome once, into `data/connectome/` |
| `ga network_sweep` | sweep global coupling × conduction velocity (× homotopic boost) |
| `ga node_differences` | FC at one coupling and velocity with slightly different regions |
| `ga regional_parameter_check` | which parameters can differ between regions without losing the FC |
| `ga synchrony_check [MEG_DIR]` | does the network lock into one rhythm? Phase and amplitude synchrony of the model at each coupling, and of the MEG |
| `ga redraw_sweep [SWEEP_DIR \| all]` | score a finished sweep against each MEG recording and draw it again, and put older sweeps in the current folder layout (default: the latest) |
