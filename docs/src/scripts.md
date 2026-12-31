# Scripts

`bfit NAME` runs any of these, `bfit help NAME` prints how to use it, and `bfit list` shows
them all with a line on each. Their settings come from `config/ga` (or `config/network` for the
network scripts), and they accept the same `--section.key=value` overrides. Examples you
can copy are in [Command examples](@ref).

## Programs

| command | what it does |
|---|---|
| `bfit main` | run the GA from a random population |
| `bfit main GEN` | carry on the GA from its generation GEN (`latest`: the last finished one) |
| `bfit per_recording` | one GA per MEG recording, side by side |
| `bfit cmaes` | fit with CMA-ES instead of the GA (resumable); see [CMA-ES: a second optimiser](@ref) |
| `bfit search` | find a node without a GA: screen, sweep, then CMA-ES; or only CMA-ES from a given node (resumable); see [From nothing to a node: `search.jl`](@ref) |
| `bfit sweep` | parameter sweep with no selection (resumable) |
| `bfit network_single [GEN]` | one run of the 78-region network |
| `bfit network_fit [GEN]` | fit the network to the MEG burst statistics; see [78-region network](@ref) |
| `bfit fc_fit [GEN]` | fit the network's functional connectivity |

## MEG data (`scripts/meg/`)

| command | what it does |
|---|---|
| `bfit compare_burst_methods [PATH]` | bursts of the same MEG files (or of a phenotype JSON) with the HMM and with the threshold method, side by side; see [Threshold burst method](@ref) |
| `bfit threshold_levels [DATA_DIR]` | the threshold method on the MEG and on noise with the same spectrum, at the 75th to 95th percentile: separation from noise, repeatability and number of bursts |
| `bfit hcp_meg SUBJECT ... \| all [--download]` | HCP resting MEG to recordings of 78 AAL regions like those in `meg_data/raw_data`, one file per run in `meg_data/hcp` (numpy, scipy); see [More people: HCP MEG](@ref) |
| `bfit dusseldorf_meg PATIENT ... \| all` | resting MEG of Parkinson's patients OFF and ON medication to 78 AAL regions, with their STN, in `meg_data/dusseldorf` (numpy, scipy, mne); see [Parkinson's patients: Düsseldorf MEG](@ref) |
| `bfit compare_recordings [NEW_DIR] [OLD_DIR]` | spectra, burst statistics and alpha/beta maps of two folders of recordings side by side (default `meg_data/hcp` and `meg_data/raw_data`) |
| `bfit make_meg_reference [DATA_DIR]` | recompute the MEG burst statistics (`meg_data/threshold/real_data_*.txt`) with the same burst method as the model (`--bursts.method=hmm`: into `meg_data/`). Reads every `.mat`/`.jld2` file in `DATA_DIR` (default `meg_data/raw_data`). Sampling rate and variable name come from `[meg]` in `config/ga/bursts.toml`. |
| `bfit convert_meg_to_jld2` | convert the MEG `.mat` files in `meg_data/raw_data` to `.jld2`, which loads faster |
| `bfit meg_functional_connectivity DATA_DIR` | MEG functional connectivity (beta AEC and burst coincidence), averaged over files, for comparison with the network |
| `bfit duration_vs_rate [MEG_DIR]` | whether burst duration and rate say the same thing in the MEG: their correlation, how fixed duration × rate is, and whether what is left repeats between recordings (numpy) |
| `bfit power_spectra PHENOTYPE [DATA_DIR]` | the power spectrum of a phenotype over the MEG regions' (all, and those with long bursts), and how wide their beta peaks are |
| `bfit burst_regions [MEG_DIR]` | which regions have long bursts in each recording, whether they are neighbours and the same on both sides, with a brain map (numpy, matplotlib) |
| `bfit burst_stability [PARTS] [DATA_DIR]` | whether a recording's long bursts are there throughout or come and go: burst statistics, envelope similarity and occipital alpha/theta for each third |
| `bfit stn_recordings` | download the open London recordings of Parkinson's patients and save STN and motor cortex ON and OFF medication, for `basal_ganglia_fit` (numpy, scipy) |
| `bfit beta_company DATA_DIR [SAMPLING_RATE]` | whether the rest of the spectrum rises and falls with beta, and whether beta's frequency moves with it: tells a gate on all of the input from something that acts on beta alone. Measured twice, the second time away from alpha (beta 17-30 Hz, low 3-6 Hz). Table and CSV in `meg_data/subjects/` |
| `bfit subject_bursts DATA_DIR [SAMPLING_RATE]` | whether bursts and the beta envelope's timescale differ between people: every subject in a folder (one file each, 250 Hz by default) measured like the MEG in `meg_data/raw_data`, whole and in halves. Table, CSV and figure in `meg_data/subjects/` |
| `bfit subject_groups [N_GROUPS] [SUBJECTS]` | the people measured by `subject_bursts` in groups with short to long bursts (`meg_data/groups/`), as the target of a fit with a gate per group (`--fitness.reference=groups`); see [Slow gate on the noise](@ref) |
| `bfit check_meg_region_order [DATA_DIR]` | which order the recordings' 78 AAL regions are in: similarity against distance, homotopic AEC and the alpha and beta maps, scored for each plausible order |

### More people: HCP MEG

About 95 people of the HCP Young Adult study have three resting MEG runs of about 6 minutes. With access to
`s3://hcp-openaccess` set up in `aws configure`:

    bfit hcp_meg 105923 --download       # one person
    bfit compare_recordings              # next to the recordings we have
    bfit bg hcp_meg all --download       # everybody in hcp_meg_subjects.txt; bfit log follows it

The recipe is that of the recordings we have (Seedat et al. 2020), written in `scripts/shared/beamform_aal.py`,
which knows nothing about the HCP and can be used for other data. `bfit help hcp_meg` has the details and options.

Each run is a recording of its own, because the head is somewhere else in the helmet each time and the existing
recordings are about as long. Runs of one person are **not** independent: a statistic across people should
take one value per person.

What still differs from the recordings we have:

- the scanner (248 magnetometers, not 275 gradiometers), so noise and leakage differ;
- the runs are cut wherever there was an artefact, and the stretches put end to end (`runs.csv` says how often);
- the paper doesn't say how voxels are scaled before a region's sum, so signals have unit variance here. Burst
  detection scales every signal by itself, so this doesn't matter for the fits.

### Parkinson's patients: Düsseldorf MEG

Twenty patients were recorded at rest OFF and ON medication, about 10 minutes each, with whole-head MEG and the STN at the same time (open data,
OpenNeuro ds004998). Nineteen have what the beamformer needs.

    python3 -m pip install mne
    bfit dusseldorf_meg 2IU8mi           # one patient, about 3 GB of download, none of it kept
    bfit bg dusseldorf_meg all           # all of them, about 61 GB; bfit log follows it

Only the rest is downloaded. `bfit help dusseldorf_meg` says what is done to it and what is saved. Two ways to use it:

    bfit compare_recordings meg_data/dusseldorf/off meg_data/dusseldorf/on --meg.sampling_rate=250
    bfit basal_ganglia_fit meg_data/dusseldorf/stn

Keep in mind:

- compare OFF with ON within a patient. The patients differ from the healthy recordings in age and scanner, and were recorded one day after surgery;
- ON was always recorded after OFF, so medication can't be told from time;
- "beta motor" of `compare_recordings` is near 0 here. It takes beta as a share of all power, and in these patients the front of the head has
  much power without a peak, up to high frequencies. Beta's *peak above that background* is highest around the sensorimotor cortex (z of 5.4 OFF and 6.3 ON
  for the mean map of the 19). In AbzsOg, jyC0j3, FIyfdR and gNX5yb it isn't: leave them out of region maps.

## Looking at a run (`scripts/runs/`)

| command | what it does |
|---|---|
| `bfit generation_report GEN [N_TOP]` | print a generation's report again and redraw its violin plot |
| `bfit fitness_of_phenotype GEN PHENOTYPE` | print the fitness of one evaluated phenotype |
| `bfit plot_local_node [WHERE] [SECONDS] [SEED]` | time series of one local node for a fitted phenotype: output signal, its beta band, rE, rI, vE/vI, conductances gEE/gEI/gIE/gII, noise inputs. WHERE = run folder (best of its latest generation; default `GA_data_pooled`), `Gen<g>` folder or `phenotype<i>.json`. Saves a PNG and a CSV of every variable next to the phenotype |
| `bfit population_diversity GEN [N_TOP]` | how spread out a saved generation and its best phenotypes are (gene distances), to choose `[diversity] elite_min_distance` |
| `bfit gene_edges GEN [N_TOP]` | where the best phenotypes sit within each parameter's bounds (values, genes, spread), flagging parameters pressed against a bound: candidates for a wider range |
| `bfit send_test_email` | send one test email with the `[email]` settings, to check the SMTP login before a long run |
| `bfit rescore_phenotypes FILE.json ...` | score saved phenotypes again on the same fresh trials, to compare runs fairly |
| `bfit compare_optimisers` | GA vs CMA-ES progress against computing time (numpy, matplotlib) |
| `bfit move_runs [--dry-run]` | move runs at the top level of the project, from before `runs/`, into it, and old logs into `logs/` |
| `bfit score_meg_recordings [RUN]` | each MEG recording scored against the other recordings as if it were a model, next to the run's best phenotype: how good a fitness a real person gets (numpy, matplotlib) |
| `bfit person_gates RUN [SUBJECTS]` | the node of a gated fit kept as it is, and the gate that suits each person of `subject_bursts` best: can one node be everyone? |
| `bfit beta_share RUN` | which parameters give the node more or less beta out of its 1-48 Hz power, which sets burst amplitude; no simulation |
| `bfit thalamus_sweep RUN [GATE_RUN] [SUBJECTS]` | a node with thalamic input instead of a gate: a grid of its strength (of the loop, in a fit with one) and the node's damping, matched to each person and compared with their gate in GATE_RUN (default: RUN) |
| `bfit basal_ganglia_fit RECORDINGS [NODE]` | recordings of STN and motor cortex ON and OFF medication: does more loss of dopamine in the basal ganglia loop explain OFF better than another drive to cortex? |
| `bfit fitness_floor RUN` | a fit's fitness, term by term, next to that of a perfect node, of one half of the MEG against the other and of one person against another (no simulation) |
| `bfit plot_violins [RUN] [GEN]` | violin plots by hand (numpy, matplotlib), of the last finished generation if a run or search is named; with a gate per recording, each recording next to its own trials; see `--help` |
| `bfit plot_fitness [RUN ...] [UP_TO_GEN]` | fitness by generation: best, ranks 2-5, best so far, population band, per-term panels (numpy, matplotlib); see `--help` |
| `bfit param_associations Sweep_data` | how each parameter affects the burst statistics (numpy, pandas, scipy, matplotlib, scikit-learn) |
| `bfit param_interactions SWEEP` | which parameters and pairs of them drive the bursts, and what two of them can reach (numpy, pandas, matplotlib, scikit-learn) |

## Dynamics of a fitted phenotype

| command | what it does |
|---|---|
| `julia --project=dynamics -t auto dynamics/analyse_drive_plane.jl FILE.json` | steady states, eigenvalues, Hopf/fold curves and attractors over the (η_0E, η_0I) drive plane, with the noise and HMM bursts on top; see [Drive plane: bifurcations and noise](@ref) |
| `julia --project=dynamics dynamics/test_dynamics.jl` | tests for that analysis |

## Network (`scripts/network/`)

| command | what it does |
|---|---|
| `bfit download_connectome` | download the structural connectome once, into `data/connectome/` |
| `bfit network_sweep` | sweep global coupling × conduction velocity (× homotopic boost) |
| `bfit node_differences` | FC at one coupling and velocity with slightly different regions |
| `bfit regional_parameter_check` | which parameters can differ between regions without losing the FC |
| `bfit slow_loop` | does the coupling make beta wax and wane slowly by itself? Takes a node without its gate, works out its slow loop gain at every coupling, and simulates the network where that is highest |
| `bfit synchrony_check [MEG_DIR]` | does the network lock into one rhythm? Phase and amplitude synchrony of the model at each coupling, and of the MEG |
| `bfit redraw_sweep [SWEEP_DIR \| all]` | score a finished sweep against each MEG recording and draw it again, and put older sweeps in the current folder layout (default: the latest) |
