# JuliaBetaBurstsGA

A genetic algorithm that fits a stochastic neural mass model to the
beta-burst statistics of MEG data. The model and the MEG data both get their
burst statistics from the same time-delay embedded HMM pipeline in
[HMMMAR.jl](https://github.com/jamesafross/julia_hmmmar). No MATLAB is needed.

**Documentation:** https://jamesafross.github.io/JuliaBetaBurstsGA/dev/
(how to run everything, and every function). To build it locally:
`julia --project=docs -e 'using Pkg; Pkg.instantiate()'`, then
`julia --project=docs docs/make.jl` and open `docs/build/index.html`.

## Setup

Julia 1.11 or later. HMMMAR.jl is installed from GitHub automatically.

    julia --project=. -e 'using Pkg; Pkg.resolve(); Pkg.instantiate()'

Every script switches to this folder's packages by itself
(`src/setup/activate_project.jl`), so `julia programs/cmaes.jl` is enough: no `--project=.`
needed. Julia's thread count is fixed when it starts, so either add `-t auto`
(`julia -t auto programs/cmaes.jl`) or set it once in `~/.bashrc`:

    export JULIA_NUM_THREADS=auto

after which plain `julia programs/main.jl`, `julia programs/cmaes.jl` etc. use every core. A
script started on one thread prints a warning.

Simplest of all: the `./run` script in this folder does it for you
(`julia -t auto --project=. ...`), so the commands below are written as
`./run programs/main.jl`. Plain `julia -t auto programs/main.jl` works just the same.

### The `ga` command

To run things by short name from any folder, install the `ga` command once:

    ./install.sh          # links bin/ga into ~/.local/bin

Then, from anywhere:

    ga run main                        # new GA run (programs/main.jl)
    ga run main 70                     # carry on the GA from GA_data/generations/Gen70 (restart.jl 71)
    ga run main latest                 # carry on from the last finished generation
    ga run main --ga.mode=nsga2        # overrides work as before
    ga run network [GEN]               # network_fit.jl from the best phenotype of Gen<GEN>
    ga run fc_fit [GEN]                # fc_fit.jl: fit the network's beta FC to the structural connectome
    ga run network_single [GEN]        # network.jl: one network run of that phenotype
    ga run cmaes [GEN]                 # CMA-ES started at the best phenotype of Gen<GEN>
    ga run abc                         # ABC-SMC: a cloud of parameter sets that all fit (ABC_data/)
    ga run plot_violins 40             # scripts/plot_violins.py 40 (python3)
    ga test                            # test/runtests.jl
    ga test email                      # scripts/send_test_email.jl
    ga list                            # every name ga run knows
    ga julia                           # REPL with this project's packages
    ga setup                           # install / update the packages

For `network`, `network_single` and `cmaes`, GEN defaults to the last
finished generation (the highest `GA_data/generations/Gen<g>` with a `gen_info.json`).
Any other name is a script: `ga run restart 71`, `ga run gene_edges 40`.

`ga` always runs inside this repository folder, so output still goes to
`GA_data/` here and paths like `GA_data/generations/Gen40` work as before; give your own
files as absolute paths. Julia scripts use this repository's own package
environment (`Project.toml`, like a Python virtual environment), not your
global one. The link points at this clone, so `git pull` updates `ga` too.

## Run

    ./run programs/main.jl                                # GA from a random population
    ./run programs/restart.jl GEN                         # restart from GA_data/generations/Gen<GEN-1>
    ./run programs/pipeline.jl                            # GA, then the network fit once [pipeline] says (see docs: running.md)
    ./run programs/cmaes.jl                               # CMA-ES instead of the GA (rerun to resume)
    ./run scripts/make_meg_reference.jl                   # recompute meg_data/real_data_*.txt
    ./run test/runtests.jl                                # tests

Other scripts in `scripts/`: `generation_report.jl GEN`, `convert_meg_to_jld2.jl`,
`fitness_of_phenotype.jl GEN PH`, `population_diversity.jl GEN`, `threshold_test_data.jl`,
`rescore_phenotypes.jl FILE.json ...`; `python scripts/compare_optimisers.py`.

## On a cloud spot VM

`cloud/gcp.sh` runs `programs/per_recording.jl` on a Google Cloud spot VM
(56 cores for about $1/hour or less) and does the setup, data copy, restarts
after pre-emption, results copy and shutdown for you:

    cloud/gcp.sh create && cloud/gcp.sh setup && cloud/gcp.sh push && cloud/gcp.sh run
    cloud/gcp.sh status / pull / start / delete
    cloud/gcp.sh budget-guard 100      # stop the VMs once the month's spend reaches 100
    cloud/gcp.sh auto-restart on       # start the VM again by itself after a pre-emption

The account setup and every step: docs/src/cloud.md.

## Config

All settings are in the `config/` folder, one small file per topic:
`config/ga/` for the GA (and CMA-ES, the sweep and the pipeline) and
`config/network/` for the network model. `config/README.md` lists which
section is in which file. The files of a folder are read as one config. It
is checked when a run starts: an unknown section or key (a typo), a missing
required key, a wrong type or an out-of-range value stops the run with a
list of every problem. Optional keys get their defaults (see
`CONFIG_SCHEMA` in `src/io/load_config.jl`).

Any setting can be overridden on the command line without editing the file:

    ./run programs/main.jl --ga.population_size=200 --solver.trial_duration_ms=80000

Each run saves the config it actually used (overrides and defaults included)
to `GA_data/config_<timestamp>.toml` and `GA_data/config_latest.toml`.

Settings for one machine (email addresses, run sizes on a server) go in
`config.local.toml` in the repository folder, not in `config/` itself. It
is gitignored, so `git pull` never conflicts with it. It only needs the keys
that differ; they replace the values in `config/ga`, everything else is
kept, and the result is checked the same way (command-line overrides still
win). For example:

    # config.local.toml
    [email]
    enabled = true
    to = "you@example.com"

    [ga]
    population_size = 200

`config/network` works the same way with `network.local.toml`.

## Early stopping

Most of the time goes on the HMM fits, so clearly bad phenotypes are dropped
before all their trials are run (`[early_stop]`). Elites are evaluated
first, in full. Every other phenotype is first simulated, HMM'd and scored
on its first `first_trials` trials; if that partial fitness is above
`margin` × the `reference_quantile` quantile of the elites' partial
fitnesses on the same trials, it is stopped (fitness = penalty) and shown
as `stopped` in the progress rows. Otherwise the remaining trials run and
the fitness is computed on all of them. Trial `j` always gets the same noise
and HMM seed, so a phenotype that is not stopped gets exactly the fitness it
would have had without early stopping. In the first generation (no elites)
the reference is every phenotype scored so far, once there are
`min_reference` of them. Each generation's summary and `progress.csv`
(`n_early_stopped`) count the stopped phenotypes. Turn it off with
`--early_stop.enabled=false`.

The first batch runs `first_trials` trials in parallel, so a multiple of the
thread count uses the machine best.

Racing (`[racing]`, off by default, `--racing.enabled=true`) replaces early
stopping: every phenotype runs 10 trials, then rounds of 10 more while it is
not clearly worse (paired bootstrap of the trials) than the 25th best, up to
`max_trials` (60). Elites run every trial. Hopeless phenotypes cost little and
close contenders get more trials. See docs/src/running.md.

## Mutation and diversity

How children are made and how spread out the population stays are set in
`[mutation]` and `[diversity]`; the values in `config/ga/ga.toml` are the GA's
original settings, so an old run restarts unchanged. Distances are in gene
units: the root mean square gene difference, where 0.1 is about 10% of each
parameter's range and uniformly random phenotypes are about 0.41 apart.

- Mutation adapts to stagnation: `rate`/`strength` while the best mean
  fitness improves, rising after `stagnation_soft` generations without
  improvement to `rate_max`/`strength_max` at `stagnation_hard`. An
  improvement only counts if it is larger than `improvement_tol`, so lucky
  re-scores of the same basin (fitness noise) don't keep resetting it.
- `min_genes_mutated` makes every child change at least that many genes.
- `tournament_size` sets the selection pressure on the parents (2 is gentler).
- `elite_min_distance` keeps the elites apart: a phenotype closer than that
  to a better elite is not kept as an elite (its slot goes to a random
  phenotype), so ranks 2-25 can't all be near copies of the best.
- `n_local_random` of the random phenotypes are scattered around the elites
  (every gene moved by `local_random_spread`) instead of drawn uniformly:
  uniform random phenotypes rarely compete once the GA has found a good basin.

Each generation's summary and `progress.csv` (`gene_spread_population`,
`gene_spread_top10`) log how spread out the population and its top 10 are.
`scripts/population_diversity.jl GEN` prints this for a saved generation.

Settings to escape a plateau, e.g. when restarting at generation 41:

    ./run programs/restart.jl 41 --mutation.rate=0.1 --mutation.strength=0.1 --mutation.rate_max=0.3 --mutation.strength_max=0.25 --mutation.stagnation_soft=3 --mutation.stagnation_hard=20 --mutation.improvement_tol=0.03 --mutation.min_genes_mutated=1 --mutation.tournament_size=2 --diversity.elite_min_distance=0.03 --diversity.n_local_random=10

## Genotype coding

Each parameter is a gene in [0, 1] between its bounds (`PARAM_BOUNDS` in
`src/types.jl`). Parameters spanning decades from a positive lower bound
(σE, σI, the four α and ΔE, ΔI by default; `[genotype] log_scale`) are coded
on a log10 scale, so a mutation step is the same relative change anywhere in
the range. Mutation, crossover and the parameter sweep work on the genes.
Random phenotypes are still drawn uniformly between the bounds: drawing the
log-coded parameters log-uniformly made 60% of random phenotypes blow up or
have no bursts, against 27%.
`restart.jl` rebuilds the genes from the saved parameter values, so a
generation saved with another coding restarts with the same parameters.

## CMA-ES (second optimiser)

`cmaes.jl` fits the same model with CMA-ES instead of the GA; the GA is
unchanged. CMA-ES still runs in generations: each one draws `λ` candidates
(30 in `config/ga/cmaes.toml`; the textbook default for 25 genes is 13) from a multivariate normal over the genes, scores them with
the GA's pipeline (same trials, fitness, common noise per generation,
early stopping, reports and violins), and moves the distribution towards
the better half. The distribution mean is scored too (`Phenotype1`) and is
the answer. Settings are in `[cmaes]`; output goes to `CMAES_from_ga/`, with
the state saved each generation, so rerunning `cmaes.jl` carries on
(`cmaes.jl GEN` reruns from generation GEN). Only fully scored candidates
move the mean; σ is capped at 0.5. Genes are reflected into [0, 1] at the
bounds.

CMA-ES is best at refining a good region, so by default it starts from the
GA's best phenotype with small steps (`start = "ga_best"`, `sigma0 = 0.1`,
output in `CMAES_from_ga/`): just `./run programs/cmaes.jl`. With no GA run
yet it starts from the centre of the box and warns. Started from the centre
with `sigma0 = 0.3` it wanders in this rugged landscape.

To compare with the GA on the same budget, run both with the same trial
settings and plot against computing time with
`python scripts/compare_optimisers.py`, then rescore each run's final pick
on the same fresh trials with `scripts/rescore_phenotypes.jl`. Details in
the docs page "CMA-ES optimiser".

## How HMMMAR.jl is used

- `Project.toml` lists `HMMMAR` with a git source (`[sources]`), so
  `Pkg.instantiate()` installs it from GitHub at the `main` branch.
  To work on both at once, use a local checkout instead:
  `julia --project=. -e 'using Pkg; Pkg.develop(path="../julia_hmmmar")'`.
- `src/bursts/hmm_bursts.jl` imports `HMMMAR.hmm_burst_detect_and_stats` and
  wraps it as `hmm_burst_stats(data, fs)` (rows × time → per-row burst
  duration, power, rate and interval). Settings come from `[hmm]` in
  `config/ga/bursts.toml`.
- GA: `src/ga/evaluate_generation.jl` simulates each phenotype's trials and
  calls `run_hmm_on_phenotype`, which runs `hmm_burst_stats` on the trials
  (one HMM per trial, threaded) and writes `pop_current_burst_*.txt`.
- MEG: `scripts/make_meg_reference.jl` runs the same `hmm_burst_stats` on
  each MEG file (one HMM per region) and writes `meg_data/real_data_*.txt`.
- `src/ga/fitness.jl` compares the two with Wasserstein distances.

To use a newer HMMMAR after it changes: `julia --project=. -e 'using Pkg; Pkg.update("HMMMAR")'`.

## Layout

    README.md, Project.toml
    run                    ./run X.jl = julia -t auto --project=. X.jl
    install.sh, bin/ga     the `ga` command (ga run main, ga test, ...)
    config/                every setting, one small file per topic (see config/README.md)
      ga/                  GA, CMA-ES, sweep and pipeline settings
      network/             network model and network fit settings
    cloud/                 run per_recording.jl on a Google Cloud spot VM (docs/src/cloud.md)
    programs/              what you start (each has its usage at the top)
      main.jl              GA from a random population
      restart.jl           carry on a GA from a saved generation
      per_recording.jl     one GA per MEG recording, side by side
      pipeline.jl          GA, then the network fit
      cmaes.jl             CMA-ES
      sweep.jl             parameter sweep
      network.jl           one network run
      network_fit.jl       fit the network to the MEG burst statistics
      fc_fit.jl            fit the network's functional connectivity
    scripts/               tools and plots (make_meg_reference, plot_violins, ...)
    src/
      setup/               what every program includes first: activate_project.jl,
                           init.jl (GA code, settings, log), init_network.jl (network)
      load_code.jl         includes the folders below (used by init.jl and the tests)
      types.jl             MassModelParameters, Phenotype, SolverParameters, bounds
      model/               neural mass model, Euler-Maruyama, parameter bounds
      ga/                  run_ga!, evaluation, fitness, selection, operators, CMA-ES
      bursts/              HMM burst statistics, MEG reference, threshold method
      network/             78-region network model, connectome, network fits
      io/                  settings, logging, JSON output, reports, plots, email
    test/                  runtests.jl (and test_network.jl)
    docs/                  the documentation site
    dynamics/              drive-plane bifurcation analysis (its own environment)
    meg_data/              MEG reference statistics (not tracked)
    GA_data/, CMAES_from_ga/, Sweep_data/, Network_fit/, ...   run output (not tracked)

## Tracking a run

- While a generation runs, one line per phenotype is printed (and logged to
  `ga_log.txt`): its fitness split into terms, its mean over earlier
  evaluations if it is a survivor, the best so far, time taken and an ETA.
- When a generation ends, a report is printed and saved as
  `GA_data/generations/Gen<g>/summary.txt`: the fitness spread, the top `n_top`
  phenotypes by mean fitness with their fitness terms, their median burst
  statistics next to the MEG medians, and the best phenotype's parameters.
  `scripts/generation_report.jl GEN [N]` prints it again for any generation.
- `GA_data/generations/Gen<g>/violins.png`: violin plots of burst duration, amplitude,
  rate and time between bursts for the top `n_top` phenotypes (their
  simulated trials) next to the MEG regions, with the MEG median dashed.
  Turn off with `[output] plots = false`.
- For nicer plots by hand, `scripts/plot_violins.py` (needs numpy and
  matplotlib) reads the same files:
  `python scripts/plot_violins.py 12` (top 5 of Gen12),
  `--top 8 --rank mean`, `--phenotypes 3 17 41`, `--style new` (light violins + points), `--no-tails`, `--gens 1 5 10 20` (best
  phenotype per generation), `--out fig.pdf`. `--meg-only` plots just the
  MEG data (no generation needed), and `--by-recording` splits the MEG
  violins into one per recording. See `--help`.
- `scripts/plot_fitness.py [RUN ...] [UP_TO_GEN]` draws fitness against
  generation: the best phenotype bold, ranks 2-5 thinner, the best so far
  as a step line, the population median and interquartile range, and one
  small panel per fitness term (duration, amplitude, rate, interval) for the
  best phenotype and the population median
  (`python scripts/plot_fitness.py GA 40`). Options: `--elite-means` (best
  long-run mean of phenotypes scored more than once), `--noise-floor`
  (fitness expected from trial noise alone, from the MEG values),
  `GA CMAES --x evals` (both runs against phenotype evaluations), `--top 3`,
  `--rank mean`, `--linear`, `--from-gen 10`, `--no-terms`, `--out fig.pdf`.
- `GA_data/progress.csv` gets one row per generation (best and median
  fitness, failures, stagnation, mutation, minutes, gene spread of the
  population and of its top 10) for plotting.

Each generation writes `GA_data/generations/Gen<g>/Phenotype<i>/` with
`pop_current_burst_{duration,power,num_bursts,interval}.txt` (one value per
simulated trial) and `phenotype<i>.json`.

## Parameter effects on the burst statistics

Two tools to see how each parameter affects burst duration, power, rate and
interval, and whether a phenotype bursts or blows up at all.

**Sweep** (no optimisation): `sweep.jl` evaluates many phenotypes sampled
across the parameter bounds with a Latin hypercube, through the same
simulation and HMM pipeline as the GA, with no selection. Settings are in
`[sweep]` in `config/ga/sweep.toml` (sample count, trials per phenotype, trial length,
design, seed, a box around one phenotype). Shorter and fewer trials than the
GA are fine here: the noise averages out over many phenotypes.

    ./run programs/sweep.jl
    ./run programs/sweep.jl --sweep.n_samples=500 --sweep.num_trials=5
    # local sweep: ±10% of each range around a GA phenotype
    ./run programs/sweep.jl --sweep.out_dir=Sweep_local \
        --sweep.center=GA_data/generations/Gen50/Phenotype3/phenotype3.json --sweep.width=0.2

Output goes to `Sweep_data/` in the same layout as a GA generation
(`Phenotype<i>/phenotype<i>.json` with a `status`, and the
`pop_current_burst_*.txt` files), plus `design.csv` (the samples),
`sweep_results.csv` (one row per phenotype: status, mean statistics,
fitness, parameters) and `sweep_log.txt`. Stop it at any time and run the
same command again to carry on; changing the design settings needs a new
`--sweep.out_dir`. By default every phenotype gets the same noise
(`common_noise`), so differences come from the parameters.

**Analysis**: `scripts/param_associations.py` (numpy, pandas, scipy,
matplotlib, scikit-learn) reads a sweep or a GA run (all generations,
re-evaluated elites merged) and uses each phenotype's mean over trials:

    python scripts/param_associations.py Sweep_data
    python scripts/param_associations.py GA_data --gens 20-80

It writes to `associations/<folder>/`: Spearman rank correlations with FDR
(`spearman.png`), standardised regression on all parameters together
(`regression.png`), random forest permutation importance (`forest.png`),
first-order Sobol indices estimated from the sample (`sobol.png`), scatter
grids of each statistic against its most influential parameters, the tables
as CSV, and `summary.txt`, which also gives the out-of-sample R² of each
model next to a noise ceiling (the best R² possible given the trial-to-trial
noise). GA samples are biased towards good fits and selection couples the
parameters, so GA associations describe the region near the fit; use a
sweep for global ones.

Contact: jamesafross@hotmail.co.uk

## 78-region network and functional connectivity

Runs a GA-fitted parameter set in every region of a 78-region cortical AAL
network, coupled through a structural connectome with conduction delays, and
compares its functional connectivity with the MEG.

**Model.** Each region is the single-region model, with its own noise. Region
*i* also gets a long-range excitatory input
`G * Σ_j W_ij * rE_j(t - L_ij / v)`, added next to `κSEE * rE` in its pEE
equation (so the global coupling `G` is on the same scale as κSEE). `W` are
the structural weights, `L` the tract lengths (mm) and `v` the conduction
velocity (m/s). See `src/network/network_model.jl`.

**Connectivity.** Computed the same way for the model and the MEG, at 100 Hz:

- beta (13-30 Hz) amplitude envelope correlation (AEC), with the signals
  orthogonalised first as MEG leakage correction requires (pairwise by
  default, or symmetric/none), envelopes averaged in 1 s windows;
- burst coincidence: how much more often two regions are in their HMM burst
  state at the same time than chance (1 = chance), and their burst overlap;
- similarity: correlation of the upper triangles of model vs MEG, and of
  each vs the structure.

### Steps

    julia scripts/download_connectome.jl                       # once: data/connectome/
    ./run scripts/meg_functional_connectivity.jl data          # once: MEG FC from your .mat files
    ./run programs/network.jl --model.phenotype=GA_data/generations/Gen40           # one network run
    ./run scripts/network_sweep.jl                             # coupling × velocity sweep

Settings are in `config/network/` (checked like the GA settings; override any key
with `--section.key=value`). The HMM settings come from `[hmm]` in
`config/ga/bursts.toml`. `model.phenotype` takes a `phenotype<i>.json` file or a
`GA_data/generations/Gen<g>` folder (its best phenotype by mean fitness).

- The MEG script prints how well the structure matches the MEG AEC for both
  region orders (`"nottingham"`: all left then all right; `"aal"`: left and
  right alternate). Set `connectome.region_order` to the one that fits.
- `network.jl` writes `Network_data/run_<time>/`: `summary.txt`,
  `connectivity.png` (structure, model and MEG matrices), `burst_stats.csv`
  per region, and the simulation and matrices as `.jld2`.
- `scripts/network_sweep.jl` runs every `[sweep]` combination of global
  coupling and velocity (shorter runs, grid points in parallel) and writes
  `Network_data/sweep_<time>/sweep_results.csv` and a map per measure
  (`model_vs_meg_aec.png` is the one to look at).

A 240 s run of 78 regions takes about a minute to simulate and a few more to
analyse (the HMM per region). A 60 s sweep point without bursts takes about
20 s per thread.

### What to tune

- `coupling.global_coupling` (G): the main knob. Around 0 the regions are
  independent (AEC ≈ 0); as G grows the AEC rises and starts to follow the
  structure; too strong and the network locks into one regime (or blows up).
  Look for the G where the model-vs-MEG AEC similarity peaks, at a mean AEC
  close to the MEG's.
  The coupling acts through the excitatory rate rE, which in the fitted
  phenotypes can be very small (≈ 0.0003 in the stand-in
  dynamics/example_phenotype.json), so G may do nothing over a wide range
  and then act like a switch: with the stand-in, G 0-16 changes nothing,
  at G ≈ 17 the best-connected regions stop bursting (burst rate vs total
  input weight r = -0.66) and from G ≈ 18 every region bursts twice as
  often. The sweep's `silent_regions` and `rate_vs_input_weight` columns
  show where this happens for a phenotype (`--sweep.bursts=true`).
- `coupling.conduction_velocity` (v): sets the delays (median tract 162 mm,
  so 16 ms at 10 m/s). Delays comparable to the beta period change which
  regions synchronise; try 2-20 m/s, and `inf` for no delays.
- `coupling.to_inhibitory`: a share of the long-range input onto the
  inhibitory population (feed-forward inhibition), 0 by default.
- `connectome.weight_transform` / `weight_normalisation`: how the streamline
  counts become weights (log and average total input 1 by default).
- `[heterogeneity]` (off by default): regional differences in the
  parameters, either a random spread of chosen parameters (as a fraction of
  their GA range) or a scaling by a regional map from a file
  (`p = p0 * (1 + scaling * map)`, map rescaled to [0, 1]), to let the spread
  of burst statistics across regions match the MEG.

Code: `src/network/` (`connectome.jl`, `network_model.jl`,
`regional_heterogeneity.jl`, `functional_connectivity.jl`,
`network_analysis.jl`, `network_config.jl`, `network_plots.jl`), loaded by
`src/setup/init_network.jl`. Connectome source and licence: `data/connectome/README.md`.
