# JuliaBetaBurstsGA

A genetic algorithm that fits a stochastic neural mass model to the
beta-burst statistics of MEG data. The model and the MEG data both get their
burst statistics from the same time-delay embedded HMM pipeline in
[HMMMAR.jl](https://github.com/jamesafross/julia_hmmmar). No MATLAB is needed.

## Setup

Julia 1.11 or later. HMMMAR is a private repository, so git on this machine
needs access to it.

    julia --project=. -e 'using Pkg; Pkg.resolve(); Pkg.instantiate()'

## Run

    julia --project=. -t auto main.jl                        # GA from a random population
    julia --project=. -t auto restart.jl GEN                 # restart from GA_data/Gen<GEN-1>
    julia --project=. -t auto scripts/make_meg_reference.jl  # recompute meg_data/real_data_*.txt
    julia --project=. -t auto test/runtests.jl               # tests

Other scripts in `scripts/`: `generation_report.jl GEN`, `convert_meg_to_jld2.jl`,
`fitness_of_phenotype.jl GEN PH`, `threshold_test_data.jl`.

## Config

All settings are in `config.toml`. It is checked when a run starts: an
unknown section or key (a typo), a missing required key, a wrong type or an
out-of-range value stops the run with a list of every problem. Optional keys
get their defaults (see `CONFIG_SCHEMA` in `src/io/load_config.jl`).

Any setting can be overridden on the command line without editing the file:

    julia --project=. -t auto main.jl --ga.population_size=200 --solver.trial_duration_ms=80000

Each run saves the config it actually used (overrides and defaults included)
to `GA_data/config_<timestamp>.toml` and `GA_data/config_latest.toml`.

## How HMMMAR.jl is used

- `Project.toml` lists `HMMMAR` with a git source (`[sources]`), so
  `Pkg.instantiate()` installs it from GitHub at the `main` branch.
  To work on both at once, use a local checkout instead:
  `julia --project=. -e 'using Pkg; Pkg.develop(path="../julia_hmmmar")'`.
- `src/bursts/hmm_bursts.jl` imports `HMMMAR.hmm_burst_detect_and_stats` and
  wraps it as `hmm_burst_stats(data, fs)` (rows × time → per-row burst
  duration, power, rate and interval). Settings come from `[hmm]` in
  config.toml.
- GA: `src/ga/evaluate_generation.jl` simulates each phenotype's trials and
  calls `run_hmm_on_phenotype`, which runs `hmm_burst_stats` on the trials
  (one HMM per trial, threaded) and writes `pop_current_burst_*.txt`.
- MEG: `scripts/make_meg_reference.jl` runs the same `hmm_burst_stats` on
  each MEG file (one HMM per region) and writes `meg_data/real_data_*.txt`.
- `src/ga/fitness.jl` compares the two with Wasserstein distances.

To use a newer HMMMAR after it changes: `julia --project=. -e 'using Pkg; Pkg.update("HMMMAR")'`.

## Layout

    main.jl, restart.jl    entry points
    init.jl                loads the code, config.toml and the log
    config.toml            all settings: [ga] [solver] [hmm] [meg] [fitness] [output]
    src/
      load_code.jl         includes everything below (used by init.jl and the tests)
      structures.jl        MassModelParameters, Phenotype, SolverParameters
      model/               neural mass model, Euler-Maruyama, parameter bounds
      ga/                  run_ga!, evaluation, fitness, selection, operators
      bursts/              HMM burst statistics, MEG reference, threshold method
      io/                  config, logging, JSON output, restart, .mat conversion
    scripts/               one-off tools
    test/runtests.jl
    meg_data/              MEG reference statistics (raw_data/ is not tracked)
    GA_data/               GA output (not tracked)

## Tracking a run

- While a generation runs, one line per phenotype is printed (and logged to
  `ga_log.txt`): its fitness split into terms, its mean over earlier
  evaluations if it is a survivor, the best so far, time taken and an ETA.
- When a generation ends, a report is printed and saved as
  `GA_data/Gen<g>/summary.txt`: the fitness spread, the top `n_top`
  phenotypes by mean fitness with their fitness terms, their median burst
  statistics next to the MEG medians, and the best phenotype's parameters.
  `scripts/generation_report.jl GEN [N]` prints it again for any generation.
- `GA_data/Gen<g>/violins.png`: violin plots of burst duration, amplitude,
  rate and time between bursts for the top `n_top` phenotypes (their
  simulated trials) next to the MEG regions, with the MEG median dashed.
  Turn off with `[output] plots = false`.
- For nicer plots by hand, `scripts/plot_violins.py` (needs numpy and
  matplotlib) reads the same files:
  `python scripts/plot_violins.py 12` (top 5 of Gen12),
  `--top 8 --rank mean`, `--phenotypes 3 17 41`, `--gens 1 5 10 20` (best
  phenotype per generation), `--out fig.pdf`. See `--help`.
- `GA_data/progress.csv` gets one row per generation (best and median
  fitness, failures, stagnation, mutation, minutes) for plotting.

Each generation writes `GA_data/Gen<g>/Phenotype<i>/` with
`pop_current_burst_{duration,power,num_bursts,interval}.txt` (one value per
simulated trial) and `phenotype<i>.json`.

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

    julia --project=. scripts/download_connectome.jl                       # once: data/connectome/
    julia --project=. -t auto scripts/meg_functional_connectivity.jl data  # once: MEG FC from your .mat files
    julia --project=. -t auto network.jl --model.phenotype=GA_data/Gen40   # one network run
    julia --project=. -t auto scripts/network_sweep.jl                     # coupling × velocity sweep

Settings are in `network.toml` (checked like config.toml; override any key
with `--section.key=value`). The HMM settings come from `[hmm]` in
config.toml. `model.phenotype` takes a `phenotype<i>.json` file or a
`GA_data/Gen<g>` folder (its best phenotype by mean fitness).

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
`init_network.jl`. Connectome source and licence: `data/connectome/README.md`.
