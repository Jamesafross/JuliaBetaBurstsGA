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
  `--top 8 --rank mean`, `--phenotypes 3 17 41`, `--style new` (light violins + points), `--no-tails`, `--gens 1 5 10 20` (best
  phenotype per generation), `--out fig.pdf`. See `--help`.
- `GA_data/progress.csv` gets one row per generation (best and median
  fitness, failures, stagnation, mutation, minutes) for plotting.

Each generation writes `GA_data/Gen<g>/Phenotype<i>/` with
`pop_current_burst_{duration,power,num_bursts,interval}.txt` (one value per
simulated trial) and `phenotype<i>.json`.

Contact: jamesafross@hotmail.co.uk
