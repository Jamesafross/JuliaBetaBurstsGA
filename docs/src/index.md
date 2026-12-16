# JuliaBetaBurstsGA

A genetic algorithm that fits a stochastic neural mass model to the
beta-burst statistics of MEG data. The model and the MEG data both get their
burst statistics from the same time-delay embedded HMM pipeline in
[HMMMAR.jl](https://github.com/jamesafross/julia_hmmmar). No MATLAB is needed.

## Setup

Julia 1.11 or later. HMMMAR.jl is installed from GitHub automatically.

    julia --project=. -e 'using Pkg; Pkg.resolve(); Pkg.instantiate()'

Every script switches to this folder's packages by itself
(`activate_project.jl`), so `julia cmaes.jl` is enough: no `--project=.`
needed. Julia's thread count is fixed when it starts, so either add `-t auto`
(`julia -t auto cmaes.jl`) or set it once in `~/.bashrc`:

    export JULIA_NUM_THREADS=auto

after which plain `julia main.jl`, `julia cmaes.jl` etc. use every core. A
script started on one thread prints a warning.

## The main commands

    julia -t auto main.jl                        # GA from a random population
    julia -t auto restart.jl GEN                 # restart from GA_data/generations/Gen<GEN-1>
    julia -t auto cmaes.jl                       # CMA-ES instead of the GA (resumable)
    julia -t auto scripts/make_meg_reference.jl  # recompute meg_data/real_data_*.txt
    julia -t auto test/runtests.jl               # tests

Other scripts in `scripts/`: `generation_report.jl GEN`, `convert_meg_to_jld2.jl`,
`fitness_of_phenotype.jl GEN PH`, `threshold_test_data.jl`.

Copyable examples of every command are in [Command examples](@ref); the other tools are described in [Scripts](@ref).

## Where to go next

- [Running the GA](@ref): the config file, early stopping, racing, the genotype
  coding and restarting a run.
- [CMA-ES: a second optimiser](@ref): fitting with CMA-ES, and comparing
  it with the GA on the same budget.
- [Tracking a run and plotting](@ref): the progress rows, generation
  reports and violin plots.
- [Parameter sweep and analysis](@ref): how each parameter affects the burst
  statistics.
- [78-region network](@ref): the network model and its functional connectivity.
- [Drive plane: bifurcations and noise](@ref): where a fitted phenotype
  sits relative to Hopf and fold bifurcations in its two drives, and how
  the noise moves it.
- [How HMMMAR.jl is used](@ref)
- The API reference pages document every function, grouped by folder of
  `src/`.

## Layout

    main.jl, restart.jl    entry points (GA)
    cmaes.jl               entry point (CMA-ES)
    sweep.jl               entry point (parameter sweep)
    init.jl                loads the code, config.toml and the log
    config.toml            all settings: [ga] [solver] [hmm] [meg] [fitness] [output] [cmaes] [sweep]
    src/
      load_code.jl         includes everything below (used by init.jl and the tests)
      types.jl             MassModelParameters, Phenotype, SolverParameters, bounds
      model/               neural mass model, Euler-Maruyama, parameter bounds
      ga/                  run_ga!, evaluation, fitness, selection, operators
      bursts/              HMM burst statistics, MEG reference, threshold method
      io/                  config, logging, JSON output, restart, .mat conversion
    scripts/               one-off tools
    test/runtests.jl
    meg_data/              MEG reference statistics (raw_data/ is not tracked)
    GA_data/               GA output (not tracked)
    CMAES_from_ga/            CMA-ES output (not tracked)
    Sweep_data/            sweep output (not tracked)

## Building these docs

```
julia --project=docs -e 'using Pkg; Pkg.instantiate()'   # first time only
julia --project=docs docs/make.jl                        # then open docs/build/index.html
```
