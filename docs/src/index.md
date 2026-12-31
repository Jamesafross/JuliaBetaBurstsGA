# JuliaBetaBurstsGA

A genetic algorithm that fits a stochastic neural mass model to the
beta-burst statistics of MEG data. The model and the MEG data both get their
burst statistics found in the same way: beta amplitude above a threshold, or the time-delay embedded HMM of
[HMMMAR.jl](https://github.com/jamesafross/julia_hmmmar). No MATLAB is needed.

## Setup

Julia 1.11 or later. HMMMAR.jl is installed from GitHub automatically.

    julia --project=. -e 'using Pkg; Pkg.resolve(); Pkg.instantiate()'

## Running things

One command, `bfit`, runs everything, from any folder:

    ./install.sh                # once: puts `bfit` in ~/.local/bin

    bfit main                     # a new GA run
    bfit main latest              # carry it on
    bfit search                   # find a node without a GA: screen, sweep, then CMA-ES
    bfit make_meg_reference       # recompute meg_data/real_data_*.txt
    bfit plot_fitness GA_data
    bfit list                     # every name, with a line on each
    bfit help plot_fitness        # how to use one of them
    bfit test                     # the tests (bfit test model: only those of the model)

Without installing it, `./run` in the project folder is the same command (`./run main`).
It uses this folder's packages and every core, and paths are always those in
this folder. Runs are in `runs/` and are named without it: `GA_data/Gen40` is `runs/GA_data/Gen40`.

Long runs go in the background, on three quarters of the cores and at low priority, and
carry on when the terminal closes (Linux only):

    bfit bg search --search.start=CMAES_three_slow
    bfit jobs            # every background run: still going or not, and how far
    bfit log             # follow the output of the last one; Ctrl-C stops the following, not the run
    bfit progress        # a search's stage, percentage and time left, kept up to date on one line
    bfit stop search

The output is kept in `logs/`. Add `--name=X` to `bfit bg` to call the run X, for two runs of
the same program at once.

Copyable examples of every command are in [Command examples](@ref); the tools are described in [Scripts](@ref).

## Where to go next

- [Running the GA](@ref): the config file, early stopping, the genotype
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

    README.md, Project.toml
    install.sh, bin/bfit   the `bfit` command
    run                    the same command without installing it
    config/                every setting, one small file per topic (see config/README.md)
      ga/                  GA, CMA-ES, sweep and search settings
      network/             network model and network fit settings
    cloud/                 run per_recording.jl on a Google Cloud spot VM (cloud.md)
    programs/              what you start (each has its usage at the top)
      main.jl              GA from a random population
      restart.jl           carry on a GA from a saved generation
      per_recording.jl     one GA per MEG recording, side by side
      cmaes.jl             CMA-ES
      search.jl            screen, sweep, then CMA-ES; or CMA-ES from a given node
      sweep.jl             parameter sweep
      network.jl           one network run
      network_fit.jl       fit the network to the MEG burst statistics
      fc_fit.jl            fit the network's functional connectivity
    ThresholdBursts/       the threshold burst detector, a package of its own (threshold.md)
    scripts/
      runs/                looking at runs: plots, reports, scoring again, cleaning up
      meg/                 the MEG data: reference statistics, FC, burst detectors compared
      network/             connectomes, network sweeps and checks, FC plots
      shared/              functions the Python scripts share
    src/
      setup/               what every program includes first: activate_project.jl,
                           init.jl (GA code, settings, log), init_network.jl (network)
      load_code.jl         includes the folders below (used by init.jl and the tests)
      types.jl             MassModelParameters, Phenotype, SolverParameters, bounds
      model/               neural mass model, Euler-Maruyama, parameters as genes
      bursts/              burst statistics (HMM or threshold), MEG reference
      fitness/             simulating a generation and scoring it against the MEG
      ga/                  run_ga!, selection, diversity, mutation and crossover
      search/              sweep, CMA-ES and the search that combines them
      network/             78-region network model, connectome, network fits
      settings/            every setting and its checks, reading them, what a carried-on run keeps
      io/                  logging, JSON output, reports, plots, email
    test/                  runtests.jl and one file per topic
    docs/                  the documentation site
    dynamics/              drive-plane bifurcation analysis (its own environment)
    meg_data/              MEG reference statistics (not tracked)
    runs/                  run output: GA_data/, CMAES_from_ga/, Search_*/, Network_fit/, ... (not tracked)
    logs/                  logs and the output of background runs (not tracked)

## Building these docs

```
julia --project=docs -e 'using Pkg; Pkg.instantiate()'   # first time only
julia --project=docs docs/make.jl                        # then open docs/build/index.html
```
