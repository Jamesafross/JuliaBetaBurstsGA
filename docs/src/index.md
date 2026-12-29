# JuliaBetaBurstsGA

A genetic algorithm that fits a stochastic neural mass model to the
beta-burst statistics of MEG data. The model and the MEG data both get their
burst statistics from the same time-delay embedded HMM pipeline in
[HMMMAR.jl](https://github.com/jamesafross/julia_hmmmar). No MATLAB is needed.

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

## Long runs in the background

`./run` starts any script with the right project and every core. With `--bg NAME` it runs in the background, on
three quarters of the cores and at low priority, and carries on when the terminal closes (Linux only):

    ./run --bg search programs/search.jl --search.start=CMAES_three_slow
    ./run --log search      # follow its output; Ctrl-C stops the following, not the run
    ./run --progress search # a search's stage, percentage and time left, kept up to date on one line
    ./run --stop search
    ./run --jobs            # all of them: still going or not, and how far

The output is kept in `logs/NAME.txt`.

## The main commands

    julia -t auto programs/main.jl                        # GA from a random population
    julia -t auto programs/restart.jl GEN                 # restart from GA_data/generations/Gen<GEN-1>
    julia -t auto programs/cmaes.jl                       # CMA-ES instead of the GA (resumable)
    julia -t auto programs/abc.jl                         # ABC-SMC: every parameter set that fits (resumable)
    julia -t auto scripts/make_meg_reference.jl  # recompute meg_data/real_data_*.txt
    julia -t auto test/runtests.jl               # tests

Other scripts in `scripts/`: `generation_report.jl GEN`, `convert_meg_to_jld2.jl`,
`fitness_of_phenotype.jl GEN PH`.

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

    README.md, Project.toml
    run                    ./run X.jl = julia -t auto --project=. X.jl
    install.sh, bin/ga     the `ga` command (ga run main, ga test, ...)
    config/                every setting, one small file per topic (see config/README.md)
      ga/                  GA, CMA-ES, sweep and pipeline settings
      network/             network model and network fit settings
    cloud/                 run per_recording.jl on a Google Cloud spot VM (cloud.md)
    programs/              what you start (each has its usage at the top)
      main.jl              GA from a random population
      restart.jl           carry on a GA from a saved generation
      per_recording.jl     one GA per MEG recording, side by side
      pipeline.jl          GA, then the network fit
      cmaes.jl             CMA-ES
      search.jl            screen, sweep, then CMA-ES; or CMA-ES from a given node
      abc.jl               ABC-SMC: a cloud of acceptable parameter sets
      sweep.jl             parameter sweep
      network.jl           one network run
      network_fit.jl       fit the network to the MEG burst statistics
      fc_fit.jl            fit the network's functional connectivity
    ThresholdBursts/       the threshold burst detector, a package of its own (threshold.md)
    scripts/               tools and plots (make_meg_reference, plot_violins, ...)
    src/
      setup/               what every program includes first: activate_project.jl,
                           init.jl (GA code, settings, log), init_network.jl (network)
      load_code.jl         includes the folders below (used by init.jl and the tests)
      types.jl             MassModelParameters, Phenotype, SolverParameters, bounds
      model/               neural mass model, Euler-Maruyama, parameter bounds
      ga/                  run_ga!, evaluation, fitness, selection, operators, CMA-ES
      bursts/              burst statistics (HMM or threshold), MEG reference
      network/             78-region network model, connectome, network fits
      io/                  settings, logging, JSON output, reports, plots, email
    test/                  runtests.jl (and test_network.jl)
    docs/                  the documentation site
    dynamics/              drive-plane bifurcation analysis (its own environment)
    meg_data/              MEG reference statistics (not tracked)
    GA_data/, CMAES_from_ga/, Sweep_data/, Network_fit/, ...   run output (not tracked)

## Building these docs

```
julia --project=docs -e 'using Pkg; Pkg.instantiate()'   # first time only
julia --project=docs docs/make.jl                        # then open docs/build/index.html
```
