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
`fitness_of_phenotype.jl GEN PH`, `population_diversity.jl GEN`,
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

## More

Each topic has its own page in the documentation (also readable here in
`docs/src/`):

- [Running the GA](docs/src/running.md): config, restarts, the pipeline,
  early stopping, racing, NSGA-II, mutation and diversity, genotype coding
- [Command examples](docs/src/commands.md): a copyable example of every command
- [CMA-ES](docs/src/cmaes.md) and [ABC-SMC](docs/src/abc.md): the other fitters
- [Tracking a run and plotting](docs/src/tracking.md): progress rows, reports, violins, emails
- [Parameter sweep and analysis](docs/src/sweep.md)
- [78-region network](docs/src/network.md): network model, FC, network fits
- [Drive plane](docs/src/dynamics.md): bifurcations and noise
- [How HMMMAR.jl is used](docs/src/hmmmar.md)
- [Threshold burst method, an alternative to the HMM](docs/src/threshold.md)
- [Spike-frequency adaptation of E (Gast, Schmidt & Knösche 2020), and what differs from the paper](docs/src/adaptation.md)
- [Scripts](docs/src/scripts.md) and [Cloud spot VM](docs/src/cloud.md)
- [Folder layout](docs/src/index.md#Layout)

Contact: jamesafross@hotmail.co.uk
