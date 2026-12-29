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

Then put the `ga` command on your path, once:

    ./install.sh          # links bin/ga into ~/.local/bin

## Run

    ga main                       # a new GA run
    ga main latest                # carry it on from its last finished generation (or a number: ga main 70)
    ga search                     # find a node without a GA: screen, sweep, then CMA-ES
    ga cmaes                      # CMA-ES from the GA's best node
    ga network_fit                # fit the 78-region network, from the GA's best node
    ga plot_fitness GA_data       # any script, by its name
    ga list                       # every name, with a line on each
    ga help plot_fitness          # how to use one of them
    ga test                       # the tests

Long runs go in the background:

    ga bg search --search.start=CMAES_three_slow
    ga jobs                       # what is running, and how far it is
    ga log                        # follow the output of the last one
    ga stop search

`ga` works from any folder and always runs inside this one, with its packages and on every
core. Without installing it, `./run` here is the same command (`./run main`).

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
`config/ga/` for the GA (and CMA-ES, the sweep and the search) and
`config/network/` for the network model. `config/README.md` lists which
section is in which file. The files of a folder are read as one config. It
is checked when a run starts: an unknown section or key (a typo), a missing
required key, a wrong type or an out-of-range value stops the run with a
list of every problem. Optional keys get their defaults (see
`CONFIG_SCHEMA` in `src/settings/config_schema.jl`).

Any setting can be overridden on the command line without editing the file:

    ga main --ga.population_size=200 --solver.trial_duration_ms=80000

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

- [Running the GA](docs/src/running.md): config, restarts,
  early stopping, mutation and diversity, genotype coding
- [Command examples](docs/src/commands.md): a copyable example of every command
- [CMA-ES and the search](docs/src/cmaes.md): the other ways to fit
- [Tracking a run and plotting](docs/src/tracking.md): progress rows, reports, violins, emails
- [Parameter sweep and analysis](docs/src/sweep.md)
- [78-region network](docs/src/network.md): network model, FC, network fits
- [Drive plane](docs/src/dynamics.md): bifurcations and noise
- [How HMMMAR.jl is used](docs/src/hmmmar.md)
- [Threshold burst method, an alternative to the HMM](docs/src/threshold.md)
- [Scripts](docs/src/scripts.md) and [Cloud spot VM](docs/src/cloud.md)
- [Folder layout](docs/src/index.md#Layout)

Contact: jamesafross@hotmail.co.uk
