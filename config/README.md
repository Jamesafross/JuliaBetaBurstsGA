# Settings

Every setting lives in this folder, one small file per topic. Each folder is
read as one config: the files are merged, and a section (such as `[ga]`)
may appear in only one file.

## GA settings: `config/ga/`

Used by the GA and everything built on it (main, restart, per_recording,
pipeline, cmaes, abc, sweep and the scripts).

| File              | Sections                                          | What it controls |
|-------------------|---------------------------------------------------|------------------|
| `ga.toml`         | `[ga]` `[mutation]` `[diversity]` `[ranking]` `[nsga2]` `[genotype]` | population sizes, breeding, keeping the population spread out, ranking that allows for fitness noise, multi-objective mode, which genes are log10-coded |
| `trials.toml`     | `[early_stop]` `[racing]`                         | how many trials each phenotype gets |
| `simulation.toml` | `[solver]`                                        | the neural mass model simulation of each trial |
| `bursts.toml`     | `[bursts]` `[threshold]` `[hmm]` `[meg]`          | how bursts are found (HMM or threshold) and the MEG files |
| `fitness.toml`    | `[fitness]`                                       | how burst statistics are scored against the MEG |
| `output.toml`     | `[output]` `[email]`                              | what each run saves, summary emails |
| `pipeline.toml`   | `[pipeline]`                                      | GA then network fit (pipeline.jl) |
| `cmaes.toml`      | `[cmaes]`                                         | CMA-ES (cmaes.jl) |
| `search.toml`     | `[search]`                                        | screen, sweep, then CMA-ES (search.jl) |
| `abc.toml`        | `[abc]`                                           | ABC-SMC, a cloud of acceptable parameter sets (abc.jl) |
| `sweep.toml`      | `[sweep]`                                         | parameter sweep (sweep.jl) |

## Network settings: `config/network/`

Used by network.jl, network_fit.jl, fc_fit.jl and the network scripts. They
take the burst and fitness settings from `config/ga/`, so bursts are measured
exactly as in the GA.

| File            | Sections                                                                 |
|-----------------|--------------------------------------------------------------------------|
| `network.toml`  | `[model]` `[connectome]` `[coupling]` `[simulation]` `[heterogeneity]`   |
| `plasticity.toml` | `[inhibitory_plasticity]`: regions tune their own drive or inhibition to a target rate (off by default) |
| `analysis.toml` | `[analysis]`: functional connectivity and bursts of a network run         |
| `fit.toml`      | `[fit]`: network_fit.jl                                                   |
| `fc_fit.toml`   | `[fc_fit]`: fc_fit.jl                                                     |
| `sweep.toml`    | `[sweep]`: scripts/network_sweep.jl                                       |
| `node_differences.toml` | `[node_differences]`: scripts/node_differences.jl                 |

## Starting nodes: `config/nodes/`

Nodes to start a network sweep or fit from (see `config/nodes/README.md`).

## Changing a setting

- For one run: `--section.key=value` on the command line, e.g.
  `ga run main --ga.num_generations=50`.
- For good: edit the file above.
- For one machine only (email addresses, run sizes on thor): put the keys in
  `config.local.toml` (GA) or `network.local.toml` (network) in the
  repository folder. Those files are gitignored, so `git pull` never
  overwrites them, and their keys replace the ones here.

Every setting is checked when it is loaded (src/io/load_config.jl and
src/network/network_config.jl): typos, wrong types and out-of-range values
stop the run before anything is simulated. Each run saves the settings it
used as one file, `<run folder>/config_latest.toml` (plus a dated copy), so
you can always see what a run used. A restart reads the settings here again,
except the `[fitness]` width and E-beta settings and `[solver] output_currents`
and `output_band`, which it keeps from the run's saved file.
