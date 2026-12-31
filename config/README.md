# Settings

Every setting lives in this folder, one small file per topic. Each folder is
read as one config: the files are merged, and a section (such as `[ga]`)
may appear in only one file.

## GA settings: `config/ga/`

Used by the GA and everything built on it (main, restart, per_recording,
cmaes, search, sweep and the scripts).

| File              | Sections                                          | What it controls |
|-------------------|---------------------------------------------------|------------------|
| `ga.toml`         | `[ga]` `[mutation]` `[diversity]` `[ranking]` `[genotype]` | population sizes, breeding, keeping the population spread out, ranking that allows for fitness noise, which genes are log10-coded |
| `trials.toml`     | `[early_stop]`                                    | how many trials each phenotype gets |
| `simulation.toml` | `[solver]`                                        | the neural mass model simulation of each trial |
| `bursts.toml`     | `[bursts]` `[threshold]` `[hmm]` `[meg]`          | how bursts are found (HMM or threshold) and the MEG files |
| `fitness.toml`    | `[fitness]`                                       | how burst statistics are scored against the MEG |
| `gate.toml`       | `[gate]`                                          | the slow gate on the noise, and fitting one node with a gate per recording |
| `thalamus.toml`   | `[thalamus]`                                      | input from a thalamic pair, one-way or in a loop |
| `output.toml`     | `[output]` `[email]`                              | what each run saves, summary emails |
| `cmaes.toml`      | `[cmaes]`                                         | CMA-ES (cmaes.jl) |
| `search.toml`     | `[search]`                                        | screen, sweep, then CMA-ES (search.jl) |
| `sweep.toml`      | `[sweep]`                                         | parameter sweep (sweep.jl) |

## Network settings: `config/network/`

Used by network.jl, network_fit.jl, fc_fit.jl and the network scripts. They
take the burst and fitness settings from `config/ga/`, so bursts are measured
exactly as in the GA.

| File            | Sections                                                                 |
|-----------------|--------------------------------------------------------------------------|
| `network.toml`  | `[model]` `[connectome]` `[coupling]` `[simulation]` `[heterogeneity]`   |
| `analysis.toml` | `[analysis]`: functional connectivity and bursts of a network run         |
| `fit.toml`      | `[fit]`: network_fit.jl                                                   |
| `fc_fit.toml`   | `[fc_fit]`: fc_fit.jl                                                     |
| `sweep.toml`    | `[sweep]`: scripts/network/network_sweep.jl                                       |
| `node_differences.toml` | `[node_differences]`: scripts/network/node_differences.jl                 |

## Starting nodes: `config/nodes/`

Nodes to start a network sweep or fit from (see `config/nodes/README.md`).

## The old defaults: `config/presets/old.toml`

`--preset=old` puts back the defaults from before 29 Dec 2026 for one run: HMM bursts, a node of E and
I only, and every gap junction fitted (`bfit main --preset=old`). The file holds only those three
settings. A `--section.key=value` next to it wins, and so do the saved settings of a run that is
carried on. Any other `config/presets/NAME.toml` works the same way, as `--preset=NAME`.

## Changing a setting

- For one run: `--section.key=value` on the command line, e.g.
  `bfit main --ga.num_generations=50`.
- For good: edit the file above.
- For one machine only (email addresses, run sizes on thor): put the keys in
  `config.local.toml` (GA) or `network.local.toml` (network) in the
  repository folder. Those files are gitignored, so `git pull` never
  overwrites them, and their keys replace the ones here.

Every setting is checked when it is loaded (src/settings/config_schema.jl and
src/network/network_config.jl): typos, wrong types and out-of-range values
stop the run before anything is simulated. Each run saves the settings it
used as one file, `<run folder>/config_latest.toml` (plus a dated copy), so
you can always see what a run used. A run that is carried on keeps what it
is compared with and which parameters its nodes have from that file (`KEPT_SETTINGS` in
src/settings/carried_on_settings.jl); the rest is read here again.
