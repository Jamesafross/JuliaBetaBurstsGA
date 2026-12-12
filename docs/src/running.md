# Running the GA

```
julia --project=. -t auto main.jl
```

starts the GA from a random population. `-t auto` runs the trials of each
phenotype on all cores.

## Config

All settings are in `config.toml`. It is checked when a run starts: an
unknown section or key (a typo), a missing required key, a wrong type or an
out-of-range value stops the run with a list of every problem. Optional keys
get their defaults (see `CONFIG_SCHEMA` in `src/io/load_config.jl`).

Any setting can be overridden on the command line without editing the file:

    julia --project=. -t auto main.jl --ga.population_size=200 --solver.trial_duration_ms=80000

Each run saves the config it actually used (overrides and defaults included)
to `GA_data/config_<timestamp>.toml` and `GA_data/config_latest.toml`.

## Restarting a run

```
julia --project=. -t auto restart.jl GEN
```

re-evaluates the phenotypes saved in `GA_data/Gen<GEN-1>` as generation
`GEN` and carries on from there. Config overrides work here too.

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
