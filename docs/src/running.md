# Running the GA

```
bfit main
```

starts the GA from a random population, with the trials of each phenotype on all cores.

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

    bfit main --ga.population_size=200 --solver.trial_duration_ms=80000

Each run saves the config it actually used (overrides and defaults included)
to `runs/GA_data/config_<timestamp>.toml` and `runs/GA_data/config_latest.toml`.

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

## Fitting the typical region

    bfit main --fitness.match=typical --output.out_dir=GA_data_typical

By default each burst statistic is compared with the whole MEG distribution over 78
regions × 3 recordings. The trials of one parameter set differ only by noise, so they
can't spread that widely: the distance never gets near 0, and the GA is
rewarded for anything that makes the trials differ. `[fitness] match = "typical"` compares
only the medians, |median(model) - median(MEG)| / the MEG's standard deviation, and
drops the width terms. The E-beta, beta share and near-Hopf terms stay. The
differences between regions are then left to the network fit
([region by region](network.md)). Its scores are not comparable with those of
the default fitness.

## Restarting a run

```
bfit restart GEN
```

re-evaluates the phenotypes saved in `GA_data/generations/Gen<GEN-1>` as generation
`GEN` and carries on from there. Config overrides work here too.

A run that is carried on keeps the settings its scores depend on, as saved in its
`config_latest.toml`: the MEG recording, match, statistics, scale and weights of
`[fitness]`, its width and E-beta settings, and `[solver] output_currents` and
`output_band` (the 1-48 Hz filter of the output, off for runs started before 23
December 2026). An override on the command line still wins. CMA-ES, sweep and
network fits that carry on keep their `output_band` too, and a network run uses
the one its starting phenotype was fitted with (for the network,
`--solver.output_band=[1,48]` turns the filter on for a phenotype from before it).

Wherever a run folder is given instead of a generation (`latest`,
`--model.phenotype=GA_data_pooled`, `per_recording.jl`), the generation used is
the last one in the run's `progress.csv`, not the highest `Gen<g>` folder, which
can be left over from an earlier, longer run in the same folder.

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

How far above the elites a phenotype may be is set by `rule`. With
`rule = "margin"` it is the fixed `margin` (1.5 was the old default). With
`rule = "noise"` (the default in `config/ga/trials.toml` since 2026-12-18) the margin
comes from how noisy a score is:

    margin = 1 + n_sigmas × cv × sqrt(num_trials / first_trials)

`cv` is the coefficient of variation of a full score across fresh noise,
measured at the start of each generation from the elites' earlier scores
(median over elites with at least 3 scores, once there are `min_reference`
of them; `measure_noise`), or `noise_cv` until then. A score on `first_trials` trials is noisier by about the
square root of the trial ratio, so a phenotype is stopped once it is
`n_sigmas` standard deviations worse than the elites. With cv 3%,
60 trials and 20 first trials the margin is about 1.16, much stricter than
1.5, and the time saved pays for more trials for the phenotypes still in
contention. Each generation's log gives the margin and the noise it came from.

The first batch runs `first_trials` trials in parallel, so a multiple of the
thread count uses the machine best.

## Mutation and diversity

How children are made and how spread out the population stays are set in
`[mutation]` and `[diversity]`; the values in `config/ga/ga.toml` are the GA's
original settings, so an old run restarts unchanged. Distances are in gene
units: the root mean square gene difference, where 0.1 is about 10% of each
parameter's range and uniformly random phenotypes are about 0.41 apart.

- Mutation adapts to stagnation: `rate`/`strength` while the best mean
  fitness improves, rising after `stagnation_soft` generations without
  improvement to `rate_max`/`strength_max` at `stagnation_hard`. An
  improvement only counts if it is larger than `improvement_tol`, so lucky
  re-scores of the same basin (fitness noise) don't keep resetting it.
- `min_genes_mutated` makes every child change at least that many genes.
- `tournament_size` sets the selection pressure on the parents (2 is gentler).
- `elite_min_distance` keeps the elites apart: a phenotype closer than that
  to a better elite is passed over for a phenotype further away, so ranks
  2-25 aren't all near copies of the best. `elite_fitness_ratio` (e.g. 1.2)
  stops this reaching for poor phenotypes: only those with fitness up to
  that ratio of the best's can take a spaced slot, and slots left over go to
  the next best, near copies included. Without the ratio, a population that
  has collapsed onto one point hands most elite slots to far-away random
  phenotypes, and the population median jumps (seen on 2026-12-13).
- `n_local_random` of the random phenotypes are scattered around the elites
  (every gene moved by `local_random_spread`) instead of drawn uniformly:
  uniform random phenotypes rarely compete once the GA has found a good basin.

Each generation's summary and `progress.csv` (`gene_spread_population`,
`gene_spread_top10`) log how spread out the population and its top 10 are.
`scripts/runs/population_diversity.jl GEN` prints this for a saved generation.

Settings to escape a plateau, e.g. when restarting at generation 41:

    bfit restart 41 --mutation.rate=0.1 --mutation.strength=0.1 --mutation.rate_max=0.3 --mutation.strength_max=0.25 --mutation.stagnation_soft=3 --mutation.stagnation_hard=20 --mutation.improvement_tol=0.03 --mutation.min_genes_mutated=1 --mutation.tournament_size=2 --diversity.elite_min_distance=0.03 --diversity.n_local_random=10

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

`[genotype] gap_junctions = "inhibitory"` keeps only the gap junctions
between inhibitory cells: κVEE and κVEI are held at 0 and have no gene, so
nothing is spent on searching them, and κVII is fitted as usual. This is the default
since 29 Dec 2026; `"all"` fits all three. `restart.jl` keeps the run's choice.

## Three populations

`[genotype] populations = 3` (the default since 29 Dec 2026; 2 gives E and I only) adds a third population S to the node, slow inhibition as
from somatostatin (SOM) cells: E excites S, S inhibits E and I, I inhibits S, and S cells
are coupled to each other by gap junctions. I is then the
fast, parvalbumin (PV) inhibition. S has 14 parameters, so there are 37 genes, or
39 with `gap_junctions = "all"`.

    bfit main --output.out_dir=GA_data_three
    bfit main --preset=old --output.out_dir=GA_data_two     # E and I, all gap junctions, HMM bursts

The bounds are then not the two-population ones (`THREE_POPULATION_BOUNDS` in
`src/types.jl`, with the sources). With two populations I stands for all inhibition, so its time constants
may be anything from fast to slow. With three, each population must keep its
own time scale, or the GA could turn I into the slow one and S into the fast one:

| | membrane (ms) | synapses it makes, decay (ms) |
| --- | --- | --- |
| E | 15-35 | 1.4-5.4 onto I, 2.9-8.6 onto E, 2.9-10.8 onto S |
| I (PV) | 5-15 | 4.8-11.9 onto E, 2.2-8.6 onto I and S |
| S (SOM) | 15-30 | 12.6-30.7 onto E, 2.2-8.6 onto I |

Strengths of connections that certainly exist (all between the populations except I onto S, and I onto I) are at least 2,
so a fit cannot do without them.

ΔS starts at 1, as ΔI does: with less spread S rings at its own firing rate, and
the near-Hopf term would count that as beta even with S disconnected.

The inhibition from I onto S (κSSI), the S-S gap junctions (κVSS) and a rate constant for the synapses from S onto
I (αIS) came on 29 Dec 2026. Nodes saved before then have the first two at 0 and αIS equal to αS, and simulate exactly as they did. A run started before then is carried on without them
(`[genotype] slow_inputs = "excitatory"`, chosen by itself), and to fit them
takes a new run. A sweep around the node of an older run can vary them with `--genotype.slow_inputs=all`. There are no S to S synapses or I-S gap junctions, which are not found in
cortex, or hardly. Inhibition of S by VIP cells, probably its main source in the visual cortex, is not in the model.

A run keeps its number of populations: phenotypes of one cannot be read by the other. The network programs take
the number from the starting phenotype. There S gets no long-range input of its own: it feels the other regions through
its own E population. The drive-plane analysis does not run nodes with S.
