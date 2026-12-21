# ABC-SMC: a cloud of parameter sets that fit

`abc.jl` fits the same model to the same MEG burst statistics as the GA,
but asks a different question. The GA (and CMA-ES) look for the one
parameter set with the lowest fitness. ABC-SMC (approximate Bayesian
computation with sequential Monte Carlo) looks for **every** parameter set
that fits acceptably, and keeps a weighted cloud of them: an approximate
posterior. The GA is unchanged and writes to `GA_data/`; ABC writes to
`ABC_data/`, so both can be run and compared.

```
julia -t auto programs/abc.jl
ga run abc
```

## Why

The burst statistics are noisy (each score is a finite number of trials), and
the GA's single best phenotype hides two things:

- **which parameters the data pin down**: a parameter whose posterior is as
  wide as its bounds does not matter for the bursts; a narrow one does;
- **which statistics can be fitted together**: in the pooled run with width
  terms, the best phenotypes have bursts of about 220 ms against 265 ms in
  the MEG, apparently trading duration for amplitude spread. The particles'
  fitness terms show whether any acceptable parameter set gets duration
  right without giving up the amplitude spread (`scripts/plot_abc.py`,
  `abc_terms.png`).

ABC is the standard way to fit a simulator whose likelihood cannot be
written down, with summary statistics and a distance (Toni et al. 2009,
*J. R. Soc. Interface*; Beaumont et al. 2009, *Biometrika*). Here the
summaries are the burst statistics the GA uses and the distance is the GA
fitness: the sum of the `[fitness]` terms (Wasserstein-1 distances scaled by
the MEG spread, plus the width terms if `width_weight > 0`).

## How it works

1. **Generation 1** draws `n_particles` parameter sets from the prior and
   keeps every one the fitness can score (blow-ups and burst-free ones are
   dropped). Epsilon is infinite.
2. **Each later generation** sets the tolerance epsilon to the
   `epsilon_quantile` quantile of the last generation's distances (0.5: a
   new particle must beat the last generation's median). It then makes
   proposals until `n_particles` are within epsilon: pick a particle of the
   last generation by weight, add a Gaussian step to each gene (variance
   twice the particles' weighted variance of that gene, redrawn until the
   gene is inside [0, 1]), simulate, score, keep it if its distance is at
   most epsilon. The steps are gene by gene rather than correlated because
   in 25 dimensions a correlated step almost never lands inside the whole
   gene box while some genes are still spread over their full range; the
   posterior itself can still be correlated.
3. **Weights** undo the fact that the proposals came from the last
   population and not from the prior:
   `w_i ∝ prior(θ_i) / Σ_j w_j K(θ_i | θ_j)`. The effective sample size
   (`1 / Σ w²`) in the summary says how many equally weighted particles the
   population is worth.
4. Epsilon falls each generation, so the cloud shrinks towards the
   parameter sets that fit best, while staying as wide as the data allow.

The run stops after `num_generations`, when epsilon reaches `min_epsilon`,
or when a generation would need more than `n_particles / min_acceptance_rate`
proposals: then the last finished generation is the answer.

The algorithm is in `src/ga/abc_smc.jl` (it knows nothing about the model;
the tests check it on a toy problem with a known answer). `src/ga/run_abc.jl`
plugs in the simulation, HMM and fitness.

## What is shared with the GA, and what is not

Shared: the genes and their log10 coding, the parameter bounds, the
simulation (`[solver]`), the HMM (`[hmm]`), the fitness (`[fitness]`, so
`--fitness.recording=k` fits one recording), and the progress rows.

Different:

- **Noise**: every proposal gets its own simulation noise. The GA gives a
  generation common noise so phenotypes are ranked fairly; ABC instead needs
  each proposal to be an independent run of the model.
- **No elites, no re-scoring**: each proposal is scored once. The fitness
  noise is part of what ABC accounts for: a parameter set that only fits on
  lucky noise is accepted less often.
- **Early rejection**: with `early_reject = true`, a proposal is scored on
  its first `[early_stop] first_trials` trials and rejected if that partial
  fitness is above epsilon times the `[early_stop]` margin (with
  `rule = "noise"`, about 1.16 for 60 trials with 20 first). Proposals that
  pass are scored on every trial as usual.

## Settings (`[abc]` in `config/ga/abc.toml`)

| key | default | meaning |
|-----|---------|---------|
| `n_particles` | 100 | parameter sets kept each generation; more than the 25 genes, so their spread can be estimated |
| `batch_size` | 20 | proposals scored at a time; a stopped run reuses every finished batch |
| `num_generations` | 15 | |
| `epsilon_quantile` | 0.5 | next epsilon = this quantile of the last generation's distances |
| `min_epsilon` | 0 | stop once epsilon gets here (0: never) |
| `min_acceptance_rate` | 0.05 | give up a generation that needs more than `n_particles / this` proposals |
| `prior` | `"parameters"` | `"parameters"`: uniform between the bounds, as the GA's random phenotypes; `"genes"`: uniform genes (log-uniform for the log10-coded parameters) |
| `early_reject` | true | reject proposals early, see above |
| `num_trials` | 0 | trials per proposal (0: `[ga] num_trials`) |
| `seed` | 1 | |
| `out_dir` | `"ABC_data"` | |

## Cost and choosing settings

Each proposal costs what a GA phenotype costs. Generation 1 needs about
`n_particles / 0.7` proposals (some random parameter sets blow up or make
no bursts). Later generations accept fewer and fewer as epsilon falls (an
acceptance of 5% means 2000 proposals for 100 particles), so watch the
acceptance rate in `progress.csv`; this has not been run on the real MEG
data yet, so the rates are not known. Early
rejection saves most of the cost of the rejected ones.

Epsilon cannot usefully go below the fitness noise floor: once the
distance differences between particles are mostly noise, acceptance drops
without the cloud getting any better. A good `min_epsilon` is a little
above the best long-run mean fitness the GA reached (e.g. 1.0 for a GA that
plateaued around 0.9). With fewer trials per proposal
(`--abc.num_trials`) each proposal is cheaper but noisier, which widens
the cloud.

## Output (`ABC_data/`)

```
ABC_data/
  progress.csv                       one row per generation: epsilon, proposals, acceptance, ESS
  config_latest.toml                 the settings used
  generations/Gen<g>/
    particles.csv                    the accepted particles: weight, distance, terms, parameters
    proposals.csv                    every proposal, accepted or not
    summary.txt                      epsilon, acceptance, each term's and parameter's weighted range
    population.json                  the population (marks the generation as finished)
    batch<b>/batch_scores.json       one batch's scores
    batch<b>/Phenotype<i>/           each proposal's burst statistics, as in the GA
abc_log.txt                          (in the repository folder) details
```

Rerunning the same command carries on, from the last finished generation
and, inside an unfinished one, from its last finished batch.
`abc.jl GEN` reruns generation `GEN` from the population of `GEN - 1`.

## Plots

```
python scripts/plot_abc.py [RUN] [GEN] [--terms A B]
```

- `abc_posterior.png`: each parameter's weighted histogram in generation
  `GEN` over the prior;
- `abc_terms.png`: one fitness term against another (default duration
  against the amplitude width term) for every proposal and the particles;
- `abc_progress.png`: epsilon, acceptance and effective sample size.
