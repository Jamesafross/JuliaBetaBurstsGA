# CMA-ES: a second optimiser

`cmaes.jl` fits the same model to the same MEG burst statistics as the GA,
with CMA-ES (covariance matrix adaptation evolution strategy) instead of
selection and breeding. The GA is unchanged: `main.jl` still runs the GA,
`cmaes.jl` runs CMA-ES, and the two write to different folders
(`GA_data/` and `CMAES_from_ga/`), so both can be run and compared.

```
bfit cmaes
```

## How it works

CMA-ES keeps one search distribution over the genes, a multivariate normal
N(mean, σ² C). It still works in **generations** (also called iterations):

1. draw `λ` candidate chromosomes from the distribution;
2. score them all, exactly as the GA scores a generation;
3. move the mean to a weighted average of the best half (`μ = λ ÷ 2`), and
   adapt the step size σ and the covariance C from the steps that worked.

Over the generations C learns which directions in parameter space matter
(e.g. that two parameters must change together), and σ shrinks as the
search closes in. Nothing survives from one generation to the next except
the distribution: every candidate is new. The answer is the distribution
mean, which is also evaluated each generation (`Phenotype1`).

The update is the standard one from Hansen, *The CMA Evolution Strategy: A
Tutorial* (2016), with its default settings (`cmaes_parameters`), written
out in `src/search/cmaes.jl` (about 100 lines of the algorithm) rather than taken
from a package, so it can use the GA's evaluation pipeline directly and
save its state as a readable JSON file.

## What is shared with the GA

- the genes: CMA-ES works in the same [0, 1] gene space, with the same
  log10 coding (`[genotype] log_scale`), so a step is a relative change for
  the wide-range parameters;
- the evaluation: `evaluate_generation!`, i.e. the simulation, HMM burst
  statistics, fitness (`[fitness]`), threads and the progress rows;
- common random numbers: every phenotype in a generation gets the same noise
  (`generation_seed`), so CMA-ES ranks candidates on the same trials;
- early stopping (`[early_stop]`), see below;
- the reports: `Gen<g>/summary.txt`, `Gen<g>/violins.png`,
  `Gen<g>/gen_info.json`, `progress.csv` and a log (`logs/cmaes_log.txt`).

## Settings (`[cmaes]` in `config/ga/cmaes.toml`)

| key | default | meaning |
|---|---|---|
| `num_generations` | 300 | generations to run |
| `population_size` | 60 | candidates per generation `λ`; 0 means Hansen's textbook default `4 + ⌊3 ln n⌋`, 13 for 25 genes (see [Noisy fitness](@ref)) |
| `sigma0` | 0.04 | initial step size in gene units (genes run 0 to 1; see [Step size](@ref)); use 0.3 for a search from the centre |
| `start` | `"ga_best"` | the best phenotype of the last finished GA generation (the centre of the gene box, with a warning, if there is no GA run yet); or a `phenotype<i>.json`; or a run folder (its best phenotype, fitted with that run's settings); or `""` for the centre |
| `evaluate_mean` | true | also score the distribution mean each generation, as `Phenotype1` |
| `num_trials` | 0 | trials per phenotype; 0 means `[ga] num_trials` |
| `seed` | 1 | seeds the candidates and the noise |
| `stop_spread` | 0.001 | stop once the distribution spreads less than this in every gene |
| `mean_trials_factor` | 4 | the distribution mean gets this many times a candidate's trials |
| `stagnation_generations` | 10 | warn when the fitness has not improved for this long (see [Stuck?](@ref)); 0: never |
| `step_halvings` | 1 | the first this many times that it is flat, halve the step size instead of stopping |
| `stop_after_flat` | 10 | stop when the averaged fitness has not improved for this long (see [Stuck?](@ref)); 0: never |
| `out_dir` | `"CMAES_from_ga"` | output folder |

Overrides work as for the GA:

    bfit cmaes --cmaes.population_size=40 --cmaes.start=GA_data/generations/Gen50/Phenotype3/phenotype3.json

## From nothing to a node: `search.jl`

CMA-ES only searches near its start. `programs/search.jl` finds the starts too, in one command:

1. **Screen.** Draw `[sweep] n_screen` (100,000) random nodes and rank them by the fitness terms that
   come from the equations: how close the node is to a beta rhythm, and its firing rates. With `beta_spread` in the fitness
   also how broad its beta is (see [Slow gate on the noise](@ref)). The same goes for one with [Thalamic input](@ref).
2. **Sweep.** Simulate the best `[search] n_sweep` (300) briefly (`[sweep]` trials) and score them against the MEG.
3. **CMA-ES.** Start one from each of the best `n_starts` (4) nodes that are at least `min_distance` apart. Each
   gets `first_generations` (20) plus `extra_generations` (3); then only the best goes on to `[cmaes] num_generations`.
   The best is the one whose distribution mean has the lowest fitness on average over the last `score_generations` (5).

It ends with a table of the CMA-ES runs. Runs with about the same fitness whose nodes stay far apart mean that
the MEG's bursts do not tell those nodes apart.

    bfit search --search.settings_from=GA_data_three_pooled --search.out_dir=Search_three

`settings_from` takes the trials, fitness, burst method and populations of an earlier run, so they don't have to be
typed again. If that run is older than the firing-rate term, its floor or the half weights of duration and rate, the new fit
has those as they are today. To skip the screen and the sweep, give it the node to start from:

    bfit search --search.start=CMAES_three_slow --search.out_dir=Search_from_slow

`start` can be a run folder (its best node, and its settings), a `Gen<g>` folder, a `phenotype<i>.json`, or
several of these with commas between them. `--search.change="ΔE=1.0, κSEE=2"` changes parameters of that node before the fit. Rerunning the same command carries on a stopped search.

## Noisy fitness

The fitness of a phenotype changes from one set of trials to the next
(a few % with 40 × 240 s trials). CMA-ES copes with this in four ways here:

- **common random numbers**: within a generation every candidate is scored
  on the same noise, so the ranking (all CMA-ES uses) reflects the
  parameters, not the draws;
- **more trials for the distribution mean**: it gets `mean_trials_factor` (4) times
  the trials of a candidate, which cut the trial noise of the fitness that the plots
  follow, and a search picks its best start by, by a quarter to a half in a small test. The jumps that come from
  the mean itself moving stay, which is why the plots and the search average over generations too.
  More trials also score a little lower (9% there), so the mean looks better against the candidates than it is. It costs 3 more candidates' worth of
  trials per generation (5% with 60 candidates);
- **averaging over the best half**: the mean moves to a weighted average of
  `μ` candidates, which smooths out the noise in any one score. A larger
  `population_size` averages more and gives steadier progress for more
  evaluations per generation. `config/ga/cmaes.toml` uses 60 (`μ` = 30 parents)
  rather than the textbook 13 (`μ` = 6), because with a fitness noise of a
  few % six parents let lucky scores pull the mean around, and the cost
  per generation is still under half a GA generation; use
  `--cmaes.population_size=0` for 13. Runs before 29 Dec 2026 used 30;
- **the mean is scored every generation** (`evaluate_mean`), so progress is
  read from one phenotype that moves slowly rather than from the best of
  many noisy scores, which is always a lucky one.

## Step size

Near a good node the fitness is steep: the beta rhythm is lost within a few percent of a gene's range in some
directions. With `sigma0 = 0.1` and 37 genes most candidates land outside the good region, and so
does their average, so the mean jumps about without improving. That is what happened to the first full
search (29 Dec 2026), and in short fits from two starts near a good node (12 generations, 30 candidates, 8 trials) the mean
ended at 7.3 and 5.7 with `sigma0 = 0.1`, against 4.1 and 4.9 with 0.04 (ends scored on 32 trials). With 60 candidates,
from the first start only, 0.04 ended at 5.2: no better, in one run. It was
not noise: scored twice on different noise, a node's fitness differed by about 4%, and eight nodes around it kept their
order. The price of small steps is that CMA-ES can stop in a poor place near a poor start, so give a search from
scratch several starts (`[search] n_starts`).

## Stuck?

After every generation the run checks whether it still improves. It warns when the median fitness of the
distribution mean over the last `stagnation_generations` (10) is less than 3% below that of the 10 before, while the
search still spreads as much as it did (a flat fitness with a shrinking spread is a run that converges).
The warning is at the end of the generation's report, in the log and in `summary.txt`, and a search shows
`NOT IMPROVING` in `bfit progress` and `bfit jobs`. The warning alone does not stop the run.

The run stops by itself when it stays flat for longer: once the fitness of the distribution mean, averaged over
`[search] score_generations` (5), has gone `[cmaes] stop_after_flat` (10) generations without dropping by 3%. The first time, it
halves its step size instead and gets another 10 generations (`step_halvings = 1`; 0 stops at once): with smaller steps it can
settle closer to the best point. In four small fits to made-up MEG (16 candidates, few trials), the fitness 8 to 12 generations
after the halving was 36, 26 and 12% lower than without it in three, and 3% higher in the fourth. In a search this
holds for each start too, but the first average is at generation 5, so none stops before generation 15. A search on
real data (Search_fresh, December 2026) was flat for 10 generations and then improved by another 13%, so fewer than 10 would have
stopped it too early. To carry on a stopped run, rerun its command with `--cmaes.stop_after_flat=0`.

## Early stopping

CMA-ES needs a full ranking of the candidates, not just the scores of the
good ones. With `[early_stop] enabled = true`, each candidate is first
scored on its first `first_trials` trials and stopped if that is above
`margin` × the `reference_quantile` quantile of what has been scored so
far this generation (there are no elites; the mean, scored first and in
full, counts). `cmaes_ranking` then ranks:

1. the fully scored candidates, by fitness;
2. the early-stopped ones, by their partial fitness (all were worse than the
   cutoff, so they go after the full ones);
3. the failed ones (blew up, no bursts) last.

Only fully scored candidates become parents. When fewer than `μ` were fully
scored, the mean moves to a weighted average of just those
(`parent_weights`), so early-stopped and failed candidates, which lie in
bad regions, never pull the mean towards them. If no candidate is fully
scored, the mean stays put and σ is halved. σ is also capped at 0.5: beyond
that the candidates already cover the whole gene box. Turn early stopping off for CMA-ES only with
`--early_stop.enabled=false`.

## Bounds

CMA-ES samples unbounded vectors. Before a candidate is evaluated, each gene
is reflected into [0, 1] at the edges (`reflect_into_unit`: 1.2 becomes 0.8,
-0.1 becomes 0.1). Inside the box nothing changes; outside, the fitness
landscape is a mirror image, so a minimum on an edge is still found, and
no candidate is wasted or clipped onto the edge.

## Output

    CMAES_from_ga/
      Gen<g>/Phenotype<i>/       as in the GA; Phenotype1 is the distribution mean
      Gen<g>/summary.txt         the GA's report, plus the mean's fitness and sigma
      Gen<g>/violins.png
      Gen<g>/cmaes_state.json    the state after generation g
      cmaes_state.json           the latest state
      progress.csv               one row per generation
      config_latest.toml

`progress.csv` has `mean_fitness` (the distribution mean's score),
`best_this_gen`, `median_this_gen`, `n_failed`, `n_early_stopped`,
`n_parents` (fully scored candidates that moved the mean), `mean_step`
(how far the mean moved, in genes),
`sigma`, `spread` (largest standard deviation along a gene) and
`axis_ratio` (longest / shortest principal axis: how much CMA-ES has learnt
that some directions matter more), and `minutes`.

## Global search or refinement?

CMA-ES follows one search distribution downhill, so it is at its best
refining a good region rather than searching the whole box. The fitness
landscape here is rugged: about a quarter of random phenotypes blow up or
have no bursts, and fast-bursting regions score 50 or more. Started at the
centre of the box with `sigma0 = 0.3`, the candidates are close to random
phenotypes, the mean of the good ones can itself land somewhere bad, and
the mean wanders (in the first test run the population median jumped from
about 5 to 35 at generation 8). The GA, with 140 phenotypes a generation
spread over the whole box, is better at finding the right region.

So by default CMA-ES starts from the GA's best phenotype with small first
steps (`start = "ga_best"`, `sigma0 = 0.04`, output in `CMAES_from_ga/`):

    bfit cmaes

For a search of the whole box from its centre instead:

    bfit cmaes --cmaes.start= --cmaes.sigma0=0.3 --cmaes.out_dir=CMAES_centre

To see whether it is working, while it runs or afterwards:

    bfit plot_fitness CMAES_from_ga      # or a search folder, e.g. Search_three

It draws the fitness of the distribution mean (bold, averaged over the last `score_generations`, with a dot per generation), the best and median of each generation, every fitness
term, and how far the search still spreads, in `fitness_by_gen.png` in the run folder. The same numbers are
`mean_fitness`, `sigma` and `mean_step` in `progress.csv`: the mean's
fitness should fall and stay near the best, σ should shrink slowly, and
`mean_step` should get smaller. A σ that grows while `mean_fitness` gets
worse means the steps are too big for the landscape: restart with a smaller
`sigma0`.

## Stopping and resuming

The state (mean, σ, C and the two evolution paths) is saved as JSON after
every generation. Rerun the same command and it carries on after the last
finished generation:

    bfit cmaes                # carries on from CMAES_from_ga/cmaes_state.json
    bfit programs/cmaes.jl 12             # reruns from the state after generation 11

Generation `g` always draws the same candidates from the same state, so a
restart repeats a generation exactly. A state saved with a different gene
coding (`[genotype] log_scale`) is refused. For a fresh run, use a new
`--cmaes.out_dir` or delete the folder.

## Comparing CMA-ES with the GA on the same budget

Run both with the same `[ga] num_trials`, `[solver]` and `[fitness]`
settings on the same machine, then plot both runs against the computing
time spent:

    bfit compare_optimisers            # reads GA_data/ and CMAES_from_ga/

It plots the GA's best elite mean fitness and the CMA-ES mean's fitness
(solid) and each generation's best single score (dotted), against
cumulative hours and against generations. Time is the fair budget: a GA
generation scores 140 phenotypes, a CMA-ES generation 61 (60 + the mean), so per
generation they are not comparable.

Last, score the final pick of each run again on the same fresh trials,
which removes the luck in their run scores:

    bfit rescore_phenotypes \
        GA_data/generations/Gen40/Phenotype3/phenotype3.json \
        CMAES_from_ga/generations/Gen400/Phenotype1/phenotype1.json --ga.num_trials=80

(the GA's best is the top phenotype in its `summary.txt`; CMA-ES's is the
mean, `Phenotype1`.)
