# Parameter sweep and analysis

Two tools to see how each parameter affects burst duration, power, rate and
interval, and whether a phenotype bursts or blows up at all.

**Sweep** (no optimisation): `sweep.jl` evaluates many phenotypes sampled
across the parameter bounds with a Latin hypercube, through the same
simulation and HMM pipeline as the GA, with no selection. Settings are in
`[sweep]` in `config/ga/sweep.toml` (sample count, trials per phenotype, trial length,
design, seed, a box around one phenotype). Shorter and fewer trials than the
GA are fine here: the noise averages out over many phenotypes.

    julia -t auto programs/sweep.jl
    julia -t auto programs/sweep.jl --sweep.n_samples=500 --sweep.num_trials=5
    # local sweep: ±10% of each range around a GA phenotype
    julia -t auto programs/sweep.jl --sweep.out_dir=Sweep_local \
        --sweep.center=GA_data/generations/Gen50/Phenotype3/phenotype3.json --sweep.width=0.2

Output goes to `Sweep_data/` in the same layout as a GA generation
(`Phenotype<i>/phenotype<i>.json` with a `status`, and the
`pop_current_burst_*.txt` files), plus `design.csv` (the samples),
`sweep_results.csv` (one row per phenotype: status, mean statistics,
fitness, parameters) and `sweep_log.txt`. Stop it at any time and run the
same command again to carry on; changing the design settings needs a new
`--sweep.out_dir`. By default every phenotype gets the same noise
(`common_noise`), so differences come from the parameters.

**Analysis**: `scripts/param_associations.py` (numpy, pandas, scipy,
matplotlib, scikit-learn) reads a sweep or a GA run (all generations,
re-evaluated elites merged) and uses each phenotype's mean over trials:

    python scripts/param_associations.py Sweep_data
    python scripts/param_associations.py GA_data --gens 20-80

It writes to `associations/<folder>/`: Spearman rank correlations with FDR
(`spearman.png`), standardised regression on all parameters together
(`regression.png`), random forest permutation importance (`forest.png`),
first-order Sobol indices estimated from the sample (`sobol.png`), scatter
grids of each statistic against its most influential parameters, the tables
as CSV, and `summary.txt`, which also gives the out-of-sample R² of each
model next to a noise ceiling (the best R² possible given the trial-to-trial
noise). GA samples are biased towards good fits and selection couples the
parameters, so GA associations describe the region near the fit; use a
sweep for global ones.
