# 78-region network

Runs a GA-fitted parameter set in every region of a 78-region cortical AAL
network, coupled through a structural connectome with conduction delays, and
compares its functional connectivity with the MEG.

**Model.** Each region is the single-region model, with its own noise. Region
*i* also gets a long-range excitatory input
`G * Σ_j W_ij * rE_j(t - L_ij / v)`, added next to `κSEE * rE` in its pEE
equation (so the global coupling `G` is on the same scale as κSEE). `W` are
the structural weights, `L` the tract lengths (mm) and `v` the conduction
velocity (m/s). See `src/network/network_model.jl`.

**Connectivity.** Computed the same way for the model and the MEG, at 100 Hz:

- beta (13-30 Hz) coherence, the measure of Finger et al. (2016, PLoS Comput
  Biol 12:e1005025): how constant the phase difference between two regions is.
  It keeps zero-lag coupling, and so MEG source leakage;
- beta imaginary coherence: the part of it that is not at zero lag;
- beta amplitude envelope correlation (AEC), with the signals
  orthogonalised first as MEG leakage correction requires (pairwise by
  default, or symmetric/none), envelopes averaged in 1 s windows. It is
  what the figures show by default (`[analysis] fc_measure`);
- burst coincidence: how much more often two regions are in their HMM burst
  state at the same time than chance (1 = chance), and their burst overlap;
- similarity: correlation of the upper triangles of model vs MEG, and of
  each vs the structure.

**How the MEG FC is made, and the model's.** Step by step for the beta AEC
(`src/network/functional_connectivity.jl`):

| Step | MEG (each recording) | Model (each run) |
| --- | --- | --- |
| signal | source timeseries of 78 regions, 600 Hz | current onto the E population of 78 regions, 500 Hz |
| length | 240-290 s, 3 recordings | `[sweep] duration_ms` (60 s) × `num_trials` (1); `[simulation] duration_ms` (240 s) |
| 1. subtract each region's mean, resample to 100 Hz with an anti-alias filter | yes (its mean is already about 0) | the same (its mean is large, and would leave a false step at both ends) |
| 2. band-pass 13-30 Hz (4th-order Butterworth, forwards and backwards) | yes | the same |
| 3. for each pair, regress one signal out of the other | removes source leakage | the same (nothing to remove, but treated alike) |
| 4. Hilbert envelope, averaged in 1 s windows | yes | the same |
| 5. correlate the envelopes, mean of the two directions | yes | the same |
| 6. plain mean of the matrices (no Fisher z) | over recordings | over runs |

The band, orthogonalisation and window are `[analysis]` settings. They are
saved with the MEG FC, and a script stops if the model's differ from them. To
match the amount of data too, use
`--sweep.duration_ms=240000 --sweep.num_trials=3`.

What cannot be matched: the MEG has sensor noise and the model has none, and
orthogonalisation removes direct leakage between two regions but not the
leakage of their neighbours' connections. Burst coincidence comes from the
signals before orthogonalisation, so leakage raises the MEG's and not the
model's: trust the AEC comparison over that one.

**Coherence or AEC?** For the coherence, step 2 is the same; then the analytic
signals `A` (Hilbert transform) give `|⟨A_m · conj(A_n)⟩| / √(⟨|A_m|²⟩ ⟨|A_n|²⟩)`,
averaged over the whole recording, without orthogonalisation or windows. The
paper found its model matched EEG far better with coherence (r = 0.67) than
with the measures that ignore zero-lag coupling (r = 0.10 to 0.18, imaginary
coherence 0.10) and argues that much real coupling is near zero lag. But
source leakage is also at zero lag: it raises the MEG's coherence between
neighbouring regions, and the model has none. Neighbours are strongly
connected in the structure too, so part of a high r with the coherence can come
from leakage alone. That is why the orthogonalised AEC is the default. All
measures are computed on every run: trust a
better coherence match more if the imaginary coherence or AEC match improves
as well. `network_fit.jl` and `fc_fit.jl` still use the AEC.

The MEG file must have the same measures: one made before the coherence was
added needs `scripts/meg_functional_connectivity.jl` run again to compare
the coherence (the AEC comparison works without).

The MEG script and the sweep print how well the recordings' matrices agree with
each other, and from that roughly the highest r a perfect model could reach.

**Start and warm-up.** Every region starts from its own random state, and the first
`[simulation] buffer_ms` (30 s) of every run are discarded. Until 27 Dec 2026 all regions started from rest,
so they rang together, and only 2 s were discarded,
which left part of that in the output: one shared jump in every region's envelope, enough
to give a mean AEC of 0.4 and an r with the MEG above 0.6 at couplings where the regions are
independent. **Model FC from before then, here and in saved runs, sweeps and fits, has to be computed
again.** A run now warns if its first second stands out.

**Does the network lock into one rhythm?** `scripts/synchrony_check.jl` measures how much the
regions move together at each `[sweep]` global coupling and in the MEG recordings: the Kuramoto order parameter
(synchrony, and metastability, its standard deviation over time), the share of the phase
locking in one fixed pattern of phase differences, the PLV, and the share of the AEC in one mode. Compare the
MEG with the model's `corrected` rows, which have had the MEG's leakage correction, and all of them with the
`chance` rows, except where the network is locked: a rhythm that regular stays in step with itself after the time shift.

## Steps

    julia scripts/download_connectome.jl                       # once: data/connectome/
    julia -t auto scripts/meg_functional_connectivity.jl data  # once: MEG FC from your .mat files
    julia -t auto programs/network.jl --model.phenotype=GA_data/generations/Gen40   # one network run
    julia -t auto scripts/network_sweep.jl                     # coupling × velocity sweep

Settings are in `config/network/` (checked like the GA settings; override any key
with `--section.key=value`). The HMM settings come from `[hmm]` in
`config/ga/bursts.toml`. `model.phenotype` takes a `phenotype<i>.json` file or a
`GA_data/generations/Gen<g>` folder (its best phenotype by mean fitness).

- The MEG script prints how well the structure matches the MEG AEC for both
  region orders (`"nottingham"`: all left then all right; `"aal"`: left and
  right alternate). Set `connectome.region_order` to the one that fits.
  `scripts/check_meg_region_order.jl` is a sharper test: with the
  right names on the rows, similarity falls with distance, homotopic AEC is
  high, alpha is strongest at the back and beta near the sensorimotor cortex. `"nottingham"` is the order of Gong et al.
  (2009), which the Nottingham group's published AAL78 code uses.
- `network.jl` writes `Network_data/run_<time>/`: `summary.txt`,
  `connectivity.png` (structure, model and MEG matrices), `burst_stats.csv`
  per region, and the simulation and matrices as `.jld2`.
- `scripts/network_sweep.jl` runs every `[sweep]` combination of global
  coupling, velocity and, if given, homotopic boost (shorter runs, grid points in parallel) and writes
  `Network_data/sweep_<time>/` (below). `[sweep] num_trials` runs each
  point several times on different noise and averages the FC matrices.

| in the sweep folder | what it is |
| --- | --- |
| `summary.txt` | the best points: against the average MEG FC, each recording, and the MEG bursts |
| `sweep_results.csv` | one row per grid point, every measure |
| `maps/meg_match.png` | the one to look at: r with the average MEG FC, with each recording, and the mean of those |
| `maps/meg_match_parts.png` | that r with the average, split into the regions' overall strengths and the pattern left without them, and the SSIM, which also counts how strong the FC is |
| `maps/` | also `fc.png`, `rates.png` and, with bursts, `bursts.png` and `burst_fitness.png` |
| `fc/` | the FC matrix at every grid point, on one colour scale (`fc_matrices.png`) and each on its own |
| `bursts/` | `violins_best.png` and each point's burst statistics, laid out like a GA run for the plot scripts |
| `data/` | the connectivity matrices of each point (`.jld2`) |

The figures show `[analysis] fc_measure`; the other measures are in the CSV.
`./run scripts/redraw_sweep.jl [SWEEP_DIR | all]` (default: the latest) scores and
draws a finished sweep again, for example with
`--analysis.fc_measure=coherence` or after making the MEG FC again. It also
puts sweeps from before these folders in this layout.

**One recording or the average?** Averaging the recordings' FC removes noise, so a model
matches the average better than it matches any single recording.
How well two recordings match each other is a comparison between single
recordings: hold it against `model_vs_meg_aec_rec<k>` and their mean
(`model_vs_meg_aec_recordings_mean`), not against `model_vs_meg_aec`. The
summary gives, for each recording, the best model r and the r the other
recordings reach. A model averaged over several runs has little noise of its own, which
one recording does not, so this comparison still favours the model a little.

On one core, a 240 s run of 78 regions takes about half a minute to simulate and a
few seconds for the functional connectivity; the HMM per region, if bursts are
on, takes over a minute more.

## What to tune

- `coupling.global_coupling` (G): the main knob. Around 0 the regions are
  independent (AEC ≈ 0); as G grows the AEC rises and starts to follow the
  structure; too strong and the network locks into one regime (or blows up).
  Look for the G where the model-vs-MEG AEC similarity peaks, at a mean AEC
  close to the MEG's.
  The coupling acts through the excitatory rate rE, which in the fitted
  phenotypes can be very small (≈ 0.0003 in the stand-in
  dynamics/example_phenotype.json), so G may do nothing over a wide range
  and then act like a switch: with the stand-in, G 0-16 changes nothing,
  at G ≈ 17 the best-connected regions stop bursting (burst rate vs total
  input weight r = -0.66) and from G ≈ 18 every region bursts twice as
  often. The sweep's `silent_regions` and `rate_vs_input_weight` columns
  show where this happens for a phenotype (`--sweep.bursts=true`).
- `coupling.conduction_velocity` (v): sets the delays (median tract 162 mm,
  so 16 ms at 10 m/s). Delays comparable to the beta period change which
  regions synchronise; try 2-20 m/s, and `inf` for no delays.
- `coupling.to_inhibitory`: a share of the long-range input onto the
  inhibitory population (feed-forward inhibition), 0 by default.
- `connectome.weight_transform` / `weight_normalisation`: how the streamline
  counts become weights (log and average total input 1 by default). With
  `weight_normalisation = "region_input"` every region's total input is 1, so
  well-connected regions are not driven harder than the others. The average
  input is the same, so the same G can be compared:
  `./run scripts/network_sweep.jl --connectome.weight_normalisation=region_input`.
- `connectome.weight_transform = "power"` with `weight_exponent` (γ): weights are
  `streamlines^γ`, one scale that takes in the other two transforms (next section).
- `connectome.homotopic_boost` (h, off by default): strengthens the connection
  of each region with its mirror region in the other hemisphere, which
  tractography underestimates, as Finger et al. (2016) do. It adds `h ×` the
  regions' total input (average of the two) to the log weights before they are
  normalised, so the average total input stays 1 and G means the same at any
  h. Tract lengths, so delays, stay as they are. The paper used 0.1 (its fit
  rose from r = 0.65 to 0.67). In the AAL connectome a mirror connection is
  about 2% of a region's input, so h = 0.1 makes it about 6 times stronger. The
  pairs are found from the region names (`_L`/`_R`), whatever the region order.
  In the Schaefer parcellations regions of the same name are not exact
  mirror images, so use it with AAL only.
  Sweep it with `"--sweep.homotopic_boost=[0,0.1,0.2]"`: the maps and matrices
  of each boost get `_h<boost>` in their names.
- `[heterogeneity]` (off by default): regional differences in the
  parameters: each region's own values from a fit region by region (`region_file`), a random spread of chosen parameters (as a fraction of
  their GA range) or a scaling by a regional map from a file
  (`p = p0 * (1 + scaling * map)`, map rescaled to [0, 1]), to let the spread
  of burst statistics across regions match the MEG.
- `scripts/node_differences.jl` tests what such differences do to the FC. It
  keeps G and velocity fixed (`[coupling]`) and gives every region its own
  value of one parameter, for several sizes of the difference and several
  random patterns (`[node_differences]`). With the pooled E-I fit's working
  point, η_0E moves a region's beta peak by about 2 Hz per 2% of its GA range,
  and 5% already pushes some regions out of the beta band, so stay at a few %.

## The weight exponent

The streamline counts run from 1 to over 100,000, so how they are turned into
weights decides whether a region listens to a few others or to nearly all of them.
`weight_transform = "power"` makes that a number, γ = `weight_exponent`: `w' = w^γ`, applied to
the raw streamline counts, before the homotopic boost and the normalisation.

| γ | |
|---|---|
| 1 | the raw counts, exactly `"none"` |
| 0.15-0.17 | closest to `"log"`, but not equal to it (r = 0.98 over connections, about 10% apart) |
| 0.2-0.3 | already more uneven than the log |
| 0 | every existing connection weighs the same; pairs without streamlines stay at 0 |

These are for the AAL78 connectome of `scripts/download_connectome.jl` (93% of the pairs are connected). The
default is still `"log"`. With `"mean_input"` or `"region_input"` the average total input
is 1 at any γ, so the same G can be compared; with `"max"` or `"none"` γ would also change the
total input.

How well the weights themselves match the MEG beta AEC, without any simulation (MEG matrix read
back from a plot, `"region_input"`), r and pattern r (without region strengths):

| γ | 0 | 0.1 | 0.16 | 0.25 | 0.5 | 1 | log |
|---|---|---|---|---|---|---|---|
| r | 0.11 | 0.29 | 0.32 | 0.33 | 0.31 | 0.26 | 0.31 |
| pattern r | 0.12 | 0.44 | 0.50 | 0.53 | 0.51 | 0.43 | 0.48 |

The match is almost flat between about 0.15 and 0.5, so do not expect a fit to pin γ down from the
connectome alone. What γ can change is the dynamics: higher values concentrate the
input on a few strong connections (the 8 strongest carry 21% of a region's input with the
log, 74% with the raw counts).

`network_fit.jl` can fit γ as one value for the whole network, like G (also at a
fixed G and velocity), within `[fit] weight_exponent_range`:

    julia -t auto programs/network_fit.jl --connectome.weight_transform=power \
        --connectome.weight_exponent=0.16 --fit.fit_weight_exponent=true --fit.fc_weight=10 \
        --fit.out_dir=Network_fit_gamma

The result is `weight_exponent` in `network<i>.json`; give it as
`--connectome.weight_exponent` to run the network again. `start_sigma` is a share of the range, so the
default 0.03 moves γ by 0.03 a step. It needs `fc_weight` or another FC term: the
pooled burst statistics alone say little about who is connected to whom. It cannot be combined
with `regional_parameters`, and `fc_fit.jl` uses `weight_exponent` but does not fit it.

## Homeostatic plasticity

Off by default. With it on, each region first tunes one of its own parameters
until its excitatory population fires at a target rate; then the learned
values are frozen and the network is simulated and measured as usual.

**Why.** The long-range input only ever adds excitation, and most to the
best-connected regions, so coupling pulls regions away from the working point
the GA fitted, each by a different amount. The plasticity lets every region
cancel its own extra drive.

**The two rules.** For region *i*, with `inhibitory_plasticity.rule`:

`"excitability"` tunes the excitatory drive η_0E (intrinsic plasticity):

```
dη_0E_i/dt = −ε · (rE_i − ρ0)
```

`"inhibition"` tunes the I→E synaptic strength κSEI (Vogels et al. 2011):

```
dκSEI_i/dt = ε · rI_i · (rE_i − ρ0),      κSEI_i ≥ 0
```

| Symbol | Meaning |
|--------|---------|
| rE_i, rI_i | the region's excitatory and inhibitory rates, per ms (0.031 = 31 Hz) |
| ρ0 | target excitatory rate, the same for every region |
| ε | learning rate |

| | `"excitability"` | `"inhibition"` |
|---|---|---|
| E fires above ρ0 | its drive falls, so E slows down | its inhibition grows, so E slows down |
| E fires below ρ0 | its drive rises, so E speeds up | its inhibition shrinks, so E speeds up |
| Settles when | mean(rE) = ρ0 | the average of rI · (rE − ρ0) is 0, so mean(rE) = ρ0 − cov(rI, rE) / mean(rI): under ρ0 where beta is strong |
| Effect on the E–I loop that makes beta | none directly: every synaptic strength stays as fitted | strengthens it, which can lock the regions into constant beta |

Use `"excitability"` unless you want to study inhibition itself (see the test
below). The inhibition rule is the one used in whole-brain networks by Hellyer
et al. (2016) and Abeysuriya et al. (2018), whose E–I balance it was made for.

**The procedure** (the same for both).

1. *Target.* ρ0 is the mean rE of one uncoupled region with the fitted
   parameters (a 120 s run), unless `target_rate_hz` sets it.
2. *Burn-in.* The coupled network runs for `burn_in_ms` with the rule on,
   starting from the fitted value.
3. *Freeze.* Each region's value is fixed at its average over the last quarter
   of the burn-in. Nothing is learned while bursts and connectivity are
   measured. The measured simulation uses other noise, and starts from the
   state the burn-in ended in: at strong coupling the network also has a
   near-silent state, and would fall into it if started from rest.

The values are learned again for every G, velocity and parameter set (every
sweep point, every candidate of a fit), once for all its trials. They may end
outside the parameter's GA range.

**What it does not do.** Both rules only control the *average* rE. They know
nothing about beta, bursts or connectivity, so always check the bursts too.

**What it did in a test** (AAL78 connectome, parameters rebuilt from a plot of
Gen17/Phenotype111, target 31.4 Hz, one 120 s run per point):

| Rule | G, velocity | mean rE (Hz) | spread over regions (Hz) | burst duration (ms) | bursts per s | burst amplitude |
|---|---|---|---|---|---|---|
| off | 1.25, 7.5 m/s | 36.2 | 0.91 | 237 | 1.28 | 0.70 |
| excitability | 1.25, 7.5 m/s | 31.4 | 0.02 | 225 | 1.15 | 0.96 |
| inhibition | 1.25, 7.5 m/s | 30.9 | 0.46 | 278 | 0.96 | 0.88 |
| off | 3, 7.5 m/s | 43.3 | 2.06 | 260 | 1.19 | 0.36 |
| excitability | 3, 7.5 m/s | 31.4 | 0.02 | 227 | 1.15 | 0.96 |
| inhibition | 3, 7.5 m/s | 28.3 | 0.45 | 374 | 0.91 | 0.65 |
| off | 5, 15 m/s | 52.0 | 3.27 | 275 | 1.00 | 0.16 |
| excitability | 5, 15 m/s | 31.4 | 0.03 | 231 | 1.12 | 0.95 |

- The excitability rule puts every region back on target and keeps the bursts
  close to those of an uncoupled region (236 ms, 1.12 per s, 0.96).
- It is not immune to locking: at G 5 and 7.5 m/s the regions locked together
  (phase locking 0.80) and bursts became 111 ms. At 15 m/s they did not, up to
  G 6 (phase locking 0.05).
- The inhibition rule locked them already at G 2.5 (phase locking 0.81).
- These rebuilt parameters show almost no connectivity that follows the
  structure, with or without plasticity (r at most 0.06), so this test does
  **not** say whether either rule improves the match to MEG.

**Using it.** Settings are in `config/network/plasticity.toml`, and work for
`network.jl`, `network_fit.jl`, `fc_fit.jl`, `network_sweep.jl` and
`fc_coupling_sweep.jl`:

    julia -t auto scripts/network_sweep.jl --inhibitory_plasticity.enabled=true \
        --inhibitory_plasticity.rule=excitability --sweep.bursts=true

| Key | Default | |
|-----|---------|---|
| `enabled` | `false` | |
| `rule` | `"excitability"` | or `"inhibition"` (which is also what settings saved without this key mean) |
| `learning_rate` | 0 | ε; 0 = the rule's default (0.03 for excitability, 10 for inhibition). Larger settles sooner, but too large follows the beta cycles and misses the target |
| `target_rate_hz` | 0 | ρ0 in Hz; 0 = the uncoupled region's own rate |
| `burn_in_ms` | 60000 | a line is printed if the values had not settled by the end |

- `network_sweep.jl` adds `min_`, `mean_` and `max_` of the tuned parameter
  over regions, and its `_drift` (how far it was still moving when frozen, as a
  fraction of its GA range; over 0.01 is "not settled"). It always reports
  `mean_rE_hz` and `rE_spread_hz` (standard deviation over regions), and warns
  about points whose rates left the target once the values were frozen. The
  learned values and their course are in each `point_*.jld2`.
- `network.jl` writes `learned_parameter.csv` (fitted and learned value and the
  rate of each region), and the fits write one per candidate.
- A fit started with other plasticity settings can't be resumed: use a new
  `out_dir`. With the excitability rule, a fitted η_0E (in
  `local_parameters`) only sets the target ρ0: the rule then sets each
  region's own η_0E.

References: Vogels, Sprekeler, Zenke, Clopath & Gerstner 2011, *Science*
334:1569. Hellyer, Jachs, Clopath & Leech 2016, *NeuroImage* 124:85.
Abeysuriya et al. 2018, *PLoS Computational Biology* 14:e1006007.

Code: `src/network/network_plasticity.jl`.

## Fitting the network to the burst statistics

    julia -t auto programs/network_fit.jl --model.phenotype=GA_data/generations/Gen70

The single-region GA scores a parameter set by trials that are all copies of
the same region, so its burst statistics can't spread as widely as the
MEG's, which pool 78 different regions × 3 recordings. `network_fit.jl`
instead treats the 78 regions of one network run as the "trials": each gets
its own long-range input from the connectome (and, optionally, its own
randomly shifted parameters). Their burst statistics are pooled and scored
with the GA's fitness (`[fitness]` in `config/ga/fitness.toml`), so the numbers are
directly comparable with the GA's.

The optimiser is CMA-ES (the same code as `cmaes.jl`). What it fits is set
in `[fit]` in `config/network/fit.toml`:

- the global coupling G (`global_coupling_range`, default 0-4) and the
  conduction velocity v (`conduction_velocity_range`, 2-20 m/s), or, with
  `fixed_coupling = true`, neither: G stays at `start_global_coupling` and v at
  `[coupling] conduction_velocity`, e.g. the best point of a sweep;
- with `fit_weight_exponent = true`, the exponent γ of the connection weights
  (see "The weight exponent" above);
- `local_parameters`: model parameters refitted within the GA ranges
  (default η_0E, η_0I, σE, σI, so the drives can make up for the extra
  input the coupling adds); the others stay at the starting phenotype's
  values;
- `spread_parameters`: for each, how much it varies across regions
  (standard deviation as a fraction of its GA range, 0 to `max_spread`).
  The random pattern is fixed by `[heterogeneity] seed`, so only its size
  is fitted.

It starts from `[model] phenotype` with no coupling (`start_global_coupling`,
default 0, so the first mean is the GA's own fit), `[coupling]
conduction_velocity`, and the spreads at `start_spread`. The first step
size, `start_sigma`, is 0.03 in gene units (each gene runs 0-1): the drives
η_0E and η_0I span 15 units, so a step of 0.15 moves them by about 2, far
across the region's burst regime. With 0.15 every candidate of the first
generation was much worse than the start and the mean moved away from the
GA fit (fitness 2.4 → 11 in one generation, stand-in phenotype); with 0.03
the fit improved (2.4 → 1.9). Regions whose HMM collapses (no bursts) count
as a burst rate of 0, so silencing regions costs fitness. Each generation
scores the CMA-ES mean (Phenotype1) plus `population_size` candidates
(default 4 + 3 ln(genes), 10 for the default 8 genes), all on the same noise.
The networks of a generation are simulated in parallel (one thread each),
then each goes through the HMM. Rerunning the same command (which keeps the parameters that are not fitted as they were at the start) carries on from
the last finished generation; give a new `--fit.out_dir` for a fresh run.

Output in `Network_fit/`: `Gen<g>/Phenotype<i>/` (per-region burst
statistics, `phenotype<i>.json`, `network<i>.json` with every fitted value),
`Gen<g>/summary.txt`, `Gen<g>/violins.png` (the best 5 candidates' burst
statistics, regions pooled, next to the MEG), `progress.csv`, and the CMA-ES
state. For other candidates or generations use the GA's script, e.g. for
the pipeline's fit:
`python scripts/plot_violins.py 5 --ga-data Pipeline_network_fit --top 8`.

With `save_fc = true` (the default) every candidate's beta-band functional
connectivity is saved as well: the amplitude envelope correlation, with the
`[analysis]` band, orthogonalisation and window, computed per network run
after resampling to the HMM rate, exactly as `scripts/meg_functional_connectivity.jl`
does for each MEG recording, and averaged over runs. It goes in
`Phenotype<i>/beta_aec.csv` (the plain matrix, regions in `region_order`)
and `functional_connectivity.jld2`. Its correlation with the MEG beta AEC
(upper triangles) is `aec_vs_meg` in `network<i>.json`, on each candidate's
line of the log, and in `summary.txt` and `progress.csv` (`aec_vs_meg_best`
for the best-fitness phenotype, `aec_vs_meg_mean` for the CMA-ES mean,
`aec_vs_meg_highest`). By default the connectivity is a record
only. With `[fit] fc_weight` above 0, `fc_weight × (1 - r)` is added to the
fitness (r = `aec_vs_meg`), so bursts and connectivity are fitted together.
That r can be high just because the same regions have strong FC with
everything. `[fit] fc_pattern_weight` adds `weight × (1 - pattern r)`, where the
regions' overall strengths are first taken out of both matrices
(`pattern_vs_meg` in the same files): what is left of each connection after
subtracting the product of its two regions' strengths. (Until 26 December 2026 it
was their sum, which left a false block between the weakest regions; the plot
scripts work out the new pattern r for older fits.) `[fit] fc_ssim_weight`
adds `weight × (1 - SSIM)` (`ssim_vs_meg`), the structural similarity index over
all connections. Unlike r it also falls when the FC is too strong or too weak
overall, so a network with the right map but twice the MEG's AEC no longer
scores well. It does not catch a map made of region strengths only: use it
beside `fc_pattern_weight`, not instead of it. `[fit] beta_weight` adds
`weight × (beta_target - beta share)` when the beta share, 13-30 Hz power over
13-48 Hz power, is below `beta_target` (0.67, the MEG's). Without it a fit can
drift to a faster main rhythm: the bursts and the FC are measured within beta, so only
the burst amplitude shows it (`beta_share` in `network<i>.json`). Without `meg_data/meg_functional_connectivity.jld2` the matrices
are still saved and the correlations are NaN. This needs the MEG rows to be in
`connectome.region_order` (default `"nottingham"`); `scripts/check_meg_region_order.jl` checks it.

To look at one phenotype's network, `python scripts/plot_fc.py GEN [PHENOTYPE]`
(default: the generation's best) draws the model and MEG AEC matrices, each
connection's model AEC against its MEG AEC, and the strongest model
connections on a circle of regions (`--edges`, default 2%). A second row
shows the matrices with each region's overall strength taken out: some regions
have strong FC with everything, and that alone can give a high r, so the
second r says how much of the finer pattern matches. `./run
scripts/meg_fc_pattern.jl` prints the same comparison between the MEG
recordings, to know how high that second r could go. `./run
scripts/indirect_paths.jl` gives the same two numbers for the connectome
itself: its direct connections, and paths through other regions. The script saves
`beta_fc.png` in the phenotype's folder. It reads `region_labels.txt` and
`meg_beta_aec.csv`, which `network_fit.jl` writes in its output folder when
it starts. It finds `Network_fit/` or `Pipeline_network_fit/` (the
pipeline's network fit) by itself; other folders with `--fit-dir`. The GA's violin
script reads it: `python scripts/plot_violins.py 5 --ga-data Network_fit`.

The region order (`connectome.region_order`) does not matter for the pooled
burst statistics; it matters for comparing connectivity with the MEG, and for
the fit region by region below.

### Region by region

    ./run programs/network_fit.jl --fit.regional_parameters='["αII","ΔE"]' --fit.fixed_coupling=true \
        --fit.start_global_coupling=1 --coupling.conduction_velocity=8 --fit.fc_weight=2 \
        --fit.start_sigma=0.007 --fit.population_size=12 --fit.num_trials=2 --fit.out_dir=Network_fit_regional

One parameter set can't give burst statistics that spread like the MEG's. With
`[fit] regional_parameters` every region gets its own value of these parameters,
fitted to its own MEG region. It is the second of two stages: first a GA for the
typical region (`[fitness] match = "typical"`, see [Running the GA](running.md)), then this fit for
the differences between regions.

- **Target.** Each region's MEG burst statistics, the mean over the recordings
  (or one recording, `[fitness] recording`). A region's fitness is the sum over
  the statistics of |model - MEG| / the MEG's standard deviation, plus
  its share of the FC term and its own beta term. The shares average to
  `fc_weight × (1 - r)`, so the network's fitness, the mean over its regions, has
  the same FC term as the other network fits. It has no width terms, so do not
  compare its burst part with theirs.
- **Which statistics.** By default those of the GA's fitness. With the threshold method, duration × rate is
  the share of time above the threshold, which is nearly the same in every region, so fitting both counts the
  duration twice. Give them half weights, so that they don't outweigh the amplitude (power):
  `--fit.regional_stats='["duration","power","num_bursts"]' --fit.regional_weights='[0.5,1.0,0.5]'`.
- **Search.** Every region has its own small CMA-ES, and all of them share the
  network runs: candidate network 5 is made of draw 5 of every region, and each
  region ranks the draws by its own fitness. A generation therefore costs as much
  as before, however many regions there are. Keep `start_sigma` small (0.007): the random
  draws of the regions are themselves regional differences, and the default 0.03 removes
  the FC of every candidate at once.
- **Noise.** One region in one run is a noisy measurement: its median duration moves by
  about 14 ms between 240 s runs, against a spread of about 25 ms over the MEG regions.
  Average 2 or 3 runs per candidate (`num_trials`). Noise would also push the regions
  apart a little every generation, until the FC goes, so a region pays
  `difference_weight` (0.1) × (distance from the mean region / 0.01)² for each parameter.
  Raise it if the FC falls over the generations; 0 turns it off.
- **FC weight.** Start at 2. The regional parameters also change how strongly each region
  is connected, so with a large weight (10) the search can use them for the FC and leave the
  bursts as they were. Raise it if the FC falls.
- **E-to-I coupling.** `--fit.fit_to_inhibitory=true` also fits `[coupling] to_inhibitory`, the
  strength of the long-range input onto I: one value (0 to 1) for the whole network, starting
  from the one in the config. It is ranked by the whole network's fitness. r does not see how
  strong the FC is, so with `fc_weight` alone
  expect the fitted value to be uncertain; with `fc_ssim_weight` above 0 the size counts too.
- **Without coupling first.** With `--fit.start_global_coupling=0` (and `fc_weight` 0, the default) the regions are 78
  separate nodes, so nothing holds back how far they may differ: `start_sigma` can be 0.03 and
  `difference_weight` 0.002 (the default 0.1 outweighs the bursts there, and 0.01 still pulls the regions together by
  about a sixth in a linear stand-in for the node). Then couple the regions it found with
  `--heterogeneity.region_file=<out_dir>/generations/Gen<g>/Phenotype1/regional_parameters.csv`. Choose the
  parameters with a sweep around the node ([Parameter sweep and analysis](@ref), "Combinations").
- **Which parameters.** Regions with different beta frequencies lose their FC, so
  the parameters should change the bursts and not the frequency. That depends on
  the node: `./run scripts/regional_parameter_check.jl` tries every parameter
  and shows what a small regional difference in it does to the FC and the bursts.
  On a rebuilt copy of an earlier fit, αII and ΔE were good choices, while the same
  size of difference in η_0E, κSEE or κSEI removed the FC.
- **What to look at.** `violins.png` and the duration, rate and amplitude terms in the
  log compare the pooled distributions, as before. The line "regions vs their MEG
  region" gives the correlation over regions: whether the right regions have the long
  bursts. Judge a fit by Phenotype1, the centre of the search. The other candidates have
  random regional differences on top, which lower their FC.
- **Output.** Each phenotype folder also has `regional_parameters.csv`: every region's
  parameters, burst statistics next to the MEG's, and fitness. To run that network, or start
  another fit from it, give the file as `--heterogeneity.region_file=...`, with the same
  `--model.phenotype`. If the E-to-I coupling was fitted, give its value too
  (`to_inhibitory` in the log and in `network1.json`), as `--coupling.to_inhibitory=...`.

The MEG rows must be in the network's region order, otherwise every region is fitted
to another region's bursts (`scripts/check_meg_region_order.jl`).

Code: `src/network/regional_fit.jl`.

Code: `src/network/network_model_fit.jl`.

## Fitting the network's FC to the structural connectome

`fc_fit.jl` is a separate optimisation (CMA-ES again) that fits the
network's beta functional connectivity rather than its burst statistics:

    julia -t auto programs/fc_fit.jl --model.phenotype=GA_data/generations/Gen70
    julia -t auto programs/fc_fit.jl --fc_fit.measure="eigenmodes"
    julia -t auto programs/fc_fit.jl --fc_fit.target="meg"

Each candidate's beta AEC is computed as in the burst fit (`[analysis]`
settings, resampled to the HMM rate) and scored as
`fitness = 1 - similarity(model AEC, target)`, so 0 is a perfect match. No
HMM is run, so a candidate costs about one network simulation. Settings are
in `[fc_fit]` in `config/network/fc_fit.toml`:

- `target`: `"structure"` (the connectome weights as the network uses them,
  i.e. after `[connectome]` weight_transform), `"meg"` (the MEG beta AEC,
  `[analysis] meg_fc`) or `"fmri"` (`fc.csv` in the connectome folder; see
  the MICA-MICs section below).
- `measure`:
  - `"pearson"`: correlation of the upper triangles (each connection once);
  - `"spearman"`: the same on ranks, so the skewed spread of structural
    weights doesn't matter;
  - `"eigenmodes"` (structure only): how much of the FC lies along the
    structural eigenmodes. With SC = U Λ Uᵀ, any FC that is a function of
    the structure (FC = f(SC), as in diffusion or linear models) has
    Uᵀ FC U diagonal; the score is the fraction of the FC's sum of squares
    on that diagonal (1 = built from the eigenmodes alone, about 2/regions
    for a random matrix). `eigenmode_basis` is `"laplacian"` (normalised
    graph Laplacian, the "connectome harmonics", smoothest first) or
    `"adjacency"` (the weights, strongest first); `n_eigenmodes` keeps only
    the first few modes (0 = all), which asks for FC made of the
    large-scale modes.
- What is fitted: by default only `global_coupling` and
  `conduction_velocity`, keeping the starting phenotype's local parameters
  (which fit the burst statistics). `local_parameters` and
  `spread_parameters` add more, as in `[fit]`; with them the fit is free to
  move away from the burst fit (the AEC does not check that the regions
  still burst like the MEG).
- `duration_ms` (default 120 s) replaces `[simulation] duration_ms`;
  `num_trials` runs per candidate are averaged.

Every candidate is compared with the structure by all three measures and
with the MEG AEC (Pearson and Spearman) whatever is fitted; these are in
`network<i>.json` (`similarity`), the log and `progress.csv`
(`best_structure_pearson`, `best_structure_spearman`,
`best_structure_eigenmodes`, `best_meg_pearson`). Output in `FC_fit/`, with
the same layout as `Network_fit/` (no burst statistics or violins), plus
`structure.csv` and `fc_target.txt`. Rerunning carries on; a new
`--fc_fit.out_dir` starts afresh.

`python scripts/plot_fc.py GEN --fit-dir FC_fit` draws the best candidate
against what it was fitted to (the structure by default; `--against meg`
for the MEG).

Code: `src/network/structure_fc_fit.jl`, `src/network/structure_function.jl`.

## Fitting to resting-state fMRI FC on the MICA-MICs connectome

MICA-MICs (Royer et al. 2022, *Scientific Data* 9:569; https://osf.io/j532r/)
shares processed SC, tract lengths and resting-state fMRI FC for 50 healthy
adults in 18 parcellations, so the network can be put on a measured
connectome with a measured FC to fit, without running tractography.

    julia scripts/download_mica_mics.jl                   # once: data/connectome_mica_mics_schaefer100/
    python scripts/plot_connectome.py data/connectome_mica_mics_schaefer100
    julia -t auto programs/fc_fit.jl --model.phenotype=GA_data/generations/Gen70 \
        --connectome.dir=data/connectome_mica_mics_schaefer100 --connectome.region_order=as_saved \
        --fc_fit.target=fmri --fc_fit.duration_ms=420000 --fc_fit.out_dir=FC_fit_mica_mics_bold
    python scripts/plot_connectome.py --fit FC_fit_mica_mics_bold --top 4

`download_mica_mics.jl [PARCELLATION]` finds the micapipe zips on OSF
(`MICs/derivatives/micapipe/micapipe_MICs_v1.*.zip`) through the OSF API (no
login) and has `scripts/mica_mics_zip.py` (Python + numpy) read only the
matrices out of them with HTTP range requests, so a few MB are downloaded
rather than the whole archive (`--whole` downloads it all if OSF refuses).
Both micapipe file formats are read (0.1 `.txt`, 0.2 `.shape.gii`). The
matrices go to `data/mica_mics/extracted_<PARCELLATION>/` (a rerun only
fetches what is missing), then one group connectome is written:

- cortex only: micapipe puts subcortex, hippocampus (and, in 0.2,
  cerebellum) first, then the cortex with a medial-wall row per hemisphere.
  In MICA-MICs the SC medial-wall rows carry streamlines, so they can't be
  spotted as empty; starting from the FC's non-empty rows, the script tries
  leaving out every one or two rows near the end of each matrix and keeps
  the rows where the group SC and FC agree best, since a shift of even one
  region breaks that agreement (the r is printed). It then prints the SC-FC
  r within each hemisphere and warns if they differ a lot.
  `--non-cortical-rows N` sets the rows by hand;
- `weights.csv`: mean SIFT2-weighted streamline count over all
  participants. Which connections are kept (`--sc-group`):
  - `distance` (default, recommended): distance-dependent consensus (Betzel
    et al. 2019, *Network Neuroscience* 3:475). Long tracts are tracked less
    reliably, so a plain "at least half of the participants" threshold keeps
    mostly short ones and gives a group network more local than anyone's.
    Here, in each tract-length bin (within and between hemispheres
    separately), the group keeps as many connections as a participant has
    there on average, the most consistent first: the group network has a
    participant's density and length distribution.
  - `consensus`: kept if at least `--consensus` (0.5) of the participants
    have them.
- `sc_consistency.csv` (share of participants with each connection) and
  `fc_participant_vs_group.csv` (each participant's FC vs the group FC),
  drawn by `plot_connectome.py`;
- `tract_lengths_mm.csv`: mean edge length over those who have it;
- `fc.csv`: Fisher-z mean of the fMRI correlations (atanh, average, tanh),
  the standard way to average correlations (a plain mean is pulled towards 0);
- `labels.txt`: for Schaefer, `Vis_1_L` etc. (network, hemisphere), from the
  atlas authors; otherwise numbered.

`--list` shows the parcellation names; `--local DIR` builds from files you
already have (e.g. from the CONP portal), without downloading.

**Parcellation.** `schaefer100` is the default and the recommended start:
100 cortical regions, close to the 78 AAL regions the model has been run on
(so similar cost), and its 7 resting-state networks make the plots readable
(within/between-network FC). `aparc` (68, Desikan-Killiany) is cheaper and
anatomical; `schaefer200`/`schaefer400` or `glasser360` for finer scales,
at roughly proportional cost.

`region_order = "as_saved"` uses the connectome in its saved order (any
parcellation). The MEG beta AEC is in AAL 78, so with another parcellation
it is not compared (said in the log); the burst statistics are pooled over
regions and still compared with the MEG as before, so `network_fit.jl`
also runs on this connectome.

`target = "fmri"` fits the model's FC to `fc.csv` (fitness 1 − Pearson r,
or `measure = "spearman"`); every candidate is also compared with the
structure, and `progress.csv` has `best_fmri_pearson`.

How MICA-MICs made its FC (Royer et al. 2022, *Scientific Data* 9:569):
7 min eyes-open resting state, TR 0.6 s; motion and distortion correction,
ICA-FIX denoising, spike regression; mapped to the surface, smoothed and
averaged per parcel; FC is the plain Pearson r of those time series. No
band-pass filter and no global signal regression are described.

So the model side is made BOLD-like (`bold_tr_s = 0.6`, the default): each
region's beta (13-30 Hz) amplitude envelope is averaged per 0.6 s volume,
convolved with the canonical (SPM double-gamma) haemodynamic response, the
first 32 s are dropped, and the Pearson r of these signals is the model FC.
No orthogonalisation is applied (that corrects MEG source leakage, which
fMRI doesn't have). `bold_tr_s = 0` compares the beta AEC instead, as for
the MEG. A run should be several minutes long for a stable correlation of
slow signals: `--fc_fit.duration_ms=420000` matches the 7 min scan.

`plot_connectome.py FOLDER` draws the connectome (SC, tract lengths, FC by
hemisphere and network; SC-FC and FC-distance scatters; region strengths).
It also shows how the group was made: the share of participants with each
connection, how alike each participant's FC is to the group's, and the
spread of group weights and tract lengths.

The FC fit saves `Gen<g>/fc_fit.png` itself after every generation (`[fc_fit]
plots = true`): the target, the generation's best AEC, the mean AEC of the 5
best candidates so far (with its r), fit progress, every pair, and region
means. By hand:

- `plot_connectome.py --fit FIT_DIR --top 4`: the 4 best candidates of the
  whole fit and their mean, each next to the target with its scatter and r,
  and their coupling and velocity (`FIT_DIR/fc_fit_top4.png`);
- `plot_fc.py GEN --fit-dir FIT_DIR` (`--against fmri`).

On the cloud VM, next to the GA: `cloud/gcp.sh fc-fit` (see the cloud guide).

Code: `src/network/group_connectome.jl`, `scripts/download_mica_mics.jl`.

Code: `src/network/` (`connectome.jl`, `network_model.jl`,
`regional_heterogeneity.jl`, `functional_connectivity.jl`,
`network_analysis.jl`, `network_config.jl`, `network_plots.jl`), loaded by
`src/setup/init_network.jl`. Connectome source and licence: `data/connectome/README.md`.
