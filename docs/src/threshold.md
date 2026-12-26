# Threshold burst method

Beta bursts can be found in two ways, chosen with `[bursts] method` in
`config/ga/bursts.toml`:

- `"hmm"` (default): a time-delay embedded HMM per trial or region
  ([How HMMMAR.jl is used](@ref));
- `"threshold"`: band-pass 13-30 Hz, Hilbert envelope, and every stretch
  above a threshold for at least a minimum time is a burst.

The GA, CMA-ES, ABC, the sweep, the network programs and the MEG reference
all use the chosen method, so the model and the MEG are always measured in the same way.

## Using it

    ./run scripts/make_meg_reference.jl DATA_DIR --bursts.method=threshold       # once
    ./run programs/main.jl --bursts.method=threshold --output.out_dir=GA_data_threshold

To use it everywhere, set `method = "threshold"` in `config/ga/bursts.toml`
or `config.local.toml` instead.

- Its MEG reference is kept in `meg_data/threshold/`; the HMM's stays in
  `meg_data/`. The plot scripts pick the one the run used.
- After changing a `[threshold]` setting, rerun `make_meg_reference.jl`.
  A run stops at the start if the reference was made with other settings.
- `restart.jl` and `pipeline.jl` keep the method and settings the run started
  with. CMA-ES, ABC, sweep and network fits read the config each time, so use a
  new output folder when you change method.
- Fitness values from the two methods are not comparable.

To see how the two methods differ on your own recordings, or on a phenotype:

    ./run scripts/compare_burst_methods.jl DATA_DIR
    ./run scripts/compare_burst_methods.jl GA_data/generations/Gen40/Phenotype3/phenotype3.json --ga.num_trials=20

On MEG recordings the script also tests each method on its own: whether a
region's statistics repeat between the two halves of a recording and between
recordings, and whether they differ from those of noise with the same spectrum
(phases shuffled). The threshold method always marks about the same share of a signal, so
the noise test is the one that shows whether it is finding real bursts.

## Settings (`[threshold]`)

| key | default | meaning |
|---|---|---|
| `new_fs` | 100 | analysis rate (Hz) |
| `band` | [13, 30] | beta band (Hz) |
| `rule` | "percentile" | threshold at a `"percentile"` of the envelope, or a multiple of its `"median"` |
| `percentile` | 75 | for `rule = "percentile"` |
| `median_multiple` | 1.5 | for `rule = "median"` |
| `min_duration_ms` | 100 | shorter bursts are dropped |
| `merge_gap_ms` | 0 | join bursts separated by a dip this short (0: never) |

The threshold is set from each recording's own envelope. With the percentile
rule the same share of every recording is above it. So rate and duration
trade off against each other, a steady rhythm still gets "bursts", and
a silent network region is not noticed. The median rule has none of these
problems, but finds very few bursts in a signal whose amplitude varies little.

## How it compares with the HMM

Synthetic data with known bursts: 24 regions of 120 s, 1/f noise plus beta
bursts whose true rate rises from region to region. "r" is the rank
correlation with the truth over regions.

| method | rate /s (r) | duration ms (r) | share of time in bursts (r) |
|---|---|---|---|
| truth | 1.13 | 263 | 0.25 |
| HMM | 0.94 (0.74) | 222 (0.85) | 0.21 (0.96) |
| 75th percentile, min 50 ms | 1.48 (-0.03) | 165 (0.61) | 0.24 (0.84) |
| 75th percentile, min 100 ms (default) | 1.08 (0.88) | 197 (0.69) | 0.22 (0.68) |
| 2 × median, min 100 ms | 1.13 (0.97) | 216 (0.81) | 0.23 (0.95) |

The 50 ms minimum let in enough short noise peaks to hide the differences in
rate, which is why the default is 100 ms. This is one synthetic data set, so
take the ranking of the methods as a guide only.

Model output: 22 phenotypes (the example one and 21 random ones), 2 trials of 120 s each.

| statistic (median) | HMM | 75th percentile | 2 × median | r, HMM vs percentile |
|---|---|---|---|---|
| duration (ms) | 244 | 131 | 120 | -0.37 |
| rate (/s) | 1.30 | 0.47 | 0.03 | -0.14 |
| amplitude (own units) | 0.46 | 1.05 | 1.25 | 0.91 |

The methods agree on amplitude but not on rate or duration here. Most random
phenotypes have no clear beta bursts, and the HMM still splits their signal
into states. So do not expect the two methods to agree on a phenotype before
it fits the MEG well. On the 44 trials the HMM took 26 s and the threshold 0.05 s
(2 threads); the simulation then takes most of a run's time.

### Hits and false alarms

`./run scripts/burst_hit_test.jl [N_REGIONS]` plants bursts at known times in
MEG-like noise and compares them one by one with what each method finds. From
24 signals of 240 s per strength (peak of the planted bursts over the SD of the background
in the beta band):

| strength | HMM hits (chance) | HMM false | threshold hits (chance) | threshold false |
|---|---|---|---|---|
| 0 (noise) | - | 81 per min | - | 22 per min |
| 1.5 | 56% (42%) | 56% | 29% (13%) | 34% |
| 2 | 56% (39%) | 51% | 43% (15%) | 18% |
| 3 | 52% (32%) | 41% | 68% (22%) | 5% |
| 4 | 52% (28%) | 31% | 85% (27%) | 1% |

"False" is the share of the found bursts that match no planted one. The real MEG's
burst statistics look most like strength 1.5-2.5. The threshold finds bursts
too short: about 65 ms late and 60 ms early at strength 2. The
planted bursts are an assumption (15-28 Hz, median 250 ms, about one per second), so
the numbers are a guide to the methods, not error rates of the real MEG.

## The code

The detector is a package of its own in the `ThresholdBursts` folder, with
its own tests and README, and uses nothing from the rest of this repository.
`src/bursts/burst_detection.jl` is the only file that uses it.

```@autodocs
Modules = [JuliaBetaBurstsGA.ThresholdBursts]
```
