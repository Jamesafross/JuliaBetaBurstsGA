# Threshold burst method

Beta bursts can be found in two ways, chosen with `[bursts] method` in
`config/ga/bursts.toml`:

- `"hmm"` (default): a time-delay embedded HMM per trial or region
  ([How HMMMAR.jl is used](@ref));
- `"threshold"`: the 13-30 Hz amplitude over time (Morlet wavelets), and every
  stretch above its 75th percentile for at least 100 ms is a burst.

The GA, CMA-ES, ABC, the sweep, the network programs and the MEG reference
all use the chosen method, so the model and the MEG are always measured in the same way.

## Where the method comes from

No single algorithm is prescribed for beta bursts, but the 75th percentile with a
100 ms minimum, from Tinkhauser et al. (2017), is widely used. The defaults follow
Pauls et al. (2022), who applied it to resting MEG:

| step | Pauls et al. 2022 | here |
|---|---|---|
| signal | MEG sensors, 2-48 Hz, 200 Hz | MEG regions (1-48 Hz) or model output, resampled to 100 Hz |
| amplitude | Morlet wavelets every 1 Hz, `f / 2` cycles | the same |
| band | 2-3 Hz either side of each person's beta peak, chosen by eye | the whole 13-30 Hz band |
| smoothing | none | none |
| threshold | 75th percentile of each channel's recording | the same, for each region or trial |
| shortest burst | 100 ms | the same |
| measures | mean duration, mean peak amplitude, bursts per second | the same (amplitude in SDs of the signal) |

The band differs on purpose. Pauls et al. used one sensor pair per
hemisphere, picked for its large beta peak. Here all 78 regions are used, and a region
without a clear peak would get an arbitrary band. A fixed band also measures
the model and the MEG at the same frequencies, so a model with the wrong beta
frequency is not excused. `peak_halfwidth = 3` gives the band around the peak instead, with the
peak found automatically (where the spectrum stands out most from its 1/f background).

Tinkhauser et al. (2017) themselves recorded from electrodes in the subthalamic
nucleus. They used one wavelet of 10 cycles at the peak and smoothed the
amplitude over 200 ms.

- Tinkhauser G, et al. (2017). Beta burst dynamics in Parkinson's disease OFF
  and ON dopaminergic medication. *Brain* 140:2968-2981.
  [link](https://academic.oup.com/brain/article/140/11/2968/4430808)
- Pauls KAM, et al. (2022). Cortical beta burst dynamics are altered in
  Parkinson's disease but normalized by deep brain stimulation. *NeuroImage*
  257:119308. [link](https://doi.org/10.1016/j.neuroimage.2022.119308)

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
| `envelope` | "wavelet" | amplitude from Morlet wavelets, or `"hilbert"`: band-pass filter and Hilbert envelope |
| `peak_halfwidth` | 0 | above 0: only this many Hz either side of the signal's own beta peak |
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

## Fitting the excess over noise

Noise with the spectrum of the MEG has bursts too, by this method: at rest most of a
region's burst rate and duration follows from its spectrum. A model can therefore
score well on the raw statistics just by having the right spectrum. The excess statistics
ask how much burstier a signal is than its own spectrum predicts:

    excess = statistic(signal) - mean of statistic(noise with the signal's spectrum)

The noise is the signal with its Fourier phases shuffled (`phase_shuffled`),
`[bursts] n_surrogates` copies per signal. Every MEG region and every model trial gets copies
from its own spectrum, each measured with its own threshold. The excess is about 0 for any
Gaussian signal, whatever its spectrum.

Choose them in `[fitness] stats`, alone or next to the raw ones, with one weight each (`weights`, `[1, 1, 1]` by default, must have as many entries):

    ./run scripts/make_meg_reference.jl DATA_DIR --bursts.method=threshold       # once, also after an update from before the excess existed
    ./run programs/main.jl --bursts.method=threshold --output.out_dir=GA_data_excess \
        '--fitness.stats=["duration_excess", "power_excess", "num_bursts_excess"]'

- They are off by default, and no noise is made for the model unless one is in `stats`.
- They need the threshold method: with the HMM every copy would need its own HMM fit.
- `make_meg_reference.jl` always saves the MEG's excess with the threshold method
  (`real_data_*_excess.txt`) and prints how many regions are above their noise.
- The width terms, early stopping, racing, NSGA-II, CMA-ES and ABC use the excess like any other
  statistic. In tables it is `durx`, `powx`, `ratx`; the violin and fitness plots get a panel for each.
- Network fits and `pipeline.jl`'s network stage read `[fitness]` from `config/ga` (or
  `config.local.toml`), not from the command line, so set `stats` there for them.
- Fitness values are not comparable with a run on the raw statistics.
- The excess says nothing about the spectrum itself. A model can match it with the
  wrong spectrum, so keep a raw statistic in `stats`, or check the spectrum of the result.

### Checked on synthetic signals

78 signals of 240 s with bursts planted in MEG-like noise (as in `burst_hit_test.jl`), 5 noise
copies each. The median over signals, and the share with a positive excess:

| strength | duration (ms) | excess | rate (/s) | excess | amplitude | excess |
|---|---|---|---|---|---|---|
| 0 (noise) | 190 | -0.5 (44%) | 1.15 | 0.000 (49%) | 0.447 | -0.001 (40%) |
| 1 | 191 | 1.7 (59%) | 1.15 | -0.009 (38%) | 0.461 | 0.001 (63%) |
| 2 | 207 | 16 (100%) | 1.09 | -0.060 (1%) | 0.503 | 0.008 (97%) |
| 3 | 236 | 45 (100%) | 1.00 | -0.153 (0%) | 0.564 | 0.026 (100%) |

Can a model without bursts score well? The strength 2 signals played the MEG, and Gaussian noise
with a beta peak at 20 Hz played the model, 40 trials. The sum of the three distance terms, without width terms:

| noise peak: size, width (SD, Hz) | duration, rate, amplitude | raw score | excess score |
|---|---|---|---|
| 0.6, 1 | 196, 1.12, 0.488 | 5.7 | 6.8 |
| 0.8, 1 | 203, 1.09, 0.510 | 2.7 | 6.5 |
| 1.0, 1 | 211, 1.05, 0.534 | 7.5 | 6.8 |

(Target: 207, 1.09, 0.503.) Tuning the spectrum brings the raw score down, because the noise's rate and
duration reach the target. The excess score stays where it is: no
Gaussian signal can lower it, whatever its spectrum.

Averaging over more copies steadies the excess. The chance spread they add to the duration excess is 4.9 ms
with 1 copy, 2.9 with 3, 2.1 with 5 and 1.1 with 20, and the spread over signals is about 6 ms, so 5
is enough. Five copies cost about 0.075 s of one core per 240 s trial, against 0.37 s to
simulate it: a phenotype takes about 20% longer.

## How it compares with the HMM

The first two tables were made with `envelope = "hilbert"`, the default before the
wavelets.

Synthetic data with known bursts: 24 regions of 120 s, 1/f noise plus beta
bursts whose true rate rises from region to region. "r" is the rank
correlation with the truth over regions.

| method | rate /s (r) | duration ms (r) | share of time in bursts (r) |
|---|---|---|---|
| truth | 1.13 | 263 | 0.25 |
| HMM | 0.94 (0.74) | 222 (0.85) | 0.21 (0.96) |
| 75th percentile, min 50 ms | 1.48 (-0.03) | 165 (0.61) | 0.24 (0.84) |
| 75th percentile, min 100 ms | 1.08 (0.88) | 197 (0.69) | 0.22 (0.68) |
| 2 × median, min 100 ms | 1.13 (0.97) | 216 (0.81) | 0.23 (0.95) |

The 50 ms minimum let in enough short noise peaks to hide the differences in
rate, which is another reason for the 100 ms minimum. This is one synthetic data set, so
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
| 0 (noise) | - | 81 per min | - | 69 per min |
| 1.5 | 56% (42%) | 56% | 60% (33%) | 44% |
| 2 | 56% (39%) | 51% | 71% (32%) | 31% |
| 3 | 52% (32%) | 41% | 86% (31%) | 11% |
| 4 | 52% (28%) | 31% | 92% (31%) | 2% |

"False" is the share of the found bursts that match no planted one. The threshold's
starts and ends are about 20 ms off at strength 2. The other envelopes, at strength 2:

| envelope | hits (chance) | false | noise alone |
|---|---|---|---|
| wavelets, whole band (default) | 71% (32%) | 31% | 69 per min |
| wavelets, 3 Hz around the peak | 58% (31%) | 40% | 71 per min |
| Hilbert | 43% (15%) | 18% | 22 per min |

The Hilbert envelope of a broad band has more dips, so many bursts fall below
100 ms: it misses more, invents fewer and finds bursts about 60 ms short at each end.
The wavelets blur over about 80 ms, which bridges the dips but also lengthens noise
peaks. The band around the peak does worse here because the planted
bursts are spread over 15-28 Hz. When they stay within 1.5 Hz of one
frequency per region, it does better than the whole band (78% hits and 20% false,
against 71% and 31%).

In noise alone the wavelet method still finds about 1.2 bursts per second of 190 ms, so
always compare with noise (`compare_burst_methods.jl`) before reading a rate or
duration as real. The planted bursts are an assumption (15-28 Hz, median 250 ms,
about one per second), so the numbers are a guide to the methods, not error rates of the
real MEG.

### A higher threshold

Percentiles on 48 planted signals of strength 2, against noise with the same spectrum
(phases shuffled). "Separation" is the median difference from the noise, in units
of the chance spread between two noises.

| percentile | false | hits (chance) | duration, signal / noise (ms) | separation: duration, rate, amplitude | bursts in 240 s |
|---|---|---|---|---|---|
| 75 (default) | 31% | 72% (32%) | 210 / 191 | 3.6, -2.2, 2.1 | 260 |
| 80 | 27% | 64% (26%) | 194 / 178 | 3.4, -1.3, 2.4 | 219 |
| 85 | 22% | 54% (20%) | 177 / 166 | 2.6, -0.3, 2.8 | 171 |
| 90 | 16% | 40% (13%) | 164 / 154 | 2.4, 0.2, 2.7 | 117 |
| 95 | 10% | 22% (7%) | 146 / 140 | 0.8, 0.9, 2.2 | 59 |

A higher threshold makes each burst more likely to be real, but the mean duration and rate
get closer to noise: it cuts long bursts down towards the 100 ms minimum and leaves fewer to
average. The GA fits those statistics, not single bursts, so the default stays at 75.
`./run scripts/threshold_levels.jl` makes the same comparison on MEG recordings.

## The code

The detector is a package of its own in the `ThresholdBursts` folder, with
its own tests and README, and uses nothing from the rest of this repository.
`src/bursts/burst_detection.jl` is the only file that uses it.

```@autodocs
Modules = [JuliaBetaBurstsGA.ThresholdBursts]
```
