# ThresholdBursts

Finds bursts in a signal by amplitude threshold: beta amplitude from Morlet
wavelets, threshold at the 75th percentile, minimum duration 100 ms, after
Tinkhauser et al. (2017, [Brain 140:2968](https://academic.oup.com/brain/article/140/11/2968/4430808))
as applied to resting MEG by Pauls et al. (2022,
[NeuroImage 257:119308](https://doi.org/10.1016/j.neuroimage.2022.119308)). It knows nothing about the rest of
this repository and needs only DSP.jl and Statistics.

```julia
using ThresholdBursts

result = detect_bursts(data, 600)          # data: recordings × time at 600 Hz
result.duration                            # mean burst duration of each recording (ms)
result.rate                                # bursts per second
result.amplitude                           # mean peak envelope (in SDs of the signal)
result.interval                            # mean gap between bursts (ms)
result.burst_mask                          # recordings × time, true during a burst

detect_bursts(data, 600; percentile = 90, min_duration_ms = 50)
detect_bursts(data, 600; rule = :median, median_multiple = 2)
detect_bursts(data, 600; peak_halfwidth = 3)       # only around each signal's own beta peak
detect_bursts(data, 600; envelope = :hilbert)      # band-pass filter and Hilbert envelope
one = detect_bursts(data[1, :], 600)       # one signal: also gives one.bursts, the sample ranges
```

`?detect_bursts` lists every setting. Which rule to use:

- `:percentile` (default, 75th): the usual choice in the literature. The
  share of time above threshold is fixed, so rate and duration trade off
  against each other and every signal has "bursts", even a steady rhythm.
- `:median`: a multiple of the median envelope. The share of time in bursts
  is free to differ between recordings, and a steady rhythm has none.

Tests: `julia --project=ThresholdBursts -e 'using Pkg; Pkg.test()'`.

## Moving it to its own repository

The folder is already laid out as a Julia package. Copy it to a new
repository (`git subtree split --prefix=ThresholdBursts` keeps the history),
add it to JuliaBetaBurstsGA with `Pkg.add(url = ...)`, and replace the
`include` and `using .ThresholdBursts` lines at the top of
`src/bursts/burst_detection.jl` with `using ThresholdBursts`.
