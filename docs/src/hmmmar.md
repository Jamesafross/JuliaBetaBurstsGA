# How HMMMAR.jl is used

The HMM is the default way of finding bursts; the other is the [Threshold burst method](@ref).

- `Project.toml` lists `HMMMAR` with a git source (`[sources]`), so
  `Pkg.instantiate()` installs it from GitHub at the `main` branch.
  To work on both at once, use a local checkout instead:
  `julia --project=. -e 'using Pkg; Pkg.develop(path="../julia_hmmmar")'`.
- `src/bursts/hmm_bursts.jl` imports `HMMMAR.hmm_burst_detect_and_stats` and
  wraps it as `hmm_burst_stats(data, fs)` (rows × time → per-row burst
  duration, power, rate and interval). Settings come from `[hmm]` in
  `config/ga/bursts.toml`.
- GA: `src/fitness/evaluate_generation.jl` simulates each phenotype's trials and
  calls `burst_stats`, which with `[bursts] method = "hmm"` runs `hmm_burst_stats`
  on them (one HMM per trial, threaded), and writes `pop_current_burst_*.txt`.
- MEG: `scripts/meg/make_meg_reference.jl` runs the same `hmm_burst_stats` on
  each MEG file (one HMM per region) and writes `meg_data/real_data_*.txt`.
- `src/fitness/fitness.jl` compares the two with Wasserstein distances.

To use a newer HMMMAR after it changes: `julia --project=. -e 'using Pkg; Pkg.update("HMMMAR")'`.

## Speed of the HMM fits

The HMM fits are most of the run time (about 85% of a phenotype's time;
the simulation is the rest). Two things make them faster:

- **HMMMAR reuses its scratch memory** between training cycles instead of
  allocating it again each time. This gives exactly the same results and was
  2.1× faster on 10 random phenotypes × 8 trials × 240 s (93 s → 44 s on 4
  threads). Nothing to set: it comes with the newer HMMMAR.
- **`init_repeats` and `tolerance` in `[hmm]`** set how hard each fit works.
  The HMM-MAR defaults are 5 and 1e-5 (used when the keys are left out);
  `config/ga/bursts.toml` sets `tolerance = 1e-4` (chosen 2026-12-12). Measured on 40 random phenotypes (good, poor and odd ones,
  8 trials × 240 s each) against the defaults:

  | Setting | Speed | Per-trial correlation (duration / power / rate) | Mean change in fitness [95% CI] | Same top 10 |
  |---|---|---|---|---|
  | defaults, other HMM seed (noise) | 1.0× | 0.977 / 0.995 / 0.837 | +2.2% [−3.2, +7.5] | 10/10 |
  | `tolerance = 1e-4` | 1.3× | 1.000 / 1.000 / 0.993 | −0.5% [−1.4, +0.4] | 9/10 |
  | `init_repeats = 3` | 1.3× | 0.984 / 0.997 / 0.980 | +0.1% [−0.8, +1.0] | 10/10 |
  | `init_repeats = 2` | 1.5× | 0.977 / 0.996 / 0.955 | +0.6% [−0.8, +2.0] | 9/10 |
  | `init_repeats = 2`, `tolerance = 1e-4` | 1.7× | 0.977 / 0.996 / 0.954 | +0.4% [−1.1, +1.9] | 9/10 |
  | `init_repeats = 1` | 1.4× | 0.960 / 0.992 / 0.859 | +6.4% [+0.0, +12.8] | 10/10 |

  Apart from `init_repeats = 1`, every change is smaller than the change from
  just reseeding the HMM, and no statistic moves on average (every 95%
  interval includes 0). `init_repeats = 1` raised the burst rate by about 6%
  on average, so it is not recommended.

  The MEG reference is made with the same `[hmm]` settings, so rerun
  `scripts/meg/make_meg_reference.jl` after changing them.

Warm starts (starting a fit from an earlier fit) were not added: starting
from a parent phenotype's or the MEG's states could pull the results towards
them.
