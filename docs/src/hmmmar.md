# How HMMMAR.jl is used

- `Project.toml` lists `HMMMAR` with a git source (`[sources]`), so
  `Pkg.instantiate()` installs it from GitHub at the `main` branch.
  To work on both at once, use a local checkout instead:
  `julia --project=. -e 'using Pkg; Pkg.develop(path="../julia_hmmmar")'`.
- `src/bursts/hmm_bursts.jl` imports `HMMMAR.hmm_burst_detect_and_stats` and
  wraps it as `hmm_burst_stats(data, fs)` (rows × time → per-row burst
  duration, power, rate and interval). Settings come from `[hmm]` in
  config.toml.
- GA: `src/ga/evaluate_generation.jl` simulates each phenotype's trials and
  calls `run_hmm_on_phenotype`, which runs `hmm_burst_stats` on the trials
  (one HMM per trial, threaded) and writes `pop_current_burst_*.txt`.
- MEG: `scripts/make_meg_reference.jl` runs the same `hmm_burst_stats` on
  each MEG file (one HMM per region) and writes `meg_data/real_data_*.txt`.
- `src/ga/fitness.jl` compares the two with Wasserstein distances.

To use a newer HMMMAR after it changes: `julia --project=. -e 'using Pkg; Pkg.update("HMMMAR")'`.
