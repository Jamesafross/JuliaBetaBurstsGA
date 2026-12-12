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

- beta (13-30 Hz) amplitude envelope correlation (AEC), with the signals
  orthogonalised first as MEG leakage correction requires (pairwise by
  default, or symmetric/none), envelopes averaged in 1 s windows;
- burst coincidence: how much more often two regions are in their HMM burst
  state at the same time than chance (1 = chance), and their burst overlap;
- similarity: correlation of the upper triangles of model vs MEG, and of
  each vs the structure.

## Steps

    julia --project=. scripts/download_connectome.jl                       # once: data/connectome/
    julia --project=. -t auto scripts/meg_functional_connectivity.jl data  # once: MEG FC from your .mat files
    julia --project=. -t auto network.jl --model.phenotype=GA_data/Gen40   # one network run
    julia --project=. -t auto scripts/network_sweep.jl                     # coupling × velocity sweep

Settings are in `network.toml` (checked like config.toml; override any key
with `--section.key=value`). The HMM settings come from `[hmm]` in
config.toml. `model.phenotype` takes a `phenotype<i>.json` file or a
`GA_data/Gen<g>` folder (its best phenotype by mean fitness).

- The MEG script prints how well the structure matches the MEG AEC for both
  region orders (`"nottingham"`: all left then all right; `"aal"`: left and
  right alternate). Set `connectome.region_order` to the one that fits.
- `network.jl` writes `Network_data/run_<time>/`: `summary.txt`,
  `connectivity.png` (structure, model and MEG matrices), `burst_stats.csv`
  per region, and the simulation and matrices as `.jld2`.
- `scripts/network_sweep.jl` runs every `[sweep]` combination of global
  coupling and velocity (shorter runs, grid points in parallel) and writes
  `Network_data/sweep_<time>/sweep_results.csv` and a map per measure
  (`model_vs_meg_aec.png` is the one to look at).

A 240 s run of 78 regions takes about a minute to simulate and a few more to
analyse (the HMM per region). A 60 s sweep point without bursts takes about
20 s per thread.

## What to tune

- `coupling.global_coupling` (G): the main knob. Around 0 the regions are
  independent (AEC ≈ 0); as G grows the AEC rises and starts to follow the
  structure; too strong and the network locks into one regime (or blows up).
  Look for the G where the model-vs-MEG AEC similarity peaks, at a mean AEC
  close to the MEG's.
- `coupling.conduction_velocity` (v): sets the delays (median tract 162 mm,
  so 16 ms at 10 m/s). Delays comparable to the beta period change which
  regions synchronise; try 2-20 m/s, and `inf` for no delays.
- `coupling.to_inhibitory`: a share of the long-range input onto the
  inhibitory population (feed-forward inhibition), 0 by default.
- `connectome.weight_transform` / `weight_normalisation`: how the streamline
  counts become weights (log and average total input 1 by default).
- `[heterogeneity]` (off by default): regional differences in the
  parameters, either a random spread of chosen parameters (as a fraction of
  their GA range) or a scaling by a regional map from a file
  (`p = p0 * (1 + scaling * map)`, map rescaled to [0, 1]), to let the spread
  of burst statistics across regions match the MEG.

Code: `src/network/` (`connectome.jl`, `network_model.jl`,
`regional_heterogeneity.jl`, `functional_connectivity.jl`,
`network_analysis.jl`, `network_config.jl`, `network_plots.jl`), loaded by
`init_network.jl`. Connectome source and licence: `data/connectome/README.md`.
