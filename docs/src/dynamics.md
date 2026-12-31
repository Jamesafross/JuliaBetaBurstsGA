# Drive plane: bifurcations and noise

Where does a fitted phenotype sit relative to bifurcations, and how does
the noise move it about? This analysis keeps every parameter at its fitted
value and varies only the two drives, η\_0E and η\_0I.

The noise sits in those same two terms. The Ornstein-Uhlenbeck inputs xE
and xI are added to the vE and vI equations exactly where η\_0E and η\_0I
are. So at any moment the noisy model is the noise-free model with its
drives moved to (η\_0E + xE, η\_0I + xI), and the noise is a random walk
of the *effective drive* across the (η\_0E, η\_0I) plane. The spread of
that walk is the OU standard deviation σ √(τx / 2) of each input.

## Running it

The analysis has its own environment, because it needs BifurcationKit,
HomotopyContinuation and ForwardDiff on top of the GA's packages:

    julia --project=dynamics -e 'using Pkg; Pkg.instantiate()'   # first time only
    julia --project=dynamics -t auto dynamics/analyse_drive_plane.jl GA_data/generations/Gen50/Phenotype1/phenotype1.json
    julia --project=dynamics dynamics/test_dynamics.jl            # tests

It accepts any `phenotype<i>.json` (from GA\_data, CMAES\_data or Sweep\_data).
Options: `--grid=41` (points per side of each map), `--window=4` (half-width
of the local map, in noise SDs), `--trials=4 --seconds=60` (noisy trials
for the burst figures) and `--no-scan` (skip the slowest part, the burst
scan across the Hopf). With 4 threads a full run takes about 15 minutes.
The figures, `steady_states.txt`, `burst_stats_across_hopf.csv` and
`summary.txt` (the numbers in words) are written to
`runs/dynamics_output/<phenotype file name>/`.

The code is in `dynamics/src/`:

| file | what it does |
|---|---|
| `deterministic_model.jl` | the noise-free skeleton (12 variables), its Jacobian, the noise SD on each drive |
| `steady_states.jl` | every steady state and its eigenvalues (see below) |
| `attractors.jl` | where simulations from many starting states settle: a steady state or a limit cycle |
| `drive_plane.jl` | all of the above at every point of a (η\_0E, η\_0I) grid |
| `drive_scans.jl` | one-drive bifurcation diagrams; burst statistics along a line across the Hopf |
| `continuation.jl` | Hopf and fold curves by numerical continuation (BifurcationKit) |
| `noisy_trajectories.jl` | noisy trials recorded in full (state, effective drive, output) and their HMM bursts |
| `plots.jl` | the figures |

## How we know every steady state has been found

At a steady state, each synaptic pair settles at g = p = κS × (presynaptic
rate). Each rate equation then gives the membrane potential from the rate:

    vE = (gEE + gEI + κVEE + κVEI) / 2 − ΔE / (2π τE rE)
    vI = (gII + gIE + κVEI + κVII) / 2 − ΔI / (2π τI rI)

Rates can't be 0, because the Δ terms would be left over. Substituting
these into the vE and vI equations leaves **two equations in two unknowns,
rE and rI**. Multiplying by rE² rI and rI² rE clears the 1/r terms and gives
two polynomials of degree 5. Polynomial homotopy continuation
(HomotopyContinuation.jl) finds every isolated root of a polynomial
system. We keep the real roots with both rates positive and polish each
one with Newton's method.

Homotopy paths can occasionally jump. In testing, a single solve missed the
root at 3 of 1681 grid points. So two solves with different random start
systems are pooled, and two independent checks are run:

- a dense scan of the (rE, rI) plane (log-spaced, 1e-6 to 100) for cells
  where both reduced equations change sign, each polished by Newton. This
  runs at **every point of every map**, and `summary.txt` reports how many
  points agree. In the example, all 1681 of 1681 points agree on both maps.
- Newton's method on the full 12-variable system from 2000 random starts,
  at the fitted point. It finds nothing the homotopy missed.

There is one blind spot: a continuum of steady states, which needs exactly
degenerate parameters and does not happen at generic fitted values.

Stability comes from the eigenvalues of the 12 × 12 Jacobian (ForwardDiff).
The maps show the **oscillatory mode**, the complex eigenvalue pair with the
largest real part. This is the resonance that noise rings. Its damping
−Re λ (1/s) is how fast a ring dies away and is 0 at a Hopf. Its frequency
is Im λ / 2π (Hz).

Steady states alone can't show a stable steady state and a stable
oscillation existing together (as beside a subcritical Hopf). So at every
grid point the noise-free model is also simulated from rest and from each
steady state pushed small and large distances, and the program records
where each run settles.

## The figures

**`drive_plane_local.png`**: the plane within ±4 noise SDs of the fitted
drives (red star). Dotted ellipses are 1, 2 and 3 noise SDs, and grey dots
are samples of the effective drive from the noisy trials. Black curves are
Hopf curves from continuation; dashed purple curves are folds. The panels
are: the damping of the oscillatory mode (blue: rings and dies away; red:
grows into an oscillation; the thin black line is where it is zero); its
frequency, with 13 and 30 Hz outlined in orange; what the noise-free model
settles into (one stable state, an oscillation, both together, two stable
states); and P(burst | effective drive), the fraction of HMM-burst samples
among samples whose drive over the previous 100 ms fell in each cell.

**`drive_plane_wide.png`**: the same maps over the GA's bounds for both
drives, to show how far away other bifurcations are.

**`one_drive_diagrams.png`**: one drive varied with the other fixed. It
shows the output at every steady state (solid: stable; faint crosses:
unstable), limit-cycle min/max from simulation (orange), Hopf (diamond)
and fold (square) points, and the fitted drive ± 2 noise SDs (grey band).

**`phase_portrait.png`**: the noisy path, coloured by HMM burst (orange) or
no burst (blue), drawn over noise-free trajectories, steady states and
limit cycles, in the (vE, rE) and (vE, vI) planes.

**`bursts_in_state_space.png`**: six seconds of output with bursts shaded,
the effective drives below, and how far the state is from the steady state
inside and outside bursts.

**`burst_stats_across_hopf.png`**: the mean drives moved along the line
across the Hopf (the direction in which the damping falls fastest), from
−3 to +3 noise SDs, at 0.5×, 1× and 2× the fitted σ. The dashed line marks
the Hopf. Mean ± SD over trials.

## Example

`dynamics/example_phenotype.json` is a **stand-in**, not one of the real GA
fits. It is the best of 178 random phenotypes with a beta-band resonance,
scored with the GA fitness on 8 × 30 s trials (fitness 2.6). Its figures
are below and its full `summary.txt` is in
[`assets/dynamics/example_summary.txt`](assets/dynamics/example_summary.txt).

![drive plane](assets/dynamics/drive_plane_local.png)

What it shows:

- **There is one steady state, and it is a stable focus that rings at
  27.5 Hz.** The three methods agree at every grid point. Its damping is
  0.036 /s, which is almost zero, so the fit sits on a Hopf curve. The
  curve runs almost flat in η\_0E. Raising η\_0I by 0.03 noise SDs
  (or η\_0E by 0.2) tips it into a sustained oscillation.
- **The Hopf is subcritical.** Simulations find a large 27 Hz cycle that
  coexists with the stable steady state in a thin strip just below the
  Hopf curve, and the fitted point lies in that strip. Above the curve
  only the oscillation is left.
- **The noise is large compared with these distances.** The effective drive
  spends about 42% of the time on the oscillating side of the Hopf. So the
  noisy model is neither a pure quasi-cycle (noise ringing a damped focus
  that stays well clear of the Hopf) nor clean switching between two
  well-separated attractors. It wanders back and forth across a
  subcritical Hopf with a narrow bistable strip.
- **HMM bursts are not "being past the Hopf".** P(burst) is 0.29 when the
  effective drive is on the damped side and 0.19 past it. In bursts, the
  drive to I over the previous 100 ms is 0.27 noise SDs *lower* on
  average. Past the Hopf, the frequency rises above 30 Hz and the
  oscillation becomes sustained. The HMM works on z-scored data, so a
  steady oscillation does not stand out as bursts. The bursts it calls
  are transient swells in the beta band, which come mostly when the drive
  drops back onto the damped, more beta side of the curve.
- **Moving the mean drive across the Hopf mostly changes burst power.**
  Power falls steadily from about 0.9–1.0 at −3 SD to 0.3–0.4 at +3 SD.
  Burst rate rises a little, from about 0.8–1.2 to 1.2–1.4 per second, and
  duration shows no clear trend at 1× σ. Doubling σ shortens bursts
  (about 165–230 ms against 210–240 ms) and lowers the time spent in
  bursts below the fit.

These points describe the stand-in. Run the script on the real fits to
see whether they sit near a Hopf in the same way.

![one drive at a time](assets/dynamics/one_drive_diagrams.png)
![bursts in state space](assets/dynamics/bursts_in_state_space.png)
![burst statistics across the Hopf](assets/dynamics/burst_stats_across_hopf.png)
![phase portrait](assets/dynamics/phase_portrait.png)
![wide drive plane](assets/dynamics/drive_plane_wide.png)

## Caveats

- **Sample the model fast enough.** The noisy trials here are recorded at
  500 Hz and then filtered down to 100 Hz inside HMMMAR, the same way as
  the MEG. If the output is recorded at 100 Hz, HMMMAR has nothing to
  downsample and skips its anti-alias filter. Any oscillation above 50 Hz
  then folds into the beta band: a 78 Hz mode shows up at 22 Hz. The GA
  recorded at 100 Hz until 12 December 2026 (`[solver] sampling_rate`, now
  500). A fit from before then whose frequency map shows a mode above
  50 Hz probably fitted aliased gamma.
- The "effective drive" picture assumes the model follows its drive
  quickly. The OU inputs have τx = 10–60 ms, which is comparable to a beta
  cycle, so the model also lags its drive. That is why the burst maps use
  the drive averaged over the previous 100 ms.
- Coexisting oscillations are found by simulation from a fixed set of
  starts, so a very small region of bistability could be missed. Unstable
  limit cycles are not computed.
- Some continuation curves stop near Bogdanov-Takens points (BifurcationKit
  warns about these). The zero-damping contour on the heatmap is an
  independent check on the Hopf curves.
