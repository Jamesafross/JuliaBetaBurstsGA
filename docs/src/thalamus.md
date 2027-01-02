# Thalamic input

The [slow gate on the noise](gate.md) puts waxing and waning in by hand. This option generates it: a pair of thalamic populations, relay
cells (T) and reticular cells (R), fires in irregular bursts by itself and drives the node.

## The equations

T and R are QIF mean fields like E, I and S. T excites R, R inhibits T through a fast (GABA-A) and a slow (GABA-B) synapse, and R inhibits itself.
Both have a low-threshold (T-type) calcium current ``c``, which lets them fire a burst after they have been inhibited:

```math
\begin{aligned}
\tau_T \dot r_T &= \frac{\Delta_T}{\pi\tau_T} + 2 r_T v_T - (g_A + g_B + c_T)\, r_T \\
\tau_T \dot v_T &= v_T^2 - (\pi\tau_T r_T)^2 + \eta_T + x_T + g_A(V_A - v_T) + g_B(V_B - v_T) + c_T(V_{Ca} - v_T) \\
\tau_R \dot r_R &= \frac{\Delta_R}{\pi\tau_R} + 2 r_R v_R - (g_E + g_R + c_R)\, r_R \\
\tau_R \dot v_R &= v_R^2 - (\pi\tau_R r_R)^2 + \eta_R + x_R + g_E(V_E - v_R) + g_R(V_A - v_R) + c_R(V_{Ca} - v_R)
\end{aligned}
```

```math
c_Y = \bar g_Y\, m(v_Y)^2\, h_Y, \qquad \tau_h \dot h_Y = h_\infty(v_Y) - h_Y, \qquad
m(v) = \frac{1}{1 + e^{-(v - v_m)/k}}, \qquad h_\infty(v) = \frac{1}{1 + e^{(v - v_h)/k}}
```

``h`` recovers slowly while the cells are inhibited, which makes the burst possible. The reversal potentials are
``V_A = -10``, ``V_B = -14``, ``V_E = 10`` and ``V_{Ca} = 12``. The synapses take 3 ms from T to R (one step), 2 and 5 ms for GABA-A
and 80 and 80 ms for GABA-B. ``x_T`` and ``x_R`` are noise with a time constant of 5 ms.

The relay rate goes through two steps of 5 ms, is scaled to mean 0 and SD 1, and is added to the drive of E
with strength ``c_T`` (`cT`), and to that of I with ``c_T / 2``. S gets none. By default nothing goes back from the node to the thalamus; [closing the loop](#Closing-the-loop) adds that.
The pair has random numbers of its own, so the node's noise is the same with and without it. With `cT = 0`, the default, the
node is exactly the one without it, down to the last bit.

## Fitting it

    bfit search --search.start=RUN --search.change=ΔE=1.0 --thalamus.mode=pair --search.out_dir=Search_thalamus

`cT` is then one more parameter of the node, from 0 to 1.5. The fit gets the same extra fitness terms as one with a gate per recording,
and is compared with the same regions, those with long bursts (see [Slow gate on the noise](gate.md)). So run `bfit make_meg_reference` once first. With `"pair"` the strength is the same for all recordings, which are pooled. A gate
and the pair can be used together. Networks can't have either yet.
The search's screen, which works from the equations, does not see the pair: it judges the node as if driven by its own noise alone.

Without a loop only `cT` is fitted. The other parameters (`THALAMIC_PAIR` in `src/model/thalamic_pair.jl`) are fixed, because burst statistics can't
determine 18 more. They are one of 143 pairs, out of 3280 usable random ones, that made irregular bursts by themselves. So they are an example that works,
not measured values.

### A strength per group of people

With `--thalamus.mode=per_recording` every recording has a strength of its own (`cT_1`, `cT_2`, ...), as with a gate per recording: one node,
trials that take turns, and each fitness term the mean over the recordings. The strengths are genes on a log scale from 0.01 to 1.5. For the groups
of people of `bfit subject_groups`, without any gate:

    bfit bg search --search.settings_from=Search_fresh --gate.mode=off --thalamus.mode=per_recording --search.out_dir=Search_thalamus
    bfit thalamus_sweep Search_thalamus Search_fresh

`settings_from` a search from scratch also takes over how large that search was (nodes in the sweep, trials, generations). The second line
gives each person a strength, and puts the misfit next to the one with their gate in `Search_fresh` (which needs `bfit person_gates Search_fresh`).

In 6 random nodes that passed the screen, a strength of 0.1 gave three of them about the burst duration and similarity at 0.3 s of a typical person, with a broad spectrum. But the
bursts' amplitude above noise was then about twice a typical person's, and further off at longer durations.

### A sweep first

    bfit thalamus_sweep Search_groups

takes the node of a fit to groups of people (see [Slow gate on the noise](gate.md)), removes its gate and simulates it with 11 strengths of the thalamic
input times 5 dampings (a factor on `ΔE`). Each person gets the best of these 55, and the misfit is put next to the one with their gate from
`bfit person_gates`. Both have two numbers per person (the column with the strength alone has one), and the same burst terms. The node was fitted with a gate, so a tie speaks for the
thalamus, while a loss may only mean that the node has to be fitted again. The column with the best damping and no thalamic input shows how much of a gain is
not the thalamus.

## Closing the loop

With `--thalamus.mode=loop` cortex also acts back on the thalamus, as cells in layer 6 do. What arrives is E's rate `dL` ms earlier, relative to
its usual one (`resting_rate_E`, without noise), after a synapse of 3 ms. It is a current ``c_L\, y`` onto T and ``r_L c_L\, y`` onto R:

```math
\tau_y \dot y = \frac{r_E(t - d_L)}{\bar r_E} - 1 - y
```

The mean of the cortical input counts as part of ``\eta_T`` and ``\eta_R``. The thalamic cells' T-type current answers to the size of the beta rhythm in E's rate even if
its mean does not change, so strong beta calls up more thalamic bursts, which keep it strong. All of the conduction time is in `dL`, since only the
round trip matters.

    bfit bg search --search.settings_from=Search_fresh --gate.mode=off --thalamus.mode=loop --search.out_dir=Search_loop
    bfit thalamus_sweep Search_loop Search_fresh

Each recording or group has a loop strength of its own (`cL_1`, `cL_2`, ...). The rest is one value for all:

| parameter | what | range | start |
| --- | --- | --- | --- |
| `cL_1`, `cL_2`, ... | strength of the loop, 0 is one-way | 0-8 | 1.5 |
| `cT` | strength of the input to the node | 0.01-1.5 | 0.1 |
| `rL` | current onto the reticular cells / onto the relay cells | 0-8 | 4 |
| `dL` | round trip | 10-90 ms | 40 |
| `τsT` | synapse of the relay cells onto the node, each of two stages | 1-12 ms | 10 |
| `τhT` | recovery of the T-type current | 80-350 ms | 150 |
| `τAT` | decay of GABA-A from reticular onto relay cells | 4-16 ms | 5 |

Where the ranges come from is in `THALAMIC_LOOP_BOUNDS` ([src/types.jl](https://github.com/jamesafross/JuliaBetaBurstsGA/blob/main/src/types.jl)). With other time constants the relay rate has another
mean and SD, so these are measured first, from two minutes of the pair alone (`relay_rate_of`). `cT` stays in SDs.

`thalamus_sweep` on such a fit gives each person a loop strength, instead of a strength of the input. The best of 22 loop strengths (0 to 8), 12 dampings and no thalamic input is taken,
with the range each person's regions allow. The best ones are simulated again with other random numbers, so that the comparison with the gate does not depend on lucky matches.
A node whose activity runs away in any trial of that repeat is not used, and the people who had it get their next best. It also tries round trips
of 10, 14, 20 and 28 ms, without fitting the node again. If the fitted round trip is longer than 20 ms, it ends with the command for a new fit that keeps
it below that, from the best start it found at 14 ms. Running it again simulates only grid points that are not in `grid.csv` yet.

What small tests on two damped nodes showed (not fits):

- More loop strength gives longer bursts with a broad spectrum still: from 200 to 267 ms between strength 0 and 4. Above that beta becomes a clock,
  which `beta_spread` in the fitness punishes.
- A slower synapse onto the node makes bursts less tall for their duration. At bursts 38 ms longer than noise, amplitude above noise was 0.026 with `τsT` 10,
  against 0.040 for 36 ms with 5 ms (55 people, 90th percentile: 37 ms and 0.023).
- The T-type current's recovery sets how long beta stays strong: with 50 ms instead of 150 the envelope's similarity at 0.3 s fell from 0.055 to 0.014.
- GABA-B's time constant made no difference between 40 and 200 ms per stage. So it is not fitted.
- With `rL` near 4 it worked for round trips of about 30-60 ms, hardly at 24 or 80, and not at 14. With less onto the reticular cells, or a stronger loop, it also worked at
  shorter ones. At 14 ms, bursts were 15 ms longer than noise with `rL` 2.5 and `cL` 5, 66 ms with `cL` 8, and 48 ms with `rL` 1 and `cL` 5. One-way input gave 8 ms.
- A round trip of 38 ms is as long as the slow layer 6 cells would make it: one way from cat motor cortex takes them 32 ms on average, but most of them are silent
  at rest. The faster ones take 9 ms ([Sirota et al. 2005](https://pmc.ncbi.nlm.nih.gov/articles/PMC6724793)). `--thalamus.max_round_trip=20` keeps a fit to those.
- With strong loops the thalamic cells fire volleys of 0.1 ms or less. Until 1 January 2027 the pair's fixed step of 0.04 ms could not follow these and the trial
  ended in infinity, in up to 40 of 40 trials, while E was calm. Now the step is cut during a volley, and none did. Statistics of trials that did not end that way are the same.
- The input from E onto the pair has no upper limit. With [standard AMPA kinetics](https://sites.pitt.edu/~phase/bard/bardware/classes/synapse/node6.html) (opening 1.1 per mM and ms,
  closing 0.19 per ms) and pulses of 1 mM for 1 ms ([Destexhe et al. 1994](https://isn.ucsd.edu/courses/beng260/reading/Destexhe_Sejnowski_al_1994_jcns.pdf)) AMPA synapses are half saturated at about 170 spikes/s, far above E's rate, so a limit would do little.
- The input to the relay cells lengthens bursts, and that to the reticular cells holds this back.
- The loop amplifies the bursts the pair makes by itself. With five other pairs, at one setting, it did little.
- It has no memory over 1 s or more.

## What small tests showed

- In 20 of those pairs, taking out the T-type current or GABA-B, or cutting the noise to 0.3 of its size, removed most of the bursting.
- 24 pairs driving a damped node gave a median burst duration of 215 ms at `cT` 0.4 and 233 ms at 0.8. That is 25 and 43 ms above
  noise with the same spectrum, with beta spread over 15.6 and 16.3 Hz.
- The events are short, with a median of 16 ms, so strong input makes the signal spikier than most MEG regions.
- It can't give waxing and waning over seconds, which one of the three recordings has. That needs the gate.

## Published models, and how this one differs

- **T-type current:** its slow recovery during inhibition follows Huguenard & McCormick (1992, *J Neurophysiol* 68:1373). Here it follows the
  mean voltage of the population. In real cells it follows each cell's own. This has not been checked against spiking cells.
- **Beta events from thalamic input:** Sherman et al. (2016, *PNAS* 113:E4885, [doi:10.1073/pnas.1604135113](https://doi.org/10.1073/pnas.1604135113))
  and Law et al. (2022, *Cereb Cortex* 32:668, [doi:10.1093/cercor/bhab221](https://doi.org/10.1093/cercor/bhab221)) get them in a detailed cortical column from two
  nearly simultaneous inputs, a broad one of about 100 ms and a strong one of about 50 ms, timed by hand. Here the pair times
  them, they are shorter, and there are no cortical layers.
- **Thalamic mean field:** Overwiening et al. (2024, *PLoS Comput Biol* 20:e1012262, [doi:10.1371/journal.pcbi.1012262](https://doi.org/10.1371/journal.pcbi.1012262))
  use adaptive exponential neurons, which burst in a sleep-like state. Here the cells are quadratic integrate-and-fire with a T-type current, and noise makes the bursts irregular.
- **Corticothalamic loop:** in Freyer et al. (2011, *J Neurosci* 31:6353, [doi:10.1523/JNEUROSCI.6693-10.2011](https://doi.org/10.1523/JNEUROSCI.6693-10.2011)) cortex feeds back to
  thalamus, and alpha bursts come from a subcritical Hopf bifurcation, with noise in the relay cells that grows with the feedback. Here the loop is optional, the noise is
  constant, and the pair bursts by itself.
- **Bursts when awake:** in awake monkeys 17-27% of spikes in higher-order thalamic nuclei are in bursts, but under 4% in first-order ones
  (Ramcharan et al. 2005, *PNAS* 102:12236). So the mechanism is more plausible for some cortical regions than for others.
