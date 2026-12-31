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
with strength ``c_T`` (`cT`), and to that of I with ``c_T / 2``. S gets none, and nothing goes back from the node to the thalamus.
The pair has random numbers of its own, so the node's noise is the same with and without it. With `cT = 0`, the default, the
node is exactly the one without it, down to the last bit.

## Fitting it

    bfit search --search.start=RUN --search.change=ΔE=1.0 --thalamus.mode=pair --search.out_dir=Search_thalamus

`cT` is then one more parameter of the node, from 0 to 1.5. The fit gets the same extra fitness terms as one with a gate per recording,
and is compared with the same regions, those with long bursts (see [Slow gate on the noise](gate.md)). So run `bfit make_meg_reference` once first. With `"pair"` the strength is the same for all recordings, which are pooled. A gate
and the pair can be used together. Networks can't have either yet.
The search's screen, which works from the equations, does not see the pair: it judges the node as if driven by its own noise alone.

Only `cT` is fitted. The other parameters (`THALAMIC_PAIR` in `src/model/thalamic_pair.jl`) are fixed, because burst statistics can't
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
  thalamus, and alpha bursts come from a subcritical Hopf bifurcation. Here there is no feedback.
- **Bursts when awake:** in awake monkeys 17-27% of spikes in higher-order thalamic nuclei are in bursts, but under 4% in first-order ones
  (Ramcharan et al. 2005, *PNAS* 102:12236). So the mechanism is more plausible for some cortical regions than for others.
