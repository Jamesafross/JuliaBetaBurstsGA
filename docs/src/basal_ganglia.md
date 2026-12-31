# Basal ganglia loop

In Parkinson's disease, beta bursts in the subthalamic nucleus (STN) last longer without dopaminergic medication. This option closes a loop
around the node: its E population drives STN, STN and the external globus pallidus (GPe) act on each other, and STN acts back on E.
Losing dopamine is one parameter.

## The equations

S and G are the rates of STN and GPe in spikes/s, and the model is the one of Holgado, Terry & Bogacz (2010,
*J Neurosci* 30:12340, [doi:10.1523/JNEUROSCI.0817-10.2010](https://doi.org/10.1523/JNEUROSCI.0817-10.2010)):

```math
\begin{aligned}
\tau_S \dot S &= F_S\big(w_{CS}\, C(t - 5.5) - w_{GS}\, G(t - 6)\big) - S \\
\tau_G \dot G &= F_G\big(w_{SG}\, S(t - 6) - w_{GG}\, G(t - 4) - w_{XG}\, \mathrm{Str}\big) - G
\end{aligned}
\qquad F(x) = \frac{M}{1 + \frac{M - B}{B}\, e^{-4x/M}}
```

with delays in ms, ``\tau_S = 6`` and ``\tau_G = 14`` ms, highest rates ``M`` of 300 and 400, and rates without input ``B`` of 17 and 75 spikes/s.
The striatum fires at a constant 2 spikes/s. In the paper cortex is a constant 27 spikes/s. Here that is its mean, and it follows
the node: ``C = 27\, r_E / \bar r_E``, where ``\bar r_E`` is E's rate at rest without the loop.

| connection | health | parkinsonism |
| --- | --- | --- |
| STN to GPe, ``w_{SG}`` | 19.0 | 20.0 |
| GPe to STN, ``w_{GS}`` | 1.12 | 10.7 |
| GPe to GPe, ``w_{GG}`` | 6.60 | 12.3 |
| cortex to STN, ``w_{CS}`` | 2.42 | 9.2 |
| striatum to GPe, ``w_{XG}`` | 15.1 | 139.4 |

`kD` moves all five together, in proportion, from health (0) to parkinsonism (1). The strengths come from table 3 of the paper, fitted there mostly to monkeys.

STN then takes ``c_B\,(S(t - 21.5) - S_0)`` off the drive of E, where ``S_0`` = 18.1 spikes/s is STN's rate at rest in health. The delay and the sign are those of the STN-to-cortex
connection of Pavlides, Hogan & Bogacz (2015, *PLoS Comput Biol* 11:e1004609, [doi:10.1371/journal.pcbi.1004609](https://doi.org/10.1371/journal.pcbi.1004609)).
It stands for the output nucleus (GPi) and the thalamus. `stn_above_rest` is the only thing it takes from the basal ganglia, so
thalamic populations can replace the fixed delay later.

`cB` and `kD` are parameters of the node (`MassModelParameters`). With `cB = 0`, the default, there is no loop and the node is exactly the one without it.
The loop has no noise of its own. It works in single nodes, not in networks, and the search and the GA do not fit it: cortical MEG alone can't determine it.

## Fitting it to patients

    bfit basal_ganglia_fit RECORDINGS [NODE]

takes recordings of STN and motor cortex together, ON and OFF medication, and asks whether a further loss of dopamine explains OFF
better than a change of the drive to cortex. Both explanations have the same number of parameters. The top of the script says how. On four made-up recordings
from the model, two of each kind, it found the right one every time, with the right parameters.

`RECORDINGS` holds one `.mat` file per hemisphere with the vectors `stn_on`, `stn_off`, `ctx_on` and `ctx_off` (any unit, but the same one ON and OFF; NaN in gaps) and their
sampling rate `fs` in Hz, which must be above 96.

## What small tests showed

With the node `config/nodes/damped_beta.json`:

- STN and GPe alone, with cortex constant, start to oscillate at `kD` 0.3, at 27 Hz falling to 20 Hz at 1, as in the paper.
- With `cB` 0.06, `kD` from 0 to 0.2 lengthens STN bursts from 204 to 328 ms (one threshold for both). Cortical bursts stay at 194-197 ms.
- With much more of either, the loop runs as a steady rhythm, not in bursts. At `kD` 1 it always did for `cB` of 0.03 and more.
- The delay back to cortex matters: with 30 ms there was no lengthening, and with 15 ms a 31 Hz rhythm took over.
- The mean rate of STN falls, from 18 to 15 spikes/s at `kD` 0.2. In parkinsonian monkeys it rises.

**It does not replace the [slow gate](gate.md)** in healthy people. Close to the start of its own rhythm the loop does make bursts longer than noise with the same spectrum
(12 trials of 120 s, no gate where there is a loop):

| | burst duration | above noise | envelope similarity at 0.3, 0.5, 1 s | beta spread | beta frequency when strong |
| --- | --- | --- | --- | --- | --- |
| node alone | 195 ms | 3 ms | 0.00, 0.00, -0.01 | 14.0 Hz | +0.1 Hz |
| gate, 0.5 s, depth 0.22 | 244 ms | 51 ms | 0.07, 0.06, 0.01 | 14.0 Hz | +0.5 Hz |
| gate, 2 s, depth 0.22 | 247 ms | 54 ms | 0.11, 0.10, 0.06 | 14.0 Hz | +0.5 Hz |
| loop, `cB` 0.18, `kD` 0, ΔE 1.34 | 232 ms | 32 ms | 0.01, 0.01, 0.00 | 13.5 Hz | +1.3 Hz |

That row is among the best of 260 random settings, simulated again with new noise. The loop remembers for a few cycles of beta, not for half a second.
