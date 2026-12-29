# Spike-frequency adaptation of E

In a node with three populations, E has spike-frequency adaptation: a slow potassium current that E's own firing
builds up and that then lowers its drive. The model is that of

> R. Gast, H. Schmidt & T. R. Knösche (2020). A mean-field description of bursting dynamics in spiking neural
> networks with short-term adaptation. *Neural Computation* 32(9):1615-1634.
> [doi:10.1162/neco_a_01300](https://doi.org/10.1162/neco_a_01300)

**Cite it wherever results from this node are used.** They derived it for the same mean field of quadratic
integrate-and-fire (QIF) neurons that this model is built on (Montbrió, Pazó & Roxin 2015):

    τE  dvE/dt = (all terms as before) - AE
    τAE dAE/dt = BE
    τAE dBE/dt = κAE rE - 2 BE - AE

So `AE` is `κAE rE` smoothed with the paper's kernel, `t exp(-t/τAE) / τAE²`. `κAE` is the paper's α and `τAE` its τ_A.
`rE` is per ms: at 10 Hz, `κAE = 100` lowers E's drive by 1. The two variables are the last two of the 27 in the state.

## What differs from the paper

| | Gast et al. 2020 | here |
| --- | --- | --- |
| equations of the adaptation | above | the same |
| rest of the node | one excitatory population | E, I and S. Only E adapts |
| synapses | instantaneous current, `J r` | conductances with their own time courses |
| input | constant, or a brief pulse | each population has Ornstein-Uhlenbeck noise |
| units | τ = 1, Δ = 2 | ms. The paper's α of 1 is `κAE = α τE √(ΔE/2)`: about 16 for node #10 (τE 33 ms, ΔE 0.5) |
| strength | α = 1 in the bursting example | 50-500, from how much pyramidal cells adapt, so mostly stronger |
| time constant | 10 membrane time constants | 50-200 ms, 1.4 to 13 membrane time constants |
| what makes bursts | strong recurrent excitation and adaptation take turns | recurrent excitation is weak, so that mechanism is hardly there |

The time constant matters most. In the paper each neuron adapts to its own spikes, and replacing that by one `AE` for the
population assumes that adaptation is much slower than the membrane (they use ten times). Our E has a slow membrane (15-35 ms), so with
measured adaptation times that is only partly true. To see what it costs, E was simulated as 5000 spiking QIF neurons that
adapt one by one, with I and S as they are (4 runs of 40 s against 16 of the mean field, node #10):

| κAE, τAE | mean rate, spiking / mean field | size of the rhythm | burst duration (ms) |
| --- | --- | --- | --- |
| none | 17.0 / 17.1 Hz | 0.148 / 0.151 | 266 / 259 |
| 100, 100 ms | 13.5 / 13.5 | 0.175 / 0.156 | 266 / 242 |
| 150, 50 ms | 12.0 / 12.0 | 0.166 / 0.161 | 205 / 213 |
| 60, 20 ms | 14.6 / 14.8 | 0.153 / 0.179 | 248 / 301 |

(These durations are of the synaptic signal without E's voltage, so they are not those of the fit.) At 20 ms the mean field
overstates the rhythm and the bursts, so `τAE` starts at 50 ms. For faster adaptation, Chen & Campbell (2022, arXiv:2203.08341) derive
a mean field that does not assume it is slow.

Two more simplifications, both also in the paper: the current is subtracted from the drive instead of being a conductance with
potassium's reversal potential, and it rises over `τAE` instead of jumping at each spike.

The bounds and their sources are at `THREE_POPULATION_BOUNDS` in `src/types.jl`.

## What it does

It does **not** switch beta on and off, which is what it was added to test (29 Dec 2026). Node #10 of `CMAES_three_slow`, `τAE` 100 ms,
nothing refitted, 8 x 120 s:

| κAE | E, I, S rates (Hz) | rhythm (Hz) | bursts (ms) | noise with the same spectrum (ms) | excess (ms) |
| --- | --- | --- | --- | --- | --- |
| 0 | 17.1, 10.2, 26.8 | 16.7 | 217 | 205 | 12 |
| 50 | 15.1, 10.2, 26.1 | 14.9 | 217 | 197 | 21 |
| 100 | 13.5, 10.2, 25.4 | 13.4 | 202 | 191 | 11 |
| 200 | 10.8, 10.2, 24.4 | 11.0 | 193 | 192 | 0 |
| 300 | 8.9, 10.3, 23.6 | 9.3 | 192 | 190 | 2 |

The MEG's long-burst regions have 236-264 ms, with an excess of 44-72 ms.

- The rhythm runs at E's own firing rate, so by slowing E adaptation slows the rhythm, out of beta from about `κAE` 100.
- With E's drive raised to keep the resting state the same, slow adaptation changes almost nothing. 486 nodes around #10 were each run
  with adaptation (`κAE` up to 300) and with the same current held constant. In the 132 that stayed in beta and had `τAE` above 30 ms, the median
  change in the excess was 1 ms or less in every range of strength.
- Nodes past the onset of the rhythm, or with a quiet and a rhythmic state side by side, were not broken up into bursts of the MEG's length by it either.
- It does lower E's rate, below that of I from `κAE` 300. That is the order measured in cortex, and node #10 has it the wrong way round.

**The excess can mislead.** 22 of the 23 nodes with an excess like the MEG's had a rhythm of 11-14.5 Hz, whose second
harmonic falls in the beta band. The beta share does not see that, because it ignores power below 13 Hz. Check the frequency of the
rhythm (`leading_mode`) of any node fitted to the excess.

## Settings

It is on by default with `[genotype] populations = 3` and adds two genes. Nodes saved before it existed have `κAE = 0` and simulate
exactly as they did. A run started before is carried on without it; a new CMA-ES fit or search that starts from an old run has it.
`--genotype.adaptation=false` leaves it out, and `--genotype.adaptation=true` lets a sweep around an old run's node vary it.
