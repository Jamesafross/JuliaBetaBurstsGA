# Starting nodes

Phenotype files kept in the repository, to start a sweep or network fit from:
`--model.phenotype=config/nodes/igaps_fc.json`.

`igaps_fc.json`: only I-I gap junctions (κVEE = κVEI = 0), E and I only (add `--genotype.populations=2` to fit
it alone with CMA-ES). Not a GA result: it was
found on 2026-12-27 by varying an earlier network fit's node (rebuilt from printed values, E gap
junctions removed) and keeping what gave beta connectivity and MEG-like threshold bursts in the
network. On its own its beta dies away at about 2.7 per second and the noise into E is weak
(σE 0.0022); with a faster decay or stronger noise the connectivity is lost.

In the 78-region network with `region_input` at 7 m/s, after a 30 s warm-up (240 s, three noise seeds):

| G (no long-range input onto I) | mean AEC | synchrony R | state |
| --- | --- | --- | --- |
| 1.0 | 0.00 | 0.12 (chance 0.10) | regions independent |
| 1.4 | 0.01 | 0.15 | almost independent |
| 1.6 | 0.22 | 0.27 | partly synchronised, coming and going |
| 1.8 | 0.27 | 0.54 | locked into one rhythm |

At G 1.6 the beta AEC's r with the MEG was 0.50-0.52 (120 s, two seeds; the MEG connectivity was
read back from a plot), with none of the pattern beyond regions' overall strengths. With the leakage correction
the MEG files have had (symmetric), the model's AEC there falls to 0.

Until 27 Dec 2026 this file reported r 0.60-0.62 at G 1. That was the network's start-up, all regions
ringing together from rest, which the 2 s warm-up of the time left in the output, not connectivity.

`three_populations.json`: a node with the third population, S (`[genotype] populations = 3`), I-I gap
junctions only. Not a GA result: a short search on
28 Dec 2026 (about 1100 nodes) within `THREE_POPULATION_BOUNDS`, asking for a beta rhythm near its onset and bursts like the
MEG's typical region (210 ms, amplitude 0.52, 1.1 per second with the threshold method). On fresh noise (3 x 240 s):

| | bursts | main peak above 8 Hz |
| --- | --- | --- |
| as it is | 228 ms, 0.55, 1.0/s | 18 Hz |
| S's synapses cut | 183 ms, 0.37, 1.2/s | 34 Hz |

It was found before S got inhibition from I and gap junctions of its own, so κSSI and κVSS are 0 in it and S acts on I as slowly as on E.

So its beta needs S: without it the same E and I run at gamma. Mean rates E 20, I 14, S 34 Hz.
To fit from it, run CMA-ES: `bfit cmaes --cmaes.start=config/nodes/three_populations.json
--cmaes.out_dir=CMAES_three`.

`damped_beta.json`: a node with three populations whose beta dies away fast, so its beta is nearly as broad as the MEG's (14 Hz, MEG
15-16). It is node #10 of a search of 28 Dec 2026 with ΔE raised from 0.50 to 1.0 by hand, not a fit. Alone it has no slow waxing and
waning: its bursts last 195 ms, 3 ms longer than those of noise with its spectrum. `bfit basal_ganglia_fit` starts from it
unless it is given another node.
