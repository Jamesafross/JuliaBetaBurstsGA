# Starting nodes

Phenotype files kept in the repository, to start a sweep or network fit from:
`--model.phenotype=config/nodes/igaps_fc.json`.

`igaps_fc.json`: only I-I gap junctions (κVEE = κVEI = 0). Not a GA result: it was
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
