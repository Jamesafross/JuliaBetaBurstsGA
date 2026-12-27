# Starting nodes

Phenotype files kept in the repository, to start a sweep or network fit from:
`--model.phenotype=config/nodes/igaps_fc.json`.

`igaps_fc.json`: only I-I gap junctions (κVEE = κVEI = 0). Not a GA result: it was
found on 2026-12-27 by varying an earlier network fit's node (rebuilt from printed values, E gap
junctions removed) and keeping what gave beta connectivity and MEG-like threshold bursts in the
network. On its own its beta dies away at about 2.7 per second and the noise into E is weak
(σE 0.0022); with a faster decay or stronger noise the connectivity is lost.

In the 78-region network (G 1, 8 m/s, `region_input`, `to_inhibitory` 0.5, 240 s, four noise seeds): beta AEC
r with the MEG 0.60-0.62, of which almost none is the pattern beyond regions' overall
strengths; median burst duration 218-220 ms, rate 1.0/s, amplitude 0.48 (MEG 210 ms, 1.07/s,
0.52). The rhythm peaks at 29 Hz, the upper end of beta. The MEG connectivity it was compared
with was read back from a plot, so check it against the real one with a sweep.
