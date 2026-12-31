# Slow gate on the noise

The beta spectrum of the MEG is broad: the power between 13 and 30 Hz is spread over about 16 of the 17 Hz. A node close to
starting a rhythm of its own (what the near-Hopf term asks for) has a sharp peak instead. A damped node has the broad
spectrum, but then its bursts are no longer than those of noise with that spectrum, and the MEG's are.
A slow change in the strength of its input gives both.

## The equations

Every node has one hidden variable z, slow Gaussian noise with mean 0 and SD 1:

```math
dz = -\frac{z}{\tau_G}\,dt + \sqrt{\frac{2}{\tau_G}}\,dW
```

and the noise of every population is multiplied by ``\exp(d_G z - d_G^2)``. The depth ``d_G`` (`dG`) says how much stronger
and weaker the input gets, the timescale ``\tau_G`` (`τG`, ms) how slowly. The ``d_G^2`` keeps the mean noise power
the same at every depth. With `dG = 0` the node is exactly the one without a gate, down to the last bit, so older nodes
and runs are not affected.

What it does not say is where the changes come from. The gate is put in by hand: the node filters its input, and when
the bursts come follows from the gate. It could stand for thalamic drive, arousal or input from other regions.

Noise whose strength changes with the state has been used for the alpha rhythm by Freyer et al. (2011, *J Neurosci* 31:6353,
[doi:10.1523/JNEUROSCI.6693-10.2011](https://doi.org/10.1523/JNEUROSCI.6693-10.2011)). The difference: there the activity of the
node itself scales its noise, in a corticothalamic model near a subcritical Hopf bifurcation. Here the factor
does not depend on the node, and the node is far from a bifurcation.

## Fitting it

`[gate] mode` in `config/ga/gate.toml`:

- `"off"` (default): no gate.
- `"shared"`: `dG` and `τG` are two more parameters of the node.
- `"per_recording"`: one node for all recordings, and a `dG` and `τG` for each of them (`dG_1`, `τG_1`, `dG_2`, ...). All parameters are
  fitted together. The trials take turns: trials 1, 4, 7, ... have the gate of recording 1 and are scored
  against recording 1, and so on, so a node costs as much to simulate as before. Each fitness term is the mean over the recordings.

In a fit with a gate ΔE may go up to 2 instead of 1, because the damped nodes are at the old limit.

    bfit make_meg_reference
    bfit search --search.start=RUN --search.change=ΔE=1.0 --gate.mode=per_recording --search.out_dir=Search_gate

The first line is needed once, for the new statistics below. In the second, `RUN` is the run whose best node and
settings to start from, and `--search.change` makes that node more damped first. If that node has no gate, `start_depth` and
`start_timescale` give it one. For a search from scratch, with the screen and the sweep, use `--search.settings_from=RUN` instead of the two `--search` flags.

### Fitting many people

With a gate per recording the parameters grow by two and the trials per recording shrink with every person. For a dataset
such as the 55 subjects of Vidaurre et al. (2018) the node is fitted to groups of people instead, and each person gets a gate afterwards:

    bfit subject_bursts DATA_DIR         # burst statistics of everyone, in meg_data/subjects/
    bfit subject_groups                  # three groups, from short to long bursts, in meg_data/groups/
    bfit bg search --search.start=RUN --fitness.reference=groups --gate.mode=per_recording --search.out_dir=Search_groups
    bfit person_gates Search_groups      # the best gate of each person, with the node as it is

`[fitness] reference` names the folder in `meg_data` that a fit is compared with. A group takes the place of a recording: its
row holds all regions of its people. Medians over all regions are compared, not only over those with long bursts, as many people have none.
`person_gates` simulates the node on a grid of depths and timescales. It also matches the recordings
in `meg_data/threshold`, which the fit has not seen. Checked on people made from one known node with depths of 0 to 0.4 and timescales
of 400 and 1500 ms: it gave back every depth within 0.1 and, where the depth was at least 0.15, every timescale.

Burst amplitude is measured in SDs of the whole 1-48 Hz signal, so it follows the share of that power which is beta: in the model it was
0.83 × √share without a gate, and a depth of 0.2 added only 6%. A person with more alpha has a lower amplitude, and no gate
corrects that. So `person_gates` also matches everyone without the amplitude term, and says term by term what is left.

If nearly everyone's amplitude is above the node's, the node has too little beta for its other activity, and it has to be fitted again.
`bfit beta_share RUN` shows which parameters change that. In the damped example node (`config/nodes/three_populations.json` with ΔE = 1) it was
the noise into S: its slow synapses turn that noise into power below 13 Hz. With σS at a quarter, the share of beta went
from 0.12 to 0.38, the amplitude from 0.30 to 0.52 (0.53 in the MEG) and the spread from 13.6 to 15.4 Hz, with burst duration unchanged.
Such a change can be the start of the next fit: `--search.start=RUN --search.change="σS=..."`.

To search from scratch instead, with the settings of an earlier fit:

    bfit bg search --search.settings_from=Search_groups --genotype.min_noise=0.02 --search.out_dir=Search_fresh

The screen then also ranks the random nodes by burst amplitude, worked out from their spectra (threshold bursts and a 1-48 Hz output only).
`[genotype] min_noise` is the least noise each population gets. Without it a fit can turn two of the three noise inputs off, as `Search_groups`
did, which no population of neurons in cortex would have.

### What the fitness needs

Depth shows in burst duration and in the excess over noise. The timescale hardly does: gates of 0.6 to 5 s gave the same burst
statistics. So a new `bfit cmaes` or `bfit search` fit with a gate changes the fitness (`use_gate_fitness!`), unless a `--fitness.` flag says otherwise:

| change | why |
|---|---|
| `beta_spread` added, weight 1 | over how many Hz beta's power is spread, so that long bursts cannot come from a sharp rhythm |
| `similarity_300`, `_500`, `_1000`, `_2000` added, weight 0.5 each | autocorrelation of the beta envelope 0.3 to 2 s apart: how slowly beta waxes and wanes |
| `near_hopf_decay_rate` 15 instead of 3 per second | at 3 the term asks for the sharp rhythm that `beta_spread` rules out. At 15 it only asks that there is a beta rhythm in the node, however damped |
| `match = "typical"` (per recording) | one node with one gate cannot spread like 78 regions, so medians are compared |
| `regions = "long"` (per recording) | only the regions with bursts over `long_burst_ms` (230): the others have little waxing and waning, so their timescale can't be told |

`bfit main` does not change its fitness by itself: set these with `--fitness.` flags there.

The report of every generation ends with a table of the best node against each recording, and its gates.

### The screen

With `beta_spread` in the fitness the screen of `bfit search` no longer looks only at how near nodes are to a Hopf bifurcation. It also works out each random node's
spectrum from the linearised equations (`linear_spectrum`), which takes milliseconds, and keeps those whose beta is as broad as the MEG's
and makes up enough of the power above 13 Hz. For the damped node of 29 Dec 2026 this gives a spread of 14.6 Hz, and simulating it 14.1.

The near-Hopf term is still needed there. Without it the best nodes of a small search had no beta rhythm at all: their spectrum just falls
from 6 Hz, and gated noise passing through them gave the right burst durations. About 1 in 80 random nodes has both a beta
rhythm that dies away at no more than 15 per second and a spread above 13.5 Hz.

## Limits

- The gate only works for single regions. The network programs stop with an error if they are given a node with a gate.
- One depth per recording. The regions with shorter bursts would need a smaller depth, which is not fitted yet.
- If a recording can't be fitted with only a gate of its own, its node differs too, and this fit cannot show how.
