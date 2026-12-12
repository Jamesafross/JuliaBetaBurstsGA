# Structural connectome (78 cortical AAL regions)

Made by `julia --project=. scripts/download_connectome.jl`, which writes
`labels.txt`, `weights.csv` and `tract_lengths_mm.csv` here (not tracked by git).

## Source

Group-average structural connectivity of 32 healthy adults from the Human
Connectome Project (diffusion MRI, probabilistic tractography), in the AAL
atlas with 90 cerebral regions, as shared with

> Cabral J, Castaldo F, Vohryzek J, Litvak V, Bick C, Lambiotte R, Friston K,
> Kringelbach ML, Deco G (2022). Metastable oscillatory modes emerge from
> synchronization in the brain spacetime connectome. *Communications
> Physics* 5, 184.

File `Data/Structural Connectivity/SC_90aal_32HCP.mat` of the Hopf Delay
Toolbox, https://github.com/fcast7/Hopf_Delay_Toolbox, commit
`df15b24e04b79ea578b24c74a3fe405e4c9ab591`:

- `mat`: number of streamlines between each pair of regions (symmetric);
- `mat_D`: mean length of those streamlines, in mm.

## Licence

The repository has no licence file, so the data are downloaded rather than
copied into this repository. The underlying data are HCP Open Access data
(WU-Minn HCP Consortium); cite Cabral et al. (2022) and the HCP when using it.

## What the script does

1. Sets the diagonal (within-region streamlines) to zero.
2. Removes the 12 subcortical regions (hippocampus, amygdala, caudate,
   putamen, pallidum and thalamus, left and right), leaving the 78 cortical
   regions.
3. Saves them in the standard AAL order (left and right alternate:
   `Precentral_L, Precentral_R, Frontal_Sup_L, ...`).

The network code reorders the regions when it loads them
(`connectome.region_order` in network.toml):

- `"nottingham"` (default): the 39 left regions, then the same 39 on the right,
  grouped by lobe, starting `Rectus_L, Olfactory_L, Frontal_Sup_Orb_L, ...`
  (the order of the Nottingham MEG group's 78-region AAL beamformer output,
  taken from https://github.com/LukasRier/atlas_tools);
- `"aal"`: the standard AAL order above.

**The order must match the MEG data.** `scripts/meg_functional_connectivity.jl`
prints how well the structure correlates with the MEG AEC under each order;
the right one should be clearly higher.

## Things to know

- 92.7% of region pairs are connected (probabilistic tractography gives a dense
  matrix). Streamline counts span several orders of magnitude, so by default
  the weights are log-transformed (`log(1 + count)`) and scaled so the average
  region's total input is 1 (`weight_transform`, `weight_normalisation`).
- Tract lengths: median 162 mm, max 352 mm. These are streamline lengths,
  which are about twice the straight-line distance between region centres,
  so delays are longer than a Euclidean-distance model would give at the same
  velocity.
