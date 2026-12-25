"""How well an FC matrix matches the MEG's once the regions' overall strengths
are taken out. Used by the plot scripts; the Julia code has the same functions
in src/network/functional_connectivity.jl."""

import math
import os

import numpy as np


def remove_region_strengths(matrix):
    """What is left of a connectivity matrix after its regions' overall strengths.

    Fits strength_i + strength_j to the connection of every pair i, j by least
    squares and subtracts it (`region_strengths` in functional_connectivity.jl
    is the same). Returns (remainder, strengths)."""
    connections = (matrix + matrix.T) / 2
    np.fill_diagonal(connections, 0.0)
    n = connections.shape[0]
    row_sums = connections.sum(axis=1)
    total_strength = row_sums.sum() / (2 * (n - 1))
    strengths = (row_sums - total_strength) / (n - 2)
    return connections - strengths[:, None] - strengths[None, :], strengths


def pattern_vs_meg(run_dir, candidate_dir, saved):
    """Pattern r of a network fit's candidate with the MEG: from its network<i>.json
    (`saved`), or, for a fit from before it was saved there, from the matrices
    (NaN without them)."""
    if saved.get("pattern_vs_meg") is not None:
        return float(saved["pattern_vs_meg"])
    paths = os.path.join(candidate_dir, "beta_aec.csv"), os.path.join(run_dir, "meg_beta_aec.csv")
    if not all(os.path.isfile(path) for path in paths):
        return math.nan
    model, meg = (remove_region_strengths(np.loadtxt(path, delimiter=",", ndmin=2))[0] for path in paths)
    pairs = np.triu_indices(meg.shape[0], k=1)
    return float(np.corrcoef(model[pairs], meg[pairs])[0, 1])
