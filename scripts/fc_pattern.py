"""How well an FC matrix matches the MEG's once the regions' overall strengths
are taken out. Used by the plot scripts; the Julia code has the same functions
in src/network/functional_connectivity.jl."""

import math
import os

import numpy as np


PATTERN_DEFINITION = "strengths multiplied"     # as in src/network/network_model_fit.jl


def remove_region_strengths(matrix, max_steps=1000):
    """What is left of a connectivity matrix after its regions' overall strengths.

    Fits strength_i x strength_j to the connection of every pair i, j by least
    squares and subtracts it (`region_strengths` in functional_connectivity.jl
    is the same, and says why the strengths are multiplied and not added).
    Returns (remainder, strengths)."""
    connections = (matrix + matrix.T) / 2
    np.fill_diagonal(connections, 0.0)
    n = connections.shape[0]
    strengths = np.full(n, math.sqrt(max(abs(connections.sum() / (n * (n - 1))), 1e-6)))
    for _ in range(max_steps):
        others_squared = np.maximum((strengths ** 2).sum() - strengths ** 2, 1e-12)
        updated = strengths / 2 + connections @ strengths / (2 * others_squared)
        change = np.abs(updated - strengths).max()
        strengths = updated
        if change < 1e-12:
            break
    if strengths.sum() < 0:
        strengths = -strengths
    return connections - np.outer(strengths, strengths), strengths


def pattern_vs_meg(run_dir, candidate_dir, saved):
    """Pattern r of a network fit's candidate with the MEG: from its network<i>.json
    (`saved`), or, for a fit from before it was saved there or when the strengths
    were still added, from the matrices (NaN without them)."""
    if saved.get("pattern_vs_meg") is not None and saved.get("pattern_definition") == PATTERN_DEFINITION:
        return float(saved["pattern_vs_meg"])
    paths = os.path.join(candidate_dir, "beta_aec.csv"), os.path.join(run_dir, "meg_beta_aec.csv")
    if not all(os.path.isfile(path) for path in paths):
        return math.nan
    model, meg = (remove_region_strengths(np.loadtxt(path, delimiter=",", ndmin=2))[0] for path in paths)
    pairs = np.triu_indices(meg.shape[0], k=1)
    return float(np.corrcoef(model[pairs], meg[pairs])[0, 1])


def pattern_in_fitness(saved):
    """The pattern r a candidate was scored with (NaN if none was saved). Not the same as
    `pattern_vs_meg` for a fit from when the strengths were still added."""
    r = saved.get("pattern_vs_meg")
    return math.nan if r is None else float(r)
