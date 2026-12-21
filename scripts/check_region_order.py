#!/usr/bin/env python3
"""Check that a Schaefer connectome's rows are in the order its labels say.

Run by hand. Needs numpy (and internet once, for the atlas coordinates).

    python3 scripts/check_region_order.py data/connectome_mica_mics_schaefer100

Every region of a Schaefer parcellation has a known position (the atlas
authors' centroid coordinates, in label order). The tract length between
two regions must grow with the straight-line distance between them, and FC
falls with it. So, for each matrix (tract lengths, structural weights, FC)
and each hemisphere, this prints:

  - the correlation of the matrix with the straight-line distances;
  - the rows that fit the distances of a NEIGHBOURING region better than
    their own: if a block of rows is shifted by one, they show up here,
    with the shift.

A correct connectome has tract length vs distance r of about 0.8 or more in
both hemispheres and (almost) no misplaced rows in the tract lengths.
"""

import os
import sys
import urllib.request

import numpy as np

CENTROID_URL = ("https://raw.githubusercontent.com/ThomasYeoLab/CBIG/"
                "v0.14.3-Update_Yeo2011_Schaefer2018_labelname/stable_projects/brain_parcellation/"
                "Schaefer2018_LocalGlobal/Parcellations/MNI/Centroid_coordinates/"
                "Schaefer2018_{n}Parcels_7Networks_order_FSLMNI152_2mm.Centroid_RAS.csv")
MAX_SHIFT = 3


def read_centroids(n_regions, folder):
    """Atlas centroid coordinates (n_regions x 3), downloaded once into folder."""
    path = os.path.join(folder, "schaefer_centroids.csv")
    if not os.path.isfile(path):
        urllib.request.urlretrieve(CENTROID_URL.format(n=n_regions), path)
    return np.loadtxt(path, delimiter=",", skiprows=1, usecols=(2, 3, 4))


def correlation(a, b):
    return np.corrcoef(a, b)[0, 1]


def upper(matrix):
    return matrix[np.triu_indices(matrix.shape[0], 1)]


def misplaced_rows(matrix, distance, sign):
    """Rows (index, best shift) whose values fit another row's distances
    better than their own. sign = +1 if the matrix grows with distance."""
    n = matrix.shape[0]
    found = []
    for i in range(n):
        others = [j for j in range(n) if j != i]
        def fit(k):
            columns = [j for j in others if j != k]
            return sign * correlation(matrix[i, columns], distance[k, columns])
        shifts = [s for s in range(-MAX_SHIFT, MAX_SHIFT + 1) if 0 <= i + s < n]
        best = max(shifts, key=lambda s: fit(i + s))
        if best != 0 and fit(i + best) > fit(i) + 0.05:
            found.append((i, best))
    return found


def main():
    if len(sys.argv) != 2:
        sys.exit(__doc__)
    folder = sys.argv[1]
    read = lambda name: np.loadtxt(os.path.join(folder, name), delimiter=",")
    with open(os.path.join(folder, "labels.txt")) as file:
        labels = [line.strip() for line in file if line.strip()]
    lengths, weights, fc = read("tract_lengths_mm.csv"), read("weights.csv"), read("fc.csv")
    n = len(labels)
    centroids = read_centroids(n, folder)
    distance = np.linalg.norm(centroids[:, None, :] - centroids[None, :, :], axis=2)

    hemispheres = {"left": [i for i, l in enumerate(labels) if l.endswith("_L")],
                   "right": [i for i, l in enumerate(labels) if l.endswith("_R")]}
    matrices = [("tract length", lengths, +1), ("log(1 + SC weight)", np.log1p(weights), -1), ("fMRI FC", fc, -1)]
    for name, matrix, sign in matrices:
        print(f"\n{name}:")
        for side, rows in hemispheres.items():
            block, dist = matrix[np.ix_(rows, rows)], distance[np.ix_(rows, rows)]
            connected = upper(block) != 0 if name == "tract length" else np.ones(len(upper(block)), bool)
            r = correlation(upper(block)[connected], upper(dist)[connected])
            if name == "tract length":
                block = np.where(block == 0, np.nan, block)
                block = np.where(np.isnan(block), np.nanmean(block), block)
            wrong = misplaced_rows(block, dist, sign)
            listing = ", ".join(f"{labels[rows[i]]} (fits {s:+d})" for i, s in wrong[:12])
            print(f"  {side:5s} r with distance {r:+.3f}; rows that fit a neighbour better: {len(wrong)}"
                  + (f"  [{listing}{', ...' if len(wrong) > 12 else ''}]" if wrong else ""))


if __name__ == "__main__":
    main()
