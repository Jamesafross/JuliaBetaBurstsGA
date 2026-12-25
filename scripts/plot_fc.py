#!/usr/bin/env python3
"""Plot the beta-band functional connectivity of a network-fit phenotype.

Run by hand on the output of network_fit.jl or fc_fit.jl (it is not part of
the run).
Needs numpy and matplotlib.

Each phenotype of the network fit saves its beta amplitude envelope
correlation (AEC) as Network_fit/generations/Gen<g>/Phenotype<i>/beta_aec.csv. This script
draws, for one phenotype:

  1. the model AEC matrix,
  2. the MEG AEC matrix (if network_fit.jl found one),
  3. every connection's model AEC against its MEG AEC, with their correlation,
  4. the strongest model connections drawn on a circle of regions
     (left hemisphere on the left, right on the right).

Some regions have strong FC with everything and others weak FC with
everything, which shows as stripes in the matrices and can carry most of the
correlation in 3. The second row therefore shows 1-3 again with each region's
overall strength taken out, leaving which pairs are connected more or less
than their two regions' strengths predict. The thin white cross in the
matrices is only the border between the hemispheres.

Examples (from the repository root):

    # best phenotype (lowest fitness) of generation 5
    python scripts/plot_fc.py 5

    # phenotype 1 (the CMA-ES mean) of generation 5
    python scripts/plot_fc.py 5 1

    # the strongest 5% of connections on the circle, saved as PDF
    python scripts/plot_fc.py 5 --edges 0.05 --out gen5_fc.pdf

    # the network fit of pipeline.jl, or any other output folder
    python scripts/plot_fc.py 5 --fit-dir Pipeline_network_fit
    python scripts/plot_fc.py 5 --fit-dir Network_fit_run2

    # the FC fit (fc_fit.jl): compared with what it fitted (the structural
    # connectome by default); --against meg to compare with the MEG instead
    python scripts/plot_fc.py 5 --fit-dir FC_fit
    python scripts/plot_fc.py 5 --fit-dir FC_fit --against meg

    # an FC fit to the MICA-MICs fMRI FC (scripts/plot_connectome.py --fit
    # draws more panels for that)
    python scripts/plot_fc.py 5 --fit-dir FC_fit_mica_mics

Without --fit-dir, the script looks in Network_fit and Pipeline_network_fit
(pipeline.jl's network fit) and uses whichever has the generation; if both
do, the one written to most recently.

The figure is saved in the phenotype's folder as beta_fc.png unless --out
is given. Region names come from region_labels.txt and the MEG AEC from
meg_beta_aec.csv in the fit folder, both written when network_fit.jl starts. Remember the MEG region order is not confirmed (config/network
connectome.region_order).
"""

import argparse
import json
import os
import sys

import numpy as np
import matplotlib.pyplot as plt

import run_folders


def read_matrix(path):
    """A matrix saved by Julia's writedlm with ',' (or None if missing)."""
    if not os.path.isfile(path):
        return None
    return np.loadtxt(path, delimiter=",", ndmin=2)


def read_labels(fit_dir, n_regions):
    """Region names in matrix order, or numbers if region_labels.txt is missing."""
    path = os.path.join(fit_dir, "region_labels.txt")
    if os.path.isfile(path):
        with open(path) as f:
            labels = [line.strip() for line in f if line.strip()]
        if len(labels) == n_regions:
            return labels
    return [str(i + 1) for i in range(n_regions)]


def best_phenotype(gen_dir):
    """Number of the phenotype with the lowest fitness in a generation folder."""
    best, best_fitness = None, np.inf
    for name in os.listdir(gen_dir):
        if not name.startswith("Phenotype"):
            continue
        number = int(name[len("Phenotype"):])
        path = os.path.join(gen_dir, name, f"network{number}.json")
        if not os.path.isfile(path) or not os.path.isfile(os.path.join(gen_dir, name, "beta_aec.csv")):
            continue
        with open(path) as f:
            fitness = json.load(f)["fitness"]
        if fitness < best_fitness:
            best, best_fitness = number, fitness
    return best


DEFAULT_FIT_DIRS = ["Network_fit", "Pipeline_network_fit", "FC_fit"]


def find_fit_dir(gen):
    """The default fit folder that has generation `gen` (the most recently
    written one if several do), or None."""
    candidates = [d for d in DEFAULT_FIT_DIRS if os.path.isdir(run_folders.generation_dir(d, gen))]
    if not candidates:
        return None
    return max(candidates, key=lambda d: os.path.getmtime(run_folders.generation_dir(d, gen)))


def upper_triangle(matrix):
    """Values above the diagonal, as a vector."""
    rows, columns = np.triu_indices(matrix.shape[0], k=1)
    return matrix[rows, columns]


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


def colour_limits(matrix):
    """2nd and 98th percentiles of the off-diagonal values (as the Julia plots)."""
    values = upper_triangle(matrix)
    values = values[np.isfinite(values)]
    if values.size == 0:
        return 0.0, 1.0
    low, high = np.percentile(values, [2, 98])
    return (low, high) if high > low else (low - 1e-9, low + 1e-9)


def hemisphere_split(labels):
    """Index where the right hemisphere starts if all left regions come first, else None."""
    sides = [label[-2:] for label in labels]
    if "_R" in sides and "_L" in sides:
        first_right = sides.index("_R")
        if all(side == "_L" for side in sides[:first_right]) and all(side == "_R" for side in sides[first_right:]):
            return first_right
    return None


def draw_matrix(axis, figure, matrix, title, labels):
    """Heatmap of a connectivity matrix, diagonal blank, a white cross between the hemispheres."""
    shown = matrix.astype(float).copy()
    np.fill_diagonal(shown, np.nan)
    low, high = colour_limits(matrix)
    image = axis.imshow(shown, cmap="viridis", vmin=low, vmax=high, interpolation="nearest")
    figure.colorbar(image, ax=axis, fraction=0.046, pad=0.04)
    split = hemisphere_split(labels)
    if split is not None:
        for position in (axis.axhline, axis.axvline):
            position(split - 0.5, color="white", linewidth=0.8)
    axis.set_title(title)
    axis.set_xlabel("region" if split is None else f"region (left before the white line at {split}, right after)")
    axis.set_ylabel("region")


def draw_edge_scatter(axis, model_aec, reference, reference_name="MEG AEC", title="connections"):
    """Each connection's model AEC against the reference matrix (the MEG AEC
    or the structural weights), with their correlation."""
    model, meg = upper_triangle(model_aec), upper_triangle(reference)
    usable = np.isfinite(model) & np.isfinite(meg)
    r = np.corrcoef(model[usable], meg[usable])[0, 1] if usable.sum() > 2 else np.nan
    axis.scatter(meg[usable], model[usable], s=4, alpha=0.4, color="C0", edgecolors="none")
    axis.set_xlabel(reference_name)
    axis.set_ylabel("model AEC")
    axis.set_title(f"{title}: r = {r:.3f}")
    return r


def circle_positions(labels):
    """Angle of each region on the circle: left hemisphere down the left side,
    right hemisphere down the right side, front at the top."""
    n = len(labels)
    left = [i for i, label in enumerate(labels) if label.endswith("_L")]
    right = [i for i, label in enumerate(labels) if label.endswith("_R")]
    if len(left) + len(right) != n:            # no hemisphere names: evenly round the circle
        return np.pi / 2 - 2 * np.pi * np.arange(n) / n
    angles = np.zeros(n)
    gap = 0.1                                  # radians left empty at top and bottom
    for side, regions, sign in (("L", left, 1), ("R", right, -1)):
        steps = np.linspace(gap, np.pi - gap, len(regions))
        angles[regions] = np.pi / 2 + sign * steps
    return angles


def draw_circle(axis, aec, labels, edge_fraction):
    """The strongest `edge_fraction` of connections as lines between regions on a circle."""
    angles = circle_positions(labels)
    x, y = np.cos(angles), np.sin(angles)
    rows, columns = np.triu_indices(aec.shape[0], k=1)
    strengths = aec[rows, columns]
    n_edges = max(1, int(round(edge_fraction * strengths.size)))
    strongest = np.argsort(np.nan_to_num(strengths, nan=-np.inf))[::-1][:n_edges]
    low, high = strengths[strongest].min(), strengths[strongest].max()
    colour_map = plt.get_cmap("viridis")
    for k in strongest[::-1]:                  # strongest drawn last, on top
        a, b = rows[k], columns[k]
        shade = (strengths[k] - low) / (high - low) if high > low else 1.0
        axis.plot([x[a], x[b]], [y[a], y[b]], color=colour_map(shade), linewidth=0.5 + 1.5 * shade, alpha=0.7)
    axis.scatter(x, y, s=12, color="black", zorder=3)
    for i, label in enumerate(labels):
        angle = np.degrees(angles[i])
        on_left = np.cos(angles[i]) < 0
        axis.text(1.06 * x[i], 1.06 * y[i], label, fontsize=5,
                  rotation=angle + 180 if on_left else angle, rotation_mode="anchor",
                  ha="right" if on_left else "left", va="center")
    axis.set_title(f"strongest {n_edges} model connections ({100 * edge_fraction:g}%)")
    axis.set_xlim(-1.5, 1.5)
    axis.set_ylim(-1.5, 1.5)
    axis.set_aspect("equal")
    axis.axis("off")


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("gen", type=int, help="generation number")
    p.add_argument("phenotype", type=int, nargs="?", help="phenotype number (default: the best of the generation)")
    p.add_argument("--fit-dir", help="network fit output folder (default: Network_fit or Pipeline_network_fit, "
                                     "whichever has the generation)")
    p.add_argument("--edges", type=float, default=0.02,
                   help="fraction of connections drawn on the circle (default 0.02)")
    p.add_argument("--out", help="output file (default: beta_fc.png in the phenotype's folder)")
    p.add_argument("--against", choices=["meg", "structure", "fmri"],
                   help="compare with the MEG AEC or the structural connectome (structure.csv, written by "
                        "fc_fit.jl); default: what the fit targeted (fc_target.txt), else meg")
    args = p.parse_args()

    if args.fit_dir is None:
        args.fit_dir = find_fit_dir(args.gen)
        if args.fit_dir is None:
            sys.exit(f"no Gen{args.gen} in {' or '.join(DEFAULT_FIT_DIRS)}; give the folder with --fit-dir")
        print(f"Using {args.fit_dir}")
    gen_dir = run_folders.generation_dir(args.fit_dir, args.gen)
    if not os.path.isdir(gen_dir):
        sys.exit(f"no folder {gen_dir}")
    number = args.phenotype if args.phenotype is not None else best_phenotype(gen_dir)
    if number is None:
        sys.exit(f"no phenotype in {gen_dir} has a beta_aec.csv (run with [fit] save_fc = true)")
    phenotype_dir = os.path.join(gen_dir, f"Phenotype{number}")
    model_aec = read_matrix(os.path.join(phenotype_dir, "beta_aec.csv"))
    if model_aec is None:
        sys.exit(f"no beta_aec.csv in {phenotype_dir}")
    if args.against is None:
        target_file = os.path.join(args.fit_dir, "fc_target.txt")
        args.against = open(target_file).read().strip() if os.path.isfile(target_file) else "meg"
    if args.against == "structure":
        reference, reference_name = read_matrix(os.path.join(args.fit_dir, "structure.csv")), "structural weight"
        if reference is None:
            sys.exit(f"no structure.csv in {args.fit_dir} (only fc_fit.jl writes it)")
    elif args.against == "fmri":
        reference, reference_name = read_matrix(os.path.join(args.fit_dir, "fmri_fc.csv")), "fMRI FC"
        if reference is None:
            sys.exit(f"no fmri_fc.csv in {args.fit_dir} (fc_fit.jl writes it when the connectome has an fc.csv)")
    else:
        reference, reference_name = read_matrix(os.path.join(args.fit_dir, "meg_beta_aec.csv")), "MEG AEC"
    if reference is not None and reference.shape != model_aec.shape:
        print(f"{reference_name} matrix is {reference.shape[0]} regions, the model {model_aec.shape[0]}: not shown")
        reference = None
    labels = read_labels(args.fit_dir, model_aec.shape[0])

    with open(os.path.join(phenotype_dir, f"network{number}.json")) as f:
        fitness = json.load(f)["fitness"]

    n_panels = 4 if reference is not None else 2
    n_rows = 2 if reference is not None else 1
    figure, all_axes = plt.subplots(n_rows, n_panels, figsize=(5 * n_panels, 5.2 * n_rows), squeeze=False)
    axes = all_axes[0]
    draw_matrix(axes[0], figure, model_aec, "model beta AEC", labels)
    if reference is not None:
        title = {"structure": "structural connectome", "fmri": "fMRI FC"}.get(args.against, "MEG beta AEC")
        draw_matrix(axes[1], figure, reference, title, labels)
        r = draw_edge_scatter(axes[2], model_aec, reference, reference_name)
        print(f"model AEC vs {reference_name}: r = {r:.3f}")
        model_pattern, model_strengths = remove_region_strengths(model_aec)
        reference_pattern, reference_strengths = remove_region_strengths(reference)
        draw_matrix(all_axes[1, 0], figure, model_pattern, "model, region strengths removed", labels)
        draw_matrix(all_axes[1, 1], figure, reference_pattern, f"{title}, region strengths removed", labels)
        pattern_r = draw_edge_scatter(all_axes[1, 2], model_pattern, reference_pattern, reference_name,
                                      "strengths removed")
        all_axes[1, 3].axis("off")
        strength_r = np.corrcoef(model_strengths, reference_strengths)[0, 1]
        print(f"  the regions' overall strengths:      r = {strength_r:.3f}")
        print(f"  the pattern without those strengths: r = {pattern_r:.3f}")
    draw_circle(axes[-1], model_aec, labels, args.edges)
    figure.suptitle(f"Gen {args.gen}, Phenotype {number}: fitness {fitness:.3g}")
    figure.tight_layout()

    out = args.out or os.path.join(phenotype_dir, "beta_fc.png")
    figure.savefig(out, dpi=200)
    print(f"Saved {out}")


if __name__ == "__main__":
    main()
