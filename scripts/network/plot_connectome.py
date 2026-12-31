#!/usr/bin/env python3
"""Plot a connectome with its fMRI FC, or the best candidates of an FC fit on it.

Run by hand (not part of any run). Needs numpy and matplotlib.

1. The connectome (e.g. MICA-MICs from scripts/network/download_mica_mics.jl):

    bfit plot_connectome data/connectome_mica_mics_schaefer100

   Saves connectome.png in that folder:
     - structural weights (log 1 + w), tract lengths and fMRI FC as matrices,
       regions ordered left then right hemisphere and, for Schaefer, by
       network (lines between hemispheres and networks);
     - FC against structural weight for every pair of regions (connected
       pairs; their correlation is the usual "SC-FC coupling", ~0.3-0.5);
     - FC against tract length (FC falls with distance);
     - each region's total structural input against its total FC;
     - how the group was made (if download_mica_mics.jl saved it): the share
       of participants with each connection, each participant's FC
       correlation with the group FC, and the spread of group weights.

2. The best few candidates of an FC fit (programs/fc_fit.jl) against its target
   (the fit itself saves a figure of each generation, Gen<g>/fc_fit.png):

    bfit plot_connectome --fit FC_fit_mica_mics            # best 4
    bfit plot_connectome --fit FC_fit_mica_mics --top 6

   Saves fc_fit_top4.png in the fit folder: the target, the N best
   candidates (lowest fitness over all generations so far) and the mean of
   their AECs as matrices in the same region order, each with its scatter
   against the target and its correlation, and their coupling and velocity.

Region names come from labels.txt (connectome) or region_labels.txt (fit).
Schaefer names look like "Vis_1_L": network first, hemisphere last.
"""

import argparse
import json
import os
import sys

import numpy as np
import matplotlib.pyplot as plt

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "shared"))
import run_folders

NETWORK_ORDER = ["Vis", "SomMot", "DorsAttn", "SalVentAttn", "Limbic", "Cont", "Default"]
NETWORK_COLOURS = {"Vis": "#781286", "SomMot": "#4682B4", "DorsAttn": "#00760E", "SalVentAttn": "#C43AFA",
                   "Limbic": "#a8a85a", "Cont": "#E69422", "Default": "#CD3E4E"}


# ------------------------------------------------------------------ reading

def read_matrix(path):
    """A matrix written by Julia's writedlm with ',' (None if missing)."""
    return np.loadtxt(path, delimiter=",", ndmin=2) if os.path.isfile(path) else None


def read_labels(path, n):
    """Region names, one per line (numbers if the file is missing or the wrong length)."""
    if os.path.isfile(path):
        with open(path) as f:
            labels = [line.strip() for line in f if line.strip()]
        if len(labels) == n:
            return labels
    return [str(i + 1) for i in range(n)]


def network_of(label):
    """'Vis_1_L' -> 'Vis'; '' when the label has no known network."""
    first = label.split("_")[0]
    return first if first in NETWORK_ORDER else ""


def hemisphere_of(label):
    return label[-1] if label[-2:] in ("_L", "_R") else ""


def region_order(labels):
    """Indices that sort regions by hemisphere, then network (Schaefer), keeping
    the saved order otherwise."""
    def key(i):
        network = network_of(labels[i])
        return (hemisphere_of(labels[i]) == "R",
                NETWORK_ORDER.index(network) if network else 0, i)
    return sorted(range(len(labels)), key=key)


def block_edges(labels):
    """Positions (in the given order) where the hemisphere or network changes."""
    edges = []
    for i in range(1, len(labels)):
        if (hemisphere_of(labels[i]), network_of(labels[i])) != (hemisphere_of(labels[i - 1]), network_of(labels[i - 1])):
            edges.append(i)
    return edges


def upper(matrix):
    rows, cols = np.triu_indices(matrix.shape[0], k=1)
    return matrix[rows, cols]


# ------------------------------------------------------------------ drawing

def draw_matrix(axis, figure, matrix, labels, title, cmap="viridis", symmetric=False, limits=None):
    """Heatmap (diagonal blank), with lines between hemispheres/networks and
    network colours along the left edge. The colour scale runs from the 2nd to
    the 98th percentile of the values unless `limits` are given."""
    shown = matrix.astype(float).copy()
    np.fill_diagonal(shown, np.nan)
    values = upper(matrix)
    values = values[np.isfinite(values)]
    low, high = np.percentile(values, [2, 98]) if values.size else (0, 1)
    if limits is not None:
        low, high = limits
    if symmetric:
        high = max(abs(low), abs(high))
        low = -high
    image = axis.imshow(shown, cmap=cmap, vmin=low, vmax=high, interpolation="nearest")
    figure.colorbar(image, ax=axis, fraction=0.046, pad=0.04)
    for edge in block_edges(labels):
        thick = hemisphere_of(labels[edge]) != hemisphere_of(labels[edge - 1])
        for line in (axis.axhline, axis.axvline):
            line(edge - 0.5, color="white", linewidth=1.2 if thick else 0.4)
    networks = [network_of(label) for label in labels]
    if any(networks):
        for i, network in enumerate(networks):
            axis.add_patch(plt.Rectangle((-0.5 - 0.03 * len(labels), i - 0.5), 0.025 * len(labels), 1,
                                         color=NETWORK_COLOURS.get(network, "grey"), clip_on=False))
    axis.set_title(title)
    axis.set_xticks([])
    axis.set_yticks([])


def draw_scatter(axis, x, y, xlabel, ylabel, colours=None, size=3):
    usable = np.isfinite(x) & np.isfinite(y)
    r = np.corrcoef(x[usable], y[usable])[0, 1] if usable.sum() > 2 else np.nan
    axis.scatter(x[usable], y[usable], s=size, alpha=0.35 if colours is None else 0.8,
                 c="C0" if colours is None else np.asarray(colours)[usable], edgecolors="none")
    axis.set_xlabel(xlabel)
    axis.set_ylabel(ylabel)
    axis.set_title(f"r = {r:.3f}")
    return r


def network_legend(axis, labels):
    present = [n for n in NETWORK_ORDER if any(network_of(label) == n for label in labels)]
    for network in present:
        axis.scatter([], [], color=NETWORK_COLOURS[network], label=network, s=15)
    if present:
        axis.legend(fontsize=6, frameon=False, loc="best")


def network_strip_legend(figure, labels):
    """Legend for the coloured strip down the left edge of each matrix: the
    network of each row (left hemisphere first, then right). Returns the top
    of the space left for the plots."""
    present = [n for n in NETWORK_ORDER if any(network_of(label) == n for label in labels)]
    if not present:
        return 0.97
    handles = [plt.Rectangle((0, 0), 1, 1, color=NETWORK_COLOURS[n]) for n in present]
    figure.legend(handles, present, loc="upper center", bbox_to_anchor=(0.5, 0.965), ncol=len(present),
                  frameon=False, fontsize=9,
                  title="colour strip left of each matrix: network of each row (left hemisphere, then right)",
                  title_fontsize=9)
    return 0.93


# ------------------------------------------------------------------ connectome

def plot_connectome(folder, out):
    weights = read_matrix(os.path.join(folder, "weights.csv"))
    if weights is None:
        sys.exit(f"no weights.csv in {folder}")
    lengths = read_matrix(os.path.join(folder, "tract_lengths_mm.csv"))
    fc = read_matrix(os.path.join(folder, "fc.csv"))
    labels = read_labels(os.path.join(folder, "labels.txt"), weights.shape[0])
    order = region_order(labels)
    take = lambda m: None if m is None else m[np.ix_(order, order)]
    weights, lengths, fc = take(weights), take(lengths), take(fc)
    labels = [labels[i] for i in order]
    log_weights = np.log1p(weights)
    colours = [NETWORK_COLOURS.get(network_of(label), "C0") for label in labels]

    consistency = take(read_matrix(os.path.join(folder, "sc_consistency.csv")))
    participant_fc = os.path.join(folder, "fc_participant_vs_group.csv")
    participant_fc = np.loadtxt(participant_fc, delimiter=",", ndmin=1) if os.path.isfile(participant_fc) else None
    figure, axes = plt.subplots(3, 3, figsize=(15, 14))
    # full range, like a plain imshow: a percentile range made single regions stand out as stripes
    off_diagonal = upper(log_weights)
    draw_matrix(axes[0, 0], figure, log_weights, labels, "structure: log(1 + weight)",
                limits=(off_diagonal.min(), off_diagonal.max()))
    if lengths is not None:
        draw_matrix(axes[0, 1], figure, np.where(weights > 0, lengths, np.nan), labels,
                    "tract length (mm); white: connection not in the group SC", cmap="magma")
    if fc is not None:
        draw_matrix(axes[0, 2], figure, fc, labels, "fMRI FC (r)", cmap="RdBu_r", symmetric=True)
        connected = upper(weights) > 0
        draw_scatter(axes[1, 0], upper(log_weights)[connected], upper(fc)[connected],
                     "log(1 + structural weight)", "fMRI FC")
        axes[1, 0].set_title("SC-FC, connected pairs: " + axes[1, 0].get_title())
        if lengths is not None:
            draw_scatter(axes[1, 1], upper(lengths)[connected], upper(fc)[connected], "tract length (mm)", "fMRI FC")
            axes[1, 1].set_title("FC vs distance: " + axes[1, 1].get_title())
        fc_strength = (fc.sum(axis=1) - np.diag(fc)) / (len(labels) - 1)
        draw_scatter(axes[1, 2], log_weights.sum(axis=1), fc_strength, "total structural input (log weights)",
                     "mean FC of the region", colours=colours, size=14)
        axes[1, 2].set_title("regions: " + axes[1, 2].get_title())
        network_legend(axes[1, 2], labels)
    else:
        for axis in axes[1]:
            axis.axis("off")
    if consistency is not None:
        draw_matrix(axes[2, 0], figure, consistency, labels, "share of participants with the connection",
                    cmap="cividis", limits=(0, 1))
    else:
        axes[2, 0].axis("off")
    if participant_fc is not None:
        axes[2, 1].hist(participant_fc, bins=15, color="C1")
        axes[2, 1].set_xlabel("participant FC vs group FC (r)")
        axes[2, 1].set_ylabel("participants")
        axes[2, 1].set_title(f"{participant_fc.size} participants: median r {np.median(participant_fc):.2f}")
    else:
        axes[2, 1].axis("off")
    kept = upper(weights) > 0
    axes[2, 2].hist(upper(log_weights)[kept], bins=40, color="C0")
    axes[2, 2].set_xlabel("log(1 + group weight), kept connections")
    axes[2, 2].set_ylabel("connections")
    if lengths is not None:
        twin = axes[2, 2].inset_axes([0.58, 0.55, 0.38, 0.4])
        twin.hist(upper(lengths)[kept], bins=30, color="C3")
        twin.set_title("tract length (mm)", fontsize=7)
        twin.tick_params(labelsize=6)
    axes[2, 2].set_title("group weights")
    off = ~np.eye(len(labels), dtype=bool)
    figure.suptitle(f"{os.path.basename(os.path.normpath(folder))}: {len(labels)} regions, "
                    f"{100 * (weights[off] > 0).mean():.0f}% of pairs connected")
    figure.tight_layout(rect=(0, 0, 1, network_strip_legend(figure, labels)))
    out = out or os.path.join(folder, "connectome.png")
    figure.savefig(out, dpi=150)
    print(f"Saved {out}")


# ------------------------------------------------------------------ FC fit

def all_candidates(fit_dir):
    """(fitness, generation, number, folder) of every scored candidate with a
    beta_aec.csv, best first; repeats of the same genes (the CMA-ES mean can
    be scored again) are kept once."""
    found, seen = [], set()
    for gen in range(1, 10000):
        gen_dir = run_folders.generation_dir(fit_dir, gen)
        if not os.path.isdir(gen_dir):
            if gen > 1 and not os.path.isdir(run_folders.generation_dir(fit_dir, gen + 1)):
                break
            continue
        for name in os.listdir(gen_dir):
            if not name.startswith("Phenotype"):
                continue
            number = int(name[len("Phenotype"):])
            folder = os.path.join(gen_dir, name)
            json_path = os.path.join(folder, f"network{number}.json")
            if not (os.path.isfile(json_path) and os.path.isfile(os.path.join(folder, "beta_aec.csv"))):
                continue
            with open(json_path) as f:
                info = json.load(f)
            key = tuple(np.round(info.get("genes", []), 6))
            if info["fitness"] >= 1e8 or key in seen:
                continue
            seen.add(key)
            found.append((info["fitness"], gen, number, folder, info.get("values", {})))
    return sorted(found, key=lambda c: c[0])


def plot_top(fit_dir, n_top, out):
    """The target, the n_top best candidates and their mean, with scatters."""
    candidates = all_candidates(fit_dir)[:n_top]
    if not candidates:
        sys.exit(f"no scored candidates in {fit_dir}")
    target_kind = open(os.path.join(fit_dir, "fc_target.txt")).read().strip() \
        if os.path.isfile(os.path.join(fit_dir, "fc_target.txt")) else "structure"
    target_file, target_name = {"fmri": ("fmri_fc.csv", "fMRI FC"), "meg": ("meg_beta_aec.csv", "MEG AEC"),
                                "structure": ("structure.csv", "structure")}[target_kind]
    target = read_matrix(os.path.join(fit_dir, target_file))
    models = [read_matrix(os.path.join(c[3], "beta_aec.csv")) for c in candidates]
    labels = read_labels(os.path.join(fit_dir, "region_labels.txt"), target.shape[0])
    order = region_order(labels)
    reorder = lambda m: m[np.ix_(order, order)]
    target, models = reorder(target), [reorder(m) for m in models]
    labels = [labels[i] for i in order]
    mean_model = np.mean(models, axis=0)

    columns = len(models) + 2
    figure, axes = plt.subplots(2, columns, figsize=(3.6 * columns, 7.4))
    draw_matrix(axes[0, 0], figure, target, labels, f"target: {target_name}",
                cmap="RdBu_r" if target_kind == "fmri" else "viridis", symmetric=target_kind == "fmri")
    axes[1, 0].axis("off")
    for k, (model, candidate) in enumerate(zip(models + [mean_model], candidates + [None]), start=1):
        if candidate is None:
            title = f"mean of the top {len(models)}"
        else:
            fitness, gen, number, _, values = candidate
            g, v = values.get("global_coupling"), values.get("conduction_velocity")
            title = f"#{k}: Gen {gen} P{number}, fit {fitness:.3f}"
            if g is not None and v is not None:
                title += f"\nG {g:.2f}, v {v:.1f} m/s"
        draw_matrix(axes[0, k], figure, model, labels, title)
        axes[0, k].title.set_fontsize(8)
        draw_scatter(axes[1, k], upper(target), upper(model), target_name, "model AEC", size=2)
    figure.suptitle(f"{fit_dir}: best {len(models)} candidates against the {target_name}")
    figure.tight_layout(rect=(0, 0, 1, network_strip_legend(figure, labels)))
    out = out or os.path.join(fit_dir, f"fc_fit_top{len(models)}.png")
    figure.savefig(out, dpi=150)
    print(f"Saved {out}")


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("folder", nargs="?", help="connectome folder (labels.txt, weights.csv, ...)")
    p.add_argument("--fit", metavar="FIT_DIR", help="plot the best candidates of an FC fit instead")
    p.add_argument("--top", type=int, default=4, help="with --fit: how many candidates (default 4)")
    p.add_argument("--out", help="output file")
    args = p.parse_args()
    if args.fit:
        plot_top(run_folders.run_path(args.fit), args.top, args.out)
    elif args.folder:
        plot_connectome(args.folder, args.out)
    else:
        p.error("give a connectome folder, or --fit FIT_DIR")


if __name__ == "__main__":
    main()
