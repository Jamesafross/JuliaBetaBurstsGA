#!/usr/bin/env python3
"""Which regions have long beta bursts in each MEG recording, and are they next to each other?

Usage: python scripts/burst_regions.py [MEG_DIR] [--longer-than 230]

MEG_DIR holds the real_data_*.txt files of make_meg_reference.jl (default
meg_data/threshold). The rows of the MEG are taken to be in the "nottingham"
region order, as in config/network. Needs numpy and matplotlib.

For each recording it prints:
  - a histogram of burst duration over the regions: two humps mean two groups;
  - the regions with bursts longer than --longer-than ms, and how they differ
    from the others in rate, amplitude and duration above spectrum-matched noise;
  - neighbours: correlation of each region's duration with the mean of its 3
    nearest regions in the same hemisphere. Real maps are smooth, so clearly
    above 0; about 0 if the long bursts are scattered at random;
  - left-right: correlation between the two copies of each region.
p is the share of random shuffles of the regions that reach the same correlation.
Then the rank correlation of the duration maps of each pair of recordings.

It also draws MEG_DIR/burst_regions.png: every region at its place in the
brain, coloured by burst duration, one row per recording.
"""

import argparse
import os
import re

import matplotlib.pyplot as plt
import numpy as np

SOURCE_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src", "network")
N_NEIGHBOURS = 3
N_SHUFFLES = 5000


# ----------------------------------------------------------------------------
# Regions
# ----------------------------------------------------------------------------

def region_names_and_centres():
    """The 78 region names in the "nottingham" order and their centres (x, y, z in mm),
    read from the Julia source so there is only one copy of the lists."""
    with open(os.path.join(SOURCE_DIR, "connectome.jl")) as file:
        block = re.search(r"const AAL78_REGIONS_NOTTINGHAM_ORDER\s*=\s*\[(.*?)\]", file.read(), re.S).group(1)
    regions = re.findall(r'"(\w+)"', block)
    with open(os.path.join(SOURCE_DIR, "region_order.jl")) as file:
        lines = re.findall(r'"(\w+)" => \(\(([^)]*)\), \(([^)]*)\)\)', file.read())
    centres = {name: [[float(x) for x in side.split(",")] for side in sides] for name, *sides in lines}
    names = [region + side for side in ("_L", "_R") for region in regions]
    return names, np.array([centres[region][side] for side in (0, 1) for region in regions])


def nearest_regions(centres):
    """For each region, the N_NEIGHBOURS nearest regions in its own hemisphere."""
    distances = np.linalg.norm(centres[:, None] - centres[None], axis=2)
    right = np.arange(len(centres)) >= len(centres) // 2
    distances[right[:, None] != right[None]] = np.inf
    np.fill_diagonal(distances, np.inf)
    return np.argsort(distances, axis=1)[:, :N_NEIGHBOURS]


# ----------------------------------------------------------------------------
# Maps
# ----------------------------------------------------------------------------

def correlation(a, b):
    """Pearson correlation over the entries that both have."""
    both = np.isfinite(a) & np.isfinite(b)
    return np.corrcoef(a[both], b[both])[0, 1]


def ranks(values):
    """The rank of each value (NaN stays NaN)."""
    result = np.full(len(values), np.nan)
    finite = np.flatnonzero(np.isfinite(values))
    result[finite[np.argsort(values[finite])]] = np.arange(len(finite))
    return result


def neighbour_correlation(values, neighbours):
    """How alike a region and its nearest regions are."""
    around = values[neighbours]
    known = np.isfinite(around)
    counts = known.sum(axis=1)
    means = np.where(counts > 0, np.where(known, around, 0).sum(axis=1) / np.maximum(counts, 1), np.nan)
    return correlation(values, means)


def left_right_correlation(values):
    """How alike the left and right copies of the regions are."""
    half = len(values) // 2
    return correlation(values[:half], values[half:])


def with_p_value(statistic, values, rng):
    """`statistic(values)` and the share of shuffled maps that reach it."""
    observed = statistic(values)
    shuffled = [statistic(rng.permutation(values)) for _ in range(N_SHUFFLES)]
    return observed, (1 + np.sum(np.array(shuffled) >= observed)) / (1 + N_SHUFFLES)


# ----------------------------------------------------------------------------
# Output
# ----------------------------------------------------------------------------

def print_histogram(durations, edges):
    """One line of # per duration bin."""
    counts, _ = np.histogram(durations[np.isfinite(durations)], edges)
    for low, high, count in zip(edges[:-1], edges[1:], counts):
        print(f"  {low:4.0f}-{high:<4.0f} {'#' * count} {count if count else ''}")


def print_groups(stats, is_long):
    """Median of every statistic in the long-burst regions and in the others."""
    print(f"  {'median of':<28}{'long':>8}{'others':>9}")
    for name, values in stats.items():
        groups = [values[group & np.isfinite(values)] for group in (is_long, ~is_long)]
        print(f"  {name:<28}" + "".join(f"{np.median(g):>{w}.3g}" if g.size else f"{'-':>{w}}"
                                        for g, w in zip(groups, (8, 9))))


def print_long_regions(names, durations, is_long):
    """Names of the long-burst regions, longest first: in both hemispheres, then in one."""
    half = len(names) // 2
    regions = [name[:-2] for name in names[:half]]
    longest = lambda k: -np.nanmax([durations[k], durations[k + half]])
    in_both = [k for k in range(half) if is_long[k] and is_long[k + half]]
    in_one = [k for k in range(half) if is_long[k] != is_long[k + half]]
    print("  both sides: " + (", ".join(regions[k] for k in sorted(in_both, key=longest)) or "none"))
    print("  one side:   " + (", ".join(regions[k] + ("_L" if is_long[k] else "_R")
                                        for k in sorted(in_one, key=longest)) or "none"))


def draw_maps(recordings, titles, centres, path):
    """Regions seen from above, from the left and from the right, coloured by burst duration."""
    half = len(centres) // 2
    x, y, z = centres.T
    everything = np.arange(len(centres))
    views = [("From above (front at the top)", x, y, everything[np.argsort(z)]),
             ("Left hemisphere (front on the left)", -y, z, everything[:half][np.argsort(-x[:half])]),
             ("Right hemisphere (front on the right)", y, z, everything[half:][np.argsort(x[half:])])]
    all_values = np.concatenate(recordings)
    low, high = np.nanpercentile(all_values, [2, 98])
    fig, axes = plt.subplots(len(recordings), 3, figsize=(12, 3.7 * len(recordings)), squeeze=False,
                             layout="constrained")
    for row, (durations, title) in enumerate(zip(recordings, titles)):
        for ax, (view, across, up, order) in zip(axes[row], views):
            points = ax.scatter(across[order], up[order], c=durations[order], cmap="inferno", vmin=low, vmax=high,
                                s=130, edgecolors="0.6", linewidths=0.7, plotnonfinite=False)
            ax.set_aspect("equal")
            ax.margins(0.08)
            ax.set_xticks([])
            ax.set_yticks([])
            ax.spines[:].set_visible(False)
            if row == 0:
                ax.set_title(view, fontsize=11)
        axes[row, 0].set_ylabel(title, fontsize=11)
    fig.colorbar(points, ax=axes, shrink=0.6, label="Mean burst duration (ms)", extend="both")
    fig.savefig(path, dpi=180)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("meg_dir", nargs="?", default=os.path.join("meg_data", "threshold"),
                        help="folder with real_data_*.txt (default meg_data/threshold)")
    parser.add_argument("--longer-than", type=float, default=230, help="ms, what counts as a long burst (default 230)")
    args = parser.parse_args()

    def read(suffix):
        path = os.path.join(args.meg_dir, f"real_data_{suffix}.txt")
        return np.loadtxt(path, ndmin=2) if os.path.isfile(path) else None

    tables = {"duration (ms)": read("burst_duration"), "rate (per s)": read("num_bursts"),
              "amplitude": read("burst_power"), "duration above noise (ms)": read("burst_duration_excess"),
              "amplitude above noise": read("burst_power_excess")}
    tables = {name: table for name, table in tables.items() if table is not None}
    if "duration (ms)" not in tables:
        raise SystemExit(f"no real_data_burst_duration.txt in {args.meg_dir}")
    durations = tables["duration (ms)"]
    names, centres = region_names_and_centres()
    if durations.shape[1] != len(names):
        raise SystemExit(f"the MEG has {durations.shape[1]} regions, not the {len(names)} of the AAL atlas")

    titles = [f"recording {k + 1}" for k in range(len(durations))]
    files_path = os.path.join(args.meg_dir, "real_data_files.txt")
    if os.path.isfile(files_path):
        with open(files_path) as file:
            files = [line.strip() for line in file if line.strip()]
        if len(files) == len(titles):
            titles = [os.path.splitext(name)[0] for name in files]

    neighbours = nearest_regions(centres)
    rng = np.random.default_rng(0)
    edges = np.arange(10 * np.floor(np.nanmin(durations) / 10), np.nanmax(durations) + 10, 10)
    for k, title in enumerate(titles):
        values = durations[k]
        is_long = values > args.longer_than      # a region without bursts (NaN) is not long
        print(f"\n{title}: {is_long.sum()} of {len(values)} regions have bursts longer than {args.longer_than:g} ms")
        print_histogram(values, edges)
        print_groups({name: table[k] for name, table in tables.items()}, is_long)
        print_long_regions(names, values, is_long)
        for label, statistic in (("neighbours", lambda v: neighbour_correlation(v, neighbours)),
                                 ("left-right", left_right_correlation)):
            r, p = with_p_value(statistic, values, rng)
            print(f"  {label}: r = {r:.2f} (p = {p:.2g})")

    print("\nSame places in different people (rank correlation of the duration maps):")
    for a in range(len(titles)):
        for b in range(a + 1, len(titles)):
            both = np.isfinite(durations[a]) & np.isfinite(durations[b])
            r = correlation(ranks(durations[a][both]), ranks(durations[b][both]))
            print(f"  {titles[a]} and {titles[b]}: {r:.2f}")

    path = os.path.join(args.meg_dir, "burst_regions.png")
    draw_maps(durations, titles, centres, path)
    print(f"\nSaved {path}")


if __name__ == "__main__":
    main()
