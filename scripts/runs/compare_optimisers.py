#!/usr/bin/env python3
"""Compare a GA run with a CMA-ES run on the same budget.

Reads GA_data/progress.csv and CMAES_from_ga/progress.csv (one row per
generation) and plots, against the computing time spent (cumulative
hours, so both are on the same budget when run on the same machine with
the same trials):

- GA: best mean fitness of the elites (solid) and the best single score of
  each generation (dotted);
- CMA-ES: fitness of the distribution mean (solid) and the best single
  score of each generation (dotted).

The best single score of a generation is optimistic (the luckiest of many
noisy scores), so judge by the solid lines, and rescore the final picks on
fresh noise with scripts/runs/rescore_phenotypes.jl. Needs numpy and matplotlib.

    bfit compare_optimisers [--ga GA_data] [--cmaes CMAES_from_ga] [--out compare.png]
"""

import argparse
import csv
import math
import os
import sys

import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "shared"))
import run_folders

PENALTY = 1e8  # penalty fitness is 1e9; anything above this counts as failed


def read_progress(path):
    """Columns of a progress.csv as float arrays (missing or text values -> NaN)."""
    with open(path, newline="") as f:
        rows = list(csv.DictReader(f))
    columns = {}
    for name in rows[0].keys():
        values = []
        for row in rows:
            try:
                value = float(row.get(name) or "nan")
            except ValueError:
                value = math.nan
            values.append(math.nan if value >= PENALTY else value)
        columns[name] = np.array(values)
    return columns


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--ga", default="GA_data", help="GA output folder")
    parser.add_argument("--cmaes", default="CMAES_from_ga", help="CMA-ES output folder")
    parser.add_argument("--out", default=os.path.join("runs", "compare_optimisers.png"), help="figure to save")
    args = parser.parse_args()
    args.ga, args.cmaes = run_folders.run_path(args.ga), run_folders.run_path(args.cmaes)
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)

    runs = []  # (label, colour, progress, solid column, dotted column)
    if os.path.isfile(os.path.join(args.ga, "progress.csv")):
        runs.append(("GA", "#0072B2", read_progress(os.path.join(args.ga, "progress.csv")),
                     "best_mean_fitness", "best_this_gen"))
    if os.path.isfile(os.path.join(args.cmaes, "progress.csv")):
        runs.append(("CMA-ES", "#D55E00", read_progress(os.path.join(args.cmaes, "progress.csv")),
                     "mean_fitness", "best_this_gen"))
    if not runs:
        raise SystemExit(f"no progress.csv in {args.ga} or {args.cmaes}")

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
    for label, colour, progress, solid, dotted in runs:
        hours = np.cumsum(np.nan_to_num(progress["minutes"])) / 60
        generations = progress["generation"]
        solid_label = "elites' best mean" if label == "GA" else "distribution mean"
        for ax, x in zip(axes, (hours, generations)):
            ax.plot(x, progress[solid], color=colour, lw=2, label=f"{label}: {solid_label}")
            ax.plot(x, progress[dotted], color=colour, lw=1, ls=":", label=f"{label}: best of generation")
        print(f"{label}: {len(generations):.0f} generations in {hours[-1]:.1f} h; "
              f"last {solid_label} {progress[solid][-1]:.3g}")

    axes[0].set_xlabel("computing time (hours, cumulative)")
    axes[1].set_xlabel("generation")
    for ax in axes:
        ax.set_ylabel("fitness (lower is better)")
        ax.set_yscale("log")
        ax.grid(alpha=0.3)
    axes[0].legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(args.out, dpi=150)
    print(f"saved {args.out}")


if __name__ == "__main__":
    main()
