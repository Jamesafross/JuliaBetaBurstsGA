#!/usr/bin/env python3
"""Pareto front of a multi-objective GA run ([ga] mode = "nsga2").

Run by hand on a run's output folder (it is not part of the run itself).
Needs numpy and matplotlib.

Usage: python scripts/plot_pareto_front.py [RUN] [GEN] [options]

RUN is the run folder (default GA_data) and GEN the generation (default the
latest one with a pareto_front.csv). Each generation of an nsga2 run saves
Gen<g>/pareto_front.csv: every phenotype with its Pareto front number, its
mean fitness terms (one per burst statistic, averaged over its evaluations)
and whether it is the picked fit.

The plot has one panel per pair of fitness terms (duration vs amplitude,
duration vs rate, amplitude vs rate for the default three). Lower is better
on both axes. Grey dots are the whole generation, coloured dots the first
Pareto front, and the star the picked fit. If the first front spreads out
along a line from top left to bottom right, one term can only improve at the
cost of the other: the model, not the search, limits the fit. If it collapses
to a small cluster near the bottom left, the terms do not conflict.

The front is drawn in 2D projections of a higher-dimensional front, so a front
point can look dominated in one panel; it is better than that point on a term
not shown in the panel.

Options:
  --gens 10,20,30  overlay the first front of several generations (one colour
                   each) instead of one generation, to see how the front moves;
  --max-sum X      leave out phenotypes whose summed fitness is above X (zooms
                   in on the good region);
  --out FILE       output file (default <RUN>/pareto_front_gen<G>.png).

Examples (from the repository root):

    python scripts/plot_pareto_front.py                  # latest generation
    python scripts/plot_pareto_front.py GA_data 40
    python scripts/plot_pareto_front.py --gens 5,20,40,60 --max-sum 3
"""

import argparse
import csv
import itertools
import os
import re

import matplotlib.pyplot as plt
import numpy as np

PENALTY = 1e8  # penalty fitness is 1e9; anything above this counts as failed

# fitness term column -> axis label
TERM_LABELS = {
    "duration": "Duration term",
    "power": "Amplitude term",
    "num_bursts": "Rate term",
    "interval": "Interval term",
}

FRONT_COLOUR = "#C44E52"
PICK_COLOUR = "#222222"
ALL_COLOUR = "#BBBBBB"


def read_front_csv(path):
    """The rows of a pareto_front.csv as a list of dicts, and the term column names."""
    with open(path, newline="") as f:
        reader = csv.DictReader(f)
        fields = reader.fieldnames
        rows = list(reader)
    # the term columns sit between "crowding" and "sum"
    terms = fields[fields.index("crowding") + 1:fields.index("sum")]
    for row in rows:
        for key in ["front", "phenotype", "n_evaluations", "picked"]:
            row[key] = int(row[key])
        for key in terms + ["sum", "crowding"]:
            row[key] = float(row[key])
    return rows, terms


def latest_generation(run_dir):
    """The highest generation number whose folder has a pareto_front.csv."""
    gens = []
    for name in os.listdir(run_dir):
        match = re.fullmatch(r"Gen(\d+)", name)
        if match and os.path.isfile(os.path.join(run_dir, name, "pareto_front.csv")):
            gens.append(int(match.group(1)))
    if not gens:
        raise SystemExit(f"no Gen<g>/pareto_front.csv in {run_dir}: was the run made with [ga] mode = \"nsga2\"?")
    return max(gens)


def usable(rows, max_sum):
    """Rows that were scored (not failed or early-stopped) and within --max-sum."""
    return [r for r in rows if r["sum"] < PENALTY and (max_sum is None or r["sum"] <= max_sum)]


def term_pairs(terms):
    """Every pair of term columns, one panel each."""
    return list(itertools.combinations(terms, 2))


def make_axes(n_panels):
    """A row of square panels."""
    fig, axes = plt.subplots(1, n_panels, figsize=(4.2 * n_panels, 4.2), squeeze=False)
    return fig, axes[0]


def label_axes(ax, x_term, y_term):
    ax.set_xlabel(TERM_LABELS.get(x_term, x_term))
    ax.set_ylabel(TERM_LABELS.get(y_term, y_term))
    ax.grid(alpha=0.3)


def plot_one_generation(rows, terms, gen, max_sum):
    """Panels for one generation: everyone in grey, front 1 coloured, the pick as a star."""
    rows = usable(rows, max_sum)
    front = [r for r in rows if r["front"] == 1]
    picked = [r for r in rows if r["picked"] == 1]
    pairs = term_pairs(terms)
    fig, axes = make_axes(len(pairs))
    for ax, (x_term, y_term) in zip(axes, pairs):
        ax.scatter([r[x_term] for r in rows], [r[y_term] for r in rows],
                   s=14, color=ALL_COLOUR, label="generation", zorder=1)
        ax.scatter([r[x_term] for r in front], [r[y_term] for r in front],
                   s=26, color=FRONT_COLOUR, label=f"front 1 ({len(front)})", zorder=2)
        ax.scatter([r[x_term] for r in picked], [r[y_term] for r in picked],
                   s=160, marker="*", color=PICK_COLOUR, label="picked fit", zorder=3)
        label_axes(ax, x_term, y_term)
    axes[0].legend(frameon=False, fontsize=8)
    if picked:
        pick = picked[0]
        detail = ", ".join(f"{t} {pick[t]:.3g}" for t in terms)
        fig.suptitle(f"Generation {gen}: picked Phenotype{pick['phenotype']} "
                     f"(sum {pick['sum']:.3g}; {detail})", fontsize=10)
    return fig


def plot_several_generations(run_dir, gens, max_sum):
    """Panels with the first front of each generation in `gens`, one colour per generation."""
    fronts = {}
    terms_seen = None
    for gen in gens:
        path = os.path.join(run_dir, f"Gen{gen}", "pareto_front.csv")
        if not os.path.isfile(path):
            print(f"missing {path}, skipped")
            continue
        rows, terms = read_front_csv(path)
        terms_seen = terms_seen or terms
        fronts[gen] = [r for r in usable(rows, max_sum) if r["front"] == 1]
    if not fronts:
        raise SystemExit("none of those generations has a pareto_front.csv")
    pairs = term_pairs(terms_seen)
    fig, axes = make_axes(len(pairs))
    colours = plt.cm.viridis(np.linspace(0, 0.9, len(fronts)))
    for ax, (x_term, y_term) in zip(axes, pairs):
        for colour, (gen, front) in zip(colours, fronts.items()):
            ax.scatter([r[x_term] for r in front], [r[y_term] for r in front],
                       s=22, color=colour, label=f"gen {gen} ({len(front)})")
            picked = [r for r in front if r["picked"] == 1]
            ax.scatter([r[x_term] for r in picked], [r[y_term] for r in picked],
                       s=140, marker="*", color=colour, edgecolor=PICK_COLOUR, linewidth=0.6)
        label_axes(ax, x_term, y_term)
    axes[0].legend(frameon=False, fontsize=8, title="first front")
    fig.suptitle("First Pareto front by generation (stars: picked fits)", fontsize=10)
    return fig


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("run", nargs="?", default="GA_data", help="run folder (default GA_data)")
    parser.add_argument("gen", nargs="?", type=int, help="generation (default: the latest)")
    parser.add_argument("--gens", help="comma-separated generations to overlay, e.g. 5,20,40")
    parser.add_argument("--max-sum", type=float, help="leave out phenotypes with summed fitness above this")
    parser.add_argument("--out", help="output file (.png, .pdf, .svg)")
    parser.add_argument("--dpi", type=int, default=200)
    parser.add_argument("--show", action="store_true", help="also open an interactive window")
    args = parser.parse_args()

    if args.gens:
        gens = [int(g) for g in args.gens.split(",")]
        fig = plot_several_generations(args.run, gens, args.max_sum)
        out = args.out or os.path.join(args.run, f"pareto_fronts_gens_{'_'.join(map(str, gens))}.png")
    else:
        gen = args.gen if args.gen is not None else latest_generation(args.run)
        rows, terms = read_front_csv(os.path.join(args.run, f"Gen{gen}", "pareto_front.csv"))
        front = [r for r in rows if r["front"] == 1]
        print(f"Generation {gen}: {len(rows)} phenotypes, {len(front)} on the first front")
        fig = plot_one_generation(rows, terms, gen, args.max_sum)
        out = args.out or os.path.join(args.run, f"pareto_front_gen{gen}.png")

    fig.tight_layout()
    fig.savefig(out, dpi=args.dpi)
    print(f"saved {out}")
    if args.show:
        plt.show()


if __name__ == "__main__":
    main()
