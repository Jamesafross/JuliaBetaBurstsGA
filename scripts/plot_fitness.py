#!/usr/bin/env python3
"""Fitness against generation: the best phenotype and the next few of each generation.

Run by hand on the output of a GA or CMA-ES run (it is not part of the run
itself). Needs numpy and matplotlib.

For every generation folder Gen<g> the phenotypes are ranked by fitness (lower
is better). The best one is drawn as a bold line, ranks 2 to --top as thinner,
lighter lines. A rank line joins whoever held that rank in each generation, so
it does not follow one phenotype. Failed and early-stopped phenotypes are left
out.

Usage: python scripts/plot_fitness.py [RUN ...] [UP_TO_GEN] [options]

RUN is a run folder (GA_data, CMAES_data, ...; "GA" and "CMAES" are short for
those) and defaults to GA_data. UP_TO_GEN plots generations up to and including
that one; without it every generation so far is plotted.

Examples (from the repository root):

    # best + top 5 of the GA run, every generation so far
    python scripts/plot_fitness.py

    # the GA run up to generation 40
    python scripts/plot_fitness.py GA 40

    # rank by mean fitness over each phenotype's life (less noisy for elites)
    python scripts/plot_fitness.py --rank mean

    # GA and CMA-ES on one plot, top 3 each, saved as PDF
    python scripts/plot_fitness.py GA CMAES --top 3 --out fitness.pdf

    # linear y axis, generations 10 to 80 only
    python scripts/plot_fitness.py GA 80 --from-gen 10 --linear
"""

import argparse
import json
import math
import os
import re

import matplotlib.pyplot as plt
import matplotlib.ticker
import numpy as np

PENALTY = 1e8  # penalty fitness is 1e9; anything above this counts as failed

# one colour per run folder (same seaborn palette as plot_violins.py)
RUN_COLOURS = ["#4C72B0", "#C44E52", "#55A868", "#8172B3", "#CCB974", "#64B5CD"]


def generation_folders(data_dir):
    """Sorted list of (generation number, folder) for every Gen<g> in data_dir."""
    found = []
    for name in os.listdir(data_dir):
        match = re.fullmatch(r"Gen(\d+)", name)
        if match and os.path.isdir(os.path.join(data_dir, name)):
            found.append((int(match.group(1)), os.path.join(data_dir, name)))
    return sorted(found)


def phenotype_fitness(json_path, rank_by):
    """Fitness of one phenotype from its phenotype<i>.json, or None if it failed.

    rank_by = "current": the score it got in this generation;
    rank_by = "mean":    the mean of all its (non-failed) scores so far.
    """
    with open(json_path) as f:
        data = json.load(f)
    if rank_by == "mean":
        scores = [s for s in (data.get("fitness_history") or []) if s is not None and s < PENALTY]
        return float(np.mean(scores)) if scores else None
    score = data.get("current_fitness")
    return float(score) if score is not None and score < PENALTY else None


def sorted_fitnesses(gen_dir, rank_by):
    """All usable fitnesses of one generation, best (lowest) first."""
    fitnesses = []
    for name in os.listdir(gen_dir):
        match = re.fullmatch(r"Phenotype(\d+)", name)
        if not match:
            continue
        json_path = os.path.join(gen_dir, name, f"phenotype{match.group(1)}.json")
        if os.path.isfile(json_path):
            fitness = phenotype_fitness(json_path, rank_by)
            if fitness is not None:
                fitnesses.append(fitness)
    return sorted(fitnesses)


def rank_table(data_dir, rank_by, top, first_gen, last_gen=None):
    """Generations and a (generations x top) array: column k is the (k+1)-th best fitness.

    A generation with fewer than `top` usable phenotypes gets NaN in the missing ranks.
    """
    generations, rows = [], []
    for gen, gen_dir in generation_folders(data_dir):
        if gen < first_gen or (last_gen is not None and gen > last_gen):
            continue
        fitnesses = sorted_fitnesses(gen_dir, rank_by)
        if not fitnesses:
            continue
        row = fitnesses[:top] + [math.nan] * (top - len(fitnesses[:top]))
        generations.append(gen)
        rows.append(row)
    return np.array(generations), np.array(rows)


def draw_run(ax, generations, table, colour, label):
    """Best as a bold line, ranks 2..top as thinner lines that fade with rank."""
    top = table.shape[1]
    for k in range(top - 1, 0, -1):  # draw from worst to best so the best sits on top
        fade = 0.65 - 0.4 * (k - 1) / max(top - 2, 1)
        ax.plot(generations, table[:, k], color=colour, lw=1.1, alpha=fade,
                label=f"{label} ranks 2-{top}" if k == 1 else None)
    ax.plot(generations, table[:, 0], color=colour, lw=2.8, label=f"{label} best")
    if len(generations) <= 40:  # mark points when there are few generations
        ax.scatter(generations, table[:, 0], color=colour, s=18, zorder=3)


def split_inputs(inputs):
    """Run folders and the last generation (None = all) from the positional arguments."""
    last_gen = None
    if inputs and inputs[-1].isdigit():
        last_gen = int(inputs[-1])
        inputs = inputs[:-1]
    short_names = {"GA": "GA_data", "CMAES": "CMAES_data", "CMA-ES": "CMAES_data"}
    run_dirs = [short_names.get(name.upper(), name) for name in inputs] or ["GA_data"]
    return run_dirs, last_gen


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("inputs", nargs="*", metavar="RUN [UP_TO_GEN]",
                        help="run folders (default GA_data; GA and CMAES are short for GA_data and "
                             "CMAES_data; several are overlaid), optionally followed by the last generation")
    parser.add_argument("--top", type=int, default=5, help="ranks to draw, best included (default 5)")
    parser.add_argument("--rank", choices=["current", "mean"], default="current",
                        help="rank by this generation's score (current) or the mean over each phenotype's life")
    parser.add_argument("--from-gen", type=int, default=0, help="first generation to show")
    parser.add_argument("--linear", action="store_true", help="linear y axis (default is log)")
    parser.add_argument("--out", help="output file (.png, .pdf, .svg); default <first run folder>/fitness_by_gen[_to_gen<G>].png")
    parser.add_argument("--dpi", type=int, default=200)
    parser.add_argument("--show", action="store_true", help="also open an interactive window")
    args = parser.parse_args()
    run_dirs, last_gen = split_inputs(args.inputs)

    fig, ax = plt.subplots(figsize=(9, 5))
    plotted = 0
    for n, data_dir in enumerate(run_dirs):
        if not os.path.isdir(data_dir):
            print(f"missing {data_dir}, skipped")
            continue
        generations, table = rank_table(data_dir, args.rank, args.top, args.from_gen, last_gen)
        if len(generations) == 0:
            print(f"{data_dir}: no scored generations, skipped")
            continue
        label = os.path.basename(os.path.normpath(data_dir)).replace("_data", "")
        draw_run(ax, generations, table, RUN_COLOURS[n % len(RUN_COLOURS)], label)
        print(f"{data_dir}: generations {generations[0]}-{generations[-1]}, "
              f"best {np.nanmin(table[:, 0]):.4g} (gen {generations[np.nanargmin(table[:, 0])]})")
        plotted += 1
    if plotted == 0:
        raise SystemExit("nothing to plot")

    if not args.linear:
        ax.set_yscale("log")
        plain = matplotlib.ticker.FuncFormatter(lambda y, _: f"{y:g}")
        ax.yaxis.set_major_formatter(plain)
        ax.yaxis.set_minor_formatter(plain)
    ax.set_xlabel("Generation", fontsize=14)
    ax.set_ylabel("Fitness (lower is better)", fontsize=14)
    ax.set_title(f"Best and top {args.top} per generation (ranked by {args.rank} fitness)", fontsize=13)
    ax.tick_params(labelsize=11)
    ax.grid(color="0.92", lw=0.8)
    ax.set_axisbelow(True)
    ax.legend(frameon=False, fontsize=10)
    fig.tight_layout()

    suffix = "" if last_gen is None else f"_to_gen{last_gen}"
    out = args.out or os.path.join(run_dirs[0], f"fitness_by_gen{suffix}.png")
    fig.savefig(out, dpi=args.dpi)
    print(f"saved {out}")
    if args.show:
        plt.show()


if __name__ == "__main__":
    main()
