#!/usr/bin/env python3
"""Plots of an ABC-SMC run (programs/abc.jl): the cloud of acceptable parameter sets.

Run by hand on the run's output folder (it is not part of the run itself).
Needs numpy and matplotlib.

Usage: python scripts/plot_abc.py [RUN] [GEN] [options]

RUN is the ABC run folder (default ABC_data); GEN is the generation to show
(default the last finished one). Three figures are saved in RUN:

  abc_posterior.png  one panel per parameter: the weighted histogram of the
                     particles of GEN (dark) over that of generation 1, which
                     is the prior (light). A parameter whose histogram is
                     still as wide as the prior is not pinned down by the
                     burst statistics; a narrow one is.
  abc_terms.png      one fitness term against another (default duration
                     against the amplitude width term, or amplitude if there
                     are no width terms), for every proposal of every
                     generation (grey) and the particles of GEN (coloured by
                     weight). If no point reaches the bottom-left corner, no
                     parameter set fits both statistics at once: the model has
                     to trade one against the other.
  abc_progress.png   epsilon, acceptance rate and effective sample size by
                     generation.

Options:
  --terms A B   the two fitness terms to plot against each other, by column
                name in particles.csv (e.g. duration power_width num_bursts)
  --out DIR     where to save the figures (default RUN)

Examples (from the repository root):

    python scripts/plot_abc.py                         # ABC_data, last generation
    python scripts/plot_abc.py ABC_data 6
    python scripts/plot_abc.py ABC_rec1 --terms duration num_bursts
"""

import argparse
import csv
import json
import math
import os

import matplotlib.pyplot as plt
import numpy as np

import run_folders


def read_csv(path):
    """A CSV file as (column names, rows of strings)."""
    with open(path, newline="") as f:
        rows = list(csv.reader(f))
    return rows[0], rows[1:]


def column(header, rows, name, dtype=float):
    """One named column of a CSV as a numpy array."""
    k = header.index(name)
    return np.array([dtype(row[k]) for row in rows])


def finished_generations(run_dir):
    """Generations with a population.json (finished), in order."""
    folders = run_folders.generation_folders(run_dir)
    return sorted(g for g, d in folders.items() if os.path.isfile(os.path.join(d, "population.json")))


def plot_posterior(run_dir, gen, out_dir):
    """Weighted histograms of each parameter: generation `gen` over the prior (generation 1)."""
    with open(os.path.join(run_folders.generation_dir(run_dir, gen), "population.json")) as f:
        population = json.load(f)
    parameters = population["genes"]
    log_scaled = {name.strip() for name in population["log_scale"].split(",")}
    prior_header, prior_rows = read_csv(os.path.join(run_folders.generation_dir(run_dir, 1), "particles.csv"))
    header, rows = read_csv(os.path.join(run_folders.generation_dir(run_dir, gen), "particles.csv"))
    weights = column(header, rows, "weight")
    n_cols = 5
    n_rows = math.ceil(len(parameters) / n_cols)
    fig, axes = plt.subplots(n_rows, n_cols, figsize=(3.0 * n_cols, 2.2 * n_rows))
    for ax, name in zip(axes.flat, parameters):
        prior_values = column(prior_header, prior_rows, name)
        values = column(header, rows, name)
        low = min(prior_values.min(), values.min())
        high = max(prior_values.max(), values.max())
        log = name in log_scaled and low > 0
        bins = np.geomspace(low, high, 25) if log else np.linspace(low, high, 25)
        ax.hist(prior_values, bins=bins, density=True, color="0.85", label="generation 1 (prior)")
        ax.hist(values, bins=bins, weights=weights, density=True, color="C0", alpha=0.8, label=f"generation {gen}")
        if log:
            ax.set_xscale("log")
        ax.set_title(name, fontsize=10)
        ax.set_yticks([])
    for ax in list(axes.flat)[len(parameters):]:
        ax.axis("off")
    axes.flat[0].legend(fontsize=7)
    epsilon = population["epsilon"]      # null (no tolerance) in generation 1
    epsilon_text = "none" if epsilon is None else f"{epsilon:.3g}"
    fig.suptitle(f"ABC-SMC posterior, generation {gen} (epsilon {epsilon_text}, {len(weights)} particles)")
    fig.tight_layout()
    path = os.path.join(out_dir, "abc_posterior.png")
    fig.savefig(path, dpi=130)
    return path


def plot_terms(run_dir, gen, out_dir, terms=None):
    """One fitness term against another: every proposal (grey) and the particles of `gen`."""
    header, rows = read_csv(os.path.join(run_folders.generation_dir(run_dir, gen), "particles.csv"))
    if terms is None:
        second = "power_width" if "power_width" in header else "power"
        terms = ("duration", second)
    for name in terms:
        if name not in header:
            raise SystemExit(f"no fitness term '{name}' in particles.csv (columns: {', '.join(header)})")
    fig, ax = plt.subplots(figsize=(6, 5))
    for g in finished_generations(run_dir):
        p_header, p_rows = read_csv(os.path.join(run_folders.generation_dir(run_dir, g), "proposals.csv"))
        x, y = column(p_header, p_rows, terms[0]), column(p_header, p_rows, terms[1])
        scored = np.isfinite(x) & np.isfinite(y)
        ax.scatter(x[scored], y[scored], s=6, color="0.75", label="all proposals" if g == 1 else None)
    weights = column(header, rows, "weight")
    points = ax.scatter(column(header, rows, terms[0]), column(header, rows, terms[1]), s=18,
                        c=weights, cmap="viridis", label=f"particles of generation {gen}")
    fig.colorbar(points, ax=ax, label="weight")
    ax.set_xlabel(f"{terms[0]} term")
    ax.set_ylabel(f"{terms[1]} term")
    ax.set_xlim(left=0)
    ax.set_ylim(bottom=0)
    ax.legend(fontsize=8)
    ax.set_title("Can both statistics be fitted at once? (lower is better)")
    fig.tight_layout()
    path = os.path.join(out_dir, "abc_terms.png")
    fig.savefig(path, dpi=130)
    return path


def plot_progress(run_dir, out_dir):
    """Epsilon, acceptance rate and effective sample size by generation, from progress.csv."""
    header, rows = read_csv(os.path.join(run_dir, "progress.csv"))
    generation = column(header, rows, "generation", int)
    fig, axes = plt.subplots(1, 3, figsize=(12, 3.2))
    for ax, name, label in zip(axes, ("epsilon", "acceptance_rate", "effective_sample_size"),
                               ("epsilon (fitness)", "acceptance rate", "effective sample size")):
        values = column(header, rows, name)
        ax.plot(generation, values, "o-")
        ax.set_xlabel("generation")
        ax.set_title(label)
    axes[1].set_yscale("log")
    fig.tight_layout()
    path = os.path.join(out_dir, "abc_progress.png")
    fig.savefig(path, dpi=130)
    return path


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("run", nargs="?", default="ABC_data")
    parser.add_argument("gen", nargs="?", type=int)
    parser.add_argument("--terms", nargs=2, metavar=("A", "B"))
    parser.add_argument("--out")
    args = parser.parse_args()
    generations = finished_generations(args.run)
    if not generations:
        raise SystemExit(f"no finished ABC generation in {args.run}")
    gen = args.gen if args.gen is not None else generations[-1]
    if gen not in generations:
        raise SystemExit(f"generation {gen} of {args.run} is not finished (finished: {generations})")
    out_dir = args.out or args.run
    os.makedirs(out_dir, exist_ok=True)
    for path in (plot_posterior(args.run, gen, out_dir), plot_terms(args.run, gen, out_dir, args.terms),
                 plot_progress(args.run, out_dir)):
        print("saved", path)


if __name__ == "__main__":
    main()
