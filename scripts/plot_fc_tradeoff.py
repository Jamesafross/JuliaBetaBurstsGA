"""Burst fitness against FC match, for every candidate of a network fit.

    python3 scripts/plot_fc_tradeoff.py [RUN]      # RUN: the fit's folder, default Network_fit

With [fit] fc_weight > 0 the fitness of programs/network_fit.jl is the burst
fitness plus fc_weight x (1 - r), with r the correlation of the candidate's
beta AEC with the MEG's. This splits the two again: across is r (right is
better), up is the burst fitness alone (lower is better), coloured by
generation. The bottom-right edge of the cloud is the trade-off between the
two. The CMA-ES mean of each generation (Phenotype1) is drawn solid and ringed; in
generation 1 it is the starting point, before any refit.

Prints the candidates with the best r and each generation's mean, and saves
RUN/fc_tradeoff.png.

With --pick W it prints only the phenotype file of the candidate that would be
best at fc_weight W, to start another fit from:

    python3 scripts/plot_fc_tradeoff.py Network_fit --pick 10
"""

import argparse
import json
import os
import re
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.colors
import matplotlib.pyplot as plt
import matplotlib.ticker
import numpy as np

import run_folders

PENALTY = 1e8  # the penalty for a failed candidate is 1e9


def read_candidates(run_dir, fc_weight):
    """One dict per scored candidate: generation, number, r, burst fitness and fitted values."""
    candidates = []
    for gen, gen_dir in sorted(run_folders.generation_folders(run_dir).items()):
        for name in os.listdir(gen_dir):
            match = re.fullmatch(r"Phenotype(\d+)", name)
            path = os.path.join(gen_dir, name, f"network{match.group(1)}.json") if match else ""
            if not os.path.isfile(path):
                continue
            with open(path) as f:
                saved = json.load(f)
            r, fitness = saved.get("aec_vs_meg"), saved["fitness"]
            if r is None or fitness >= PENALTY:
                continue
            candidates.append({"gen": gen, "number": int(match.group(1)),
                               "folder": os.path.join(gen_dir, name), "r": r, "fitness": fitness,
                               "burst": fitness - fc_weight * (1 - r), "values": saved["values"]})
    return candidates


def describe(candidate):
    values = " ".join(f"{name}={value:.3g}" for name, value in candidate["values"].items())
    return (f"  Gen{candidate['gen']:<3} Phenotype{candidate['number']:<3} r {candidate['r']:6.3f}  "
            f"burst {candidate['burst']:6.2f}  total {candidate['fitness']:6.2f}  {values}")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("run", nargs="?", default="Network_fit", help="the fit's folder (default: Network_fit)")
    parser.add_argument("--top", type=int, default=10, help="how many of the best r to print (default 10)")
    parser.add_argument("--pick", type=float, metavar="W",
                        help="print only the phenotype file of the best candidate at fc_weight W (no plot)")
    args = parser.parse_args()
    if not os.path.isfile(os.path.join(args.run, "network.toml")):
        sys.exit(f"no network.toml in {args.run}: is it a network fit's folder?")

    fit_settings = run_folders.network_fit_settings(args.run)
    fc_weight = float(fit_settings.get("fc_weight", 0))
    has_mean = fit_settings.get("evaluate_mean", "true") == "true"
    candidates = read_candidates(args.run, fc_weight)
    if not candidates:
        sys.exit(f"no candidate in {args.run} has a correlation with the MEG AEC")
    if args.pick is not None:
        best = min(candidates, key=lambda c: c["burst"] + args.pick * (1 - c["r"]))
        print(describe(best), file=sys.stderr)
        print(os.path.join(best["folder"], f"phenotype{best['number']}.json"))
        return
    means = sorted((c for c in candidates if has_mean and c["number"] == 1), key=lambda c: c["gen"])

    print(f"{len(candidates)} candidates, fc_weight {fc_weight:g}. Best r with the MEG AEC:")
    for candidate in sorted(candidates, key=lambda c: -c["r"])[:args.top]:
        print(describe(candidate))
    if means:
        print("CMA-ES mean of each generation (Gen1: the starting point):")
        for candidate in means:
            print(describe(candidate))

    figure, ax = plt.subplots(figsize=(7.5, 5.5), layout="constrained")
    # one distinct colour per generation (viridis without its palest yellow)
    first, last = min(c["gen"] for c in candidates), max(c["gen"] for c in candidates)
    n_generations = last - first + 1
    colours = matplotlib.colors.ListedColormap(matplotlib.colormaps["viridis"](np.linspace(0, 0.95, n_generations)))
    steps = matplotlib.colors.BoundaryNorm(np.arange(first, last + 2) - 0.5, n_generations)
    # the sampled candidates stay faint, so the means stand out (without means, all are drawn solid)
    ax.scatter([c["r"] for c in candidates], [c["burst"] for c in candidates],
               c=[c["gen"] for c in candidates], cmap=colours, norm=steps,
               s=34, alpha=0.3 if means else 1, linewidths=0)
    if means:
        ax.scatter([c["r"] for c in means], [c["burst"] for c in means],
                   c=[c["gen"] for c in means], cmap=colours, norm=steps, s=95, edgecolors="black",
                   linewidths=1.6, zorder=3, label="CMA-ES mean of a generation")
        ax.plot(means[0]["r"], means[0]["burst"], "*", ms=15, color="#C44E52", zorder=4, label="start (Gen1 mean)")
        ax.legend(frameon=False)
    if max(c["burst"] for c in candidates) > 4 * min(c["burst"] for c in candidates):
        ax.set_yscale("log")
        plain = matplotlib.ticker.FuncFormatter(lambda y, _: f"{y:g}")
        ax.yaxis.set_major_formatter(plain)
        ax.yaxis.set_minor_formatter(plain)
    ax.set_xlabel("r of the beta AEC with the MEG's (right is better)")
    ax.set_ylabel("Burst fitness without the FC term (lower is better)")
    ax.set_title(f"{os.path.basename(os.path.normpath(args.run))}: bursts against FC, every candidate")
    tick_step = -(-n_generations // 20)     # every generation, or fewer in a long fit
    bar = figure.colorbar(matplotlib.cm.ScalarMappable(steps, colours), ax=ax, label="Generation",
                          ticks=np.arange(first, last + 1, tick_step))
    bar.minorticks_off()
    out = os.path.join(args.run, "fc_tradeoff.png")
    figure.savefig(out, dpi=200)
    print(f"Saved {out}")


if __name__ == "__main__":
    main()
