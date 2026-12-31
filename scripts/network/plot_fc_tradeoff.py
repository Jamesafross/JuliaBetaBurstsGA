"""Burst fitness against FC match, for every candidate of a network fit.

    bfit plot_fc_tradeoff [RUN]      # RUN: the fit's folder, default Network_fit

With [fit] fc_weight > 0 the fitness of programs/network_fit.jl is the burst
fitness plus fc_weight x (1 - r), with r the correlation of the candidate's
beta AEC with the MEG's. This splits the two again: across is r (right is
better), up is the burst fitness alone (lower is better), coloured by
generation. The bottom-right edge of the cloud is the trade-off between the
two. A second panel does the same for the pattern r: the match left when each
region's overall strength is taken out of both matrices ([fit]
fc_pattern_weight adds its own term, which is also left out of the burst
fitness here), and a third for the SSIM, which also counts how strong the FC
is ([fit] fc_ssim_weight, left out in the same way). The CMA-ES mean of each generation (Phenotype1) is drawn solid and ringed; in
generation 1 it is the starting point, before any refit.

Prints the candidates with the best r and each generation's mean, and saves
RUN/fc_tradeoff.png.

With --pick W it prints only the phenotype file of the candidate that would be
best at fc_weight W, to start another fit from:

    bfit plot_fc_tradeoff Network_fit --pick 10

and with --pick-pattern P as well, the best at fc_weight W and fc_pattern_weight P.
--pick-ssim S counts the SSIM too, at fc_ssim_weight S.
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

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "shared"))
import run_folders
from fc_pattern import pattern_in_fitness, pattern_vs_meg, ssim_vs_meg

PENALTY = 1e8  # the penalty for a failed candidate is 1e9


def read_candidates(run_dir, fc_weight, fc_pattern_weight, fc_ssim_weight):
    """One dict per scored candidate: generation, number, r, pattern r, SSIM, burst fitness and fitted values."""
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
            pattern = pattern_vs_meg(run_dir, os.path.join(gen_dir, name), saved)
            fc_terms = fc_weight * (1 - r) + (fc_pattern_weight * (1 - pattern_in_fitness(saved)) if fc_pattern_weight > 0 else 0)
            ssim = ssim_vs_meg(run_dir, os.path.join(gen_dir, name), saved)
            fc_terms += fc_ssim_weight * (1 - ssim) if fc_ssim_weight > 0 else 0
            fc_terms += saved.get("beta_term") or 0      # [fit] beta_weight
            candidates.append({"gen": gen, "number": int(match.group(1)),
                               "folder": os.path.join(gen_dir, name), "r": r, "pattern": pattern, "ssim": ssim, "beta_share": saved.get("beta_share"),
                               "fitness": fitness, "burst": fitness - fc_terms, "values": saved["values"]})
    return candidates


def describe(candidate):
    values = " ".join(f"{name}={value:.3g}" for name, value in candidate["values"].items())
    return (f"  Gen{candidate['gen']:<3} Phenotype{candidate['number']:<3} r {candidate['r']:6.3f}  "
            f"pattern r {candidate['pattern']:6.3f}  SSIM {candidate['ssim']:6.3f}  "
            + (f"beta share {candidate['beta_share']:.2f}  " if candidate["beta_share"] is not None else "") +
            f"burst {candidate['burst']:6.2f}  total {candidate['fitness']:6.2f}  {values}")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("run", nargs="?", default="Network_fit", help="the fit's folder (default: Network_fit)")
    parser.add_argument("--top", type=int, default=10, help="how many of the best r to print (default 10)")
    parser.add_argument("--pick", type=float, metavar="W",
                        help="print only the phenotype file of the best candidate at fc_weight W (no plot)")
    parser.add_argument("--pick-pattern", type=float, metavar="P", default=0.0,
                        help="with --pick: also count the pattern r, at fc_pattern_weight P")
    parser.add_argument("--pick-ssim", type=float, metavar="S", default=0.0,
                        help="with --pick: also count the SSIM, at fc_ssim_weight S")
    args = parser.parse_args()
    args.run = run_folders.run_path(args.run)
    if not os.path.isfile(os.path.join(args.run, "network.toml")):
        sys.exit(f"no network.toml in {args.run}: is it a network fit's folder?")

    fit_settings = run_folders.network_fit_settings(args.run)
    fc_weight = float(fit_settings.get("fc_weight", 0))
    has_mean = fit_settings.get("evaluate_mean", "true") == "true"
    fc_pattern_weight = float(fit_settings.get("fc_pattern_weight", 0))
    fc_ssim_weight = float(fit_settings.get("fc_ssim_weight", 0))
    candidates = read_candidates(args.run, fc_weight, fc_pattern_weight, fc_ssim_weight)
    if not candidates:
        sys.exit(f"no candidate in {args.run} has a correlation with the MEG AEC")
    if args.pick is not None:
        def total(candidate):
            pattern_term = args.pick_pattern * (1 - candidate["pattern"]) if args.pick_pattern > 0 else 0
            ssim_term = args.pick_ssim * (1 - candidate["ssim"]) if args.pick_ssim > 0 else 0
            return candidate["burst"] + args.pick * (1 - candidate["r"]) + pattern_term + ssim_term
        best = min(candidates, key=lambda c: total(c) if np.isfinite(total(c)) else np.inf)
        print(describe(best), file=sys.stderr)
        print(os.path.join(best["folder"], f"phenotype{best['number']}.json"))
        return
    means = sorted((c for c in candidates if has_mean and c["number"] == 1), key=lambda c: c["gen"])

    print(f"{len(candidates)} candidates, fc_weight {fc_weight:g}, fc_pattern_weight {fc_pattern_weight:g}, "
          f"fc_ssim_weight {fc_ssim_weight:g}. Best r with the MEG AEC:")
    for candidate in sorted(candidates, key=lambda c: -c["r"])[:args.top]:
        print(describe(candidate))
    if means:
        print("CMA-ES mean of each generation (Gen1: the starting point):")
        for candidate in means:
            print(describe(candidate))

    panels = [("r", "r of the beta AEC with the MEG's (right is better)")]
    if any(np.isfinite(c["pattern"]) for c in candidates):
        panels.append(("pattern", "pattern r: without the regions' overall strengths"))
    if any(np.isfinite(c["ssim"]) for c in candidates):
        panels.append(("ssim", "SSIM: also counts how strong the FC is"))
    figure, axes = plt.subplots(1, len(panels), figsize=(1.5 + 6 * len(panels), 5.5), sharey=True,
                                layout="constrained", squeeze=False)
    # one distinct colour per generation (viridis without its palest yellow)
    first, last = min(c["gen"] for c in candidates), max(c["gen"] for c in candidates)
    n_generations = last - first + 1
    colours = matplotlib.colors.ListedColormap(matplotlib.colormaps["viridis"](np.linspace(0, 0.95, n_generations)))
    steps = matplotlib.colors.BoundaryNorm(np.arange(first, last + 2) - 0.5, n_generations)
    for ax, (measure, label) in zip(axes[0], panels):
        # the sampled candidates stay faint, so the means stand out (without means, all are drawn solid)
        ax.scatter([c[measure] for c in candidates], [c["burst"] for c in candidates],
                   c=[c["gen"] for c in candidates], cmap=colours, norm=steps,
                   s=34, alpha=0.3 if means else 1, linewidths=0)
        if means:
            ax.scatter([c[measure] for c in means], [c["burst"] for c in means],
                       c=[c["gen"] for c in means], cmap=colours, norm=steps, s=95, edgecolors="black",
                       linewidths=1.6, zorder=3, label="CMA-ES mean of a generation")
            ax.plot(means[0][measure], means[0]["burst"], "*", ms=15, color="#C44E52", zorder=4, label="start (Gen1 mean)")
        ax.set_xlabel(label)
    ax = axes[0, 0]
    if means:
        ax.legend(frameon=False)
    if max(c["burst"] for c in candidates) > 4 * min(c["burst"] for c in candidates):
        ax.set_yscale("log")
        plain = matplotlib.ticker.FuncFormatter(lambda y, _: f"{y:g}")
        ax.yaxis.set_major_formatter(plain)
        ax.yaxis.set_minor_formatter(plain)
    ax.set_ylabel("Burst fitness without the FC terms (lower is better)")
    figure.suptitle(f"{os.path.basename(os.path.normpath(args.run))}: bursts against FC, every candidate")
    tick_step = -(-n_generations // 20)     # every generation, or fewer in a long fit
    bar = figure.colorbar(matplotlib.cm.ScalarMappable(steps, colours), ax=list(axes[0]), label="Generation",
                          ticks=np.arange(first, last + 1, tick_step))
    bar.minorticks_off()
    out = os.path.join(args.run, "fc_tradeoff.png")
    figure.savefig(out, dpi=200)
    print(f"Saved {out}")


if __name__ == "__main__":
    main()
