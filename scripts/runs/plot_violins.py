#!/usr/bin/env python3
"""Violin plots of burst statistics: top GA phenotypes vs the MEG reference.

Run by hand on the output of a GA run (it is not part of the run itself).
Needs numpy and matplotlib.

Examples (from the repository root):

    # top 5 phenotypes of generation 12, ranked by this generation's fitness
    bfit plot_violins 12

    # top 8, ranked by mean fitness over each phenotype's life, saved as PDF
    bfit plot_violins 12 --top 8 --rank mean --out gen12.pdf

    # only the MEG data, all regions together or split by recording
    bfit plot_violins --meg-only
    bfit plot_violins --meg-only --by-recording

    # a run fitted to one recording ([fitness] recording) is compared with that
    # recording only, read from the run's config_latest.toml (or set --recording)
    bfit plot_violins 40 --ga-data GA_data_rec1

    # chosen phenotypes only
    bfit plot_violins 12 --phenotypes 3 17 41

    # the best phenotype of several generations, to see the GA converge
    bfit plot_violins --gens 1 5 10 20

    # the top 5 of each of these generations
    bfit plot_violins --gens 10 20 --top 5

Violins are Gaussian KDEs extended 2 bandwidths past the data, like seaborn
(--no-tails clips them at the data range). By default the plots use the seaborn look of the older GA-BetaBursts plots;
--style new gives light violins with points, where each panel shows the MEG regions (grey, with the MEG interquartile range shaded
across the panel) next to each phenotype's simulated trials. Phenotype labels
give the fitness used for ranking.
"""

import argparse
import json
import math
import os
import sys

import numpy as np
import matplotlib.pyplot as plt

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "shared"))
import run_folders

PENALTY = 1e8  # GA penalty fitness is 1e9; anything above this counts as failed

# (file suffix, panel title)
STATS = {
    "duration": ("burst_duration", "Burst duration (ms)"),
    "power": ("burst_power", "Burst amplitude"),
    "rate": ("num_bursts", "Burst rate (per s)"),
    "interval": ("burst_interval", "Time between bursts (ms)"),
}
RAW_STATS = list(STATS)
# the same as an excess over noise with the same spectrum
STATS.update({f"{stat}_excess": (f"{suffix}_excess", f"{title}, above noise")
              for stat, (suffix, title) in STATS.items()})

MEG_COLOR = "#8c8c8c"
PALETTE = ["#0072B2", "#E69F00", "#009E73", "#CC79A7", "#56B4E9",
           "#D55E00", "#F0E442", "#000000", "#999999", "#882255"]


def read_stat(path):
    """Finite values in a whitespace-separated stat file; empty if missing."""
    if not os.path.isfile(path):
        return np.array([])
    try:
        x = np.loadtxt(path, ndmin=1).ravel()
    except ValueError:
        return np.array([])
    return x[np.isfinite(x)]


def read_stat_rows(path):
    """Each row of a stat file (one MEG recording per row) as finite values; [] if missing."""
    if not os.path.isfile(path):
        return []
    try:
        rows = np.loadtxt(path, ndmin=2)
    except ValueError:
        return []
    return [row[np.isfinite(row)] for row in rows]


def meg_recording(meg_dir, suffix, k):
    """Values of one statistic for MEG recording k (row k of real_data_<suffix>.txt)."""
    rows = read_stat_rows(os.path.join(meg_dir, f"real_data_{suffix}.txt"))
    return rows[k] if k < len(rows) else np.array([])


def recording_names(meg_dir):
    """Labels for the MEG recordings: names from real_data_files.txt if present,
    otherwise "Recording 1", "Recording 2", ... (one per row of the stat files)."""
    n = max(len(read_stat_rows(os.path.join(meg_dir, f"real_data_{suffix}.txt"))) for suffix, _ in STATS.values())
    names_file = os.path.join(meg_dir, "real_data_files.txt")
    if os.path.isfile(names_file):
        with open(names_file) as f:
            names = [os.path.splitext(line.strip())[0] for line in f if line.strip()]
        if len(names) == n:
            return names
    return [f"Recording {k + 1}" for k in range(n)]


def phenotype_dirs(gen_dir):
    """{index: path} for every Phenotype<i> folder in a generation."""
    out = {}
    for name in os.listdir(gen_dir):
        if name.startswith("Phenotype") and name[9:].isdigit():
            out[int(name[9:])] = os.path.join(gen_dir, name)
    return out


def phenotype_fitness(ph_dir, i, rank):
    """Fitness of one phenotype from its phenotype<i>.json (inf if absent/failed)."""
    path = os.path.join(ph_dir, f"phenotype{i}.json")
    if not os.path.isfile(path):
        return math.inf
    with open(path) as f:
        data = json.load(f)
    hist = [h for h in (data.get("fitness_history") or []) if h is not None]
    if rank == "mean" and hist:
        ok = [h for h in hist if h < PENALTY]
        f = float(np.mean(ok)) if ok else math.inf
    else:
        f = data.get("current_fitness")
        f = math.inf if f is None else float(f)
    return f if f < PENALTY else math.inf


def ranked_phenotypes(gen_dir, rank):
    """[(index, fitness, dir)] sorted best first."""
    rows = [(i, phenotype_fitness(d, i, rank), d) for i, d in phenotype_dirs(gen_dir).items()]
    rows.sort(key=lambda r: (r[1], r[0]))
    return rows


def fmt(f):
    if not math.isfinite(f):
        return "failed"
    return f"{f:.3g}"


def kde(v, cut, n=256):
    """Gaussian KDE with Scott's bandwidth (as seaborn/scipy), evaluated from
    min - cut*bw to max + cut*bw. cut = 2 gives seaborn's tails; 0 clips at the data."""
    v = np.asarray(v, float)
    bw = np.std(v, ddof=1) * v.size ** (-1 / 5)
    y = np.linspace(v.min() - cut * bw, v.max() + cut * bw, n)
    d = np.exp(-0.5 * ((y[:, None] - v[None, :]) / bw) ** 2).sum(axis=1)
    return y, d


def draw_panel(ax, groups, labels, colors, title, show_points, cut=2.0, n_meg=1):
    ax.set_title(title, fontsize=12, fontweight="bold", loc="left")
    meg = np.concatenate(groups[:n_meg])  # the MEG band uses every MEG group
    if meg.size:
        q1, med, q3 = np.percentile(meg, [25, 50, 75])
        ax.axhspan(q1, q3, color=MEG_COLOR, alpha=0.12, lw=0, zorder=0)
        ax.axhline(med, color=MEG_COLOR, ls="--", lw=1, zorder=0)
    rng = np.random.default_rng(0)
    for k, (v, c) in enumerate(zip(groups, colors), start=1):
        if v.size == 0:
            ax.text(k, 0.5, "no data", transform=ax.get_xaxis_transform(),
                    ha="center", va="center", fontsize=9, color="0.5")
            continue
        if v.size >= 3 and np.std(v) > 0:
            y, d = kde(v, cut)
            half = 0.4 * d / d.max()
            ax.fill_betweenx(y, k - half, k + half, facecolor=c, alpha=0.35, lw=0, zorder=1)
            ax.plot(np.r_[k - half, (k + half)[::-1], k - half[0]], np.r_[y, y[::-1], y[0]],
                    color=c, lw=1.2, zorder=1)
        q1, med, q3 = np.percentile(v, [25, 50, 75])
        ax.vlines(k, q1, q3, color=c, lw=5, zorder=3)
        ax.scatter([k], [med], color="white", edgecolor=c, s=28, zorder=4, lw=1.5)
        if show_points:
            jitter = rng.uniform(-0.12, 0.12, v.size)
            ax.scatter(k + jitter, v, s=6, color=c, alpha=0.45, lw=0, zorder=2)
    ax.set_xticks(range(1, len(labels) + 1))
    ax.set_xticklabels(labels, fontsize=9)
    ax.set_xlim(0.4, len(labels) + 0.6)
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(axis="y", color="0.92", lw=0.8)
    ax.set_axisbelow(True)


OLD_PALETTE = ["#4C72B0", "#55A868", "#C44E52", "#8172B3", "#CCB974", "#64B5CD",
               "#DD8452", "#937860", "#DA8BC3", "#8C8C8C"]


def draw_panel_old(ax, groups, labels, colors, title, show_points, cut=2.0):
    """Seaborn-style look of the older GA-BetaBursts plots: solid violins with a
    grey outline, a box (IQR) with whiskers and a white median inside, no extras."""
    ax.set_ylabel(title, fontsize=15)
    rng = np.random.default_rng(0)
    for k, (v, c) in enumerate(zip(groups, colors), start=1):
        if v.size == 0:
            ax.text(k, 0.5, "no data", transform=ax.get_xaxis_transform(),
                    ha="center", va="center", fontsize=10, color="0.5")
            continue
        if v.size >= 3 and np.std(v) > 0:
            y, d = kde(v, cut)
            half = 0.4 * d / d.max()
            ax.fill_betweenx(y, k - half, k + half, facecolor=c, edgecolor="#444444",
                             lw=1.0, zorder=1)
        q1, med, q3 = np.percentile(v, [25, 50, 75])
        iqr = q3 - q1
        lo = v[v >= q1 - 1.5 * iqr].min()
        hi = v[v <= q3 + 1.5 * iqr].max()
        ax.vlines(k, lo, hi, color="#444444", lw=1.5, zorder=2)
        ax.vlines(k, q1, q3, color="#444444", lw=6, zorder=3)
        ax.hlines(med, k - 0.02, k + 0.02, color="white", lw=1.5, zorder=4)
        if show_points:
            ax.scatter(k + rng.uniform(-0.1, 0.1, v.size), v, s=5, color="k", alpha=0.3, lw=0, zorder=2)
    ax.set_xticks(range(1, len(labels) + 1))
    ax.set_xticklabels(labels, fontsize=11)
    ax.set_xlim(0.4, len(labels) + 0.6)
    ax.tick_params(labelsize=11)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("gen", nargs="?", type=int, help="generation number (folder GA_data/generations/Gen<gen>)")
    p.add_argument("--meg-only", action="store_true", help="plot only the MEG data (no generation needed)")
    p.add_argument("--by-recording", action="store_true",
                   help="split the MEG violins by recording (one row of real_data_*.txt per MEG file)")
    p.add_argument("--gens", type=int, nargs="+", help="plot the best phenotype (or the --top best) of each of these generations")
    p.add_argument("--top", type=int,
                   help="number of phenotypes to show (default 5; with --gens, 1 per generation)")
    p.add_argument("--rank", choices=["current", "mean"], default="current",
                   help="rank by this generation's fitness (current) or mean over its life (mean)")
    p.add_argument("--phenotypes", type=int, nargs="+", help="plot these phenotype indices instead of the top ones")
    p.add_argument("--stats", nargs="+", choices=list(STATS),
                   help="panels to draw (default: the raw statistics, and the _excess ones the run's fitness uses)")
    p.add_argument("--ga-data", default="GA_data", help="GA output folder (default GA_data)")
    p.add_argument("--meg", help="folder with real_data_*.txt (default: meg_data/threshold, or meg_data for a run "
                        "with the HMM burst method)")
    p.add_argument("--recording", type=int,
                   help="compare with MEG recording k only (row k of real_data_*.txt; 0: all). "
                        "Default: the run's [fitness] recording from <ga-data>/config_latest.toml")
    p.add_argument("--out", help="output file (.png, .pdf, .svg); default GA_data/generations/Gen<g>/violins_py.png")
    p.add_argument("--style", choices=["old", "new"], default="old",
                   help="old (default): the seaborn look of the older GA-BetaBursts plots; "
                        "new: light violins with points and the MEG IQR band")
    p.add_argument("--points", action="store_true", help="old style: also draw the individual points")
    p.add_argument("--no-points", action="store_true", help="new style: hide the individual points")
    p.add_argument("--cut", type=float, default=2.0,
                   help="extend each violin this many KDE bandwidths past the data (default 2, like seaborn)")
    p.add_argument("--no-tails", action="store_true", help="clip violins at the data min/max (same as --cut 0)")
    p.add_argument("--dpi", type=int, default=200)
    p.add_argument("--show", action="store_true", help="also open an interactive window")
    a = p.parse_args()

    if a.meg_only and (a.gen is not None or a.gens):
        p.error("--meg-only takes no generation")
    if not a.meg_only and (a.gen is None) == (a.gens is None):
        p.error("give a generation number, --gens or --meg-only")

    if a.top is None:
        a.top = 1 if a.gens else 5
    if a.top < 1:
        p.error("--top must be at least 1")

    if a.meg is None:
        a.meg = os.path.join("meg_data", "threshold") if a.meg_only else run_folders.meg_reference_dir(a.ga_data)

    if a.stats is None:
        in_fitness = "" if a.meg_only else run_folders.run_setting(a.ga_data, "fitness", "stats", "")
        # a file suffix is the statistic's name in [fitness] stats, with "burst_" in front of most
        a.stats = RAW_STATS + [key for key, (suffix, _) in STATS.items()
                               if key not in RAW_STATS and f'"{suffix.removeprefix("burst_")}"' in in_fitness]

    # MEG groups: all regions together, the recording the run was fitted to, or one group per recording
    recording = a.recording if a.recording is not None else (0 if a.meg_only else run_folders.run_recording(a.ga_data))
    if a.by_recording:
        meg_groups = [(name, lambda suffix, k=k: meg_recording(a.meg, suffix, k))
                      for k, name in enumerate(recording_names(a.meg))]
    elif recording > 0:
        meg_groups = [(f"MEG rec {recording}", lambda suffix: meg_recording(a.meg, suffix, recording - 1))]
    else:
        meg_groups = [("MEG", lambda suffix: read_stat(os.path.join(a.meg, f"real_data_{suffix}.txt")))]

    missing_meg = [f"real_data_{STATS[key][0]}.txt" for key in a.stats
                   if not any(values(STATS[key][0]).size for _, values in meg_groups)]
    if missing_meg:
        run_folders.warn_missing_meg(a.meg, missing_meg)

    # model groups: list of (label, dir) to compare against MEG
    entries = []
    if a.meg_only:
        n_rec = len(meg_groups) if a.by_recording else None
        title = (f"MEG burst statistics by recording ({n_rec} recordings)" if a.by_recording
                 else "MEG burst statistics (all regions of all recordings)")
        default_out = os.path.join(a.meg, "violins_meg_by_recording.png" if a.by_recording else "violins_meg.png")
    elif a.gens:
        for g in a.gens:
            gen_dir = run_folders.generation_dir(a.ga_data, g)
            if not os.path.isdir(gen_dir):
                sys.exit(f"missing {gen_dir}")
            ranked = ranked_phenotypes(gen_dir, a.rank)
            if not ranked or not math.isfinite(ranked[0][1]):
                print(f"Gen{g}: no scored phenotypes, skipped", file=sys.stderr)
                continue
            best = [r for r in ranked if math.isfinite(r[1])][: a.top]
            entries += [(f"Gen {g}\n#{i}  {fmt(f)}", d) for i, f, d in best]
        shown = "Best phenotype" if a.top == 1 else f"Top {a.top} phenotypes"
        title = f"{shown} per generation vs MEG (ranked by {a.rank} fitness)"
        top_suffix = "" if a.top == 1 else f"_top{a.top}"
        default_out = os.path.join(a.ga_data, f"violins_gens_{'-'.join(map(str, a.gens))}{top_suffix}.png")
    else:
        gen_dir = run_folders.generation_dir(a.ga_data, a.gen)
        if not os.path.isdir(gen_dir):
            sys.exit(f"missing {gen_dir}")
        ranked = ranked_phenotypes(gen_dir, a.rank)
        if a.phenotypes:
            by_index = {r[0]: r for r in ranked}
            missing = [i for i in a.phenotypes if i not in by_index]
            if missing:
                sys.exit(f"no Phenotype folder for {missing} in {gen_dir}")
            chosen = [by_index[i] for i in a.phenotypes]
        else:
            chosen = [r for r in ranked if math.isfinite(r[1])][: a.top]
        entries = [(f"#{i}\n{fmt(f)}", d) for i, f, d in chosen]
        title = f"Generation {a.gen}: phenotypes (simulated trials) vs MEG (regions)"
        default_out = os.path.join(gen_dir, "violins_py.png")
    if not entries and not a.meg_only:
        sys.exit("nothing to plot: no scored phenotypes found")

    if a.meg_only:  # leave out statistics with no MEG data (e.g. interval before the reference is rerun)
        a.stats = [k for k in a.stats if any(values(STATS[k][0]).size for _, values in meg_groups)]
    n_meg = len(meg_groups)
    labels = [name for name, _ in meg_groups] + [e[0] for e in entries]
    old = a.style == "old"
    if old:
        colors = [OLD_PALETTE[k % len(OLD_PALETTE)] for k in range(len(labels))]
    else:
        colors = [MEG_COLOR] * n_meg + [PALETTE[k % len(PALETTE)] for k in range(len(entries))]
    n = len(a.stats)
    ncol = 2 if n > 1 else 1
    nrow = math.ceil(n / ncol)
    width = max(7, 2.0 + 1.0 * len(labels)) * ncol
    fig, axes = plt.subplots(nrow, ncol, figsize=(width, 3.8 * nrow), squeeze=False)
    for ax, key in zip(axes.flat, a.stats):
        suffix, panel_title = STATS[key]
        groups = [values(suffix) for _, values in meg_groups]
        groups += [read_stat(os.path.join(d, f"pop_current_{suffix}.txt")) for _, d in entries]
        cut = 0.0 if a.no_tails else a.cut
        if old:
            draw_panel_old(ax, groups, labels, colors, panel_title, a.points, cut)
        else:
            draw_panel(ax, groups, labels, colors, panel_title, not a.no_points, cut, n_meg)
    for ax in list(axes.flat)[n:]:
        ax.set_visible(False)
    fig.suptitle(title, fontsize=14, fontweight="bold")
    if not old:
        fig.text(0.99, 0.005, "shaded band: MEG interquartile range; dashed: MEG median; bar: IQR; dot: median",
                 ha="right", va="bottom", fontsize=8, color="0.4")
    fig.tight_layout(rect=(0, 0.02, 1, 0.97))

    out = a.out or default_out
    os.makedirs(os.path.dirname(os.path.abspath(out)), exist_ok=True)
    fig.savefig(out, dpi=a.dpi)
    print(f"saved {out}")
    if a.show:
        plt.show()


if __name__ == "__main__":
    main()
