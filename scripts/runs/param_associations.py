#!/usr/bin/env python3
"""How do the model parameters affect the burst statistics?

Reads every evaluated phenotype in a GA run (GA_data, all generations) or a
parameter sweep (Sweep_data, from sweep.jl), takes each phenotype's mean of
each burst statistic over its trials, and measures the association between
every parameter and every statistic four ways:

  spearman     rank correlation of each parameter with each statistic, one
               pair at a time (monotonic effects; robust to noise and outliers)
  regression   standardised linear regression on all parameters together
               (separates parameters that are correlated with each other);
               the statistic is used as rank-based normal scores so a few
               extreme phenotypes cannot dominate
  forest       random forest, permutation importance on held-out folds
               (non-linear effects and interactions)
  sobol        first-order Sobol index estimated from the sample by binning
               (share of a statistic's variance explained by one parameter)

It also relates the parameters to whether a phenotype produced bursts at all
(valid_frac: fraction of trials with bursts) and whether it blew up
(failed), over all phenotypes.

GA phenotypes are not a uniform sample: selection concentrates them near the
best fit and couples parameters, so GA associations hold near the fit and
the multivariate methods matter more. A sweep (sweep.jl) samples the bounds
with no selection; use it for the raw, global associations.

Usage:
  bfit param_associations Sweep_data
  bfit param_associations GA_data --gens 20-80
  bfit param_associations Sweep_data --out associations/sweep --top 8

Writes to --out (default runs/associations/<data folder name>): data.csv (one row
per phenotype), spearman.csv, regression.csv, forest.csv, sobol.csv,
heatmaps (spearman.png, regression.png, forest.png, sobol.png), one scatter
grid per statistic (scatter_<stat>.png) and summary.txt.

How parameters act together (which pairs matter, and what two of them can reach): param_interactions.py.

Needs numpy, pandas, scipy, matplotlib and scikit-learn.
"""

import argparse
import glob
import json
import os
import re
import sys
import textwrap

import numpy as np
import pandas as pd

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "shared"))
import run_folders

# Same order as GA_PARAM_ORDER in src/types.jl
PARAMS = ["σE", "σI", "τxE", "τxI", "κSEE", "κSIE", "κSEI", "κSII",
          "αEE", "αIE", "αEI", "αII", "κVEE", "κVEI", "κVII",
          "VsynEE", "VsynIE", "VsynEI", "VsynII", "ΔE", "ΔI", "η_0E", "η_0I", "τE", "τI",
          # the third population's (THIRD_POPULATION_PARAMS), left out below for files that lack them
          "σS", "τxS", "κSSE", "κSES", "κSIS", "αSE", "αS", "VsynSE", "ΔS", "η_0S", "τS", "κSSI", "κVSS", "αIS"]

# statistic -> file suffix (BURST_STAT_SUFFIXES in src/bursts/hmm_bursts.jl)
STATS = {"duration": "burst_duration", "power": "burst_power",
         "num_bursts": "num_bursts", "interval": "burst_interval"}
# what a sweep also measures about the rhythm (RHYTHM_MEASURES in src/search/sweep.jl); not in GA runs
RHYTHM = ["peak_frequency", "beta_share", "decay_rate"]
STAT_LABELS = {"peak_frequency": "main frequency (Hz)", "beta_share": "beta share", "decay_rate": "decay rate (/s)",
               "duration": "duration (ms)", "power": "power", "num_bursts": "rate (/s)",
               "interval": "interval (ms)", "valid_frac": "trials with bursts",
               "failed": "failed", "fitness": "fitness"}
PENALTY = 1e9

# Colours: diverging blue <-> gray <-> red for signed effects, one-hue blue
# ramp for magnitudes; text in neutral inks.
DIVERGING = LinearSegmentedColormap.from_list(
    "div", ["#0e3d7e", "#338ced", "#b6d5f8", "#efefef", "#f6c1c1", "#ec4647", "#8e1b1c"])
SEQUENTIAL = LinearSegmentedColormap.from_list(
    "seq", ["#f7f9fc", "#cce3fd", "#84b9f3", "#338ced", "#1b64be", "#0e3d7e"])
INK, MUTED, GRID = "#222222", "#666666", "#e4e4e4"
POINT = "#2370cd"


# --------------------------------------------------------------------------
# Loading
# --------------------------------------------------------------------------

def read_stat(path):
    """Per-trial values of one statistics file (NaN where a trial had no bursts)."""
    if not os.path.isfile(path):
        return None
    with open(path) as f:
        txt = f.read().split()
    return np.array([float(x) for x in txt]) if txt else np.array([])


def load_phenotype(json_path):
    with open(json_path) as f:
        d = json.load(f)
    ph_dir = os.path.dirname(json_path)
    row = {k: float(d["params"].get(k, d["params"].get("αS", 0) if k == "αIS" else 0)) for k in PARAMS}
    m = re.search(r"Gen(\d+)", ph_dir)
    row["generation"] = int(m.group(1)) if m else -1
    row["path"] = ph_dir
    row["key"] = tuple(np.round(d["chromosome"], 12))
    fit = d.get("current_fitness")
    row["fitness"] = np.nan if fit is None or fit >= PENALTY else float(fit)
    for name in RHYTHM:
        row[name] = np.nan if d.get(name) is None else float(d[name])
    vals = {s: read_stat(os.path.join(ph_dir, f"pop_current_{suf}.txt")) for s, suf in STATS.items()}
    dur = vals["duration"]
    status = d.get("status")
    if status is None:   # GA phenotype: infer from what was written
        status = "failed" if dur is None or len(dur) == 0 else (
            "no_bursts" if not np.isfinite(dur).any() else "ok")
    row["status"] = status
    row["failed"] = float(status in ("blew_up", "hmm_failed", "bursts_failed", "error", "failed"))
    row["n_trials"] = 0 if dur is None else len(dur)
    row["valid_frac"] = (np.isfinite(dur).mean() if dur is not None and len(dur) else 0.0)
    for s, v in vals.items():
        fv = v[np.isfinite(v)] if v is not None else np.array([])
        row[s] = fv.mean() if len(fv) else np.nan
        # squared standard error of the trial mean, for the noise ceiling
        row[s + "_sem2"] = fv.var(ddof=1) / len(fv) if len(fv) > 1 else np.nan
    return row


def parse_gens(spec):
    if spec is None:
        return None
    a, _, b = spec.partition("-")
    return int(a), int(b or a)


def load_data(data_dir, gens=None, dedupe=True):
    files = sorted(glob.glob(os.path.join(data_dir, "**", "Phenotype*", "phenotype*.json"),
                             recursive=True))
    if not files:
        sys.exit(f"No Phenotype*/phenotype*.json found under {data_dir}")
    rows = [load_phenotype(f) for f in files]
    df = pd.DataFrame(rows)
    is_ga = (df["generation"] >= 0).any()
    if is_ga and gens is not None:
        df = df[(df["generation"] >= gens[0]) & (df["generation"] <= gens[1])]
    df["n_evals"] = 1
    if is_ga and dedupe:
        # elites are re-evaluated every generation: one row per phenotype,
        # averaging its evaluations (each on different noise)
        num = [c for c in df.columns if c not in ("path", "key", "status", "generation", "n_evals")]
        agg = {c: "mean" for c in num}
        agg.update(status=lambda s: "ok" if (s == "ok").any() else s.iloc[0],
                   generation="min", n_evals="sum", path="first")
        df = df.groupby("key", sort=False).agg(agg).reset_index(drop=True)
    else:
        df = df.drop(columns="key")
    return df.reset_index(drop=True), is_ga


# --------------------------------------------------------------------------
# Association measures
# --------------------------------------------------------------------------

def bh_fdr(p):
    """Benjamini-Hochberg q-values for an array of p-values (NaN kept)."""
    p = np.asarray(p, float)
    q = np.full_like(p, np.nan)
    ok = np.isfinite(p)
    pv = p[ok]
    n = len(pv)
    if n == 0:
        return q
    order = np.argsort(pv)
    ranked = pv[order] * n / np.arange(1, n + 1)
    ranked = np.minimum.accumulate(ranked[::-1])[::-1]
    out = np.empty(n)
    out[order] = np.minimum(ranked, 1)
    q[ok] = out
    return q


def spearman_table(df, params, outcomes, min_n=10):
    from scipy.stats import spearmanr
    rho = pd.DataFrame(np.nan, index=params, columns=outcomes)
    pval = rho.copy()
    nobs = pd.Series(0, index=outcomes)
    for o in outcomes:
        sub = df[np.isfinite(df[o])]
        nobs[o] = len(sub)
        if len(sub) < min_n or sub[o].nunique() < 2:
            continue
        for p in params:
            r, pv = spearmanr(sub[p], sub[o])
            rho.loc[p, o], pval.loc[p, o] = r, pv
    q = pd.DataFrame(bh_fdr(pval.values.ravel()).reshape(pval.shape), index=params, columns=outcomes)
    return rho, pval, q, nobs


def zscore(a):
    a = np.asarray(a, float)
    s = np.atleast_1d(a.std(axis=0))
    s[s == 0] = 1
    s = s if a.ndim > 1 else s[0]
    return (a - a.mean(axis=0)) / s


def normal_scores(y):
    """Rank-based normal scores: the statistic's ranks mapped to a standard
    normal, so a few extreme phenotypes cannot dominate a fit."""
    from scipy.stats import norm, rankdata
    return norm.ppf((rankdata(y) - 0.5) / len(y))


def regression_table(df, params, stats, folds=5, seed=0):
    """Standardised OLS coefficients (all parameters together) and CV R²."""
    from sklearn.linear_model import LinearRegression
    from sklearn.model_selection import cross_val_score, KFold
    coef = pd.DataFrame(np.nan, index=params, columns=stats)
    r2 = pd.Series(np.nan, index=stats)
    for s in stats:
        sub = df[np.isfinite(df[s])]
        if len(sub) < max(3 * len(params), 30):
            continue
        X, y = zscore(sub[params].values), normal_scores(sub[s].values)
        coef[s] = LinearRegression().fit(X, y).coef_
        cv = KFold(folds, shuffle=True, random_state=seed)
        r2[s] = cross_val_score(LinearRegression(), X, y, cv=cv, scoring="r2").mean()
    return coef, r2


def forest_table(df, params, stats, folds=5, n_trees=300, n_repeats=5, seed=0, jobs=-1):
    """Random forest permutation importance (drop in held-out R²) and CV R²."""
    from sklearn.ensemble import RandomForestRegressor
    from sklearn.inspection import permutation_importance
    from sklearn.model_selection import KFold
    from sklearn.metrics import r2_score
    imp = pd.DataFrame(np.nan, index=params, columns=stats)
    r2 = pd.Series(np.nan, index=stats)
    for s in stats:
        sub = df[np.isfinite(df[s])]
        if len(sub) < 30:
            continue
        X, y = sub[params].values, normal_scores(sub[s].values)
        pred = np.empty_like(y)
        acc = np.zeros(len(params))
        for tr, te in KFold(folds, shuffle=True, random_state=seed).split(X):
            rf = RandomForestRegressor(n_estimators=n_trees, min_samples_leaf=3,
                                       max_features=0.33, n_jobs=jobs, random_state=seed)
            rf.fit(X[tr], y[tr])
            pred[te] = rf.predict(X[te])
            pi = permutation_importance(rf, X[te], y[te], scoring="r2", n_repeats=n_repeats,
                                        random_state=seed, n_jobs=jobs)
            acc += pi.importances_mean
        imp[s] = acc / folds
        r2[s] = r2_score(y, pred)
    return imp, r2


def sobol_first_order(x, y, n_bins=None):
    """First-order Sobol index Var(E[y|x]) / Var(y), estimated from a sample
    by binning x into equal-count bins, minus the value expected by chance
    (so an irrelevant parameter gives about 0)."""
    n = len(y)
    if n < 20:
        return np.nan
    k = n_bins or int(np.clip(np.sqrt(n) / 2, 4, 30))
    ranks = np.argsort(np.argsort(x))
    b = (ranks * k) // n
    vy = y.var()
    if vy == 0:
        return np.nan
    means = np.array([y[b == i].mean() for i in range(k)])
    counts = np.array([(b == i).sum() for i in range(k)])
    s = np.sum(counts * (means - y.mean()) ** 2) / n / vy
    return s - (k - 1) / (n - 1)   # bias of the binned estimator with no effect


def sobol_table(df, params, outcomes):
    out = pd.DataFrame(np.nan, index=params, columns=outcomes)
    for o in outcomes:
        sub = df[np.isfinite(df[o])]
        for p in params:
            out.loc[p, o] = sobol_first_order(sub[p].values, sub[o].values)
    return out


def noise_ceiling(df, stats):
    """Share of the between-phenotype variance of each statistic that is not
    trial noise: the best R² any model of the parameters could reach."""
    out = {}
    for s in stats:
        sub = df[np.isfinite(df[s]) & np.isfinite(df[s + "_sem2"])]
        if len(sub) < 5 or sub[s].var() == 0:
            out[s] = np.nan
            continue
        out[s] = 1 - (sub[s + "_sem2"] / sub["n_evals"]).mean() / sub[s].var()
    return pd.Series(out)


# --------------------------------------------------------------------------
# Plots
# --------------------------------------------------------------------------

def style_axes(ax):
    for sp in ax.spines.values():
        sp.set_visible(False)
    ax.tick_params(colors=INK, labelsize=9, length=0)


def heatmap(path, table, title, subtitle, cmap, vmin, vmax, annot=None, cbar_label="",
            col_notes=None):
    params, cols = list(table.index), list(table.columns)
    fig_w = max(7.0, 2.6 + 1.25 * len(cols))
    fig_h = 2.2 + 0.3 * len(params)
    fig, ax = plt.subplots(figsize=(fig_w, fig_h), dpi=150, layout="constrained")
    im = ax.imshow(table.values.astype(float), cmap=cmap, vmin=vmin, vmax=vmax, aspect="auto")
    # 2px surface gaps between cells
    ax.set_xticks(np.arange(len(cols) + 1) - 0.5, minor=True)
    ax.set_yticks(np.arange(len(params) + 1) - 0.5, minor=True)
    ax.grid(which="minor", color="white", linewidth=2)
    ax.tick_params(which="minor", length=0)
    labels = [STAT_LABELS.get(c, c) + ("" if col_notes is None else f"\n{col_notes[c]}") for c in cols]
    ax.set_xticks(range(len(cols)), labels)
    ax.xaxis.tick_top()
    ax.set_yticks(range(len(params)), params)
    style_axes(ax)
    if annot is not None:
        for i in range(len(params)):
            for j in range(len(cols)):
                t = annot.iloc[i, j]
                if t:
                    v = table.iloc[i, j]
                    dark = abs(v - (vmin + vmax) / 2) > 0.55 * (vmax - vmin) / 2 if vmin < 0 else v > 0.6 * vmax
                    ax.text(j, i, t, ha="center", va="center", fontsize=7.5,
                            color="white" if dark else INK)
    cb = fig.colorbar(im, ax=ax, fraction=0.04, pad=0.02, shrink=0.6)
    cb.outline.set_visible(False)
    cb.ax.tick_params(labelsize=8, colors=MUTED, length=0)
    cb.set_label(cbar_label, color=MUTED, fontsize=9)
    fig.suptitle(title, x=0.02, ha="left", color=INK, fontsize=12, fontweight="bold")
    ax.set_title(textwrap.fill(subtitle, int(fig_w * 11)), loc="left", color=MUTED,
                 fontsize=8.5, pad=10)
    fig.savefig(path)
    plt.close(fig)


def scatter_grid(path, df, stat, params, rho, title_note):
    sub = df[np.isfinite(df[stat])]
    n = len(params)
    ncol = min(4, n)
    nrow = int(np.ceil(n / ncol))
    fig, axes = plt.subplots(nrow, ncol, figsize=(3.0 * ncol, 2.5 * nrow + 0.6), dpi=150,
                             squeeze=False, sharey=True, layout="constrained")
    y = sub[stat].values
    alpha = float(np.clip(30 / np.sqrt(max(len(sub), 1)), 0.08, 0.6))
    for ax, p in zip(axes.ravel(), params):
        x = sub[p].values
        ax.scatter(x, y, s=8, color=POINT, alpha=alpha, linewidths=0)
        # binned median trend
        k = int(np.clip(np.sqrt(len(x)) / 2, 4, 20))
        edges = np.unique(np.quantile(x, np.linspace(0, 1, k + 1)))
        if len(edges) > 2:
            idx = np.clip(np.searchsorted(edges, x, side="right") - 1, 0, len(edges) - 2)
            cx = [np.median(x[idx == i]) for i in range(len(edges) - 1) if (idx == i).any()]
            cy = [np.median(y[idx == i]) for i in range(len(edges) - 1) if (idx == i).any()]
            ax.plot(cx, cy, color=INK, linewidth=2)
        ax.set_title(f"{p}   ρ = {rho.loc[p, stat]:+.2f}", fontsize=9.5, color=INK, loc="left")
        style_axes(ax)
        ax.grid(color=GRID, linewidth=0.8)
        ax.set_axisbelow(True)
    for ax in axes.ravel()[n:]:
        ax.set_visible(False)
    for ax in axes[:, 0]:
        ax.set_ylabel(STAT_LABELS.get(stat, stat), color=MUTED, fontsize=9)
    fig.suptitle(f"{STAT_LABELS.get(stat, stat)} against its most influential parameters\n"
                 f"Dots: phenotypes (mean over trials). Line: binned median. {title_note}",
                 x=0.02, ha="left", color=INK, fontsize=10.5)
    fig.savefig(path)
    plt.close(fig)


# --------------------------------------------------------------------------

def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0],
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("data_dir", help="GA_data or a sweep folder (Sweep_data)")
    ap.add_argument("--out", help="output folder (default runs/associations/<data folder name>)")
    ap.add_argument("--stats", nargs="+", default=list(STATS), choices=list(STATS),
                    help="burst statistics to analyse (default all)")
    ap.add_argument("--gens", help="GA only: generations to use, e.g. 10-80 (default all)")
    ap.add_argument("--no-dedupe", action="store_true",
                    help="GA only: keep every evaluation of re-evaluated elites as its own row")
    ap.add_argument("--min-valid", type=float, default=0.5,
                    help="use a phenotype's statistics only if at least this fraction of its "
                         "trials had bursts (default 0.5)")
    ap.add_argument("--top", type=int, default=8, help="parameters per scatter grid (default 8)")
    ap.add_argument("--trees", type=int, default=300, help="trees per random forest (default 300)")
    ap.add_argument("--no-forest", action="store_true", help="skip the random forest (faster)")
    ap.add_argument("--alpha", type=float, default=0.05, help="FDR level for marking correlations")
    args = ap.parse_args()

    data_dir = run_folders.run_path(os.path.normpath(args.data_dir))
    out = args.out or os.path.join(run_folders.RUNS_FOLDER, "associations", os.path.basename(data_dir))
    os.makedirs(out, exist_ok=True)

    df, is_ga = load_data(data_dir, parse_gens(args.gens), dedupe=not args.no_dedupe)
    stats = args.stats
    n_all = len(df)
    # statistics only where enough trials had bursts
    usable = (df["status"] == "ok") & (df["valid_frac"] >= args.min_valid)
    for s in stats:
        df.loc[~usable, s] = np.nan
    df.drop(columns=[c for c in df.columns if c == "key"], errors="ignore").to_csv(
        os.path.join(out, "data.csv"), index=False)

    n_ok = int(usable.sum())
    src = "GA run (selection-biased sample)" if is_ga else "parameter sweep"
    print(f"{src}: {n_all} phenotypes, {n_ok} with statistics "
          f"(≥{args.min_valid:.0%} of trials with bursts), {int(df['failed'].sum())} failed")

    params = [p for p in PARAMS if df[p].nunique() > 1]
    if n_ok < 20 * len(params):
        print(f"Warning: {n_ok} usable phenotypes for {len(params)} parameters. The regression and "
              f"forest need roughly {20 * len(params)}+ to be reliable; Spearman is fine with fewer.")
    fixed = [p for p in PARAMS if p not in params]
    outcomes = stats + RHYTHM + ["valid_frac", "failed"] + (["fitness"] if df["fitness"].notna().sum() > 30 else [])
    outcomes = [o for o in outcomes if df[o].notna().sum() > 0 and df[o].nunique() > 1]
    note = ("GA sample: biased toward good fits; parameters coupled by selection."
            if is_ga else "Sweep: parameters sampled independently across their ranges.")
    ns = {o: f"n={int(df[o].notna().sum())}" for o in outcomes}

    # 1. Spearman
    rho, pval, q, _ = spearman_table(df, params, outcomes)
    rho.to_csv(os.path.join(out, "spearman.csv"))
    q.to_csv(os.path.join(out, "spearman_q.csv"))
    annot = rho.copy().astype(object)
    for i in range(rho.shape[0]):
        for j in range(rho.shape[1]):
            r, qq = rho.iloc[i, j], q.iloc[i, j]
            annot.iloc[i, j] = f"{r:+.2f}" if np.isfinite(qq) and qq < args.alpha else ""
    heatmap(os.path.join(out, "spearman.png"), rho, "Spearman rank correlation, parameter × statistic",
            f"{note} Values shown where FDR q < {args.alpha}.", DIVERGING, -1, 1, annot,
            "ρ", col_notes=ns)

    mstats = [s for s in stats if df[s].notna().sum() > 0]

    # 2. Standardised regression
    coef, r2_lin = regression_table(df, params, mstats)
    coef.to_csv(os.path.join(out, "regression.csv"))
    lim = float(np.nanmax(np.abs(coef.values))) if np.isfinite(coef.values).any() else 1
    ann = coef.map(lambda v: f"{v:+.2f}" if np.isfinite(v) and abs(v) >= 0.1 else "")
    heatmap(os.path.join(out, "regression.png"), coef,
            "Standardised regression coefficients (all parameters together)",
            f"{note} Statistic as rank-based normal scores; SD change per SD of the parameter; |β| ≥ 0.1 shown.",
            DIVERGING, -lim, lim, ann, "β",
            col_notes={s: f"CV R²={r2_lin[s]:.2f}" for s in coef.columns})

    # 3. Random forest
    r2_rf = pd.Series(np.nan, index=list(coef.columns))
    imp = None
    if not args.no_forest:
        imp, r2_rf = forest_table(df, params, mstats, n_trees=args.trees)
        imp.to_csv(os.path.join(out, "forest.csv"))
        top = float(np.nanmax(imp.values)) if np.isfinite(imp.values).any() else 1
        ann = imp.map(lambda v: f"{v:.2f}" if np.isfinite(v) and v >= 0.02 else "")
        heatmap(os.path.join(out, "forest.png"), imp.clip(lower=0),
                "Random forest permutation importance",
                f"{note} Statistic as rank-based normal scores; drop in held-out R² when a parameter is shuffled; ≥ 0.02 shown.",
                SEQUENTIAL, 0, max(top, 1e-6), ann, "ΔR²",
                col_notes={s: f"CV R²={r2_rf[s]:.2f}" for s in imp.columns})

    # 4. First-order Sobol indices from the sample
    sob = sobol_table(df, params, outcomes)
    sob.to_csv(os.path.join(out, "sobol.csv"))
    top = float(np.nanmax(sob.values)) if np.isfinite(sob.values).any() else 1
    ann = sob.map(lambda v: f"{v:.2f}" if np.isfinite(v) and v >= 0.02 else "")
    heatmap(os.path.join(out, "sobol.png"), sob.clip(lower=0),
            "First-order Sobol index (variance explained by each parameter alone)",
            f"{note} Estimated by binning; ≥ 0.02 shown." +
            ("" if not is_ga else " Not a valid Sobol index on GA data (parameters are not independent)."),
            SEQUENTIAL, 0, max(top, 1e-6), ann, "S₁", col_notes=ns)

    # 5. Scatter grids of the most influential parameters
    ceiling = noise_ceiling(df, stats)
    rank_src = imp if imp is not None else rho.abs()
    for s in stats:
        if s not in rank_src.columns or not rank_src[s].notna().any():
            continue
        order = rank_src[s].sort_values(ascending=False).index[: args.top]
        scatter_grid(os.path.join(out, f"scatter_{s}.png"), df, s, list(order), rho, note)

    # 6. Summary
    lines = [f"Parameter associations: {data_dir}", f"Source: {src}. {note}",
             f"{n_all} phenotypes; {n_ok} with statistics (status ok and ≥{args.min_valid:.0%} "
             f"of trials with bursts); {int(df['failed'].sum())} failed (blew up or HMM failed).",
             f"Fixed parameters (not analysed): {', '.join(fixed) or 'none'}", ""]
    if is_ga:
        lines += ["Note: GA phenotypes cluster where the fitness is low, and selection makes",
                  "parameters move together. Associations describe the region the GA explored;",
                  "use sweep.jl for associations across the whole parameter space.", ""]
    lines.append("How well the parameters predict each statistic (R², out of sample, on rank-based")
    lines.append("normal scores of the statistic):")
    lines.append(f"{'statistic':<14}{'n':>6}{'linear':>9}{'forest':>9}{'noise ceiling':>16}")
    for s in stats:
        lines.append(f"{s:<14}{int(df[s].notna().sum()):>6}{r2_lin.get(s, np.nan):>9.2f}"
                     f"{r2_rf.get(s, np.nan):>9.2f}{ceiling.get(s, np.nan):>16.2f}")
    lines += ["(noise ceiling: share of the spread between phenotypes that is not trial-to-trial",
              " noise, i.e. the best R² possible with this many trials per phenotype)", ""]
    for o in outcomes:
        lines.append(f"{STAT_LABELS.get(o, o)}: strongest associations")
        r = rho[o].dropna()
        for p in r.abs().sort_values(ascending=False).index[:6]:
            parts = [f"ρ {rho.loc[p, o]:+.2f} (q {q.loc[p, o]:.1g})"]
            if o in coef.columns:
                parts.append(f"β {coef.loc[p, o]:+.2f}")
            if imp is not None and o in imp.columns:
                parts.append(f"RF {imp.loc[p, o]:.3f}")
            parts.append(f"S1 {sob.loc[p, o]:.2f}")
            lines.append(f"  {p:<8}" + "   ".join(parts))
        lines.append("")
    txt = "\n".join(lines)
    with open(os.path.join(out, "summary.txt"), "w") as f:
        f.write(txt + "\n")
    print(txt)
    print(f"Saved to {out}/")


if __name__ == "__main__":
    main()
