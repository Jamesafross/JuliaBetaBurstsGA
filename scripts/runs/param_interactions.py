#!/usr/bin/env python3
"""Which model parameters matter for the bursts, alone and in combination?

Reads a parameter sweep (programs/sweep.jl), best one in a box around a good
node (--sweep.center, --sweep.width), where all parameters were changed at
once. For each burst statistic and rhythm measure it fits a formula to the
sweep's nodes, made of

  - a straight line and a curve for every parameter, and
  - a product for every pair of parameters (one changes what the other does),

keeping only the terms that help to predict nodes left out of the fit (lasso).
The terms are independent of each other over the box, so each one's squared
coefficient is its share of the statistic's variance (a polynomial chaos
expansion; Sudret 2008, doi:10.1016/j.ress.2007.04.002). From them:

  alone   share of the variance a parameter explains by itself (first-order Sobol index)
  total   that plus every pair it is in (total-order Sobol index, up to pairs)

Shares are scaled to add up to R², how well the formula predicts nodes it has
not seen. What is missing from 1 is noise, or effects of three or more
parameters. If R² is low, use more nodes or a narrower box.

It then asks the formulas what two parameters can do if only they change and
the rest stay in the middle of the box: how far duration and amplitude move,
how independently, and in how much of the box the rhythm stays beta. These are
predictions: check the pair you choose with a sweep of those two alone
(--sweep.vary).

Rate is not a third thing to move. With the threshold method a burst is the
envelope above its own 75th percentile, so bursts always take up about the same
share of the time, and duration × rate is nearly constant. The first lines
printed say how nearly.

Usage:
  bfit param_interactions Sweep_local
  bfit param_interactions Sweep_local --min-beta 0.6 --top 15

Writes to --out (default runs/associations/<sweep folder name>):
  interactions.png   parameter × parameter shares (diagonal: alone), for duration, rate, amplitude and beta share
  shares.csv         alone and total share of each parameter for each statistic
  pairs.csv          share of each pair for each statistic
  reach.csv          what each pair of parameters can reach

Needs numpy, pandas, matplotlib and scikit-learn.
"""

import argparse
import os
import sys
import warnings
from itertools import combinations

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import Lasso, LassoCV, LinearRegression
from sklearn.model_selection import KFold, cross_val_predict
from sklearn.pipeline import make_pipeline
from sklearn.feature_selection import SelectFromModel

from param_associations import PARAMS, load_data, run_folders

STATS = ["duration", "num_bursts", "power", "peak_frequency", "beta_share", "decay_rate"]
SHORT = {"duration": "duration", "num_bursts": "rate", "power": "amplitude", "peak_frequency": "main Hz",
         "beta_share": "beta share", "decay_rate": "decay rate"}
DRAWN = ["duration", "num_bursts", "power", "beta_share"]


def box_positions(df, params):
    """Each parameter's place in the box, from -1 to 1: its rank, as a sweep spreads the nodes evenly."""
    return (df[params].rank().values - 0.5) / len(df) * 2 - 1


def make_terms(z):
    """The formula's terms at positions `z` (nodes × parameters): lines, curves, then products of pairs."""
    line = np.sqrt(3) * z
    curve = np.sqrt(5) / 2 * (3 * z**2 - 1)
    pairs = list(combinations(range(z.shape[1]), 2))
    first, second = [i for i, _ in pairs], [j for _, j in pairs]
    return np.hstack([line, curve, line[:, first] * line[:, second]])


def fit_formula(terms, values):
    """Fit one statistic. Returns (constant, coefficients, R² on left-out nodes)."""
    # a few extreme nodes should not decide the formula
    values = np.clip(values, *np.quantile(values, [0.01, 0.99]))
    if values.std() < 1e-9:
        return values.mean(), np.zeros(terms.shape[1]), 0.0
    scale = values.std()
    target = (values - values.mean()) / scale
    lasso = LassoCV(cv=5, max_iter=5000, n_jobs=-1).fit(terms, target)
    # the lasso shrinks what it keeps, so the kept terms are fitted again without it
    chosen = make_pipeline(SelectFromModel(Lasso(alpha=lasso.alpha_, max_iter=5000), threshold=1e-8),
                           LinearRegression())
    try:
        predicted = cross_val_predict(chosen, terms, target, cv=KFold(5, shuffle=True, random_state=0), n_jobs=-1)
        r2 = max(0.0, 1 - np.mean((target - predicted) ** 2))
    except ValueError:      # nothing kept in one of the folds
        r2 = 0.0
    coefficients = np.zeros(terms.shape[1])
    kept = np.abs(lasso.coef_) > 1e-8
    constant = 0.0
    if kept.any():
        refit = LinearRegression().fit(terms[:, kept], target)
        coefficients[kept], constant = refit.coef_, refit.intercept_
    return values.mean() + scale * constant, scale * coefficients, r2


def variance_shares(coefficients, r2, n_params):
    """The formula as a parameter × parameter table of variance shares: alone on the diagonal, pairs off it."""
    squares = coefficients**2
    shares = squares / squares.sum() * r2 if squares.sum() > 0 else squares
    table = np.diag(shares[:n_params] + shares[n_params:2 * n_params])
    for (i, j), share in zip(combinations(range(n_params), 2), shares[2 * n_params:]):
        table[i, j] = table[j, i] = share
    return table


def reach(chosen, formulas, params, min_beta, steps=9):
    """What the parameters `chosen` can do with the others in the middle of the box, on a grid over the box."""
    grid = np.zeros((steps ** len(chosen), len(params)))
    axes = np.meshgrid(*[np.linspace(-1, 1, steps)] * len(chosen))
    for name, values in zip(chosen, axes):
        grid[:, params.index(name)] = values.ravel()
    terms = make_terms(grid)
    predicted = {stat: constant + terms @ coefficients for stat, (constant, coefficients, _) in formulas.items()}
    beta = np.ones(len(grid), bool)
    if "beta_share" in predicted:
        beta &= predicted["beta_share"] >= min_beta
    if "peak_frequency" in predicted:
        beta &= (predicted["peak_frequency"] >= 13) & (predicted["peak_frequency"] <= 30)
    row = {"parameters": " + ".join(chosen), "beta kept": beta.mean()}
    if beta.sum() < 3:
        return {**row, "score": 0.0}
    duration, rate, amplitude = (predicted[s][beta] for s in ("duration", "num_bursts", "power"))
    moves = duration.std() > 1e-9 and amplitude.std() > 1e-9
    r = np.corrcoef(duration, amplitude)[0, 1] if moves else 1.0
    row.update({"duration low": duration.min(), "duration high": duration.max(), "rate low": rate.min(),
                "rate high": rate.max(), "amplitude low": amplitude.min(), "amplitude high": amplitude.max(),
                "duration-amplitude r": r,
                # the area covered in the duration-amplitude plane where beta is kept
                "score": duration.std() * amplitude.std() * np.sqrt(max(0.0, 1 - r**2)) * beta.mean()})
    return row


def draw_shares(path, tables, r2, params, n_nodes):
    """The parameter × parameter shares of each statistic in DRAWN; parameters that never matter are left out."""
    drawn = [s for s in DRAWN if s in tables]
    largest = np.max([tables[s].max(axis=1) for s in drawn], axis=0)
    kept = [k for k in range(len(params)) if largest[k] >= 0.01] or list(range(len(params)))
    names = [params[k] for k in kept]
    size = max(4.5, 0.32 * len(names) + 1.5)
    fig, axes = plt.subplots(2, 2, figsize=(2 * size + 1, 2 * size), dpi=150, layout="constrained")
    for ax, stat in zip(axes.ravel(), drawn):
        table = tables[stat][np.ix_(kept, kept)]
        image = ax.imshow(table, cmap="inferno", vmin=0, vmax=max(table.max(), 0.01))
        ax.set_xticks(range(len(names)), names, rotation=90, fontsize=9)
        ax.set_yticks(range(len(names)), names, fontsize=9)
        ax.tick_params(length=0)
        ax.set_title(f"{SHORT[stat]}   (predicted: R² {r2[stat]:.2f})", loc="left", fontsize=11)
        fig.colorbar(image, ax=ax, shrink=0.8, label="share of the variance")
    for ax in axes.ravel()[len(drawn):]:
        ax.set_visible(False)
    fig.suptitle(f"What drives each statistic in the sweep ({n_nodes} nodes): diagonal = a parameter alone, "
                 "off it = a pair together", x=0.01, ha="left", fontsize=12)
    fig.savefig(path)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("sweep_dir", help="folder of a parameter sweep (programs/sweep.jl)")
    ap.add_argument("--out", help="output folder (default runs/associations/<sweep folder name>)")
    ap.add_argument("--min-beta", type=float, default=0.5,
                    help="a node keeps its beta rhythm if its beta share is at least this and its main "
                         "frequency 13-30 Hz (default 0.5)")
    ap.add_argument("--top", type=int, default=10, help="pairs to print (default 10)")
    args = ap.parse_args()
    sweep_dir = run_folders.run_path(os.path.normpath(args.sweep_dir))
    out = args.out or os.path.join(run_folders.RUNS_FOLDER, "associations", os.path.basename(sweep_dir))
    os.makedirs(out, exist_ok=True)

    df, is_ga = load_data(sweep_dir)
    if is_ga:
        sys.exit("This needs a sweep: in a GA run the parameters are not changed independently of each other.")
    params = [p for p in PARAMS if df[p].nunique() > 1]
    if len(params) < 2:
        sys.exit("This needs a sweep that varies at least two parameters.")
    positions = pd.DataFrame(box_positions(df, params), columns=params)
    usable = (df["status"] == "ok") & (df["valid_frac"] >= 0.5)
    nodes, terms = df[usable], make_terms(positions[usable].values)
    in_beta = (nodes["beta_share"] >= args.min_beta) & nodes["peak_frequency"].between(13, 30)
    print(f"{len(df)} nodes, {len(nodes)} with bursts; {in_beta.sum()} of these ({in_beta.mean():.0%}) keep a beta rhythm.")
    if in_beta.mean() < 0.5:
        print("Fewer than half keep it: the box is wide, a smaller --sweep.width will be easier to read.")
    in_bursts = nodes["duration"] / 1000 * nodes["num_bursts"]
    print(f"Duration × rate (the share of time in bursts) is {in_bursts.mean():.3f} ± {in_bursts.std():.3f}, and the two "
          f"correlate at r {nodes['duration'].corr(nodes['num_bursts']):.2f}.")
    print("Nodes with long bursts and a beta rhythm: " +
          ", ".join(f"{(in_beta & (nodes['duration'] >= ms)).sum()} ≥ {ms} ms" for ms in (240, 260, 300)) + ".")

    # 1. a formula for each statistic
    formulas, tables = {}, {}
    warnings.simplefilter("ignore", ConvergenceWarning)
    for stat in STATS:
        known = np.isfinite(nodes[stat].values)
        if known.sum() < 50:
            continue
        formulas[stat] = fit_formula(terms[known], nodes[stat].values[known])
        tables[stat] = variance_shares(formulas[stat][1], formulas[stat][2], len(params))
    if "duration" not in formulas:
        sys.exit("Too few nodes with bursts (50 needed).")
    r2 = {stat: formula[2] for stat, formula in formulas.items()}

    # 2. the shares
    shares = pd.DataFrame({(SHORT[s], kind): values for s, t in tables.items()
                           for kind, values in (("alone", np.diag(t)), ("total", t.sum(axis=1)))}, index=params)
    shares.to_csv(os.path.join(out, "shares.csv"))
    pairs = pd.DataFrame({SHORT[s]: [t[i, j] for i, j in combinations(range(len(params)), 2)] for s, t in tables.items()},
                         index=[f"{a} × {b}" for a, b in combinations(params, 2)])
    pairs.to_csv(os.path.join(out, "pairs.csv"))
    draw_shares(os.path.join(out, "interactions.png"), tables, r2, params, len(nodes))

    for stat, table in tables.items():
        alone, together = np.trace(table), (table.sum() - np.trace(table)) / 2
        print(f"\n{SHORT[stat]}: R² {r2[stat]:.2f}, of which {alone:.2f} from parameters alone and {together:.2f} from pairs")
        total = shares[(SHORT[stat], "total")].sort_values(ascending=False).head(5)
        print("  parameters: " + ", ".join(f"{p} {v:.2f}" for p, v in total.items() if v >= 0.005))
        strongest = pairs[SHORT[stat]].sort_values(ascending=False).head(3)
        print("  pairs:      " + (", ".join(f"{p} {v:.2f}" for p, v in strongest.items() if v >= 0.005) or "none"))

    # 3. what two parameters, and the best two with a third, can reach
    rows = sorted((reach(pair, formulas, params, args.min_beta) for pair in combinations(params, 2)),
                  key=lambda row: -row["score"])
    best = rows[0]["parameters"].split(" + ")
    thirds = sorted((reach((*best, p), formulas, params, args.min_beta) for p in params if p not in best),
                    key=lambda row: -row["score"])
    pd.DataFrame(rows + thirds).to_csv(os.path.join(out, "reach.csv"), index=False)
    print("\nWhat a few parameters can reach, the others staying in the middle of the box (predicted):")
    print(f"  {'':<22}{'duration (ms)':>15}{'amplitude':>13}{'r of the two':>14}{'rate (/s)':>14}{'beta kept':>11}")
    for row in rows[:args.top] + thirds[:3]:
        if row["score"] <= 0:
            continue
        print(f"  {row['parameters']:<22}"
              f"{row['duration low']:>9.0f}-{row['duration high']:<5.0f}{row['amplitude low']:>8.2f}-{row['amplitude high']:<4.2f}"
              f"{row['duration-amplitude r']:>14.2f}{row['rate low']:>9.2f}-{row['rate high']:<4.2f}{row['beta kept']:>11.0%}")
    print(f"\nSaved to {out}/ (interactions.png, shares.csv, pairs.csv, reach.csv)")


if __name__ == "__main__":
    main()
