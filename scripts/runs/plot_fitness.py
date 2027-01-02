#!/usr/bin/env python3
"""Fitness against generation for a GA or CMA-ES run, up to a chosen generation.

Run by hand on a run's output folder (it is not part of the run itself).
Needs numpy and matplotlib.

Usage: bfit plot_fitness [RUN ...] [UP_TO_GEN] [options]

RUN is a run folder (GA_data, CMAES_from_ga, a network fit's
Network_fit, ...; "GA" and "CMAES" are short for
those) and defaults to GA_data. A search folder (programs/search.jl) stands for the
CMA-ES runs in it, CMAES_1, CMAES_2, .... The run may still be going: the generation
it is working on is left out. UP_TO_GEN plots generations up to and including
that one; without it every generation so far is plotted.

The main panel shows, per generation (lower fitness is better):
  - the best phenotype as a bold line, ranks 2 to --top as thinner, lighter lines
    (a rank line joins whoever held that rank, it does not follow one phenotype);
  - the running best: a step line of the best fitness seen so far;
  - the whole generation's median (dotted) and interquartile range (shaded).
For a CMA-ES run or a network fit the bold line is instead the distribution mean
(Phenotype1), CMA-ES's current answer: the best of 30 noisy scores is always a lucky
one, so it is a thin line, and ranks 2 to --top and the running best are left out.
If the fit works, the bold line falls and then levels off, near or below the
generation's median. Its small panels show the terms of the mean, and one more shows
how far the search still spreads (sigma and the widest gene), which should shrink.
Below it, one small panel per burst statistic shows the fitness term of the
generation's best phenotype (bold), with its weight, and the generation's median term (thin), so
you can see which statistic is still holding the fitness back. A statistic that
is not in [fitness] stats is drawn with "(not in fitness)" in its title. When
the run used width terms ([fitness] width_weight > 0), each panel also shows the
best phenotype's width term, width_weight x |IQR(model) - IQR(MEG)| / IQR(MEG),
as a dashed line. The last small panel is the E-beta term ([fitness]
e_beta_weight x how far the E rate falls short of the output's beta, averaged
over trials), which needs no MEG data (dashed: the near-Hopf term), and, if the run's fitness has it,
the firing-rate term ([fitness] rates_weight). The terms are compared with what the run was fitted to: only the
regions with long bursts ([fitness] regions = "long"), and each recording's trials with that
recording (a gate per recording). A network fit has two other panels
instead: the FC term, fc_weight x (1 - r) ([fit] fc_weight), and r itself, the
correlation of the network's beta AEC with the MEG's (higher is better).
Dash-dotted in both: the same for the FC pattern without the regions' overall
strengths ([fit] fc_pattern_weight). Dotted: the SSIM, which also counts how
strong the FC is ([fit] fc_ssim_weight).

The bold and dashed lines are rolling averages, each generation with those before it, because one
generation's scores are noisy; the dots are the generations' own values. The average is over
--average generations, by default as many as a search (programs/search.jl) picks its best
start by ([search] score_generations, 5).
Only the best phenotype of a GA in the main panel is not averaged. --average 1 turns it off.

Options add:
  --elite-means  the best long-run mean fitness among phenotypes scored more
                 than once (elites), which is less noisy than single scores;
  --noise-floor  a dotted line at the fitness a model with exactly the MEG
                 distribution would get, on average, from its finite number of
                 trials (a generation's best single score can dip below it by
                 luck; a long-run mean should not);
  --x evals      total phenotype evaluations on the x axis instead of
                 generations, for a fair GA vs CMA-ES comparison.
Failed and early-stopped phenotypes are left out.

Examples (from the repository root):

    bfit plot_fitness                      # GA run, all generations
    bfit plot_fitness GA 40                # GA run up to generation 40
    bfit plot_fitness Search_three         # the CMA-ES runs of a search, running or finished
    bfit plot_fitness Search_three --mean-only --linear   # only the distribution mean of each, linear axis
    bfit plot_fitness Network_fit # network fit (Phenotype1 = CMA-ES mean)
    bfit plot_fitness CMAES_rec1 --recording 1   # a fit to MEG recording 1 only
    bfit plot_fitness GA 40 --elite-means --noise-floor
    bfit plot_fitness GA CMAES --x evals --out fitness.pdf
    bfit plot_fitness GA --top 3 --rank mean --linear --from-gen 10
"""

import argparse
import csv
import json
import math
import os
import re
import sys

import matplotlib.pyplot as plt
import matplotlib.ticker
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "shared"))
import run_folders
from fc_pattern import pattern_in_fitness, pattern_vs_meg, ssim_vs_meg

try:
    import tomllib  # Python 3.11+
except ImportError:
    tomllib = None

SCORE_GENERATIONS = 5  # [search] score_generations of a run saved before that setting existed
PENALTY = 1e8  # penalty fitness is 1e9; anything above this counts as failed

# one colour per run folder (same seaborn palette as plot_violins.py)
RUN_COLOURS = ["#4C72B0", "#C44E52", "#55A868", "#8172B3", "#CCB974", "#64B5CD"]

# burst statistic name -> (file suffix, short panel title)
STATS = {
    "duration": ("burst_duration", "Duration term"),
    "power": ("burst_power", "Amplitude term"),
    "num_bursts": ("num_bursts", "Rate term"),
    "interval": ("burst_interval", "Interval term"),
}
# the same as an excess over noise with the same spectrum: a panel only if a run's fitness uses it
EXCESS_STATS = {f"{stat}_excess": (f"{suffix}_excess", f"{title}\n(above noise)")
                for stat, (suffix, title) in STATS.items()}

# how broad beta is and how slowly it waxes and wanes (src/bursts/beta_shape.jl): also only if a run's fitness uses them
SHAPE_STATS = {"beta_spread": ("beta_spread", "Beta spread term"),
               **{f"similarity_{ms}": (f"envelope_similarity_{ms}", f"Similarity term\n({ms / 1000:g} s apart)")
                  for ms in (300, 500, 1000, 2000)}}
MAX_PANELS_PER_ROW = 8

# the trials' E-beta ratios of a phenotype (E_BETA_FILE in src/bursts/hmm_bursts.jl)
E_BETA_FILE = "pop_current_e_beta.txt"
# its near-Hopf penalty (NEAR_HOPF_FILE there)
NEAR_HOPF_FILE = "pop_current_near_hopf.txt"
# and its firing-rate penalty (RATES_FILE there)
RATES_FILE = "pop_current_rates_penalty.txt"


# ----------------------------------------------------------------------------
# Reading the run
# ----------------------------------------------------------------------------

def split_inputs(inputs):
    """Run folders and the last generation (None = all) from the positional arguments."""
    last_gen = None
    if inputs and inputs[-1].isdigit():
        last_gen = int(inputs[-1])
        inputs = inputs[:-1]
    short_names = {"GA": "GA_data", "CMAES": "CMAES_from_ga", "CMA-ES": "CMAES_from_ga"}
    run_dirs = [short_names.get(name.upper(), name) for name in inputs] or ["GA_data"]
    return [folder for run_dir in run_dirs for folder in run_folders.search_runs(run_folders.run_path(run_dir))], last_gen


def generation_folders(run_dir, first_gen, last_gen):
    """Sorted (generation number, folder) pairs for the Gen<g> folders in range, without the
    one a run is still working on (the last, if only it lacks the files of a finished generation)."""
    folders = sorted(run_folders.generation_folders(run_dir).items())
    if len(folders) > 1 and run_folders.is_finished(folders[-2][1]) and not run_folders.is_finished(folders[-1][1]):
        folders.pop()
    return [(gen, folder) for gen, folder in folders if gen >= first_gen and (last_gen is None or gen <= last_gen)]


def has_distribution_mean(run_dir):
    """Whether Phenotype1 of every generation is a CMA-ES distribution mean (evaluate_mean)."""
    if os.path.isfile(os.path.join(run_dir, "cmaes_state.json")):
        return run_folders.run_setting(run_dir, "cmaes", "evaluate_mean", "true") == "true"
    if os.path.isfile(os.path.join(run_dir, "fit_state.json")):
        return run_folders.network_fit_settings(run_dir).get("evaluate_mean", "true") == "true"
    return False


def read_search_spread(run_dir, generations):
    """(sigma, spread) of a CMA-ES run after each of `generations`, from its progress.csv (NaN if not there)."""
    path, rows = os.path.join(run_dir, "progress.csv"), {}
    if os.path.isfile(path):
        with open(path, newline="") as f:
            for row in csv.DictReader(f):
                rows[row.get("generation")] = row      # a generation run again counts with its last row
    def column(name):
        return np.array([float(rows.get(str(gen), {}).get(name) or math.nan) for gen in generations])
    return column("sigma"), column("spread")


def read_meg_values(path, recording):
    """MEG values of one statistic: all recordings (recording 0) or only row
    `recording` (one row per recording, as in meg_data/real_data_files.txt)."""
    if recording == 0 or not os.path.isfile(path):
        return read_values(path)
    rows = np.loadtxt(path, ndmin=2)
    values = rows[recording - 1]
    return values[np.isfinite(values)]


def fit_targets(run_dir, meg_dir, recording=None):
    """What each statistic of a run was compared with, as {stat: [(MEG values, divisor, first trial, step), ...]}: one entry,
    or one per recording for a fit with a gate per recording, whose trials take turns ([gate] mode). As
    `terms_by_recording` in src/fitness/fitness.jl: with [fitness] regions = "long" the MEG values are only those of
    regions with long bursts, but the divisor is the SD over all. A `recording` given by hand is the only one compared with."""
    longer_than = run_folders.fitted_regions(run_dir)
    parts = run_folders.recording_parts(run_dir)
    if recording is not None:
        parts = [part for part in parts if part[0] == recording] or [(recording, 0, 1)]

    def table(suffix):
        path = os.path.join(meg_dir, f"real_data_{suffix}.txt")
        return np.loadtxt(path, ndmin=2) if os.path.isfile(path) else None

    durations, targets = table("burst_duration"), {}
    for stat, (suffix, _) in STATS.items():
        values, targets[stat] = table(suffix), []
        for row, first, step in parts:
            if values is None:
                continue
            rows = slice(None) if row == 0 else slice(row - 1, row)
            everything = values[rows].ravel()
            chosen = everything[durations[rows].ravel() > longer_than] if longer_than and durations is not None else everything
            everything, chosen = everything[np.isfinite(everything)], chosen[np.isfinite(chosen)]
            if everything.size >= 2 and chosen.size:
                targets[stat].append((chosen, np.std(everything, ddof=1), first, step))
    return targets


def read_trials(folder, suffix):
    """A phenotype's values of a statistic, one per trial (NaN where a trial has none); empty if the file is missing."""
    path = os.path.join(folder, f"pop_current_{suffix}.txt")
    try:
        return np.loadtxt(path, ndmin=1).ravel() if os.path.isfile(path) else np.array([])
    except ValueError:
        return np.array([])


def read_values(path):
    """Finite numbers in a whitespace-separated file; empty if it is missing."""
    if not os.path.isfile(path):
        return np.array([])
    try:
        values = np.loadtxt(path, ndmin=1).ravel()
    except ValueError:
        return np.array([])
    return values[np.isfinite(values)]


def missing_meg_files(meg):
    """Names of the MEG reference files that gave no values (missing or unreadable)."""
    return [f"real_data_{suffix}.txt" for stat, (suffix, _) in STATS.items() if meg[stat].size == 0]


def read_phenotypes(run_dir, gen_dir):
    """Every phenotype folder of a generation: list of dicts with its folder,
    current score, mean score over its life and number of scores (None = failed)."""
    phenotypes = []
    for name in os.listdir(gen_dir):
        match = re.fullmatch(r"Phenotype(\d+)", name)
        if not match:
            continue
        folder = os.path.join(gen_dir, name)
        json_path = os.path.join(folder, f"phenotype{match.group(1)}.json")
        if not os.path.isfile(json_path):
            continue
        with open(json_path) as f:
            data = json.load(f)
        current = data.get("current_fitness")
        current = float(current) if current is not None and current < PENALTY else None
        scores = [s for s in (data.get("fitness_history") or []) if s is not None and s < PENALTY]
        phenotypes.append({
            "folder": folder,
            "number": int(match.group(1)),
            "current": current,
            "mean": float(np.mean(scores)) if scores else None,
            "n_scores": len(scores),
            **read_fc_match(run_dir, folder, match.group(1)),
        })
    return phenotypes


def read_fc_match(run_dir, folder, number):
    """r of a network fit candidate's beta AEC with the MEG's, from its network<i>.json,
    and the same without the regions' overall strengths (NaN without that file, e.g. in a
    GA run, or when it was not computed)."""
    path = os.path.join(folder, f"network{number}.json")
    if not os.path.isfile(path):
        return dict.fromkeys(("aec_vs_meg", "pattern_vs_meg", "pattern_in_fitness", "ssim_vs_meg"), math.nan)
    with open(path) as f:
        saved = json.load(f)
    r = saved.get("aec_vs_meg")
    if r is None:
        return dict.fromkeys(("aec_vs_meg", "pattern_vs_meg", "pattern_in_fitness", "ssim_vs_meg"), math.nan)
    return {"aec_vs_meg": float(r), "pattern_vs_meg": pattern_vs_meg(run_dir, folder, saved),
            "pattern_in_fitness": pattern_in_fitness(saved), "ssim_vs_meg": ssim_vs_meg(run_dir, folder, saved)}


def finite_median(values):
    """Median of the values that are not NaN (NaN if none is)."""
    finite = [value for value in values if math.isfinite(value)]
    return float(np.median(finite)) if finite else math.nan


def fitness_settings(run_dir):
    """({stat: weight}, width_weight, e_beta_weight) from the run's saved config (or
    ./config/ga/fitness.toml), with defaults (weight 0: no width terms, no E-beta term)."""
    stats, weights, width_weight, e_beta_weight = ["duration", "power", "num_bursts"], None, 0.0, 0.0
    for path in (os.path.join(run_dir, "config_latest.toml"), os.path.join("config", "ga", "fitness.toml")):
        if tomllib is not None and os.path.isfile(path):
            with open(path, "rb") as f:
                section = tomllib.load(f).get("fitness", {})
            stats = section.get("stats", stats)
            weights = section.get("weights") or None
            width_weight = float(section.get("width_weight", 0.0))
            e_beta_weight = float(section.get("e_beta_weight", 0.0))
            if section.get("match") == "typical":
                width_weight = 0.0   # that fitness has no width terms
            break
    weights = weights or [1.0] * len(stats)
    return dict(zip(stats, weights)), width_weight, e_beta_weight


# ----------------------------------------------------------------------------
# Fitness terms, computed as src/fitness/fitness.jl does
# ----------------------------------------------------------------------------

def compares_medians(run_dir):
    """Whether the run was fitted to the typical region ([fitness] match = "typical"): medians only."""
    path = os.path.join(run_dir, "config_latest.toml")
    if tomllib is None or not os.path.isfile(path):
        return False
    with open(path, "rb") as f:
        return tomllib.load(f).get("fitness", {}).get("match") == "typical"


def wasserstein1(a, b):
    """Wasserstein-1 (earth mover's) distance between two samples of numbers."""
    a, b = np.sort(a), np.sort(b)
    grid = np.sort(np.concatenate([a, b]))
    cdf_a = np.searchsorted(a, grid[:-1], side="right") / a.size
    cdf_b = np.searchsorted(b, grid[:-1], side="right") / b.size
    return float(np.sum(np.abs(cdf_a - cdf_b) * np.diff(grid)))


def fitness_term(target, trials, medians_only=False):
    """W1(MEG, model), or the distance between their medians, divided by the MEG std
    across regions: the mean over the recordings in `target` (`fit_targets`). NaN if not computable."""
    terms = []
    for meg_values, divisor, first, step in target:
        model_values = trials[first::step]
        model_values = model_values[np.isfinite(model_values)]
        if model_values.size == 0:
            return math.nan
        distance = abs(np.median(meg_values) - np.median(model_values)) if medians_only else wasserstein1(meg_values, model_values)
        terms.append(distance / divisor)
    return float(np.mean(terms)) if terms else math.nan


def interquartile_range(values):
    """75th minus 25th percentile (linear interpolation, as Julia's quantile)."""
    return float(np.percentile(values, 75) - np.percentile(values, 25))


def width_term(target, trials):
    """|IQR(model) - IQR(MEG)| / IQR(MEG), as width_term in src/fitness/fitness.jl: the mean over the
    recordings in `target` (NaN if not computable)."""
    terms = []
    for meg_values, _, first, step in target:
        model_values = trials[first::step]
        model_values = model_values[np.isfinite(model_values)]
        meg_spread = interquartile_range(meg_values)
        if model_values.size == 0 or meg_spread <= 0:
            return math.nan
        terms.append(abs(interquartile_range(model_values) - meg_spread) / meg_spread)
    return float(np.mean(terms)) if terms else math.nan


def e_beta_term(folder):
    """Mean over a phenotype's trials of max(0, 1 - E-beta ratio), before its weight, as
    e_beta_term in src/model/e_beta.jl: a trial without a ratio counts as 1. NaN if the
    phenotype has no ratios saved (runs before the term existed)."""
    path = os.path.join(folder, E_BETA_FILE)
    if not os.path.isfile(path):
        return math.nan
    ratios = np.loadtxt(path, ndmin=1).ravel()
    if ratios.size == 0:
        return math.nan
    return float(np.mean(np.where(np.isfinite(ratios), np.maximum(0.0, 1 - ratios), 1.0)))


def node_term_weight(run_dir, name):
    """[fitness] near_hopf_weight or rates_weight (`name`) from the run's saved config, 0 if it has none."""
    path = os.path.join(run_dir, "config_latest.toml")
    if tomllib is None or not os.path.isfile(path):
        return 0.0
    with open(path, "rb") as f:
        return float(tomllib.load(f).get("fitness", {}).get(name, 0.0))


def node_term(folder, file):
    """A phenotype's near-Hopf (src/model/near_hopf.jl) or firing-rate penalty (src/model/firing_rates.jl),
    saved in `file`, before its weight. NaN if not saved."""
    path = os.path.join(folder, file)
    return float(np.loadtxt(path, ndmin=1).mean()) if os.path.isfile(path) else math.nan


def noise_floor(targets, weights, width_weight, n_trials, medians_only=False, n_draws=300, seed=0):
    """Mean fitness of a 'model' whose trials are drawn from the MEG values themselves.

    No model can expect to beat this: it is what n_trials samples of exactly the
    right distribution score, through sampling noise alone.
    """
    rng = np.random.default_rng(seed)
    totals = []
    for _ in range(n_draws):
        total = 0.0
        for stat, weight in weights.items():
            draw = np.full(n_trials, math.nan)      # each recording's trials drawn from its own MEG values
            for values, _, first, step in targets[stat]:
                draw[first::step] = rng.choice(values, draw[first::step].size, replace=True)
            total += weight * fitness_term(targets[stat], draw, medians_only)
            if width_weight > 0:
                total += weight * width_weight * width_term(targets[stat], draw)
        totals.append(total)
    return float(np.mean(totals))


# ----------------------------------------------------------------------------
# One run -> per-generation summary
# ----------------------------------------------------------------------------

def summarise_run(run_dir, targets, rank_by, top, first_gen, last_gen):
    """Per-generation numbers for one run, as a dict of arrays (None if nothing scored)."""
    rows = []
    evaluations = 0
    medians_only = compares_medians(run_dir)
    follow_mean = has_distribution_mean(run_dir)
    for gen, gen_dir in generation_folders(run_dir, first_gen, last_gen):
        phenotypes = read_phenotypes(run_dir, gen_dir)
        evaluations += len(phenotypes)
        scored = [p for p in phenotypes if p[rank_by] is not None]
        if not scored:
            continue
        scored.sort(key=lambda p: p[rank_by])
        fitnesses = np.array([p[rank_by] for p in scored])
        ranks = list(fitnesses[:top]) + [math.nan] * (top - min(top, len(fitnesses)))
        # the phenotype whose terms are drawn: the distribution mean in CMA-ES, otherwise the best
        mean_phenotype = next((p for p in phenotypes if p["number"] == 1), None) if follow_mean else None
        shown = mean_phenotype or scored[0]
        elite_means = [p["mean"] for p in scored if p["n_scores"] > 1]

        terms_best, terms_median, width_best = {}, {}, {}
        for stat, (suffix, _) in STATS.items():
            terms = [fitness_term(targets[stat], read_trials(p["folder"], suffix), medians_only) for p in scored]
            shown_values = read_trials(shown["folder"], suffix)
            terms_best[stat] = fitness_term(targets[stat], shown_values, medians_only)
            finite = [t for t in terms if math.isfinite(t)]
            terms_median[stat] = float(np.median(finite)) if finite else math.nan
            width_best[stat] = width_term(targets[stat], shown_values)
        e_beta_terms = [e_beta_term(p["folder"]) for p in scored]
        finite_e_beta = [t for t in e_beta_terms if math.isfinite(t)]

        rows.append({
            "gen": gen,
            "evals": evaluations,
            "ranks": ranks,
            "median": float(np.median(fitnesses)),
            "q25": float(np.percentile(fitnesses, 25)),
            "q75": float(np.percentile(fitnesses, 75)),
            "elite_mean": min(elite_means) if elite_means else math.nan,
            "terms_best": terms_best,
            "terms_median": terms_median,
            "width_best": width_best,
            "distribution_mean": shown["current"] if mean_phenotype and shown["current"] is not None else math.nan,
            "e_beta_best": e_beta_term(shown["folder"]),
            "near_hopf_best": node_term(shown["folder"], NEAR_HOPF_FILE),
            "rates_best": node_term(shown["folder"], RATES_FILE),
            "rates_median": finite_median(node_term(p["folder"], RATES_FILE) for p in scored),
            "e_beta_median": float(np.median(finite_e_beta)) if finite_e_beta else math.nan,
            "aec_best": shown["aec_vs_meg"],
            "aec_median": finite_median(p["aec_vs_meg"] for p in scored),
            "pattern_best": shown["pattern_vs_meg"],
            "pattern_median": finite_median(p["pattern_vs_meg"] for p in scored),
            "scored_pattern_best": shown["pattern_in_fitness"],
            "scored_pattern_median": finite_median(p["pattern_in_fitness"] for p in scored),
            "ssim_best": shown["ssim_vs_meg"],
            "ssim_median": finite_median(p["ssim_vs_meg"] for p in scored),
            "n_trials": read_values(os.path.join(scored[0]["folder"], "pop_current_burst_duration.txt")).size,
        })
    if not rows:
        return None
    sigma, spread = read_search_spread(run_dir, [r["gen"] for r in rows])
    return {
        "follow_mean": follow_mean,
        "sigma": sigma,
        "spread": spread,
        "distribution_mean": np.array([r["distribution_mean"] for r in rows]),
        "rates_best": np.array([r["rates_best"] for r in rows]),
        "rates_median": np.array([r["rates_median"] for r in rows]),
        "gen": np.array([r["gen"] for r in rows]),
        "evals": np.array([r["evals"] for r in rows]),
        "ranks": np.array([r["ranks"] for r in rows]),
        "median": np.array([r["median"] for r in rows]),
        "q25": np.array([r["q25"] for r in rows]),
        "q75": np.array([r["q75"] for r in rows]),
        "elite_mean": np.array([r["elite_mean"] for r in rows]),
        "terms_best": {s: np.array([r["terms_best"][s] for r in rows]) for s in STATS},
        "terms_median": {s: np.array([r["terms_median"][s] for r in rows]) for s in STATS},
        "width_best": {s: np.array([r["width_best"][s] for r in rows]) for s in STATS},
        "e_beta_best": np.array([r["e_beta_best"] for r in rows]),
        "near_hopf_best": np.array([r["near_hopf_best"] for r in rows]),
        "e_beta_median": np.array([r["e_beta_median"] for r in rows]),
        "aec_best": np.array([r["aec_best"] for r in rows]),
        "aec_median": np.array([r["aec_median"] for r in rows]),
        "pattern_best": np.array([r["pattern_best"] for r in rows]),
        "pattern_median": np.array([r["pattern_median"] for r in rows]),
        "scored_pattern_best": np.array([r["scored_pattern_best"] for r in rows]),
        "scored_pattern_median": np.array([r["scored_pattern_median"] for r in rows]),
        "ssim_best": np.array([r["ssim_best"] for r in rows]),
        "ssim_median": np.array([r["ssim_median"] for r in rows]),
        "fc_weight": float(run_folders.network_fit_settings(run_dir).get("fc_weight", 0)),
        "fc_pattern_weight": float(run_folders.network_fit_settings(run_dir).get("fc_pattern_weight", 0)),
        "fc_ssim_weight": float(run_folders.network_fit_settings(run_dir).get("fc_ssim_weight", 0)),
        "n_trials": max(r["n_trials"] for r in rows),
        "medians_only": medians_only,
    }


# ----------------------------------------------------------------------------
# Drawing
# ----------------------------------------------------------------------------

def rolling_mean(values, window):
    """Mean of each value and the `window` - 1 before it, as `cmaes_score` in src/search/search.jl
    (fewer at the start). NaNs are left out, and stay NaN themselves."""
    values = np.asarray(values, dtype=float)
    means = np.full(values.shape, math.nan)
    for k in np.flatnonzero(np.isfinite(values)):
        recent = values[max(0, k - window + 1):k + 1]
        means[k] = recent[np.isfinite(recent)].mean()
    return means


def draw_averaged(ax, x, values, run, *line_style, label=None, **style):
    """A line through the rolling average of `values` over the run's window, and the values as faint dots."""
    if run["window"] > 1:
        ax.plot(x, values, ".", color=style["color"], ms=6, mew=0, alpha=0.5)
    ax.plot(x, rolling_mean(values, run["window"]), *line_style, label=label, **style)


def without_medians(run):
    """The run's summary with the generations' medians left out, so that the small panels draw only the bold lines."""
    blank = np.full(len(run["gen"]), math.nan)
    return {name: {stat: blank for stat in value} if name == "terms_median" else blank if name.endswith("_median") else value
            for name, value in run.items()}


def draw_main(ax, x, run, colour, label, show_elite_means, mean_only=False):
    """Population band, ranks 2..top, best, running best and (optionally) elite means. For
    CMA-ES: population band, best and, bold, the distribution mean (`mean_only`: nothing else)."""
    if not mean_only:
        ax.fill_between(x, run["q25"], run["q75"], color=colour, alpha=0.10, lw=0,
                        label=f"{label} population IQR")
        ax.plot(x, run["median"], color=colour, lw=1, ls=":", label=f"{label} population median")

    ranks = run["ranks"]
    if run["follow_mean"]:
        if not mean_only:
            ax.plot(x, ranks[:, 0], color=colour, lw=1.1, alpha=0.65, label=f"{label} best of the generation")
        average = f", average of {run['window']} generations" if run["window"] > 1 else ""
        draw_averaged(ax, x, run["distribution_mean"], run, color=colour, lw=2.8, label=f"{label} distribution mean{average}")
        return
    top = ranks.shape[1]
    for k in range(top - 1, 0, -1):  # worst first so the best sits on top
        fade = 0.65 - 0.4 * (k - 1) / max(top - 2, 1)
        ax.plot(x, ranks[:, k], color=colour, lw=1.1, alpha=fade,
                label=f"{label} ranks 2-{top}" if k == 1 else None)
    ax.plot(x, ranks[:, 0], color=colour, lw=2.8, label=f"{label} best")
    if len(x) <= 40:
        ax.scatter(x, ranks[:, 0], color=colour, s=18, zorder=3)

    running_best = np.fmin.accumulate(ranks[:, 0])
    ax.step(x, running_best, where="post", color=colour, lw=1.6, ls=(0, (6, 2)),
            label=f"{label} best so far")
    if show_elite_means:
        ax.plot(x, run["elite_mean"], color="black", lw=1.6, alpha=0.75,
                label=f"{label} best elite mean")


def draw_term(ax, x, run, stat, colour, weight, width_weight):
    """Fitness term of the generation's best phenotype, or of the CMA-ES mean (bold), and the median
    term (thin), times the statistic's `weight`; with width terms (width_weight > 0) also the
    same phenotype's width term (dashed)."""
    ax.plot(x, weight * run["terms_median"][stat], color=colour, lw=1, alpha=0.5)
    draw_averaged(ax, x, weight * run["terms_best"][stat], run, color=colour, lw=2)
    if width_weight > 0:
        draw_averaged(ax, x, weight * width_weight * run["width_best"][stat], run, color=colour, lw=1.5, ls="--")


def draw_e_beta(ax, x, run, colour, e_beta_weight):
    """E-beta term of the generation's best phenotype (bold) and the median (thin), times its
    weight as in the fitness (unweighted if the run did not use the term)."""
    weight = e_beta_weight if e_beta_weight > 0 else 1.0
    ax.plot(x, weight * run["e_beta_median"], color=colour, lw=1, alpha=0.5)
    draw_averaged(ax, x, weight * run["e_beta_best"], run, color=colour, lw=2)


def draw_fc_term(ax, x, run, colour):
    """FC terms of a network fit, fc_weight x (1 - r) and, dash-dotted, fc_pattern_weight x (1 - pattern r),
    and, dotted, fc_ssim_weight x (1 - SSIM): the best phenotype's (bold) and the median (thin)."""
    if run["fc_weight"] > 0:
        ax.plot(x, run["fc_weight"] * (1 - run["aec_median"]), color=colour, lw=1, alpha=0.5)
        draw_averaged(ax, x, run["fc_weight"] * (1 - run["aec_best"]), run, color=colour, lw=2)
    if run["fc_pattern_weight"] > 0:
        ax.plot(x, run["fc_pattern_weight"] * (1 - run["scored_pattern_median"]), "-.", color=colour, lw=1, alpha=0.5)
        draw_averaged(ax, x, run["fc_pattern_weight"] * (1 - run["scored_pattern_best"]), run, "-.", color=colour, lw=2)
    if run["fc_ssim_weight"] > 0:
        ax.plot(x, run["fc_ssim_weight"] * (1 - run["ssim_median"]), ":", color=colour, lw=1, alpha=0.5)
        draw_averaged(ax, x, run["fc_ssim_weight"] * (1 - run["ssim_best"]), run, ":", color=colour, lw=2)


def draw_aec_vs_meg(ax, x, run, colour):
    """r of the beta AEC with the MEG's and, dash-dotted, of its pattern without the regions' overall
    strengths, and dotted the SSIM: the best phenotype's (bold) and the median (thin)."""
    ax.plot(x, run["aec_median"], color=colour, lw=1, alpha=0.5)
    draw_averaged(ax, x, run["aec_best"], run, color=colour, lw=2)
    ax.plot(x, run["pattern_median"], "-.", color=colour, lw=1, alpha=0.5)
    draw_averaged(ax, x, run["pattern_best"], run, "-.", color=colour, lw=2)
    ax.plot(x, run["ssim_median"], ":", color=colour, lw=1, alpha=0.5)
    draw_averaged(ax, x, run["ssim_best"], run, ":", color=colour, lw=2)


def style_term_axis(ax, title, x_label):
    """Title, grid and labels shared by the small term panels."""
    ax.set_title(title, fontsize=10)
    ax.grid(color="0.92", lw=0.8)
    ax.tick_params(labelsize=8)
    ax.set_xlabel(x_label, fontsize=9)


def mark_empty(ax, message):
    """Replace a panel that has nothing to show by a short explanation."""
    ax.text(0.5, 0.5, message, transform=ax.transAxes, ha="center", va="center", fontsize=8, color="0.5")
    ax.set_xticks([])
    ax.set_yticks([])


def plain_log_axis(ax, label_minor=True):
    """Log y axis with ordinary numbers as tick labels (all minor ticks labelled, or only 2s and 5s)."""
    ax.set_yscale("log")
    plain = matplotlib.ticker.FuncFormatter(lambda y, _: f"{y:g}")
    ax.yaxis.set_major_formatter(plain)
    some = matplotlib.ticker.FuncFormatter(lambda y, _: f"{y:g}" if f"{y:g}".strip("0.")[:1] in "25" else "")
    ax.yaxis.set_minor_formatter(plain if label_minor else some)
    ax.tick_params(axis="y", which="minor", labelsize=8)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("inputs", nargs="*", metavar="RUN [UP_TO_GEN]",
                        help="run folders (default GA_data; GA and CMAES are short for GA_data and "
                             "CMAES_from_ga; several are overlaid), optionally followed by the last generation")
    parser.add_argument("--top", type=int, default=5, help="ranks to draw, best included (default 5)")
    parser.add_argument("--rank", choices=["current", "mean"], default="current",
                        help="rank by this generation's score (current) or the mean over each phenotype's life")
    parser.add_argument("--from-gen", type=int, default=0, help="first generation to show")
    parser.add_argument("--x", choices=["gen", "evals"], default="gen",
                        help="x axis: generation, or total phenotype evaluations so far (fair GA vs CMA-ES)")
    parser.add_argument("--elite-means", action="store_true",
                        help="add the best long-run mean fitness among phenotypes scored more than once")
    parser.add_argument("--noise-floor", action="store_true",
                        help="add the fitness expected from trial-to-trial noise alone (needs the MEG files)")
    parser.add_argument("--no-terms", action="store_true", help="leave out the per-statistic panels")
    parser.add_argument("--meg", help="folder with real_data_*.txt (default: meg_data, or meg_data/threshold for a run "
                        "with the threshold burst method)")
    parser.add_argument("--recording", type=int,
                        help="compare with one MEG recording only, as [fitness] recording (0: all). "
                             "Default: the first run's [fitness] recording from its config_latest.toml")
    parser.add_argument("--average", type=int, metavar="N",
                        help="generations in the rolling averages (1: none; default: the run's [search] score_generations, 5)")
    parser.add_argument("--mean-only", action="store_true",
                        help="CMA-ES: draw only the distribution mean, without the population's median and spread and the best")
    parser.add_argument("--linear", action="store_true", help="linear y axis (default is log)")
    parser.add_argument("--out", help="output file (.png, .pdf, .svg); "
                                      "default <first run folder>/fitness_by_gen[_to_gen<G>].png")
    parser.add_argument("--dpi", type=int, default=200)
    parser.add_argument("--show", action="store_true", help="also open an interactive window")
    args = parser.parse_args()
    if args.average is not None and args.average < 1:
        parser.error("--average must be at least 1")
    run_dirs, last_gen = split_inputs(args.inputs)

    if args.meg is None:
        args.meg = run_folders.meg_reference_dir(run_dirs[0])
    for run_dir in run_dirs:
        extra = {**EXCESS_STATS, **SHAPE_STATS}
        STATS.update({stat: extra[stat] for stat in fitness_settings(run_dir)[0] if stat in extra})
    recording = args.recording if args.recording is not None else run_folders.run_recording(run_dirs[0])
    meg = {stat: read_meg_values(os.path.join(args.meg, f"real_data_{suffix}.txt"), recording)
           for stat, (suffix, _) in STATS.items()}
    missing = missing_meg_files(meg)
    if missing:
        run_folders.warn_missing_meg(args.meg, missing)

    runs = []  # (label, colour, summary, {stat: weight}, width_weight, e_beta_weight)
    for n, run_dir in enumerate(run_dirs):
        if not os.path.isdir(run_dir):
            print(f"missing {run_dir}, skipped")
            continue
        targets = fit_targets(run_dir, args.meg, args.recording)
        summary = summarise_run(run_dir, targets, args.rank, args.top, args.from_gen, last_gen)
        if summary is None:
            print(f"{run_dir}: no scored generations, skipped")
            continue
        label = os.path.basename(os.path.normpath(run_dir)).replace("_data", "")
        best = np.nanargmin(summary["ranks"][:, 0])
        if np.isfinite(summary["distribution_mean"]).any():
            means = summary["distribution_mean"][np.isfinite(summary["distribution_mean"])]
            print(f"{run_dir}: distribution mean {means[:3].mean():.4g} over its first {len(means[:3])} generations, "
                  f"{means[-3:].mean():.4g} over its last {len(means[-3:])}")
        print(f"{run_dir}: generations {summary['gen'][0]}-{summary['gen'][-1]}, "
              f"best {summary['ranks'][best, 0]:.4g} (gen {summary['gen'][best]})")
        weights, width_weight, e_beta_weight = fitness_settings(run_dir)
        summary["window"] = args.average or int(run_folders.run_setting(run_dir, "search", "score_generations", SCORE_GENERATIONS))
        summary["near_hopf_weight"] = node_term_weight(run_dir, "near_hopf_weight")
        summary["targets"] = targets
        summary["rates_weight"] = node_term_weight(run_dir, "rates_weight")
        if args.mean_only:
            if not summary["follow_mean"]:
                raise SystemExit(f"{run_dir} has no distribution mean (only CMA-ES runs do): leave out --mean-only")
            summary = without_medians(summary)
        runs.append((label, RUN_COLOURS[n % len(RUN_COLOURS)], summary, weights, width_weight, e_beta_weight))
    if not runs:
        raise SystemExit("nothing to plot")

    show_terms = not args.no_terms
    has_fc = any(np.isfinite(summary["aec_median"]).any() for _, _, summary, *_ in runs)
    has_e_beta = any(np.isfinite(summary["e_beta_best"]).any() for _, _, summary, *_ in runs)
    show_e_beta = has_e_beta or not has_fc     # a network fit has no E-beta term
    show_rates = any(summary["rates_weight"] > 0 for _, _, summary, *_ in runs)
    show_spread = any(np.isfinite(summary["spread"]).any() for _, _, summary, *_ in runs)
    n_panels = len(STATS) + show_e_beta + show_rates + show_spread + 2 * has_fc
    n_rows = math.ceil(n_panels / MAX_PANELS_PER_ROW) if show_terms else 0
    n_columns = math.ceil(n_panels / n_rows) if show_terms else 1
    fig = plt.figure(figsize=(2.8 * n_columns if show_terms else 12, 5.5 + 3.5 * n_rows))
    grid = fig.add_gridspec(1 + n_rows, n_columns, height_ratios=[2.6] + [1] * n_rows, hspace=0.35 if n_rows < 2 else 0.6, wspace=0.3)
    panel_places = (grid[1 + k // n_columns, k % n_columns] for k in range(n_panels))
    def next_panel():
        return fig.add_subplot(next(panel_places))
    ax = fig.add_subplot(grid[0, :])
    x_label = "Generation" if args.x == "gen" else "Phenotype evaluations"

    for label, colour, summary, weights, width_weight, _ in runs:
        x = summary["gen"] if args.x == "gen" else summary["evals"]
        draw_main(ax, x, summary, colour, label, args.elite_means, args.mean_only)
        if args.noise_floor:
            if all(summary["targets"][s] for s in weights):
                floor = noise_floor(summary["targets"], weights, width_weight, summary["n_trials"], summary["medians_only"])
                ax.axhline(floor, color="0.3", ls=":", lw=1.5,
                           label=f"{label} noise floor ({summary['n_trials']} trials)")
                print(f"{label}: noise floor {floor:.3g} with {summary['n_trials']} trials")
            else:
                print(f"{label}: no noise floor, MEG files for {list(weights)} not all found in {args.meg}")

    if not args.linear:
        plain_log_axis(ax)
    ax.set_xlabel(x_label, fontsize=13)
    ax.set_ylabel("Fitness (lower is better)", fontsize=13)
    follow_mean = [summary["follow_mean"] for _, _, summary, *_ in runs]
    if all(follow_mean):
        ax.set_title("Distribution mean (CMA-ES's current answer)" + ("" if args.mean_only else " and best of each generation"), fontsize=13)
    else:
        ax.set_title(f"Best and top {args.top} per generation (ranked by {args.rank} fitness)", fontsize=13)
    ax.grid(color="0.92", lw=0.8)
    ax.set_axisbelow(True)
    ax.legend(frameon=False, fontsize=8.5, ncol=2, loc="upper right")

    if show_terms:
        used = set().union(*(weights.keys() for _, _, _, weights, _, _ in runs))
        any_width = any(width_weight > 0 for *_, width_weight, _ in runs)
        for stat, (suffix, title) in STATS.items():
            term_ax = next_panel()
            for _, colour, summary, weights, width_weight, _ in runs:
                x = summary["gen"] if args.x == "gen" else summary["evals"]
                draw_term(term_ax, x, summary, stat, colour, weights.get(stat, 1.0), width_weight)
            style_term_axis(term_ax, title if stat in used else f"{title}\n(not in fitness)", x_label)
            if meg[stat].size < 2:
                mark_empty(term_ax, f"no MEG data:\nreal_data_{suffix}.txt\nmissing or unreadable")
            elif not args.linear:
                plain_log_axis(term_ax, label_minor=False)

        if show_e_beta:
            # linear axis: this term is 0 once E carries as much beta as the output
            e_beta_ax = next_panel()
            for _, colour, summary, _, _, e_beta_weight in runs:
                x = summary["gen"] if args.x == "gen" else summary["evals"]
                draw_e_beta(e_beta_ax, x, summary, colour, e_beta_weight)
            e_beta_used = any(e_beta_weight > 0 for *_, e_beta_weight in runs)
            title = "E-beta term" if e_beta_used else "E-beta term\n(not in fitness)"
            if any(summary["near_hopf_weight"] > 0 for _, _, summary, *_ in runs):
                title += "\ndashed: near-Hopf term"
                for _, colour, summary, *_ in runs:
                    x = summary["gen"] if args.x == "gen" else summary["evals"]
                    draw_averaged(e_beta_ax, x, summary["near_hopf_weight"] * summary["near_hopf_best"], summary, "--", color=colour, lw=1.5)
            style_term_axis(e_beta_ax, title, x_label)
            if all(np.isnan(summary["e_beta_best"]).all() for _, _, summary, *_ in runs):
                mark_empty(e_beta_ax, "not saved by this run")
            else:
                e_beta_ax.set_ylim(bottom=0)

        if show_rates:
            # linear axis: this term is 0 at plausible rates
            rates_ax = next_panel()
            for _, colour, summary, *_ in runs:
                x = summary["gen"] if args.x == "gen" else summary["evals"]
                weight = summary["rates_weight"]
                rates_ax.plot(x, weight * summary["rates_median"], color=colour, lw=1, alpha=0.5)
                draw_averaged(rates_ax, x, weight * summary["rates_best"], summary, color=colour, lw=2)
            style_term_axis(rates_ax, "Firing-rate term", x_label)
            rates_ax.set_ylim(bottom=0)

        if show_spread:
            spread_ax = next_panel()
            for _, colour, summary, *_ in runs:
                x = summary["gen"] if args.x == "gen" else summary["evals"]
                spread_ax.plot(x, summary["spread"], color=colour, lw=2)
                spread_ax.plot(x, summary["sigma"], "--", color=colour, lw=1.5)
            style_term_axis(spread_ax, "Search spread (genes 0-1)\ndashed: sigma", x_label)
            spread_ax.set_ylim(bottom=0)

        if has_fc:
            fc_ax = next_panel()
            r_ax = next_panel()
            for _, colour, summary, *_ in runs:
                x = summary["gen"] if args.x == "gen" else summary["evals"]
                draw_fc_term(fc_ax, x, summary, colour)
                draw_aec_vs_meg(r_ax, x, summary, colour)
            fc_weights = sorted({weights for _, _, summary, *_ in runs
                                 if any(weights := (summary["fc_weight"], summary["fc_pattern_weight"], summary["fc_ssim_weight"]))})
            formula = " + ".join(f"{weight:g} × (1 - {r})" for weight, r in zip(fc_weights[0], ("r", "pattern r", "SSIM"))
                                 if weight > 0) if len(fc_weights) == 1 else ""
            style_term_axis(fc_ax, "FC term" + (f"\n{formula}" if formula else ""), x_label)
            style_term_axis(r_ax, "FC: r and SSIM with the MEG\n(higher is better)", x_label)
            if not fc_weights:
                mark_empty(fc_ax, "not in fitness\n(fc_weight = 0)")

        shown = "the distribution mean" if all(follow_mean) else \
                "the best phenotype (CMA-ES: the distribution mean)" if any(follow_mean) else "the best phenotype"
        note = f"small panels: the fitness term of {shown} " + ("" if args.mean_only else " (bold) and the generation's median term (thin)")
        windows = sorted({summary["window"] for _, _, summary, *_ in runs})
        if windows[-1] > 1:
            note += f"; bold and dashed: average of the last {' or '.join(map(str, windows))} generations, dots: each generation"
        if has_fc:
            note += "; dash-dotted: the FC pattern without the regions' overall strengths; dotted: SSIM"
        if any_width:
            note += "; its width term (dashed)"
        fig.text(0.5, 0.01, note, ha="center", va="bottom", fontsize=8, color="0.4")

    suffix = "" if last_gen is None else f"_to_gen{last_gen}"
    folder = run_dirs[0]
    if folder not in args.inputs and re.fullmatch(r"CMAES_\d+", os.path.basename(folder)):
        folder = os.path.dirname(folder)      # a search folder was given: save next to its runs
    out = args.out or os.path.join(folder, f"fitness_by_gen{suffix}.png")
    fig.savefig(out, dpi=args.dpi, bbox_inches="tight")
    print(f"saved {out}")
    if args.show:
        plt.show()


if __name__ == "__main__":
    main()
