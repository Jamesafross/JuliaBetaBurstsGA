#!/usr/bin/env python3
"""How well does one person's MEG score as if it were a model of the others?

Each MEG recording takes the model's place in the fitness: its burst statistics
(one value per region instead of one per trial) are scored against the other
recordings pooled, with the settings of a GA run. The run's best phenotype is
scored against the same recordings, so the two can be compared directly. A
model about as close to the other people as a real person is has little left to gain.

Usage: bfit score_meg_recordings [RUN]

RUN is a GA run folder (default GA_data). Its [fitness] settings, burst method
and best phenotype (lowest mean fitness of its latest finished generation) are
used. The E-beta and near-Hopf terms are left out: they look inside the model,
and MEG has no E population. So compare with the "GA's best" rows here, not
with the fitness the GA prints. Needs numpy and matplotlib.

What it prints, all lower is better:
  recording k   its score against the other recordings;
  GA's best     the model against the same recordings, then against all of them
                (the burst terms of the GA's own fitness);
  chance        the average score of as many values as one recording has regions, drawn
                at random from the others. Sampling alone costs this much, so a
                perfect score is about this and not 0.
"""

import argparse
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "shared"))
import run_folders
from plot_fitness import EXCESS_STATS, SHAPE_STATS, STATS, fitness_term, read_phenotypes, read_values, width_term

SUFFIXES = {stat: suffix for stat, (suffix, _) in {**STATS, **EXCESS_STATS, **SHAPE_STATS}.items()}
SHORT_NAMES = {"duration": "dur", "power": "pow", "num_bursts": "rate", "interval": "int"}


def burst_fitness_settings(run_dir):
    """The run's [fitness] settings for the burst terms: {stat: (weight, width weight)}
    and whether only medians are compared."""
    def setting(key, default):
        return json.loads(run_folders.run_setting(run_dir, "fitness", key, default))

    stats = setting("stats", '["duration", "power", "num_bursts"]')
    weights = setting("weights", "[]") or [1.0] * len(stats)
    factors = setting("width_weights", "[]") or [1.0] * len(stats)
    medians_only = run_folders.run_setting(run_dir, "fitness", "match", "distribution") == "typical"
    width_weight = 0.0 if medians_only else setting("width_weight", "0")
    return ({stat: (weight, weight * width_weight * factor)
             for stat, weight, factor in zip(stats, weights, factors)}, medians_only)


def read_recordings(meg_dir, stats):
    """One {stat: values of its regions} per MEG recording, NaN for a region without bursts."""
    paths = {stat: os.path.join(meg_dir, f"real_data_{SUFFIXES[stat]}.txt") for stat in stats}
    missing = [path for path in paths.values() if not os.path.isfile(path)]
    if missing:
        raise SystemExit(f"missing {', '.join(missing)}: make them with bfit make_meg_reference "
                         "(add --bursts.method=hmm for a run with that method)")
    tables = {stat: np.loadtxt(path, ndmin=2) for stat, path in paths.items()}
    return [{stat: table[k] for stat, table in tables.items()} for k in range(len(tables[stats[0]]))]


def pool(recordings):
    """The values of several recordings together."""
    return {stat: np.concatenate([recording[stat] for recording in recordings]) for stat in recordings[0]}


def burst_terms(reference, candidate, settings, medians_only):
    """The fitness's burst terms of `candidate` against `reference`: distances, then width terms."""
    finite = lambda values: values[np.isfinite(values)]
    # one target per statistic, as fit_targets in plot_fitness.py: values, divisor, first trial, step
    pairs = {stat: ([(finite(reference[stat]), np.std(finite(reference[stat]), ddof=1), 0, 1)], candidate[stat]) for stat in settings}
    distances = [weight * fitness_term(*pairs[stat], medians_only) for stat, (weight, _) in settings.items()]
    widths = [width * width_term(*pairs[stat]) for stat, (_, width) in settings.items() if width > 0]
    return np.array(distances + widths)


def term_names(settings):
    """Column names in the order of `burst_terms`, as the GA prints them (dur, powx, dur_w, ...)."""
    def short(stat):
        name = stat.removesuffix("_excess")
        return SHORT_NAMES.get(name, name.replace("beta_", "").replace("similarity_", "sim")) + ("x" if stat.endswith("_excess") else "")
    return [short(stat) for stat in settings] + [f"{short(stat)}_w" for stat, (_, width) in settings.items() if width > 0]


def chance_terms(reference, n_regions, settings, medians_only, n_draws=500):
    """Mean terms of `n_regions` values drawn at random from `reference` itself."""
    rng = np.random.default_rng(0)
    draws = [{stat: rng.choice(values, n_regions) for stat, values in reference.items()} for _ in range(n_draws)]
    return np.mean([burst_terms(reference, draw, settings, medians_only) for draw in draws], axis=0)


def best_phenotype(run_dir, stats):
    """(generation, name, {stat: values}) of the lowest mean fitness in the latest finished generation."""
    finished = {gen: folder for gen, folder in run_folders.generation_folders(run_dir).items()
                if os.path.isfile(os.path.join(folder, "gen_info.json"))}
    if not finished:
        raise SystemExit(f"no finished generation in {run_dir}")
    gen = max(finished)
    scored = [p for p in read_phenotypes(run_dir, finished[gen]) if p["mean"] is not None]
    if not scored:
        raise SystemExit(f"no scored phenotype in {finished[gen]}")
    folder = min(scored, key=lambda p: p["mean"])["folder"]
    values = {stat: read_values(os.path.join(folder, f"pop_current_{SUFFIXES[stat]}.txt")) for stat in stats}
    return gen, os.path.basename(folder), values


def print_row(label, terms):
    """One line of the table: the total, then each term."""
    print(f"{label:<34}{terms.sum():>7.2f}  " + "".join(f"{term:>8.2f}" for term in terms))


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("run", nargs="?", default="GA_data", help="GA run folder (default GA_data)")
    run_dir = run_folders.run_path(parser.parse_args().run)
    if not os.path.isfile(os.path.join(run_dir, "config_latest.toml")):
        raise SystemExit(f"no run in {run_dir} (no config_latest.toml). For a cloud run: cloud/gcp.sh pull")

    settings, medians_only = burst_fitness_settings(run_dir)
    stats = list(settings)
    meg_dir = run_folders.meg_reference_dir(run_dir)
    recordings = read_recordings(meg_dir, stats)
    if len(recordings) < 2:
        raise SystemExit(f"{meg_dir} has only one recording, so there are no others to score it against")
    gen, phenotype, model = best_phenotype(run_dir, stats)
    score = lambda reference, candidate: burst_terms(reference, candidate, settings, medians_only)

    print(f"{run_dir}, Gen{gen} {phenotype}; MEG from {meg_dir}. Burst terms only, lower is better.\n")
    print(f"{'':<34}{'total':>7}  " + "".join(f"{name:>8}" for name in term_names(settings)))
    meg_rows, model_rows, chance_rows = [], [], []
    for k, recording in enumerate(recordings):
        others = pool(recordings[:k] + recordings[k + 1:])
        meg_rows.append(score(others, recording))
        model_rows.append(score(others, model))
        chance_rows.append(chance_terms(others, len(recording[stats[0]]), settings, medians_only))
        print_row(f"recording {k + 1} vs the others", meg_rows[-1])
        print_row("  GA's best vs the same", model_rows[-1])
    print()
    print_row("mean, recordings", np.mean(meg_rows, axis=0))
    print_row("mean, GA's best", np.mean(model_rows, axis=0))
    print_row("mean, chance", np.mean(chance_rows, axis=0))
    print_row("GA's best vs all recordings", score(pool(recordings), model))


if __name__ == "__main__":
    main()
