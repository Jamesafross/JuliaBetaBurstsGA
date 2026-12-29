#!/usr/bin/env python3
"""Do burst duration and burst rate say the same thing in the MEG?

Usage: python scripts/duration_vs_rate.py [MEG_DIR]

MEG_DIR holds the real_data_*.txt files of make_meg_reference.jl (default
meg_data/threshold). Needs numpy.

The threshold method puts a fixed share of the time (25% at the 75th percentile)
above the threshold, and drops bursts shorter than 100 ms. If the dropped share is
about the same everywhere, duration × rate is fixed and the rate follows from the
duration. For each recording, for all of them together and for the mean over
recordings (what a fit region by region is fitted to), this prints:
  - r of duration with rate, and the same on ranks (Spearman);
  - duration × rate, the share of time in bursts: mean, SD and range;
  - the part of the rate's variance that the duration does not explain (straight line).
Then the test of what is left over: does the duration × rate map of one recording look
like that of another? An r around 0 means the leftover is noise; clearly above 0 means
the rate has regional information of its own.

For a parameter sweep, scripts/param_interactions.py prints the same r and share.
"""

import argparse
import itertools
import os

import numpy as np


def correlation(a, b):
    """Pearson correlation over the entries that both have."""
    both = np.isfinite(a) & np.isfinite(b)
    return np.corrcoef(a[both], b[both])[0, 1]


def rank_correlation(a, b):
    """Spearman correlation over the entries that both have (tied values are not averaged)."""
    both = np.isfinite(a) & np.isfinite(b)
    return np.corrcoef(a[both].argsort().argsort(), b[both].argsort().argsort())[0, 1]


def print_row(name, duration, rate):
    """One line of the table: durations in ms, rates per second."""
    r = correlation(duration, rate)
    share = duration / 1000 * rate
    print(f"{name:<22}{np.isfinite(share).sum():>5}{r:>9.3f}{rank_correlation(duration, rate):>10.3f}"
          f"{np.nanmean(share):>9.3f} ± {np.nanstd(share):.3f}  ({np.nanmin(share):.3f}-{np.nanmax(share):.3f})"
          f"{1 - r ** 2:>10.1%}")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("meg_dir", nargs="?", default=os.path.join("meg_data", "threshold"))
    args = parser.parse_args()

    def load(name):
        return np.atleast_2d(np.loadtxt(os.path.join(args.meg_dir, f"real_data_{name}.txt")))     # recordings × regions
    duration, rate = load("burst_duration"), load("num_bursts")
    if duration.shape != rate.shape:
        raise SystemExit(f"The duration and rate files differ in size: {duration.shape} and {rate.shape}.")

    print(f"{'':<22}{'n':>5}{'r':>9}{'Spearman':>10}   duration × rate (range)       rate not explained")
    for k in range(len(duration)):
        print_row(f"recording {k + 1}", duration[k], rate[k])
    print_row("all together", duration.ravel(), rate.ravel())
    print_row("mean over recordings", np.nanmean(duration, axis=0), np.nanmean(rate, axis=0))

    share = duration / 1000 * rate
    if len(share) > 1:
        print("\nBetween recordings, r over the regions:")
        print(f"{'':<22}{'duration':>9}{'rate':>9}{'duration × rate':>18}")
        for a, b in itertools.combinations(range(len(share)), 2):
            print(f"{f'{a + 1} and {b + 1}':<22}{correlation(duration[a], duration[b]):>9.2f}"
                  f"{correlation(rate[a], rate[b]):>9.2f}{correlation(share[a], share[b]):>18.2f}")


if __name__ == "__main__":
    main()
