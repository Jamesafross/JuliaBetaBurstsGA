#!/usr/bin/env python3
"""HCP Young Adult resting MEG to 78 AAL regions, in the format of the recordings in meg_data/raw_data.

Usage: bfit hcp_meg SUBJECT ... | all [--download] [--delete-raw] [--redo]

  bfit hcp_meg 105923                 the runs of one person that are already downloaded
  bfit hcp_meg 105923 --download      download what it needs first (about 0.8 GB a person)
  bfit hcp_meg all --download         everybody in hcp_meg_subjects.txt (one subject number per line)

Needs numpy and scipy, and the `aws` command for --download. Runs that are done are skipped, so the same
command carries on after a stop. Options:
  --download        get missing files from s3://hcp-openaccess with your own aws settings
  --delete-raw      delete a person's rmegpreproc files once all their runs are done
  --redo            make runs again that are already there
  --hcp-dir DIR     where the HCP files are (default: hcp_meg here, or in your home folder)
  --subjects FILE   the list for `all` (default: hcp_meg_subjects.txt here, or next to the HCP folder)
  --out DIR         where the results go (default meg_data/hcp)
  --regularisation  share of the covariance's largest eigenvalue added to its diagonal (default 0.05)

It reads *-Restin_rmegpreproc.mat (sensor data the HCP cleaned), *_baddata_badsegments.txt (what was cut
out) and, from the anatomy folder, the head model and the 4 mm source model. It writes one file per run, SUBJECT_RUN_VEf_b_1_48.mat, with
VEf_b_1_48 (78 regions x time, 600 Hz, 1-48 Hz, orthogonalised; "nottingham" region order), so
every script that takes a folder of recordings can read meg_data/hcp. Also in the file:
stretch_starts, the samples (from 1) at which a new uncut stretch begins, and
kept_by_orthogonalisation, the correlation of each region's signal with itself before that step (low:
most of what the beamformer gave for it was shared with other regions). runs.csv has a row per run.

How: the recipe of the existing recordings, see scripts/shared/beamform_aal.py. The HCP cut the runs into
2 s pieces, took each piece's mean off and dropped the ones with artefacts. Bursts must not end at
every cut, so pieces that followed each other are joined again: the lost difference in level and the 20 ms around
the cut are estimated from the 80 ms on either side. Which pieces followed each other comes from the file's
processing history or the HCP's list of bad segments. Where pieces were dropped, the stretches are
filtered separately and put end to end; stretches under 10 s are left out.
"""

import argparse
import csv
import os
import re
import subprocess
import sys
import traceback
from pathlib import Path

import numpy as np

try:
    from scipy.interpolate import CubicSpline
    from scipy.io import loadmat, savemat
except ImportError:
    sys.exit("hcp_meg needs scipy: sudo apt install python3-scipy  (or: python3 -m pip install scipy)")

PROJECT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT / "scripts" / "shared"))
import beamform_aal as aal  # noqa: E402

BUCKET = "s3://hcp-openaccess/HCP_1200"
OUTPUT_FS = 600.0
OUTPUT_BAND = (1, 48)
VARIABLE = "VEf_b_1_48"
PIECE_S = 2.0            # the HCP's pieces, floor(2 s x original rate) samples long
RESAMPLED_BY = 4         # the HCP kept every 4th sample (2034.5 to 508.6 Hz)
END_SAMPLES = 5          # at each end of a piece, spoilt by the HCP's resampling
LINE_HZ = (60, 120)
JOIN_SAMPLES = 40        # on either side of a cut, used to join it
MIN_STRETCH_S = 10
METRES = {"m": 1.0, "dm": 0.1, "cm": 0.01, "mm": 0.001}


# ----------------------------------------------------------------------------
# Reading the HCP's files (FieldTrip structures)
# ----------------------------------------------------------------------------

def load(path, name):
    try:
        return loadmat(path, variable_names=[name], squeeze_me=True, struct_as_record=False)[name]
    except NotImplementedError:
        raise ValueError(f"{path.name} is a MATLAB v7.3 file, which this script cannot read") from None


def field(struct, *names):
    """The first of these fields that is there (FieldTrip renamed some over the years)."""
    for name in names:
        if hasattr(struct, name):
            return getattr(struct, name)
    raise ValueError(f"no {' or '.join(names)} in the file; it has {', '.join(struct._fieldnames)}")


def in_metres(struct, positions):
    unit = getattr(struct, "unit", None)
    if unit not in METRES:                                  # not given: a head is about 0.2 m across
        size = np.nanmax(np.ptp(positions, axis=0))
        unit = min(METRES, key=lambda u: abs(np.log(size * METRES[u] / 0.2)))
    return np.asarray(positions, float) * METRES[unit]


def read_run(path):
    """Sensor data (pieces x sensors x time), its rate, and the sensors as beamform_aal wants them."""
    data = load(path, "data")
    labels = [str(label) for label in np.atleast_1d(data.label)]
    meg = [k for k, label in enumerate(labels) if re.fullmatch(r"A\d+", label)]
    if len(meg) < 100:
        raise ValueError(f"only {len(meg)} MEG channels (A1, A2, ...) in {path.name}")
    pieces = [np.asarray(piece, float)[meg] for piece in data.trial]
    if len({piece.shape for piece in pieces}) != 1:
        raise ValueError("the pieces are not all equally long")
    grad = data.grad
    sensor_labels = [str(label) for label in grad.label]
    rows = [sensor_labels.index(labels[k]) for k in meg]
    weights = grad.tra.toarray() if hasattr(grad.tra, "toarray") else np.asarray(grad.tra, float)
    positions = field(grad, "coilpos", "pnt")
    sensors = dict(coil_positions=in_metres(grad, positions),
                   coil_directions=np.asarray(field(grad, "coilori", "ori"), float), coil_weights=weights[rows])
    return np.stack(pieces), float(data.fsample), sensors, starts_in_history(getattr(data, "cfg", None), len(pieces))


def starts_in_history(cfg, n_pieces, depth=0):
    """First sample of each piece in the uncut recording, if the file's processing history has it.
    The step that dropped the bad pieces lists the ones it kept in a table called trl."""
    if depth > 40 or cfg is None:
        return None
    if isinstance(cfg, np.ndarray) and cfg.dtype == object:
        children = list(cfg.flat)
    elif hasattr(cfg, "_fieldnames"):
        table = getattr(cfg, "trl", None)
        if isinstance(table, np.ndarray) and table.ndim == 2 and table.shape[0] == n_pieces and table.shape[1] >= 3:
            starts = table[:, 0].astype(float)
            if np.all(np.diff(starts) > 0):
                return starts
        children = [getattr(cfg, name) for name in cfg._fieldnames if name == "previous"]
    else:
        return None
    for child in children:
        starts = starts_in_history(child, n_pieces, depth + 1)
        if starts is not None:
            return starts
    return None


def starts_from_bad_segments(path, n_pieces, length):
    """The same from the HCP's list of bad segments (first and last sample): it cut the run into pieces of
    `length` samples from sample 1 on and dropped every piece that touches a bad segment."""
    table = re.search(r"badsegment\.all\s*=\s*\[(.*?)\]", path.read_text(), re.S)
    if table is None:
        raise ValueError(f"no badsegment.all in {path.name}")
    bad = np.array(re.findall(r"\d+(?:\.\d+)?(?:[eE]\+?\d+)?", table.group(1)), float).reshape(-1, 2)
    starts, start = [], 1.0
    while len(starts) < n_pieces:
        if not np.any((bad[:, 0] <= start + length - 1) & (bad[:, 1] >= start)):
            starts.append(start)
        start += length
    return np.array(starts)


def piece_starts(run_path, in_history, n_pieces, length):
    """First sample of each piece in the uncut run, and where that was found."""
    listed = sorted(run_path.parents[1].rglob(run_path.name.replace("rmegpreproc.mat", "baddata_badsegments.txt")))
    from_list = starts_from_bad_segments(listed[0], n_pieces, length) if listed else None
    if in_history is None and from_list is None:
        raise FileNotFoundError("nothing says which 2 s pieces followed each other: get the HCP's list of bad "
                                "segments with --download")
    if in_history is None:
        return from_list, "the list of bad segments"
    if from_list is None:
        return in_history, "the file's history"
    same = np.array_equal(np.diff(in_history), np.diff(from_list))
    return in_history, "the file's history; the list of bad segments " + ("agrees" if same else "DISAGREES")


def read_anatomy(folder, subject):
    """Points on the surface of the brain, and the 4 mm grid warped from MNI space to this person (m)."""
    headmodel = load(find_file(folder, f"{subject}_MEG_anatomy_headmodel.mat"), "headmodel")
    boundary = field(headmodel, "bnd")
    surface = in_metres(headmodel, field(boundary, "pnt", "pos"))
    source = load(find_file(folder, f"{subject}_MEG_anatomy_sourcemodel_3d4mm.mat"), "sourcemodel3d")
    grid = in_metres(source, source.pos)
    expected = (38, 48, 41)
    if tuple(np.atleast_1d(field(source, "dim"))) != expected or len(grid) != np.prod(expected):
        raise ValueError(f"the 4 mm source model has another grid than {expected}")
    return surface, grid


def find_file(folder, name):
    found = sorted(folder.rglob(name))
    if not found:
        raise FileNotFoundError(f"no {name} in {folder} (get it with --download)")
    return found[0]


# ----------------------------------------------------------------------------
# Joining the 2 s pieces
# ----------------------------------------------------------------------------

class Joiner:
    """Joins pieces that followed each other, treating the signals as Gaussian with the autocorrelation
    they have inside the pieces. Times are in samples of the pieces."""

    def __init__(self, pieces, piece_length, fs):
        n_times = pieces.shape[2]
        self.piece_length = piece_length                 # from one piece's start to the next's (1017.25)
        self.kept = np.arange(END_SAMPLES, n_times - END_SAMPLES)
        before = self.kept[-JOIN_SAMPLES:].astype(float)
        after = self.kept[:JOIN_SAMPLES] + piece_length
        self.gap = np.linspace(before[-1], after[0], int(round(after[0] - before[-1])) + 1)[1:-1]

        correlation = self._autocorrelation(pieces[:, :, self.kept])
        def cov(a, b):
            return correlation(np.abs(np.subtract.outer(a, b)))
        times = np.r_[before, after]
        is_after = np.r_[np.zeros(JOIN_SAMPLES), np.ones(JOIN_SAMPLES)]
        same_piece = np.equal.outer(is_after, is_after)
        level = 100.0                                    # nothing is known about a piece's level
        # the HCP's 60 and 120 Hz filters started anew in each piece, so what they leave at its ends does not carry on
        lag = np.subtract.outer(times, times) / fs
        own = sum(np.cos(2 * np.pi * line * lag) for line in LINE_HZ) * same_piece + 1e-5 * np.eye(len(times))
        together = cov(times, times) + level + own
        together = together + level * np.outer(is_after, is_after)
        inverse = np.linalg.inv(together)
        self.step = level * is_after @ inverse                             # level after minus level before
        self.fill = (cov(self.gap, times) + level) @ inverse               # the signal in the gap

    @staticmethod
    def _autocorrelation(pieces):
        """Mean over regions and pieces, as a function of the lag in samples."""
        lags = np.arange(3 * JOIN_SAMPLES)
        scaled = pieces - pieces.mean(axis=2, keepdims=True)
        scaled = scaled / np.sqrt(np.mean(scaled ** 2, axis=(0, 2), keepdims=True))
        n = scaled.shape[2]
        spectrum = np.zeros(n + 1)
        for piece in scaled:
            spectrum += np.mean(np.abs(np.fft.rfft(piece, 2 * n, axis=1)) ** 2, axis=0)
        values = np.fft.irfft(spectrum / len(scaled))[lags] / (n - lags)
        return CubicSpline(lags, values)

    def _around(self, first, second):
        return np.concatenate([first[:, self.kept[-JOIN_SAMPLES:]], second[:, self.kept[:JOIN_SAMPLES]]], axis=1)

    def join(self, pieces, fs, new_fs):
        """Pieces that followed each other (list of regions x time) as one signal at `new_fs`."""
        times, values = [], []
        level = np.zeros(len(pieces[0]))
        for k, piece in enumerate(pieces):
            if k > 0:
                around = self._around(pieces[k - 1], piece)
                times.append(self.gap + (k - 1) * self.piece_length)
                values.append(around @ self.fill.T - level[:, None])
                level = level + around @ self.step
            times.append(self.kept + k * self.piece_length)
            values.append(piece[:, self.kept] - level[:, None])
        times = np.concatenate(times) / fs
        grid = np.arange(np.ceil(times[0] * new_fs), np.floor(times[-1] * new_fs) + 1) / new_fs
        return CubicSpline(times, np.concatenate(values, axis=1), axis=1)(grid)


def find_stretches(follows):
    """Lists of consecutive pieces, given whether each piece but the first follows the one before."""
    stretches = [[0]]
    for k, follow in enumerate(follows, start=1):
        if follow:
            stretches[-1].append(k)
        else:
            stretches.append([k])
    return stretches


# ----------------------------------------------------------------------------
# One run
# ----------------------------------------------------------------------------

def process_run(run_path, surface, grid, out_path, regularisation):
    pieces, fs, sensors, in_history = read_run(run_path)
    n_pieces, n_sensors, n_times = pieces.shape
    original_length = np.floor(PIECE_S * fs * RESAMPLED_BY)
    piece_length = original_length / RESAMPLED_BY
    if n_times != np.ceil(piece_length):
        raise ValueError(f"pieces of {n_times} samples at {fs} Hz; expected {np.ceil(piece_length):.0f}")
    starts, source = piece_starts(run_path, in_history, n_pieces, original_length)

    index, regions = aal.aal_voxels()
    voxels = grid[index]
    in_use = np.isfinite(voxels).all(axis=1)
    middle = surface.mean(axis=0)
    sensor_coils = np.abs(sensors["coil_weights"]).argmax(axis=1)
    distance = np.linalg.norm(sensors["coil_positions"][sensor_coils] - middle, axis=1)
    if not (0.07 < np.median(distance) < 0.2 and np.linalg.norm(voxels[in_use].mean(axis=0) - middle) < 0.04):
        raise ValueError("the sensors, head model and source model are not in the same place: check their units")

    cov = aal.covariance(pieces, fs)
    to_regions = aal.beamform_to_regions(cov, sensors, surface, voxels[in_use], regions[in_use], regularisation)
    signals = np.einsum("rs,pst->prt", to_regions, pieces, optimize=True)
    del pieces

    joiner = Joiner(signals, piece_length, fs)
    stretches = find_stretches(np.abs(np.diff(starts) - original_length) < 1)
    long_enough = [s for s in stretches if len(s) * PIECE_S >= MIN_STRETCH_S]
    if not long_enough:
        raise ValueError(f"no uncut stretch of {MIN_STRETCH_S} s")

    parts = []
    for stretch in long_enough:
        joined = joiner.join([signals[k] for k in stretch], fs, OUTPUT_FS)
        parts.append(aal.band_pass(joined - joined.mean(axis=1, keepdims=True), OUTPUT_FS, *OUTPUT_BAND))
    # equal sizes first: otherwise the orthogonalisation gives up the regions with small signals
    before = np.concatenate(parts, axis=1)
    before /= before.std(axis=1, keepdims=True)
    result = aal.symmetric_orthogonalise(before)
    kept = np.array([np.corrcoef(a, b)[0, 1] for a, b in zip(before, result)])
    lengths = np.array([part.shape[1] for part in parts])

    # written under another name first, so a stopped run never leaves half a file behind
    out_path.parent.mkdir(parents=True, exist_ok=True)
    unfinished = out_path.with_suffix(".partial")
    with open(unfinished, "wb") as file:
        savemat(file, {VARIABLE: result.astype(np.float32), "sampling_rate": OUTPUT_FS,
                       "kept_by_orthogonalisation": kept, "stretch_starts": np.r_[0, np.cumsum(lengths)[:-1]] + 1})
    os.replace(unfinished, out_path)
    info = dict(file=out_path.name, seconds=round(result.shape[1] / OUTPUT_FS, 1), sensors=n_sensors, pieces=n_pieces,
                pieces_used=sum(map(len, long_enough)), stretches=len(long_enough),
                longest_stretch_s=round(lengths.max() / OUTPUT_FS, 1), kept_median=round(float(np.median(kept)), 2))
    print(f"  {info['file']}: {info['seconds']:.0f} s in {info['stretches']} uncut stretches (longest "
          f"{info['longest_stretch_s']:.0f} s), {info['pieces_used']} of {n_pieces} pieces used, {n_sensors} sensors")
    print(f"    which pieces followed each other: from {source}")
    print(f"    correlation of a region's signal before and after orthogonalisation: median {info['kept_median']}",
          flush=True)
    return info


def save_info(path, rows):
    """Add rows to runs.csv, replacing the ones of the same files."""
    old = []
    if path.exists():
        with open(path, newline="") as file:
            old = [row for row in csv.DictReader(file) if row["file"] not in {new["file"] for new in rows}]
    with open(path, "w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(sorted(old + rows, key=lambda row: row["file"]))


# ----------------------------------------------------------------------------
# People
# ----------------------------------------------------------------------------

def download(subject, folder):
    """What the pipeline needs of one person. Files that are already complete are not downloaded again."""
    for source, target, wanted in (
            ("MEG/Restin/rmegpreproc", "rmegpreproc", ["*_rmegpreproc.mat"]),
            ("MEG/Restin/baddata", "baddata", ["*_baddata_badsegments.txt"]),
            ("MEG/anatomy", "anatomy", ["*_anatomy_headmodel.mat", "*_anatomy_sourcemodel_3d4mm.mat"])):
        command = ["aws", "s3", "sync", f"{BUCKET}/{subject}/{source}", str(folder / target), "--exclude", "*"]
        for pattern in wanted:
            command += ["--include", pattern]
        subprocess.run(command + ["--exclude", "*provenance/*", "--exclude", "*manual*", "--no-progress"], check=True)


def process_subject(subject, args):
    folder = args.hcp_dir / subject
    def outputs(paths):
        """run file => result file; the runs are called 3-Restin, 4-Restin and 5-Restin."""
        return {path: args.out / f"{subject}_{re.search(r'_(\d+)-Restin', path.name).group(1)}_{VARIABLE}.mat"
                for path in paths}
    def run_files():
        return sorted(folder.rglob(f"{subject}_MEG_*-Restin_rmegpreproc.mat"))

    finished = args.out / ".finished" / subject          # made when all runs of a person are done
    if finished.exists() and not args.redo:
        print("  already done")
        return
    if args.download:
        download(subject, folder)
    runs = outputs(run_files())
    if not runs:
        raise FileNotFoundError(f"no *-Restin_rmegpreproc.mat in {folder} (get them with --download)")
    surface, grid = read_anatomy(folder, subject)
    problems = []
    for run_path, out_path in runs.items():
        if out_path.exists() and not args.redo:
            print(f"  {out_path.name} is there already")
            continue
        try:
            save_info(args.out / "runs.csv", [process_run(run_path, surface, grid, out_path, args.regularisation)])
        except Exception as error:                       # a bad run must not cost the person's other runs
            traceback.print_exc()
            problems.append(f"{run_path.name}: {error}")
    if problems:
        raise RuntimeError("; ".join(problems))
    if args.download:                                    # only then are all of the person's runs here
        finished.parent.mkdir(parents=True, exist_ok=True)
        finished.touch()
    if args.delete_raw:
        for run_path in runs:
            run_path.unlink()


def first_existing(paths):
    return next((path for path in paths if path.exists()), paths[0])


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("subjects", nargs="+", metavar="SUBJECT")
    parser.add_argument("--download", action="store_true")
    parser.add_argument("--delete-raw", action="store_true")
    parser.add_argument("--redo", action="store_true")
    parser.add_argument("--hcp-dir", type=Path)
    parser.add_argument("--subjects", dest="subject_list", type=Path)
    parser.add_argument("--out", type=Path, default=PROJECT / "meg_data" / "hcp")
    parser.add_argument("--regularisation", type=float, default=0.05)
    args = parser.parse_args()

    # bfit goes to the project folder first; OLDPWD is where it was called
    places = [PROJECT, Path(os.environ.get("OLDPWD", PROJECT)), Path.home()]
    args.hcp_dir = (args.hcp_dir or first_existing([place / "hcp_meg" for place in places])).expanduser().resolve()
    args.out = args.out.expanduser().resolve()
    subjects = args.subjects
    if subjects == ["all"]:
        names = [args.subject_list] if args.subject_list else \
                [place / "hcp_meg_subjects.txt" for place in [*places, args.hcp_dir.parent, args.hcp_dir]]
        path = first_existing(names)
        if not path.exists():
            sys.exit(f"no list of subjects: {path}")
        subjects = path.read_text().split()
    wrong = [subject for subject in subjects if not re.fullmatch(r"\d{6}", subject)]
    if wrong:
        sys.exit(f"not an HCP subject number: {', '.join(wrong[:5])}")

    print(f"HCP files in {args.hcp_dir}, results in {args.out}")
    failed = {}
    for k, subject in enumerate(subjects, start=1):
        print(f"{subject} ({k} of {len(subjects)})", flush=True)
        try:
            process_subject(subject, args)
        except Exception as error:
            failed[subject] = error
            print(f"  FAILED: {error}", flush=True)
    print(f"\n{len(subjects) - len(failed)} of {len(subjects)} people done")
    for subject, error in failed.items():
        print(f"  {subject}: {error}")
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()
