#!/usr/bin/env python3
"""Resting MEG of Parkinson's patients (Düsseldorf) to 78 AAL regions with their STN, OFF and ON medication.

Usage: bfit dusseldorf_meg PATIENT ... | all [--redo]

  bfit dusseldorf_meg 2IU8mi          one patient: about 3.2 GB of download, nothing of it kept
  bfit bg dusseldorf_meg all          the 19 patients that have what it needs (about 61 GB)

The recordings are open (OpenNeuro ds004998, CC0; cite Rassoulou et al. 2024, Scientific Data 11:889). They are 306-channel
Elekta MEG at 2000 Hz with the STN recorded at the same time, one day after the electrodes were put in. Only the rest is
downloaded, straight from the middle of the files, and it is brought down to 500 Hz as it comes in.
A patient that is done is skipped, so the same command carries on after a stop. Options:
  --redo            make patients again that are already there
  --out DIR         where the results go (default meg_data/dusseldorf)
  --regularisation  share of the covariance's largest eigenvalue added to its diagonal (default 0.05)

Needs numpy, scipy and mne (python3 -m pip install mne).

It writes, all at 250 Hz:
  off/ and on/      one file per patient: VEf_b_1_48 (78 regions x time, 1-48 Hz, orthogonalised, "nottingham" region order), stn
                    (neighbouring contacts of the electrodes x time, 1-48 Hz, microvolts) at the same times, stn_names, and
                    stretch_starts, the samples (from 1) at which a new uncut stretch begins.
                      bfit compare_recordings meg_data/dusseldorf/off meg_data/dusseldorf/on --meg.sampling_rate=250
                      bfit subject_bursts meg_data/dusseldorf/off
  stn/              one file per hemisphere with STN and the precentral region of the same side, for
                      bfit basal_ganglia_fit meg_data/dusseldorf/stn
                    An electrode without a beta peak gets no file (as in bfit stn_recordings).
  recordings.csv    what was used of each recording

How: the recipe of the healthy recordings (scripts/shared/beamform_aal.py), with each patient's own head model and 4 mm grid. What differs:
  - gradiometers only
  - interference from the electrodes' cables is taken out with the time part of tSSS (Taulu & Simola 2006). Its space part
    would leave about 70 independent signals, too few to orthogonalise 78 regions
  - seconds the authors marked as bad, and those in which the MEG or the STN is over 3 times its usual size, are cut out with their
    neighbours. Stretches under 10 s are left out
  - every recording has its own beamformer, and each region has SD 1 in each recording: sizes can't be compared OFF against ON
The dataset has traps that are taken care of here: "run-2" is the end of run-1 again, the events of "split-01" go on into "split-02", and
one recording (hnetKS, MoveL ON) has no head position and is left out.
"""

import argparse
import csv
import http.client
import io
import os
import re
import struct
import sys
import tempfile
import time
import traceback
import urllib.parse
import urllib.request
import xml.etree.ElementTree as ElementTree
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

try:
    from scipy.io import loadmat, savemat
    from scipy.signal import firwin, oaconvolve, resample_poly
except ImportError:
    sys.exit("dusseldorf_meg needs scipy: sudo apt install python3-scipy  (or: python3 -m pip install scipy)")

PROJECT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(PROJECT / "scripts" / "shared"), str(PROJECT / "scripts" / "meg")]
import beamform_aal as aal  # noqa: E402
import stn_recordings as london  # noqa: E402

BUCKET = "https://s3.amazonaws.com/openneuro.org"
DATASET = "ds004998"
RAW_FS, SENSOR_FS, OUTPUT_FS = 2000, 500, 250
OUTPUT_BAND = (1, 48)
VARIABLE = "VEf_b_1_48"
MIN_REST_S = 60              # shorter rests are pauses between movements
MIN_STRETCH_S = 10
OUTLIER = 3                  # times the median SD of a second
PIECE_S = 5                  # for the covariance
PRECENTRAL = {"left": 13, "right": 52}               # rows from 0
STATES = {"MedOff": "off", "MedOn": "on"}
FIFF_BLOCK, FIFF_CHANNELS, FIFF_FIRST = 300, 200, 208


# ----------------------------------------------------------------------------
# Download
# ----------------------------------------------------------------------------

def get(url, headers=None, tries=6):
    """What is at an address. Connections do break in the middle of 60 GB, so it tries again."""
    for attempt in range(tries):
        try:
            with urllib.request.urlopen(urllib.request.Request(url, headers=headers or {}), timeout=60) as reply:
                return reply.read()
        except (OSError, http.client.HTTPException):     # a reply cut short is an HTTPException, not an OSError
            if attempt == tries - 1:
                raise
            time.sleep(2 ** attempt)


def fetch(key, first=None, last=None):
    """A file of the bucket, or its bytes first to last."""
    return get(f"{BUCKET}/{urllib.parse.quote(key)}", {} if first is None else {"Range": f"bytes={first}-{last}"})


def list_files(prefix):
    """{key: size} of everything in the bucket that starts with prefix."""
    sizes, more, space = {}, "", "{http://s3.amazonaws.com/doc/2006-03-01/}"
    while True:
        url = f"{BUCKET}?list-type=2&prefix={urllib.parse.quote(prefix)}{more}"
        page = ElementTree.fromstring(get(url))
        for item in page.iter(space + "Contents"):
            sizes[item.findtext(space + "Key")] = int(item.findtext(space + "Size"))
        token = page.findtext(space + "NextContinuationToken")
        if not token:
            return sizes
        more = f"&continuation-token={urllib.parse.quote(token, safe='')}"


def table(key):
    return list(csv.DictReader(io.StringIO(fetch(key).decode("utf-8-sig")), delimiter="\t"))


class FifPart:
    """One FIF file of raw data in the bucket. After the header it is equal blocks of 32-bit floats."""

    def __init__(self, key, size):
        self.key = key
        start = fetch(key, 0, min(size, 12_000_000) - 1)
        place, self.first_sample, block = 0, 0, None
        while place + 16 <= len(start):
            kind, form, length, after = struct.unpack(">iiii", start[place:place + 16])
            if kind == FIFF_BLOCK:
                block = place
                break
            if kind == FIFF_CHANNELS:
                self.n_channels = struct.unpack(">i", start[place + 16:place + 20])[0]
            elif kind == FIFF_FIRST:
                self.first_sample = struct.unpack(">i", start[place + 16:place + 20])[0]
            if after < 0:
                break
            place = place + 16 + length if after == 0 else after
        if block is None or form != 4:
            raise ValueError(f"{key} is not laid out as expected")
        self.header, self.data_start, self.block_bytes = start[:block], block, length
        self.block_samples = length // (4 * self.n_channels)
        self.n_blocks = (size - block) // (length + 16)

    def blocks(self, first, count):
        step = self.block_bytes + 16
        raw = fetch(self.key, self.data_start + first * step, self.data_start + (first + count) * step - 1)
        parts = []
        for k in range(count):
            head = struct.unpack(">iii", raw[k * step:k * step + 12])
            if head != (FIFF_BLOCK, 4, self.block_bytes):
                raise ValueError(f"block {first + k} of {self.key} is not laid out as expected")
            parts.append(np.frombuffer(raw, ">f4", self.block_bytes // 4, k * step + 16).reshape(-1, self.n_channels))
        return np.concatenate(parts).astype(np.float32)


def read_rest(parts, start_s, stop_s, at_once=8):
    """Channels x time at SENSOR_FS from start_s to stop_s of a recording made of one or more files."""
    size = parts[0].block_samples
    for one, following in zip(parts, parts[1:]):
        if following.first_sample != one.first_sample + one.n_blocks * size:
            raise ValueError(f"{following.key} does not carry on where the file before it ends")
    first, last = int(start_s * RAW_FS) // size, int(np.ceil(stop_s * RAW_FS / size))
    jobs, offset = [], 0
    for part in parts:
        a, b = max(first - offset, 0), min(last - offset, part.n_blocks)
        jobs += [(part, k, min(at_once, b - k)) for k in range(a, b, at_once)]
        offset += part.n_blocks
    ratio = RAW_FS // SENSOR_FS
    low_pass = firwin(401, 200, fs=RAW_FS)[:, None]
    result, before, done = [], None, 0
    with ThreadPoolExecutor(4) as pool:
        for block in pool.map(lambda job: job[0].blocks(*job[1:]), jobs):
            if before is None:                        # the first sample again and again, so the filter starts quietly
                before = np.repeat(block[:1], len(low_pass) // 2, axis=0)
            block = np.concatenate([before, block])
            before = block[-(len(low_pass) - 1):]
            if len(block) < len(low_pass):
                continue
            smooth = oaconvolve(block, low_pass, mode="valid", axes=0)
            result.append(smooth[(-done) % ratio::ratio].astype(np.float32))
            done += len(smooth)
    return np.concatenate(result).T, first * size / RAW_FS


# ----------------------------------------------------------------------------
# What there is of a patient
# ----------------------------------------------------------------------------

def recordings_of(files):
    """The recordings with rest in them: [{name, state, parts, events, channels}]. Only run-1: run-2 is its end again."""
    found = []
    for key in sorted(files):
        match = re.search(r"(sub-\w+_ses-PeriOp_task-(\w+)_acq-(MedOff|MedOn)_run-1)(_split-01)?_meg\.fif$", key)
        if not match:
            continue
        base = key[:match.start(1)] + match.group(1)
        parts = [key] + sorted(other for other in files if match.group(4) and other.startswith(base + "_split-")
                               and other.endswith("_meg.fif") and other != key)
        found.append(dict(name=f"{match.group(2)}_{match.group(3)}", state=STATES[match.group(3)], parts=parts,
                          events=base + (match.group(4) or "") + "_events.tsv", channels=base + "_channels.tsv"))
    return found


def rests_and_bad(events):
    """(start, stop) in seconds of the long rests, and of what the authors marked as bad (they misspelt it once)."""
    spans = [(row["trial_type"].strip().lower(), float(row["onset"]), float(row["onset"]) + float(row["duration"])) for row in events]
    rests = [(a, b) for kind, a, b in spans if kind == "rest" and b - a >= MIN_REST_S]
    return rests, [(a, b) for kind, a, b in spans if kind.startswith("bad")]


def contact_pairs(montage):
    """{(side, "01"): (channel, channel)} of neighbouring contacts."""
    pairs = {}
    for side in ("left", "right"):
        contacts = {int(row[f"{side}_contacts_new"].rsplit("-", 1)[1]): row[f"{side}_contacts_old"] for row in montage}
        for k in sorted(contacts):
            if k + 1 in contacts:
                pairs[side, f"{k}{k + 1}"] = (contacts[k], contacts[k + 1])
    return pairs


def load_struct(key, name):
    return loadmat(io.BytesIO(fetch(key)), variable_names=[name], squeeze_me=True, struct_as_record=False)[name]


def read_anatomy(folder, patient):
    """Points on the inside of the skull and the 4 mm grid warped from MNI space to this patient (m, head coordinates)."""
    metres = {"m": 1.0, "cm": 0.01, "mm": 0.001}
    head = load_struct(f"{folder}/headmodel/sub-{patient}_ses-PeriOp_headmodel.mat", "hdm")
    grid = load_struct(f"{folder}/sourcemodel/sub-{patient}_ses-PeriOp_sourcemodel.mat", "grid")
    if tuple(grid.dim) != (38, 48, 41):
        raise ValueError(f"the grid is {tuple(grid.dim)}, not 38 x 48 x 41")
    return np.asarray(head.bnd.pos, float) * metres[head.unit], np.asarray(grid.pos, float) * metres[grid.unit]


# ----------------------------------------------------------------------------
# One stretch of rest
# ----------------------------------------------------------------------------

def make_raw(header, data, bad_channels):
    """MNE's recording of `data` with the sensors described by the header of the FIF file."""
    import mne
    with tempfile.TemporaryDirectory() as folder:
        path = Path(folder) / "header_raw.fif"
        # one block of data, so that MNE sees a recording
        n_channels = len(data)
        path.write_bytes(header + struct.pack(">iiii", FIFF_BLOCK, 4, 4 * n_channels, 0) + bytes(4 * n_channels))
        original = mne.io.read_raw_fif(path, allow_maxshield="yes", verbose="error").info
    if original["sfreq"] != RAW_FS:
        raise ValueError(f"recorded at {original['sfreq']} Hz, not {RAW_FS}")
    info = mne.create_info(original["ch_names"], SENSOR_FS, original.get_channel_types())
    with info._unlock():
        info["chs"] = [channel.copy() for channel in original["chs"]]
        info["dev_head_t"], info["dig"] = original["dev_head_t"], original["dig"]
    info["bads"] = sorted(set(original["bads"]) | set(bad_channels))
    sizes = np.array([channel["cal"] * channel["range"] for channel in original["chs"]])
    return mne.io.RawArray(data * sizes[:, None], info, verbose="error")


def remove_cable_interference(raw):
    """The time part of tSSS: signals that look the same inside and outside the helmet's shell are taken out."""
    import mne
    bads = raw.info["bads"]
    cleaned = mne.preprocessing.maxwell_filter(raw, st_duration=10.0, st_correlation=0.98, st_only=True, origin=(0.0, 0.0, 0.04),
                                               coord_frame="head", ignore_ref=True, verbose="error")
    cleaned.info["bads"] = bads
    return cleaned


def gradiometers(raw):
    """Data in units of 5 fT/cm, and the sensors as beamform_aal wants them (head coordinates)."""
    import mne
    from mne.forward._make_forward import _create_meg_coils
    unit = 5e-13
    picks = mne.pick_types(raw.info, meg="grad")
    coils = _create_meg_coils([raw.info["chs"][k] for k in picks], "normal", raw.info["dev_head_t"])
    owner = np.repeat(np.arange(len(coils)), [len(coil["w"]) for coil in coils])
    weights = np.zeros((len(coils), len(owner)))
    weights[owner, np.arange(len(owner))] = np.concatenate([coil["w"] for coil in coils]) / unit
    data = raw.get_data(picks) / unit
    return data - data.mean(axis=1, keepdims=True), dict(
        coil_positions=np.concatenate([coil["rmag"] for coil in coils]),
        coil_directions=np.concatenate([coil["cosmag"] for coil in coils]), coil_weights=weights)


def loud_seconds(signals, fs):
    """For each second, whether the signals (channels x time, 1-48 Hz) are far larger than usual, or a neighbour is."""
    n = signals.shape[1] // fs
    size = signals[:, :n * fs].reshape(len(signals), n, fs).std(axis=2)
    return np.median(size / np.median(size, axis=1, keepdims=True), axis=0) > OUTLIER


def good_stretches(loud, bad_spans, fs):
    """(first, last + 1) sample of the stretches of at least MIN_STRETCH_S without a loud or a marked second."""
    bad = loud.copy()
    for a, b in bad_spans:
        bad[max(0, int(np.floor(a))):max(0, int(np.ceil(b)))] = True
    bad = bad | np.append(bad[1:], False) | np.insert(bad[:-1], 0, False)
    edges = np.flatnonzero(np.diff(np.r_[1, bad.astype(int), 1]))
    return [(a * fs, b * fs) for a, b in zip(edges[::2], edges[1::2]) if b - a >= MIN_STRETCH_S]


def process_rest(raw, pairs, bad_spans, surface, grid, regularisation, clean=remove_cable_interference):
    """Regions and STN of one stretch of rest, as a list of uncut stretches (regions, precentral, stn at OUTPUT_FS), and a summary."""
    names = raw.info["ch_names"]
    volts = raw.get_data()
    stn = np.array([volts[names.index(a)] - volts[names.index(b)] for a, b in pairs.values()]) * 1e6
    del volts
    data, sensors = gradiometers(clean(raw))
    loud = loud_seconds(aal.band_pass(data, SENSOR_FS, *OUTPUT_BAND), SENSOR_FS)
    loud |= loud_seconds(aal.band_pass(stn, SENSOR_FS, *OUTPUT_BAND), SENSOR_FS)
    stretches = good_stretches(loud, bad_spans, SENSOR_FS)
    if not stretches:
        return [], None

    length = PIECE_S * SENSOR_FS
    pieces = np.stack([data[:, k:k + length] for a, b in stretches for k in range(a, b - length + 1, length)])
    index, regions = aal.aal_voxels()
    voxels = grid[index]
    in_use = np.isfinite(voxels).all(axis=1)
    weights = aal.beamform_to_regions(aal.covariance(pieces, SENSOR_FS), sensors, surface, voxels[in_use], regions[in_use],
                                      regularisation)
    del pieces

    def output(signal):
        half = resample_poly(signal, 1, SENSOR_FS // OUTPUT_FS, axis=-1)
        return half, aal.band_pass(half - half.mean(axis=1, keepdims=True), OUTPUT_FS, *OUTPUT_BAND)
    plain, filtered, stn_parts = [], [], []
    for a, b in stretches:
        wide, narrow = output(weights @ data[:, a:b])
        plain.append(wide)
        filtered.append(narrow)
        stn_parts.append(output(stn[:, a:b]))
    # equal sizes first: otherwise the orthogonalisation gives up the regions with small signals
    joined = np.concatenate(filtered, axis=1)
    size = joined.std(axis=1, keepdims=True)
    joined /= size
    result = aal.symmetric_orthogonalise(joined)
    result /= result.std(axis=1, keepdims=True)
    kept = np.array([np.corrcoef(a, b)[0, 1] for a, b in zip(joined, result)])
    cuts = np.cumsum([part.shape[1] for part in filtered])[:-1]
    found = [dict(regions=part, precentral=(wide / size)[list(PRECENTRAL.values())], stn=stn_narrow, stn_wide=stn_wide)
             for part, wide, (stn_wide, stn_narrow) in zip(np.split(result, cuts, axis=1), plain, stn_parts)]
    return found, dict(seconds_used=round(result.shape[1] / OUTPUT_FS), stretches=len(stretches), sensors=len(data),
                       kept_median=round(float(np.median(kept)), 2))


# ----------------------------------------------------------------------------
# One patient
# ----------------------------------------------------------------------------

def save_atomically(path, contents):
    """Written under another name first, so a stopped run never leaves half a file behind."""
    path.parent.mkdir(parents=True, exist_ok=True)
    unfinished = path.with_suffix(".partial")
    with open(unfinished, "wb") as file:
        savemat(file, contents)
    os.replace(unfinished, path)


def with_gaps(signals):
    """The signals end to end with a NaN between them, which basal_ganglia_fit reads as a gap."""
    return np.concatenate([np.append(signal, np.nan) for signal in signals])[:-1]


def save_hemispheres(patient, stretches, pairs, folder):
    """One file per electrode with a beta peak: its best pair of contacts and the precentral region of that side."""
    lines = []
    for row, side in enumerate(PRECENTRAL):
        # the pair whose beta peak stands out most, on average over OFF and ON, as in stn_recordings.py
        numbers = [k for k, (pair_side, _) in enumerate(pairs) if pair_side == side]
        signals = {state: {k: with_gaps([part["stn_wide"][k] for part in parts]) for k in numbers} for state, parts in stretches.items()}
        peaks = {k: np.mean([london.beta(signals[state][k], OUTPUT_FS)[1] for state in signals]) for k in numbers}
        best = max(peaks, key=peaks.get)
        path = folder / f"{patient}_{side}.mat"
        used = peaks[best] >= london.MIN_PEAK
        lines.append(f"{side} STN contacts {list(pairs)[best][1]}, beta peak {peaks[best]:.1f}" + ("" if used else ", left out"))
        if used:
            cortex = {state: with_gaps([part["precentral"][row] for part in parts]) for state, parts in stretches.items()}
            save_atomically(path, {"stn_on": signals["on"][best], "stn_off": signals["off"][best], "ctx_on": cortex["on"],
                                   "ctx_off": cortex["off"], "fs": float(OUTPUT_FS), "contacts": list(pairs)[best][1]})
        else:
            path.unlink(missing_ok=True)
    print("  " + "; ".join(lines), flush=True)


def save_rows(path, rows):
    """Add rows to recordings.csv, replacing the ones of the same patient."""
    old = []
    if path.exists():
        with open(path, newline="") as file:
            old = [row for row in csv.DictReader(file) if row["patient"] != rows[0]["patient"]]
    with open(path, "w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(sorted(old + rows, key=lambda row: row["patient"]))


def process_patient(patient, args):
    outputs = {state: args.out / state / f"{patient}_{VARIABLE}.mat" for state in STATES.values()}
    if all(path.exists() for path in outputs.values()) and not args.redo:
        print("  already done")
        return
    folder = f"{DATASET}/sub-{patient}/ses-PeriOp"
    files = list_files(folder + "/")
    if not files:
        raise ValueError("no such patient in the dataset")
    if not any(key.endswith("_sourcemodel.mat") for key in files):
        raise ValueError("the dataset has no source model of this patient")
    surface, grid = read_anatomy(folder, patient)
    pairs = contact_pairs(table(f"{folder}/montage/sub-{patient}_ses-PeriOp_montage.tsv"))
    stretches, rows = {state: [] for state in outputs}, []
    for recording in recordings_of(files):
        rests, bad = rests_and_bad(table(recording["events"]))
        if not rests:
            continue
        bad_channels = [row["name"] for row in table(recording["channels"]) if row["type"].startswith("MEG") and row["status"] == "bad"]
        parts = [FifPart(key, files[key]) for key in recording["parts"]]
        for start, stop in rests:
            began = time.time()
            data, start = read_rest(parts, start, stop)
            loaded = time.time()
            raw = make_raw(parts[0].header, data, bad_channels)
            if raw.info["dev_head_t"] is None:
                print(f"  {recording['name']}: left out, the position of the head was not measured")
                break
            found, info = process_rest(raw, pairs, [(a - start, b - start) for a, b in bad], surface, grid, args.regularisation)
            if info is None:
                print(f"  {recording['name']} from {start:.0f} s: nothing usable")
                continue
            stretches[recording["state"]] += found
            rows.append(dict(patient=patient, state=recording["state"], recording=recording["name"], start_s=round(start),
                             seconds=round(data.shape[1] / SENSOR_FS), **info))
            print(f"  {recording['name']} from {start:.0f} s: {info['seconds_used']} of {rows[-1]['seconds']} s used in "
                  f"{info['stretches']} stretches, {info['sensors']} sensors, regions keep {info['kept_median']} after orthogonalisation "
                  f"({loaded - began:.0f} s download, {time.time() - loaded:.0f} s computing)", flush=True)
    if not all(stretches.values()):
        raise ValueError("no usable rest in one of the two states")

    save_hemispheres(patient, stretches, pairs, args.out / "stn")
    names = np.array([f"{side}_{contacts}" for side, contacts in pairs], dtype=object)
    for state, parts in stretches.items():
        lengths = [part["regions"].shape[1] for part in parts]
        save_atomically(outputs[state], {
            VARIABLE: np.concatenate([part["regions"] for part in parts], axis=1).astype(np.float32),
            "stn": np.concatenate([part["stn"] for part in parts], axis=1).astype(np.float32), "stn_names": names,
            "sampling_rate": float(OUTPUT_FS), "stretch_starts": np.r_[0, np.cumsum(lengths)[:-1]] + 1})
    save_rows(args.out / "recordings.csv", rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("patients", nargs="+", metavar="PATIENT")
    parser.add_argument("--redo", action="store_true")
    parser.add_argument("--out", type=Path, default=Path("meg_data/dusseldorf"))
    parser.add_argument("--regularisation", type=float, default=0.05)
    args = parser.parse_args()
    try:
        import mne  # noqa: F401
    except ImportError:
        sys.exit("dusseldorf_meg needs mne: python3 -m pip install mne")
    args.out = (PROJECT / args.out.expanduser()).resolve()
    patients = [patient.removeprefix("sub-") for patient in args.patients]
    if patients == ["all"]:
        patients = sorted({match.group(1) for key in list_files(f"{DATASET}/sub-")
                           if (match := re.search(r"sub-(\w+)_ses-PeriOp_sourcemodel\.mat$", key))})

    print(f"Results in {args.out}")
    failed = {}
    for k, patient in enumerate(patients, start=1):
        print(f"{patient} ({k} of {len(patients)})", flush=True)
        try:
            process_patient(patient, args)
        except Exception as error:                       # a bad patient must not cost the others
            traceback.print_exc()
            failed[patient] = error
    print(f"\n{len(patients) - len(failed)} of {len(patients)} patients done")
    for patient, error in failed.items():
        print(f"  {patient}: {error}")
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()
