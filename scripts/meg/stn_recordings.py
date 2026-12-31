#!/usr/bin/env python3
"""STN and motor cortex of Parkinson's patients, ON and OFF medication, ready for bfit basal_ganglia_fit.

  bfit stn_recordings [--out meg_data/stn_london] [--downloads FOLDER]

Downloads the open London recordings (7 patients, 0.4 GB; Litvak et al., doi:10.6084/m9.figshare.31254136) and takes the rest
block of each patient ON and OFF dopaminergic medication, about 3 minutes each. STN is recorded between neighbouring contacts of the
stimulation electrode. Motor cortex (M1) is a beamformer signal from the MEG on the same side. Everything is at 300 Hz.

What is done to them:
  - 5 s at each end are left out: every STN channel has a large filter transient there
  - seconds in which a signal's 1-48 Hz SD is over 3 times its median, and their neighbours, become gaps (NaN)
  - of the three contact pairs of an electrode, the one whose beta peak stands out most is kept: the highest power at 13-30 Hz over that
    at 8-11 and 33-40 Hz (geometric mean), on average over ON and OFF. (Choosing it by OFF alone would favour stronger beta OFF, and
    choosing the most power picks up movement artefacts.)
  - an electrode where no pair's peak reaches 2 has no beta rhythm to explain, and gets no file (--all keeps it)
  - M1 is left out (all NaN) where its size differs more than 3 times between ON and OFF: the beamformer failed in one of them

Saves one .mat file per hemisphere (stn_on, stn_off, ctx_on, ctx_off, fs), and channels.csv. If you publish with
them, cite Litvak et al. (2011), Brain 134:359, and the dataset.

Needs numpy and scipy.
"""
import argparse
import sys
import urllib.request
import zipfile
from pathlib import Path

import numpy as np

try:
    from scipy.io import loadmat, savemat
    from scipy.signal import butter, sosfiltfilt, welch
except ImportError:
    sys.exit("stn_recordings needs scipy: sudo apt install python3-scipy  (or: python3 -m pip install scipy)")

PROJECT = Path(__file__).resolve().parents[2]
FILES = {3: 61687474, 4: 61687471, 8: 61687477, 9: 61687480, 11: 61687486, 12: 61687489, 13: 61687483}   # patient: file at figshare
FS = 300
TRIM_S = 5
OUTLIER = 3          # times the median SD of a second
MIN_PEAK = 2         # beta peak over the frequencies around it
MAX_RATIO = 3        # of the size of M1 between ON and OFF
CONTACTS = ("01", "12", "23")


def download(patient, folder):
    path = folder / f"subj{patient}.zip"
    if not path.is_file():
        print(f"  downloading patient {patient} ...", flush=True)
        part = path.with_suffix(".part")
        urllib.request.urlretrieve(f"https://ndownloader.figshare.com/files/{FILES[patient]}", part)
        part.rename(path)
    return path


def rest_block(archive, patient, state):
    """The channels of the rest block of a patient in one state: {name: signal}."""
    names = [name for name in archive.namelist() if f"subj{patient}_{state}_R" in name and name.endswith(".mat")]
    names = [name for name in names if name.rsplit("_R", 1)[1][:-4].isdigit()]
    if len(names) != 1:
        raise ValueError(f"patient {patient} {state}: {len(names)} rest blocks, expected 1")
    with archive.open(names[0]) as file:
        data = loadmat(file, squeeze_me=True, struct_as_record=False)["data"]
    rate = 1 / np.mean(np.diff(data.time))
    if abs(rate - FS) > 0.1:
        raise ValueError(f"{names[0]} is at {rate:.1f} Hz, not {FS}")
    return {str(label): np.asarray(signal, float) for label, signal in zip(data.label, data.trial)}


def clean(signal):
    """The signal without its ends, with NaN in the seconds that stand out."""
    signal = signal[TRIM_S * FS:-TRIM_S * FS]
    signal = signal[: len(signal) // FS * FS] - np.mean(signal)
    size = band_pass(signal).reshape(-1, FS).std(axis=1)
    bad = size > OUTLIER * np.median(size)
    bad = bad | np.append(bad[1:], False) | np.insert(bad[:-1], 0, False)
    return np.where(np.repeat(bad, FS), np.nan, signal)


def band_pass(signal, fs=FS):
    return sosfiltfilt(butter(3, [1, 48], "band", fs=fs, output="sos"), signal)


def filtered(signal, fs=FS):
    """1-48 Hz, with the gaps left out."""
    good = np.isfinite(signal)
    edges = np.flatnonzero(np.diff(np.concatenate(([0], good.astype(int), [0]))))
    return [band_pass(signal[a:b], fs) for a, b in zip(edges[::2], edges[1::2])]


def beta(signal, fs=FS):
    """Beta power (13-30 Hz), and how far its peak stands out from the frequencies around it."""
    pieces = [piece for piece in filtered(signal, fs) if len(piece) >= 2 * fs]
    spectra = [welch(piece, fs, nperseg=2 * fs) for piece in pieces]
    f = spectra[0][0]
    power = np.average([p for _, p in spectra], axis=0, weights=[len(piece) for piece in pieces])
    in_beta = (f >= 13) & (f <= 30)
    around = np.sqrt(power[(f >= 8) & (f <= 11)].mean() * power[(f >= 33) & (f <= 40)].mean())
    return power[in_beta].sum(), power[in_beta].max() / around


def size_of(signal):
    return np.sqrt(np.mean(np.concatenate(filtered(signal)) ** 2))


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out", default="meg_data/stn_london", help="folder for the .mat files (default: %(default)s, in the project)")
    parser.add_argument("--downloads", help="folder for the downloaded files (default: OUT/downloads)")
    parser.add_argument("--all", action="store_true", help="also keep electrodes without a beta peak")
    options = parser.parse_args()
    out = PROJECT / Path(options.out).expanduser()
    downloads = Path(options.downloads).expanduser() if options.downloads else out / "downloads"
    out.mkdir(parents=True, exist_ok=True)
    downloads.mkdir(parents=True, exist_ok=True)

    rows = ["hemisphere,contacts,kept,stn_beta_peak,stn_beta_off_over_on,m1_size_off_over_on,m1_used,stn_good_s_on,stn_good_s_off"]
    n_kept = 0
    for patient in FILES:
        with zipfile.ZipFile(download(patient, downloads)) as archive:
            blocks = {state: {name: clean(signal) for name, signal in rest_block(archive, patient, state).items()
                              if name.startswith("STN") or name.endswith("M1")} for state in ("on", "off")}
        for side, letter in (("left", "L"), ("right", "R")):
            measured = {pair: [beta(blocks[state][f"STN_{letter}{pair}"]) for state in ("on", "off")] for pair in CONTACTS}
            peaks = {pair: np.mean([peak for _, peak in measured[pair]]) for pair in CONTACTS}
            best = max(peaks, key=peaks.get)
            kept = options.all or peaks[best] >= MIN_PEAK
            stn = {state: blocks[state][f"STN_{letter}{best}"] for state in blocks}
            m1 = {state: blocks[state][f"{side}M1"] for state in blocks}
            ratio = size_of(m1["off"]) / size_of(m1["on"])
            used = 1 / MAX_RATIO < ratio < MAX_RATIO
            if not used:
                m1 = {state: np.full_like(signal, np.nan) for state, signal in m1.items()}
            name = f"P{patient:02d}_{side}"
            if kept:
                savemat(out / f"{name}.mat", {"stn_on": stn["on"], "stn_off": stn["off"], "ctx_on": m1["on"], "ctx_off": m1["off"], "fs": float(FS)})
            good = [int(np.isfinite(stn[state]).sum() / FS) for state in ("on", "off")]
            change = np.sqrt(measured[best][1][0] / measured[best][0][0])
            n_kept += kept
            rows.append(f"{name},{best},{kept},{peaks[best]:.2f},{change:.3f},{ratio:.3f},{used},{good[0]},{good[1]}")
            print(f"  {name:10s} contacts {best[0]}-{best[1]}, beta peak {peaks[best]:5.1f}, amplitude OFF/ON {change:.2f}, clean seconds ON {good[0]}, OFF {good[1]}"
                  + ("" if kept else "   left out: no beta peak") + ("" if used or not kept else f"   M1 left out: OFF/ON size {ratio:.3g}"))
    (out / "channels.csv").write_text("\n".join(rows) + "\n")
    print(f"Saved {n_kept} hemispheres in {out}\nNext: bfit basal_ganglia_fit {options.out}")


if __name__ == "__main__":
    main()
