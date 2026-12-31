"""Tests for the Düsseldorf MEG pipeline (scripts/meg/dusseldorf_meg.py). Run by `bfit test hcp`; needs numpy and scipy, not mne."""

import http.client
import struct
import sys
import unittest
from pathlib import Path
from unittest import mock

import numpy as np

SCRIPTS = Path(__file__).resolve().parents[1] / "scripts"
sys.path[:0] = [str(SCRIPTS / "shared"), str(SCRIPTS / "meg")]
import beamform_aal as aal  # noqa: E402
import dusseldorf_meg as pd  # noqa: E402

FOLDER = "ds004998/sub-X/ses-PeriOp/meg/sub-X_ses-PeriOp_task-"


def fif(data, first_sample, block=1500):
    """A file laid out like the dataset's: samples x channels in equal blocks."""
    def tag(kind, form, content):
        return struct.pack(">iiii", kind, form, len(content), 0) + content
    parts = [tag(200, 3, struct.pack(">i", data.shape[1])), tag(208, 3, struct.pack(">i", first_sample))]
    parts += [tag(300, 4, data[k:k + block].astype(">f4").tobytes()) for k in range(0, len(data), block)]
    return b"".join(parts) + struct.pack(">iiii", 108, 0, 0, -1)


class Download(unittest.TestCase):
    def setUp(self):
        t = np.arange(24 * 2000) / 2000
        self.signal = np.c_[np.sin(2 * np.pi * 21 * t), np.cos(2 * np.pi * 7.3 * t), t]
        cut = 15 * 2000
        self.store = {"a": fif(self.signal[:cut], 3000), "b": fif(self.signal[cut:], 3000 + cut), "late": fif(self.signal[cut:], cut)}
        self.requested = 0
        def fetch(key, first=None, last=None):
            self.requested += last - first + 1
            return self.store[key][first:last + 1]
        patch = mock.patch.object(pd, "fetch", fetch)
        patch.start()
        self.addCleanup(patch.stop)
        self.parts = {key: pd.FifPart(key, len(content)) for key, content in self.store.items()}

    def test_rest_across_two_files(self):
        """The right samples, at the right times, from two files that follow each other."""
        self.requested = 0
        data, start = pd.read_rest([self.parts["a"], self.parts["b"]], 10.1, 20.0, at_once=2)
        self.assertEqual(start, 9.75)                    # the start of the block with 10.1 s in it
        times = start + np.arange(data.shape[1]) / 500
        self.assertGreaterEqual(times[-1], 20.0 - 1 / 500)
        inner = slice(100, -100)                         # the filter's ends
        expected = np.array([np.sin(2 * np.pi * 21 * times), np.cos(2 * np.pi * 7.3 * times), times])
        np.testing.assert_allclose(data[:, inner], expected[:, inner], atol=2e-3)
        self.assertLess(self.requested, 0.5 * len(self.store["a"]) + 0.6 * len(self.store["b"]))

    def test_files_that_do_not_follow(self):
        with self.assertRaises(ValueError):
            pd.read_rest([self.parts["a"], self.parts["late"]], 0, 5)


class BrokenConnection(unittest.TestCase):
    def test_tries_again(self):
        """A reply that is cut short, or refused, is asked for again."""
        reply = mock.MagicMock()
        reply.__enter__.return_value.read.side_effect = [http.client.IncompleteRead(b"ab", 2), b"abcd"]
        with mock.patch.object(pd.urllib.request, "urlopen", side_effect=[OSError("reset"), reply, reply]), \
                mock.patch.object(pd.time, "sleep"):
            self.assertEqual(pd.get("https://example.org"), b"abcd")


class Dataset(unittest.TestCase):
    def test_run_2_is_left_out(self):
        files = [FOLDER + name for name in (
            "HoldL_acq-MedOff_run-1_split-01_meg.fif", "HoldL_acq-MedOff_run-1_split-02_meg.fif", "HoldL_acq-MedOff_run-2_meg.fif",
            "MoveL_acq-MedOn_run-1_meg.fif", "noise_meg.fif", "MoveL_acq-MedOn_run-1_events.tsv")]
        found = pd.recordings_of(files)
        self.assertEqual([(r["name"], r["state"], len(r["parts"])) for r in found], [("HoldL_MedOff", "off", 2), ("MoveL_MedOn", "on", 1)])
        self.assertEqual(found[0]["events"], FOLDER + "HoldL_acq-MedOff_run-1_split-01_events.tsv")
        self.assertEqual(found[0]["channels"], FOLDER + "HoldL_acq-MedOff_run-1_channels.tsv")

    def test_events(self):
        rows = [dict(trial_type=kind, onset=str(a), duration=str(b)) for kind, a, b in
                (("rest", 0, 300), ("rest", 350, 20), ("MoveL", 310, 40), ("bad_lfp", 20, 2), ("bad_flp", 50.5, 1))]
        self.assertEqual(pd.rests_and_bad(rows), ([(0, 300)], [(20, 22), (50.5, 51.5)]))

    def test_contacts(self):
        montage = [dict(right_contacts_old=f"EEG00{k + 1}", right_contacts_new=f"LFP-right-{k}",
                        left_contacts_old=f"EEG00{k + 5}", left_contacts_new=f"LFP-left-{k}") for k in range(4)]
        pairs = pd.contact_pairs(montage)
        self.assertEqual(len(pairs), 6)
        self.assertEqual(pairs["left", "12"], ("EEG006", "EEG007"))


class Stretches(unittest.TestCase):
    def test_good_stretches(self):
        loud = np.zeros(60, bool)
        loud[30] = True
        # marked: seconds 5 and 6; with neighbours 4-7 go, and 29-31. Seconds 0-3 are too short
        self.assertEqual(pd.good_stretches(loud, [(5.2, 6.4), (-3, -1)], 500), [(8 * 500, 29 * 500), (32 * 500, 60 * 500)])

    def test_loud_seconds(self):
        signals = np.random.default_rng(1).standard_normal((20, 30 * 250))
        signals[:, 10 * 250:11 * 250] *= 8
        self.assertEqual(list(np.flatnonzero(pd.loud_seconds(signals, 250))), [10])

    def test_precentral_rows(self):
        """The rows used as motor cortex are the precentral gyri: near the motor cortex' place in the MNI grid."""
        index, regions = aal.aal_voxels()
        z, y, x = np.unravel_index(index, (41, 48, 38))
        for side, sign in (("left", -1), ("right", 1)):
            mine = regions == pd.PRECENTRAL[side] + 1
            across = (x[mine].mean() - x.mean()) * 4
            self.assertTrue(25 < sign * across < 50, across)
            self.assertGreater(z[mine].mean(), z.mean())


if __name__ == "__main__":
    unittest.main()
