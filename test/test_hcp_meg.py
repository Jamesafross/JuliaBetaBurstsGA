"""Tests for the HCP MEG pipeline (scripts/meg/hcp_meg.py). Run by `bfit test hcp`; needs numpy and scipy."""

import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

SCRIPTS = Path(__file__).resolve().parents[1] / "scripts"
sys.path[:0] = [str(SCRIPTS / "shared"), str(SCRIPTS / "meg")]
import beamform_aal as aal  # noqa: E402
import hcp_meg as hcp  # noqa: E402


class ForwardModel(unittest.TestCase):
    centre = np.array([0.01, 0.0, 0.04])
    dipole = centre + [0.03, 0.02, 0.05]

    def field(self, point):
        """Field components x dipole directions at a point."""
        point = np.tile(point, (3, 1))
        return aal.dipole_fields(self.dipole[None], point, np.eye(3), np.tile(self.centre, (3, 1)))[0]

    def test_radial_field_is_the_dipoles_own(self):
        # in a sphere the volume currents make no radial field, so Biot-Savart alone must give it
        point = self.centre + [0.02, -0.05, 0.11]
        radial = (point - self.centre) / np.linalg.norm(point - self.centre)
        away = point - self.dipole
        own = 1e-7 * np.cross(np.eye(3), away) / np.linalg.norm(away) ** 3
        np.testing.assert_allclose(radial @ self.field(point), own @ radial, rtol=1e-10)

    def test_no_divergence_and_no_curl(self):
        point, h = self.centre + [0.02, -0.05, 0.11], 1e-5
        slopes = np.stack([(self.field(point + h * e) - self.field(point - h * e)) / (2 * h) for e in np.eye(3)])
        self.assertLess(np.abs(np.einsum("iiq->q", slopes)).max(), 1e-6 * np.abs(slopes).max())
        self.assertLess(np.abs(slopes - slopes.transpose(1, 0, 2)).max(), 1e-6 * np.abs(slopes).max())

    def test_sphere_fit(self):
        points = np.random.default_rng(1).standard_normal((50, 3))
        points = 0.09 * points / np.linalg.norm(points, axis=1, keepdims=True) + self.centre
        centre, radius = aal.fit_sphere(points)
        np.testing.assert_allclose(centre, self.centre, atol=1e-9)
        self.assertAlmostEqual(radius, 0.09)


class Beamformer(unittest.TestCase):
    def test_finds_its_region(self):
        """Signals placed in five regions come back in the right rows."""
        rng = np.random.default_rng(2)
        index, regions = aal.aal_voxels()
        self.assertEqual(sorted(set(regions)), list(range(1, 79)))
        z, y, x = np.unravel_index(index, (41, 48, 38))
        voxels = 0.004 * np.c_[x, y, z]
        middle = voxels.mean(axis=0)
        k = np.arange(400) + 0.5
        polar, turn = np.arccos(1 - 2 * k / 400), np.pi * (1 + 5 ** 0.5) * k
        directions = np.c_[np.cos(turn) * np.sin(polar), np.sin(turn) * np.sin(polar), np.cos(polar)]
        surface = middle + 0.085 * directions
        coils = directions[directions[:, 2] > -0.3]
        sensors = dict(coil_positions=middle + 0.12 * coils, coil_directions=coils, coil_weights=np.eye(len(coils)))
        chosen = [13, 15, 25, 55, 64]                    # rows from 0
        sources = rng.standard_normal((len(chosen), 4000))
        data = np.zeros((len(coils), 4000))
        for row, source in zip(chosen, sources):
            place = voxels[regions == row + 1].mean(axis=0)
            lead = aal.lead_fields(place[None], sensors, surface)[0]
            lead = lead @ np.linalg.svd(lead)[2][0]
            data += np.outer(lead / np.linalg.norm(lead), source)
        data += 0.01 * rng.standard_normal(data.shape)
        signals = aal.beamform_to_regions(np.cov(data), sensors, surface, voxels, regions) @ data
        r = np.abs(np.corrcoef(signals, sources)[:78, 78:])
        self.assertGreater(r[chosen, range(len(chosen))].min(), 0.8)

    def test_orthogonalisation(self):
        rng = np.random.default_rng(3)
        mixed = rng.standard_normal((10, 3000)) + 0.5 * rng.standard_normal(3000)
        result = aal.symmetric_orthogonalise(mixed)
        products = result @ result.T
        self.assertLess(np.abs(products - np.diag(np.diag(products))).max(), 1e-8 * products.max())
        self.assertGreater(min(np.corrcoef(a, b)[0, 1] for a, b in zip(mixed, result)), 0.8)


class Pieces(unittest.TestCase):
    def test_bad_segments(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "bad.txt"
            path.write_text("badsegment.ica = [];\nbadsegment.all = [\n  150 160 \n  300 301 \n];\n")
            # pieces of 100 from sample 1: 101-200, 201-300 and 301-400 touch a bad segment
            np.testing.assert_array_equal(hcp.starts_from_bad_segments(path, 3, 100), [1, 401, 501])
            path.write_text("badsegment.all = [];\n")
            np.testing.assert_array_equal(hcp.starts_from_bad_segments(path, 3, 100), [1, 101, 201])

    def test_stretches(self):
        self.assertEqual(hcp.find_stretches([True, False, True, True]), [[0, 1], [2, 3, 4]])

    def test_join(self):
        """Pieces without their level and with spoilt ends are joined into nearly the signal they came from."""
        rng = np.random.default_rng(4)
        fs, length, n_pieces = 508.625, 1017.25, 12
        fine = 4                                         # the uncut signal, at 4 times the rate
        t = np.arange(int(n_pieces * length * fine) + 40) / (fine * fs)
        frequencies = rng.uniform(0.3, 45, (4, 60))
        phases = rng.uniform(0, 2 * np.pi, (4, 60))
        def signal(t):
            return np.array([(np.sin(2 * np.pi * np.outer(t, f) + p) / f ** 0.5).sum(axis=1)
                             for f, p in zip(frequencies, phases)])
        uncut = signal(t)
        pieces = np.stack([uncut[:, int(k * length * fine):][:, :1018 * fine:fine] for k in range(n_pieces)])
        pieces = pieces - pieces.mean(axis=2, keepdims=True)
        pieces[:, :, [0, 1, -2, -1]] *= 0.6
        joined = hcp.Joiner(pieces, length, fs).join(list(pieces), fs, 600.0)
        times = (np.ceil(hcp.END_SAMPLES / fs * 600) + np.arange(joined.shape[1])) / 600
        joined, true = (aal.band_pass(x, 600, 1, 48)[:, 600:-600] for x in (joined, signal(times)))
        self.assertLess(np.var(joined - true), 0.01 * np.var(true))


if __name__ == "__main__":
    unittest.main()
