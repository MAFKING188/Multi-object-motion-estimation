"""Acceptance tests for the modular pipeline.

    .venv/bin/python test_pipeline.py

The first two tests use a controlled shift, so correctness does not depend on
the real clips. The next two classes use frame 0 of the street and highway
sequences and are skipped if the frames are missing. The last test runs the CLI
and checks that it writes where it says.
"""

import csv
import sys
import unittest
from pathlib import Path

import numpy as np
from scipy import ndimage

PROJ = Path(__file__).resolve().parent
sys.path.insert(0, str(PROJ))

from src.frames import load_frames, temporal_median_background
from src.masks import background_mask
from src.components import components
from src.flow import horn_schunck, horn_schunck_pyramid
from src.separation import global_motion, object_motion, residual


def textured(h=240, w=320, seed=0):
    """Noise plus two rectangles: enough gradient for Horn-Schunck."""
    rng = np.random.default_rng(seed)
    img = ndimage.gaussian_filter(rng.normal(0, 1, (h, w)), 1.2)
    img = 128 + 40 * img / img.std()
    img[60:90, 40:120] += 45
    img[150:200, 180:280] -= 40
    return np.clip(img, 0, 255)


class TestKnownShift(unittest.TestCase):
    """A (+6, +2) px shift has a known answer."""

    def setUp(self):
        self.i1 = textured()
        self.i2 = ndimage.shift(self.i1, (2, 6), order=1, mode="nearest")
        self.inner = (slice(30, -30), slice(30, -30))

    def test_single_scale_underestimates(self):
        u, v = horn_schunck(self.i1, self.i2)
        self.assertLess(abs(np.median(u[self.inner])), 1.0)

    def test_pyramid_recovers_the_shift(self):
        u, v = horn_schunck_pyramid(self.i1, self.i2, levels=4)
        mu = np.median(u[self.inner])
        mv = np.median(v[self.inner])
        self.assertTrue(5.2 <= mu <= 6.3, f"u={mu:.2f}, expected 5.2..6.3")
        self.assertTrue(1.7 <= mv <= 2.3, f"v={mv:.2f}, expected 1.7..2.3")


class TestRealPair(unittest.TestCase):
    """Frame 720 -> 721: seven pedestrians, static camera."""

    @classmethod
    def setUpClass(cls):
        frames_dir = PROJ / "sequences" / "real_street" / "frames"
        if len(list(frames_dir.glob("frame_*.png"))) < 2:
            raise unittest.SkipTest(f"real frames missing in {frames_dir}")
        cls.frames = load_frames(frames_dir)
        cls.bg = temporal_median_background(cls.frames)
        mask = background_mask(cls.frames[1], cls.bg)
        cls.u, cls.v = horn_schunck_pyramid(cls.frames[0], cls.frames[1])
        cls.mask = mask
        cls.comps = components(mask)
        cls.gx, cls.gy = global_motion(cls.u, cls.v, mask)
        for c in cls.comps:
            c["u"], c["v"] = object_motion(cls.u, cls.v, c)

    def test_background_is_one_image(self):
        self.assertEqual(self.bg.shape, self.frames[0].shape)

    def test_seven_components(self):
        self.assertEqual(len(self.comps), 7)
        self.assertEqual(max(c["area"] for c in self.comps), 2761)

    def test_camera_is_static(self):
        self.assertLess(abs(self.gx), 0.1)
        self.assertLess(abs(self.gy), 0.1)

    def test_left_walker_moves_left(self):
        walker = min(self.comps, key=lambda c: np.hypot(c["cx"] - 135, c["cy"] - 217))
        self.assertTrue(-12.0 <= walker["u"] <= -9.0, f"u={walker['u']:.2f}")

    def test_no_nan(self):
        self.assertFalse(np.isnan(self.u).any() or np.isnan(self.v).any())


class TestVehiclePair(unittest.TestCase):
    """Highway frame 880 -> 881: several vehicles, static camera."""

    @classmethod
    def setUpClass(cls):
        frames_dir = PROJ / "sequences" / "vehicles" / "frames"
        if len(list(frames_dir.glob("frame_*.png"))) < 2:
            raise unittest.SkipTest(f"vehicle frames missing in {frames_dir}")
        cls.frames = load_frames(frames_dir)
        cls.bg = temporal_median_background(cls.frames)
        mask = background_mask(cls.frames[1], cls.bg)
        cls.u, cls.v = horn_schunck_pyramid(cls.frames[0], cls.frames[1])
        cls.mask = mask
        cls.comps = components(mask)
        cls.gx, cls.gy = global_motion(cls.u, cls.v, mask)
        for c in cls.comps:
            c["u"], c["v"] = object_motion(cls.u, cls.v, c)

    def test_vehicles_are_separated(self):
        self.assertGreaterEqual(len(self.comps), 3)
        self.assertLess(abs(self.gx), 0.1)
        self.assertLess(abs(self.gy), 0.1)
        nearest = max(self.comps, key=lambda c: c["cy"])
        self.assertGreater(nearest["v"], 3.0)
        self.assertFalse(np.isnan(self.u).any() or np.isnan(self.v).any())


class TestCli(unittest.TestCase):
    """The script writes figures and a CSV into the folder it reports."""

    def test_outputs_are_written(self):
        out = PROJ / "outputs" / "test_run"
        import run_pipeline
        run_pipeline.main(["--max-pairs", "1", "--fig-pairs", "0", "--out", str(out)])
        for name in ("metrics.csv", "flow_00.png", "mask_00.png", "objects_00.png"):
            self.assertTrue((out / name).exists(), f"missing {name}")
        with open(out / "metrics.csv", newline="") as fh:
            rows = list(csv.reader(fh))
        self.assertEqual(rows[0][0], "pair")
        self.assertEqual(len(rows) - 1, 7)


if __name__ == "__main__":
    unittest.main(verbosity=2)
