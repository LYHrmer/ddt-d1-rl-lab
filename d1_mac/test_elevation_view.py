"""Sensor timing, x-major map encoding and sampled/full camera agreement."""
import base64
import gzip
from pathlib import Path
import tempfile
import unittest

import numpy as np

from .elevation import SHAPE
from .elevation_policy import initial, save
from .elevation_view import grid_packet, MapRecorder, pack, recast, source_tick
from .mixed import course, episode
from .timing import TimingDriver


class ReplayTests(unittest.TestCase):
    def test_delay_and_memory(self):
        self.assertEqual([source_tick(i) for i in range(8)],
                         [None, None, 0, 0, 0, 0, 0, 5])
        z = np.full(SHAPE, np.nan)
        conf = np.zeros(SHAPE)
        age = np.full(SHAPE, np.inf)
        z[10, 3:5] = [-.432, 0.]
        conf[10, 3:5] = [.45, .8]
        age[10, 3:5] = [.14, .04]
        packet, stats = grid_packet((z, conf, age), 7)
        self.assertEqual(stats, dict(live=1, memory=1, unknown=z.size-2))
        unpacked = np.frombuffer(gzip.decompress(base64.b64decode(pack(packet))), '<i2')
        cells = unpacked.reshape(*SHAPE, 3)
        np.testing.assert_array_equal(cells[10, 3], [-432, 450, 140])
        np.testing.assert_array_equal(cells[10, 4], [0, 800, 40])
        self.assertEqual(cells[3, 10, 2], -1)
        with self.assertRaises(ValueError):
            grid_packet((z, conf, age), 6)

    def test_rollout_matches_control_exposures(self):
        world = course('stairs', d435=True)
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)/'policy.npz'
            save(path, initial())
            driver = MapRecorder(TimingDriver(42, path, d435=True))
        _, _, frames = episode(world, driver, .58, 12, trace=True)
        self.assertEqual(len(driver.frames), len(frames)-1)
        self.assertEqual(driver.frames[1]['live'], 0)
        self.assertGreater(driver.frames[2]['live'], 0)
        self.assertEqual(driver.frames[2]['memory'], 0)
        self.assertEqual(driver.frames[7]['source'], 5)
        self.assertTrue(all(not any(s['correction']) for s in driver.frames))
        images = recast(world.model, frames, driver)
        self.assertEqual(images.shape, (len(driver.captures), 480, 640))
        left, right, rear, _ = driver.frames[0]['wheels_m']
        self.assertGreater(left[1], right[1])
        self.assertGreater(left[0], rear[0])
        frames[0]['z_mm'][0][0] += 1
        with self.assertRaises(AssertionError):
            recast(world.model, frames, driver)


if __name__ == '__main__':
    unittest.main()
