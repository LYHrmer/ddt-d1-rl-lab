"""Independent optical-depth geometry, visibility and delayed height fusion."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np

from . import elevation_check as check


class TestElevationCheck(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.temp = TemporaryDirectory()
        cls.addClassCleanup(cls.temp.cleanup)
        out = Path(cls.temp.name)
        check.evaluate(out)
        cls.report = json.loads((out/'perception.json').read_text())
        cls.scenes = cls.report['scenes']
        with np.load(out/'perception.npz', allow_pickle=False) as f:
            cls.maps = dict(f)

    def test_dense_sparse_and_optical_axis(self):
        scene = check.Scene('flat')
        image, gravity, _ = check.render(scene, full=True)
        sparse, _, _ = check.render(scene)
        np.testing.assert_array_equal(image[np.ix_(check.VS, check.U)], sparse)
        np.testing.assert_array_equal(gravity, [0., 0., -1.])
        # A level camera over a horizontal floor has equal optical Z across
        # a row, despite different ranges along the individual rays.
        self.assertGreater(image[411, 25], 0.)
        self.assertTrue((image[411, :] == image[411, 25]).all())
        self.assertEqual(image[0, 0], 0.)
        mapper = check.ElevationMap()
        for tick in range(3):
            mapper.update(tick, 0., gravity, image if not tick else None)
        np.testing.assert_equal(mapper.grid()[0], self.maps['flat_height_m'])

    def test_unknown_is_not_flat_and_coverage_is_not_accuracy(self):
        for name, scene in self.scenes.items():
            h, c = self.maps[name+'_height_m'], self.maps[name+'_confidence']
            self.assertEqual(h.shape, (128, 20))
            self.assertEqual(scene['all']['valid'], int(np.isfinite(h).sum()))
            self.assertEqual(scene['all']['unknown'], int(np.isnan(h).sum()))
            self.assertEqual(scene['behind_body']['valid'], 0)
            self.assertEqual(scene['near_blind']['valid'], 0)
            self.assertIsNone(scene['near_blind']['mae_mm'])
            self.assertTrue(np.isnan(h[check.XX < .50]).all())
            np.testing.assert_array_equal(c==0., np.isnan(h))
            self.assertGreater(scene['direct']['coverage'], .90)
            self.assertLess(scene['all']['coverage'], .60)
            self.assertLess(scene['all']['mae_mm'], 1.)
            self.assertLess(scene['all']['p95_mm'], 2.)

    def test_step_sign_lane_and_attitude(self):
        for name, left, right in (('up30',30,30), ('up50',50,50), ('up70',70,70),
                                  ('down50',-50,-50), ('left_only',50,0),
                                  ('asymmetric',70,30), ('nose_down',50,50),
                                  ('nose_up',50,50), ('banked',30,70)):
            for lane, expected in [('left',left), ('right',right)]:
                region = self.scenes[name][lane]
                self.assertGreater(region['valid'], 30)
                self.assertAlmostEqual(region['median_offset_mm'], expected, delta=.75)
        for name in ('ramp', 'cross_slope'):
            self.assertGreater(self.scenes[name]['all']['valid'], 900)
            self.assertLess(self.scenes[name]['all']['rmse_mm'], 1.)

    def test_single_side_camera_mask_stays_unknown(self):
        depth, gravity, _ = check.render(check.Scene('single', .05, 0.))
        depth[:, check.U < check.K[0,2]] = 0.
        m = check.ElevationMap()
        for tick in range(3):
            m.update(tick, 0., gravity, depth if tick == 0 else None)
        h, _, _ = check.check_map(m)
        self.assertTrue(np.isnan(h[check.YY > 0]).all())
        self.assertGreater(np.isfinite(h[check.YY < 0]).sum(), 100)

    def test_exposure_delay_blackout_expiry_and_reacquisition(self):
        memory = self.report['memory']
        t = memory['snapshots']
        self.assertEqual((t['0']['valid'], t['1']['valid']), (0, 0))
        self.assertGreater(t['2']['valid'], 900)
        self.assertAlmostEqual(t['2']['mean_age_s'], .04)
        self.assertAlmostEqual(t['7']['mean_age_s'], .14)
        self.assertTrue(memory['unchanged_after_500ms'])
        self.assertLess(t['25']['mean_confidence'], t['2']['mean_confidence'])
        self.assertEqual(memory['last_valid_tick'], 300)
        self.assertEqual(memory['first_empty_tick'], 301)
        self.assertEqual(t['306']['valid'], 0)
        self.assertEqual(t['307']['valid'], t['2']['valid'])

    def test_odometry_and_vertical_registration(self):
        hist = self.report['moving']
        self.assertEqual(hist['2']['near_blind']['valid'], 0)
        self.assertGreater(hist['100']['near_blind']['valid'], 250)
        self.assertLess(hist['100']['near_blind']['mae_mm'], .5)
        renewed = self.report['registration']['refreshed_interior']
        self.assertGreater(renewed['valid'], 800)
        self.assertLess(renewed['mae_mm'], .5)


if __name__ == '__main__':
    unittest.main()
