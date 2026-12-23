"""Independent checks of the time, contact and clearance measurement windows."""
import json
from pathlib import Path
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

from .mixed import episode, START, DT
from .pace_metrics import PaceAudit
from .random_select import scene
from .step_env import Plant, R
from .timing import TimingDriver


class PaceMetricsTests(unittest.TestCase):
    def setUp(self):
        world = scene(0.)
        self.p = Plant(world.model)
        self.p.reset(1.749)
        self.audit = PaceAudit(self.p, world.edges, 500)
        self.action = np.zeros(16)

    def test_interpolated_speed_includes_stall_and_reversal(self):
        self.audit.command = .8
        # Forward at 1 m/s for 1.4 s plus a 6 ms interruption with zero net
        # displacement. Both ends of the measured interval are mid-timestep.
        for v in [1.]*126 + [-1., 0., 1.] + [1.]*575 + [4.]:
            self.p.d.qpos[0] += v*.002
            self.audit.record(self.p, self.action)
        row = self.audit.metrics(self.p, False)
        self.assertAlmostEqual(row['stair_mps'], .9/.906)
        self.assertAlmostEqual(row['traverse_mps'], 1.4/1.406)
        self.assertAlmostEqual(row['traverse_s'], 1.406)
        self.assertAlmostEqual(row['traverse_min_mps'], -1.)
        self.assertAlmostEqual(row['traverse_max_mps'], 1.)
        error = 1.402*.2**2 + .002*(1.8**2+.8**2)
        self.assertAlmostEqual(row['traverse_rmse_mps'], (error/1.406)**.5)

    def test_interrupted_episode_is_not_contact_free(self):
        self.p.d.qpos[0] = 2.1
        self.audit.record(self.p, self.action)
        row = self.audit.metrics(self.p, True)
        self.assertIsNone(row['traverse_s'])
        self.assertIsNone(row['stair_mps'])
        self.assertIsNone(row['traverse_mps'])
        self.assertIsNone(row['traverse_rmse_mps'])
        self.assertIsNone(self.audit.detail[3]['rear_margin_mm'])
        self.assertEqual(self.audit.detail[3]['rear_free'], 0)
        json.dumps([row, self.audit.detail], allow_nan=False)

    def test_per_wheel_impulse_stops_at_first_crossing(self):
        p, audit = self.p, self.audit
        platform = p.m.geom('platform_0').id
        a, b = p.w[2:]
        # Isolate three contacts, including two points on a single wheel.
        p.d = SimpleNamespace(xmat=p.d.xmat.copy(), geom_xpos=p.d.geom_xpos.copy(),
                              qpos=p.d.qpos.copy(), contact=[])
        p.d.geom_xpos[[a,b], 0] = 1.97
        p.d.geom_xpos[[a,b], 2] = [R+.032, R+.041]
        audit.record(p, self.action)
        p.d.geom_xpos[[a,b], 2] = R+.055
        p.d.contact = [SimpleNamespace(geom1=i, geom2=j, efc_address=0, frame=(1,0,0))
                       for i,j in [(a,platform), (platform,a), (b,platform)]]

        def force(m, d, i, out):
            out[0] = (10., 20., 40.)[i]
        with patch('mujoco.mj_contactForce', force):
            audit.record(p, self.action)  # all three points
            p.d.geom_xpos[a, 0] = 2.
            audit.record(p, self.action)  # only b
            p.d.geom_xpos[[a,b], 0] = [1.99, 2.]  # a rolls back
            audit.record(p, self.action)
        row = audit.stairs[0].detail(0)
        self.assertAlmostEqual(row['rear_impulse_ns'], (10+20+40+40)*.002)
        self.assertEqual(row['front_impulse_ns'], 0.)
        self.assertEqual(row['rear_precontact_ms'], 3.)  # 2 ms left, 4 ms right
        self.assertAlmostEqual(row['rear_margin_mm'], -18.)
        self.assertAlmostEqual(row['rear_edge_mm'], 5.)
        self.assertEqual(row['rear_free'], 0)

    def test_contact_on_crossing_sample_is_not_earlier(self):
        s = self.audit.stairs[0]
        for j in (0,1):
            s.update(j, 1.98, .054+j*.001, .15, 20)
            s.touch[j] = 22
            s.update(j, 2., .049, .15, 22)
        row = s.detail(0)
        self.assertEqual(row['front_free'], 1)
        self.assertAlmostEqual(row['front_margin_mm'], 4.)

    def test_real_baseline_retains_old_measurements(self):
        weights = Path(__file__).parent/'results/clearance/joint.npz'
        speed, start = .7847431527035513, -.08015836202720727
        def trial(**kw):
            driver = TimingDriver(43, weights, d435=True)
            return episode(scene(0.), driver, speed, START+round(5./speed/DT), start, **kw)
        old, previous, _ = trial()
        row, steps, _ = trial(audit_type=PaceAudit)
        for before, after in zip([old]+previous, [row]+steps):
            self.assertEqual(before, {k: after[k] for k in before})
        self.assertGreater(steps[2]['rear_edge_mm'], 0.)
        self.assertLess(steps[2]['rear_margin_mm'], 0.)
        self.assertGreater(steps[2]['rear_impulse_ns'], 0.)
        self.assertEqual(steps[2]['rear_free'], 0)
        self.assertAlmostEqual(row['traverse_s']*row['traverse_mps'], 1.4)
        self.assertGreater(row['traverse_rmse_mps'], abs(speed-row['traverse_mps']))
        self.assertLess(row['traverse_min_mps'], row['traverse_mps'])
        self.assertGreater(row['traverse_max_mps'], row['traverse_mps'])


if __name__ == '__main__':
    unittest.main()
