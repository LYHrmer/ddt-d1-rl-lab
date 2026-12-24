"""High-speed flat-track limits, braking and previous-command compatibility."""
import unittest

import numpy as np

from .drive_server import Session
from .env import LIMITS
from .sprint_audit import TRANSITIONS, change_direction, measure


class SprintTests(unittest.TestCase):
    def test_pending_physical_target_survives_scale_switch_and_reset(self):
        s = Session('flat')
        p = s.p
        for i in range(110):
            s.command(dict(speed=2.2),i*.02)
            s.step(i*.02)
        self.assertEqual(p.scale[3],34.)
        self.assertEqual(p.limits[3],4.)
        queued = p.scale*p.io.last_clipped
        self.assertGreater(np.mean(queued[3::4]),20.)
        s.command(dict(speed=5.),2.2)
        s.command(dict(speed=5.),2.2)
        np.testing.assert_allclose(p.scale*p.io.last_clipped, queued, atol=1.e-12, rtol=0.)
        self.assertEqual(p.scale[3],80.)
        self.assertEqual(p.limits[3],8.)
        self.assertEqual(LIMITS[3],4.)
        self.assertEqual(Session('flat').p.scale[3],34.)
        p.reset(0.)
        self.assertEqual(p.scale[3],34.)
        np.testing.assert_array_equal(p.limits,LIMITS)
        np.testing.assert_array_equal(p.io.last_clipped,np.zeros(16))

    def test_only_flat_forward_request_enables_sprint(self):
        for cmd in [dict(speed=5.,vy=.25),dict(speed=5.,yaw_rate=.7),dict(speed=5.,stop=True)]:
            s = Session('flat')
            s.command(cmd,0.)
            self.assertLessEqual(s.target,.8)
            self.assertEqual(s.p.scale[3],34.)
        for s in (Session('flat',legacy=True),Session('stairs_80')):
            s.command(dict(speed=5.),0.)
            self.assertLessEqual(s.target,.8)
            self.assertEqual(s.p.scale[3],20.)
            self.assertEqual(s.p.limits[3],4.)

    def test_sprint_crosses_original_course_end_then_stops(self):
        s = Session('flat')
        self.assertEqual(s.world.profile, [(-3.,0.),(20.,0.),(70.,0.)])
        r = measure(((5.,10),))
        self.assertGreater(r['release_x_m'],40.)
        self.assertAlmostEqual(r['cruise_mps'],5.,delta=.02)
        self.assertLess(r['rmse_mps'],.02)
        self.assertLess(r['peak_mps'],5.04)
        self.assertLess(r['peak_pitch_deg'],3.)
        self.assertTrue(r['stopped'])
        self.assertTrue(4.<r['brake_m']<6.5)

    def test_live_forward_speed_changes(self):
        r = measure(TRANSITIONS)
        self.assertTrue(r['stopped'])
        self.assertEqual([s['wheel_scale_rad_s'] for s in r['segments']],[34.,80.,80.,80.,80.])
        for segment in r['segments']:
            self.assertAlmostEqual(segment['target_mps'],segment['final_1s_mps'],delta=.04)

    def test_brake_before_persistent_turn_or_lateral_step(self):
        for v, yaw in ((0.,.7),(-.25,-.7),(.25,0.)):
            r = change_direction(v,yaw)
            self.assertGreater(r['speed_before_mps'],4.95)
            self.assertIsNone(r['terminal'])
            self.assertTrue(1.3<r['brake_before_turn_s']<2.)
            self.assertLessEqual(r['turn_entry_mps'],1.10)
            self.assertLess(r['peak_roll_deg'],5.)
            self.assertTrue(r['stopped'])

    def test_cancelled_turn_is_not_replayed_after_braking(self):
        s = Session('flat')
        for i in range(350):
            packet = (dict(speed=5.) if i<150 else
                      dict(speed=5., yaw_rate=.7) if i<175 else dict(stop=True))
            s.command(packet,i*.02)
            s.step(i*.02)
            self.assertEqual(s.yaw_rate,0.)
            self.assertEqual(s.actor.turn,0.)
        self.assertIsNone(s.terminal)
        self.assertLess(np.linalg.norm(s.p.d.qvel[:2]),.05)
