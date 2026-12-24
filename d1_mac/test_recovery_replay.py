"""Reproduce the Fusion failure, without reverting to the slower slalom."""
import unittest

import numpy as np

from . import recovery_replay as recovery


class RecoveryReplayTests(unittest.TestCase):
    def test_uneven_ground_uses_lower_wheel_per_axle(self):
        # A wheel exactly over a vertical face references the upper tread.
        xyz = np.array([[.99,0,.090],[1.,0,.095],[.7,0,.032],[.7,0,-.002]])
        xyz[:,2] += recovery.replay.view.WHEEL_RADIUS
        profile = np.array([[0.,1.,1.,2.],[0.,0.,.08,.08]])
        np.testing.assert_allclose(recovery.axle_gaps(xyz,profile),[15.,0.],atol=1e-9)

    def test_high_loaded_wheels_do_not_receive_a_lift_marker(self):
        rows = [dict(x=0.),dict(x=14.9,gap=[80.,45.],load=[100.,0.]),
                dict(x=14.92,gap=[98.,92.],load=[0.,0.])]
        scene = dict(events=[],edges=[(14.7,.08),(15.0,.16)],clips=[dict(rows=rows)])
        recovery.lifts(scene)
        self.assertEqual(scene['stills'],{'rear':1})
        self.assertEqual(scene['events'],[dict(name='后轮抬起',tick=1)])

    def test_replay_uses_two_unrestricted_fusion_requests(self):
        scene = recovery.paired(recovery.replay.Encoder())
        self.assertEqual(scene['seed'],28704)
        np.testing.assert_allclose([h for _,h in scene['edges']],[.08,.16,.24,.32])
        frames,_ = recovery.replay.schedule(scene)
        times = {f[0] for f in frames}
        for baseline,c in zip((False,True),scene['clips'],strict=True):
            rows,r = c['rows'],c['report']
            self.assertEqual(r['baseline'],baseline)
            self.assertEqual(r['peak_command_mps'],2.2)
            self.assertFalse(r['audit']['previous'])
            self.assertEqual(rows[-1]['active'],r['audit']['active'])
            self.assertEqual(rows[-1]['step'],r['audit']['crossed'])
            self.assertIn(r['ticks'],times)
            self.assertEqual(len(rows),r['ticks']+1)
            self.assertTrue(np.isfinite([p['pitch'] for p in rows]).all())
            self.assertTrue(np.all(np.asarray([p['gap'] for p in rows])>=0.))
        old = scene['clips'][1]['report']['audit']
        self.assertEqual(old['terminal'],'timeout')
        self.assertLess(old['x_m'],scene['edges'][0][0])
        self.assertIn('上轮融合',scene['labels'])
        self.assertTrue(set(scene['stills'].values())<=times)
        lead = scene['clips'][0]
        tick = scene['stills']['approach']
        self.assertAlmostEqual(lead['rows'][tick]['yaw'],lead['report']['pose']['approach_last_yaw_deg'])
        self.assertEqual(dict((t,speed) for t,speed,_ in frames)[tick],1)


if __name__=='__main__':
    unittest.main()
