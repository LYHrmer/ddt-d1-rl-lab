"""Time-aligned D1 actuator targets and rigid-body stone transforms."""
import unittest

import numpy as np

from . import quad_replay as replay
from .drive_server import Session


class QuadReplayTests(unittest.TestCase):
    def test_logged_commands_are_delayed_and_clipped(self):
        enc = replay.Encoder()
        trace = replay.Observer(enc)
        s = Session('quad_bank',quad=True)
        trace(s)
        self.assertEqual(trace.stones,[])
        targets = np.zeros((4,3))
        targets[:,2] = [-.12,-.18,.08,-.50]
        for _ in range(2):
            s.p.advance(0.,np.zeros(6),leg_offsets=targets)
            trace(s)
        np.testing.assert_allclose(trace.rows[1]['lift'],np.zeros(4),atol=1e-6)
        np.testing.assert_allclose(trace.rows[2]['lift'],[.12,.18,-.08,.4],atol=1e-6)
        self.assertEqual(trace.rows[2]['slide'],0.)
        with self.assertRaisesRegex(ValueError,'Non-contiguous'):
            trace(s)

    def test_stones_and_vehicle_share_each_integrated_pose(self):
        enc = replay.Encoder()
        scene = replay.paired(enc,'quad_rocks')
        moving = sum(p['dynamic'] for p in scene['pieces'])
        self.assertGreater(moving,0)
        self.assertEqual(scene['objects'],len(enc.ids)+moving)
        frames,delays = replay.schedule(scene)
        self.assertEqual(len(frames),len(delays))
        self.assertEqual(frames[-1][0],scene['ticks'])
        self.assertTrue(all(d>0 and d%10==0 for d in delays))
        times = {f[0] for f in frames}
        self.assertTrue(all(e['tick'] in times for e in scene['events']))
        start = None
        for new,clip in zip((True,False),scene['clips'],strict=True):
            r,rows = clip['report'],clip['rows']
            self.assertEqual(r['quad'],new)
            self.assertEqual(r['summit'],not new)
            self.assertIn(r['ticks'],times)
            self.assertEqual(len(rows),r['ticks']+1)
            shape = (len(rows),scene['objects'],7)
            poses = np.frombuffer(enc.binary,'<f4',np.prod(shape),clip['offset']).reshape(shape)
            if start is None:
                start = poses[0]
            np.testing.assert_array_equal(poses[0],start)
            np.testing.assert_allclose(np.linalg.norm(poses[:,:,3:],axis=2),1.,atol=2e-6)
            xy = poses[:,-moving:,:2]
            shifts = 1000*np.linalg.norm(xy-xy[0],axis=2)
            np.testing.assert_allclose(shifts.max(axis=0),r['audit']['slide_mm'],atol=.002)
            np.testing.assert_allclose(shifts.max(axis=1),[row['slide'] for row in rows],atol=.002)
            self.assertTrue(np.all(np.asarray([row['load'] for row in rows])>=0.))
            self.assertAlmostEqual(rows[-1]['x'],r['audit']['x'])

    def test_no_milestones_after_a_stop(self):
        segments = [dict(x=0.,name='起步'),dict(x=2.,name='左右错台')]
        rows = [dict(x=v,slide=0.,lift=[0.]*4) for v in (0.,.1,.4)]
        self.assertEqual(replay.markers(rows,segments),[dict(tick=0,name='起点')])


if __name__=='__main__':
    unittest.main()
