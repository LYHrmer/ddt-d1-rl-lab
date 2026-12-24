"""Check paired stair verdicts and the long-track display geometry."""
import unittest

from . import balance_replay as balance
from . import fusion_replay as replay


class SummitReplayTests(unittest.TestCase):
    def test_missed_rear_lift_does_not_count_as_active(self):
        scene = balance.paired(replay.Encoder())
        self.assertEqual(scene['seed'],30211)
        current,previous = scene['clips']
        for active,c in zip((True,False),(current,previous),strict=True):
            report = c['report']
            self.assertEqual(report['balance'],active)
            self.assertFalse(report['baseline'])
            self.assertEqual(report['peak_command_mps'],2.2)
            self.assertEqual(c['rows'][-1]['active'],report['audit']['active'])
            last = report['last']
            self.assertEqual(last['active'],last['crossed'] and min(last['front_ms'],last['rear_ms'])>=20)
            self.assertEqual(last['front_ms']%2,0)
            self.assertEqual(last['rear_ms']%2,0)
        # The archived Recovery run clears all four but misses the final rear lift.
        self.assertTrue(previous['success'])
        self.assertEqual(previous['rows'][-1]['step'],4)
        self.assertEqual(previous['rows'][-1]['active'],3)
        self.assertLess(previous['report']['last']['rear_ms'],20)
        ticks = [e['tick'] for e in scene['events']]
        self.assertEqual(ticks,sorted(set(ticks)))
        frames,_ = replay.schedule(scene)
        self.assertTrue(set(ticks) <= {frame[0] for frame in frames})
        if 'verdict' in scene['stills']:
            tick = scene['stills']['verdict']
            for c in scene['clips']:
                self.assertEqual(c['rows'][min(tick,len(c['rows'])-1)]['step'],4)

    def test_long_course_uses_its_own_dimensions(self):
        world = balance.balance_world.course('fusion_trail')
        session = replay.view.drive_server.Session('fusion',world=world,balance=True)
        observer = balance.Observer(replay.Encoder())
        observer.record(session,dict(vx=0.,vy=0.,yaw_rate=0.),{})
        self.assertAlmostEqual(observer.geometry['goal'],30.90)
        self.assertAlmostEqual(observer.geometry['width'],5.60)
        self.assertEqual(observer.geometry['edges'],world.edges)
        self.assertAlmostEqual(observer.geometry['edges'][0][0],29.20)

    def test_segment_markers_require_progress(self):
        segments = [dict(x=0.,name='起点'),dict(x=1.,name='坡顶'),dict(x=3.,name='台阶')]
        events = balance.route_events([dict(x=-.02),dict(x=.5),dict(x=1.05)],segments)
        self.assertEqual(events,[dict(tick=0,name='起点'),dict(tick=2,name='坡顶')])


if __name__=='__main__':
    unittest.main()
