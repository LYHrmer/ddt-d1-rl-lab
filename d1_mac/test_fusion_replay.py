"""The two renders share a clock and course, never a simulated state."""
import unittest

from . import fusion_replay as replay


class FusionReplayTests(unittest.TestCase):
    def test_paired_course_and_timing(self):
        enc = replay.Encoder()
        stride = len(enc.ids)*7*4
        start = len(enc.binary)
        scene = replay.paired(enc,0)
        frames,delays = replay.schedule(scene)
        ticks = [frame[0] for frame in frames]
        self.assertEqual(ticks,sorted(set(ticks)))
        self.assertEqual((ticks[0],ticks[-1]),(0,scene['ticks']))
        self.assertTrue(all(e['tick'] in ticks for e in scene['events']))
        self.assertTrue(all(d>0 and d%10==0 for d in delays))
        self.assertEqual(len(ticks),len(delays))
        offset = start
        for previous,c in enumerate(scene['clips']):
            rows,report = c['rows'],c['report']
            audit = report['audit']
            self.assertEqual(audit['previous'],bool(previous))
            self.assertEqual(scene['boxes'],audit['boxes'])
            self.assertEqual(scene['profile'],audit['profile'])
            self.assertEqual(offset,c['offset'])
            self.assertEqual(enc.binary[start:start+stride],enc.binary[offset:offset+stride])
            offset += stride*len(rows)
            self.assertEqual(len(rows),report['ticks']+1)
            self.assertIn(report['ticks'],ticks)
            self.assertAlmostEqual(report['duration_s'],audit['elapsed_s'])
            self.assertEqual(c['success'],audit['passed'])
            self.assertEqual(report['hit'],audit['hit'])
            self.assertEqual(rows[0]['load'],[None,None])
            self.assertGreater(max(sum(r['load']) for r in rows[1:]),0.)
            self.assertTrue(all(0<=r['active']<=r['step']<=4 for r in rows))
            self.assertEqual(rows[-1]['step'],audit['crossed'])
            self.assertEqual(rows[-1]['active'],audit['active'])
            self.assertAlmostEqual(rows[-1]['x'],audit['x_m'])
        self.assertEqual(len(enc.binary),offset)

    def test_missing_milestones_are_not_invented(self):
        clip = dict(rows=[dict(x=0.,seen=False),dict(x=.2,seen=True),dict(x=5.,seen=True)])
        boxes = [dict(x=5.3),dict(x=8.6)]
        events = replay.markers(clip,boxes,[(14.,.05),(14.3,.10)])
        self.assertEqual([e['name'] for e in events],['起点','相机发现','绕障 1'])

    def test_invalid_loads_do_not_modify_pose_stream(self):
        observer = replay.Observer(replay.Encoder())
        session = replay.view.drive_server.Session('fusion')
        cmd = dict(vx=0.,vy=0.,yaw_rate=0.)
        observer.record(session,cmd,{})
        session.step(0.)
        size = len(observer.encoder.binary)
        for bad in (-.1,float('nan'),float('inf')):
            with self.assertRaisesRegex(ValueError,'Invalid wheel loads'):
                observer.record(session,cmd,dict(front_n=1.,rear_n=bad))
        self.assertEqual(len(observer.encoder.binary),size)
        self.assertEqual(len(observer.rows),1)


if __name__=='__main__':
    unittest.main()
