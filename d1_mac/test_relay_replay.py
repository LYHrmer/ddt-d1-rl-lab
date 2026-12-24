"""Verify matched clocks, historical contacts and action diagnostics for #43202."""
import json
import unittest

import numpy as np

from . import relay_replay as replay


class RelayReplayTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        enc = replay.Encoder()
        cls.scenes = [replay.paired(enc,*case) for case in replay.CASES]

    def test_old_trajectories(self):
        archive = json.loads((replay.HERE/'results/traction/audit.json').read_text())
        for i,scene in enumerate(self.scenes):
            a,b = (c['report'] for c in scene['clips'])
            self.assertTrue(a['relay'])
            self.assertFalse(b['relay'])
            self.assertEqual(a['audit']['layout'],b['audit']['layout'])
            if a['audit'].get('switches'):
                group = json.loads((replay.HERE/'results/relay/audit.json').read_text())['groups']['switches']
                pair = next(c for c in group['cases'] if c['new'] == a['audit'])
                self.assertEqual(pair['old'], b['audit'])
                self.assertEqual(b['audit']['terminal'], 'stall')
                self.assertEqual(len(scene['switches']), 7)
                self.assertTrue(a['audit']['stable'])
                continue
            archived = next(c['new'] for c in archive['groups']['speed']['cases']
                            if all(c['new'][k]==b['audit'][k] for k in ('name','seed','speed')))
            self.assertEqual(archived,b['audit'])
            self.assertEqual(b['peak_assist'],[0.,0.])
            if i<2:
                self.assertEqual(b['interference']['piece'],('rock_2','rock_4')[i])
                self.assertEqual(b['interference']['body'],'FL_calf')
                self.assertTrue(np.isfinite(b['interference']['position']).all())
            else:
                self.assertEqual(b['audit']['terminal'],'stall')
                self.assertLess(b['advance_2_5_m'],.04)

    def test_load_and_motion_markers(self):
        for scene in self.scenes:
            for clip in scene['clips']:
                self.assertEqual(len(clip['rows']),clip['report']['ticks']+1)
                for channel,width in [('assist',2),('wheel',2),('load',4),('lift',4),('hub',4)]:
                    values = np.asarray([r[channel] for r in clip['rows']])
                    self.assertEqual(values.shape[1],width)
                    self.assertTrue(np.isfinite(values).all())
            for name,j in [('lift',0),('rear',2)]:
                if name in scene['shots']:
                    row = scene['evidence'][name]['new']
                    self.assertGreater(row['hub'][j],10.)
                    self.assertGreater(row['lift'][j],.05)
                    self.assertLessEqual(row['load'][j],20.)
                    if j==2:
                        self.assertGreater(row['load'][0],20.)
            self.assertGreater(max(scene['clips'][0]['report']['peak_assist']),0.)

    def test_gif_stamps(self):
        scene = self.scenes[0]
        frames,delays = replay.schedule(scene)
        self.assertEqual(len(frames),len(delays))
        self.assertEqual(frames[-1][0],scene['ticks'])
        self.assertEqual({s['key'] for s in self.scenes},{'quad_cross_0.68','quad_cross_0.52','quad_split_0.52',
                                                                  'quad_cross_0.68_switch'})
        for t in scene['shots'].values():
            n = next(i for i,f in enumerate(frames) if f[0]==t)
            self.assertEqual(delays[n],1000)
            self.assertAlmostEqual(delays[n]*frames[n][1],scene['dt'])
        self.assertEqual(scene['shots']['failure'],269)
        self.assertEqual(scene['evidence']['failure']['time_s'],5.38)


if __name__=='__main__':
    unittest.main()
