"""Integrity of paired rollouts, local grid, playback and frame timing."""
import csv
import json
import unittest

import numpy as np

from . import curriculum_replay as view


class CurriculumReplayTests(unittest.TestCase):
    def rows(self):
        with (view.BASELINE.parent.parent/'terrain/episodes.csv').open() as source:
            return list(csv.DictReader(source))

    def test_prefer_recovery_and_track_denominator(self):
        rows = self.rows()
        pair,counts = view.select(rows,'stairs_70')
        self.assertEqual(counts['before']['hit'],0)
        self.assertEqual(counts['after']['hit'],1)
        self.assertEqual(counts['after']['n'],6)
        self.assertEqual(pair['after']['hit'],'1')
        self.assertEqual(pair['before']['hit'],'0')
        self.assertEqual(pair['before']['case'],pair['after']['case'])
        selected,_ = view.select(rows,'stairs_100')
        self.assertEqual(selected['after']['hit'],'0')
        with self.assertRaises(ValueError):
            view.select(rows+[pair['after']],'stairs_70')
        pair['after']['speed']='.789'
        with self.assertRaises(ValueError):
            view.select(rows,'stairs_70')

    def test_prioritize(self):
        outcomes = {route:{a:dict(result=dict(hit=(route=='stairs_80' and a=='after')))
                           for a in view.ARMS} for route in view.ROUTES}
        report = dict(cases=dict(view.ROUTES),scenes=outcomes)
        scenes = dict(view.ROUTES)
        view.prioritize(report,scenes)
        for d in (scenes,report['cases'],report['scenes']):
            self.assertEqual(next(iter(d)),'stairs_80')
            self.assertEqual(set(d),set(view.ROUTES))

    def test_grid_unknown_and_measured(self):
        h = np.full(view.SHAPE,np.nan)
        q = np.zeros(view.SHAPE)
        age = np.full(view.SHAPE,np.inf)
        self.assertEqual(set(view.quantize(h,q,age)),{255})
        h[25:30]=-.4
        h[28]=-.32
        h[29]=.15
        q[25:30]=1.
        age[25:30]=.06
        q[28,1]=0.
        age[28,2]=np.inf
        codes = np.frombuffer(view.quantize(h,q,age),dtype=np.uint8).reshape(view.SHAPE)
        self.assertEqual(codes[27,0],60)
        self.assertEqual(list(codes[28,:3]),[100,255,255])
        self.assertEqual(codes[29,0],254)
        with self.assertRaises(ValueError):
            view.quantize(h[:-1],q,age)

    def test_measured_trajectory_and_clock(self):
        pair,_ = view.select(self.rows(),'stairs_60')
        m = next(m for m in view.terrain.cases() if m['case']==int(pair['after']['case']))
        geometry = ((.06,)*4,(.30,)*3)
        world = view.terrain.course('stairs',seed=m['layout'],grade=0.,d435=True,stair_geometry=geometry)
        driver = view.MapRecorder(view.terrain.TimingDriver(m['seed'],view.BASELINE,d435=True),'after')
        frames,record = view.reproduce(driver,world,m,saved=pair['after'])
        self.assertEqual(record['ticks'],len(frames))
        self.assertEqual(driver.times,sorted(set(driver.times)))
        self.assertEqual(len(driver.tiles),len(driver.times)*np.prod(view.SHAPE))
        self.assertEqual(set(driver.tiles[:np.prod(view.SHAPE)]),{255})
        self.assertGreater(record['map_updates'],20)
        sequence,preview = view.timeline(dict(focus=90,after=record,before=record))
        times = [r['ms'] for r in sequence]
        self.assertEqual(times,sorted(set(times)))
        self.assertEqual(times[0],0)
        self.assertLessEqual(preview,times[-1])
        self.assertEqual(times[-1],(len(frames)-1)*view.STEP_MS)
        json.dumps(record,allow_nan=False)

    def test_engine_and_controls(self):
        output = view.player((view.HERE/'robust_replay.html').read_text())
        self.assertIn("arms=['after','before']",output)
        self.assertIn('window.d1=',output)
        self.assertIn('D435 局部高程图',output)
        self.assertIn('new Uint8Array(buffer,m.offset',output)
        self.assertIn('width:spanY',output)
        for marker in ('__D1_META__','__D1_GZIP__','__THREE_LICENSE__','__THREE_MODULE__'):
            self.assertEqual(output.count(marker),1)


if __name__=='__main__':
    unittest.main()
