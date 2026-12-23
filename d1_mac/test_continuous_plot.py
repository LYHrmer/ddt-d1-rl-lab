"""The D1 sweep chart must distinguish failed lifts, speed misses and stalls."""
import csv
import json
import math
from pathlib import Path
import tempfile
import unittest

from . import continuous_plot as chart


def example():
    scores,rows = {},[]
    for case,suite,step,_ in chart.CASES:
        scores[f'anchor_{case}'] = dict(trials=1,before=dict(active_pass=0,stalled=1,**{chart.HIT:0}),
                                      after=dict(active_pass=1,stalled=0,**{chart.HIT:1}))
        sweep = scores[f'sweep_{case}'] = dict(trials=36)
        for speed_index,speed in enumerate(chart.SPEEDS):
            row = dict(center=case,suite=suite,case=6964+speed_index,speed=speed,start=.2,
                       distance_m=1.8,seed=42,noise_seed=3,sensor_seed=4,
                       rise1_mm=51,rise2_mm=53,rise3_mm=52,rise4_mm=48,
                       tread1_mm=292,tread2_mm=290,tread3_mm=295)
            for j,mode in enumerate(chart.MODES):
                stalled = speed_index==(8 if not j else 14)
                active = not stalled and speed_index!=19
                wave = math.sin(speed_index/3+j*.25)
                error = -.13 if speed_index==3 else .06*wave
                r = {chart.HIT:int(active and abs(error)<=.10),'active_pass':int(active),
                     'stalled':int(stalled),'uncrossed_step':str(step) if stalled else '',
                     'traverse_mps':'' if stalled else speed*(1+error),
                     f'front{step}_flex_rad':.3+.03*wave+.01*j,
                     f'rear{step}_lead_ms':260 if stalled else round(130+40*wave-15*j),
                     f'rear{step}_edge_mm':'' if stalled else 10+14*wave+3*j}
                row.update({mode+'_'+k:v for k,v in r.items()})
                counts = sweep.setdefault(mode,dict(stalled=0,active_pass=0,**{chart.HIT:0}))
                for k in counts:
                    counts[k] += r[k]
            rows.append(row)
    return scores,rows


def fixture(out):
    scores,rows = example()
    (out/'scores.json').write_text(json.dumps(scores))
    (out/'sweep').mkdir()
    with (out/'sweep/curve.csv').open('w',newline='') as f:
        writer = csv.DictWriter(f,fieldnames=sorted(rows[0].keys() | rows[-1].keys()))
        writer.writeheader()
        writer.writerows(rows)


class ContinuousPlotTests(unittest.TestCase):
    def test_failures_and_missing_measurements(self):
        panel,_ = chart.data(*example())
        label,statuses,values = panel['before']
        self.assertEqual(label,'卡阶')
        self.assertEqual(statuses[8],('卡阶','3'))
        self.assertTrue(math.isnan(values[0,8]))
        self.assertTrue(math.isnan(values[3,8]))
        self.assertEqual(values[2,8],260)
        self.assertEqual(statuses[19][0],'未主动通过')
        self.assertEqual(statuses[3][0],'主动通过但车速超差')
        self.assertAlmostEqual(values[0,3],-13.)

    def test_reject_incomplete_or_inconsistent_data(self):
        scores,rows = example()
        with self.assertRaisesRegex(ValueError,'Incomplete'):
            list(chart.data(scores,rows[:-1]))
        for k,value,reason in [('speed',.46,'speed grid'),('sensor_seed',9,'Changing conditions'),
                               ('before_active_pass',0,'Counts disagree'),('before_traverse_mps',.7,'flags')]:
            with self.subTest(k=k),self.assertRaisesRegex(ValueError,reason):
                list(chart.data(scores,[dict(rows[0],**{k:value}),*rows[1:]]))

    def test_png(self):
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp)
            fixture(out)
            dest = chart.plot(out)
            self.assertEqual(dest,out/'continuous.png')
            self.assertEqual(dest.read_bytes()[:8],b'\x89PNG\r\n\x1a\n')


if __name__=='__main__':
    unittest.main()
