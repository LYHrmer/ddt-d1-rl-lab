from pathlib import Path
import tempfile
import unittest

from .mixed_eval import write_csv
from .smooth_audit import cases
from .smooth_select import BANDS, development, failures, ranked, summarize


class SelectionTest(unittest.TestCase):
    def setUp(self):
        self.rows = [dict(stage='screen', band=b,active=1,park=1,hit=1,air=56,support=90,
                          pitch=15.,std=.14,span=.61,bias=1.,rmse=.14,up=80.,edge=-5.,
                          up2=6.,edge2=1.,up3=4.,edge3=2.) for b in BANDS for _ in range(3)]

    def test_cases_are_disjoint(self):
        held = {(p,v,x) for regression in (True,False) for _,(_,v,_,p,x) in cases(regression)}
        for extra,count in ((False,54),(True,108)):
            dev = list(development(extra))
            self.assertEqual(len(dev),count)
            for b,p,v,x in dev:
                self.assertNotIn((p,v,x),held)
                held.add((p,v,x))
                lo,hi = BANDS[b]
                self.assertTrue(lo<=v<=hi and -.35<=x<=.35)
                self.assertIn(p,(41,42,43))

    def test_retries_do_not_improve_cost_or_hide_failures(self):
        original = summarize(self.rows)
        for k in ('active','park','hit','air','support'):
            improved = [r|dict(pitch=7.,up2=0.,up3=0.,edge2=25.,edge3=25.) for r in self.rows]
            retry = self.rows[0]|dict(stage='retry',pitch=55.)|{k:0}
            altered = summarize(improved+[retry])
            self.assertEqual(altered['cost'],summarize(improved)['cost'])
            self.assertLess(altered['cost'],original['cost'])
            self.assertEqual(ranked(dict(old=original,new=altered))[0],'old')

    def test_cost_tracks_main_goals(self):
        base = summarize(self.rows)
        for i,k,v in [(0,'pitch',14.),(0,'std',.12),(8,'up2',1.),(8,'up3',3.),
                      (8,'edge2',4.),(8,'edge3',8.)]:
            rows = list(self.rows)
            rows[i] = rows[i]|{k:v}
            self.assertLess(summarize(rows)['cost'],base['cost'])

    def test_unique_missed_speed_or_active(self):
        with tempfile.TemporaryDirectory() as d:
            path = Path(d)
            (path/'train').mkdir()
            row = dict(seed=42,speed=.78,x=.01,band='fast',hit=0)
            write_csv(path/'train/sampled.csv',[row,row,row|dict(seed=43),row|dict(hit=1,seed=41)])
            self.assertEqual(failures(path),[('fast',42,.78,.01),('fast',43,.78,.01)])


if __name__=='__main__':
    unittest.main()
