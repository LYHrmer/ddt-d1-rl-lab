"""Regression design, physically matched routes and fail-closed score accounting."""
from collections import Counter
import csv
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np

from . import curriculum_audit as audit


class CurriculumAuditTests(unittest.TestCase):
    def test_reference_population(self):
        self.assertEqual(audit.digest(audit.BASELINE),audit.REFERENCE)
        cases = audit.standard()
        self.assertEqual(len({m['case'] for m in cases}),194)
        clean = [m for m in cases if m['suite']=='clean']
        self.assertEqual(len(clean),192)
        self.assertEqual(sum(m['split']=='fast' for m in clean),48)
        self.assertTrue(all(.75<=m['speed']<=.80 for m in clean if m['split']=='fast'))
        for m in clean:
            self.assertEqual([m[f'rise{i}_mm'] for i in range(1,5)],[50.]*4)
        self.assertEqual({(m['suite'],m['case']) for m in cases if m['suite']!='clean'},
                         {('terrain',6758),('combined',6698)})

    def test_fresh_disjoint_matched_treads_and_camera_sequences(self):
        cases = list(audit.fresh())
        self.assertEqual(cases,list(audit.fresh()))
        self.assertEqual(Counter(m['route'] for m in cases),dict.fromkeys(audit.ROUTES,12))
        self.assertEqual(len({m['case'] for m in cases}),60)
        for k in ('layout','sensor_seed'):
            self.assertTrue({m[k] for m in cases}.isdisjoint({m[k] for m in audit.stress.cases()}))
        for route in audit.ROUTES:
            group = [m for m in cases if m['route']==route]
            self.assertEqual(Counter(m['split'] for m in group),dict(low=4,mid=4,fast=4))
            for m in group:
                self.assertTrue(all(.265<=g<=.345 for g in m['gaps_m']))
                self.assertAlmostEqual(m['window_end_m']-m['window_start_m'],sum(m['gaps_m'])+.5)
                if route=='irregular':
                    self.assertTrue(all(.052<=h<=.082 for h in m['heights_m']))
                else:
                    self.assertEqual(m['heights_m'],(int(route[-2:])*.001,)*4)
        for i in range(12):
            group = cases[5*i:5*i+5]
            self.assertEqual(len({(m['start'],m['speed'],m['sensor_seed'],m['gaps_m'])
                                  for m in group}),1)
        mixed = next(m for m in cases if m['route']=='irregular')
        world,_ = audit.route_world(mixed)
        self.assertEqual(len(world.edges),4)
        self.assertAlmostEqual(world.edges[0][0],6.3)
        self.assertAlmostEqual(world.edges[-1][1],sum(mixed['heights_m']))

    def test_missing_speed_and_clearance_stay_missing(self):
        r = dict(park_pass=1,active_pass=1,stalled=0,case=101,rear23_free=1,rear23_positive_edge=1,
                 rear2_edge_mm=12.,rear3_edge_mm=16.,abs_bias_pct=2.)
        r[audit.HIT] = r[audit.STRICT] = 1
        missed = dict.fromkeys(r,0)
        missed.update(case=102,stalled=1,rear2_edge_mm=-2.,rear3_edge_mm=None,abs_bias_pct=None)
        result = audit.metrics([r,missed])
        self.assertEqual((result['trials'],result[audit.HIT],result['missed']),(2,1,[102]))
        self.assertEqual(result['rear2_edge_mm'],dict(valid=2,minimum=-2.,mean=5.))
        self.assertEqual(result['rear3_edge_mm']['valid'],1)
        self.assertEqual(result['abs_bias_pct']['valid'],1)
        self.assertIsNone(audit.metrics([missed])['rear3_edge_mm']['mean'])

    def test_same_actor_matches_legacy_terrain_and_stress_csv(self):
        for key,design,case in [('terrain',audit.terrain.cases,54),('stress',audit.stress.cases,60)]:
            m = next(m for m in design() if m['case']==case)
            rows,steps = audit.pair((audit.BASELINE,m))
            self.assertEqual(rows[0],dict(rows[1],mode='before'))
            self.assertEqual(len(steps),8)
            with TemporaryDirectory() as folder:
                out = Path(folder)
                audit.save(out,key,[m],{case:(rows,steps)},{})
                summary = json.loads((out/'summary.json').read_text())
                counts = summary['routes'][m['route']]
                self.assertEqual(counts['before'],counts['after'])
                with (out/'episodes.csv').open() as stream:
                    trial = list(csv.DictReader(stream))[1]
                with (audit.ROOT/key/'episodes.csv').open() as stream:
                    prior = next(r for r in csv.DictReader(stream)
                                 if r['mode']=='after' and int(r['case'])==case)
                self.assertEqual(list(trial),list(prior))
                for name in ('hit','park_pass','active_pass','seed','layout','speed','start','case'):
                    self.assertEqual(trial[name],prior[name])
                for name in ('traverse_mps','traverse_rmse_mps','x_end'):
                    if prior[name]:
                        np.testing.assert_allclose(float(trial[name]),float(prior[name]),atol=1.e-8)
                with self.assertRaises(ValueError):
                    audit.save(out,key,[dict(m,speed=m['speed']+.01)],{case:(rows,steps)},{})


if __name__=='__main__':
    unittest.main()
