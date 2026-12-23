"""Check the paired stress routes and provenance of the public replay bundle."""
import csv
import json
import unittest
from collections import Counter
from pathlib import Path

import numpy as np

from . import continuous_stress as stress
from .continuous_policy import BASELINE, velocity
from .d435_run import digest
from .mixed_scene import course
from .terrain_replay import ROUTES

ROOT = Path(__file__).parent/'results'/'continuous'


def report(name):
    return json.loads((ROOT/(name+'.json')).read_text())


class StressTests(unittest.TestCase):
    def test_paired_approaches(self):
        cases = list(stress.cases())
        self.assertEqual(cases, list(stress.cases()))
        self.assertEqual({m['case'] for m in cases}, set(range(1,109)))
        self.assertEqual(Counter(m['route'] for m in cases), dict.fromkeys(stress.ROUTES,12))
        for j in range(12):
            group = cases[j*9:j*9+9]
            self.assertEqual(len({(m['sensor_seed'],m['speed'],m['start']) for m in group}),1)
            irregular = next(m for m in group if m['route']=='irregular')
            self.assertTrue(all(.048<=h<=.071 for h in irregular['heights_m']))
            self.assertTrue(all(.27<=d<=.34 for d in irregular['gaps_m']))

    def test_profiles(self):
        for key in ('rollers','dip','speed_bumps'):
            panels = stress.panels(key,41)
            world = course('plain',approach=panels)
            np.testing.assert_allclose(world.profile[1:-1],panels)
            self.assertFalse(world.edges)
        for points in [[(1,0),(1,0)],[(1,0),(2,.1)],[(2,0),(3,np.nan),(4,0)]]:
            with self.assertRaises(ValueError):
                course('mixed',approach=points)
        with self.assertRaises(ValueError):
            course('mixed',stair_geometry=((.06,)*4,(5.,)*3))

    def test_summaries_from_paired_rows(self):
        for suite in ('terrain','stress'):
            archive = report(suite+'/summary')
            with (ROOT/suite/'episodes.csv').open() as source:
                rows = list(csv.DictReader(source))
            self.assertEqual(len(rows),2*archive['trials'])
            for a,b in zip(rows[::2],rows[1::2],strict=True):
                self.assertEqual((a['mode'], b['mode']),stress.MODES)
                for k in ('case','route','speed','start','layout','heights_m','gaps_m','sensor_seed'):
                    self.assertEqual(a.get(k),b.get(k))
            for key,stats in archive['routes'].items():
                for arm in stress.MODES:
                    group = [r for r in rows if r['route']==key and r['mode']==arm]
                    self.assertEqual(len(group),stats[arm]['trials'])
                    for field in ('hit','park_pass','active_pass','false_lift'):
                        if stats[arm][field] is not None:
                            self.assertEqual(sum(int(r[field]) for r in group),stats[arm][field])

    def test_artifacts_share_checkpoint(self):
        model = ROOT/'fit'/'final.npz'
        self.assertIsNotNone(velocity(model))
        sha = digest(model)
        self.assertEqual(report('fit/fit')['sha256'],sha)
        for name in ('audit/audit','stress/summary','terrain/summary',
                     'trace/trace6758','trace/trace6698','replay/6758/demo','replay/6698/demo'):
            meta = report(name)
            self.assertEqual(meta['before_sha256'],digest(BASELINE))
            self.assertEqual(meta['after_sha256'],sha)
        player = report('replay/terrain/demo')
        self.assertEqual(player['after_sha256'],sha)
        self.assertEqual(set(player['scenes']),set(ROUTES))
        for key,scene in player['scenes'].items():
            self.assertEqual(player['cases'][key]['case'],scene['result']['case'])
            self.assertEqual(len(scene['risers']),4)
