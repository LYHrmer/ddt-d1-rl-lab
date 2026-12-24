"""Cross-check the released policies, episode manifests and independent layouts."""
import csv
import hashlib
import json
from pathlib import Path
import unittest

import numpy as np

from .quad_policy import load
from .quad_audit import FINAL,FRESH
from .quad_world import COURSES

ROOT=Path(__file__).parent/'results/quad'


def read(path):
    return json.loads((ROOT/path).read_text())


def sha(path):
    return hashlib.sha256((ROOT/path).read_bytes()).hexdigest()


class ReleaseTests(unittest.TestCase):
    def test_training_records_and_independent_seeds(self):
        for fit,archive,output,train,selection,holdout in (
            ('fit','search','first-policy','training','validation',FRESH),
            ('hard','hard','policy','hard','hard_validation',FINAL)
        ):
            report=read(fit+'.json')
            for metric,file in [('train',train),('selection',selection)]:
                with (ROOT/(file+'.csv')).open(newline='') as f:
                    records=list(csv.DictReader(f))
                self.assertEqual(len(records),report[metric])
                seeds={int(r['seed']) for r in records}
                self.assertTrue(seeds.isdisjoint(holdout))
                self.assertTrue(seeds.isdisjoint(FINAL))
            with np.load(ROOT/(archive+'.npz'),allow_pickle=False) as data:
                np.testing.assert_array_equal(data['options'][report['chosen']['member']],
                                              load(ROOT/(output+'.json')))

    def test_geometry_and_denominators(self):
        for file,weights,seeds in [('first-audit','first-policy',FRESH),('audit','policy',FINAL)]:
            report=read(file+'.json')
            self.assertEqual(report['quad_sha256'],sha(weights+'.json'))
            group=report['groups']['independent']
            self.assertEqual({(r['quad']['name'],r['quad']['seed']) for r in group['cases']},
                             {(name,i) for i in seeds for name in COURSES})
            for batch in report['groups'].values():
                for case in batch['cases']:
                    self.assertEqual(len({r['layout'] for r in case.values()}),1)
                    for r in case.values():
                        self.assertEqual(len(r['events']),r['targets'])
                        self.assertLessEqual(r['lifted'],r['aligned'])
                        self.assertLessEqual(r['aligned'],r['targets'])
                        self.assertTrue(not r['stable'] or r['passed'])

    def test_replays_and_browser(self):
        report=read('audit.json')
        recorded=read('replay/metrics.json')
        self.assertEqual(recorded['quad_sha256'],report['quad_sha256'])
        for pair in report['groups']['default']['cases']:
            scene=recorded['courses'][pair['quad']['name']]
            self.assertEqual(scene['current']['audit'],pair['quad'])
            self.assertEqual(scene['previous']['audit'],pair['summit'])
        web=read('web.json')
        self.assertEqual(web['quad_sha256'],sha('web-policy.json'))
        self.assertEqual(len(web['groups']['independent']['cases']),48)
