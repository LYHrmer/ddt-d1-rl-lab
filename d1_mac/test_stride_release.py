"""Verify native training checkpoints, holdouts and paired results."""
import csv
import hashlib
import json
from pathlib import Path
import unittest

import numpy as np

from .quad_world import COURSES
from .stride_audit import FRESH, summarize
from .stride_policy import load

ROOT = Path(__file__).parent/'results/stride'


def read(name):
    return json.loads((ROOT/name).read_bytes())


class ReleaseTests(unittest.TestCase):
    def test_search_and_selection(self):
        for stage, generations in [('fit', 5), ('refine', 3)]:
            folder = ROOT/stage
            report = read(stage+'/fit.json')
            for split, key in [('train','train'), ('validation','selection')]:
                with (folder/(split+'.csv')).open(newline='') as f:
                    rows = list(csv.DictReader(f))
                self.assertEqual(len(rows), report[key])
                self.assertTrue(all(int(row['seed']) < 50100 for row in rows))
                self.assertTrue(all(json.loads(row['switches']) for row in rows))
            with np.load(folder/'search.npz', allow_pickle=False) as archive:
                self.assertEqual(archive['weights'].shape, (generations,12,10))
                winner = report['chosen']['member']
                np.testing.assert_array_equal(archive['options'][winner], load(folder/'policy.json'))
                if stage=='refine':
                    np.testing.assert_array_equal(archive['options'][0], load(ROOT/'fit/policy.json'))
                    np.testing.assert_array_equal(archive['options'][winner], load(ROOT/'policy.json'))

    def test_paired_reports(self):
        for report, policy in [('audit.json','policy.json'),('web.json','web-policy.json')]:
            data = read(report)
            checksum = hashlib.sha256((ROOT/policy).read_bytes()).hexdigest()
            self.assertEqual(data['stride_sha256'], checksum)
            if report == 'web.json':
                self.assertEqual(read('web-training.json')['stride_sha256'], checksum)
            groups = data['groups']
            self.assertEqual(len(groups['independent']['cases']), len(FRESH)*len(COURSES))
            self.assertEqual({(c['new']['seed'],c['new']['name']) for c in groups['independent']['cases']},
                             {(k,n) for k in FRESH for n in COURSES})
            for group in groups.values():
                cases = group['cases']
                for pair in cases:
                    for row in pair.values():
                        for key in ('seed','name','speed','layout','switches'):
                            self.assertEqual(row.get(key), pair['old'].get(key))
                        self.assertLessEqual(row['early'], row['lifted'])
                        self.assertLessEqual(row['lifted'], row['targets'])
                    if report=='audit.json' and not pair['old'].get('switches'):
                        self.assertEqual(pair['old'], pair['new'])
                for arm in cases[0]:
                    self.assertEqual(summarize([c[arm] for c in cases]), group['stats']['total'][arm])
        row = read('audit.json')['groups']['switches']['stats']['total']
        self.assertEqual(row['new']['stable'], 12)
        self.assertGreaterEqual(row['new']['rear_early'], row['old']['rear_early'])
        self.assertGreaterEqual(row['new']['early'], row['old']['early'])

    def test_cruise(self):
        for name in ('sprint.json','web-speed.json'):
            records = read(name)
            fast = next(r for r in records['records'] if r['target_mps']==5.)
            self.assertAlmostEqual(fast['cruise_mps'], 5., delta=.02)
            self.assertTrue(fast['stopped'])
            self.assertTrue(all(t['stopped'] and t['turn_entry_mps']<=1.05 for t in records['direction_changes']))
