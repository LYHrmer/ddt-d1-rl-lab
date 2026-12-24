"""Protect the training split, paired reports and published policy identities."""
import csv
import hashlib
import json
from pathlib import Path
import unittest

import numpy as np

from .quad_world import COURSES
from .relay_policy import load
from .relay_audit import FRESH, summarize

ROOT = Path(__file__).parent/'results/relay'


def read(name):
    return json.loads((ROOT/name).read_text())


class RelayReleaseTests(unittest.TestCase):
    def test_search(self):
        for stage, generations in [('fit', 5), ('refine', 4)]:
            folder = ROOT/stage
            fit = read(stage+'/fit.json')
            for name, key in [('train', 'train'), ('validation', 'selection')]:
                with (folder/(name+'.csv')).open(newline='') as stream:
                    rows = list(csv.DictReader(stream))
                self.assertEqual(len(rows), fit[key])
                self.assertTrue(all(int(row['seed']) < 48100 for row in rows))
            with np.load(folder/'search.npz', allow_pickle=False) as data:
                self.assertEqual(data['weights'].shape, (generations, 12, 14))
                np.testing.assert_array_equal(data['options'][fit['chosen']['member']], load(folder/'policy.json'))
        np.testing.assert_array_equal(load(ROOT/'refine/policy.json'), load(ROOT/'policy.json'))

    def test_reports(self):
        for report, policy in [('audit.json', 'policy.json'), ('web.json', 'web-policy.json')]:
            data = read(report)
            self.assertEqual(data['relay_sha256'], hashlib.sha256((ROOT/policy).read_bytes()).hexdigest())
            groups = data['groups']
            self.assertEqual(len(groups['independent']['cases']), len(FRESH)*len(COURSES))
            self.assertEqual({(r['new']['seed'], r['new']['name']) for r in groups['independent']['cases']},
                             {(k, name) for k in FRESH for name in COURSES})
            for group in groups.values():
                pairs = group['cases']
                for pair in pairs:
                    for key in ('seed', 'name', 'speed', 'layout', 'switches'):
                        self.assertTrue(all(row.get(key) == pair['old'].get(key) for row in pair.values()))
                    for row in pair.values():
                        self.assertLessEqual(row['early'], row['lifted'])
                        self.assertLessEqual(row['lifted'], row['targets'])
                for arm in pairs[0]:
                    self.assertEqual(summarize([pair[arm] for pair in pairs]), group['stats']['total'][arm])
            hard = [r['new'] for r in groups['speed']['cases'] if r['new']['seed'] == 43202 and
                    (r['new']['name'], r['new']['speed']) in [('quad_split', .52), ('quad_cross', .52),
                                                             ('quad_cross', .68)]]
            self.assertEqual(sum(r['stable'] for r in hard), 3)
        switches = read('audit.json')['groups']['switches']['cases']
        self.assertEqual(len(switches), 12)
        self.assertEqual(sum(c['new']['stable'] for c in switches if c['new']['seed'] == 43202), 4)

    def test_sprint(self):
        for name in ('sprint.json', 'web-speed.json'):
            data = read(name)
            fast = next(r for r in data['records'] if r['target_mps'] == 5.)
            self.assertAlmostEqual(fast['cruise_mps'], 5., delta=.02)
            self.assertLess(abs(fast['final_mps']), .05)
            self.assertTrue(all(r['stopped'] and r['turn_entry_mps'] <= 1.05 for r in data['direction_changes']))
