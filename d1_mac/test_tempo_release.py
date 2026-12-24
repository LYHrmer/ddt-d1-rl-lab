"""Protect the paired trials, training split and archived weights on both platforms."""
import csv
import hashlib
import json
from pathlib import Path
import unittest

import numpy as np

from .quad_world import COURSES
from .tempo_audit import FRESH, summarize
from .tempo_policy import load
from .tempo_train import ANCHORS,validation_cases

ROOT = Path(__file__).parent/'results/tempo'


def read(file):
    return json.loads((ROOT/file).read_bytes())


class TempoRelease(unittest.TestCase):
    def test_search(self):
        fit = read('fit/fit.json')
        with np.load(ROOT/'fit/search.npz',allow_pickle=False) as d:
            self.assertEqual(d['weights'].shape,(5,10,10))
            count = len(d['options'])
            winner = d['options'][fit['chosen']['member']]
            np.testing.assert_array_equal(winner,load(ROOT/'fit/policy.json'))
            np.testing.assert_array_equal(winner,load(ROOT/'policy.json'))
        for split,key in [('train','train'),('validation','selection')]:
            with (ROOT/'fit'/(split+'.csv')).open(newline='') as stream:
                rows = list(csv.DictReader(stream))
            self.assertEqual(len(rows),fit[key])
            self.assertTrue(all(int(r['seed']) < min(FRESH) for r in rows))
            self.assertTrue(all(json.loads(r['switches']) for r in rows))
        self.assertTrue(set(ANCHORS).issubset(validation_cases()))
        self.assertEqual(len(rows),count*len(validation_cases()))
        for selected in fit['candidates']:
            rr = [r for r in rows if int(r['member'])==selected['member']]
            self.assertEqual(sum(r['stable']=='True' for r in rr),selected['stable'])
            self.assertEqual(sum(int(r['rear']) for r in rr),selected['rear'])
        for batch in read('web-training.json')['batches'].values():
            for trials in batch['result'].values():
                self.assertTrue(all(r['seed']<min(FRESH) for r in trials))

    def test_reports(self):
        for platform,policy in [('audit.json','policy.json'),('web.json','web-policy.json')]:
            data = read(platform)
            checksum = hashlib.sha256((ROOT/policy).read_bytes()).hexdigest()
            self.assertEqual(data['tempo_sha256'],checksum)
            if platform=='web.json':
                self.assertEqual(read('web-training.json')['tempo_sha256'],checksum)
            groups = data['groups']
            self.assertEqual(len(groups['independent']['cases']),len(FRESH)*len(COURSES))
            self.assertEqual({(c['new']['seed'],c['new']['name']) for c in groups['independent']['cases']},
                             {(k,n) for k in FRESH for n in COURSES})
            for group in groups.values():
                cases = group['cases']
                for pair in cases:
                    for row in pair.values():
                        for k in ('layout','name','seed','speed','switches'):
                            self.assertEqual(row.get(k),pair['old'].get(k))
                        self.assertLessEqual(row['early'],row['lifted'])
                        self.assertLessEqual(row['lifted'],row['targets'])
                    if not pair['new'].get('switches'):
                        self.assertEqual(pair['old'],pair['new'])
                for arm in cases[0]:
                    self.assertEqual(summarize([pair[arm] for pair in cases]),group['stats']['total'][arm])
            category,seed,speed = ('mixed_speed',50123,.67) if platform=='audit.json' else ('switches',48131,.52)
            target = next(c for c in groups[category]['cases'] if c['old']['seed']==seed
                          and c['old']['speed']==speed and c['old']['name']==('quad_cross' if seed==50123 else 'quad_split'))
            self.assertFalse(target['old']['passed'])
            self.assertTrue(target['new']['stable'])

    def test_sprint(self):
        for name in ('sprint.json','web-speed.json'):
            result = read(name)
            fast = next(r for r in result['records'] if r['target_mps']==5.)
            self.assertAlmostEqual(fast['cruise_mps'],5.,delta=.02)
            self.assertTrue(fast['stopped'])
            self.assertTrue(all(t['stopped'] and t['turn_entry_mps']<=1.05 for t in result['direction_changes']))
