"""Verify the provenance, paired cases and holdouts of the Support release."""
import csv
import hashlib
import json
from pathlib import Path
import unittest

import numpy as np

from .quad_world import COURSES
from .support_audit import FRESH, TARGETS, key, summarize
from .support_policy import load
from .support_train import checks
from .support_speed import SPEEDS
from .support_terrain import summarize as terrain_summary

ROOT = Path(__file__).parent/'results/support'


def read(path):
    return json.loads((ROOT/path).read_bytes())


def sha(path):
    return hashlib.sha256((ROOT/path).read_bytes()).hexdigest()


class SupportRelease(unittest.TestCase):
    def test_search(self):
        fit = read('fit/fit.json')
        with np.load(ROOT/'fit/search.npz',allow_pickle=False) as d:
            self.assertEqual(d['probe'].shape,(32,10))
            for i in range(3):
                self.assertEqual(d[f'gen{i}'].shape,(10,10))
            count = len(d['options'])
            winner = d['options'][fit['chosen']['member']]
            np.testing.assert_array_equal(winner,load(ROOT/'fit/policy.json'))
            np.testing.assert_array_equal(winner,load(ROOT/'policy.json'))
        for split,label in [('train','train'),('validation','selection')]:
            with (ROOT/'fit'/(split+'.csv')).open(newline='') as stream:
                rows = list(csv.DictReader(stream))
            self.assertEqual(len(rows),fit[label])
            self.assertTrue(all(int(r['seed']) < min(FRESH) for r in rows))
        self.assertEqual(len(rows),count*len(checks()))
        for candidate in fit['candidates']:
            rr = [r for r in rows if int(r['member'])==candidate['member']]
            self.assertEqual(sum(r['stable']=='True' for r in rr),candidate['stable'])
            self.assertEqual(sum(int(r['rear']) for r in rr),candidate['rear'])
            self.assertEqual(sum(int(r['early']) for r in rr),candidate['early'])
        self.assertEqual(fit['chosen']['critical'],7)
        web = read('web-training.json')
        self.assertEqual(web['support_sha256'],sha('web-policy.json'))
        total = 0
        for batch in web['batches'].values():
            for trials in batch['result'].values():
                self.assertTrue(all(r['seed']<min(FRESH) for r in trials))
                total += len(trials)
        self.assertEqual(total,web['trials'])

    def test_reports(self):
        for platform,policy in [('audit.json','policy.json'),('web.json','web-policy.json')]:
            data = read(platform)
            self.assertEqual(data['support_sha256'],sha(policy))
            self.assertEqual(data['tempo_sha256'],sha('../tempo/'+policy))
            groups = data['groups']
            archive = read('../tempo/'+platform)
            for name,old in archive['groups'].items():
                if name!='ablation':
                    self.assertEqual({key(c['new']):c['new'] for c in old['cases']},
                                     {key(c['old']):c['old'] for c in groups[name]['cases']},name)
            self.assertEqual(len(groups['fresh']['cases']),len(FRESH)*len(COURSES))
            self.assertEqual({(c['new']['seed'],c['new']['name']) for c in groups['fresh']['cases']},
                             {(k,n) for k in FRESH for n in COURSES})
            self.assertEqual(len(groups['shifted']['cases']),16)
            for group in groups.values():
                cases = group['cases']
                for pair in cases:
                    for row in pair.values():
                        self.assertEqual(key(row),key(pair['old']))
                        self.assertEqual(row['layout'],pair['old']['layout'])
                        self.assertLessEqual(row['early'],row['lifted'])
                        self.assertLessEqual(row['lifted'],row['targets'])
                for arm in cases[0]:
                    self.assertEqual(summarize([pair[arm] for pair in cases]),group['stats']['total'][arm])
            for name,case in zip(('independent','variable'),TARGETS,strict=True):
                target = next(c for c in groups[name]['cases'] if key(c['old'])==case)
                self.assertTrue(target['new']['stable'],(platform,case))
                if name=='independent':
                    self.assertEqual(target['old']['terminal'],'stall')
                elif platform=='web.json':
                    self.assertGreater(target['old']['pitch_deg'],12.)
                    self.assertLess(target['new']['pitch_deg'],12.)

    def test_speed_sweep(self):
        data = read('approach.json')
        for name,file in [('mac','audit.json'),('web','web.json')]:
            rows = data[name]
            self.assertEqual(tuple(pair['new']['speed'] for pair in rows), SPEEDS)
            for pair in rows:
                self.assertEqual(key(pair['new']),key(pair['old']))
                self.assertEqual(key(pair['new'])[:2],TARGETS[0][:2])
                self.assertEqual(pair['new']['layout'],pair['old']['layout'])
            reference = read(file)['groups']['independent']['cases']
            self.assertIn(rows[SPEEDS.index(.60)],reference)

    def test_other_routes(self):
        data = read('terrain.json')
        for name in ('mac','web'):
            stats = terrain_summary(data[name])
            self.assertEqual(stats,data['summary'][name])
            self.assertEqual(stats['identical'],17)
            self.assertEqual(stats['old'],stats['new'])

    def test_sprint(self):
        for name in ('sprint.json','web-speed.json'):
            result = read(name)
            fast = next(r for r in result['records'] if r['target_mps']==5.)
            self.assertAlmostEqual(fast['cruise_mps'],5.,delta=.02)
            self.assertTrue(fast['stopped'])
            self.assertTrue(all(t['stopped'] and t['turn_entry_mps']<=1.05 for t in result['direction_changes']))
