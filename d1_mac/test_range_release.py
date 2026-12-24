"""Check policy selection, archived references and independent Range evaluations."""
import csv
import hashlib
import json
from pathlib import Path
import unittest

import numpy as np

from . import range_audit as native, web_range
from .range_policy import load
from .relay_audit import summarize
from .support_audit import key
from .support_terrain import summarize as terrain_summary

ROOT = Path(__file__).parent/'results/range'


def read(path):
    return json.loads((ROOT/path).read_bytes())


def sha(path):
    return hashlib.sha256((ROOT/path).read_bytes()).hexdigest()


class RangeRelease(unittest.TestCase):
    def test_search(self):
        fit = read('fit/fit.json')
        selection = read('fit/selection.json')
        quiet = native.verify_screen(read('screen.json'))
        self.assertEqual(len(quiet), 387)
        with np.load(ROOT/'fit/search.npz',allow_pickle=False) as d:
            self.assertEqual(d['probe'].shape,(24,10))
            self.assertEqual(d['generations'].shape,(4,10,10))
            self.assertEqual(d['options'].shape,(7,10))
            initial = d['options'][fit['chosen']['member']]
            final = d['options'][selection['chosen']['member']]
            np.testing.assert_array_equal(initial,load(ROOT/'fit/policy.json'))
            np.testing.assert_array_equal(final,load(ROOT/'fit/selected.json'))
            np.testing.assert_array_equal(final,load(ROOT/'policy.json'))
        self.assertEqual(selection['chosen']['regressions'],0)
        self.assertEqual(selection['chosen']['anchors'],2)
        for split,n in [('train',fit['train']),('validation',fit['selection']),
                        ('regression',selection['evaluations'])]:
            with (ROOT/'fit'/(split+'.csv')).open(newline='') as stream:
                rows = list(csv.DictReader(stream))
            self.assertEqual(len(rows),n)
            self.assertTrue(all(int(r['seed']) < min(native.FRESH) for r in rows))
            self.assertFalse(any(int(r['seed'])==52101 and float(r['speed']) in native.OFFSET for r in rows))
        web = read('web-training.json')
        self.assertEqual(web['range_sha256'],sha('web-policy.json'))
        trials = [r for batch in web['batches'].values() for group in batch['result'].values() for r in group]
        self.assertEqual(len(trials),web['trials'])
        self.assertTrue(all(r['seed']<min(native.FRESH) for r in trials))

    def test_reports(self):
        for platform,policy,plan in [('audit.json','policy.json',native),('web.json','web-policy.json',web_range)]:
            data = read(platform)
            self.assertEqual(data['range_sha256'],sha(policy))
            prev = {key(r['new']): r['new'] for g in read('../support/'+platform)['groups'].values()
                    for r in g['cases']}
            groups = data['groups']
            self.assertEqual(set(groups), set(dict(plan.schedules())))
            for name,expected in plan.schedules():
                group = groups[name]
                cases = group['cases']
                self.assertEqual([key(pair['new']) for pair in cases],list(expected))
                for pair in cases:
                    k = key(pair['old'])
                    if k in prev:
                        self.assertEqual(prev[k],pair['old'])
                    for row in pair.values():
                        self.assertEqual(key(row),k)
                        self.assertEqual(row['layout'],pair['old']['layout'])
                        self.assertLessEqual(row['early'],row['lifted'])
                        self.assertLessEqual(row['lifted'],row['targets'])
                for arm in cases[0]:
                    self.assertEqual(summarize([pair[arm] for pair in cases]),group['stats']['total'][arm])
            if plan is native:
                for pair in groups['ablation']['cases']:
                    self.assertFalse(pair['old']['stable'])
                    self.assertTrue(pair['new']['stable'])
                    self.assertFalse(pair['no_legs']['stable'])
            else:
                failed = [r for r in groups['shifted']['cases'] if not r['old']['stable']]
                self.assertEqual(len(failed),3)
                self.assertTrue(all(r['new']['stable'] for r in failed))
                pitch, = [r for r in groups['variable']['cases'] if key(r['new'])[:3]==('quad_split',52124,.66)]
                self.assertLess(pitch['new']['pitch_deg'],10.)
                self.assertTrue(pitch['new']['stable'])

    def test_speed_sweep(self):
        mac = read('audit.json')['groups']
        web = read('web-approach.json')
        old = read('../support/approach.json')
        for label,speeds in [('approach',native.SPEEDS),('offset',native.OFFSET)]:
            for platform,rows in [('mac',mac[label]['cases']),('web',web[label])]:
                self.assertEqual(tuple(pair['new']['speed'] for pair in rows),speeds)
                if label=='approach':
                    self.assertEqual([r['new'] for r in old[platform]],[r['old'] for r in rows])
                for pair in rows:
                    if platform=='mac':
                        self.assertTrue(pair['new']['stable'])
                    else:
                        self.assertEqual(pair['old'],pair['new'])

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
