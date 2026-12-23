"""Cross-check released split runs without retraining or decoding the visual meshes."""
import csv
import json
from pathlib import Path
import unittest

import numpy as np

from .d435_run import digest
from .split_audit import BASELINE, cases
from .split_select import development, rank
from .split_train import BANDS

ROOT = Path(__file__).parent/'results/split'


def table(path):
    with (ROOT/path).open(newline='') as f:
        return list(csv.DictReader(f))


def load(name):
    return json.loads((ROOT/name).read_text())


class SplitRelease(unittest.TestCase):
    def test_frozen_weights_and_balanced_selection(self):
        report = load('selection.json')
        self.assertEqual(report['baseline'],digest(BASELINE))
        self.assertEqual(report['sha256'],digest(ROOT/'split.npz'))
        self.assertEqual(report['hashes'][report['selected']],report['sha256'])
        for name,sha in report['hashes'].items():
            self.assertEqual(digest(ROOT/'train'/f'{name}.npz'),sha)
        dev = table('development.csv')
        for stage in ('screen','challenge'):
            step = report[stage]
            self.assertEqual(rank(step['scores']),step['ranked'])
            for name in step['ranked']:
                self.assertEqual({(r['band'],int(r['seed']),float(r['speed']),float(r['x']))
                                  for r in dev if r['policy']==name and r['stage']==stage},
                                 set(development(stage=='challenge')))
        self.assertEqual(set(report['challenge']['ranked']),set(report['screen']['ranked'][:4]))
        self.assertEqual(report['selected'], report['challenge']['ranked'][0])
        self.assertEqual(len(dev),14*72+4*162)

    def test_retry_filter_and_final_lock(self):
        from .split_guard import retry_starts
        from .split_select import read
        g = load('guard/guard.json')
        self.assertTrue(g['qualified'])
        self.assertEqual(g['sha256'],digest(ROOT/'guard/split.npz'))
        self.assertEqual(g['sha256'],g['hashes'][g['selected']])
        self.assertEqual(g['selected'],rank(g['eligible'])[0])
        starts = set(retry_starts(ROOT))
        checks = table('guard/checks.csv')
        self.assertEqual(len(starts),101)
        for name in g['hashes']:
            group = [r for r in checks if r['policy']==name and r['stage']=='retry']
            self.assertEqual({(r['band'],int(r['seed']),float(r['speed']),float(r['x']))
                              for r in group},starts)
            self.assertEqual(g['retry'][name]['hit'],sum(int(r['hit']) for r in group))
            if name in g['eligible']:
                self.assertTrue(all(int(r['hit']) for r in group))
                self.assertFalse(any(g['eligible'][name]['safety']))
        left,right = [read(ROOT/'train'/f'{k}.npz') for k in g['parents']]
        for pct in (25,50,75):
            path = ROOT/'guard'/f'blend_{pct}.npz'
            self.assertEqual(digest(path),g['hashes'][path.stem])
            np.testing.assert_array_equal(read(path),pct/100*left+(1-pct/100)*right)

    def test_training_distribution_and_disjoint_starts(self):
        cfg = load('train/training.json')
        self.assertEqual(cfg['baseline'],digest(BASELINE))
        runs = table('train/sampled.csv')
        self.assertEqual(len(runs),96*16*2)
        self.assertEqual(cfg['episodes'],len(runs))
        dev = {(p,v,x) for extra in (False,True) for _,p,v,x in development(extra)}
        test = {(p,v,x) for _,(_,v,_,p,x) in cases()}
        self.assertFalse(test & dev)
        for a,b in zip(runs[::2],runs[1::2]):
            self.assertEqual((a['sign'],b['sign']),('1','-1'))
            for k in ('update','band','speed','seed','x','source'):
                self.assertEqual(a[k],b[k])
            self.assertNotIn((int(a['seed']),float(a['speed']),float(a['x'])),test|dev)
            if int(a['source']):
                earlier = runs[int(a['source'])-1]
                self.assertEqual(earlier['band'],a['band'])
                self.assertLess(int(earlier['update']),int(a['update']))
        for name,count in zip(BANDS,(1344,960,768)):
            self.assertEqual(sum(r['band']==name for r in runs),count)
            self.assertEqual(cfg['bands'][name],count)

    def test_paired_summaries_and_contact_accounting(self):
        for prefix,regression in (('',False),('regression/',True)):
            stats = load(prefix+'summary.json')
            self.assertEqual(stats['before_sha256'],digest(BASELINE))
            self.assertEqual(stats['after_sha256'],digest(ROOT/'guard/split.npz'))
            suite = dict(cases(regression))
            pairs = table(prefix+'pairs.csv')
            self.assertEqual(len(pairs),len(suite))
            self.assertEqual({int(r['case']) for r in pairs},set(suite))
            for row in pairs:
                self.assertEqual((row['source'],float(row['speed']),float(row['offset']),
                                  int(row['seed']),float(row['start'])),suite[int(row['case'])])
                for arm in ('before_','after_'):
                    for field in ('impulse_ns','upward_impulse_ns'):
                        total = row[arm+('total_impulse_ns' if field=='impulse_ns' else field)]
                        if total:
                            self.assertAlmostEqual(float(total), sum(float(row[f'{arm}{a}{n}_{field}'])
                                for a in ('front','rear') for n in range(1,5)),places=8)
            for label in ('all',*BANDS):
                group = [r for r in pairs if label=='all' or r['split']==label]
                for arm in ('before','after'):
                    s = stats[label][arm]
                    for k in ('active_pass','active_traverse_within_10pct','within','overspeed','underspeed'):
                        self.assertEqual(s[k],sum(int(r[arm+'_'+k]) for r in group))
                    for k in ('bias_mps','traverse_rmse_mps','total_impulse_ns','upward_impulse_ns'):
                        values = [float(r[arm+'_'+k]) for r in group if r[arm+'_'+k]]
                        self.assertEqual(len(values),s[k]['valid'])
                        self.assertAlmostEqual(float(np.mean(values)),s[k]['mean'])

    def test_replay_matches_episodes_and_all_risers(self):
        replay = load('demo.json')
        self.assertEqual(replay['split'],load('cases.json'))
        episodes = {(int(r['case']),r['mode']):r for r in table('episodes.csv')}
        risers = {(int(r['case']),r['mode'],int(r['step'])):r for r in table('risers.csv')}
        for name,case in replay['split'].items():
            for mode,w in [('before',BASELINE),('after',ROOT/'guard/split.npz')]:
                self.assertEqual(replay[mode+'_sha256'],digest(w))
                row = replay['scenes'][name][mode]
                self.assertEqual(row['verified_pixels'],row['exposures']*1080)
                ref = episodes[case['case'],mode]
                for k in ('start','speed','active_pass','traverse_mps','traverse_rmse_mps'):
                    self.assertAlmostEqual(row['result'][k],float(ref[k]))
                self.assertEqual(len(row['risers']),4)
                for step in row['risers']:
                    ref = risers[case['case'],mode,step['step']]
                    for k,v in step.items():
                        if v is None:
                            self.assertEqual(ref[k],'')
                        else:
                            self.assertAlmostEqual(v,float(ref[k]))


if __name__=='__main__':
    unittest.main()
