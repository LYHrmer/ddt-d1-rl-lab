"""Exercise verified reuse, fallback and the published release on all paired records."""
import csv
import json
from pathlib import Path
import unittest
from unittest.mock import patch

from . import efficient_audit as ev, efficient_reference as ref
from .d435_run import digest
from .efficient_rollout import velocity

ROOT = Path(__file__).parent/'results/efficient'


def read(name):
    with (ROOT/name).open(newline='') as f:
        return list(csv.DictReader(f))


class PairedEvaluationTests(unittest.TestCase):
    def test_never_reuse_after_live_mismatch(self):
        specs = list(ref.cases())
        entries = {ev.key(m):0 for m in specs}
        with patch.object(ref,'archives',return_value=(entries,dict(compatible=True))), \
             patch.object(ev,'run',return_value=([[0]]*11+[[1]],0)):
            cache,info = ev.verify(None,specs,None,False)
            self.assertFalse(cache)
            self.assertFalse(info['compatible'])
            self.assertIn('Live mismatch',info['reason'])
        with patch.object(ref,'archives',side_effect=AssertionError):
            cache,info = ev.verify(None,specs,None,True)
            self.assertFalse(cache)
            self.assertEqual(info['checks'],0)

    def test_paired_noise_and_fresh_split(self):
        train = {int(r['noise_seed']) for k in ['training','development']
                 for r in read(f'fit/{k}.csv')}
        used = {m['noise_seed'] for m in ref.cases()}
        fresh = list(ev.fresh())
        seeds = {m['noise_seed'] for m in fresh}
        self.assertEqual(len(seeds),24)
        self.assertTrue(seeds.isdisjoint(train|used))
        for seed in seeds:
            rows = [m for m in fresh if m['noise_seed']==seed]
            self.assertEqual([m['suite'] for m in rows],list(ev.prior.SCENARIOS))
            for k in ('speed','start','seed','sensor_seed','split','case'):
                self.assertEqual(len({r[k] for r in rows}),1)
        for b,*_ in ev.audit.BANDS:
            self.assertEqual(sum(r['split']==b for r in fresh),30)

    def test_published_pairs_match_specs_and_both_arms(self):
        meta = list(ref.cases())
        for kind,specs in [('common',meta[:480]),('history',meta[480:]),('fresh',list(ev.fresh()))]:
            pairs = read(kind+'/pairs.csv')
            self.assertEqual([(p['suite'],int(p['case'])) for p in pairs],list(map(ev.key,specs)))
            for filename,count in [('episodes',1),('risers',4),('progress',1)]:
                rows = read(f'{kind}/{filename}.csv')
                self.assertEqual([(r['suite'],int(r['case']),r['mode']) for r in rows],
                                 [(*ev.key(m),mode) for m in specs
                                  for mode in ('before','after') for _ in range(count)])
            self.assertTrue(all(int(r[m+'_'+ev.audit.HIT]) for r in pairs
                                if r['suite']=='clean' for m in ('before','after')))

    def test_measured_release(self):
        report = json.loads((ROOT/'report.json').read_text())
        fit = json.loads((ROOT/'fit/fit.json').read_text())
        self.assertEqual(report['baseline'],digest(ref.BASELINE))
        self.assertEqual(report['policy'],digest(ROOT/'fit/final.npz'))
        self.assertEqual(fit['sha256'],report['policy'])
        self.assertEqual(velocity(ROOT/'fit/final.npz').tolist(),fit['weights'][fit['selected']])
        self.assertNotEqual(report['policy'],report['baseline'])
        self.assertEqual(len(read('fit/training.csv')),fit['training_n'])
        self.assertEqual(len(read('fit/development.csv')),fit['dev_n'])
        for k,n in [('common',480),('fresh',120)]:
            g = report['totals'][k]
            self.assertEqual(g['trials'],n)
            pairs = read(k+'/pairs.csv')
            for mode in ('before','after'):
                self.assertEqual(g[mode][ev.audit.HIT],sum(int(r[mode+'_'+ev.audit.HIT]) for r in pairs))


if __name__=='__main__':
    unittest.main()
