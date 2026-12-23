"""Check the archived ES pairs, training selection and isolation of held-out approaches."""
import csv
import json
from pathlib import Path
import unittest

import numpy as np

from .d435_run import digest
from .transfer_audit import cases, SCENARIOS, LOCAL
from .transfer_policy import BASELINE
from . import transfer_train, transfer_select

FIT = Path(__file__).parent/'results/transfer/fit'


def read(stem):
    with (FIT/(stem+'.csv')).open() as f:
        return list(csv.DictReader(f))


def condition(row):
    return int(row['seed']),float(row['speed']),float(row['x'])


class TransferTrainingTests(unittest.TestCase):
    def test_paired_actions_and_holdout(self):
        rows = read('training')
        config = json.loads((FIT/'selection.json').read_text())
        self.assertEqual(len(rows),config['episodes'])
        self.assertEqual(set(r['scenario'] for r in rows),set(SCENARIOS))
        for a,b in zip(rows[::2],rows[1::2],strict=True):
            self.assertEqual([a['sign'],b['sign']],['1','-1'])
            self.assertEqual(condition(a),condition(b))
            for key in ('name','noise_seed','sensor_seed','scenario'):
                self.assertEqual(a[key],b[key])
        self.assertTrue(all(np.isfinite(float(r['reward'])) and float(r['rear2_observed_ms'])>=0. for r in rows))
        seen = {condition(r) for r in rows+read('development')+read('fast')}
        for suite in (*SCENARIOS,*LOCAL):
            for r in cases(suite):
                self.assertNotIn((r['seed'],r['speed'],r['start']),seen)

    def test_recompute_development_selection(self):
        for name,file,fn in [('selection','development',transfer_train.rank),
                             ('fast','fast',transfer_select.rank)]:
            report = json.loads((FIT/(name+'.json')).read_text())
            rows = read(file)
            for policy,rank in report['ranks'].items():
                sample = [r for r in rows if r['name']==policy]
                self.assertEqual(len(sample),report['dev_cases'])
                for row in sample:
                    for key in ('hit','speed','rear','front','bias','std','pitch','gap2_ms','jx3',
                                'edge2','edge3','up2','up3'):
                        row[key] = json.loads(row[key]) if row[key] else None
                np.testing.assert_allclose(fn(sample),rank,atol=1.e-10,rtol=0.)
            self.assertEqual(report['selected'],min(report['ranks'],key=report['ranks'].get))
            self.assertEqual(report['sha256'],digest(FIT/(report['selected']+'.npz')))

    def test_frozen_weights_and_offsets(self):
        fit = json.loads((FIT/'selection.json').read_text())
        fast = json.loads((FIT/'fast.json').read_text())
        self.assertEqual(fit['baseline_sha256'],digest(BASELINE))
        self.assertEqual(fit['sha256'],fast['initial_sha256'])
        self.assertEqual(fit['sha256'],digest(FIT/'selected.npz'))
        self.assertEqual(fast['sha256'],digest(FIT/'final.npz'))
        with np.load(BASELINE) as ref,np.load(FIT/'selected.npz') as raw,np.load(FIT/'final.npz') as final:
            for k in ref:
                np.testing.assert_array_equal(ref[k],final[k])
            w = raw['transfer']
            w[48:51] += .001*np.array(fast['offsets_mrad'][fast['selected']])
            np.testing.assert_array_equal(w,final['transfer'])


if __name__=='__main__':
    unittest.main()
