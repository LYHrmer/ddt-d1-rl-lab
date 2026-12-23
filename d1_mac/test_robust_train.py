"""Exercise training provenance, split isolation and the learned policy dispatch."""
import csv
import json
from pathlib import Path
import unittest

import numpy as np

from .d435_run import digest
from .elevation import ElevationMap
from .robust_audit import cases
from .robust_env import BASELINE
from .robust_policy import RobustMap
from . import robust_select, robust_train
from .timing import TimingDriver

FIT = Path(__file__).parent/'results/robust/fit'


def read(name):
    with (FIT/(name+'.csv')).open(newline='') as f:
        return list(csv.DictReader(f))


def condition(row):
    return int(row['seed']),float(row['speed']),float(row['x'])


class RobustTrainingTests(unittest.TestCase):
    def test_paired_samples_and_holdout(self):
        train = read('training')
        self.assertEqual(len(train),json.loads((FIT/'selection.json').read_text())['episodes'])
        self.assertEqual(set(r['scenario'] for r in train),set(robust_train.MODES))
        for plus,minus in zip(train[::2],train[1::2],strict=True):
            self.assertEqual([plus['sign'],minus['sign']],['1','-1'])
            self.assertEqual(condition(plus),condition(minus))
            for k in ('name','noise_seed','scenario'):
                self.assertEqual(plus[k],minus[k])
        seen = {condition(r) for r in train+read('development')+read('wheel')}
        for suite in ('previous','jitter','clean'):
            for r in cases(suite):
                self.assertNotIn((r['seed'],r['speed'],r['start']),seen)
        grid = {(r['seed'],r['speed'],r['start']) for r in cases('grid')}
        self.assertTrue(grid.issubset(seen))

    def test_rankings_recomputed(self):
        for filename,datafile,fn in [('selection','development',robust_train.rank),
                                      ('wheel','wheel',robust_select.rank)]:
            report = json.loads((FIT/(filename+'.json')).read_text())
            rows = read(datafile)
            for name,expected in report['ranks'].items():
                group = [r for r in rows if r['name']==name]
                self.assertEqual(len(group),report['development_cases'])
                for r in group:
                    for k in ('active','hit','bias','pitch','rear','front','edge3','std'):
                        r[k] = json.loads(r[k]) if r[k] else None
                np.testing.assert_allclose(fn(group),expected,rtol=1.e-12)
            self.assertEqual(report['selected'],min(report['ranks'],key=report['ranks'].get))
            self.assertEqual(report['sha256'],digest(FIT/(report['selected']+'.npz')))

    def test_weights_and_dispatch(self):
        fit = json.loads((FIT/'selection.json').read_text())
        wheel = json.loads((FIT/'wheel.json').read_text())
        self.assertEqual(fit['baseline_sha256'],digest(BASELINE))
        self.assertEqual(fit['sha256'],wheel['initial_sha256'])
        self.assertEqual(fit['sha256'],digest(FIT/'robust.npz'))
        self.assertEqual(wheel['sha256'],digest(FIT/'final.npz'))
        old,new = [TimingDriver(42,p,d435=True) for p in (BASELINE,FIT/'final.npz')]
        self.assertIs(type(old.map),ElevationMap)
        self.assertIs(type(new.map),RobustMap)
        self.assertIs(new.map,new.lift.terrain)
        self.assertEqual(old.lift.prior.max_rise,.055)
        self.assertEqual(new.lift.prior.max_rise,.058)
        with np.load(BASELINE) as prior,np.load(FIT/'robust.npz') as fit,np.load(FIT/'final.npz') as final:
            for key in prior:
                if key not in ('advance','elevation'):
                    np.testing.assert_array_equal(prior[key],fit[key])
                else:
                    self.assertFalse(np.array_equal(prior[key],fit[key]))
                expect = fit[key]
                if key=='drive':
                    expect[:,:2] += wheel['parameters'][wheel['selected']]
                np.testing.assert_array_equal(expect,final[key])


if __name__=='__main__':
    unittest.main()
