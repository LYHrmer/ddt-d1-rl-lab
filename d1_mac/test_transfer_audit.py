"""Guard the split between independent, local and historical D1 transfer tests."""
from collections import Counter, defaultdict
import csv
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np

from . import robust_env, transfer_audit as a


class TestTransferAudit(unittest.TestCase):
    def test_matched_new_groups_and_isolated_depth(self):
        rows = list(a.cases())
        self.assertEqual(len(rows), 968)
        self.assertEqual(len({(m['suite'],m['case']) for m in rows}), len(rows))
        clean = list(a.cases('clean'))
        self.assertEqual([m['case'] for m in clean], list(range(6264,6360)))
        self.assertEqual(len({m['noise_seed'] for m in clean}), 96)
        old = {(m['speed'], m['start']) for m in a.cases('old_clean')}
        strata = defaultdict(list)
        for row in clean:
            self.assertNotIn((row['speed'], row['start']), old)
            strata[row['split'],row['seed']].append((row['speed'],row['distance_m']))
        for b,lo,hi in a.BANDS:
            near, far = (1.86,1.92) if b=='focus' else (1.65,2.35)
            for seed in (41,42,43):
                v, d = np.asarray(strata[b,seed]).T
                for x,first,last in ((v,lo,hi),(d,near,far)):
                    np.testing.assert_array_equal(np.sort(np.floor(8*(x-first)/(last-first))),
                                                  np.arange(8))
        fields = ('case','split','speed','seed','start','noise_seed','sensor_seed')
        for c,s,d,t,both in zip(*(a.cases(s) for s in a.SCENARIOS), strict=True):
            for row in (s,d,t,both):
                self.assertTrue(all(row[k]==c[k] for k in fields))
            for j in range(1,5):
                h = f'rise{j}_mm'
                self.assertEqual([row[h] for row in (c,s,d)], [50.]*3)
                self.assertEqual(t[h], both[h])
            for j in range(1,4):
                gap = f'tread{j}_mm'
                self.assertEqual(d[gap], t[gap])
                self.assertEqual(d[gap], both[gap])
                self.assertEqual((c[gap],s[gap]), (300.,300.))
            self.assertEqual(d['window_m'], t['window_m'])
            self.assertAlmostEqual(d['window_m'], .5+sum(d[f'tread{i}_mm'] for i in range(1,4))/1000.)

    def test_near_failure_fixed_world_independent_sensors(self):
        center = a.get_case('old_terrain', 6082)
        land, joint = [list(a.cases(s)) for s in a.LOCAL]
        self.assertEqual(len(land), 50)
        self.assertEqual(len({r['sensor_seed'] for r in joint}), 50)
        self.assertEqual(len({(r['start'], r['speed']) for r in joint}), 50)
        for x,y in zip(land,joint,strict=True):
            self.assertEqual(dict(x,suite=y['suite'],scenario='combined'), y)
            self.assertEqual(y['center'], center['case'])
            self.assertNotEqual(y['sensor_seed'], center['sensor_seed'])
            self.assertLessEqual(abs(y['start']-center['start']), .020)
            self.assertLessEqual(abs(y['speed']-center['speed']), .008)
            for k in center:
                if k.startswith(('rise','tread')) or k in ('window_m','seed','noise_seed'):
                    self.assertEqual(y[k], center[k])

    def test_historical_identities_and_replay(self):
        cache, info = a.archives()
        self.assertEqual(info['verified'], 388)
        self.assertEqual(sum(map(len,a.CHECKS.values())), 16)
        for suite,source in a.HISTORY.items():
            counts = Counter()
            for m, prior in zip(a.cases(suite), a.robust.cases(source), strict=True):
                self.assertEqual(m, dict(prior, suite=suite, sensor_seed=prior['noise_seed']))
                self.assertIn((suite,m['case']), cache)
                counts[m['split']] += 1
            if suite.startswith('old_'):
                self.assertEqual(counts['fast'], 24)
                self.assertIn((suite,6082), cache)
        spec = a.get_case('old_terrain', 6082)
        ref = cache['old_terrain',6082]
        if (info['mujoco'],info['numpy']) == (a.mj.__version__,a.np.__version__):
            self.assertEqual(a.robust.measure((a.BASELINE,'before',spec)), ref)
        with TemporaryDirectory() as temp:
            bad = Path(temp)/'episodes.csv'
            row = dict(ref[0], suite='terrain', mode='after', speed=.55)
            with bad.open('w',newline='') as f:
                writer = csv.DictWriter(f,fieldnames=list(row))
                writer.writeheader()
                writer.writerow(row)
            with self.assertRaisesRegex(ValueError,'Historical mismatch'):
                list(a._records(bad,{('old_terrain',6082):spec}))

    def test_sensor_override_reaches_simulator_and_pair_validation(self):
        meta = a.robust._case('local_combined', 0, 'low', .50, 42, .10, 110,
                              scenario='combined') | {'sensor_seed':220}
        with patch.object(robust_env,'Perturb',wraps=robust_env.Perturb) as perturb:
            before,steps,_ = a.robust.measure((a.BASELINE,'before',meta))
            perturb.assert_called_once_with('combined',220)
        self.assertAlmostEqual(steps[-1]['edge_m']-steps[0]['edge_m']+.5, meta['window_m'])
        with self.assertRaisesRegex(ValueError,'Mismatched after approach'):
            a.robust.pair(meta,before,dict(before,mode='after',sensor_seed=110))


if __name__=='__main__':
    unittest.main()
