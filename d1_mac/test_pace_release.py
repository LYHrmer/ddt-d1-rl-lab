"""Cross-check the frozen model, paired trial rows, and rendered measurement events."""
import csv
import json
from pathlib import Path
import unittest

import numpy as np

from .pace_run import BASE, run_episode
from .pace_metrics import PaceAudit
from .pace_train import digest
from .d435_run import ReplayPaceAudit

ROOT = Path(__file__).parent/'results/pace'


class PublishedPace(unittest.TestCase):
    def test_selection_and_weights(self):
        report = json.loads((ROOT/'freeze.json').read_text())
        self.assertEqual(report['selected'],'average')
        self.assertEqual(report['sha256'],digest(ROOT/'pace.npz'))
        for folder,file in ((ROOT,'policy-032.npz'),(ROOT/'refine','policy-040.npz')):
            stage = json.loads((folder/'selection.json').read_text())
            self.assertEqual(stage['sha256'],digest(folder/file))
        with np.load(ROOT/'policy-032.npz') as a, np.load(ROOT/'refine/policy-040.npz') as b, \
                np.load(ROOT/'pace.npz') as c:
            np.testing.assert_array_equal(c['pace'],.5*(a['pace']+b['pace']))

    def test_two_independent_audits(self):
        seen = set()
        for folder, count in [(ROOT,300),(ROOT/'regression',602)]:
            summary = json.loads((folder/'summary.json').read_text())
            self.assertEqual(summary['after_sha256'],digest(ROOT/'pace.npz'))
            self.assertEqual(summary['before_sha256'],digest(BASE))
            with (folder/'pairs.csv').open(newline='') as stream:
                rows = list(csv.DictReader(stream))
            self.assertEqual(len(rows),count)
            for row in rows:
                key = (row['speed'],row['start'],row['seed'])
                self.assertNotIn(key,seen)
                seen.add(key)
                for arm in ('before_','after_'):
                    if not row[arm+'traverse_s']:
                        self.assertEqual(row[arm+'active_traverse_within_10pct'],'0')
                        continue
                    self.assertAlmostEqual(float(row[arm+'traverse_s'])*float(row[arm+'traverse_mps']),1.4)
                    if row[arm+'total_impulse_ns']:
                        self.assertAlmostEqual(float(row[arm+'total_impulse_ns']),
                            sum(float(row[f'{arm}{axle}{i}_impulse_ns'])
                                for axle in ('front','rear') for i in range(1,5)))
            fast = [r for r in rows if r['split']=='fast']
            for arm in ('before','after'):
                impulses = [float(r[arm+'_total_impulse_ns']) for r in fast if r[arm+'_total_impulse_ns']]
                self.assertAlmostEqual(summary['fast'][arm]['total_impulse_ns']['median'],np.median(impulses))

    def test_replay_preserves_all_scores(self):
        demo = json.loads((ROOT/'demo.json').read_text())
        self.assertEqual(demo['after_sha256'],digest(ROOT/'pace.npz'))
        sample = demo['scenes']['typical']['after']
        data = sample['result']
        args = ROOT/'pace.npz',sample['seed'],data['speed'],data['start']
        row, steps, _ = run_episode(*args,audit_type=ReplayPaceAudit)
        increments = row.pop('impulses')
        measured, plain, _ = run_episode(*args,audit_type=PaceAudit)
        self.assertEqual((row,steps),(measured,plain))
        self.assertAlmostEqual(row['traverse_mps'],data['traverse_mps'])
        for step, series, published in zip(steps,increments,sample['risers']):
            for ax in ('front','rear'):
                self.assertAlmostEqual(sum(z for ms,z in series[ax]),step[ax+'_impulse_ns'])
                self.assertAlmostEqual(step[ax+'_impulse_ns'],published[ax+'_impulse_ns'])


if __name__=='__main__':
    unittest.main()
