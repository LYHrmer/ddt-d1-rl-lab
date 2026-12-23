"""Check fast-sampling proportions, checkpoint compatibility and split isolation."""
import csv
import json
from pathlib import Path
import unittest

import numpy as np

from .d435_run import digest
from .fast_audit import BASELINE, CONFIRM_SEED, cases
from .fast_gain import panel
from .fast_select import check, development
from .timing_train import speed_ranges

RESULTS = Path(__file__).parent/'results/fast'


class FastTrainingTests(unittest.TestCase):
    def test_batch_proportions(self):
        self.assertEqual(speed_ranges(30, True).count((.75,.80)), 18)
        self.assertEqual(speed_ranges(2, False), [(.45,.80)]*2)
        with self.assertRaises(ValueError):
            speed_ranges(32, True)
        with (RESULTS/'sampled.csv').open() as f:
            rows = list(csv.DictReader(f))
        self.assertEqual(len(rows), 1200)
        for start in range(0,len(rows),30):
            self.assertEqual(sum(float(r['speed'])>=.75 for r in rows[start:start+30]), 18)

    def test_no_test_approach_in_training_or_selection(self):
        suite = list(cases(confirm=True))
        probe = next(development())
        self.assertEqual(probe[1:], suite[763][1:])
        fresh = {(v,2.+o-x) for _,v,o,_,x in suite[1593:]}
        with (RESULTS/'sampled.csv').open() as f:
            seen = {(float(r['speed']),float(r['distance_m'])) for r in csv.DictReader(f)}
        seen.update((v,2.+o-x) for _,v,o,_,x in development())
        seen.update((v,2.+o-x) for _,v,o,_,x in suite[:1593])
        seen.update((v,2.+o-x) for _,v,o,_,x in panel(RESULTS/'timing-stage/failures.csv'))
        self.assertTrue(seen.isdisjoint(fresh))
        self.assertEqual(len(fresh), 600)

    def test_only_speed_coefficient_changes_after_ppo(self):
        with np.load(BASELINE) as old, np.load(RESULTS/'ppo.npz') as ppo:
            for key in ('rear_calf_gain','rear_calf_slope','schema'):
                np.testing.assert_array_equal(old[key],ppo[key])
            self.assertFalse(np.array_equal(old['weight'],ppo['weight']))
        with np.load(RESULTS/'ppo.npz') as ppo, np.load(RESULTS/'timing.npz') as new:
            self.assertEqual(set(ppo), set(new))
            self.assertEqual([k for k in ppo if not np.array_equal(ppo[k], new[k])],
                             ['rear_calf_slope'])

    def test_published_weights_and_replay_match_the_audit(self):
        stage = json.loads((RESULTS/'selection.json').read_text())
        fit = json.loads((RESULTS/'gain.json').read_text())
        audit = json.loads((RESULTS/'summary.json').read_text())
        replay = json.loads((RESULTS/'demo.json').read_text())
        probe = json.loads((RESULTS/'case764.json').read_text())
        self.assertEqual(digest(RESULTS/'ppo.npz'), stage['sha256'])
        self.assertEqual(fit['ppo_sha256'], stage['sha256'])
        self.assertEqual(fit['sha256'], digest(RESULTS/'timing.npz'))
        self.assertEqual(audit['holdout_seed'], CONFIRM_SEED)
        for report in (audit, replay):
            self.assertEqual(report['before_sha256'], digest(BASELINE))
            self.assertEqual(report['after_sha256'], fit['sha256'])
        self.assertEqual(probe['pair']['archived_before'], 0)
        for mode in ('before', 'after'):
            steps = [row for row in probe['risers'] if row['mode'] == mode]
            self.assertEqual(len(steps), 4)
            expected = replay['scenes']['fast'][mode]['risers']
            for row, shown in zip(steps, expected):
                self.assertEqual({key: row[key] for key in shown}, shown)

    def test_replay_cases(self):
        for case in development():
            if case[0] not in ('fast','stairs','third','slow'):
                continue
            with self.subTest(case=case[0]):
                row = check((RESULTS/'timing.npz', case))
                self.assertEqual(row['active'], 1)
                self.assertGreater(row['rear2_mm'], 10.)
                self.assertGreaterEqual(row['rear2_ms'], 20)


if __name__ == '__main__':
    unittest.main()
