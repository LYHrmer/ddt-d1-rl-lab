"""Check the new reward without changing the policy observation or the pass criteria."""
import csv
import json
from pathlib import Path
import unittest

import numpy as np

from .d435_run import digest
from .height_audit import BASELINE, cases
from .height_select import development, evaluate, rank
from .timing import scaled_actor
from .timing_train import BASE_HEIGHT_WEIGHT, rear_height_bonus, rollout


RESULTS = Path(__file__).parent/'results/height'


class HeightTrainingTests(unittest.TestCase):
    def test_reward_only_on_successful_fast_middle_steps(self):
        for step in range(1, 5):
            r = dict(step=step, rear_pre_mm=35., rise_mm=50.)
            self.assertEqual(rear_height_bonus(.74999, r, 1), 0.)
            self.assertEqual(rear_height_bonus(.8, r, 0), 0.)
            total = BASE_HEIGHT_WEIGHT*.7 + rear_height_bonus(.75, r, 1)
            self.assertAlmostEqual(total, (.4 if step in (1, 4) else 1.2)*.7)
        r.update(step=2, rear_pre_mm=88.)
        self.assertAlmostEqual(rear_height_bonus(.79, r, 1), .8)

    def test_continuous_gain_preserves_low_speed_correction(self):
        with np.load(BASELINE) as base, np.load(RESULTS/'timing.npz') as updated:
            constant = updated['rear_calf_gain'].item()
            low = updated['rear_calf_low_slope'].item()
            high = updated['rear_calf_slope'].item()
            self.assertEqual(low, base['rear_calf_slope'].item())
            self.assertEqual(constant, base['rear_calf_gain'].item())
            self.assertNotEqual(low, high)
            actor = lambda obs: np.ones(6)
            fn = scaled_actor(actor, constant, high, low)
            for speed in [.45, .48, .59999, .6, .60001, .75, .8]:
                cmd = np.array([speed], dtype=np.float32)
                expected = scaled_actor(actor, constant, low if speed < .6 else high)
                np.testing.assert_array_equal(fn(cmd), expected(cmd))
            self.assertEqual(fn(np.array([.6], dtype=np.float32))[4], constant)
            with self.assertRaises(ValueError):
                scaled_actor(actor, constant, high, np.nan)

    def test_fast_and_low_speed_regressions(self):
        suite = dict(cases('history'))
        for i in [582, 951, 764, 1710]:
            with self.subTest(case=i):
                row = evaluate((RESULTS/'timing.npz', suite[i]))
                self.assertTrue(row['active'])
                self.assertTrue(row['parked'])

    def test_same_actions_before_ppo_update(self):
        with np.load(BASELINE) as policy:
            gains = {k: policy[k].item() for k in ('rear_calf_gain', 'rear_calf_slope')}
            job = (37, policy['weight'], policy['bias'], 0., True, True, True, (.75, .8), gains)
            old, prev, _ = rollout((*job, False))
            new, curr, approach = rollout((*job, True))
        self.assertEqual(prev, curr)
        self.assertEqual(curr[2], 1)
        self.assertEqual(len(new), 4)
        for a, b, bonus in zip(old, new, (0., *approach[-2:], 0.)):
            for x, y in zip(a[:3], b[:3]):
                np.testing.assert_array_equal(x, y)
            self.assertAlmostEqual(b[3]-a[3], bonus)

    def test_sampled_bonuses_and_fresh_split(self):
        meta = json.loads((RESULTS/'training.json').read_text())
        self.assertEqual(digest(BASELINE), meta['randomized_from_sha256'])
        seen = {(v, 2.+o-x) for _, v, o, _, x in development()}
        with (RESULTS/'sampled.csv').open() as f:
            rows = list(csv.DictReader(f))
        self.assertEqual(len(rows), meta['episodes'])
        self.assertEqual(sum(float(r['speed']) >= .75 for r in rows), meta['fast_episodes'])
        for row in rows:
            speed = float(row['speed'])
            seen.add((speed, float(row['distance_m'])))
            for i in (2, 3):
                h = float(row[f'rear{i}_pre_mm'])
                target = .8*min(1., h/50.) if speed >= .75 and int(row['active_pass']) else 0.
                self.assertAlmostEqual(float(row[f'rear{i}_bonus']), target)
        seen.update((v, 2.+o-x) for _, (_, v, o, _, x) in cases('history'))
        fresh = {(v, 2.+o-x) for _, (_, v, o, _, x) in cases('fresh')}
        self.assertEqual(len(fresh), 600)
        self.assertTrue(seen.isdisjoint(fresh))

    def test_published_replay_and_paired_results(self):
        baseline, final = digest(BASELINE), digest(RESULTS/'timing.npz')
        demo = json.loads((RESULTS/'demo.json').read_text())
        summaries = [json.loads((folder/'summary.json').read_text())
                     for folder in (RESULTS/'history', RESULTS)]
        for info in [demo, *summaries]:
            self.assertEqual(info['before_sha256'], baseline)
            self.assertEqual(info['after_sha256'], final)
        for i, name in [(1710, 'typical'), (764, 'fast')]:
            probe = json.loads((RESULTS/f'history/case{i}.json').read_text())
            self.assertEqual(probe['pair']['archived_before'], 0)
            for mode, data in demo['scenes'][name].items():
                steps = [r for r in probe['risers'] if r['mode'] == mode]
                self.assertEqual(len(steps), 4)
                for row, expected in zip(steps, data['risers']):
                    self.assertEqual({k: row[k] for k in expected}, expected)
        ablation = json.loads((RESULTS/'ablation.json').read_text())
        self.assertEqual(ablation['holdout_seed'], summaries[1]['holdout_seed'])
        self.assertEqual(ablation['weighted_sha256'], digest(RESULTS/'ppo.npz'))
        chosen = ablation['training']['selected']
        self.assertEqual(ablation['control_sha256'], digest(RESULTS/'control'/(chosen+'.npz')))
        with (RESULTS/'pairs.csv').open() as f, (RESULTS/'ablation.csv').open() as g:
            keys = ('case','speed','start','offset','seed')
            expected = [tuple(r[k] for k in keys) for r in csv.DictReader(f) if r['split'] == 'fast']
            self.assertEqual(len(expected), 360)
            self.assertEqual([tuple(r[k] for k in keys) for r in csv.DictReader(g)], expected)

    def test_height_cannot_outweigh_a_missed_flight(self):
        base = dict(parked=10, active=10, median2=35., median3=35., p05_2=32., p05_3=31.)
        high = dict(base, active=9, median2=48., median3=49.)
        self.assertGreater(rank(base, base), rank(high, base))


if __name__ == '__main__':
    unittest.main()
