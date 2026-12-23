"""D435 randomized approaches, training objective and published timing regressions."""
from pathlib import Path
import unittest

import numpy as np

from .d435 import NEW
from .random_audit import cases
from .random_select import check, development
from .timing import scaled_actor
from .timing_train import margins, stair_case

WEIGHTS = Path(__file__).parent/'results/randomized/timing.npz'


class RandomizedTimingTests(unittest.TestCase):
    def test_distance_and_speed(self):
        rng = np.random.default_rng(6157)
        speed, start = np.array([stair_case(rng) for _ in range(1024)]).T
        distance = 2.-start
        self.assertTrue(.45 <= min(speed) < .46 < .79 < max(speed) <= .8)
        self.assertTrue(1.65 <= min(distance) < 1.67 < 2.33 < max(distance) <= 2.35)
        self.assertLess(abs(np.corrcoef(speed, distance)[0,1]), .1)

    def test_margin_rewards_both_axles_on_every_riser(self):
        good = dict(front_pre_mm=70., rear_pre_mm=30.,
                    front_command_air_ms=90, rear_command_air_ms=50)
        missed = dict(good, rear_command_air_ms=0, rear_pre_mm=0.)
        short = dict(good, front_command_air_ms=10)
        self.assertEqual(margins([good, missed, short, good]), [1., 0., .6, 1.])

    def test_gain_changes_only_rear_calf(self):
        actor = lambda obs: np.ones(6)
        adjusted = scaled_actor(actor, 1.1)
        np.testing.assert_allclose(adjusted(None), [1.,1.,1.,1.,1.1,1.])
        variable = scaled_actor(actor, 1.1, -.25)
        self.assertAlmostEqual(variable([.6])[4], 1.1)
        self.assertGreater(variable([.45])[4], variable([.8])[4])
        for value in (0., 1.26, np.nan):
            with self.assertRaises(ValueError):
                scaled_actor(actor, value)

    def test_fresh_cases_after_amplitude_search(self):
        prior = {(v, 2.+o-x) for split,v,o,_,x in cases(True) if split!='holdout'}
        prior.update((v, 2.+o-x) for _,v,o,_,x in development())
        fresh = {(speed, 2.+offset-x) for label,speed,offset,_,x in cases(True) if label=='holdout'}
        self.assertEqual(len(fresh), 450)
        self.assertTrue(prior.isdisjoint(fresh))

    def test_known_approaches(self):
        probes = list(development())[:3]
        old = check((NEW, probes[2]))
        self.assertFalse(old['third'])
        self.assertLess(old['rear3_mm'], 1.)
        for case in probes:
            with self.subTest(case=case[0]):
                result = check((WEIGHTS, case))
                self.assertEqual(result['active'], 1)
                self.assertEqual(result['steps'], 4)
                self.assertGreater(result['rear3_mm'], 10.)
                self.assertGreaterEqual(result['rear3_ms'], 20)


if __name__ == '__main__':
    unittest.main()
