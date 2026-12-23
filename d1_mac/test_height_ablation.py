"""Small sample-integrity checks. No simulation or independent approaches."""
import unittest

from .height_ablation import check_samples


class HeightAblationTests(unittest.TestCase):
    # First five training draws of seed 83501.
    config = dict(batch=5, updates=1, seed=83501)
    draws = [
        dict(update=1, key=k, speed=v, distance_m=d, seed=s)
        for k, v, d, s in [
            (1508208594, .7908574174676002, 1.975686370126954, 42),
            (1068231513, .7908015019414102, 1.9495915437738705, 42),
            (952193481, .7565665561087087, 2.2426281703667668, 41),
            (20171118, .5271356568077908, 2.092962154266634, 42),
            (1891077091, .5807985751460178, 1.8747053143146701, 43),
        ]
    ]

    def test_outcomes_can_differ(self):
        control = [dict(row, active_pass=0) for row in self.draws]
        weighted = [dict(row, active_pass=1) for row in self.draws]
        self.assertEqual(check_samples(control, weighted, self.config), 5)

    def test_mismatched_or_corrupt_draws_fail(self):
        for field in ('update', 'speed', 'key', 'distance_m', 'seed'):
            changed = [dict(self.draws[0], **{field: 0}), *self.draws[1:]]
            with self.subTest(field=field):
                with self.assertRaises(ValueError):
                    check_samples(self.draws, changed, self.config)
                with self.assertRaises(ValueError):
                    check_samples(changed, changed, self.config)
        with self.assertRaises(ValueError):
            check_samples(self.draws[:-1], self.draws, self.config)


if __name__ == '__main__':
    unittest.main()
