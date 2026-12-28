"""Validate labels, selected values, and decision timing in the paired viewer."""
from types import SimpleNamespace
import unittest

from .conditional_replay import controls
from .grip_conditional import Conditional
from .horizon_replay import allocations, decision_records, historical


class HorizonReplayTests(unittest.TestCase):
    def test_values(self):
        g = SimpleNamespace(in_recovery=True, settle_age=2, mode=3, mix=(1., 1.),
                            decision=(0.,), horizons=(-1., -.65, 1.))
        sample = controls(g)
        self.assertEqual(sample, dict(mode=3, pose=1, chosen=True, horizons=g.horizons))
        for bad in [(.1, .2), (0., float('nan'), .2), (0., 2., 0.)]:
            g.horizons = bad
            with self.assertRaises(ValueError):
                controls(g)
        g.in_recovery = False
        self.assertEqual(controls(g), {})

    def test_decision_window(self):
        f = dict(t=.10, horizons=(.4, .3, -.1), mode=2, pose=1, chosen=True)
        held = dict(f, t=.12, chosen=False)
        since = decision_records([{}, f, held, {}])
        self.assertEqual(since, [dict(t=.1, decisionTime=.08, mode=2, pose=1, horizons=(.4, .3, -.1))])
        self.assertEqual(held['decisionNumber'], 1)
        self.assertEqual(allocations([{}, f, held, {}]), [0, 0, 1, 0])
        with self.assertRaises(ValueError):
            decision_records([{}, held])
        with self.assertRaises(ValueError):
            decision_records([f, {}, held])
        with self.assertRaises(ValueError):
            decision_records([f, dict(held, mode=3)])

    def test_baselines(self):
        for name, outcome in [('CV64', 'finish'), ('blind-L33', 'fallen')]:
            row = historical(name, Conditional)
            self.assertEqual(row['previous']['state'], outcome)
            self.assertEqual(row['previous'], row['current'])
            self.assertEqual(row['before'], row['after'])
