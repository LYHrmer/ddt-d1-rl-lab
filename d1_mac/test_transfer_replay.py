"""Archived #6082 kinematics, contact integration and post-crossing support."""
import json
import unittest

import numpy as np

from .robust_env import run_episode
from .robust_replay import summarize
from .transfer_replay import ARCHIVE, BASELINE, HI, LO, ReplayLoads, analyze, approaches, cumulative


class TransferReplayTests(unittest.TestCase):
    def test_only_geometry_then_control_then_combined(self):
        cases = approaches()
        self.assertEqual(list(cases), ['noise', 'clean', 'local'])
        self.assertEqual(cases, json.loads((ARCHIVE/'regression.json').read_text()))
        self.assertEqual([v['scenario'] for v in cases.values()], ['terrain', 'clean', 'combined'])
        self.assertEqual({v['case'] for v in cases.values()}, {6082})

    def test_impulse_is_causal_and_signed(self):
        samples = [dict(time_ms=i*2, fx_n=f) for i, f in enumerate((0., -100., 10., 0.))]
        np.testing.assert_allclose(cumulative(samples, 'fx_n'), [(4, -.2), (6, -.18)])

    def test_archived_unfinished_second_step(self):
        s = approaches()['noise']
        row, steps, frames = run_episode(BASELINE, s['seed'], s['speed'], s['x'], record=True,
                                         audit_type=ReplayLoads, scenario='terrain', noise_seed=s['noise_seed'])
        analyze(row, steps)
        summarize(row, steps, frames)
        self.assertEqual(row['uncrossed'], 2)
        self.assertIsNone(steps[1]['rear_cross_ms'])
        self.assertIsNone(row['traverse_mps'])
        self.assertEqual((row['start_ms'], row['end_ms']), (5360, 5540))
        self.assertAlmostEqual(row['rear2_dx180_mm'], 33.630881678, places=6)
        self.assertAlmostEqual(row['impulses']['front3'][-1][1], -30.54460443, places=6)
        self.assertAlmostEqual(row['impulses']['rear2'][-1][1], 90.71124882, places=6)
        loads = np.asarray(row['tread'])
        self.assertEqual(loads.shape, ((HI-LO)//2+1, 2))
        window = loads[(5360-LO)//2:(5540-LO)//2]
        self.assertEqual(row['no_tread180_ms'], 166)
        self.assertEqual(2*np.count_nonzero(~window.any(axis=1)), row['no_tread180_ms'])
        np.testing.assert_allclose(window.sum(0)*.002, [row['front_tread180_ns'], row['rear_tread180_ns']])


if __name__ == '__main__':
    unittest.main()
