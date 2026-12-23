"""Same approach, archived third-step stall and target-tread loads in the viewer."""
import unittest

import numpy as np

from .confidence_replay import BASELINE, HI, LO, ReplayLoads, analyze, approaches, plan_records
from .robust_env import run_episode
from .robust_replay import Exposures, summarize


class ConfidenceReplayTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        spec = approaches()['local']
        log = Exposures()
        row, steps, frames = run_episode(BASELINE, spec['seed'], spec['speed'], spec['x'],
                                         record=True, scenario=spec['scenario'],
                                         noise_seed=spec['noise_seed'], audit_type=ReplayLoads,
                                         configure=log.attach)
        analyze(row, steps)
        cls.scene = summarize(row, steps, frames)
        cls.drops = log.dropped_ms

    def test_planner_timestamp_units_and_direction(self):
        records = plan_records([(196, .4, 0., .1, -.012, .003, .8, -.2)])
        self.assertEqual(records, [dict(ms=3920, uncertainty=.4,
                                        trigger_mm=[-12., 3.], gain_pct=[6., -1.5])])

    def test_matched_three_way_comparison(self):
        specs = approaches()
        self.assertEqual(specs['local']['scenario'], 'combined')
        self.assertEqual(specs['local']['case'], 6350)
        self.assertEqual(specs['local']['noise_seed'], 261706086)
        self.assertEqual(specs['noise'], dict(specs['local'], scenario='terrain'))
        self.assertEqual(specs['clean'], dict(specs['local'], scenario='clean'))
        self.assertEqual(len(self.drops), 17)
        self.assertIn(4300, self.drops)

    def test_unmatched_command_before_a_missed_third_step(self):
        r = self.scene['result']
        rear = self.scene['risers'][2]
        self.assertIsNone(rear['rear_flex_ms'])
        self.assertIsNone(rear['rear_first_ms'])
        self.assertIsNone(rear['rear_cross_ms'])
        self.assertIsNone(r['traverse_mps'])
        self.assertEqual(r['uncrossed'], 3)
        self.assertEqual((r['rear3_flex_ms'], r['start_ms'], r['end_ms']), (4440, 4460, 4640))
        self.assertAlmostEqual(r['rear3_dx180_mm'], 47.081625142, places=6)
        self.assertAlmostEqual(r['impulses']['front4'][-1][1], -750.399696803, places=6)
        self.assertEqual(r['impulses']['rear3'], [])

    def test_return_to_earlier_tread_is_not_target_support(self):
        r = self.scene['result']
        for key, gap, prefix in [('tread', 68, ('front', 'rear')),
                                 ('target_tread', 180, ('front4', 'rear3'))]:
            loads = np.asarray(r[key])
            self.assertEqual(loads.shape, ((HI-LO)//2+1, 2))
            window = loads[(r['start_ms']-LO)//2:(r['end_ms']-LO)//2]
            self.assertEqual(2*np.count_nonzero(~window.any(axis=1)), gap)
            self.assertEqual(r['no_'+key+'180_ms'], gap)
            np.testing.assert_allclose(window.sum(0)*.002, [r[k+'_tread180_ns'] for k in prefix])


if __name__ == '__main__':
    unittest.main()
