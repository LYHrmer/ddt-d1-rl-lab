"""Regression on the previous policy's #6570 stall and synchronized viewer clocks."""
import unittest

import numpy as np

from .hard_replay import (BASELINE, HI, LO, SAMPLE_MS, STEP_MS, WheelAudit, align, analyze,
                          annotate, approaches, timeline)
from .robust_env import run_episode
from .robust_replay import HERE, Exposures, summarize


class HardReplayTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        spec = approaches()['local']
        log = Exposures()
        row, steps, frames = run_episode(BASELINE, spec['seed'], spec['speed'], spec['x'],
                                         record=True, scenario=spec['scenario'],
                                         noise_seed=spec['noise_seed'], audit_type=WheelAudit,
                                         configure=log.attach)
        row['decisions'] = log.decisions
        analyze(row, steps)
        cls.clip = summarize(row, steps, frames)
        align(cls.clip)
        cls.row = row
        cls.drops = log.dropped_ms

    def test_matched_approaches(self):
        specs = approaches()
        self.assertEqual(specs['local']['scenario'], 'combined')
        self.assertEqual(specs['local']['case'], 6570)
        self.assertEqual(specs['local']['noise_seed'], 261826014)
        self.assertEqual(specs['noise'], dict(specs['local'], scenario='terrain'))
        self.assertEqual(specs['clean'], dict(specs['local'], scenario='clean'))
        self.assertEqual(len(self.drops), 14)
        self.assertIn(4800, self.drops)

    def test_rollback_does_not_erase_crossing(self):
        r = self.row
        second, third = self.clip['risers'][1:3]
        self.assertEqual((r['unpassed'], r['uncrossed']), (2, 3))
        self.assertEqual((second['cross_ms'], second['passed']), (4494, 0))
        self.assertEqual(third['rear_first_ms'], 5182)
        self.assertIsNone(third['rear_cross_ms'])
        self.assertIsNone(r['traverse_mps'])
        self.assertEqual((r['start_ms'], r['end_ms'], r['reverse180_ms']), (4900, 5080, 68))
        self.assertAlmostEqual(r['rear3_dx180_mm'], 44.092222760, places=6)
        self.assertAlmostEqual(r['impulses']['rear3'][-1][1], 30.536926944, places=6)

    def test_load_boundary_and_wheel_clock(self):
        r = self.row
        self.assertEqual(r['front4_loaded_ms'], r['end_ms'])
        self.assertIsNone(r['rear3_loaded_ms'])
        loads = np.asarray(r['target_tread'])
        self.assertEqual(loads.shape, ((HI-LO)//SAMPLE_MS+1, 2))
        i = (r['end_ms']-LO)//SAMPLE_MS
        self.assertGreater(loads[i, 0], 0.)
        self.assertFalse(loads[i-180//SAMPLE_MS:i].any())
        self.assertEqual(r['no_target_tread180_ms'], 180)
        rates = np.asarray(r['wheel_rad_s'])
        self.assertEqual(rates.shape, (self.clip['ticks'], 2))
        np.testing.assert_array_equal(rates[0], [0., 0.])
        np.testing.assert_allclose(rates[4900//STEP_MS], [4.151688018, .456669370], atol=1.e-7)
        self.assertEqual(r['decisions'][0]['ms'], 2560)

    def test_player_and_gif_match_pose_timing(self):
        html = annotate((HERE/'robust_replay.html').read_text())
        self.assertIn('wheel_rad_s', html)
        self.assertNotIn('上轮后轮未触及第三级', html)
        frames = timeline(self.clip['ticks'])
        self.assertEqual(frames[0]['ms'], 0)
        self.assertEqual(frames[-1]['ms'], (self.clip['ticks']-1)*STEP_MS)
        for a, b in zip(frames, frames[1:]):
            self.assertEqual(b['ms']-a['ms'], a['duration']*a['rate'])
            self.assertGreater(a['rate'], 0)
            if LO <= a['ms'] < HI:
                self.assertEqual(b['ms']-a['ms'], STEP_MS)


if __name__ == '__main__':
    unittest.main()
