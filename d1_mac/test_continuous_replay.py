"""Check both archived stalls, independent camera seed and exact target loads."""
from copy import deepcopy
import unittest

import numpy as np

from . import hard_replay
from .continuous_replay import (BASELINE, CASES, SAMPLE_MS, STEP_MS, analyze, annotate,
                                approach, verify_previous)
from .d435_run import digest
from .robust_env import run_episode
from .robust_replay import Exposures, HERE, summarize


class ContinuousReplayTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.reports = {}
        cls.commands = {}
        for case, (_, _, audit, _, _) in CASES.items():
            s = approach(case)
            log = Exposures()
            row, steps, frames = run_episode(BASELINE, s['seed'], s['speed'], s['x'], record=True,
                                             scenario=s['scenario'], noise_seed=s['noise_seed'],
                                             sensor_seed=s['sensor_seed'], audit_type=audit,
                                             configure=log.attach)
            cls.commands[case] = np.array([f['delta'][2::3] for f in frames])
            row.update(dropped_ms=log.dropped_ms, decisions=log.decisions)
            analyze(case, row, steps)
            clip = summarize(row, steps, frames)
            hard_replay.align(clip)
            cls.reports[case] = dict(before_sha256=digest(BASELINE), cases=dict(local=s),
                                     scenes=dict(local=dict(before=clip)))

    def test_original_tread_pairs(self):
        for case, step, issue, contact, gap, distance in (
                (6758, 3, 4960, 5268, 158, 39.109527545),
                (6698, 2, 4300, 4550, 148, 50.637670833)):
            with self.subTest(case=case):
                report = self.reports[case]
                verify_previous(case, report)
                clip = report['scenes']['local']['before']
                row = clip['result']
                self.assertEqual((row['unpassed'], row['uncrossed']), (2, step))
                self.assertEqual(clip['risers'][step-1]['rear_first_ms'], contact)
                self.assertIsNone(clip['risers'][step-1]['rear_cross_ms'])
                self.assertEqual(row['start_ms'], issue+20)
                self.assertIsNone(row['traverse_mps'])
                self.assertEqual(row['no_target_tread180_ms'], gap)
                self.assertAlmostEqual(row[f'rear{step}_dx180_mm'], distance, places=6)
                self.assertAlmostEqual(row['impulses'][f'rear{step}'][-1][1],
                                       clip['risers'][step-1]['rear_upward_impulse_ns'])
                lo, hi = CASES[case][-2:]
                loads = np.asarray(row['target_tread'])
                self.assertEqual(loads.shape, ((hi-lo)//SAMPLE_MS+1, 2))
                start = (row['start_ms']-lo)//SAMPLE_MS
                window = loads[start:start+180//SAMPLE_MS]
                self.assertFalse(loads[:, 1].any())
                self.assertEqual(SAMPLE_MS*np.count_nonzero(~window.any(axis=1)), gap)
                self.assertAlmostEqual(window[:,0].sum()*SAMPLE_MS/1000,
                                       row[f'front{step+1}_tread180_ns'])
                self.assertEqual(len(row['wheel_rad_s']), clip['ticks'])

    def test_wheel_compensation_uses_one_tick_delay(self):
        for case, commands in self.commands.items():
            with self.subTest(case=case):
                row = self.reports[case]['scenes']['local']['before']['result']
                offsets = row['wheel_delta_rad_s']
                self.assertEqual(offsets[0], [0., 0.])
                self.assertIsNone(offsets[-1])
                self.assertTrue(commands.any())
                np.testing.assert_array_equal(offsets[1:-1], commands[:-2])

    def test_seed_and_camera_drop_alignment(self):
        sensor = self.reports[6698]['cases']['local']
        self.assertEqual((sensor['noise_seed'], sensor['sensor_seed']), (261826014, 262016022))
        combined = self.reports[6698]['scenes']['local']['before']['result']
        self.assertEqual(len(combined['dropped_ms']), 20)
        self.assertIn(4300, combined['dropped_ms'])
        terrain = self.reports[6758]['scenes']['local']['before']['result']
        self.assertEqual(terrain['dropped_ms'], [])

    def test_archive_mismatch_is_rejected(self):
        changed = deepcopy(self.reports[6698])
        changed['cases']['local']['sensor_seed'] = 261826014
        with self.assertRaisesRegex(ValueError, 'approach'):
            verify_previous(6698, changed)
        changed = deepcopy(self.reports[6758])
        changed['scenes']['local']['before']['risers'][2]['rear_first_ms'] += SAMPLE_MS
        with self.assertRaisesRegex(ValueError, 'rear_first_ms'):
            verify_previous(6758, changed)

    def test_graph_labels_and_frame_clock(self):
        for case, front, rear in [(6758, '前轴第四级', '后轴第三级'), (6698, '前轴第三级', '后轴第二级')]:
            with self.subTest(case=case):
                text = annotate((HERE/'robust_replay.html').read_text(), case)
                self.assertIn(front, text)
                self.assertIn(rear, text)
                self.assertIn("感知种子 '+s.sensor_seed", text)
                _, _, audit, lo, hi = CASES[case]
                self.assertIn(f'e.rear{audit.rear_step}_loaded_ms', text)
                self.assertIn(f'e.front{audit.rear_step+1}_tread180_ns', text)
                ticks = self.reports[case]['scenes']['local']['before']['ticks']
                times = hard_replay.timeline(ticks, lo, hi)
                self.assertEqual([f['ms'] for f in times if lo<=f['ms']<=hi],
                                 list(range(lo, hi+1, STEP_MS)))
                self.assertEqual(times[-1]['ms'], (ticks-1)*STEP_MS)


if __name__ == '__main__':
    unittest.main()
