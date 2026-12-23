"""Paired 3-D replay checks, including an actual failed approach and packet loss."""
import csv
import json
from pathlib import Path
import tempfile
import unittest

from .robust_env import BASELINE, run_episode
from .robust_replay import HERE, Exposures, ReplayAudit, cases, summarize, verify_approach


class RobustReplayTests(unittest.TestCase):
    def test_same_approach_in_clean_control(self):
        selected = cases()
        for name in ('clean', 'noise'):
            self.assertEqual(selected[name]['case'], 6101)
        for key in ('speed', 'x', 'seed'):
            self.assertEqual(selected['clean'][key], selected['noise'][key])
        selected['clean']['x'] += .001
        with tempfile.TemporaryDirectory() as tmp:
            manifest = Path(tmp)/'cases.json'
            manifest.write_text(json.dumps(selected))
            with self.assertRaises(ValueError):
                cases(manifest)

    def test_real_stall_is_not_scored_as_a_lift_over_the_edge(self):
        with (HERE/'results/elevation/audit/local.csv').open() as stream:
            sample = next(r for r in csv.DictReader(stream) if r['mode']=='after' and r['index']=='29')
        s = cases()['local']
        self.assertEqual((s['case'], s['speed'], s['x']), (6193, float(sample['speed']), float(sample['x'])))
        row, steps, frames = run_episode(BASELINE, s['seed'], s['speed'], s['x'], record=True,
                                          audit_type=ReplayAudit)
        verify_approach(s, [frames])
        result = summarize(row, steps, frames)['result']
        self.assertEqual(result['steps_active'], 2)
        self.assertEqual(result['active_crossings'], 1)
        self.assertEqual(result['uncrossed'], 2)
        self.assertIsNone(steps[1]['rear_cross_ms'])
        self.assertIsNone(result['traverse_mps'])
        self.assertAlmostEqual(result['rear2_dx180_mm'], float(sample['dx2']), places=7)
        frames[12]['target'] = 0.
        with self.assertRaises(ValueError):
            verify_approach(s, [frames])

    def test_rendered_scenes_match_archived_rollouts(self):
        root = HERE/'results/robust'
        with (root/'audit/episodes.csv').open() as f:
            runs = {(r['suite'],int(r['case']),r['mode']):r for r in csv.DictReader(f)}
        report = json.loads((root/'audit/summary.json').read_text())
        self.assertEqual(len(runs),2*report['trials'])
        for file,manifest in [('demo.json',None),('regression_demo.json',root/'regression.json')]:
            demo = json.loads((root/file).read_text())
            self.assertEqual(demo['cases'],cases(manifest))
            for mode in ('before','after'):
                self.assertEqual(demo[mode+'_sha256'],report[mode+'_sha256'])
                for key,spec in demo['cases'].items():
                    suite = 'grid' if key=='local' and spec['scenario']=='clean' else spec['scenario']
                    row = runs[suite,spec['case'],mode]
                    replay = demo['scenes'][key][mode]['result']
                    for field in ('speed','start','active_pass','park_pass','camera_frames','dropped_frames',
                                  'steps_passed','steps_active','traverse_mps','max_pitch_deg','rear2_dx180_mm',
                                  'front3_jx_ns','x_end'):
                        self.assertEqual(replay[field],float(row[field]) if row[field] else None)

    def test_regression_uses_same_geometry_and_approach(self):
        manifest = cases(HERE/'results/robust/regression.json')
        self.assertEqual(manifest['local'],dict(manifest['noise'],scenario='combined'))
        self.assertEqual(manifest['noise'],dict(manifest['clean'],scenario='terrain'))
        manifest['local']['noise_seed'] += 1
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)/'bad.json'
            path.write_text(json.dumps(manifest))
            with self.assertRaises(ValueError):
                cases(path)

    def test_actual_missing_packets(self):
        s, log = cases()['noise'], Exposures()
        row, _, _ = run_episode(BASELINE, s['seed'], s['speed'], s['x'], record=True,
                                 scenario=s['scenario'], noise_seed=s['noise_seed'], configure=log.attach)
        self.assertEqual(row['camera_frames'], log.count)
        self.assertEqual(row['dropped_frames'], len(log.dropped_ms))
        self.assertTrue(log.dropped_ms)
        self.assertTrue(all(ms%100==0 for ms in log.dropped_ms))


if __name__ == '__main__':
    unittest.main()
