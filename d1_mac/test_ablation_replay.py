"""Shared initial conditions and weight provenance for D435 comparisons."""
import json
from pathlib import Path
import tempfile
import unittest

from .d435_run import ablation_plan, demo_cases, digest


class AblationReplayTests(unittest.TestCase):
    def setUp(self):
        root = tempfile.TemporaryDirectory()
        self.addCleanup(root.cleanup)
        self.manifest_path = Path(root.name)/'replay.json'
        self.weights = self.manifest_path.parent/'weights'/'example.npz'
        self.weights.parent.mkdir()
        self.weights.write_bytes(b'fixture')
        self.plan = dict(case=11, speed=.77, seed=42, x=-.12, train_seed=130401,
                         full='weights/example.npz',
                         variants=[dict(id=f'arm{i}', label=f'对比{i}', weights='weights/example.npz')
                                   for i in range(6)])

    def load(self):
        self.manifest_path.write_text(json.dumps(self.plan))
        return ablation_plan(self.manifest_path)

    def test_shared_case_and_manifest_relative_paths(self):
        config, arms = self.load()
        for key in ('case', 'speed', 'seed', 'x', 'train_seed'):
            self.assertEqual(config[key], self.plan[key])
        self.assertEqual(arms[0], ('auto', 'full', self.weights))
        self.assertEqual(len(arms), 7)
        for i, (variant, (slot, arm, path)) in enumerate(zip(config['variants'], arms[1:])):
            self.assertEqual((slot, arm, path), (f'v{i+1}', f'arm{i}', self.weights))
            self.assertEqual(variant, dict(id=arm, label=f'对比{i}', slot=slot))
        self.assertEqual(config['sha256'], {key: digest(self.weights) for _, key, _ in arms})
        self.assertNotIn('weights/', json.dumps(config))

    def test_reject_missing_arm_duplicate_id_and_invalid_start(self):
        last = self.plan['variants'].pop()
        with self.assertRaises(ValueError):
            self.load()
        self.plan['variants'].append(last)
        for key in ('full', 'arm0', ''):
            last['id'] = key
            with self.assertRaises(ValueError):
                self.load()
        last['id'] = 'arm5'
        self.plan['x'] = float('inf')
        with self.assertRaises(ValueError):
            self.load()

    def test_legacy_pace_has_both_standard_replays(self):
        self.assertEqual([case[0] for case in demo_cases(pace=True)], ['typical', 'fast'])
