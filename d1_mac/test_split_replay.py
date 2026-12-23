"""Require the two synchronized D435 views to share their physical approach."""
import unittest

from .mixed_view import validate_split


class SplitReplayTests(unittest.TestCase):
    def setUp(self):
        cases = dict(low=dict(x=.12, speed=.49), fast=dict(x=-.1, speed=.78))
        self.source = dict(split=cases, scenes={})
        for name, case in cases.items():
            clips = {key: [dict(q=[case['x']], target=v) for v in (0., case['speed'], 0.)]
                     for key in ('auto', 'wheels')}
            self.source['scenes'][name] = dict(clips=clips)

    def test_valid_replay_needs_both_bands(self):
        validate_split(self.source)
        self.source['scenes'].pop('fast')
        with self.assertRaises(ValueError):
            validate_split(self.source)

    def test_reject_different_start_or_speed(self):
        for field in ('x', 'speed'):
            with self.subTest(field=field), self.assertRaises(ValueError):
                self.source['split']['low'][field] += .001
                validate_split(self.source)
            self.source['split']['low'][field] -= .001

    def test_reject_different_command_clock(self):
        frames = self.source['scenes']['fast']['clips']['wheels']
        frames[2]['target'] = .78
        with self.assertRaises(ValueError):
            validate_split(self.source)
        frames.pop()
        with self.assertRaises(ValueError):
            validate_split(self.source)
