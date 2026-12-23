"""Pitch and exact wheel support for the synchronized low/high D1 viewer."""
import unittest

from .d435_run import smooth_metrics
from .mixed_view import validate_split
from .smooth_audit import speed_std


class SmoothReplayTests(unittest.TestCase):
    def test_reject_mismatched_baseline(self):
        specs = dict(low=dict(x=.09, speed=.48), fast=dict(x=-.31, speed=.78))
        source = dict(smooth=specs, scenes={})
        for name, case in specs.items():
            clips = {key: [dict(q=[case['x']], target=v) for v in (0., case['speed'], 0.)]
                     for key in ('auto', 'wheels')}
            source['scenes'][name] = dict(clips=clips)
        validate_split(source)
        source['scenes']['low']['clips']['wheels'][1]['target'] += .01
        with self.assertRaises(ValueError):
            validate_split(source)

    def test_display_standard_deviation_and_per_riser_support(self):
        r = dict(complete=1, max_pitch_deg=13.2, speed=.50, traverse_mps=.53, traverse_rmse_mps=.05)
        r['speed_std_mps'] = speed_std(r)
        for i in range(1,5):
            r[f'rear{i}_upward_impulse_ns'] = 2.1*i
        event = smooth_metrics(r)
        self.assertAlmostEqual(event['speed_std_mps'],.04)
        self.assertAlmostEqual(event['max_pitch_deg'],13.2)
        self.assertAlmostEqual(event['rear2_upward_impulse_ns'],4.2)
        self.assertAlmostEqual(event['rear3_upward_impulse_ns'],6.3)
        event = smooth_metrics(r|dict(complete=0,rear3_upward_impulse_ns=None))
        self.assertIsNone(event['speed_std_mps'])
        self.assertIsNone(event['rear3_upward_impulse_ns'])
