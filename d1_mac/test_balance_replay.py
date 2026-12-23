"""Axle support, speed and timing integrity for the low/mid-speed replay."""
import unittest

from .d435_run import BalanceImpulses, balance_approaches, balance_metrics
from .mixed_view import validate_split


class BalanceReplayTests(unittest.TestCase):
    def test_matching_approaches(self):
        specs = dict(low=dict(case=1,seed=43,x=.07,speed=.45),
                     mid=dict(case=2,seed=41,x=.27,speed=.55))
        self.assertEqual(balance_approaches(specs),
                         [('low',.45,0.,43,.07),('mid',.55,0.,41,.27)])
        source = dict(balance=specs,scenes={})
        for name, spec in specs.items():
            clips = {k:[dict(q=[spec['x']], target=v) for v in (0.,spec['speed'],0.)]
                     for k in ('auto','wheels')}
            source['scenes'][name] = dict(clips=clips)
        validate_split(source)
        source['scenes']['mid']['clips']['wheels'][1]['target'] = .56
        with self.assertRaises(ValueError):
            validate_split(source)
        for name, invalid in [('low',.55), ('mid',.549), ('mid',.75)]:
            with self.assertRaises(ValueError):
                balance_approaches(specs|{name:dict(specs[name],speed=invalid)})
        with self.assertRaises(ValueError):
            balance_approaches(dict(low=specs['low'], fast=specs['mid']))

    def test_incomplete_crossing_does_not_score_as_balanced(self):
        row = dict(front_upward_impulse_ns=32., rear_upward_impulse_ns=14., speed_span_mps=.4)
        event = balance_metrics(row)
        self.assertEqual((event['axle_gap_ns'],event['axle_peak_ns']), (18.,32.))
        self.assertEqual(event['speed_span_mps'],.4)
        row['rear_upward_impulse_ns'] = None
        event = balance_metrics(row)
        self.assertIsNone(event['axle_gap_ns'])
        self.assertIsNone(event['axle_peak_ns'])

    def test_repeated_contacts_and_two_axles(self):
        # Same substep, different wheels and contacts. Keep vertical increments
        # separate from normal forces, as well as from the opposite axle.
        class Recorder:
            def __init__(self):
                self.count = 9
                self.upward = {1:[0.]*4}
                self.detail = [dict(front_upward_impulse_ns=2.5,rear_upward_impulse_ns=6.)]

            def pre_contact(self, p, i, step, j):
                self.upward[step][j] += p

            def metrics(self, p, term):
                return {}

        class Replay(BalanceImpulses, Recorder):
            pass

        replay = Replay()
        for j, value in [(0,1.), (1,1.25), (1,.25), (2,4.)]:
            replay.pre_contact(value, 0, 1, j)
        replay.count += 1
        replay.pre_contact(2., 0, 1, 3)
        series = replay.metrics(None,None)['axle_impulses']
        self.assertEqual(series,dict(front=[(18,2.5)],rear=[(18,4.),(20,2.)]))
        replay.detail[0]['front_upward_impulse_ns'] = 3.
        with self.assertRaises(AssertionError):
            replay.metrics(None,None)


if __name__ == '__main__':
    unittest.main()
