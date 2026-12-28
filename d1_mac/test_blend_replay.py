"""Validate the two distinct outputs of the dynamic-weight replay."""
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from . import blend_replay as viewer
from .conditional_replay import controls


class BlendReplayTests(unittest.TestCase):
    def setUp(self):
        self.g = SimpleNamespace(in_recovery=True, settle_age=2, mode=2, mix=(1., 1.),
                                 decision=(0.,), horizons=(-1., .23, 1.),
                                 blend_weights=(.2, .3, .5), traction_values=(-.1, .9))

    def test_selected_scores(self):
        g = self.g
        sample = controls(g)
        self.assertEqual(sample['blend'], g.blend_weights)
        self.assertEqual(sample['tractionValues'], g.traction_values)
        for weights in [(.5, .5), (.0, .5, .4), (float('nan'), .1, .9), (-.1, .3, .8)]:
            with self.assertRaises(ValueError), patch.object(g, 'blend_weights', weights):
                controls(g)
        for values in [(1.,), (float('nan'), .5), (-1., 1.1)]:
            with self.assertRaises(ValueError), patch.object(g, 'traction_values', values):
                controls(g)
        g.in_recovery = False
        self.assertEqual(controls(g), {})

    def test_weights_are_held(self):
        f = dict(controls(self.g), t=.10)
        held = dict(f, t=.12, chosen=False)
        records = viewer.trace([{}, f, held, {}])
        self.assertEqual(len(records), 1)
        self.assertEqual(records[0]['decisionTime'], .08)
        self.assertEqual(records[0]['tractionValues'], f['tractionValues'])
        self.assertEqual(records[0]['blend'], f['blend'])
        for changed in [dict(held, tractionValues=(.2, .1)), dict(held, blend=(.3, .3, .4))]:
            with self.assertRaises(ValueError):
                viewer.trace([f, changed])
        with self.assertRaises(ValueError):
            viewer.trace([f], fixed=(.3, .3, .4))

    def test_prior_and_current_action_matrices(self):
        new = dict(controls(self.g), t=.10)
        old = {k: v for k, v in new.items() if k not in ('blend', 'tractionValues')}
        pair = dict(tracks=[dict(frames=[old]), dict(frames=[new])])
        counts = [[0]*4, [0, 0, 1, 0]]
        row = dict(name='HL0', prior=counts, decisions=counts,
                   old_force=[1., 2., 0., 0., 0.], new_force=[2., 1., 0., 0., 0.])
        with patch.object(viewer, 'compare', return_value=pair):
            data = viewer.paired(row, None, None, 'hard')
        self.assertAlmostEqual(sum(data['fixedWeights']), 1.)
        self.assertEqual(data['fixedWeights'], old['blend'])
        self.assertNotIn('tractionValues', data['previousDecisions'][0])
        self.assertEqual(data['tracks'][1]['allocations'], [0, 0, 1, 0])
        self.assertEqual(data['tracks'][1]['tractionImpulses'], row['new_force'])
        self.assertEqual(data['tracks'][0]['tractionImpulses'], row['old_force'])
        old.pop('blend')
        # Identical axle counts with the opposite pose must fail.
        row['decisions'] = counts[::-1]
        with patch.object(viewer, 'compare', return_value=pair), self.assertRaises(ValueError):
            viewer.paired(row, None, None, 'hard')
