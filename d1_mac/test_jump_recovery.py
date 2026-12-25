"""Checks for loaded actions and landing telemetry in the deployed simulator."""
import unittest

import numpy as np

from .drive_server import DT,Session
from .jump_recovery import SCALE,conditioned,light_fraction,policy,recovery_weights
from .jump_motor import knee_load,power_weights


class TestRecovery(unittest.TestCase):
    def test_residual_channels(self):
        w = power_weights()
        zero = np.zeros_like(SCALE)
        decoded = policy(zero)
        keys = ('frames','loaded','gains')
        for key in keys[:2]:
            self.assertEqual(w[key],decoded[key])
        # Perturb each dimension, including the first and last retraction sample.
        for i in range(len(zero)):
            x = zero.copy()
            x[i] = -SCALE[i]
            adjusted = policy(x)
            self.assertTrue(any(decoded[k]!=adjusted[k] for k in keys),i)

    def test_light_interpolation(self):
        base = recovery_weights()
        q = np.zeros(23)
        for angle,factor in ((-1.544,0.),(-1.537,0.),(-1.53475,.5),(-1.532,1.)):
            q[9::4] = angle
            self.assertAlmostEqual(light_fraction(q),factor)
            self.assertEqual(knee_load(q)*factor,0.)
            w = conditioned(base,q)
            self.assertIs(conditioned(power_weights(),q),power_weights())
            for a,b in (('frames','light'),('gains','lightGains')):
                target = (1-factor)*np.array(base[a])+factor*np.array(base[b])
                np.testing.assert_allclose(w[a],target,atol=1e-12)
            for rows in ('loaded','frames'):
                self.assertTrue((np.abs(w[rows])<=np.array([1.]+[.25,.4]*4)).all())

    def test_jump_and_meter(self):
        results = []
        for name in ('leapPower','leapRecovery'):
            s = Session('nav_hub',challenge=name)
            for i in range(210):
                s.command(dict(speed=.55 if i<21 else .8,skill='scan' if i<21 else 'jump'),i*DT)
                s.step(i*DT)
                if s.terminal or (s.crossing.phase=='done' and not s.sensors.landing.samples):
                    break
            self.assertIsNone(s.terminal)
            self.assertEqual(s.crossing.phase,'done')
            self.assertFalse(s.sensors.wheel_contact)
            packet = s.snapshot()
            self.assertEqual(packet['landing']['count'],1)
            self.assertLess(packet['energy']['peakW'],3550.)
            results.append(packet['landing'])
        a,b = results
        self.assertGreater(b['bodyGapM'],a['bodyGapM'])
        self.assertGreater(b['bodyGapM'],.03)
        self.assertLess(b['tiltDeg'],a['tiltDeg'])
        self.assertLess(b['settleS'],a['settleS'])
