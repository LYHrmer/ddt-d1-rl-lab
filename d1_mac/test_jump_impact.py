"""Check interpolation, actuator handover and a real closed-loop landing."""
import unittest
import numpy as np

from .drive_server import DT,Session
from .jump_impact import blend,impact_weights,soften
from .jump_recovery import recovery_weights


class ImpactTests(unittest.TestCase):
    def test_blend_and_limits(self):
        pair = impact_weights()['impact']
        self.assertNotIn('impact',recovery_weights())
        for p,rate,weight in [(0.,0.,0.),(.0635,0.,.5),(.048,.8,1.)]:
            x = blend(pair,p,rate)
            np.testing.assert_allclose(x,(1-weight)*np.array(pair[0])+weight*np.array(pair[1]))
            legs = [(0.,.25,-.40)]*4
            for frame in range(50):
                wheel,move = soften(frame,rate,.99,legs,x)
                if frame<31 or frame>=49:
                    self.assertEqual((wheel,move),(.99,legs))
                self.assertLessEqual(abs(wheel),1.)
                self.assertTrue((np.abs(move)<=[0,.25,.40]).all())

    def test_closed_loop(self):
        def jump(challenge):
            s = Session('nav_hub',challenge=challenge)
            peak = 0.
            for i in range(210):
                s.command(dict(speed=.55 if i<21 else .8,skill='scan' if i<21 else 'jump'),i*DT)
                s.step(i*DT)
                landing = s.sensors.landing
                self.assertGreaterEqual(landing.totals['impactG'],peak)
                peak = landing.totals['impactG']
                if s.crossing.phase=='done' and not landing.samples:
                    break
            self.assertIsNone(s.terminal)
            self.assertEqual(landing.totals['count'],1)
            self.assertGreater(peak,0.)
            self.assertLess(landing.totals['settleS'],.4)
            self.assertGreater(landing.totals['bodyGapM'],.02)
            return landing.totals
        old,new = map(jump,('leapRecovery','leap'))
        self.assertLess(new['impactG'],old['impactG'])
