"""Contact-based sideways motion and priority over driving commands."""
import math
import unittest
import numpy as np

from .drive_server import Session, validate, TIMEOUT
from .sidestep import SideStep
from .step_env import R


class SideTests(unittest.TestCase):
    def test_mirror_and_reverse(self):
        a,b = SideStep(),SideStep()
        self.assertIsNone(a.step(0))
        for _ in range(51):
            left,right = np.array(a.step(1)),np.array(b.step(-1))
            np.testing.assert_allclose(left,right[[1,0,3,2]]*[-1,1,1])
        for _ in range(12):
            last = a.step(-1)
        np.testing.assert_allclose(last,0.)
        a.step(-1)
        self.assertEqual(a.direction,-1)

    def test_displacement_and_clearance(self):
        for direction in (1,-1):
            with self.subTest(direction=direction):
                s = Session('flat',legacy=True)
                s.command(dict(side=direction,speed=.6,turn=.75),0.)
                self.assertEqual((s.target,s.turn),(0.,0.))
                p = s.p
                x = float(p.d.qpos[0])
                heights = np.zeros(4)
                peak = 0.
                for i in range(200):
                    if i==150:
                        s.command(dict(stop=True,side=direction),0.)
                    s.step(.01)
                    a = abs(p.d.geom_xmat[p.w,8])
                    h = p.d.geom_xpos[p.w,2]-R*np.sqrt(np.maximum(0.,1-a*a))-.02*a
                    heights = np.maximum(heights,h)
                    rot = p.d.xmat[p.b]
                    peak = max(peak,abs(math.degrees(math.atan2(rot[3],rot[0]))))
                    if i<150:
                        np.testing.assert_allclose(p.io.last_clipped[3::4],0.)
                    if i==189:
                        rest = float(p.d.qpos[1])
                self.assertIsNone(s.terminal)
                self.assertLess(peak,5.)
                self.assertGreater(min(heights),.01)
                self.assertGreater(direction*p.d.qpos[1],.28)
                self.assertLess(abs(p.d.qpos[0]-x),.08)
                self.assertLess(abs(p.d.qpos[1]-rest),.01)
                self.assertEqual(s.snapshot()['status'],'stopped')
                s.command(dict(speed=.6),.1)
                for _ in range(55):
                    s.step(.1)
                self.assertGreater(p.d.qpos[0]-x,.28)

    def test_stale_input_and_pause(self):
        for bad in (True,1.1,float('nan'),'q'):
            with self.assertRaises(ValueError):
                validate(dict(session='0123456789abcdef',side=bad))
        s = Session('flat',legacy=True)
        for legs in (np.zeros((4,4)),np.full((4,3),np.nan)):
            with self.assertRaises(ValueError):
                s.p.advance(0.,np.zeros(6),leg_offsets=legs)
        s.command(dict(side=-1),0.)
        for _ in range(25):
            s.step(.1)
        s.command(dict(side=1,paused=True),1.)
        tick = s.p.tick
        s.step(1.1)
        self.assertEqual(tick,s.p.tick)
        s.command(dict(side=-1),2.)
        for _ in range(20):
            s.step(2.+TIMEOUT+.1)
        self.assertFalse(s.snapshot()['stepping'])
        self.assertFalse(s.side)
