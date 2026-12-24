"""Invariant checks for the cross-speed contact correction."""
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np

from .drive_server import Session
from .range_policy import Range, INIT, LOW, HIGH, load, save
from .support_policy import Support


def step(actor, pitch=0., turn_rate=0., forces=(120.,120.,120.,120.)):
    c,s=np.cos(pitch),np.sin(pitch)
    rot=np.array([[c,0.,s],[0.,1.,0.],[-s,0.,c]])
    actor.force=list(forces)
    return actor.step(None,rot,np.array([0.,0.,turn_rate]),.6,.6,np.zeros(6),np.zeros(2))


class RangeTests(unittest.TestCase):
    def test_weights(self):
        with TemporaryDirectory() as folder:
            p=Path(folder)/'range.json'
            for w in (LOW,HIGH,INIT):
                save(p,w)
                load.cache_clear()
                np.testing.assert_array_equal(load(p),w)
            for bad in (LOW-.1,HIGH+.1,INIT[1:],np.full_like(INIT,np.nan)):
                with self.assertRaises(ValueError):
                    save(p,bad)
            p.write_text(p.read_text().replace('range-v1','unknown'))
            load.cache_clear()
            with self.assertRaises(ValueError):
                load(p)

    def test_gating(self):
        # Isolated turning, pitch, or swing of a single leg.
        for pitch, yaw, legs in [(0., 1., [0, 3]), (.16, 0., [1, 2]), (.16, 1., [0])]:
            a, b = Range(INIT), Support()
            for actor in (a,b):
                actor.flex = [.4 if j in legs else 0. for j in range(4)]
            for x,y in zip(step(a,pitch,yaw),step(b,pitch,yaw),strict=True):
                np.testing.assert_array_equal(x,y)
            self.assertEqual(a.recovery,0.)

    def test_memory_bounds_and_reset(self):
        a,b = Range(INIT),Range(INIT,feedback=False)
        for actor in (a,b):
            actor.flex=[.4,0.,0.,.4]
            legs,delta,turn = step(actor,.16,.9,(240.,240.,40.,40.))
            self.assertLessEqual(abs(turn),5.)
            self.assertLessEqual(max(abs(delta)),5.)
            self.assertLessEqual(max(abs(legs[:,2])),.4)
        self.assertEqual(b.recovery,0.)
        self.assertGreater(a.recovery,0.)
        self.assertGreater(a.sides[0],a.sides[1])
        self.assertLessEqual(max(map(abs,a.trim)),.065)
        for _ in range(120):
            before = a.recovery
            step(a)
            self.assertLessEqual(a.recovery,before)
        self.assertEqual(a.recovery,0.)
        a.reset()
        self.assertEqual(a.sides,[0.,0.])
        self.assertEqual(a.trim,[0.]*4)

    def test_default_and_previous(self):
        for route in ('quad_52101_058','quad_52101_062','quad_54123_cross'):
            self.assertIs(type(Session(route).quad),Range)
            self.assertIs(type(Session(route,use_range=False).quad),Support)
