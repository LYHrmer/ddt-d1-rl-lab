"""Guard rails for the short-slope D435 assist; no robot download required."""
import unittest
from types import SimpleNamespace
import numpy as np

from .elevation import X
from .terrain_grade import GradeAssist, sustained_rise


def field(z):
    h = np.repeat(z[:,None],3,axis=1)
    return SimpleNamespace(scan_tick=17,last_tick=17,travel=0.,
                           field=(0.,h,np.ones_like(h)))


class GradeTests(unittest.TestCase):
    def test_require_coherent_uphill(self):
        self.assertTrue(sustained_rise(field(.39*X)))
        for z in (np.zeros_like(X),-.39*X,.22*X,
                  .08*np.floor(X/.30),.34*np.clip(X,.55,.74)):
            self.assertFalse(sustained_rise(field(z)))

    def test_ignore_stale_or_missing_support(self):
        road = field(.39*X)
        road.last_tick += 16
        self.assertFalse(sustained_rise(road))
        road.last_tick = road.scan_tick
        road.field[2][:,1:] = 0.
        self.assertFalse(sustained_rise(road))
        road.field = None
        self.assertFalse(sustained_rise(road))

    def test_respect_stairs_brake_and_bounds(self):
        assist = GradeAssist()
        body = [.65,0.,0.,-3.8]
        action = np.array([-.13,-.3,2.,.08,-.25,1.])
        road = field(.39*X)
        for _ in range(65):
            wheel,act = assist.apply(body,.38,road,.46,action,[])
            self.assertLessEqual(wheel,1.)
            self.assertTrue(np.all(abs(act)<=[.25,.40,5.]*2))
        self.assertGreater(assist.ticks,0)
        for cmd,edges in ((.65,[(.4,.07)]),(0.,[])):
            body[0] = cmd
            wheel,act = assist.apply(body,.55,road,.46,action,edges)
            self.assertEqual(wheel,.46)
            self.assertIs(act,action)

    def test_flat_never_override(self):
        assist = GradeAssist()
        action = np.zeros(6)
        wheel,act = assist.apply([.60,0.,0.,0.],.61,field(np.zeros_like(X)),.41,action,[])
        self.assertEqual(wheel,.41)
        self.assertIs(act,action)
        self.assertEqual(assist.ticks,0)


if __name__=='__main__':
    unittest.main()
