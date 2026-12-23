"""Check physical ATEC tile dimensions, camera visibility and unsupported ground."""
from collections import Counter
import unittest

import mujoco as mj
import numpy as np

from . import atec_courses as ac
from .mixed_scene import Sensors
from .step_env import Plant


def downward(p,x,y=0.):
    """Only D435-visible terrain. Robot and adapter cannot block this probe."""
    hit = np.array([-1],np.int32)
    dist = mj.mj_ray(p.m,p.d,np.array([x,y,10.]),np.array([0.,0.,-1.]),
                     np.array([1,0,0,0,0,0],np.uint8),True,-1,hit)
    if dist < 0. or hit[0]<0:
        raise AssertionError(f'No ground at {(x,y)}')
    return 10.-dist


class AtecTests(unittest.TestCase):
    def test_original_sequence_and_full_physics(self):
        self.assertEqual(Counter(ac.SEQUENCE),dict(zip(ac.ROUTES,(3,4,2,2,2,2))))
        self.assertEqual(ac.SEQUENCE[6:10],ac.ROUTES[2:4]*2)
        self.assertEqual(ac.SEQUENCE[10:14],ac.ROUTES[4:6]*2)
        rises = [68.64249,-147.07843,107.55163,-197.12530]
        for i,route in enumerate(ac.SEQUENCE):
            with self.subTest(tile=i,route=route):
                world = ac.build(route,seed=i)
                self.assertTrue(world.ground_relative and world.d435)
                self.assertEqual(world.edges,[])
                p = Plant(world.model)
                for x in (0.,2.731,5.338,11.5,13.462,19.15,22.):
                    self.assertAlmostEqual(downward(p,x),world.ground(x),places=5)
                if route.startswith('pyramid_stairs'):
                    rise = rises[i-10]*.001
                    self.assertAlmostEqual(downward(p,2.65),rise,places=6)
                    self.assertAlmostEqual(downward(p,11.5),27*rise,places=5)
                    self.assertAlmostEqual(downward(p,11.5,8.85),rise,places=6)
                    self.assertAlmostEqual(downward(p,20.35),rise,places=6)
                    self.assertAlmostEqual(downward(p,20.65),0.,places=6)
                if route.startswith('hf_'):
                    self.assertGreater(abs(downward(p,11.5)),2.85)
                    self.assertLess(abs(downward(p,11.5,8.)),.75)

    def test_rough_grid_is_two_dimensional_and_reproducible(self):
        rows = [ac.build('random_rough',i).model.hfield_data for i in (2,2,3)]
        np.testing.assert_array_equal(rows[0],rows[1])
        self.assertFalse(np.array_equal(rows[0],rows[2]))
        grid = rows[0].reshape(201,201)
        self.assertGreater(float(np.ptp(grid[100,:])),.6)
        self.assertGreater(float(np.ptp(grid[:,100])),.6)
        self.assertFalse(grid[:3].any())
        np.testing.assert_allclose(np.unique(grid),np.arange(6)/5.)

    def test_short_relief_and_camera(self):
        for route in ac.ROUTES:
            with self.subTest(route=route):
                world = ac.build(route,level=.5,short=True)
                other = ac.build(route,level=1.,short=True)
                np.testing.assert_allclose([z*2. for _,z in world.profile],
                                           [z for _,z in other.profile])
                p = Plant(world.model)
                self.assertAlmostEqual(downward(p,7.25),0.)
                cam = Sensors(d435=True,elevation=True)
                depth,_ = cam.depth(p)
                self.assertGreater(np.count_nonzero(depth),1000)
                self.assertEqual(depth.shape,(120,80))
                if route.startswith('pyramid_stairs'):
                    n = sum(x==y for (x,_),(y,_) in zip(world.profile,world.profile[1:]))
                    self.assertEqual(n,8)

    def test_auxiliary_placements(self):
        pit = Plant(ac.build('pit_and_platform').model)
        lane = Plant(ac.build('pit_platform_lane').model)
        self.assertAlmostEqual(downward(pit,3.),-1.)
        self.assertAlmostEqual(downward(pit,3.,4.),downward(lane,3.))
        self.assertAlmostEqual(downward(lane,3.,-4.),-1.)
        self.assertTrue(1.<downward(lane,3.)<1.2)
        bin_world = Plant(ac.build('flat_with_bin').model)
        self.assertAlmostEqual(downward(bin_world,6.01),.505)
        self.assertAlmostEqual(downward(bin_world,7.),.005)
        self.assertAlmostEqual(downward(bin_world,5.99),0.)
        self.assertAlmostEqual(downward(Plant(ac.build('plane').model),7.),0.)

    def test_reject_invalid(self):
        for route,seed,level in [('flat',-1,1.),('other',0,1.),('flat',2,float('nan')),
                                 ('random_rough',0,0.),('pyramid_stairs',0,2.001)]:
            with self.assertRaises(ValueError):
                ac.build(route,seed=seed,level=level)


if __name__=='__main__':
    unittest.main()
