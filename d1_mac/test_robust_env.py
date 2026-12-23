"""Sensor randomization, multi-column filtering and physical geometry invariants."""
import unittest

import numpy as np

from .elevation import project
from .elevation_check import Scene, render
from .mixed_scene import course
from .robust_env import Perturb, build_world, geometry, SIGMA_MM, DROP
from .robust_policy import robust_faces, RobustMap


class RobustEnvironmentTests(unittest.TestCase):
    def test_independent_streams_and_zero_depth(self):
        a,b = (Perturb(m,771) for m in ('sensor','combined'))
        body,g = np.zeros(8),np.array([0.,0.,-1.])
        z = np.ones((40,10))
        z[0] = 0.
        values = []
        for t in range(2000):
            depth = None if t%5 else z
            v,p,h = a(t,body,g,depth)
            w,q,k = b(t,body,g,depth)
            np.testing.assert_array_equal(v,w)
            np.testing.assert_array_equal(p,q)
            self.assertAlmostEqual(np.linalg.norm(q),1.)
            self.assertAlmostEqual(v[3],10.*np.arcsin(q[0]))
            if h is not None:
                np.testing.assert_array_equal(h,k)
                np.testing.assert_array_equal(h[0],0.)
                values.append(h[1:]*1000.-1000.)
            else:
                self.assertIsNone(k)
        self.assertEqual(a.frames,400)
        self.assertEqual(a.frames-a.dropped,len(values))
        self.assertAlmostEqual(a.dropped/a.frames,DROP,delta=.05)
        self.assertAlmostEqual(np.std(values),SIGMA_MM,delta=.08)
        self.assertAlmostEqual(np.mean(values),0.,delta=.06)
        self.assertFalse(body.any())
        for mode in ('clean','terrain'):
            data = Perturb(mode,771)(0,body,g,z)
            for original,sample in zip((body,g,z),data):
                self.assertIs(original,sample)

    def test_step_under_pose_error_and_noise(self):
        for scene in (Scene('step',.05,.05),Scene('flat'),Scene('ramp',grade_x=.08),
                      Scene('drop',-.05,-.05)):
            z,g,_ = render(scene)
            hits = observed = 0
            for j in range(28):
                _,gravity,packet = Perturb('sensor',j)(0,np.zeros(8),g,z)
                if packet is None:
                    continue
                observed += 1
                edges = robust_faces(*project(packet,gravity))
                if scene.name!='step':
                    self.assertEqual(edges,[])
                elif edges:
                    self.assertEqual(len(edges),1)
                    x,h = edges[0]
                    self.assertAlmostEqual(x,1.20,delta=.010)
                    self.assertAlmostEqual(h,.050,delta=.004)
                    hits += 1
            self.assertGreater(observed,15)
            if scene.name=='step':
                self.assertGreaterEqual(hits,.95*observed)

    def test_drops_do_not_confirm_or_refresh(self):
        z,g,_ = render(Scene('step',.05,.05))
        m = RobustMap()
        for t in range(12):
            self.assertEqual(m.update(t,.0,g,z if t in (0,10) else None),[])
        self.assertEqual(len(m.update(12,0.,g)),1)
        stamp = m.stamp.copy()
        for t in range(13,312):
            edges = m.update(t,0.,g)
        np.testing.assert_array_equal(m.stamp,stamp)
        self.assertFalse(edges)
        self.assertFalse(m.count.any())

    def test_terrain_physical_boxes_and_edge_scoring_agree(self):
        rises,treads = geometry('terrain',341)
        self.assertEqual((rises,treads),geometry('combined',341))
        self.assertNotEqual((rises,treads),geometry('combined',343))
        self.assertEqual(geometry('sensor',341),geometry('clean',349))
        self.assertTrue(all(.046<=z<=.054 for z in rises))
        self.assertTrue(all(.285<=x<=.315 for x in treads))
        w = build_world('combined',341)
        for i,(x,z) in enumerate(w.edges):
            geom = w.model.geom(f'platform_{i}')
            self.assertAlmostEqual(x,geom.pos[0]-geom.size[0])
            self.assertAlmostEqual(z,geom.pos[2]+geom.size[2])
            self.assertAlmostEqual(w.ground(x+.001),z)
            self.assertAlmostEqual(w.ground(x-.001),z-rises[i])
            end = 20. if i==3 else w.edges[i+1][0]
            self.assertAlmostEqual(geom.pos[0]+geom.size[0],end)
        with self.assertRaises(ValueError):
            course('stairs',stair_geometry=((.05,)*4,(-.3,)*3))
        with self.assertRaises(ValueError):
            geometry('bad',42)


if __name__=='__main__':
    unittest.main()
