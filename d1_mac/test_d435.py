"""CPU-only D435 regression tests. No network or physical camera required."""
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import mujoco as mj
import numpy as np

from .d435 import Depth, K, NEW, OPTICAL, R, fov
from .d435_run import profile, trial
from .mixed import Plant, US, VS, T_BODY_CAMERA, course
from .mixed_scene import Sensors
from .mixed_view import pack_depth


class D435Tests(unittest.TestCase):
    def test_mount(self):
        world = course('stairs',d435=True)
        m = world.model
        self.assertAlmostEqual(m.body_mass.sum()-course('stairs').model.body_mass.sum(),.12966891569)
        self.assertEqual(m.nq,23)
        self.assertNotEqual(m.geom('d435_case').contype[0],0)
        np.testing.assert_allclose(fov(),[79.42941616,63.84292424])
        p = Plant(m)
        cam = p.d.cam(OPTICAL)
        base = p.d.xmat[p.b].reshape(3,3)
        np.testing.assert_allclose(cam.xpos,p.d.xpos[p.b]+base@T_BODY_CAMERA)
        np.testing.assert_allclose(cam.xmat.reshape(3,3)*[1,-1,-1],base@R,atol=1e-10)
        idx = m.cam(OPTICAL).id
        np.testing.assert_array_equal(m.cam_resolution[idx],[640,480])
        px = m.cam_intrinsic[idx]*np.tile(m.cam_resolution[idx]/m.cam_sensorsize[idx],2)
        np.testing.assert_allclose(px[:2],K.diagonal()[:2],rtol=1.e-6)
        np.testing.assert_allclose((m.cam_resolution[idx]-1)/2-px[2:],K[:2,2],atol=1.e-5)

    def test_depth_and_encoding(self):
        p = Plant(course('flat',d435=True).model)
        sensor = Sensors(d435=True)
        z,_ = sensor.depth(p)
        dense = Depth(full=True).read(p.m,p.d)
        np.testing.assert_array_equal(dense[np.ix_(VS,US)],np.rint(z*1000))
        # Independent ground intersection along an off-axis pixel, not radial range.
        u,v = 410,410
        ray = R @ np.linalg.solve(K,np.array([u,v,1.]))
        expected = -p.d.cam(OPTICAL).xpos[2]/ray[2]
        self.assertAlmostEqual(dense[v,u]/1000,expected,delta=.00051)
        p.tick = 1
        self.assertEqual(sensor.depth(p),(None,None))
        with TemporaryDirectory() as tmp:
            file = Path(tmp)/'depth.npz'
            np.savez(file,depth_mm=dense[None],ticks=[0],K=K)
            buf = bytearray()
            sample = dict(scan=[],z_mm=np.rint(z*1000))
            index = pack_depth(file,[sample],profile(),buf)
            runs = np.frombuffer(buf,dtype='<u4').reshape(-1,2)
            self.assertEqual(index,[[0,0,len(runs)]])
            decoded = np.repeat(runs[:,1],np.diff(runs[:,0].astype(int),prepend=0))
            np.testing.assert_array_equal(decoded,dense.ravel())
            sample['z_mm'][0,0]+=1
            with self.assertRaises(AssertionError):
                pack_depth(file,[sample],profile(),bytearray())

    def test_closed_loop(self):
        world = course('stairs',offset=-.17,d435=True)
        row,risers,_ = trial(world,NEW,43,.6,.083,'after')
        self.assertEqual(row['park_pass'],1)
        self.assertEqual(row['steps_active'],4)
        self.assertIsNotNone(risers[1]['rear_loaded_ms'])


if __name__ == '__main__':
    unittest.main()
