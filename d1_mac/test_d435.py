"""CPU-only D435 regression tests. No network or physical camera required."""
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import mujoco as mj
import numpy as np

from .d435 import Depth, K, NEW, OPTICAL, R, fov
from .d435_run import profile, trial
from .d435_visual import fasteners
from .mixed import Plant, US, VS, T_BODY_CAMERA, course
from .mixed_scene import Sensors
from .mixed_view import pack_depth


class D435Tests(unittest.TestCase):
    def test_replay_fasteners(self):
        # Check the actual vertex rings in mm without fetching any vendor STL.
        parts = {name: triangles*1000 for name, triangles, _ in fasteners()}
        top = np.array([[x, y, 94.] for x in (242.5, 297.5) for y in (-55., 0.)])
        rear = np.array([[386.9232364, y, 111.88] for y in (-40., 5.)])

        def check(name, seats, axis, radius, bottom, height, sides):
            vertices = parts[name].reshape(len(seats), -1, 3)
            for seat, mesh in zip(seats, vertices):
                offsets = np.unique(mesh, axis=0) - seat
                axial = offsets @ axis
                radial = offsets - axial[:, None]*axis
                np.testing.assert_allclose(np.linalg.norm(radial, axis=1), radius, atol=1e-6)
                np.testing.assert_allclose(np.sort(axial), np.repeat([bottom, bottom+height], sides),
                                           atol=1e-6)

        up = np.array([0., 0., 1.])
        check('washers', top, up, 4.55, 0, .72, 40)
        check('caps', top, up, 3.55, .72, 2.1, 40)
        check('sockets', top, up, 1.65, 2.82, .05, 6)
        check('m3_heads', rear, -R[:, 2], 2.9, 0, 2.45, 40)
        check('m3_sockets', rear, -R[:, 2], 1.38, 2.45, .02, 6)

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
