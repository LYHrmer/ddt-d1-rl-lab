"""Run .venv_mac/bin/python -m unittest d1_mac.test_visual after fetching meshes."""
import unittest

import mujoco as mj
import numpy as np

from d1_gpu_lab import assets
from .env import D, LIMITS, P, Q0, SUBSTEPS
from .fetch_meshes import mesh_dir
from .visual_model import make_visual_model


class VisualTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        if not mesh_dir().is_dir():
            raise unittest.SkipTest("Optional STL files absent. Run python -m d1_mac.fetch_meshes")
        cls.visual = make_visual_model()
        cls.flat = assets.make_model("flat")

    def test_vendor_mounts(self):
        m = self.visual
        ids = np.flatnonzero(m.geom_group == 2)
        self.assertEqual((m.nmesh, len(ids)), (11, 22))
        self.assertTrue(np.all(m.geom_type[ids] == mj.mjtGeom.mjGEOM_MESH))
        self.assertFalse(m.geom_contype[ids].any() or m.geom_conaffinity[ids].any())
        self.assertTrue(np.all(m.mesh_facenum > 0))
        vendor = assets._source("robot.xml", assets.ROBOT_SHA)
        for body in vendor.find("worldbody").iter("body"):
            bid = m.body(body.attrib["name"]).id
            geoms = body.findall("./geom[@class='visual']")
            attached = ids[m.geom_bodyid[ids] == bid]
            self.assertEqual(len(attached), len(geoms))
            for g, i in zip(geoms, attached):
                mesh = m.mesh(g.attrib["mesh"]).id
                self.assertEqual(m.geom_dataid[i], mesh)
                # The compiler aligns an STL with its principal axes. Compose
                # that offset with the vendor pose before comparing transforms.
                xyz = np.fromstring(g.get("pos", "0 0 0"), sep=" ")
                quat = np.fromstring(g.get("quat", "1 0 0 0"), sep=" ")
                quat /= np.linalg.norm(quat)
                p, q = np.empty(3), np.empty(4)
                mj.mju_mulPose(p, q, xyz, quat, m.mesh_pos[mesh], m.mesh_quat[mesh])
                np.testing.assert_allclose(m.geom_pos[i], p, rtol=0, atol=1e-10)
                self.assertAlmostEqual(abs(m.geom_quat[i] @ q), 1., places=10)

    def test_render_groups(self):
        # Build a native render list without creating a window or GL context.
        m = self.visual
        d = mj.MjData(m)
        d.qpos[:] = assets.initial_qpos(m)
        mj.mj_forward(m, d)
        scene = mj.MjvScene(m, maxgeom=128)
        opt = mj.MjvOption()
        opt.geomgroup[:] = (1, 0, 1, 0, 0, 0)
        opt.sitegroup[:] = 0
        mj.mjv_updateScene(m, d, opt, None, mj.MjvCamera(), mj.mjtCatBit.mjCAT_ALL, scene)
        visible = [g.objid for g in scene.geoms[:scene.ngeom]]
        self.assertCountEqual(visible, np.flatnonzero(np.isin(m.geom_group, (0, 2))))

    def test_same_physics(self):
        a, b = self.flat, self.visual
        self.assertEqual(a.opt.timestep, b.opt.timestep)
        for key in ("body_mass", "body_inertia", "body_ipos", "body_iquat", "body_pos",
                    "body_quat", "qpos0", "actuator_gear", "actuator_trnid", "actuator_ctrlrange"):
            np.testing.assert_array_equal(getattr(a, key), getattr(b, key), err_msg=key)
        for key in ("geom_bodyid", "geom_type", "geom_pos", "geom_quat", "geom_size",
                    "geom_contype", "geom_conaffinity", "geom_friction", "geom_group"):
            np.testing.assert_array_equal(getattr(a, key), getattr(b, key)[b.geom_group != 2],
                                          err_msg=key)
        np.testing.assert_array_equal(assets.initial_qpos(a), assets.initial_qpos(b))

    def test_matching_motion_with_wheel_contact(self):
        models = self.flat, self.visual
        data = [mj.MjData(m) for m in models]
        for m, d in zip(models, data):
            d.qpos[:] = assets.initial_qpos(m)
        target = np.zeros(16)
        for tick in range(125):
            target[3::4] = 8. if 20 <= tick < 100 else 0.
            for m, d in zip(models, data):
                d.ctrl[:] = np.clip(P*(Q0-d.qpos[7:]) + D*(target-d.qvel[6:]), -LIMITS, LIMITS)
                mj.mj_step(m, d, nstep=SUBSTEPS)
        for m, d in zip(models, data):
            mj.mj_forward(m, d)
            self.assertTrue(assets.cpu_contacts(m, d)[0].any())
            self.assertGreater(d.qpos[0], .05)
        for key in ("qpos", "qvel", "xpos", "xmat"):
            np.testing.assert_allclose(getattr(data[0], key), getattr(data[1], key),
                                       rtol=0, atol=1e-9, err_msg=key)


if __name__ == "__main__":
    unittest.main()
