"""Mac/Task A interface tests. Use the sibling ATEC checkout and local XML."""
import unittest

import numpy as np

from .atec_bridge import (PUBLISHED, Camera, T_BODY_CAMERA, Plant, scene,
                          Actor, episode, load_base, K_TASK_A, US, VS)
from .atec_commands import profiles
from .atec_terrain import stairs
from task_a.tools.d1g2_taska_depth import DepthProfile
from task_a.tools.d1g2_taska_lift import TaskALift


class CameraTests(unittest.TestCase):
    def test_stair_survey(self):
        for rise in (.05,-.05,.10,-.10):
            p = stairs(rise)
            p.reset(1.35)
            rot = p.d.xmat[p.b].reshape(3,3)
            z,_ = Camera().capture(p,p.d.xpos[p.b]+rot@T_BODY_CAMERA,rot)
            profile = DepthProfile()
            result = profile.survey(z,-rot[2])
            self.assertAlmostEqual(result['rise_m'],rise,places=4)
            self.assertGreaterEqual(result['visible_levels'],3)
            self.assertIsNone(profile.measure(z,-rot[2]))

    def test_profiles(self):
        cases = profiles()
        self.assertEqual(len(cases),8)
        for _,commands in cases:
            self.assertEqual(commands.shape,(350,))
            self.assertEqual(commands[9],0.)
            self.assertEqual(commands[290],0.)
            self.assertEqual(commands[10],commands[34])

    def test_complete_and_missing_depth(self):
        p = Plant(scene())
        for seed in (41,42,43):
            actor = Actor(PUBLISHED/f'p1-{seed}.npz')
            base = load_base(PUBLISHED/f'p0-{seed}.npz')
            row,_,_ = episode(p,base,actor,'p1',1.30,.70)
            self.assertEqual(row['first_fix_ms'],140)
            self.assertEqual(row['cover_hits'],0)
            self.assertEqual(row['active_pass'],1)
            blackout,_,_ = episode(p,base,actor,'blackout',1.30,.70)
            self.assertIsNone(blackout['first_fix_ms'])
            self.assertEqual(blackout['active'],0)

    def test_task_a_action_contract_on_camera_frames(self):
        # This is an interface test. Proprioception and nominal actions below
        # are synthetic inputs, not an Isaac navigation or G2 rollout.
        p = Plant(scene())
        camera = Camera()
        actor = Actor(PUBLISHED/'p1-42.npz')
        nominal = np.linspace(-.3,.3,23,dtype='f')
        proprio = np.zeros(81,dtype='f')
        proprio[0],proprio[11] = .7,-1.
        guard = [0,3,6,9,*range(16,23)]
        for mode in ('shadow','assist'):
            branch = TaskALift(K_TASK_A,30.,actor,mode)
            proposals = applied = 0
            for tick in range(120):
                depth = None
                if tick%5==0:
                    p.reset(1.3+.014*tick)
                    rot = p.d.xmat[p.b].reshape(3,3)
                    z,_ = camera.capture(p,p.d.xpos[p.b]+rot@T_BODY_CAMERA,rot)
                    depth = np.full((480,640),np.nan,dtype='f')
                    depth[np.ix_(VS,US)] = z
                out,state = branch.step(tick,proprio,[.7,0.,0.],nominal,depth)
                proposals += bool(np.any(state['proposed_delta']))
                applied += not np.array_equal(out,nominal)
                np.testing.assert_array_equal(out[guard],nominal[guard])
            self.assertGreater(proposals,0)
            self.assertEqual(applied,proposals if mode=='assist' else 0)


if __name__=='__main__':
    unittest.main()
