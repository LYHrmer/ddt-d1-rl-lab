"""Check D435 observations, IMU tracking and real slalom collisions."""
import unittest
import numpy as np

from .drive_server import Session
from .vector_obstacle import Obstacle,run


class SlalomTests(unittest.TestCase):
    def test_flat_camera_does_not_trigger(self):
        session = Session('flat')
        planner = Obstacle()
        depth,_ = session.sensors.depth(session.p)
        self.assertIsNotNone(depth)
        plan = planner.step(depth,session.p.d.xmat[session.p.b].reshape(3,3),
                            session.sensors.velocity,.6)
        self.assertFalse(plan['detected'])
        self.assertEqual((plan['vy'],plan['yaw_rate']),(0.,0.))

    def test_real_depth_reverses_direction_and_holds_until_rear_clear(self):
        for seed,side in [(0,-1),(1,1)]:
            s = Session('slalom',layout=seed)
            p = s.p
            sensor = Obstacle()
            rot = p.d.xmat[p.b].reshape(3,3)
            blank = sensor.step(None,rot,np.zeros(2),.6)
            self.assertFalse(blank['detected'])
            depth,_ = s.sensors.depth(p)
            plan = sensor.step(depth,rot,np.zeros(2),.6)
            self.assertTrue(plan['detected'])
            for key in ('vy','yaw_rate'):
                self.assertGreater(side*plan[key],0.)
            stopped = sensor.step(None,rot,np.zeros(2),0.)
            self.assertEqual((stopped['vx'],stopped['vy'],stopped['yaw_rate']),(0.,0.,0.))
            for _ in range(100):
                held = sensor.step(None,rot,np.array([1.,0.]),.6)
            self.assertTrue(held['detected'])
            for _ in range(60):
                passed = sensor.step(None,rot,np.array([1.,0.]),.6)
            self.assertFalse(passed['detected'])

    def test_camera_ablation(self):
        vision = run()
        blind = run(blind=True)
        self.assertEqual(vision['boxes'],blind['boxes'])
        self.assertTrue(vision['passed'])
        self.assertFalse(vision['hit'])
        self.assertGreater(min(vision['min_gap_mm']),0.)
        self.assertGreater(vision['combined_motion_s'],.2)
        self.assertLess(vision['crossing_y_m'][0],0.)
        self.assertGreater(vision['crossing_y_m'][1],0.)
        self.assertEqual(blind['terminal'],'collision')
        self.assertIsNone(blind['first_seen_s'])
        self.assertTrue(blind['hit'])
        self.assertFalse(blind['passed'])
