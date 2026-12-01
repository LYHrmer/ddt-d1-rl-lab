import unittest

import numpy as np

from tools111 import course as original
from tools116.score import lidar_effects as original_lidar
from tools119 import course


class ShiftedStepTest(unittest.TestCase):
    def test_only_step_moves_in_ground_measurement(self):
        x = np.linspace(1., 7., 1801)
        for y in (-.18, .18):
            np.testing.assert_array_equal(course.ground('development',x,y,box=False),
                                          original.ground('development',x,y,box=False))
        x = np.asarray([5.01,5.06,5.50,5.84,5.91])
        np.testing.assert_array_equal(course.ground('development',x,0.), [0.,.03,.03,0.,0.])
        np.testing.assert_array_equal(original.ground('development',x,0.), [0.,0.,.03,.03,0.])

    def test_precontact_sensor_window_uses_actual_edge(self):
        n = 8
        trace = dict(front_extent_x=np.asarray([5.,5.01,5.025,5.045,5.06,5.08,5.10,5.13,5.14]),
                     front_platform_touch=np.zeros(n,bool), capture_used=np.zeros(n,int), base_cmd=np.ones(n),
                     actor_frame_command=np.zeros((n,3),np.float32), applied_lift_fk=np.zeros((n,4)),
                     measured_relative_z=np.zeros((n+1,4)))
        self.assertEqual(course.lidar_effects(trace,np.zeros(n))['end_tick_exclusive'],2)
        self.assertEqual(original_lidar(trace,np.zeros(n))['end_tick_exclusive'],6)
