"""Exercise the integrated controller with real simulated camera samples."""
import unittest

import numpy as np

from .mixed import Driver, course, episode, START, DT


class MixedTests(unittest.TestCase):
    def test_shift_scene_not_timer(self):
        # Same policy, speed and starting state. Move only the physical steps.
        times = []
        for shift in (-.17,.19):
            row,detail,_ = episode(course('stairs',offset=shift),Driver(),.70,START+round(5/.70/DT))
            self.assertEqual(row['most_edges'],4)
            self.assertEqual(len(detail),4)
            self.assertEqual(row['steps_passed'],4)
            self.assertEqual(row['park_pass'],1)
            times.append(row['first_action_ms'])
        self.assertGreater(times[1]-times[0],400)
        self.assertLess(times[1]-times[0],620)

    def test_no_depth_no_leg_action(self):
        row,_,_ = episode(course('stairs'),Driver(mode='blind'),.70,START+round(5/.70/DT))
        self.assertIsNone(row['first_fix_ms'])
        self.assertIsNone(row['first_action_ms'])
        self.assertEqual(row['steps_active'],0)

    def test_no_false_trigger_on_ramp_and_rough(self):
        row,_,_ = episode(course('plain'),Driver(),.70,START+round(8.5/.70/DT))
        self.assertEqual(row['most_edges'],0)
        self.assertEqual(row['bursts'],0)
        self.assertEqual(row['park_pass'],1)

    def test_mixed_and_stair_support(self):
        for kind,drive,n in [('mixed',8.5,1),('stairs',5.,4)]:
            row,detail,frames = episode(course(kind,204),Driver(),.70,START+round(drive/.70/DT),trace=True)
            self.assertEqual(row['active_pass'],1)
            self.assertEqual(row['steps_active'],n)
            self.assertTrue(all(r['passed'] and r['active'] for r in detail))
            for f in frames:
                if not f['edges'] or not f['target']:
                    self.assertFalse(np.any(f['delta']))


if __name__=='__main__':
    unittest.main()
