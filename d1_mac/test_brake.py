"""Deployment checks for the native speed-change branch."""
import unittest
import numpy as np

from .grip_brake import Transfer, brake_weights, LIMIT
from .grip_wide import Wide
from .grip_train import run


class TransferTests(unittest.TestCase):
    def test_weights(self):
        w = brake_weights()
        self.assertEqual(w.shape, LIMIT.shape)
        self.assertFalse(w.flags.writeable)
        self.assertTrue(np.isfinite(w).all())
        self.assertTrue((np.abs(w) <= LIMIT).all())

    def test_history(self):
        controller = Transfer()
        def tick(cmd):
            body = np.array([cmd,.61,cmd-.61,0.,0.])
            return controller.step(body,.61,[],np.zeros(6),(.61,.61),[98.,98.,102.,102.])
        for cmd in (.53,.545,.545,.545):
            np.testing.assert_array_equal(tick(cmd), np.zeros(6))
            self.assertEqual(controller.braking,0.)
        np.testing.assert_array_equal(tick(.54),np.zeros(6))
        gain = controller.braking
        self.assertGreater(gain,0.)
        tick(.54)
        self.assertLess(controller.braking,gain)
        controller.reset()
        self.assertIsNone(controller.last_request)
        self.assertEqual(controller.braking,0.)

    def test_constant(self):
        domain=dict(mass=1.12, inertia=1.09, mu=.43, damping=.96, delay=3)
        job=domain,.55,True,False
        baseline=run(job,controller=lambda _:Wide(),audit=True,stage_detail=True)
        actual=run(job,controller=lambda _:Transfer(),audit=True,stage_detail=True,
                   schedule=lambda _: .55)
        self.assertEqual(baseline,actual)
        self.assertAlmostEqual(sum(s['upward_Ns'] for s in actual['stages']),actual['upward_Ns'])
        self.assertEqual(sum(s['active'] for s in actual['stages']),actual['active_steps'])


if __name__ == '__main__':
    unittest.main()
