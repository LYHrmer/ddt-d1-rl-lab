"""Regression checks for learned power tables and a real loaded approach."""
import json
import unittest

import numpy as np

from .drive_server import Session, DT
from .jump_motor import jump_action, knee_load, motor_weights, power_weights
from .p0_meter import apply_domain
from .power_train import DISTRIBUTION, OUT, decode


class PowerJumpTests(unittest.TestCase):
    def test_export(self):
        for name in ('motor.json','loaded.json'):
            w = json.loads((OUT/name).read_text())
            self.assertEqual(decode(np.array([w['parameters'][k] for k in DISTRIBUTION])),w)

    def test_encoder_and_order(self):
        q = np.zeros(23)
        for angle,expected in ((-1.51,0.),(-1.5405,.5),(-1.55,1.)):
            q[9::4] = angle
            self.assertAlmostEqual(knee_load(q),expected)
        w = power_weights()
        for frame in range(50):
            for mix in (0.,.25,1.):
                wheel,legs = jump_action(frame,w,mix)
                values = [wheel]+[v for leg in legs for v in leg[1:]]
                target = (1-mix)*np.asarray(w['frames'][frame])+mix*np.asarray(w['loaded'][frame])
                np.testing.assert_allclose(values,target,atol=1e-12)
                self.assertTrue(all(leg[0]==0. for leg in legs))
        self.assertNotEqual(jump_action(14,w)[1][0],jump_action(14,w)[1][1])
        self.assertEqual(len(motor_weights()['frames'][0]),5)

    def test_loaded_jump(self):
        s = Session('nav_hub',challenge='leap')
        apply_domain(s.p,dict(mass=1.16,inertia=1.19,damping=1.18,mu=.38))
        loads = []
        for i in range(210):
            s.command(dict(speed=.55 if i<21 else .8,skill='scan' if i<21 else 'jump'),i*DT)
            s.step(i*DT)
            if s.crossing.frame is not None:
                loads.append(s.crossing.load)
            if s.terminal or s.crossing.phase=='done':
                break
        self.assertEqual(s.crossing.phase,'done')
        self.assertIsNone(s.terminal)
        self.assertEqual(loads,[1.]*50)
        self.assertFalse(s.sensors.wheel_contact)
        self.assertGreater(s.p.d.qpos[0],2.9)
