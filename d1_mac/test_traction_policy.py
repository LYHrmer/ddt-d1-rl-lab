"""Check the only contact observation path, spatial delay and reset semantics."""
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np

from .drive_server import Session,world_for
from .traction_policy import Traction,observe,save,load,INIT,HIGH
from .quad_policy import DX,WHEEL
from .traction_audit import Slip


class TractionTests(unittest.TestCase):
    def test_limits_and_serialization(self):
        with TemporaryDirectory() as root:
            p=Path(root)/'policy.json'
            save(p,INIT)
            np.testing.assert_array_equal(load(p),INIT)
            for bad in (INIT[:-1],HIGH+1,np.full_like(INIT,np.nan)):
                with self.assertRaises(ValueError):
                    save(p,bad)
            p.write_text(p.read_text().replace('traction-v1','other'))
            load.cache_clear()
            with self.assertRaises(ValueError):
                load(p)

    def contact(self,force=180.,feedback=True):
        actor=Traction(INIT,feedback=feedback)
        actor.map.z[0][round(WHEEL[0]/DX)]=.01
        actor.force=[force,100.,90.,80.]
        actor.hubs=[.04,0.,0.,0.]
        actor.sense()
        return actor

    def test_delayed_same_side_innovation_and_actuation(self):
        a=self.contact()
        self.assertTrue(a.memory[0])
        self.assertFalse(a.memory[1])
        a.surface(1,0,WHEEL[2],.16)
        self.assertEqual(a.correction,[0.,0.])
        def command(actor):
            actor.map.travel=WHEEL[0]-WHEEL[2]
            actor.force=[0.]*4
            return actor.step(None,np.eye(3),np.zeros(3),0.,.6,np.zeros(6),np.zeros(2))[0]
        blind=self.contact(feedback=False)
        difference=command(a)-command(blind)
        self.assertLess(difference[2,2],0.)
        np.testing.assert_array_equal(difference[[0,1,3]],0.)
        self.assertGreater(a.correction[0],0.)
        self.assertLessEqual(a.correction[0],.016)
        self.assertEqual(a.correction[1],0.)
        self.assertEqual(blind.correction,[0.,0.])

    def test_reject_unloaded_stale_and_no_reference(self):
        self.assertFalse(any(self.contact(20.).memory))
        a=self.contact()
        a.map.age=16
        a.step(None,np.eye(3),np.zeros(3),0.,.6,np.zeros(6),np.zeros(2))
        self.assertFalse(any(a.memory))
        a.map.z[0][round(WHEEL[0]/DX)]=.01
        a.map.age=0
        a.force=[100.,0.,0.,0.]
        a.sense()
        self.assertFalse(any(a.memory))
        a.force=[100.]*4
        a.hubs=[.01,0.,0.,0.]
        a.sense()
        self.assertEqual(max(a.memory[0].values()),0.)

    def test_layout_sensor_and_reset(self):
        s=Session('quad_44112')
        self.assertIs(s.world,world_for('quad_cross',44112))
        self.assertEqual(s.goal,20.6)
        forces,hubs=observe(s.p)
        self.assertEqual(len(hubs),4)
        self.assertTrue(min(forces)>20.)
        g=Slip()
        g.sample(s.p)
        self.assertGreater(g.impulse,0.)
        self.assertLess(g.energy/g.impulse,1e-4)
        s.quad.memory[0][2]=.007
        s.command(dict(speed=0.),0.)
        s.step(0.)
        self.assertFalse(any(s.quad.memory))
        self.assertEqual(s.quad.correction,[0.,0.])
        self.assertFalse(Session('quad_cross',traction=False).traction)
        self.assertFalse(Session('flat').traction)
