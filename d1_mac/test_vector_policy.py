"""Closed-loop command tracking, scale isolation and interactive transitions."""
import json
import math
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np

from .drive_server import Session,validate
from .vector_policy import FILE,read,VectorPolicy
from .vector_audit import run


class VectorTests(unittest.TestCase):
    def test_geometry_and_command_bounds(self):
        p=dict(session='0123456789abcdef',course='flat',speed=2.2,vy=.2,yaw_rate=.4)
        validate(p)
        for bad in (dict(course='stairs_80'),dict(speed=5.01),dict(vy=.26),
                    dict(vy=True),dict(yaw_rate=-.71),dict(yaw_rate=math.nan)):
            with self.assertRaises(ValueError):
                validate(p|bad)
        s=Session('flat')
        s.command(p,0.)
        self.assertEqual(s.target,.8)
        self.assertEqual(s.p.scale[3],34)
        self.assertEqual(Session('flat',legacy=True).p.scale[3],20)
        self.assertEqual(Session('stairs_80').p.scale[3],20)

    def test_weight_shape_and_heading_wrap(self):
        with TemporaryDirectory() as root:
            p=Path(root)/'bad.json'
            data=json.loads(FILE.read_text())
            del data['parameters']['yaw_drive']
            p.write_text(json.dumps(data))
            with self.assertRaises(ValueError):
                read(p)
        a=VectorPolicy()
        a.step(.6,.18,.1,0.,0.,math.pi-.002,0.)
        _,steer,_=a.step(.6,.18,.1,0.,0.,-math.pi+.002,.1)
        self.assertLess(abs(steer),1.)

    def test_sideways_and_diagonal(self):
        for sign in (1,-1):
            for vx in (0.,.6):
                m=run(('test',0,[(vx,.18*sign,0.,150)]))
                self.assertTrue(m['stopped'])
                self.assertAlmostEqual(m['y_m']*sign,.54,delta=.05)
                self.assertLess(m['yaw_error_deg'],1.)
                self.assertLess(m['error_x_m'],.065 if vx else .005)
            turn=run(('turn',0,[(.6,.18*sign,.45*sign,95)]))
            self.assertTrue(turn['stopped'])
            self.assertLess(turn['yaw_error_deg'],5.)
            self.assertLess(turn['error_xy_m'],.14)

    def test_sprint_and_braking(self):
        r=run(('straight',0,[(2.2,0.,0.,250)]))
        self.assertTrue(r['stopped'])
        self.assertAlmostEqual(r['cruise_mps'],2.2,delta=.06)
        self.assertLess(r['max_tilt_deg'],4.)
        self.assertTrue(.9<r['brake_m']<1.5)

    def test_resume_straight_map_and_stale_stop(self):
        s=Session('flat')
        s.command(dict(vy=.18,speed=.6),0.)
        for i in range(74):
            s.step(.1)
            if i<18:
                json.dumps(s.snapshot(),allow_nan=False)
        self.assertTrue(s.vector_mode)
        self.assertTrue(any(x is not None for x in s.snapshot()['grid']))
        s.command(dict(speed=.6),.2)
        for _ in range(65):
            s.step(.3)
        self.assertFalse(s.vector_mode)
        self.assertGreater(s.p.d.qpos[0],1.25)
        s.command(dict(vy=-.18,yaw_rate=.45),.4)
        for _ in range(25):
            s.step(.5)
        s.command(dict(paused=True),.6)
        q=s.p.d.qpos.copy()
        s.step(.7)
        np.testing.assert_array_equal(q,s.p.d.qpos)
        s.command(dict(vy=-.18,yaw_rate=.45),1.)
        for _ in range(100):
            s.step(2.)
        self.assertFalse(s.actor.active)
        self.assertEqual(s.request,(0.,0.,0.))
        self.assertLess(np.linalg.norm(s.p.d.qvel[:2]),.05)
