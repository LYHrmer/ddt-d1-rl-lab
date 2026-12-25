"""Isolated two-way D435 crossings, independent of global route planning."""
import json
import math
import sys
import unittest
from unittest.mock import patch

import mujoco as mj

from . import nav_world
from .drive_server import Session
from .jump_control import Crossing
from .step_env import DT


def trial(skill, direction, azimuth, distance, speed):
    height = dict(step=.05,jump=.11,roll=.015,detour=.17)[skill]
    bar = nav_world.box('hurdle',18.3,7.8*direction,.02,.82,height)
    with patch.object(nav_world,'hub_layout',return_value=[bar]), \
            patch.object(nav_world,'hub_surfaces',return_value=[]):
        world = nav_world.course('nav_hub')
    session = Session('nav_hub',world=world)
    p = session.p
    session.rail_geom = p.m.geom('barrier_0').id
    session.rails = [(bar,session.rail_geom)]
    session.crossing = c = Crossing(global_route=True)
    q = p.d.qpos
    yaw = azimuth+(math.pi if direction<0 else 0.)
    q[:2] = [bar['x']-direction*distance,bar['y']+.078]
    q[3:7] = [math.cos(yaw/2),0.,0.,math.sin(yaw/2)]
    start = q.tolist()
    mj.mj_forward(p.m,p.d)
    for i in range(300):
        session.command(dict(speed=speed,skill='scan' if i<21 else skill),i*DT)
        session.step(i*DT)
        if c.phase in ('done','aborted') or session.terminal:
            break
    return dict(bar=bar,skill=skill,start=start,direction=direction,speed=speed,
                status=session.terminal or c.phase,trigger=c.takeoff,view=c.view,
                over=direction*(q[0]-bar['x']))


def trials():
    for skill in ('roll','step','jump','detour'):
        for direction in (-1,1):
            for params in ((0.,2.5,.5),(.0059,2.59,.32),(-.0059,2.41,.8)):
                yield trial(skill,direction,*params)


class GlobalCrossingTest(unittest.TestCase):
    def test_offset_corridors(self):
        for row in trials():
            with self.subTest(skill=row['skill'],direction=row['direction'],speed=row['speed']):
                self.assertEqual(row['status'],'done')
                self.assertAlmostEqual(row['view']['width'],1.64,delta=.006)
                self.assertEqual(row['view']['height'],row['bar']['hz']*2)
                self.assertEqual(row['trigger'] is not None,row['skill']=='jump')
                if row['skill']=='detour':
                    self.assertLess(row['over'],-2.)
                else:
                    self.assertGreater(row['over'],.6)

    def test_rearm_and_veto(self):
        p = Session('nav_hub').p
        c = Crossing(global_route=True)

        def drive(skill,command=(.5,0.,0.)):
            p.tick += 1
            return c.update(p,skill,*command,1.28,p.d.xmat[p.b].reshape(3,3))

        def place(x,y,sign):
            p.d.qpos[:2] = x,y
            p.d.qpos[3:7] = [1.,0.,0.,0.] if sign>0 else [0.,0.,0.,1.]
            mj.mj_forward(p.m,p.d)

        cruise = (.6,.05,-.25)
        self.assertEqual(drive(None,cruise),cruise)
        self.assertEqual(c.phase,'')
        rail = dict(distance=2.5,depth=.04,width=1.64,height=.11,landing='clear')
        with patch('d1_mac.jump_control.jump_vision',return_value=rail) as camera:
            place(30.,8.,1)
            for _ in range(21):
                drive('scan')
            drive('detour')
            self.assertEqual(c.phase,'done')
            self.assertEqual(drive(None,cruise),cruise)
            for i in range(2):
                # A different corridor with reversed heading, then a second
                # attempt after a veto. Neither can reuse prior confirmation.
                place(13.,-8.,-1)
                for _ in range(21):
                    drive('scan')
                drive('jump')
                self.assertEqual(c.phase,'runup')
                self.assertAlmostEqual(c.dx,2.5)
                place(11.54,-8.,-1)
                camera.return_value = dict(rail,distance=1.04,landing='blocked' if i else 'clear')
                drive('jump')
                if not i:
                    self.assertTrue(c.confirmed)
                    drive(None)
                self.assertEqual(c.phase,'aborted')
                self.assertIsNone(c.takeoff)
                camera.return_value = rail
                self.assertEqual(drive('jump'),(0.,0.,0.))
                if i:
                    self.assertEqual(drive('scan'),(0.,0.,0.))
                    self.assertEqual(c.phase,'aborted')
                self.assertEqual(drive(None,cruise),cruise)


if __name__=='__main__':
    if '--report' in sys.argv:
        print(json.dumps(list(trials()),allow_nan=False))
    else:
        unittest.main()
