"""Sense boundary, kinematics and actual option dispatch tests."""
import unittest
from unittest.mock import patch
from types import SimpleNamespace
import numpy as np
from .drive_server import Session
from .jump_control import Crossing
from .sense_bus import features
from .sense_estimator import predict
from .sense_fk import Kinematics
from .sense_policy import LocalPolicy,option


class TestSense(unittest.TestCase):
    def test_bus_has_no_world_or_solver_inputs(self):
        s=Session('stairs_80',stair_policy='sense')
        p=s.p
        bus=s.sensors.bus
        x=bus.read(p)
        self.assertEqual(features(x).shape,(75,))
        d=p.d
        # An independent sensor-only stand-in has no model, contacts,
        # world position, free linear velocity or terrain coefficients.
        packet=SimpleNamespace(qpos=np.r_[np.full(7,np.nan),x.angle],
                               qvel=np.r_[np.full(3,np.nan),x.imu[3:6],x.rate],
                               xmat=np.array([d.xmat[p.b]]),actuator_force=d.actuator_force.copy(),
                               sensordata=x.imu[:3])
        alt=bus.read(SimpleNamespace(d=packet,b=0))
        np.testing.assert_array_equal(features(x),features(alt))
        self.assertEqual(predict(x),predict(alt))
        self.assertEqual(len(predict(x)),4)

    def test_nominal_kinematics(self):
        s=Session('quad_52101',stair_policy='sense',support=True,use_range=True)
        fk=Kinematics()
        for t in range(130):
            s.command(dict(speed=.59),.02*t)
            s.step(.02*t)
            p=s.p
            hubs,v,_=fk.measure(s.sensors.bus.read(p),p.d.xquat[p.b])
            expected=p.d.geom_xpos[p.w,2]-p.d.xpos[p.b,2]+.3593
            np.testing.assert_allclose(hubs,expected,rtol=0.,atol=1e-9)
            np.testing.assert_allclose(v,p.axle_v,rtol=0.,atol=1e-9)

    def test_contact_truth_forbidden(self):
        with patch('d1_mac.traction_policy.observe',side_effect=AssertionError('Load leak')):
            for name in ('stairs_80','quad_52101','slalom'):
                s=Session(name,stair_policy='sense',support=True,use_range=True)
                s.snapshot()
                for i in range(180):
                    s.command(dict(speed=.57),.02*i)
                    s.step(.02*i)
                self.assertEqual(sum(s.sense.counts.values()),180)
                self.assertGreater(sum(s.snapshot()['senseLoads']),0.)

    def test_gate(self):
        for t in (False,True):
            for b in (False,True):
                for r in (False,True):
                    expected='avoid' if b or r else 'stairs' if t else 'roll'
                    self.assertEqual(option(None,.4,t,b,r),expected)
        c=Crossing()
        c.ticks=21
        c.phase='scan'
        policy=LocalPolicy()
        policy.loads=[100.]*4
        for h,w,clear,expected in ((.015,.04,True,'roll'),(.05,.04,True,'step'),
                                   (.11,.04,True,'jump'),(.11,.3,True,'detour'),
                                   (.11,.04,False,'detour')):
            c.view=dict(height=h,depth=w,width=1.54,distance=2.35,clipped=False,
                        landing='clear' if clear else 'blocked')
            # An erroneous upstream jump label cannot force the motor program.
            self.assertEqual(policy.command(c,'jump',.8,0.,0.,.57,[0.,0.]),expected)
        c.view['landing']='clear'
        policy.loads=[0.]*4
        self.assertEqual(policy.command(c,'jump',.8,0.,0.,.57,[0.,0.]),'detour')

    def test_inertial_station(self):
        c=Crossing()
        c.odom=np.array([1.2,.0])
        self.assertEqual(c._odometry(None),(1.2,1.))

    def test_speed_only(self):
        s=Session('nav_hub',challenge='leap',stair_policy='sense')
        for i in range(350):
            s.command(dict(speed=.41 if i<21 else .8),.02*i)
            s.step(.02*i)
            if s.terminal or s.p.d.qpos[0]>4.8:
                break
        self.assertIsNone(s.terminal)
        self.assertEqual(s.crossing.phase,'done')
        self.assertEqual(s.crossing.skill,'jump')
        self.assertGreater(s.sense.counts['jump'],0)
        self.assertGreater(s.p.d.qpos[0],4.8)
        self.assertLess(np.linalg.norm(s.sensors.travel-s.p.d.qpos[:2]),.01)


if __name__=='__main__':
    unittest.main()
