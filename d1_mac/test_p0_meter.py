"""Regression tests for offline pack telemetry and isolated MuJoCo episode domains."""
from types import SimpleNamespace
import unittest

import numpy as np

from .drive_server import DT as CONTROL_DT, Session
from .energy_meter import DT
from .p0_meter import LiveMeter, P0Meter, apply_domain, motor_parameters


def session():
    return Session('nav_hub', challenge='linkHub')


def synthetic(motors):
    # Retain the actual gear and joint layout for the legacy EnergyMeter checks.
    robot = session().p
    robot.d = SimpleNamespace(qfrc_actuator=np.zeros(22), actuator_velocity=np.zeros(16), ncon=0)
    return robot, P0Meter(robot, {'motors': motors})


class TestP0Meter(unittest.TestCase):
    def test_shared_model_isolation(self):
        a, b = session(), session()
        p = a.p
        original = p.m
        self.assertIs(original, b.p.m)
        qpos, qvel, time = p.d.qpos.copy(), p.d.qvel.copy(), p.d.time
        masses = original.body_mass.copy()
        inertia = original.body_inertia.copy()
        friction = original.geom_friction.copy()
        damping = original.dof_damping.copy()
        apply_domain(p, dict(mass=1.05, inertia=.97, damping=.84, mu=.7))
        self.assertIsNot(original, p.m)
        np.testing.assert_array_equal(b.p.m.body_mass, masses)
        np.testing.assert_array_equal(b.p.m.body_inertia, inertia)
        np.testing.assert_array_equal(b.p.m.geom_friction, friction)
        np.testing.assert_array_equal(b.p.m.dof_damping, damping)
        np.testing.assert_array_equal(p.d.qpos, qpos)
        np.testing.assert_array_equal(p.d.qvel, qvel)
        self.assertEqual(time, p.d.time)
        armature = original.dof_armature[0]
        self.assertAlmostEqual(p.m.dof_M0[0], (original.dof_M0[0]-armature)*1.05+armature)
        robot = original.body_rootid == p.b
        np.testing.assert_allclose(p.m.body_inertia[robot], inertia[robot]*.97)
        np.testing.assert_allclose(p.m.dof_damping[:6], damping[:6])
        np.testing.assert_allclose(p.m.dof_damping[6:22], damping[6:22]*.84)
        self.assertGreater(p.d.ncon, 0)
        for c in p.d.contact:
            np.testing.assert_allclose(c.friction[:2], [.7, .7])
        apply_domain(b.p, {})
        self.assertIs(b.p.m, original)

    def test_turning_and_multi_profile_streaming(self):
        s = session()
        domain = dict(mass=1.05, damping=.95, mu=.7, motors=[{}, dict(kt=.9), {}, dict(batteryR=0)])
        apply_domain(s.p, domain)
        meter = s.sensors.energy = P0Meter(s.p, domain)
        self.assertTrue(all(x == 0. for x in meter.snapshot().values()))
        for i in range(50):
            s.command(dict(speed=.7, yaw_rate=.4), s.p.tick*CONTROL_DT)
            s.step(s.p.tick*CONTROL_DT)
            if i%3 == 1:
                stats = s.snapshot()['energy']
                self.assertEqual(stats, meter.snapshot())
        live, low_kt, batch, ideal = meter.evaluate()
        self.assertEqual(meter.evaluate()[0], live)
        for name in live:
            self.assertAlmostEqual(live[name], batch[name], places=8)
        self.assertGreater(low_kt['batteryJ'], live['batteryJ'])
        self.assertEqual(ideal['batteryJ'], ideal['busJ'])
        self.assertGreater(live['batteryJ'], live['busJ'])
        self.assertGreater(live['peakW'], live['peak100W'])
        stats = meter.snapshot()
        self.assertAlmostEqual(stats['electricJ'], live['busJ'])
        self.assertAlmostEqual(stats['nominalPeakW'], live['busPeakW'])
        self.assertAlmostEqual(stats['elapsedS'], 50*CONTROL_DT)
        self.assertGreater(stats['slipM'], 0.)
        self.assertAlmostEqual(stats['positiveJ'], s.sensors.work_j)

    def test_steady_losses_and_regeneration(self):
        # First two wheels exert +10 and -10 W with the same load and speed.
        p, meter = synthetic([dict(wheelKt=.5, wheelResistance=.75, legIdle=.5, regen=.5),
                              dict(regen=1., resistance=0., speed=0., idle=0.)])
        p.d.qfrc_actuator[[9, 13]] = 2.
        p.d.actuator_velocity[[3, 7]] = [5., -5.]
        meter.record(p)
        m, no_loss = meter.evaluate()
        wheel_loss = .25*.75/.5**2*2**2 + .004*5**2 + .2
        expected_bus = 10.+wheel_loss + .5*(-10.+wheel_loss) + 2*.2 + 12*.12*.5
        self.assertAlmostEqual(m['busJ'], expected_bus*DT)
        # Independent check of the terminal I-V equation via I = Pcell/Voc.
        current = m['batteryJ']/DT/48.
        self.assertAlmostEqual(expected_bus, current*(48.-.04*current))
        self.assertAlmostEqual(no_loss['batteryJ'], 0.)
        p.d.qfrc_actuator[9] = 0.
        meter.record(p)
        charging = meter.evaluate()[1]
        self.assertLess(charging['batteryJ'], 0.)
        self.assertGreater(charging['batteryJ'], charging['busJ'])

    def test_window_crosses_packet_and_buffer_boundaries(self):
        p, meter = synthetic([dict(resistance=0., speed=0., idle=0., batteryR=0.)])
        # Deliberately trigger buffer growth without simulating an entire long mission.
        meter._samples = np.empty((9,2,16))
        power = np.r_[np.zeros(31), np.ones(30)*50, np.zeros(47), 85.]
        p.d.qfrc_actuator[9] = 1.
        for i, value in enumerate(power):
            p.d.actuator_velocity[3] = value
            meter.record(p)
            if i%13 == 0:
                meter.snapshot()
        self.assertAlmostEqual(meter.snapshot()['peak100W'], 30.)
        self.assertAlmostEqual(meter.snapshot()['peakW'], 85.)
        self.assertAlmostEqual(meter.snapshot()['batteryJ'], power.sum()*DT)

    def test_live_matches_nominal_after_multiple_buffer_flushes(self):
        p, reference = synthetic([{}])
        live = LiveMeter(p)
        fixed = live._pending
        self.assertEqual(live.snapshot(), reference.snapshot())
        rng = np.random.default_rng(83)
        for i in range(2401):
            p.d.qfrc_actuator[6:22] = rng.normal(0., 9., 16)
            p.d.actuator_velocity[:] = rng.normal(0., 5., 16)
            live.record(p)
            reference.record(p)
            if i in (0, 49, 177, 195, 600, 2111, 2400):
                a, b = live.snapshot(), reference.snapshot()
                self.assertEqual(a.keys(), b.keys())
                self.assertEqual(a, live.snapshot())
                self.assertIs(live._pending, fixed)
                self.assertEqual(len(live._tail), 49)
                for key in a:
                    self.assertAlmostEqual(a[key], b[key], places=8, msg=key)

    def test_overload_is_visible(self):
        p, meter = synthetic([dict(batteryR=1., soc=.5, resistance=0., speed=0., idle=0.)])
        p.d.qfrc_actuator[9] = 10.
        p.d.actuator_velocity[3] = 100.
        meter.record(p)
        stats = meter.snapshot()
        self.assertAlmostEqual(stats['overloadJ'], (1000.-48.**2/4.)*DT)
        self.assertAlmostEqual(stats['peakW'], 1000.+24.**2)

    def test_invalid_settings(self):
        for profile in (dict(soc=-1.), dict(kt=0.), dict(legKt=np.nan), dict(wheelIdle=-1.),
                        dict(regen=1.01), dict(batteryR=-1.), dict(wheelKT=.9)):
            with self.assertRaises(ValueError):
                motor_parameters(profile)
        p = session().p
        for options in (dict(mass=0.), dict(inertia=-1.), dict(damping=-.1), dict(mu=np.inf)):
            with self.assertRaises(ValueError):
                apply_domain(p, options)


if __name__ == '__main__':
    unittest.main()
