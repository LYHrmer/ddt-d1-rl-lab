"""CPU regressions for D1 onboard sensor encoding and training-only observation channels."""
import importlib.util
from pathlib import Path
import unittest

import mujoco as mj
import numpy as np
import torch

from d1_gpu_lab.assets import (HARD_EDGE, WHEEL_RADIUS, cpu_critic_elevation, cpu_ground_samples,
                               initial_qpos, make_model, model_ids)
from d1_gpu_lab.contract import (ACTION_SCALE, DEFAULT_Q, JOINT_NAMES, KD, KP, POLICY_DT, SCHEMA, TORQUE_LIMIT,
                                 WHEEL_INDICES, ActionFIFO, DeployIO, actor_width, build_frame, critic_width, range_features,
                                 servo_torque)
from d1_gpu_lab.env import D1Env, EnvCfg
from d1_gpu_lab.env.curriculum import Course
from d1_gpu_lab.env.rewards import edge_relaxation, reward_terms, terminated


def frozen_interface():
    path = Path(__file__).resolve().parents[2] / "training/d1_rl/interface.py"
    spec = importlib.util.spec_from_file_location("frozen_d1_interface", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class SensorFixture:
    """Physics-free test double with independently perturbable ground truth and hardware readings."""

    def __init__(self, n):
        self.qpos = torch.zeros(n, 23)
        self.qvel = torch.zeros(n, 22)
        self.ctrl = torch.zeros(n, 16)
        self.wheel_contact = torch.ones(n, 4, dtype=torch.bool)
        self.nonwheel = torch.zeros(n, dtype=torch.bool)
        self.clearance = torch.zeros(n, 4)
        self.ground = torch.zeros(n, 4)
        self.wheel_z = torch.full((n, 4), WHEEL_RADIUS)
        self.terrain_grid = torch.zeros(n, 15, 7)
        self.packet = torch.full((n, 4), .6)
        self.applied = torch.zeros(n, 16)
        self.external_force = torch.zeros(n, 3)
        self.parameter_updates = []
        self.last_lanes = torch.zeros(n, dtype=torch.long)

    def reset(self, ids, lanes=None):
        self.qpos[ids] = 0.
        self.qpos[ids, 2], self.qpos[ids, 3] = .454374, 1.
        self.qpos[ids, 7:] = torch.tensor(DEFAULT_Q)
        self.qvel[ids] = 0.
        self.ctrl[ids] = 0.
        self.nonwheel[ids] = False
        self.wheel_z[ids] = WHEEL_RADIUS
        self.external_force[ids] = 0.
        if lanes is not None:
            self.last_lanes[ids] = lanes

    def advance(self, applied, kp_scale, kd_scale):
        self.applied.copy_(applied)
        self.ctrl.copy_(servo_torque(applied, self.qpos[:, 7:], self.qvel[:, 6:], kp_scale, kd_scale))

    def contacts(self):
        return self.wheel_contact, self.nonwheel, torch.zeros(len(self.qpos))

    def wheel_clearance(self):
        return self.clearance

    def rays(self):
        return self.packet

    def ground_samples(self):
        return self.ground

    def wheel_center_heights(self):
        return self.wheel_z

    def critic_elevation(self):
        return self.terrain_grid

    def randomize(self, ids, friction, mass_scale, com_offset):
        self.parameter_updates.append((ids.clone(), friction.clone(), mass_scale.clone(), com_offset.clone()))

    def push(self, ids, forces_xyz):
        self.external_force[ids] = forces_xyz


class D1ContractTests(unittest.TestCase):
    def test_frozen_order_scales_and_high_speed_command(self):
        legacy = frozen_interface()
        self.assertEqual(JOINT_NAMES, legacy.JOINT_NAMES)
        for value, expected in ((WHEEL_INDICES, legacy.WHEEL_INDICES), (DEFAULT_Q, legacy.DEFAULT_Q), (KP, legacy.KP),
                                (KD, legacy.KD), (TORQUE_LIMIT, legacy.TORQUE_LIMIT)):
            np.testing.assert_array_equal(value, expected)
        self.assertEqual(tuple(np.array(ACTION_SCALE)[list(WHEEL_INDICES)]), (20.,)*4)
        np.testing.assert_array_equal(np.array(ACTION_SCALE)[legacy.LEG_INDICES], legacy.ACTION_SCALE[legacy.LEG_INDICES])
        rng = np.random.default_rng(42)
        sensors = [rng.normal(size=s) for s in (3, 4, 3, 16, 16, 16, 3)]
        sensors[2] = np.array([.45, -.3, .7])
        frame, filtered = build_frame(*[torch.tensor(v)[None] for v in sensors])
        old, prior = legacy.build_observation(*sensors)
        np.testing.assert_allclose(frame[0].numpy(), old, rtol=0, atol=1e-6)
        np.testing.assert_allclose(filtered[0].numpy(), prior, rtol=0, atol=1e-12)
        sensors[2] = np.array([1.5, -.72, 1.9])
        frame, _ = build_frame(*[torch.tensor(v)[None] for v in sensors])
        torch.testing.assert_close(frame[0, 6:9], torch.tensor([3., -1., .375]))
        self.assertTrue((frame[0, 9:25][list(WHEEL_INDICES)] == 0.).all())

    def test_actuator_sign_limits_and_all_delays(self):
        ids = torch.arange(3)
        fifo = ActionFIFO(3, "cpu")
        fifo.reset(ids, torch.tensor([0, 1, 2]))
        with self.assertRaises((AssertionError, RuntimeError)):
            fifo.reset(ids, torch.tensor([0, 1, 3]))
        a = torch.full((3, 16), 7.)
        b = torch.full_like(a, -.5)
        c = torch.full_like(a, .25)
        self.assertEqual(fifo.push(a)[:, 0].tolist(), [1., 0., 0.])
        self.assertEqual(fifo.push(b)[:, 0].tolist(), [-.5, 1., 0.])
        self.assertEqual(fifo.push(c)[:, 0].tolist(), [.25, -.5, 1.])
        fifo.reset(torch.tensor([2]))
        self.assertEqual(fifo.push(c)[:, 0].tolist(), [.25, .25, 0.])
        torch.testing.assert_close(fifo.last_clipped, c)
        q = torch.tensor(DEFAULT_Q).repeat(3,1)
        dq = torch.zeros_like(q)
        tau = servo_torque(torch.ones_like(dq), q, dq)
        torch.testing.assert_close(tau, torch.tensor([15., 15., 15., 10.]*4).expand_as(tau))
        rng = np.random.default_rng(112)
        act = rng.uniform(-1., 1., 16)
        q0, dq0 = rng.normal(size=16), rng.normal(size=16)*35
        expected = frozen_interface().action_to_torque(act, q0, dq0, np.asarray(ACTION_SCALE))[0]
        actual = servo_torque(*[torch.tensor(v)[None] for v in (act, q0, dq0)])
        np.testing.assert_allclose(actual[0].numpy(), expected, atol=1e-10, rtol=0)

    def test_delayed_ranges_and_missing_packets(self):
        io = DeployIO(1, "cpu", enable_perception=True, perception_delay=2)
        ray = torch.tensor([[.20, 1.5, float("nan"), .8]])
        height, valid = range_features(ray)
        self.assertEqual(valid.tolist(), [[True, False, False, True]])
        self.assertTrue(torch.isfinite(height).all())
        self.assertEqual(height[0, 1:3].tolist(), [0., 0.])
        signal = [torch.zeros(1,3), torch.tensor([[1.,0.,0.,0.]]), torch.zeros(1,3),
                  torch.tensor(DEFAULT_Q)[None], torch.zeros(1,16), torch.zeros(1,16)]
        row = io.observe(*signal, height, valid)
        self.assertTrue((row[:, 627:] == 0.).all())
        self.assertTrue((row[:, 57:627].view(10,57) == row[:, :57]).all())
        row = io.observe(*signal, height+1, valid)
        self.assertTrue((row[:, 627:] == 0.).all())
        row = io.observe(*signal, height+2, valid)
        torch.testing.assert_close(row[:, 627:631], height)
        torch.testing.assert_close(row[:, 631:635], valid.float())
        io.reset(torch.tensor([0]))
        self.assertTrue((io.observe(*signal, height, valid)[:, 627:] == 0.).all())

    def test_injected_privileged_state_is_absent_from_actor(self):
        for perception in (False, True):
            cfg = EnvCfg(num_envs=3, device="cpu", domain_randomization=False, enable_perception=perception)
            sims = [SensorFixture(3), SensorFixture(3)]
            envs = [D1Env(cfg, physics=sim) for sim in sims]
            sim = sims[1]
            sim.qpos[:, :3] += torch.tensor([.4,.3,.01])
            sim.qvel[:, :3] = torch.tensor([.6,.2,.4])
            sim.ground += .015
            sim.clearance += .02
            sim.wheel_contact[:, 1] = False
            envs[1].friction += .1
            envs[1].com_offset += .01
            envs[1].mass_factor *= 1.12
            envs[1].kp_factor += .013
            envs[1].kd_factor -= .012
            envs[1].fifo.latency[:] = 2
            # Zero action keeps the measured onboard state identical through either actuation latency.
            for _ in range(3):
                obs0, reward0, _, _ = envs[0].step(torch.zeros(3,16))
                obs1, reward1, _, _ = envs[1].step(torch.zeros(3,16))
                self.assertEqual(obs0["actor"].shape, (3, actor_width(perception)))
                self.assertEqual(obs1["critic"].shape, (3, critic_width(perception)))
                torch.testing.assert_close(obs0["actor"], obs1["actor"], atol=0, rtol=0)
                self.assertFalse(torch.equal(obs0["critic"], obs1["critic"]))
                self.assertFalse(torch.equal(reward0, reward1))
            torch.testing.assert_close(obs1["critic"][:, :actor_width(perception)], obs1["actor"])
        self.assertEqual(critic_width(True)-actor_width(True), SCHEMA["critic_suffix_relative_to_actor_end"][-1]["slice"][1])

    def test_one_privileged_channel_at_a_time(self):
        fields = (
            ("velocity", lambda env: env.physics.qvel[:, :3].fill_(.1)),
            ("contacts", lambda env: env.physics.wheel_contact.zero_()),
            ("gap", lambda env: env.physics.clearance.add_(.02)),
            ("terrain", lambda env: env.physics.ground.add_(.03)),
            ("friction", lambda env: env.friction.mul_(1.11)),
            ("mass", lambda env: env.mass_factor.mul_(.9)),
            ("com", lambda env: env.com_offset.add_(.006)),
            ("stiffness", lambda env: env.kp_factor.mul_(.91)),
            ("damping", lambda env: env.kd_factor.mul_(1.04)),
            ("actuation_delay", lambda env: env.fifo.latency.zero_()),
        )
        for perceptive in (False, True):
            cfg = EnvCfg(num_envs=1, device="cpu", domain_randomization=False, enable_perception=perceptive)
            base = D1Env(cfg, physics=SensorFixture(1))
            baseline = [base.step(torch.zeros(1,16))[0] for _ in range(3)]
            for name, perturb in fields:
                with self.subTest(perception=perceptive, field=name):
                    trial = D1Env(cfg, physics=SensorFixture(1))
                    perturb(trial)
                    for original in baseline:
                        obs, *_ = trial.step(torch.zeros(1,16))
                        self.assertTrue(torch.equal(obs["actor"], original["actor"]))
                        self.assertFalse(torch.equal(obs["critic"], original["critic"]))

    def test_reset_isolation_timeout_and_individual_reward_terms(self):
        cfg = EnvCfg(num_envs=5, device="cpu", max_episode_length=7, enable_perception=True)
        env = D1Env(cfg, physics=SensorFixture(5))
        _ = env.step(torch.ones(5,16))
        before = env.get_observations().clone()
        history, ages = env.io.history.clone(), env.episode_length_buf.clone()
        others = torch.tensor([0,2,3,4])
        env.reset(torch.tensor([1]))
        torch.testing.assert_close(env.get_observations()["actor"][others], before["actor"][others])
        torch.testing.assert_close(env.get_observations()["critic"][others], before["critic"][others])
        torch.testing.assert_close(env.io.history[others], history[others])
        torch.testing.assert_close(env.episode_length_buf[others], ages[others])
        self.assertEqual(env.fifo.last_clipped[1].abs().sum(), 0.)
        torch.testing.assert_close(env.fifo.last_clipped[0], torch.ones(16))
        env.physics.nonwheel[3] = True
        env.episode_length_buf[3:5] = 6
        obs, reward, done, extras = env.step(torch.zeros(5,16))
        self.assertEqual(done.tolist(), [False,False,False,True,True])
        self.assertEqual(extras["time_outs"].tolist(), [False,False,False,False,True])
        self.assertEqual(len(extras["reward_terms"]), 14)
        torch.testing.assert_close(torch.stack(list(extras["reward_terms"].values())).sum(0), reward)
        self.assertTrue(torch.isfinite(obs["actor"]).all() and torch.isfinite(obs["critic"]).all())
        self.assertTrue(all(torch.isfinite(v).all() for v in extras["reward_terms"].values()))
        self.assertLess(extras["reward_terms"]["nonwheel_contact"][3].item(), 0.)
        self.assertEqual(extras["reward_terms"]["failure_termination"].tolist(), [0., 0., 0., -2., 0.])
        _, _, _, next_extras = env.step(torch.zeros(5,16))
        self.assertFalse(next_extras["reward_terms"]["failure_termination"].any())
        self.assertGreaterEqual(len(env.physics.parameter_updates), 2)

    def test_exact_zero_duration_transitions_and_independent_sampling(self):
        c = Course(EnvCfg(num_envs=16, device="cpu"))
        c.reset(c.ids)
        ages = [torch.full_like(c.ids, k) for k in range(c.settings.cycle_ticks+1)]
        commands = torch.stack([c.command(age) for age in ages])
        slots = torch.stack([c.segment(age) for age in ages])
        parked = (commands == 0.).all(dim=-1)
        self.assertTrue((parked[:-1].sum(dim=0) == 90).all())
        self.assertTrue((parked == (slots == 5)).all())
        self.assertTrue(((slots[:-1] != slots[1:]).sum(dim=0) == 6).all())
        self.assertTrue(((~parked[:-1] & parked[1:]).sum(dim=0) == 1).all())
        step = torch.zeros_like(c.ids)
        original = c.command(step)
        c.reset(c.ids[:1])
        torch.testing.assert_close(c.command(step)[1:], original[1:])

    def test_parking_terms_use_speed_wheels_and_yaw_only_at_zero_command(self):
        cfg = EnvCfg(num_envs=2, device="cpu", enable_perception=False, domain_randomization=False)
        env = D1Env(cfg, physics=SensorFixture(2))
        env.physics.qvel[:, :2] = torch.tensor([-.10, .20])
        env.physics.qvel[:, 5] = .5
        env.physics.qvel[:, 6:] = 5.  # Only the four wheel velocities belong in their parking term.
        env.physics.qvel[:, 9::4] = torch.tensor([2., -2., 0., 0.])
        command = torch.tensor([[0., 0., 0.], [0., 0., 1.]])
        self.assertEqual(cfg.rewards.parking_wheel_vel, -.08)
        expected = {"parking_speed": .05, "parking_stillness": .5*(np.exp(-.05/.0025)+np.exp(-.25/.0025)),
                    "parking_wheel_vel": 2., "parking_yaw": .25}
        for location in ([0., 0.], [3., .25]):
            env.physics.qpos[:, :2] = torch.tensor(location)
            env.command[:] = command
            _, _, _, extras = env.step(torch.zeros(2,16))
            terms = extras["reward_terms"]
            self.assertNotIn("parking_displacement", terms)
            for key, value in expected.items():
                torch.testing.assert_close(terms[key], torch.tensor([value*getattr(cfg.rewards, key)*POLICY_DT, 0.],
                                                                   dtype=terms[key].dtype))

    def test_parking_stillness_strengthens_low_speed_gradient(self):
        cfg = EnvCfg().rewards
        self.assertEqual(cfg.parking_stillness, 1.5)
        speed = torch.tensor([0., .03, .05, .08, .10, .08], dtype=torch.float64, requires_grad=True)
        zeros = torch.zeros_like(speed)
        velocity = torch.stack((zeros, speed, zeros), dim=-1)
        command = torch.zeros_like(velocity)
        command[-1, 2] = 1e-4
        gravity = torch.zeros_like(velocity)
        gravity[:, 2] = -1.
        q = speed.new_tensor(DEFAULT_Q).repeat(speed.numel(), 1)
        zero_q = torch.zeros_like(q)
        excluded = torch.zeros_like(speed, dtype=torch.bool)
        terms = reward_terms(cfg, command, velocity, torch.zeros_like(velocity),
                             torch.full_like(speed, cfg.nominal_base_height_m), gravity, q, zero_q,
                             zero_q, zero_q, zero_q, excluded, excluded)
        stillness = terms["parking_stillness"]
        linear_kernel = torch.exp(-speed[:-1].square()/.0025)
        weight = .5*cfg.parking_stillness*POLICY_DT
        torch.testing.assert_close(stillness[:-1], weight*(linear_kernel+1.))
        self.assertEqual(stillness[-1].item(), 0.)
        gradient, = torch.autograd.grad(stillness.sum(), speed, retain_graph=True)
        quadratic, = torch.autograd.grad(terms["parking_speed"].sum(), speed)
        torch.testing.assert_close(gradient[:-1], -2.*speed[:-1]*weight*linear_kernel/.0025)
        self.assertTrue((gradient[1:-1] < quadratic[1:-1]).all())
        self.assertEqual(gradient[-1].item(), 0.)

    def test_wheel_support_height_survives_step_and_gap_discontinuities(self):
        cfg = EnvCfg(num_envs=4, device="cpu", terrain="hard_course", domain_randomization=False)
        physics = SensorFixture(4)
        env = D1Env(cfg, physics=physics)
        model = make_model("hard_course")
        data = mj.MjData(model)
        wheel_ids = list(model_ids(model).wheel_geoms)
        for row, (lane, offset) in enumerate(((9, -.002), (9, .002), (8, -.002), (8, .002))):
            pose = initial_qpos(model, lane)
            pose[0] = HARD_EDGE+offset
            pose[2] = .30 if lane == 9 else .23
            pose[9::4] = -2.5
            data.qpos[:] = pose
            mj.mj_forward(model, data)
            physics.qpos[row] = torch.as_tensor(data.qpos)
            physics.wheel_z[row] = torch.as_tensor(data.geom_xpos[wheel_ids, 2])
            physics.ground[row] = torch.as_tensor(cpu_ground_samples(model, data))
            physics.terrain_grid[row] = torch.as_tensor(cpu_critic_elevation(model, data))

        centre_ground = physics.terrain_grid[:, 4, 3]
        self.assertAlmostEqual(float(centre_ground[1]-centre_ground[0]), .14, places=6)
        self.assertAlmostEqual(float(centre_ground[2]-centre_ground[3]), .30, places=6)
        old_height = physics.qpos[:, 2]-physics.ground.mean(dim=-1)
        self.assertTrue((old_height < .25).all())
        torch.testing.assert_close(physics.ground[2:], torch.zeros(2, 4))
        state = env._training_state()
        torch.testing.assert_close(state.support_height, torch.full((4,), state.support_height[0].item()))
        torch.testing.assert_close(state.edge_relax, torch.ones(4))
        self.assertTrue(((state.support_height > .18) & (state.support_height < .25)).all())
        env.command.zero_()
        _, _, done, extras = env.step(torch.zeros(4, 16))
        self.assertFalse(done.any())
        self.assertFalse(extras["reward_terms"]["failure_termination"].any())

    def test_edge_relax_smoothly_scales_height_and_keeps_contact_and_tilt_termination(self):
        n = 7
        cfg = EnvCfg().rewards
        span = torch.tensor([0., .02, .03, .04, .05, .06, .12], dtype=torch.float64, requires_grad=True)
        relax = edge_relaxation(span)
        expected = span.new_tensor([1., 1., .8671875, .575, .2828125, .15, .15])
        v, q = span.new_zeros(n, 3), span.new_tensor(DEFAULT_Q).repeat(n, 1)
        gravity = v.clone()
        gravity[:, 2] = -1.
        u = torch.zeros_like(q)
        no = torch.zeros(n, dtype=torch.bool)
        reward = reward_terms(cfg, v, v, v, span.new_full((n,), .34), gravity, q, u, u, u, u,
                              no, no, edge_relax=relax)["base_height"]
        torch.testing.assert_close(reward/reward[0], expected)
        grad, = torch.autograd.grad(relax.sum(), span)
        torch.testing.assert_close(grad[[0, 1, 5, 6]], span.new_zeros(4), rtol=0, atol=1e-12)
        h = torch.tensor([.24, .24, .18, .179, .23, .23, .25])
        gravity[4, 2] = -.5  # Tilt still terminates at the edge.
        contact = no.clone()
        contact[5] = True
        at_edge = torch.tensor([0., 1., 1., 1., 1., 1., 0.])
        self.assertEqual(terminated(cfg, h, gravity, contact, edge_relax=at_edge).tolist(),
                         [True, False, False, True, True, True, False])

    def test_continuous_penalties_cap_independently_before_policy_dt(self):
        cfg = EnvCfg().rewards
        cmd = torch.tensor([[0., 0., 0.], [1.5, 0., 0.]])
        v = torch.full((2, 3), 1e30)
        q = torch.full((2, 16), 1e30)
        h = torch.full((2,), -1e30)
        hit = torch.ones(2, dtype=torch.bool)
        terms = reward_terms(cfg, cmd, v, v, h, torch.ones_like(v), q, q, q, q, -q, hit, hit)
        names = ("parking_speed", "parking_wheel_vel", "parking_yaw", "base_height", "attitude", "leg_posture",
                 "high_speed_leg_support", "torque", "action_rate", "nonwheel_contact")
        for name in names:
            with self.subTest(name=name):
                self.assertTrue(torch.isfinite(terms[name]).all())
                self.assertTrue((terms[name] >= -POLICY_DT).all())
                torch.testing.assert_close(terms[name].min(), torch.tensor(-POLICY_DT))
        torch.testing.assert_close(terms["failure_termination"], torch.full((2,), cfg.failure_termination))

    def test_stillness_penalizes_each_motion_axis_and_yaw_uses_relative_tolerance(self):
        cfg = EnvCfg().rewards
        cmd = torch.zeros(7, 3)
        cmd[4:, 2] = torch.tensor([1e-4, 1.5, -1.5])
        velocity = torch.zeros_like(cmd)
        gyro = torch.zeros_like(cmd)
        velocity[:5, 1] = torch.tensor([0., .05, 0., .05, .05])
        gyro[:, 2] = torch.tensor([0., 0., .05, .05, .05, 1., -1.])
        gravity = torch.zeros_like(cmd)
        gravity[:, 2] = -1.
        q = torch.tensor(DEFAULT_Q).repeat(7, 1)
        u = torch.zeros_like(q)
        no = torch.zeros(7, dtype=torch.bool)
        terms = reward_terms(cfg, cmd, velocity, gyro, torch.full((7,), cfg.nominal_base_height_m), gravity,
                             q, u, u, u, u, no, no)
        motion = np.exp(-1.)
        expected = torch.tensor([1., .5*(1.+motion), .5*(1.+motion), motion, 0., 0., 0.])
        torch.testing.assert_close(terms["parking_stillness"], expected.float()*cfg.parking_stillness*POLICY_DT)
        self.assertEqual(cfg.yaw_tracking, 1.2)
        tracking = cfg.yaw_tracking*POLICY_DT*np.exp(-.25/(.25*(1.+.25*1.5)))
        torch.testing.assert_close(terms["yaw_tracking"][-2:], torch.full((2,), tracking))

    def test_leg_posture_and_high_speed_support(self):
        cfg = EnvCfg(num_envs=7, device="cpu", domain_randomization=False)
        env = D1Env(cfg, physics=SensorFixture(7))
        q = env.physics.qpos
        q[0, 7] += .2       # Hip abduction.
        q[1, 8] += .2       # Thigh.
        q[2, 9] += .2       # Knee extension.
        q[3, 9] -= .2       # Knee flexion.
        q[4, 2] -= .05      # Lower body.
        q[5, 2] += .05      # Raised body.
        q[6, 10] += 7.      # Wheel angle.
        env.command[:] = torch.tensor([1.5, 0., 0.])
        _, _, _, extras = env.step(torch.zeros(7,16))
        posture, support = (extras["reward_terms"][key] for key in ("leg_posture", "high_speed_leg_support"))
        torch.testing.assert_close(posture[0], 3.*posture[1])
        torch.testing.assert_close(posture[1], posture[2])
        torch.testing.assert_close(posture[2], posture[3])
        torch.testing.assert_close(posture[4:], torch.zeros(3))
        self.assertLess(support[2].item(), 0.)
        torch.testing.assert_close(support[2], support[3])
        self.assertLess(support[4].item(), 0.)
        torch.testing.assert_close(support[5:], torch.zeros(2))


if __name__ == "__main__":
    unittest.main()
