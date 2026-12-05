"""AME-2 observation, symmetry, native deployment and PPO regressions."""
from pathlib import Path
import os
from types import SimpleNamespace

import mujoco as mj
import numpy as np
import torch
from tensordict import TensorDict

from d1_gpu_lab.assets import HARD_VOID_FLOOR_M, _cpu_ground, cpu_depth_rays, initial_qpos, make_model, model_ids
from d1_gpu_lab.contract import DEFAULT_Q, JOINT_NAMES, DeployIO, critic_width, inverse_rotate, servo_torque
from d1_gpu_lab.env import D1Env, EnvCfg
from d1_gpu_lab.export_onnx import export
from d1_gpu_lab.map_geometry import MAP_SHAPE, RAY_MAX
from d1_gpu_lab.native_io import NativeDeployIO, NativeElevationMap, native_torque
from d1_gpu_lab.perception_map import LocalElevationMap
from d1_gpu_lab.policy_io import (AME2_FORMAT, actor_groups, actor_options, deployment_schema, digest,
                                 materialize_actor_options, write_checkpoint)
from d1_gpu_lab.symmetry import mirror_actor, mirror_batch, mirror_joints, mirror_map
from d1_gpu_lab.train import apply_std_floor, build_ppo
from test_contract import SensorFixture


def mirrored_joints(values):
    return mirror_joints(torch.from_numpy(values)).numpy()


def test_mirrors_are_involutions_and_critic_is_never_augmented():
    generator = torch.Generator().manual_seed(42)
    for width in (627, 635):
        vector = torch.randn(4, width, generator=generator)
        assert torch.equal(mirror_actor(mirror_actor(vector)), vector)
    grid = torch.randn(4, *MAP_SHAPE, generator=generator)
    action = torch.randn(4, 16, generator=generator)
    assert torch.equal(mirror_map(mirror_map(grid)), grid)
    assert torch.equal(mirror_joints(mirror_joints(action)), action)
    obs = TensorDict(dict(actor=vector, actor_map=grid, critic=torch.full((4, 751), 9.)), batch_size=[4])
    augmented, commands = mirror_batch(None, obs, action)
    assert set(augmented.keys()) == {"actor", "actor_map"}
    assert obs["critic"].shape == (4, 751)
    torch.testing.assert_close(augmented["actor_map"][4:], grid.flip(-1))
    torch.testing.assert_close(commands[4:], mirror_joints(action))


def test_native_dynamics_mirror_all_joint_axes_and_deployment_signs():
    model = make_model("flat")
    base = model_ids(model).base_body
    indices = [model.joint(name).id for name in JOINT_NAMES]
    left, right = mj.MjData(model), mj.MjData(model)
    left.qpos[:] = initial_qpos(model)
    mj.mj_forward(model, left)
    axial = np.array([-1., 1., -1.])
    polar = np.array([1., -1., 1.])
    axes = left.xaxis[indices]
    dots = np.sum(axes * axial * axes[np.arange(16) ^ 4], axis=-1)
    np.testing.assert_array_equal(np.sign(dots), np.tile([-1., 1., 1., 1.], 4))
    assert np.abs(dots).min() > .999999

    rng = np.random.default_rng(42)
    left.qpos[:3] = [.37, .13, .72]
    mj.mju_euler2Quat(left.qpos[3:7], np.array([.031, -.048, .19]), "xyz")
    left.qpos[7:] += rng.uniform(-.12, .12, size=16)
    left.qvel[:] = rng.uniform(-.5, .5, size=22)
    right.qpos[:3] = polar*left.qpos[:3]
    right.qpos[3:7] = np.r_[left.qpos[3], axial*left.qpos[4:7]]
    right.qpos[7:] = mirrored_joints(left.qpos[7:])
    right.qvel[:] = np.r_[polar*left.qvel[:3], axial*left.qvel[3:6], mirrored_joints(left.qvel[6:])]
    action = rng.uniform(-.85, .85, size=16)
    for data, u in ((left, action), (right, mirrored_joints(action))):
        mj.mj_forward(model, data)
        data.ctrl[:] = native_torque(u, data.qpos[7:], data.qvel[6:])
    np.testing.assert_allclose(right.ctrl, mirrored_joints(left.ctrl), atol=1e-12, rtol=0.)
    for data in (left, right):
        mj.mj_step(model, data)
        mj.mj_kinematics(model, data)
    # The vendor quaternions and inertias are rounded independently on each side.
    np.testing.assert_allclose(right.qpos[:3], polar*left.qpos[:3], atol=2e-6, rtol=0.)
    np.testing.assert_allclose(right.qpos[7:], mirrored_joints(left.qpos[7:]), atol=2e-5, rtol=0.)
    np.testing.assert_allclose(right.qvel[6:], mirrored_joints(left.qvel[6:]), atol=3e-3, rtol=0.)
    np.testing.assert_array_equal(np.sign(right.qvel[3:6]), np.sign(axial*left.qvel[3:6]))
    np.testing.assert_allclose(-right.xmat[base, 6:], -polar*left.xmat[base, 6:], atol=2e-6, rtol=0.)

    rays_a, rays_b = (cpu_depth_rays(model, data).reshape(6, 11) for data in (left, right))
    np.testing.assert_allclose(rays_b, rays_a[:, ::-1], atol=5e-5, rtol=0.)
    grids = []
    for data, packet in ((left, rays_a), (right, rays_b)):
        terrain_map = LocalElevationMap(1, dtype=torch.float64)
        gyro = torch.from_numpy(data.qvel[None, 3:6].copy())
        gravity = torch.from_numpy(-data.xmat[None, base, 6:])
        stopped = torch.zeros(1, 4, dtype=torch.float64)
        terrain_map.update(stopped, gyro, gravity, torch.from_numpy(packet.reshape(1, 66)))
        terrain_map.update(stopped, torch.zeros_like(gyro), gravity)
        grids.append(terrain_map.update(stopped, torch.zeros_like(gyro), gravity))
    assert grids[0][:, 2].any()
    torch.testing.assert_close(grids[1], mirror_map(grids[0]), atol=1e-4, rtol=0.)
    cmd = (.5, .1, -.3)
    v1 = NativeDeployIO().observe(left.qvel[3:6], -left.xmat[base, 6:], cmd, left.qpos[7:], left.qvel[6:])
    v2 = NativeDeployIO().observe(right.qvel[3:6], -right.xmat[base, 6:], (.5, -.1, .3), right.qpos[7:], right.qvel[6:])
    np.testing.assert_allclose(v2, mirror_actor(torch.from_numpy(v1)).numpy(), atol=1.5e-4, rtol=0.)


class DepthFixture(SensorFixture):
    def __init__(self, n):
        super().__init__(n)
        self.fan = torch.full((n, 66), .55)
        self.scans = 0

    def depth_rays(self):
        self.scans += 1
        return self.fan


def test_ame2_groups_share_hard_critic_and_do_not_read_privileged_state():
    args = dict(num_envs=2, device="cpu", terrain="hard_course", domain_randomization=False, sensor_degradation=False)
    normal = D1Env(EnvCfg(**args, perception="ame2_map"), physics=DepthFixture(2))
    perturbed = D1Env(EnvCfg(**args, perception="ame2_map"), physics=DepthFixture(2))
    blind = D1Env(EnvCfg(**args, perception="blind"), physics=DepthFixture(2))
    u = torch.zeros(2, 16)
    perturbed.physics.qvel[:, :3] = .12  # World velocity, invisible to the encoder.
    perturbed.physics.ground[:] = .04
    perturbed.physics.terrain_grid[:] = .11
    perturbed.physics.clearance[:] = .06
    perturbed.physics.wheel_contact[:] = False
    perturbed.friction[:] = .7
    perturbed.mass_factor[:] = 1.1
    for _ in range(7):
        obs, *_ = normal.step(u)
        other, *_ = perturbed.step(u)
        original, *_ = blind.step(u)
        assert obs["actor"].shape == (2, 627) and obs["actor_map"].shape == (2, 3, 15, 7)
        assert obs["critic"].shape == (2, critic_width(hard_course=True)) == (2, 751)
        torch.testing.assert_close(obs["actor"], other["actor"], rtol=0., atol=0.)
        torch.testing.assert_close(obs["actor_map"], other["actor_map"], rtol=0., atol=0.)
        torch.testing.assert_close(obs["critic"], original["critic"], rtol=0., atol=0.)
        assert not torch.equal(obs["critic"], other["critic"])
    assert normal.physics.scans == 2 and blind.physics.scans == 0
    assert obs["actor_map"][1, 2].any()
    untouched = obs["actor_map"][1].clone()
    updated = normal.reset(torch.tensor([0]))["actor_map"]
    assert not updated[0, 2].any() and (updated[0, 1] == 1.).all()
    torch.testing.assert_close(updated[1], untouched, rtol=0., atol=0.)


def test_wheel_overhang_uses_finite_critic_void_clearance():
    import warp as wp

    from d1_gpu_lab.physics import GPUPhysics

    model = make_model("hard_course")
    data = mj.MjData(model)
    # At legal lateral position, FR extends beyond the finite road start.
    data.qpos[:] = [-3.59, 0., .57, 0., 0., 0., 1., -.565467, .314936, -1.452624, -.605474,
                    -.626070, .100726, -1.589157, .384473, -.651226, 1.013161, -1.047622,
                    -.464799, -.494391, 1.305121, -1.047626, .054518]
    mj.mj_forward(model, data)
    ids = list(model_ids(model).wheel_geoms)
    centres = np.asarray(data.geom_xpos[ids], dtype=np.float32)
    matrices = np.asarray(data.geom_xmat[ids].reshape(4, 3, 3), dtype=np.float32)
    ground = _cpu_ground(model, data, centres[:, :2], allow_misses=True)
    assert np.isnan(ground).tolist() == [False, True, False, False]
    stub = GPUPhysics.__new__(GPUPhysics)
    stub._hard_course = True
    stub._kinematics_current = True
    stub._wx = torch.arange(4)
    stub._ground = lambda _xy: torch.from_numpy(ground[None].astype(np.float32))
    stub.data = SimpleNamespace(geom_xpos=wp.array(centres[None], dtype=wp.vec3, device="cpu"),
                                geom_xmat=wp.array(matrices[None], dtype=wp.mat33, device="cpu"))
    clearance = stub.wheel_clearance()
    assert bool(clearance.isfinite().all())
    stub._hard_course = False
    legacy = stub.wheel_clearance()
    torch.testing.assert_close(clearance[0, [0, 2, 3]], legacy[0, [0, 2, 3]], atol=0., rtol=0.)
    assert torch.isnan(legacy[0, 1])
    assert clearance[0, 1] > -HARD_VOID_FLOOR_M


def test_hard_course_footprint_uses_finite_void_elevation():
    physics = SensorFixture(2)
    cfg = EnvCfg(num_envs=2, device="cpu", terrain="hard_course", domain_randomization=False)
    env = D1Env(cfg, physics=physics)
    physics.terrain_grid[0, 4, 3] = torch.nan

    state = env._training_state()
    torch.testing.assert_close(state.edge_relax, torch.tensor([1., 0.]))
    assert torch.isfinite(state.ground).all()
    obs, reward, _, extras = env.step(torch.zeros(2, 16))
    assert torch.isfinite(obs["critic"]).all() and torch.isfinite(reward).all()
    assert extras["nonfinite_resets"] == 0


def test_cpu_map_and_observation_match_the_torch_contract():
    numpy_map, torch_map = NativeElevationMap(), LocalElevationMap(1)
    numpy_io, torch_io = NativeDeployIO(), DeployIO(1, "cpu")
    rng = np.random.default_rng(43)
    for tick in range(25):
        velocity = np.asarray([11., 12., 12., 15.], dtype=np.float32)
        gyro = np.array([.02, -.03, .18], dtype=np.float32)
        angle = .04 + .02*np.sin(tick*.2)
        quat = torch.tensor([[np.cos(angle/2), np.sin(angle/2), 0., 0.]], dtype=torch.float32)
        gravity = inverse_rotate(quat, torch.tensor([0., 0., -1.]))[0].numpy()
        packet = None
        if tick % 5 == 0:
            packet = rng.uniform(.37, 1.20, size=66).astype(np.float32)
            packet[::7] = RAY_MAX
        torch_args = [torch.from_numpy(v[None]) for v in (velocity, gyro, gravity)]
        expected = torch_map.update(*torch_args, None if packet is None else torch.from_numpy(packet[None]))
        computed = numpy_map.update(velocity, gyro, gravity, packet)
        np.testing.assert_allclose(computed, expected[0].numpy(), rtol=0., atol=5e-6)
        cmd = np.array([1.5, 0., -.4], np.float32)
        q = np.asarray(DEFAULT_Q, np.float32) + rng.normal(0., .04, 16).astype(np.float32)
        dq = rng.normal(0., 2., 16).astype(np.float32)
        n = numpy_io.observe(gyro, gravity, cmd, q, dq, computed)
        t = torch_io.observe(torch_args[1], quat, torch.from_numpy(cmd[None]), torch.from_numpy(q[None]),
                             torch.from_numpy(dq[None]), torch.from_numpy(numpy_io.last_clipped[None]))
        np.testing.assert_allclose(n[:, :627], t.numpy(), rtol=0., atol=1e-7)
        u = rng.uniform(-1.2, 1.2, 16).astype(np.float32)
        delayed = numpy_io.issue(u)
        power = servo_torque(torch.tensor(delayed, dtype=torch.float64), torch.tensor(q, dtype=torch.float64),
                             torch.tensor(dq, dtype=torch.float64))
        np.testing.assert_allclose(native_torque(delayed, q, dq), power.numpy(), rtol=0., atol=1e-9)


def test_exploration_floor_lasts_through_iteration_1000_and_then_releases():
    from rsl_rl.modules import GaussianDistribution

    for kind in ("log", "scalar"):
        dist = GaussianDistribution(16, init_std=.10, std_type=kind)
        actor = SimpleNamespace(distribution=dist)
        apply_std_floor(actor, 1000)
        dist.update(torch.zeros(1, 16))
        torch.testing.assert_close(dist.std, torch.full((1, 16), .20))
        with torch.no_grad():
            if kind == "log":
                dist.log_std_param.fill_(-3.)
            else:
                dist.std_param.fill_(.1)
        apply_std_floor(actor, 1001)
        dist.update(torch.zeros(1, 16))
        assert (dist.std < .20).all()


def test_cnn_onnx_uses_one_fp32_input_and_matches_native_ort(tmp_path):
    from rsl_rl.models import CNNModel

    mode = "ame2_map"
    obs = TensorDict(dict(actor=torch.zeros(1, 627), actor_map=torch.zeros(1, *MAP_SHAPE)), batch_size=[1])
    options = actor_options(mode)
    actor = CNNModel(obs, {"actor": actor_groups(mode)}, "actor", 16, **materialize_actor_options(options))
    convs = [m for m in actor.cnns.modules() if isinstance(m, torch.nn.Conv2d)]
    assert [(m.in_channels, m.out_channels, m.stride, m.padding) for m in convs] == [
        (3, 16, (1, 1), (1, 1)), (16, 32, (2, 2), (1, 1)), (32, 32, (2, 2), (1, 1))]
    assert actor.obs_normalization is False
    assert build_ppo(mode, hard_course=True)["critic"]["obs_normalization"] is True
    assert build_ppo(mode, hard_course=True)["algorithm"]["symmetry_cfg"] == build_ppo(
        "blind", hard_course=True)["algorithm"]["symmetry_cfg"]
    checkpoint = tmp_path/"checkpoint.pt"
    write_checkpoint(checkpoint, {"actor_state_dict": actor.state_dict(), "infos": {
        "format": AME2_FORMAT, "enable_perception": False, "perception": mode, "actor_width": 942,
        "actor_options": options, "contract_sha256": digest(deployment_schema(mode))}})
    sdk = os.environ.get("D1_ORT_CPP_SDK")
    receipt = export(checkpoint, tmp_path/"actor.onnx", Path(sdk) if sdk else None)
    assert receipt["input_width"] == 942 and receipt["graph_inputs"] == ["actor_obs"]
    assert receipt["samples"] == 64 and receipt["max_abs_error"] < 1e-5
    if sdk:
        assert receipt["cpp_ort"]["sdk_version"] == "1.10.0"
        assert receipt["cpp_ort"]["max_abs_error"] < 1e-5
