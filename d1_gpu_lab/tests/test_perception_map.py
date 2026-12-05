import inspect
import math
import subprocess
import sys

import mujoco as mj
import numpy as np
import pytest
import torch

from d1_gpu_lab.assets import (HARD_EDGE, HARD_GAP_WIDTH, HARD_LANES, HARD_START_RANGE, LANE_SPACING,
                               TerrainConfig, cpu_critic_elevation, cpu_depth_rays, cpu_wheel_clearance,
                               initial_qpos, make_model, model_ids)
from d1_gpu_lab.perception_map import (DELAY_TICKS, DEPTH_DIRECTIONS, DEPTH_ORIGIN, NOMINAL_HEIGHT,
                                       RAY_MAX, VAR_MAX, VAR_MEAS, VAR_MIN, LocalElevationMap)


CENTRE_STEEP_RAY = 60


def scan(height, count=1):
    ranges = torch.full((count, 66), RAY_MAX)
    dz = DEPTH_DIRECTIONS[CENTRE_STEEP_RAY][2]
    ranges[:, CENTRE_STEEP_RAY] = (height-NOMINAL_HEIGHT-DEPTH_ORIGIN[2])/dz
    return ranges


def sensors(count=1, distance=0.):
    # One erroneous wheel on each side of the two agreeing readings.
    w = distance/(.087*.02)
    wheels = torch.tensor([[w-100., w, w, w+100.]]).repeat(count, 1)
    gyro = torch.zeros(count, 3)
    gravity = torch.tensor([[0., 0., -1.]]).repeat(count, 1)
    return wheels, gyro, gravity


def deliver(mapping, height):
    mapping.update(*sensors(mapping.num_envs), scan(height, mapping.num_envs))
    for _ in range(DELAY_TICKS):
        mapping.update(*sensors(mapping.num_envs))


def test_onboard_only_signature_and_packet_delay():
    assert tuple(inspect.signature(LocalElevationMap.update).parameters) == (
        "self", "wheel_dq", "gyro_body", "gravity_body", "ranges")
    mapping = LocalElevationMap(1)
    assert mapping.sample_due.item()
    feature = mapping.update(*sensors(), scan(.11))
    assert feature.shape == (1, 3, 15, 7)
    assert not mapping.update(*sensors())[:, 2].any()
    assert mapping.update(*sensors())[0, 2, 9, 3] == 1.
    assert not mapping.sample_due.item()
    for _ in range(2):
        mapping.update(*sensors())
    assert mapping.sample_due.item()


def test_reset_clears_only_selected_map_and_pending_packet():
    mapping = LocalElevationMap(2)
    deliver(mapping, .11)
    for _ in range(2):
        mapping.update(*sensors(2))
    mapping.update(*sensors(2), scan(0., 2))
    mapping.reset(torch.tensor([0]))
    output = mapping.tensor()
    assert not output[0, 0].any() and not output[0, 2].any()
    assert (output[0, 1] == 1.).all()
    assert (mapping.variance[0] == VAR_MAX).all()
    assert not mapping._pending[0].any()
    assert mapping.sample_due.tolist() == [True, False]
    for _ in range(2):
        mapping.update(*sensors(2))
    assert not mapping.observed[0].any()
    assert mapping.observed[1, 9, 3]
    assert mapping.height[1, 9, 3] == pytest.approx(0., abs=1e-6)


def test_encoder_translation_compensates_both_delay_intervals():
    mapping = LocalElevationMap(1)
    mapping.update(*sensors(), scan(.11))
    mapping.update(*sensors(distance=.05))
    mapping.update(*sensors(distance=.05))
    assert mapping.observed[0].nonzero().tolist() == [[8, 3]]  # x = +0.40 m
    mapping.update(*sensors(distance=.10))
    assert mapping.observed[0].nonzero().tolist() == [[7, 3]]  # x = +0.30 m
    assert mapping.height[0, 7, 3] == pytest.approx(.11, abs=1e-6)


def test_imu_turn_and_capture_roll_are_used_before_delivery():
    mapping = LocalElevationMap(1)
    w, omega, _ = sensors()
    roll = .2
    gravity = torch.tensor([[0., -math.sin(roll), -math.cos(roll)]])
    ranges = scan(.11)
    mapping.update(w, omega, gravity, ranges)
    yaw = math.atan2(.2, .5)
    yaw_gyro = -gravity * (yaw/2/.02)
    mapping.update(w, yaw_gyro, gravity)
    mapping.update(w, yaw_gyro, gravity)
    point = np.asarray(DEPTH_ORIGIN) + ranges[0, CENTRE_STEEP_RAY].item()*np.asarray(DEPTH_DIRECTIONS[CENTRE_STEEP_RAY])
    xyz = np.array([point[0], -math.sin(roll)*point[2], math.cos(roll)*point[2]])
    x, y = math.cos(yaw)*xyz[0]+math.sin(yaw)*xyz[1], -math.sin(yaw)*xyz[0]+math.cos(yaw)*xyz[1]
    cell = (0, round((x+.4)/.1), round((y+.3)/.1))
    assert mapping.observed[cell]
    assert mapping.height[cell] == pytest.approx(xyz[2]+NOMINAL_HEIGHT, abs=1e-6)


def test_front_step_stays_in_rear_blind_region_and_uncertainty_grows():
    mapping = LocalElevationMap(1)
    mapping.update(*sensors(), scan(.11))
    for _ in range(20):
        mapping.update(*sensors(distance=.04))
    rear = (0, 1, 3)  # x = -0.30 m
    assert mapping.observed[rear]
    assert mapping.height[rear] == pytest.approx(.11, abs=2e-6)
    assert (mapping.tensor()[0, :, -1, 3] == torch.tensor([0., 1., 0.])).all()
    previous = mapping.variance[rear].item()
    for _ in range(8):
        mapping.update(*sensors())
        assert VAR_MEAS < previous < mapping.variance[rear].item() <= VAR_MAX
        previous = mapping.variance[rear].item()


def test_three_sigma_replaces_but_small_residual_fuses_with_variance_floor():
    mapping = LocalElevationMap(1)
    deliver(mapping, 0.)
    for _ in range(2):
        mapping.update(*sensors())
    deliver(mapping, .11)
    cell = (0, 9, 3)
    assert mapping.height[cell] == pytest.approx(.11, abs=1e-6)
    assert mapping.variance[cell] == pytest.approx(VAR_MEAS, abs=1e-8)
    for _ in range(2):
        mapping.update(*sensors())
    deliver(mapping, .10)
    assert .10 < mapping.height[cell] < .11
    assert VAR_MIN <= mapping.variance[cell] < VAR_MEAS


def test_sensor_degradation_is_seeded_and_never_revives_a_missing_scan():
    n = 8
    clear = LocalElevationMap(n)
    noisy = LocalElevationMap(n, sensor_degradation=True, seed=43)
    repeat = LocalElevationMap(n, sensor_degradation=True, seed=43)
    data = torch.full((n, 66), .55)
    data[0] = RAY_MAX
    for mapping in (clear, noisy, repeat):
        mapping.update(*sensors(n), data)
        for _ in range(DELAY_TICKS):
            features = mapping.update(*sensors(n))
        assert not features[0, 2].any()
        assert torch.isfinite(features).all()
    torch.testing.assert_close(noisy.tensor(), repeat.tensor(), rtol=0., atol=0.)
    assert not torch.equal(clear.tensor()[1:], noisy.tensor()[1:])


def test_hard_terrain_wide_boxes_gap_and_safe_start_range():
    model = make_model("hard_course")
    ids = model_ids(model)
    anchored = make_model(TerrainConfig("hard_course", course_anchor=True))
    assert anchored.nmocap == 1 and len(model_ids(anchored).terrain_geoms) == len(ids.terrain_geoms)
    assert np.all(model.geom_type[list(ids.terrain_geoms)] == mj.mjtGeom.mjGEOM_BOX)
    np.testing.assert_array_equal(model.geom_size[list(ids.terrain_geoms), 1], 1.65)
    assert all(model.geom(i).name.startswith(("platform_", "ramp_", "ripple_")) for i in ids.terrain_geoms)
    data = mj.MjData(model)
    for lane in range(11):
        for x in HARD_START_RANGE:
            data.qpos[:] = initial_qpos(model, lane, x_start=x)
            mj.mj_forward(model, data)
            assert data.qpos[0] == x
            assert cpu_wheel_clearance(model, data).min() == pytest.approx(.002, abs=1e-9)
    group = np.array([1, 0, 0, 0, 0, 0], np.uint8)
    hit = np.zeros(1, np.int32)
    hard_profiles = {
        3: ((2.45, 0.), (2.55, .08)),
        4: ((2.45, .08), (2.55, 0.)),
        6: ((2.45, 0.), (2.55, .11)),
        7: ((2.45, 0.), (2.75, .08), (3.10, .16)),
        8: ((HARD_EDGE-.04, 0.), (HARD_EDGE+HARD_GAP_WIDTH/2, -.30), (HARD_EDGE+HARD_GAP_WIDTH+.04, 0.)),
        9: ((2.45, 0.), (2.55, .14)),
        10: ((2.45, 0.), (2.75, .10), (3.25, .20), (3.75, .30)),
    }
    lanes = {lane for level in HARD_LANES for lane in level}
    assert lanes == set(range(11)) and len(hard_profiles) == 7 and hard_profiles.keys() <= lanes
    for lane, probes in hard_profiles.items():
        for x, z in probes:
            found = mj.mj_ray(model, data, np.array([x, lane*LANE_SPACING, 2.]),
                              np.array([0., 0., -1.]), group, True, -1, hit)
            assert 2.-found == pytest.approx(z, abs=1e-8)
    data.qpos[:] = initial_qpos(model, 6, x_start=1.85)
    mj.mj_forward(model, data)
    depth = cpu_depth_rays(model, data)
    truth = cpu_critic_elevation(model, data)
    assert depth.shape == (66,) and (depth < RAY_MAX).any()
    assert truth.shape == (15, 7) and np.ptp(truth) == pytest.approx(.11, abs=1e-8)
    # An articulated front leg then masks the low forward rays. The exception
    # for the box containing the origin must not suppress this self-occlusion.
    data.qpos[7:10] = [-.779, -.215, -.948]
    mj.mj_forward(model, data)
    occluded = cpu_depth_rays(model, data)
    assert (depth[55:61] < RAY_MAX).all() and (occluded[55:61] == RAY_MAX).all()


def test_broken_progress_pipe_still_writes_checkpoint_and_exits_cleanly(tmp_path):
    program = """
import sys
import torch
from pathlib import Path
from d1_gpu_lab.train import print_progress, write_checkpoint
sys.stdin.readline()
enabled = print_progress('PPO progress')
assert not enabled
assert not print_progress('next iteration', enabled)
write_checkpoint(Path(sys.argv[1]), {'iter': 5, 'actor': torch.ones(1)})
"""
    checkpoint = tmp_path/"checkpoint.pt"
    with subprocess.Popen([sys.executable, "-B", "-c", program, str(checkpoint)],
                          stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE) as child:
        child.stdout.close()
        child.stdin.write(b"go\n")
        child.stdin.close()
        assert child.wait(timeout=20) == 0, child.stderr.read().decode()
    assert torch.load(checkpoint, weights_only=True)["iter"] == 5
