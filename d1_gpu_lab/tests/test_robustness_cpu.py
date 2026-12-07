"""Fast checks of the native T2–T4 perturbations and their time boundaries."""

import mujoco as mj
import numpy as np

from d1_gpu_lab import native_replay
from d1_gpu_lab.assets import TerrainConfig, make_model, model_ids
from d1_gpu_lab.contract_spec import HARD_ACTION_SCALE_PER_LEG
from d1_gpu_lab.eval_hard_cpu import SCENES
from d1_gpu_lab.eval_robustness_cpu import (BEAMS, PROTOCOL, PUSH_END, PUSH_START, Condition, apply_physics, masked_beams,
                                          pulse_force, range_transform)
from d1_gpu_lab.map_geometry import DELAY_TICKS, RAY_MAX


class ZeroActor:
    def run(self, names, inputs):
        return [np.zeros((1, 16), dtype=np.float32)]


def test_mass_and_friction_modify_only_the_intended_model_values():
    model = make_model(TerrainConfig("hard_course", seed=42, course_anchor=True))
    ids = model_ids(model)
    target = np.asarray(ids.terrain_geoms + ids.wheel_geoms)
    other = np.setdiff1d(np.arange(model.ngeom), target)
    mass, inertia = model.body_mass.copy(), model.body_inertia.copy()
    friction, poses = model.geom_friction.copy(), model.geom_pos.copy()

    apply_physics(model, Condition("mass", mass_scale=.85))
    np.testing.assert_allclose(model.body_mass, mass * .85, rtol=0., atol=0.)
    np.testing.assert_allclose(model.body_inertia, inertia * .85, rtol=0., atol=0.)
    np.testing.assert_array_equal(model.geom_friction, friction)
    apply_physics(model, Condition("friction", friction=1.20))
    np.testing.assert_array_equal(model.geom_friction[target, 0], 1.20)
    np.testing.assert_array_equal(model.geom_friction[other], friction[other])
    np.testing.assert_array_equal(model.geom_friction[:, 1:], friction[:, 1:])
    np.testing.assert_array_equal(model.geom_pos, poses)


def test_pulse_boundaries_and_applied_torque_scale(monkeypatch):
    force = (0., -60., 0.)
    assert (PUSH_START, PUSH_END) == (1000, 1100)
    assert pulse_force(PUSH_START - 1, force) == pulse_force(PUSH_END, force) == (0., 0., 0.)
    assert all(pulse_force(step, force) == force for step in range(PUSH_START, PUSH_END))

    model = make_model(TerrainConfig("hard_course", seed=42, course_anchor=True))
    base = model_ids(model).base_body
    normal = np.linspace(-1., 1., 16)
    actual = []
    step = mj.mj_step

    def spy(model, data):
        actual.append((data.ctrl.copy(), data.xfrc_applied.copy()))
        step(model, data)

    monkeypatch.setattr(mj, "mj_step", spy)
    monkeypatch.setattr(native_replay, "native_torque", lambda *args, **kwargs: normal)
    native_replay.record_replay(model, ZeroActor(), HARD_ACTION_SCALE_PER_LEG, SCENES[0], 0.,
                                perceptive=False, ticks=1, torque_scale=.85,
                                force_at=lambda step: force if step < 3 else (0., 0., 0.))
    assert len(actual) == 10
    for i, (ctrl, applied) in enumerate(actual):
        np.testing.assert_array_equal(ctrl, normal * .85)
        wanted = np.zeros_like(applied)
        if i < 3:
            wanted[base, :3] = force
        np.testing.assert_array_equal(applied, wanted)


def test_nested_masks_reproducible_noise_and_original_invalid_returns():
    clean = np.full(BEAMS, 1., dtype=np.float32)
    prior = set()
    for frac, count in ((0., 0), (.25, 17), (.50, 33), (.75, 50), (1., 66)):
        mask = set(masked_beams(frac))
        assert prior <= mask and len(mask) == count
        transform = range_transform(Condition("mask", occlusion_fraction=frac), 1, 2)
        result = transform(clean) if transform else clean
        assert set(np.flatnonzero(result == RAY_MAX)) == mask
        prior = mask
    assert not (clean == RAY_MAX).any()

    clean[0] = RAY_MAX
    low = range_transform(Condition("noise", range_sigma_m=.015), 1, 2)
    high = range_transform(Condition("noise", range_sigma_m=.030), 1, 2)
    repeat = range_transform(Condition("noise", range_sigma_m=.015), 1, 2)
    for _ in range(2):
        a, b = low(clean), high(clean)
        np.testing.assert_array_equal(a, repeat(clean))
        assert a[0] == b[0] == RAY_MAX
        np.testing.assert_allclose(b[1:] - clean[1:], 2 * (a[1:] - clean[1:]), rtol=0., atol=2e-7)


def test_extra_delay_preserves_capture_clock_and_fuses_only_on_arrival(monkeypatch):
    model = make_model(TerrainConfig("hard_course", seed=42, course_anchor=True))
    scan = np.full(BEAMS, RAY_MAX, dtype=np.float32)
    scan[27] = .65
    monkeypatch.setattr(native_replay, "cpu_depth_rays", lambda *args: scan)
    for extra in (0, 2, 4):
        frames, _ = native_replay.record_replay(model, ZeroActor(), HARD_ACTION_SCALE_PER_LEG, SCENES[0], 0.,
                                                perceptive=True, ticks=8, extra_delay_ticks=extra)
        assert [i for i, frame in enumerate(frames) if frame.ranges is not None] == [0, 5]
        assert next(i for i, frame in enumerate(frames) if frame.elevation[2].any()) == DELAY_TICKS + extra
    assert sum(5 * len(scenes) * sum(map(len, groups.values())) for scenes, groups in PROTOCOL.values()) == 530
