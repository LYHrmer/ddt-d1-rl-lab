"""Regressions for the PPO rollout gate, command curriculum and ready receipt."""

from contextlib import nullcontext
from copy import deepcopy
import json
from types import SimpleNamespace

import pytest
import torch

from d1_gpu_lab import qualification
from d1_gpu_lab.contract_spec import HARD_ACTION_SCALE_PER_LEG
from d1_gpu_lab.env import EnvCfg
from d1_gpu_lab.env.curriculum import Course, sample
from d1_gpu_lab.map_geometry import MAP_SHAPE
from d1_gpu_lab.policy_io import (FORMAT, SCHEMA, actor_options, checkpoint_actor, digest, materialize_actor_options,
                                 write_checkpoint)
from d1_gpu_lab.train import apply_std_floor, build_ppo, configure, initialize_policy, record_physics


def physics_snapshot(*, wheel=0., nonwheel=0., overflow=False, nonfinite=False):
    return SimpleNamespace(diagnostics=lambda: {
        "min_contact_dist_m": min(wheel, nonwheel),
        "min_wheel_contact_dist_m": wheel,
        "min_nonwheel_contact_dist_m": nonwheel,
        "penetration_warning_envs": int(min(wheel, nonwheel) < -.012),
        "wheel_penetration_warning_envs": int(wheel < -.012),
        "nonwheel_penetration_warning_envs": int(nonwheel < -.012),
        "nonfinite": nonfinite, "overflow": overflow, "overflow_bits": int(overflow),
        "ncon_peak": 48, "ncon_capacity": 48, "nj_peak": 160, "nj_capacity": 160,
    })


def test_fall_warns_and_next_iteration_has_own_depth(tmp_path):
    fall = record_physics(tmp_path, physics_snapshot(wheel=-.013, nonwheel=-.037), 1, 24)
    recovered = record_physics(tmp_path, physics_snapshot(wheel=-.003), 2, 24)
    assert fall["passed"] and recovered["passed"]
    assert fall["min_contact_dist_m"] == -.037 and fall["min_wheel_contact_dist_m"] == -.013
    assert fall["penetration_warning_envs"] == 1
    assert fall["wheel_penetration_warning_envs"] == fall["nonwheel_penetration_warning_envs"] == 1
    assert recovered["min_contact_dist_m"] == -.003 and recovered["penetration_warning_envs"] == 0
    assert [json.loads(line) for line in (tmp_path/"physics.jsonl").read_text().splitlines()] == [fall, recovered]
    assert not (tmp_path/"worker.json").exists()


@pytest.mark.parametrize("bad", [{"wheel": -.061}, {"overflow": True}, {"nonfinite": True}])
def test_rollout_gate_preserves_hard_physics_failures(tmp_path, bad):
    with pytest.raises(RuntimeError):
        record_physics(tmp_path, physics_snapshot(**bad), 2, 24)
    failed = json.loads((tmp_path/"worker.json").read_text())
    assert not failed["passed"] and failed["iterations"] == 1


def test_warp_rollout_depth_partitions_and_reset():
    import warp as wp
    from d1_gpu_lab.physics import GPUPhysics, _sample_contacts

    physics = GPUPhysics.__new__(GPUPhysics)
    physics._work_stream = nullcontext
    physics._stats = wp.zeros(4, dtype=int, device="cpu")
    physics._worst = wp.zeros((3, 2), dtype=float, device="cpu")
    physics._contact_corrections = None
    physics.data = SimpleNamespace(naconmax=48, njmax=160)
    flags = wp.zeros((3, 5), dtype=int, device="cpu")
    distance = wp.zeros(3, dtype=float, device="cpu")

    def sample_worlds(depths):
        # The fifth row repeats an existing non-wheel world; the last two
        # rows are a self-contact and an inactive terrain contact.
        wp.launch(_sample_contacts, dim=8, device="cpu", inputs=[
            wp.array([8], dtype=int, device="cpu"),
            wp.array([0, 0, 1, 2, 0, 2, 2, 2], dtype=int, device="cpu"),
            wp.array([(0,1), (2,0), (0,1), (0,2), (2,0), (0,1), (1,2), (0,1)], dtype=wp.vec2i, device="cpu"),
            wp.array([[0], [0], [0], [0], [0], [0], [0], [-1]], dtype=int, device="cpu"),
            wp.array(depths, dtype=float, device="cpu"),
            wp.array([-1, 0, 4], dtype=int, device="cpu"),
            flags, distance, physics._worst, physics._stats])
        return physics.diagnostics()

    first = sample_worlds([-.014, -.037, -.025, -.020, -.035, float("nan"), -.200, -.100])
    assert first["min_contact_dist_m"] == first["min_nonwheel_contact_dist_m"] == pytest.approx(-.037)
    assert first["min_wheel_contact_dist_m"] == pytest.approx(-.025)
    assert first["penetration_warning_envs"] == 3
    assert first["wheel_penetration_warning_envs"] == first["nonwheel_penetration_warning_envs"] == 2
    assert first["nonfinite"]
    physics.reset_diagnostics()
    assert flags.numpy().sum() == 5  # Resetting counters leaves contact flags intact.
    next_row = sample_worlds([-.002]*8)
    assert next_row["min_contact_dist_m"] == pytest.approx(-.002)
    assert not next_row["penetration_warning_envs"] and not next_row["nonfinite"]


def test_drive_target_mix_and_flat_start():
    course = Course(EnvCfg(num_envs=4096, device="cpu", seed=42))
    assert not course.reset(course.ids).any()
    assert course.settings.braking_ticks == 25
    draws = torch.stack([course._drive_target(counter) for counter in range(3)]).flatten(0, 1)
    assert not draws[:, 1].any()
    vx, wz = draws[:, 0] != 0., draws[:, 2] != 0.
    for actual, expected in ((vx & ~wz, .40), (vx & wz, .45), (~vx & wz, .15)):
        assert actual.float().mean().item() == pytest.approx(expected, abs=.015)
    assert (vx | wz).all()


def test_promotion_uses_forward_tracking_only():
    course = Course(EnvCfg(num_envs=3, device="cpu"))
    course.reset(course.ids)
    course.record(torch.tensor([[.5, 0., .3], [.5, 0., 0.], [0., 0., 1.]]),
                  torch.tensor([[.5, 1., 0.], [-.2, 0., 0.], [0., 0., 0.]]))
    torch.testing.assert_close(course.track_sum, torch.tensor([0., .7, 0.]))
    assert course.track_count.tolist() == [1., 1., 0.]
    course.finish(course.ids, torch.ones(3, dtype=torch.bool))
    assert course.level.tolist() == [1, 0, 0]


def test_half_of_final_drive_targets_use_fast_straight_approach():
    course = Course(EnvCfg(num_envs=4096, device="cpu", seed=42))
    course.reset(course.ids)
    course.level.copy_(course.ids % 4)
    course.phase0.zero_()
    counter = torch.full_like(course.ids, course.settings.drive_segments-1)
    draw = sample(course.ids, course.episode, course.cfg.seed, 23, 5, counter)
    fast = draw[:, 4] < .50
    assert fast.float().mean().item() == pytest.approx(.50, abs=.02)
    target = course._drive_target(counter)
    vmax = course.vmax[course.level]
    torch.testing.assert_close(target[fast, 0], ((.65+.35*draw[:, 1])*vmax)[fast])
    assert not target[fast, 1:].any()

    # Preserve both turning and reversing in the original final-slot distribution.
    normal_vx = (.25+.75*draw[:, 1])*torch.where(draw[:, 0] < .80, vmax, -course.reverse[course.level])
    normal_vx = torch.where(draw[:, 2] < .85, normal_vx, 0.)
    yaw = 2.*draw[:, 3]-1.
    turn_sign = torch.where(yaw < 0., -1., 1.)
    normal_wz = torch.where(draw[:, 2] < .40, 0., turn_sign*(.15+1.35*yaw.abs()))
    torch.testing.assert_close(target[~fast, 0], normal_vx[~fast])
    torch.testing.assert_close(target[~fast, 2], normal_wz[~fast])
    assert (target[~fast, 0] < 0.).any() and target[~fast, 2].any()
    torch.testing.assert_close(course.command(torch.full_like(course.ids, 385)), target)


def test_braking_takes_25_ticks_before_exact_zero():
    course = Course(EnvCfg(num_envs=32, device="cpu"))
    course.reset(course.ids)
    course.phase0.zero_()
    ages = torch.zeros_like(course.ids)
    full = course.command(ages+385)
    assert (full != 0.).any(dim=-1).all()
    torch.testing.assert_close(course.command(ages+395), .6*full)
    torch.testing.assert_close(course.command(ages+409), full/25.)
    assert not course.command(ages+410).any()


def test_ppo_rollout_and_network_configuration():
    cfg = build_ppo()
    assert cfg["num_steps_per_env"] == 24
    assert cfg["actor"]["hidden_dims"] == [256, 128, 64]
    assert cfg["critic"]["hidden_dims"] == [512, 256, 128]
    ppo = cfg["algorithm"]
    assert cfg["actor"]["distribution_cfg"]["init_std"] == .8
    assert ppo["num_learning_epochs"] == 5 and ppo["learning_rate"] == .0005
    assert ppo["entropy_coef"] == .0005
    assert ppo["schedule"] == "adaptive" and ppo["desired_kl"] == .015
    assert cfg["actor"]["obs_normalization"] is False
    assert cfg["critic"]["obs_normalization"] is True


@pytest.fixture
def warm_start_contract():
    return dict(perception="ame2_map", actor_width=942, critic_width=751,
                action_scale_per_leg=list(HARD_ACTION_SCALE_PER_LEG))


@pytest.mark.parametrize("std_type", ["log", "scalar"])
def test_init_from_restores_models_and_normalization_before_std_reset(tmp_path, warm_start_contract, std_type):
    from rsl_rl.algorithms import PPO
    from tensordict import TensorDict

    checkpoint = tmp_path/"checkpoint.pt"
    args = configure(["--formal", "--init-from", str(checkpoint), "--reset-std", "0.30", "--lr", "3e-4",
                      "--std-floor", "0.15", "--std-floor-iters", "400"])
    assert args.init_from == checkpoint
    obs = TensorDict(dict(actor=torch.zeros(2, 627), actor_map=torch.zeros(2, *MAP_SHAPE),
                          critic=torch.arange(2.)[:, None].expand(2, 751)), batch_size=[2])
    env = SimpleNamespace(num_envs=2, num_actions=16)

    def make_ppo(rate):
        cfg = build_ppo("ame2_map", hard_course=True)
        cfg["actor"]["distribution_cfg"]["std_type"] = std_type
        cfg["actor"] = materialize_actor_options(cfg["actor"])
        cfg["algorithm"]["learning_rate"] = rate
        return PPO.construct_algorithm(obs, env, cfg, "cpu")

    source = make_ppo(.0005)
    source.critic.update_normalization(obs)
    state = source.save()
    assert state["critic_state_dict"]["obs_normalizer.count"].item() == 2
    write_checkpoint(checkpoint, {**state, "iter": 2000, "infos": warm_start_contract})

    target = make_ppo(args.lr)
    initialize_policy(target, warm_start_contract, init_from=args.init_from, init_from_sha256=digest(checkpoint),
                      reset_std=args.reset_std)
    for key, value in target.actor.state_dict().items():
        if not key.startswith("distribution."):
            torch.testing.assert_close(value, state["actor_state_dict"][key], rtol=0., atol=0.)
    torch.testing.assert_close(target.critic.state_dict(), state["critic_state_dict"], rtol=0., atol=0.)
    assert target.learning_rate == target.optimizer.param_groups[0]["lr"] == .0003
    dist = target.actor.distribution
    dist.update(torch.zeros(2, 16))
    torch.testing.assert_close(dist.std, torch.full((2, 16), .30))
    initialize_policy(target, warm_start_contract, reset_std=.10)
    apply_std_floor(target.actor, 400, std=args.std_floor, through_iteration=args.std_floor_iters)
    dist.update(torch.zeros(2, 16))
    torch.testing.assert_close(dist.std, torch.full((2, 16), .15))
    initialize_policy(target, warm_start_contract, reset_std=.10)
    apply_std_floor(target.actor, 401, std=args.std_floor, through_iteration=args.std_floor_iters)
    dist.update(torch.zeros(2, 16))
    torch.testing.assert_close(dist.std, torch.full((2, 16), .10))


@pytest.mark.parametrize("field, value", [("perception", "blind"), ("actor_width", 627), ("critic_width", 650),
                                          ("action_scale_per_leg", [.25, .25, .25, 20.])])
def test_init_from_rejects_each_contract_mismatch_before_loading_weights(tmp_path, warm_start_contract, field, value):
    checkpoint = tmp_path/"checkpoint.pt"
    write_checkpoint(checkpoint, {"infos": {**warm_start_contract, field: value}})
    with pytest.raises(ValueError, match=f"{field} mismatch"):
        initialize_policy(None, warm_start_contract, init_from=checkpoint, init_from_sha256=digest(checkpoint))


@pytest.mark.parametrize("hidden_dims, init_std, normalize", [
    ([128, 64], .4, True),
    ([256, 128, 64], .4, True),
    ([256, 128, 64], .8, True),
    ([256, 128, 64], .8, False),
])
def test_export_accepts_archived_and_current_checkpoints(tmp_path, hidden_dims, init_std, normalize):
    from rsl_rl.models import MLPModel
    from tensordict import TensorDict

    from d1_gpu_lab.export_onnx import export

    options = {**actor_options(), "hidden_dims": hidden_dims, "obs_normalization": normalize}
    options["distribution_cfg"]["init_std"] = init_std
    obs = TensorDict({"actor": torch.zeros(1, 635)}, batch_size=[1])
    model = MLPModel(obs, {"actor": ["actor"]}, "actor", 16, **deepcopy(options)).eval()
    ckpt = tmp_path/"checkpoint.pt"
    torch.save({"infos": {"format": FORMAT, "contract_sha256": digest(SCHEMA), "enable_perception": True,
                          "actor_width": 635, "actor_options": options},
                "actor_state_dict": model.state_dict()}, ckpt)
    restored, meta = checkpoint_actor(ckpt)
    assert meta["actor_options"] == options
    assert any(name.startswith("obs_normalizer.") for name in restored.state_dict()) is normalize
    torch.testing.assert_close(restored(obs, stochastic_output=False), model(obs, stochastic_output=False))
    report = export(ckpt, tmp_path/"actor.onnx")
    assert report["samples"] == 64 and report["max_abs_error"] < 1e-5


def test_checkpoint_round_trip_refuses_to_overwrite(tmp_path):
    path = tmp_path/"checkpoint.pt"
    src = {"iter": 5, "optimizer_state_dict": {"state": {0: {"exp_avg": torch.arange(540_000).float()}}}}
    write_checkpoint(path, src)
    out = torch.load(path, weights_only=True, mmap=True)
    assert out["iter"] == 5
    torch.testing.assert_close(out["optimizer_state_dict"]["state"][0]["exp_avg"],
                               src["optimizer_state_dict"]["state"][0]["exp_avg"])
    receipt = digest(path)
    with pytest.raises(FileExistsError):
        write_checkpoint(path, {"iter": 6})
    assert digest(path) == receipt


def test_qualification_refresh_preserves_previous_receipt(tmp_path, monkeypatch):
    monkeypatch.setattr(qualification, "READY", tmp_path)
    old = {"passed": True, "local_smoke": "smoke-b"}
    new = {"passed": True, "local_smoke": "smoke-c"}
    qualification.refresh_qualification(old)
    current = tmp_path/"qualification.json"
    archived = tmp_path/f"qualification-{qualification.sha(current)[:16]}.json"
    qualification.refresh_qualification(new)
    qualification.refresh_qualification(new)
    assert qualification.load(archived) == old
    assert qualification.load(current) == new


def test_qualification_rejects_a_smoke_without_current_fingerprint(tmp_path, monkeypatch):
    monkeypatch.setattr(qualification, "READY", tmp_path)
    for name in ("bench", "parity"):
        (tmp_path/f"{name}.json").write_text("{}")
    old_smoke = tmp_path/"smoke-b"
    old_smoke.mkdir()
    (old_smoke/"reservation.json").write_text("{}")
    with pytest.raises(ValueError, match="Smoke reservation does not match"):
        qualification.complete(old_smoke)
