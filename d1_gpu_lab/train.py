"""Train the D1 asymmetric actor and critic with RSL-RL PPO, or run a bounded smoke."""
from __future__ import annotations

import argparse
from dataclasses import asdict
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import time

from d1_gpu_lab.contract_spec import ACTION_SCALE_PER_LEG, HARD_ACTION_SCALE_PER_LEG, PERCEPTION_MODES
from d1_gpu_lab.map_geometry import MAP_SHAPE
from d1_gpu_lab.policy_io import (AME2_FORMAT, FORMAT, actor_groups, actor_input_width, actor_options,
                                 deployment_schema, digest, materialize_actor_options, write_checkpoint, write_json)
from d1_gpu_lab.qualification import implementation_hashes


READY = Path(__file__).parent / "runs/ready"
SMOKE_SECONDS = 118.
ROLLOUT_STEPS = 24
ABORT_PENETRATION_M = .060
STD_FLOOR, STD_FLOOR_ITERATIONS = .20, 1000


def print_progress(message, enabled=True):
    if enabled:
        try:
            print(message, flush=True)
        except BrokenPipeError:
            # Discard the buffered write too, so interpreter shutdown cannot
            # turn a completed checkpoint into a failed child exit status.
            try:
                with open(os.devnull, "w") as sink:
                    os.dup2(sink.fileno(), sys.stdout.fileno())
            except (AttributeError, OSError, ValueError):
                pass
            return False
    return enabled


def configure(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    modes = p.add_mutually_exclusive_group(required=True)
    modes.add_argument("--smoke", action="store_true", help="5–10 bounded PPO iterations")
    modes.add_argument("--formal", action="store_true", help="Explicitly request a post-qualification training run")
    p.add_argument("--num-envs", type=int, help="Default is the hardware-qualified environment count")
    p.add_argument("--iterations", type=int, default=5)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--perception", choices=PERCEPTION_MODES, default="perceptive")
    p.add_argument("--terrain", choices=("flat", "mixed", "hard_course"), default="mixed")
    p.add_argument("--output", type=Path, help="Fresh output directory")
    p.add_argument("--init-from", type=Path, help="Initialize actor and critic from a compatible checkpoint")
    p.add_argument("--reset-std", type=float, help="Exploration standard deviation after initialization")
    p.add_argument("--lr", type=float, help="Initial PPO learning rate")
    p.add_argument("--std-floor", type=float, help=f"Exploration standard deviation floor (default: {STD_FLOOR})")
    p.add_argument("--std-floor-iters", type=int,
                   help=f"Iteration count for the exploration floor (default: {STD_FLOOR_ITERATIONS})")
    args = p.parse_args(argv)
    if args.iterations < 1 or (args.smoke and not 5 <= args.iterations <= 10):
        p.error("--smoke permits 5–10 iterations, --formal requires a positive count")
    for flag, value in (("--reset-std", args.reset_std), ("--lr", args.lr), ("--std-floor", args.std_floor)):
        if value is not None and (not math.isfinite(value) or value <= 0.):
            p.error(f"{flag} requires a positive, finite value")
    if args.std_floor_iters is not None and args.std_floor_iters < 0:
        p.error("--std-floor-iters requires a nonnegative count")
    return args


def qualify(args):
    names = ["bench", "parity"] + (["qualification"] if args.formal else [])
    gates = {}
    for name in names:
        file = READY / f"{name}.json"
        if not file.is_file():
            raise ValueError(f"required pretraining evidence missing: {file}")
        item = json.loads(file.read_text())
        if item.get("passed") is not True:
            raise ValueError(f"failed pretraining gate: {file}")
        gates[name] = item
    limit = int(gates["bench"]["recommended_num_envs"])
    if args.formal:
        limit = min(limit, int(gates["qualification"]["max_num_envs"]))
        if gates["qualification"].get("implementation") != implementation_hashes():
            raise ValueError("The implementation differs from the locally qualified training and deployment stack")
        if args.terrain == "hard_course" and (
                gates["qualification"].get("terrain") != "hard_course" or
                gates["qualification"].get("action_scale_per_leg") != list(HARD_ACTION_SCALE_PER_LEG) or
                args.perception not in gates["qualification"].get("qualified_perception", ())):
            raise ValueError("The hard-course formal run requires the AME-2 smoke qualification")
    if args.num_envs is None:
        args.num_envs = limit
    if not 1 <= args.num_envs <= limit:
        raise ValueError(f"requested environment count outside measured bound of {limit}")
    return {name: digest(READY/f"{name}.json") for name in names}


def build_ppo(perception="blind", *, hard_course=False):
    cnn = perception == "ame2_map"
    config = {
        "algorithm": {"class_name": "rsl_rl.algorithms:PPO", "num_learning_epochs": 5, "num_mini_batches": 4,
                      "learning_rate": .0005, "schedule": "adaptive", "desired_kl": .015, "gamma": .99, "lam": .95,
                      "entropy_coef": .0005, "clip_param": .2, "value_loss_coef": 1.},
        "actor": {"class_name": "rsl_rl.models:CNNModel" if cnn else "rsl_rl.models:MLPModel",
                  **actor_options(perception)},
        "critic": {"class_name": "rsl_rl.models:MLPModel", "hidden_dims": [512, 256, 128],
                   "activation": "elu", "obs_normalization": True},
        "num_steps_per_env": ROLLOUT_STEPS,
        "multi_gpu": None,
        "obs_groups": {"actor": actor_groups(perception), "critic": ["critic"]},
    }
    if hard_course or cnn:
        config["algorithm"]["symmetry_cfg"] = {
            "data_augmentation_func": "d1_gpu_lab.symmetry:mirror_batch",
            "use_data_augmentation": False, "use_mirror_loss": True, "mirror_loss_coeff": .5,
        }
    return config


def _std_parameter(actor, std):
    dist = actor.distribution
    if dist.std_type == "log":
        return dist.log_std_param, math.log(std)
    return dist.std_param, std


def apply_std_floor(actor, iteration, *, std=STD_FLOOR, through_iteration=STD_FLOOR_ITERATIONS):
    if 1 <= iteration <= through_iteration:
        parameter, bound = _std_parameter(actor, std)
        parameter.detach().clamp_min_(bound)


def initialize_policy(alg, contract, *, init_from=None, init_from_sha256=None, reset_std=None):
    if init_from is not None:
        import torch

        if digest(init_from) != init_from_sha256:
            raise ValueError("Warm-start checkpoint changed after the run was reserved")
        saved = torch.load(init_from, map_location="cpu", weights_only=True, mmap=True)
        metadata = saved.get("infos")
        if not isinstance(metadata, dict):
            raise ValueError("Warm-start checkpoint is missing its D1 contract metadata")
        for field in ("perception", "actor_width", "critic_width", "action_scale_per_leg"):
            actual, expected = metadata.get(field), contract[field]
            if field == "action_scale_per_leg" and isinstance(actual, tuple):
                actual = list(actual)
            if actual != expected:
                raise ValueError(f"Warm-start checkpoint {field} mismatch: expected {expected!r}, got {actual!r}")
        # Model state dictionaries also restore the observation normalization buffers.
        alg.load(saved, {"actor": True, "critic": True}, strict=True)
    if reset_std is not None:
        parameter, value = _std_parameter(alg.actor, reset_std)
        parameter.detach().fill_(value)


def record_physics(output, physics, iteration, rollout_ticks, *, problem=None, recovered_nan_resets=0):
    """Persist all-world substep extrema before admitting this rollout to PPO."""
    issues = [problem] if problem else []
    try:
        values = dict(physics.diagnostics())
        for key in ("min_contact_dist_m", "min_wheel_contact_dist_m", "min_nonwheel_contact_dist_m"):
            if not math.isfinite(values[key]):
                values[key] = None
                values["nonfinite"] = True
        if recovered_nan_resets > 4:
            issues.append(f"systemic nonfinite physics ({recovered_nan_resets} env resets)")
        elif values["nonfinite"] and recovered_nan_resets == 0:
            issues.append("nonfinite physics state or contact distance")
        depth = values["min_wheel_contact_dist_m"]
        if depth is not None and depth < -ABORT_PENETRATION_M:
            issues.append("wheel contact penetration exceeds 60 mm")
        # OverflowType.EPA_HORIZON (bit 256) is an internal EPA polytope flag, not a buffer overflow.
        hard_overflow_bits = int(values["overflow_bits"]) & ~256
        if (hard_overflow_bits or values["ncon_peak"] > values["ncon_capacity"]
                or values["nj_peak"] > values["nj_capacity"]
                or (values["overflow"] and int(values["overflow_bits"]) != 256)):
            issues.append("physics contact or constraint buffer overflow")
    except Exception as error:
        values = {}
        issues.append(f"physics diagnostics unavailable: {error}")
    record = {"iteration": iteration, "rollout_ticks": rollout_ticks, "updates_completed_before_check": max(0, iteration-1),
              "scope": "current rollout, including forwards after episode resets" if iteration else "initial reset",
              "passed": not issues, "issues": issues, "penetration_abort_m": ABORT_PENETRATION_M,
              "nonfinite_env_resets": int(recovered_nan_resets), **values}
    with (output/"physics.jsonl").open("a") as stream:
        stream.write(json.dumps(record, allow_nan=False)+"\n")
    if issues:
        message = "; ".join(issues)
        write_json(output/"worker.json", {"passed": False, "error": message, "iterations": max(0, iteration-1),
                   "failed_iteration": iteration, "physics": record})
        raise RuntimeError(message)
    return record


def record_nonfinite_batch(output, env, fields, iteration, tick):
    faults = {}
    for name, values in fields.items():
        bad = (~values.isfinite()).nonzero(as_tuple=False)
        if len(bad):
            coords = bad[:16].tolist()
            worlds = list(dict.fromkeys(point[0] for point in coords))
            faults[name] = {"count": len(bad), "example_coordinates": coords,
                            "poses": {i: [v if math.isfinite(v) else None for v in env.physics.qpos[i].tolist()]
                                      for i in worlds}}
    write_json(output/"nonfinite_batch.json", {"iteration": iteration, "rollout_tick": tick, "fields": faults})


def _train_worker(args, output):
    import random
    import numpy as np
    import torch
    from d1_gpu_lab.contract import actor_width, critic_width
    from d1_gpu_lab.env import D1Env, EnvCfg

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.set_num_threads(1)
    torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)
    device = "cuda:0"
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA device required for the D1 GPU PPO")
    four_rays = args.perception == "perceptive"
    cnn = args.perception == "ame2_map"
    hard_course = args.terrain == "hard_course"
    phase_b = hard_course or cnn
    body_width = actor_width(four_rays)
    order = dict(enable_perception=four_rays, perception=args.perception, actor_width=actor_input_width(args.perception),
                 actor_body_width=body_width, critic_width=critic_width(four_rays, hard_course=hard_course),
                 action_scale_per_leg=list(HARD_ACTION_SCALE_PER_LEG if hard_course else ACTION_SCALE_PER_LEG),
                 actor_options=actor_options(args.perception))
    if cnn:
        order["actor_map_shape"] = list(MAP_SHAPE)
    info = dict(format=AME2_FORMAT if cnn else FORMAT, contract_sha256=digest(deployment_schema(args.perception)), **order)
    train_cfg = build_ppo(args.perception, hard_course=hard_course)
    if args.lr is not None:
        train_cfg["algorithm"]["learning_rate"] = args.lr
    floor_enabled = phase_b or args.std_floor is not None or args.std_floor_iters is not None
    std_floor = STD_FLOOR if args.std_floor is None else args.std_floor
    std_floor_iters = STD_FLOOR_ITERATIONS if args.std_floor_iters is None else args.std_floor_iters
    env_cfg = EnvCfg(num_envs=args.num_envs, device=device, seed=args.seed, terrain=args.terrain,
                     perception=args.perception, domain_randomization=True)
    write_json(output/"config.json", {"seed": args.seed, "num_envs": args.num_envs, "terrain": args.terrain,
               "timing": {"policy_hz": 50, "servo_hz": 250, "physics_hz": 500},
               "iterations": args.iterations, "rsl_rl": train_cfg, "environment": asdict(env_cfg),
               "critic_initialization_seed": args.seed if phase_b and args.init_from is None else None,
               "init_from": args.init_from, "init_from_sha256": args.init_from_sha256,
               "reset_std": args.reset_std, "lr": args.lr, "std_floor": std_floor, "std_floor_iters": std_floor_iters,
               "exploration_floor": {"std": std_floor, "through_iteration": std_floor_iters} if floor_enabled else None,
               **info})
    env = D1Env(env_cfg)
    if env.physics.action_scale[:4] != tuple(info["action_scale_per_leg"]):
        raise ValueError("Training servo and checkpoint action contracts disagree")
    record_physics(output, env.physics, 0, 0)
    obs = env.get_observations()
    shapes = {"actor": (args.num_envs, body_width), "critic": (args.num_envs, order["critic_width"])}
    if cnn:
        shapes["actor_map"] = (args.num_envs, *MAP_SHAPE)
    if set(obs.keys()) != set(shapes) or any(tuple(obs[k].shape) != shape for k, shape in shapes.items()):
        raise ValueError("invalid asymmetric observation groups at reset")

    from rsl_rl.algorithms import PPO

    train_cfg["actor"] = materialize_actor_options(train_cfg["actor"])
    alg = PPO.construct_algorithm(obs, env, train_cfg, device)
    if phase_b and args.init_from is None:
        from rsl_rl.models import MLPModel

        # The CNN has extra random draws at construction. Initialise both
        # critics from the same independent CPU RNG state for the paired run.
        with torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(args.seed)
            critic = MLPModel(obs, train_cfg["obs_groups"], "critic", 1, **train_cfg["critic"])
        alg.critic.load_state_dict(critic.state_dict())
    init_from = Path(args.init_from) if args.init_from is not None else None
    initialize_policy(alg, info, init_from=init_from, init_from_sha256=args.init_from_sha256, reset_std=args.reset_std)
    alg.train_mode()
    started = time.monotonic()
    previous_zero = torch.zeros(args.num_envs, dtype=torch.bool, device=device)
    previous_done = torch.ones_like(previous_zero)
    stdout_enabled = True
    with (output/"iterations.jsonl").open("x", buffering=1) as stream:
        for iteration in range(1, args.iterations+1):
            env.physics.reset_diagnostics()
            reward_sums = {}
            total_reward = torch.zeros((), device=device)
            total_done = torch.zeros((), device=device)
            zero_steps = torch.zeros((), device=device, dtype=torch.long)
            drive_to_zero = torch.zeros_like(zero_steps)
            rollout_nan_resets = 0
            with torch.inference_mode():
                for tick in range(1, ROLLOUT_STEPS+1):
                    action = alg.act(obs)
                    try:
                        next_obs, rewards, dones, extras = env.step(action)
                    except Exception as error:
                        record_physics(output, env.physics, iteration, tick, problem=f"env.step: {error}")
                        raise
                    rollout_nan_resets += int(extras.get("nonfinite_resets", 0))
                    fields = {"action": action, "reward": rewards, **next_obs}
                    if not bool(torch.stack([torch.isfinite(v).all() for v in fields.values()]).all()):
                        record_nonfinite_batch(output, env, fields, iteration, tick)
                        record_physics(output, env.physics, iteration, tick,
                                       problem="nonfinite rollout observations, action or rewards",
                                       recovered_nan_resets=rollout_nan_resets)
                    terms = extras["reward_terms"]
                    if not terms:
                        raise ValueError("missing per-component PPO reward diagnostics")
                    for key, values in terms.items():
                        value = torch.as_tensor(values, device=device).mean()
                        reward_sums[key] = reward_sums.get(key, 0.) + value
                    total_reward += rewards.mean()
                    total_done += dones.sum()
                    parked = extras["zero_command"]
                    zero_steps += parked.sum()
                    drive_to_zero += (parked & ~previous_zero & ~previous_done).sum()
                    previous_zero, previous_done = parked, dones
                    alg.process_env_step(next_obs, rewards, dones, extras)
                    obs = next_obs
                health = record_physics(output, env.physics, iteration, ROLLOUT_STEPS,
                                        recovered_nan_resets=rollout_nan_resets)
                alg.compute_returns(obs)
            losses = alg.update()
            if floor_enabled:
                apply_std_floor(alg.actor, iteration, std=std_floor, through_iteration=std_floor_iters)
            terms = {k: float(v/ROLLOUT_STEPS) for k, v in reward_sums.items()}
            if not {"value", "surrogate", "entropy"}.issubset(losses) or not all(
                    math.isfinite(v) for v in (*losses.values(), *terms.values(), float(total_reward))):
                raise FloatingPointError("nonfinite or incomplete PPO loss or reward diagnostics")
            finite_params = [torch.isfinite(p).all() for net in (alg.actor, alg.critic) for p in net.parameters()]
            if not torch.stack(finite_params).all().item():
                raise FloatingPointError("nonfinite PPO weights")
            row = dict(iteration=iteration, losses=losses, physics=health, reward_terms=terms, reward=float(total_reward/ROLLOUT_STEPS),
                       resets=int(total_done.item()), learning_rate=alg.learning_rate,
                       zero_command_fraction=int(zero_steps)/(args.num_envs*ROLLOUT_STEPS),
                       drive_to_zero_transitions=int(drive_to_zero),
                       environment_steps=args.num_envs*ROLLOUT_STEPS*iteration,
                       mean_curriculum_level=env.course.level.float().mean().item(),
                       mean_episode_length=env.episode_length_buf.float().mean().item(),
                       elapsed_learning_s=time.monotonic()-started)
            if floor_enabled:
                dist = alg.actor.distribution
                std = dist.log_std_param.detach().exp() if dist.std_type == "log" else dist.std_param.detach()
                row["exploration_std_min"] = std.min().item()
            stream.write(json.dumps(row, allow_nan=False)+"\n")
            stdout_enabled = print_progress(f"PPO {iteration}/{args.iterations} {losses}", stdout_enabled)
            if args.formal and iteration % 100 == 0 and iteration < args.iterations:
                write_checkpoint(output/f"checkpoint_{iteration:06d}.pt",
                                 {**alg.save(), "iter": iteration, "infos": info})
    # Rollout storage and the Warp simulator are finished before checkpoint I/O.
    checkpoint = {**alg.save(), "iter": args.iterations, "infos": info}
    del alg, env, obs, next_obs
    final = output/"checkpoint.pt"
    write_checkpoint(final, checkpoint)
    del checkpoint
    saved = torch.load(final, map_location="cpu", weights_only=True, mmap=True)
    if saved["iter"] != args.iterations or saved["infos"] != info or not saved["optimizer_state_dict"]["state"]:
        raise ValueError("invalid serialized PPO checkpoint")
    write_json(output/"worker.json", {"passed": True, "iterations": args.iterations, "last_losses": losses,
               "physics": health,
               "new_policy_transitions": args.iterations*ROLLOUT_STEPS*args.num_envs,
               "physics_substeps": 10*args.iterations*ROLLOUT_STEPS*args.num_envs,
               "checkpoint_sha256": digest(final), "perception": args.perception, "ppo_s": time.monotonic()-started})


def worker(args, output):
    try:
        _train_worker(args, output)
    except Exception as error:
        if not (output/"worker.json").exists():
            rows = output/"iterations.jsonl"
            receipts = output/"physics.jsonl"
            last = receipts.read_text().splitlines() if receipts.is_file() else []
            write_json(output/"worker.json", {"passed": False, "error": str(error) or type(error).__name__,
                       "completed_iteration_records": len(rows.read_text().splitlines()) if rows.exists() else 0,
                       "physics": json.loads(last[-1]) if last else None})
        raise


def run(args):
    from d1_gpu_lab.resources import DevicePeak

    gates = qualify(args)
    stage = "smoke" if args.smoke else "formal"
    init_from = args.init_from.resolve(strict=True) if args.init_from is not None else None
    init_from_sha256 = digest(init_from) if init_from is not None else None
    output = (args.output or READY.parent/f"{stage}_{args.perception}_{args.seed}_{time.time_ns()}").resolve()
    output.mkdir(parents=True, exist_ok=False)
    write_json(output/"reservation.json", {"mode": stage, "seed": args.seed, "num_envs": args.num_envs,
               "iterations": args.iterations, "perception": args.perception, "terrain": args.terrain,
               "init_from": str(init_from) if init_from is not None else None, "init_from_sha256": init_from_sha256,
               "reset_std": args.reset_std, "lr": args.lr, "std_floor": args.std_floor, "std_floor_iters": args.std_floor_iters,
               "pretraining_gates": gates, "implementation": implementation_hashes(),
               "wall_limit_seconds": SMOKE_SECONDS if args.smoke else None})
    started = time.monotonic()
    failure = None
    with DevicePeak() as peak, (output/"board_memory.jsonl").open("x", buffering=1) as memory_log:
        # The watchdog imports no CUDA modules. A fresh worker interpreter also
        # avoids charging a multiprocessing resource-tracker to the host cgroup.
        child = subprocess.Popen([sys.executable, "-B", "-m", "d1_gpu_lab.train", "--reserved-worker", str(output)])
        logged_peak = 0
        try:
            while child.poll() is None:
                time.sleep(.05)
                peak.sample()
                current = peak.report()
                if current["board_peak_bytes"] > logged_peak:
                    logged_peak = current["board_peak_bytes"]
                    memory_log.write(json.dumps({"elapsed_s": time.monotonic()-started, **current})+"\n")
                if current["board_peak_bytes"] > current["limit_bytes"]:
                    raise MemoryError("entire GPU board exceeded the 6.5 GB limit")
                if args.smoke and time.monotonic()-started >= SMOKE_SECONDS:
                    raise TimeoutError("118 s smoke deadline reached")
        except BaseException as error:
            failure = str(error) or type(error).__name__
            child.kill()
            child.wait()
    elapsed = time.monotonic()-started
    worker_receipt = output/"worker.json"
    finished = json.loads(worker_receipt.read_text()) if worker_receipt.exists() else {}
    if child.returncode or finished.get("passed") is not True:
        failure = failure or finished.get("error") or f"PPO process exited with code {child.returncode}"
    memory = peak.report()
    if not memory["within_limit"] or (args.smoke and elapsed >= 120):
        failure = failure or "smoke duration or board VRAM gate failed"
    report = {"passed": failure is None, "error": failure, "mode": stage, "num_envs": args.num_envs,
              "iterations_requested": args.iterations, "elapsed_wall_s": elapsed, "memory": memory}
    if finished:
        report["worker"] = finished
    write_json(output/"run.json", report)
    if failure:
        raise RuntimeError(f"{failure}. Preserved attempt: {output}")
    print_progress(json.dumps(report, indent=2))


if __name__ == "__main__":
    if len(sys.argv) == 3 and sys.argv[1] == "--reserved-worker":
        folder = Path(sys.argv[2])
        inputs = json.loads((folder/"reservation.json").read_text())
        if (folder/"config.json").exists():
            raise FileExistsError(folder/"config.json")
        if inputs["implementation"] != implementation_hashes():
            raise ValueError("Training implementation changed after the run was reserved")
        worker(argparse.Namespace(**inputs, formal=inputs["mode"] == "formal"), folder)
    else:
        run(configure())
