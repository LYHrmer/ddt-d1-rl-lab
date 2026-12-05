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

from d1_gpu_lab.policy_io import FORMAT, SCHEMA, actor_options, digest, write_checkpoint, write_json
from d1_gpu_lab.qualification import implementation_hashes


READY = Path(__file__).parent / "runs/ready"
SMOKE_SECONDS = 118.
ROLLOUT_STEPS = 24
ABORT_PENETRATION_M = .060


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


def configure():
    p = argparse.ArgumentParser(description=__doc__)
    modes = p.add_mutually_exclusive_group(required=True)
    modes.add_argument("--smoke", action="store_true", help="5–10 bounded PPO iterations")
    modes.add_argument("--formal", action="store_true", help="Explicitly request a post-qualification training run")
    p.add_argument("--num-envs", type=int, help="Default is the hardware-qualified environment count")
    p.add_argument("--iterations", type=int, default=5)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--perception", choices=("blind", "perceptive"), default="perceptive")
    p.add_argument("--terrain", choices=("flat", "mixed"), default="mixed")
    p.add_argument("--output", type=Path, help="Fresh output directory")
    args = p.parse_args()
    if args.iterations < 1 or (args.smoke and not 5 <= args.iterations <= 10):
        p.error("--smoke permits 5–10 iterations, --formal requires a positive count")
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
    if args.num_envs is None:
        args.num_envs = limit
    if not 1 <= args.num_envs <= limit:
        raise ValueError(f"requested environment count outside measured bound of {limit}")
    return {name: digest(READY/f"{name}.json") for name in names}


def build_ppo():
    return {
        "algorithm": {"class_name": "rsl_rl.algorithms:PPO", "num_learning_epochs": 5, "num_mini_batches": 4,
                      "learning_rate": .0005, "schedule": "adaptive", "desired_kl": .015, "gamma": .99, "lam": .95,
                      "entropy_coef": .0005, "clip_param": .2, "value_loss_coef": 1.},
        "actor": {"class_name": "rsl_rl.models:MLPModel", **actor_options()},
        "critic": {"class_name": "rsl_rl.models:MLPModel", "hidden_dims": [512, 256, 128],
                   "activation": "elu", "obs_normalization": True},
        "num_steps_per_env": ROLLOUT_STEPS,
        "multi_gpu": None,
        "obs_groups": {"actor": ["actor"], "critic": ["critic"]},
    }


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
    perception = args.perception == "perceptive"
    order = dict(enable_perception=perception, actor_width=actor_width(perception),
                 critic_width=critic_width(perception), actor_options=actor_options())
    info = dict(format=FORMAT, contract_sha256=digest(SCHEMA), **order)
    train_cfg = build_ppo()
    env_cfg = EnvCfg(num_envs=args.num_envs, device=device, seed=args.seed, terrain=args.terrain,
                     enable_perception=perception, domain_randomization=True)
    write_json(output/"config.json", {"seed": args.seed, "num_envs": args.num_envs, "terrain": args.terrain,
               "timing": {"policy_hz": 50, "servo_hz": 250, "physics_hz": 500},
               "iterations": args.iterations, "rsl_rl": train_cfg, "environment": asdict(env_cfg), **info})
    env = D1Env(env_cfg)
    record_physics(output, env.physics, 0, 0)
    obs = env.get_observations()
    if set(obs.keys()) != {"actor", "critic"} or any(
            tuple(obs[key].shape) != (args.num_envs, order[f"{key}_width"]) for key in ("actor", "critic")):
        raise ValueError("invalid asymmetric observation groups at reset")

    from rsl_rl.algorithms import PPO

    alg = PPO.construct_algorithm(obs, env, train_cfg, device)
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
                    package = (action, rewards, next_obs["actor"], next_obs["critic"])
                    if not bool(torch.stack([torch.isfinite(v).all() for v in package]).all()):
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
    output = (args.output or READY.parent/f"{stage}_{args.perception}_{args.seed}_{time.time_ns()}").resolve()
    output.mkdir(parents=True, exist_ok=False)
    write_json(output/"reservation.json", {"mode": stage, "seed": args.seed, "num_envs": args.num_envs,
               "iterations": args.iterations, "perception": args.perception, "terrain": args.terrain,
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
