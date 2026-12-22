"""Run small CPU PPO experiments and paired deterministic tests on the same D1."""
import argparse
import csv
from datetime import datetime
import json
import os
from pathlib import Path
import time

from .env import D1Flat, START, BRAKE, HORIZON, ROOT
from .replay import write_replay

os.environ.setdefault("MPLCONFIGDIR", str(ROOT / ".mac-cache"))
os.environ.setdefault("MPLBACKEND", "Agg")

import mujoco
import numpy as np
import torch
from stable_baselines3 import PPO, __version__ as sb3_version
from stable_baselines3.common.callbacks import BaseCallback
from stable_baselines3.common.vec_env import DummyVecEnv

SPEEDS = tuple(i / 100 for i in range(35, 116, 10))
DEMO = .75
BATCH = 4 * 128


def schedule(progress_remaining):
    return .00010 + .0014 * progress_remaining


def make_policy(seed):
    env = DummyVecEnv([D1Flat] * 4)
    return PPO("MlpPolicy", env, seed=seed, device="cpu", n_steps=128, batch_size=128,
               n_epochs=8, learning_rate=schedule, gamma=.945, gae_lambda=.92,
               policy_kwargs={"net_arch": [32, 32], "log_std_init": -1.7})


class MonitorTraining(BaseCallback):
    """Per-rollout statistics on exploratory training transitions only."""
    def __init__(self):
        super().__init__()
        self.rows = []

    def _on_rollout_start(self):
        self.errors, self.rewards, self.failures = [], [], 0

    def _on_step(self):
        self.errors.extend(info["error"] for info in self.locals["infos"])
        self.rewards.extend(self.locals["rewards"])
        self.failures += sum(bool(done) and not info["TimeLimit.truncated"]
                             for done, info in zip(self.locals["dones"], self.locals["infos"]))
        return True

    def _on_rollout_end(self):
        row = dict(steps=self.num_timesteps, reward=float(np.mean(self.rewards)),
                   mae_m_s=float(np.mean(self.errors)), failures=self.failures)
        self.rows.append(row)
        if self.num_timesteps % 4096 == 0:
            print(f"{self.num_timesteps:>7} 步 ｜ 探索时平均速度误差 {row['mae_m_s']:.3f} m/s", flush=True)


def evaluate(policy):
    env = D1Flat()
    rows, trace = [], []
    for speed in SPEEDS:
        obs, _ = env.reset(seed=123, options={"speed": speed})
        errors, velocities, rewards = [], [], []
        if speed == DEMO:
            trace = [env.frame(env.target)]
        for _ in range(HORIZON):
            action, _ = policy.predict(obs, deterministic=True)
            obs, reward, terminated, truncated, info = env.step(action)
            errors.append(info["error"])
            velocities.append(info["vx"])
            rewards.append(reward)
            if speed == DEMO:
                trace.append(env.frame(info["target"]))
            if terminated or truncated:
                break
        vx = np.asarray(velocities)
        ok = not terminated and len(vx) == HORIZON
        rows.append(dict(target_m_s=speed, completed=ok, ticks=len(vx),
                         episode_return=float(sum(rewards)), distance_m=float(env.data.qpos[0]),
                         mae_m_s=float(np.mean(errors)) if ok else None,
                         drive_mae_m_s=float(np.mean(errors[START:BRAKE])) if ok else None,
                         cruise_m_s=float(vx[BRAKE-50:BRAKE].mean()) if ok else None,
                         final_abs_m_s=float(np.abs(vx[-25:]).mean()) if ok else None))
    complete = sum(r["completed"] for r in rows)
    stats = dict(n=len(rows), completed=complete, trials=rows)
    for key in ("mae_m_s", "drive_mae_m_s", "final_abs_m_s", "episode_return"):
        # Never improve the average by silently excluding failed episodes.
        stats[key] = (float(np.mean([r[key] for r in rows]))
                      if complete == len(rows) or key == "episode_return" else None)
    env.close()
    return stats, trace


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--steps", type=int, default=32768, help="Multiple of 512")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--out", type=Path, help="New result directory")
    parser.add_argument("--evaluate", type=Path, help="Re-test a trusted local run directory")
    args = parser.parse_args()
    if args.steps <= 0 or args.steps % BATCH:
        parser.error("--steps 必须是 512 的正整数倍")
    torch.set_num_threads(1)
    if args.evaluate:
        run = args.evaluate.resolve()
        old = json.loads((run / "summary.json").read_text())
        for stage in ("before", "after"):
            policy = PPO.load(run / (stage + ".zip"), device="cpu")
            result, _ = evaluate(policy)
            if result != old[stage]:
                raise RuntimeError(f"{stage} 复验与存档不符，请核对版本和配置。实测 {result}")
            print(stage, "复验一致", result["completed"], "/", result["n"], result["mae_m_s"])
        return

    out = args.out or ROOT / "mac_runs" / datetime.now().strftime("%Y%m%d-%H%M%S-%f")
    if out.exists():
        parser.error(f"{out} 已存在，请换一个目录以保留旧结果。")
    agent = make_policy(args.seed)
    out.mkdir(parents=True)
    agent.save(out / "before.zip")
    print("正在评估初始策略，随后在 CPU 上训练。", flush=True)
    before, pre = evaluate(agent)
    log = MonitorTraining()
    start = time.perf_counter()
    agent.learn(total_timesteps=args.steps, callback=log)
    elapsed = time.perf_counter() - start
    agent.save(out / "after.zip")
    after, post = evaluate(agent)
    with (out / "training.csv").open("x", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(log.rows[0]))
        writer.writeheader()
        writer.writerows(log.rows)
    summary = dict(task="D1 flat, fixed leg PD and one shared wheel command", seed=args.seed,
                   steps=agent.num_timesteps, training_seconds=elapsed, device="cpu",
                   versions=dict(mujoco=mujoco.__version__, torch=str(torch.__version__),
                                 stable_baselines3=sb3_version, numpy=np.__version__),
                   replay_target_m_s=DEMO, before=before, after=after)
    (out / "summary.json").write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n")
    if len(pre) == len(post) == HORIZON + 1:
        write_replay(out / "replay.html", pre, post)
        # Do not download anything during training. The optional viewer caches
        # the renderer and all factory meshes on its first explicit launch.
        from .fetch_meshes import MESHES, mesh_dir
        if ((ROOT / ".mac-cache/three/three.module.min.js").is_file()
                and (ROOT / ".mac-cache/three/THREE-LICENSE").is_file()
                and all((mesh_dir() / name).is_file() for name in MESHES)):
            from .view3d import build
            build(out)
    else:
        print("回放用例未跑完，跳过双轨迹回放。")
    print(f"训练 {agent.num_timesteps} 步，用时 {elapsed:.2f} 秒。")
    for name, stats in [("训练前", before), ("训练后", after)]:
        print(name, f"完成 {stats['completed']}/{stats['n']}，平均绝对速度误差",
              stats["mae_m_s"], "m/s，末半秒平均绝对速度", stats["final_abs_m_s"], "m/s")
    print("结果保存在", out.resolve())
    agent.get_env().close()


if __name__ == "__main__":
    main()
