"""Exercise full sensor, randomization and reset paths before timing bounded PPO."""
import argparse
import json
from pathlib import Path

import torch

from .env import D1Env, EnvCfg
from .resources import DevicePeak


@torch.inference_mode()
def warmup(count):
    with DevicePeak() as peak:
        env = D1Env(EnvCfg(num_envs=count, device="cuda:0", seed=42, terrain="mixed",
                           enable_perception=True, domain_randomization=True))
        for i in range(3):
            obs, rew, done, info = env.step(torch.zeros((count, 16), device=env.device))
            if not all(torch.isfinite(x).all() for x in (obs["actor"], obs["critic"], rew)):
                raise FloatingPointError("Invalid mixed-terrain environment output")
        keep = env.ids[1::2]
        before = (obs["actor"][keep].clone(), env.physics.qpos[keep].clone(), env.episode_length_buf[keep].clone())
        env.reset(env.ids[::2])
        for a, b in zip(before,(env.get_observations()["actor"][keep], env.physics.qpos[keep],env.episode_length_buf[keep])):
            torch.testing.assert_close(a, b, rtol=0, atol=0)
        torch.cuda.synchronize()
        diagnostics = env.physics.diagnostics()
    board = peak.report()
    return dict(passed=board["within_limit"] and not diagnostics["overflow"] and not diagnostics["nonfinite"]
                and diagnostics["min_contact_dist_m"] >= -.012,
                num_envs=count, policy_updates=0, physics_substeps=30*count, partial_reset_kept=int(len(keep)),
                actor_width=obs["actor"].shape[-1], critic_width=obs["critic"].shape[-1], gpu=diagnostics, board=board)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--num-envs", type=int)
    a = p.parse_args()
    if a.output.exists():
        raise FileExistsError(a.output)
    a.output.parent.mkdir(parents=True, exist_ok=True)
    bench = json.loads((Path(__file__).parent/"runs/ready/bench.json").read_text())
    n = bench["recommended_num_envs"] if a.num_envs is None else a.num_envs
    if not 1 <= n <= bench["recommended_num_envs"]:
        raise ValueError("Warmup count outside qualified physics range")
    result = warmup(n)
    with a.output.open("x") as stream:
        json.dump(result, stream, indent=2, allow_nan=False)
        stream.write("\n")
    print(json.dumps(result))
    raise SystemExit(0 if result["passed"] else 2)
