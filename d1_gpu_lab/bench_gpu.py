"""Measure 500 Hz D1 stepping at three batch sizes in separate GPU processes."""
import argparse
import json
from pathlib import Path
import time

from .resources import BOARD_LIMIT, DevicePeak


def run(n):
    import torch
    from .assets import initial_qpos
    from .contract import ActionFIFO
    from .physics import GPUPhysics

    with DevicePeak() as meter, torch.inference_mode():
        gpu = GPUPhysics(n, terrain="course", device="cuda:0", seed=20261203)
        ids = torch.arange(n, device=gpu.device)
        # Mix supported ground, slopes, step entry, and ripples rather than timing flight.
        lane = ids % 11
        q = torch.tensor([initial_qpos(gpu.cpu_model, j).tolist() for j in range(11)],
                         device=gpu.device, dtype=torch.float32)[lane]
        where = torch.tensor([0., .87, 1.43, .94, 2.19, 2.20, 2.19, .86, .9, 2.2, .86], device=gpu.device)
        q[:, 0] = where[lane]
        q[:, 2] += torch.tensor([0., .02,.074,.05, .011,.024,.034,.018,.03,.018,.04],
                                device=gpu.device)[lane]
        gpu.reset(ids, qpos=q, lanes=lane)
        fifo = ActionFIFO(n, gpu.device)
        leg = torch.arange(16, device=gpu.device)*.4
        phase = (ids % 8).float()[:, None]/10
        def step(k):
            interval_action = .06*torch.sin(k*.13 + phase + leg)
            gpu.advance(fifo.push(interval_action))

        for k in range(12):
            step(k)
        torch.cuda.synchronize()
        meter.sample()
        begin = time.perf_counter()
        ticks = 40
        for k in range(12, 12+ticks):
            step(k)
        torch.cuda.synchronize()
        elapsed = time.perf_counter()-begin
        diagnostic = gpu.diagnostics()
        # Include active leg/terrain contacts and whole-board high water during the kernels.
        meter.sample()
    board = meter.report()
    passes = bool(board["within_limit"] and not diagnostic["nonfinite"] and not diagnostic["overflow"] and
                  diagnostic["min_contact_dist_m"] >= -.012 and
                  0 < diagnostic["ncon_peak"] < diagnostic["ncon_capacity"] and
                  0 < diagnostic["nj_peak"] < diagnostic["nj_capacity"])
    return dict(passed=passes, num_envs=n, board=board, physics=diagnostic, elapsed_s=elapsed,
                warmup_ticks=12, timed_ticks=ticks, aggregate_physics_steps_s=n*ticks*10/elapsed,
                aggregate_control_steps_s=n*ticks/elapsed, batch_decisions_s=ticks/elapsed,
                timing="Ten integrations and five PD refreshes per queued action; synchronized wall time, no PPO.")


def summary(paths):
    rows = [json.loads(p.read_text()) for p in paths]
    if [r["num_envs"] for r in rows] != [256,512,1024]:
        raise ValueError("Expected separate measurements for 256, 512 and 1024 worlds")
    geometry_ok = all(not r["physics"]["nonfinite"] and not r["physics"]["overflow"]
                      and r["physics"]["min_contact_dist_m"] >= -.012 for r in rows)
    eligible = [r for r in rows if r["passed"] and geometry_ok]
    # Keep PPO/critic/optimizer/rollout headroom in addition to the OS desktop measured by NVML.
    # Prefer the smallest batch reaching 85% of the best qualifying throughput, bounded by the smoke workload.
    allowance = [r for r in eligible if r["board"]["board_peak_bytes"] + 1_000_000_000 <= BOARD_LIMIT]
    candidate = [r for r in allowance if r["aggregate_physics_steps_s"] >=
                 .85*max(a["aggregate_physics_steps_s"] for a in allowance)] if allowance else []
    recommended = min((r["num_envs"] for r in candidate), default=None)
    return dict(passed=recommended is not None, all_sizes_physics_pass=geometry_ok,
                recommended_num_envs=recommended, rows=rows,
                board_limit_bytes=BOARD_LIMIT, estimated_extra_training_reserve_bytes=1_000_000_000,
                formal_limit_requires_training_peak=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    mode = p.add_mutually_exclusive_group(required=True)
    mode.add_argument("--num-envs", choices=(256,512,1024), type=int)
    mode.add_argument("--summary", type=Path, nargs=3)
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    if args.output.exists():
        raise FileExistsError(args.output)
    data = run(args.num_envs) if args.num_envs else summary(args.summary)
    with args.output.open("x") as f:
        json.dump(data, f, indent=2, allow_nan=False)
        f.write("\n")
    print(json.dumps(data, indent=2))
    raise SystemExit(0 if data["passed"] else 2)
