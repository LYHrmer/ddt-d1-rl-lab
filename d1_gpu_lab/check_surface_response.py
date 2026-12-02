"""Measure short closed-loop responses on the faces and edges used by the road adaptation."""
import argparse
import json
from pathlib import Path

import mujoco
import numpy as np
import torch

from .assets import cpu_contacts, make_model
from .check_step_edge import fixture
from .contract import ActionFIFO, servo_torque
from .physics import GPUPhysics


def evaluate():
    model = make_model("compound")
    cases = [("ramp_entry", .72, .3), ("ascending_face", 1.18, .3),
             ("descending_face", 1.76, .3), ("step_entry", 2.46, .3)]
    initial = np.stack([fixture(model, x, roll).astype(np.float32) for _, x, roll in cases])
    ds = [mujoco.MjData(model) for _ in cases]
    gpu = GPUPhysics(len(cases), "compound")
    gpu.reset(torch.arange(len(cases), device=gpu.device), initial)
    fifo = ActionFIFO(len(cases), gpu.device)
    for q, data in zip(initial, ds):
        data.qpos[:] = q
        mujoco.mj_forward(model, data)
    history, mismatches = [], np.zeros((len(ds), 4), dtype=int)
    for k in range(25):
        act = np.zeros((len(ds), 16), dtype=np.float32)
        act[:, 3::4] = .15
        delayed = fifo.push(torch.as_tensor(act, device=gpu.device))
        for _ in range(5):
            torque = servo_torque(delayed, gpu.qpos[:, 7:], gpu.qvel[:, 6:])
            # Each engine closes its own PD loop on its own encoder readings.
            native = servo_torque(delayed.double().cpu(), torch.tensor(np.stack([d.qpos[7:] for d in ds])),
                                  torch.tensor(np.stack([d.qvel[6:] for d in ds]))).numpy()
            for _ in range(2):
                for i, d in enumerate(ds):
                    d.ctrl[:] = native[i]
                    mujoco.mj_step(model, d)
                gpu.step(torque, 1)
                mismatch = np.stack([cpu_contacts(model, d)[0] for d in ds]) != gpu.contacts()[0].cpu().numpy()
                mismatches += mismatch
        pos, vel = gpu.qpos.cpu().numpy(), gpu.qvel.cpu().numpy()
        history.append(np.stack([np.r_[abs(d.qpos[:3]-pos[i, :3]), abs(d.qvel[:3]-vel[i, :3])]
                                 for i, d in enumerate(ds)]))
    errors = np.stack(history)
    return dict(policy_updates=0, ticks_per_case=25, physics_steps_per_case=250, dt_s=.002,
                gpu=gpu.diagnostics(), cases=[dict(name=name, max_base_position_error_m=errors[:,i,:3].max(axis=0).tolist(),
                   max_base_velocity_error_m_s=errors[:,i,3:].max(axis=0).tolist(),
                   wheel_flag_disagreements=mismatches[i].tolist(), comparisons_per_wheel=250)
                   for i, (name, _, _) in enumerate(cases)])


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x") as f:
        with torch.inference_mode():
            result = evaluate()
        json.dump(result, f, indent=2, allow_nan=False)
        f.write("\n")
    print(json.dumps(result))
