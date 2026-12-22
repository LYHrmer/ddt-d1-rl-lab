"""Continue P1 on slow, short camera-guided Task A approaches. CPU only."""
import argparse
import json
import shutil
import time
from pathlib import Path


from .atec_bridge import DepthController, ROOT, export_policy
from .step_lift import LiftEnv
from .step_train import frozen, PPO, DummyVecEnv, torch, configure


class CameraLiftEnv(LiftEnv):
    controller_type = DepthController
    speed_range = (.45, .70)
    start_range = (1.12, 1.46)
    max_ticks = 265


def train(run, out, seed, steps):
    if steps <= 0 or steps%512:
        raise ValueError('Use a positive multiple of 512')
    torch.set_num_threads(1)
    base = frozen(run/'p0.zip')
    env = DummyVecEnv([lambda: CameraLiftEnv(base,focus=True)]*4)
    model = PPO.load(run/'p1.zip', env=env, device='cpu',
                     learning_rate=lambda progress: .00003 + .00032*progress,
                     gamma=.94, gae_lambda=.84)
    out.mkdir(exist_ok=False,parents=True)
    shutil.copyfile(run/'p0.zip',out/'p0.zip')
    model.set_random_seed(seed+200)
    model.set_logger(configure(str(out/'p1'),['csv']))
    start = time.perf_counter()
    try:
        model.learn(total_timesteps=steps)
    finally:
        env.close()
    elapsed = time.perf_counter()-start
    model.save(out/'p1.zip')
    export_policy(out,out/f'p1-{seed}.npz')
    stats = dict(seed=seed, continued_from=run.name, steps=model.num_timesteps,
                 device='cpu', seconds=round(elapsed,2), camera_hz=10,
                 speed_mps=CameraLiftEnv.speed_range, start_m=CameraLiftEnv.start_range,
                 terrain='single 40 mm step', envs=4, n_steps=model.n_steps,
                 epochs=model.n_epochs, batch_size=model.batch_size)
    (out/'p1/train.json').write_text(json.dumps(stats,indent=2)+'\n')
    print(stats,flush=True)


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('out',type=Path)
    parser.add_argument('--seed',type=int,default=42)
    parser.add_argument('--run',type=Path)
    parser.add_argument('--steps',type=int,default=16384)
    args = parser.parse_args()
    train(args.run or ROOT/f'mac_runs/lift4-s{args.seed}',args.out,args.seed,args.steps)
