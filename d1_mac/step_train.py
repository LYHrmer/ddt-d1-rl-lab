"""Train P0 and P1 in separate stages so the P0 base stays frozen."""
import argparse
from pathlib import Path
import json
import time
import numpy as np
from .step_env import SpeedEnv
from .train import torch, PPO, DummyVecEnv
from stable_baselines3.common.logger import configure


def frozen(path):
    policy = PPO.load(path, device="cpu").policy
    layers = [*policy.mlp_extractor.policy_net, policy.action_net]
    weights = [(l.weight.detach().numpy(), l.bias.detach().numpy()) for l in layers
               if isinstance(l, torch.nn.Linear)]

    def predict(obs):
        x = obs
        for i, (w, b) in enumerate(weights):
            x = w @ x + b
            if i != len(weights)-1:
                x = np.tanh(x)
        return np.clip(x, -1., 1.)

    sample = np.random.default_rng(91).normal(size=policy.observation_space.shape).astype('f')
    np.testing.assert_allclose(predict(sample), policy.predict(sample, deterministic=True)[0], atol=1e-5)
    return predict


def train(stage, out, seed, steps, resume=None, focus=False):
    torch.set_num_threads(1)
    if resume:
        import shutil
        if out.exists() or stage != 'p1':
            raise ValueError("P1 continuation requires a fresh output directory")
        out.mkdir(parents=True)
        shutil.copytree(resume/'p0', out/'p0')
        for name in ('p0.zip','p0_initial.zip','p1_initial.zip'):
            shutil.copyfile(resume/name, out/name)
    if stage == 'p0':
        env = DummyVecEnv([SpeedEnv]*4)
        gamma, std, lr = .96, -1.6, .001
    else:
        from .step_lift import LiftEnv
        base = frozen(out/'p0.zip')
        env = DummyVecEnv([lambda: LiftEnv(base,focus)]*4)
        gamma, std, lr = .99, -.95, .0015
    if steps % 512 or steps <= 0:
        raise ValueError('Use multiples of 512')
    log = out/stage
    log.mkdir(exist_ok=False, parents=True)
    model = PPO("MlpPolicy", env, seed=seed, device='cpu', n_steps=128, batch_size=128,
                n_epochs=8, learning_rate=lambda p: .00008 + lr*p, gamma=gamma, gae_lambda=.95,
                policy_kwargs={'net_arch': [32,32], 'log_std_init': std})
    if resume:
        # Retain optimizer state, use a new schedule for the second batch.
        model = PPO.load(resume/'p1.zip', env=env, device='cpu',
                         learning_rate=lambda p: .00006+.0009*p,
                         gamma=.94 if focus else gamma, gae_lambda=.84 if focus else .95)
        model.set_random_seed(seed+100)
    else:
        model.save(out/(stage+'_initial.zip'))
    previous_updates = model._n_updates
    model.set_logger(configure(str(log), ['csv']))
    started = time.perf_counter()
    model.learn(total_timesteps=steps)
    elapsed = time.perf_counter() - started
    model.save(out/(stage+'.zip'))
    stats = dict(stage=stage, seed=seed, steps=model.num_timesteps, seconds=round(elapsed,3),
                 n_envs=4, n_steps=128, batch_size=128, epochs=model.n_epochs,
                 updates=int(model._n_updates-previous_updates)*4, gamma=model.gamma, focus=focus, device="cpu")
    if resume:
        stats['continued_from'] = resume.name
        stats['first_batch'] = json.loads((resume/'p1/train.json').read_text())
    (log/'train.json').write_text(json.dumps(stats,indent=2)+'\n')
    print(stats, flush=True)
    env.close()


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('stage', choices=['p0','p1'])
    parser.add_argument('out', type=Path)
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--steps', type=int, default=32768)
    parser.add_argument('--resume',type=Path)
    parser.add_argument('--focus',action='store_true')
    args = parser.parse_args()
    train(args.stage, args.out, args.seed, args.steps, args.resume, args.focus)
