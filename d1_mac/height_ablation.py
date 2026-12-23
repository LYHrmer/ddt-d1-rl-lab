"""Matched PPO reward ablation on the 360 fast approaches, after checkpoint selection."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import csv
import json
from pathlib import Path

import mujoco as mj
import numpy as np

from . import height_audit
from .d435_run import digest, trial
from .mixed_eval import write_csv
from .random_audit import scene
from .timing_train import BASE_HEIGHT_WEIGHT, speed_ranges, stair_case


def read_csv(path):
    with path.open(newline='') as f:
        return list(csv.DictReader(f))


def check_samples(control, weighted, config):
    """Verify every training draw, excluding outcomes which must be free to differ."""
    batch, updates = config['batch'], config['updates']
    if len(control) != batch*updates or len(weighted) != len(control):
        raise ValueError('Incomplete paired sampling logs')
    rng = np.random.default_rng(config['seed'])
    for i, (a, b, bounds) in enumerate(zip(control, weighted, speed_ranges(batch, True)*updates)):
        key = int(rng.integers(1, 2**31))
        episode_rng = np.random.default_rng(key)
        speed, x = stair_case(episode_rng, bounds)
        expected = (i//batch+1, key, speed, 2.-x, int(episode_rng.integers(41, 44)))
        for row in (a, b):
            actual = (int(row['update']), int(row['key']), float(row['speed']),
                      float(row['distance_m']), int(row['seed']))
            if actual != expected:
                raise ValueError(f'Training draw {i+1} does not match seed and schedule')
    return len(control)


def matched_checkpoints(out):
    """Use the weighted run's selected update for both arms. Never refit on test data."""
    control, weighted = out/'control', out/'train'
    configs = [json.loads((folder/'training.json').read_text()) for folder in (control, weighted)]
    fields = ('seed', 'updates', 'batch', 'episodes', 'device', 'camera', 'distance_m',
              'speed_m_s', 'fast_min_m_s', 'fast_episodes', 'randomized_from_sha256', 'frozen_gains')
    training = {key: configs[0][key] for key in fields}
    if any(configs[1][k] != training[k] for k in fields):
        raise ValueError('Training settings or warm starts differ')
    if 'height_reward' in configs[0] or 'height_reward' not in configs[1]:
        raise ValueError('Expected original reward in control and increased reward in train')
    training.update(control_reward=BASE_HEIGHT_WEIGHT, weighted_reward=configs[1]['height_reward'])

    selection = json.loads((out/'selection.json').read_text())
    name = selection['selected']
    if not name.startswith('policy-') or not 0 < int(name[7:]) <= training['updates']:
        raise ValueError('Expected a selected PPO update')
    training['selected'] = name
    training['selected_episodes'] = int(name[7:])*training['batch']
    paths = (control/(name+'.npz'), out/'ppo.npz')
    if not digest(paths[1]) == selection['sha256'] == digest(weighted/(name+'.npz')):
        raise ValueError('Weighted PPO does not match the frozen selection')
    if training['randomized_from_sha256'] != digest(height_audit.BASELINE):
        raise ValueError('Expected both arms to start from the previous fast policy')
    with np.load(height_audit.BASELINE, allow_pickle=False) as base:
        for folder, path in zip((control, weighted), paths):
            with np.load(folder/'initial.npz', allow_pickle=False) as initial:
                if set(initial.files) != set(base.files) or any(
                        not np.array_equal(initial[k], base[k]) for k in base.files):
                    raise ValueError('Initial policy differs from previous fast policy')
            with np.load(path, allow_pickle=False) as model:
                for k in ('rear_calf_gain', 'rear_calf_slope'):
                    if base[k].item() != training['frozen_gains'][k] or not np.array_equal(model[k], base[k]):
                        raise ValueError('Both PPO checkpoints must retain the initial amplitude gains')

    def schedule(folder):
        return [(r['update'], r['rollouts'], r['std']) for r in read_csv(folder/'learning.csv')]

    std = schedule(control)
    if std != schedule(weighted) or len(std) != training['updates']:
        raise ValueError('Training updates or exploration schedules differ')
    draws = check_samples(read_csv(control/'sampled.csv'), read_csv(weighted/'sampled.csv'), training)
    if draws != training['episodes']:
        raise ValueError('Training episode count mismatch')
    training['verified_draws'] = draws
    return paths, training


def evaluate(job):
    index, case, (control, weighted) = job
    _, speed, offset, seed, start = case
    baseline = trial(scene(offset), control, seed, speed, start, 'before')[:2]
    pair, _, _ = height_audit.paired((index, case, weighted, baseline))
    del pair['archived_before']  # Both arms were just simulated.
    return pair


def ablation(out, jobs):
    paths, training = matched_checkpoints(out)
    hashes = tuple(map(digest, paths))
    tasks = [(i, case, paths) for i, case in height_audit.cases('fresh') if case[0] == 'fast']
    print('Matched', training['verified_draws'], 'training draws, using', training['selected'], flush=True)
    with ProcessPoolExecutor(max_workers=jobs) as pool:
        pairs = list(pool.map(evaluate, tasks))
    if hashes != tuple(map(digest, paths)):
        raise RuntimeError('PPO checkpoint changed during ablation')

    stats = height_audit.summarize(pairs)
    stats['control'] = stats.pop('before')
    stats['weighted'] = stats.pop('after')
    stats.update(training=training, holdout_seed=height_audit.SEED, split='fast',
                 control_sha256=hashes[0], weighted_sha256=hashes[1],
                 delta_definition='weighted - control', numpy=np.__version__, mujoco=mj.__version__)
    rows = [{k.replace('before_', 'control_').replace('after_', 'weighted_'): v
             for k, v in p.items()} for p in pairs]
    write_csv(out/'ablation.csv', rows)
    (out/'ablation.json').write_text(json.dumps(stats, indent=2, allow_nan=False)+'\n')
    print(len(pairs), 'pairs, both higher', stats['both_higher'], 'active and parked',
          stats['control']['active_pass'], '->', stats['weighted']['active_pass'])


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('out', type=Path)
    parser.add_argument('--jobs', type=int, default=6)
    args = parser.parse_args()
    ablation(args.out, args.jobs)
