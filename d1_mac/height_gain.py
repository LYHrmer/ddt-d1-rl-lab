"""Compare PPO alone with modest changes to the shared P1 speed correction."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path
import shutil

import numpy as np

from .d435_run import digest
from .height_select import assess, development, rank
from .mixed_eval import write_csv


def choose(stats, reference):
    """Keep PPO alone unless a stable neighborhood improves the height objective."""
    def safe(s):
        return (s['parked'] == reference['parked'] and s['active'] == reference['active']
                and min(s['min_ms2'], s['min_ms3']) >= 36)

    keys = list(stats)
    options = [keys[0]]
    for i in range(1, len(keys)-1):
        if all(safe(stats[k]) for k in keys[i-1:i+2]):
            options.append(keys[i])
    return max(options, key=lambda k: rank(stats[k], reference))


def preserve_low_speed(out):
    """Keep the original amplitude correction below the existing 0.60 m/s anchor."""
    shared = out/'shared'
    report = json.loads((shared/'gain.json').read_text())
    if digest(shared/'timing.npz') != report['sha256'] or digest(out/'ppo.npz') != report['ppo_sha256']:
        raise ValueError('Unexpected calibrated or PPO weights')
    with np.load(shared/'timing.npz', allow_pickle=False) as data, np.load(out/'ppo.npz') as ppo:
        model = dict(data)
        low = ppo['rear_calf_slope'].item()
    dest = out/'timing.npz'
    np.savez(dest, **model, rear_calf_low_slope=low)
    report.update(shared_sha256=report['sha256'], sha256=digest(dest),
                  rear_calf_low_slope=low, speed_anchor_m_s=.60)
    (out/'gain.json').write_text(json.dumps(report, indent=2, allow_nan=False)+'\n')
    print('Final', report['sha256'])


def fit(out, jobs):
    ppo = out/'ppo.npz'
    selection = json.loads((out/'selection.json').read_text())
    if digest(ppo) != selection['sha256']:
        raise ValueError('Selected PPO weights have changed')
    with np.load(ppo, allow_pickle=False) as data:
        model = dict(data)
    folder = out/'slopes'
    folder.mkdir(exist_ok=True)
    stats, paths, table = {}, [ppo], []
    # Use the existing continuous gain on every step. The final point is a
    # perturbation check, never a candidate for deployment.
    slope = model['rear_calf_slope'].item()
    for i in range(1, 8):
        path = folder/f'slope-{i}.npz'
        np.savez(path, **(model | dict(rear_calf_slope=slope+.035*i)))
        paths.append(path)
    with ProcessPoolExecutor(max_workers=jobs) as pool:
        assess(pool, list(development()), paths, table, stats)
    name = choose(stats, selection['candidates']['initial'])
    for i, path in enumerate(paths):
        stats[path.stem]['slope'] = slope+.035*i
    shared = out/'shared'
    shared.mkdir(exist_ok=True)
    dest = shared/'timing.npz'
    shutil.copyfile(next(p for p in paths if p.stem == name), dest)
    write_csv(out/'gain_development.csv', table)
    report = dict(ppo_sha256=digest(ppo), sha256=digest(dest), candidates=stats, selected=name)
    (shared/'gain.json').write_text(json.dumps(report, indent=2, allow_nan=False)+'\n')
    preserve_low_speed(out)
    print('Selected', name, report['sha256'])


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('out', type=Path)
    p.add_argument('--jobs', type=int, default=6)
    args = p.parse_args()
    fit(args.out, args.jobs)
